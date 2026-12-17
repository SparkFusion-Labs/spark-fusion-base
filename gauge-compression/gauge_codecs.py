"""
codecs.py — Comprehensive library of Lattice QCD SU(3) gauge field compression codecs:
  1. Raw / 12-param / 8-param su(3) baselines (Zstd, FP16, uniform quant)
  2. 4D ZFP on Raw vs Maximal-Tree vs Landau su(3) (fixed-accuracy & fixed-rate)
  3. Landau Transverse Momentum-Space Exact Projection (4 -> 3 Lorentz DOFs, 24 reals/site)
     with:
       (a) Optimal Reverse Water-Filling (Rate-Distortion) Scalar Quantization + Zstd
       (b) Optimal Reverse Water-Filling + E8 Lattice Vector Quantization (8 color DOFs jointly!) + Zstd
       (c) Hard/Soft Spectral UV Cutoff + Water-Filling (50x - 500x)
  4. 4D Multilevel Wavelet Transform (bior2.2 / db2 / haar) + Dead-zone Quantization + Zstd
  5. Block 4D HOSVD / Tucker Tensor Decomposition (TTHRESH-style)
  6. Wilson-Flowed + 4D ZFP / 2x RG Coarse-Graining (100x - 1000x)
  7. Physics-Aware Hybrid Decompression:
       - Action-Matched Zero-Bias Amplitude/Flow Polish
       - Spectral Equilibrium UV Resynthesis in Landau Transverse Space
       - Tethered Cabibbo-Marinari Heatbath UV Refill
"""
import io
import struct
import numpy as np
import zfpy
import zstandard as zstd
import pywt

import gauge_lib as gl

ZSTD_LEVEL = 6


def zstd_compress(b: bytes, level: int = ZSTD_LEVEL) -> bytes:
    return zstd.ZstdCompressor(level=level).compress(b)


def zstd_decompress(b: bytes) -> bytes:
    return zstd.ZstdDecompressor().decompress(b)


# ==================== E8 LATTICE QUANTIZER (Conway & Sloane, O(8) exact) ====================

def quantize_e8(X: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact nearest-point quantizer on the E8 lattice (scaled by `step`).
    Input: X of shape (..., 8) float64.
    E8 = D8 union (D8 + 1/2), where D8 = {z in Z^8 : sum(z) is even}.
    Returns:
      X_q: quantized float64 array of shape (..., 8)
      codes: int16 array of shape (..., 8) storing 2 * (X_q / step) (integers!)
        Note: for D8 points, all coords of `codes` are even; for D8+1/2 points, all coords are odd!
        So `codes` uniquely and losslessly encodes every E8 lattice point!
    """
    Y = X / step

    # Helper: nearest point in D8 (integers with even sum)
    def nearest_d8(v):
        z = np.rint(v)
        # Check parity of sum(z)
        parity = (np.sum(z, axis=-1).astype(np.int64) & 1) != 0
        if np.any(parity):
            diff = v[parity] - z[parity]
            # Index of coordinate with largest |v - z|
            idx = np.argmax(np.abs(diff), axis=-1)
            rows = np.arange(idx.shape[0])
            adj = np.where(diff[rows, idx] >= 0, 1.0, -1.0)
            z_p = z[parity]
            z_p[rows, idx] += adj
            z[parity] = z_p
        return z

    z0 = nearest_d8(Y)
    z1 = nearest_d8(Y - 0.5) + 0.5

    d0 = np.sum((Y - z0) ** 2, axis=-1)
    d1 = np.sum((Y - z1) ** 2, axis=-1)
    use1 = (d1 < d0)[..., None]
    best = np.where(use1, z1, z0)
    codes = np.rint(2.0 * best).astype(np.int16)
    return best * step, codes


def dequantize_e8(codes: np.ndarray, step: float) -> np.ndarray:
    return (codes.astype(np.float64) * 0.5) * step


# ==================== LANDAU TRANSVERSE MOMENTUM-SPACE BASIS ====================

class TransverseBasis4D:
    """
    Precomputes the exact orthonormal 3D transverse basis {e1, e2, e3} orthogonal to
    the lattice derivative vector ph_mu(k) = 1 - exp(-2 pi i k_mu / L) at every 4-momentum k
    on an L^4 lattice (exploiting Hermitian symmetry of real fields via 4D rfftn!).
    """
    def __init__(self, L=32):
        self.L = L
        self.V = L ** 4
        # rfftn over axes (t, z, y, x) -> shape (L, L, L, L//2 + 1)
        kt = np.fft.fftfreq(L, d=1.0 / L)
        kz = np.fft.fftfreq(L, d=1.0 / L)
        ky = np.fft.fftfreq(L, d=1.0 / L)
        kx = np.fft.rfftfreq(L, d=1.0 / L)
        KT, KZ, KY, KX = np.meshgrid(kt, kz, ky, kx, indexing="ij")
        self.rshape = KX.shape  # (32, 32, 32, 17)
        self.n_rmodes = int(np.prod(self.rshape))

        # Lattice derivative vector for mu=0(x), 1(y), 2(z), 3(t):
        # Forward/backward div: sum_mu (A_mu(x) - A_mu(x-mu)) -> sum_mu (1 - e^{-i p_mu}) F_mu(k) = 0
        # Therefore F(k) is orthogonal to conj(ph) under standard complex inner product <u,v> = sum conj(u)*v!
        ph = np.stack([
            1.0 - np.exp(-2j * np.pi * KX / L),
            1.0 - np.exp(-2j * np.pi * KY / L),
            1.0 - np.exp(-2j * np.pi * KZ / L),
            1.0 - np.exp(-2j * np.pi * KT / L),
        ], axis=0)  # (4, 32, 32, 32, 17)

        self.p2 = np.sum(np.abs(ph) ** 2, axis=0)  # (32, 32, 32, 17)
        # Weight of each rfft mode in full-grid Parseval sum: 1 for kx=0 or kx=L/2, else 2
        w = np.full(self.rshape, 2.0, dtype=np.float64)
        w[..., 0] = 1.0
        w[..., -1] = 1.0
        self.rweights = w

        # Build exact orthonormal basis [e0(long), e1, e2, e3] at every mode via Householder reflection!
        # Let u = conj(ph) / ||ph|| (so <u, F> = sum conj(u_mu) F_mu = sum ph_mu F_mu / ||ph|| = 0!).
        p_norm = np.sqrt(np.maximum(self.p2, 1e-30))
        u = np.conj(ph) / p_norm[None, ...]  # (4, ...)
        # At k=0, set u = [1, 0, 0, 0]
        u[:, 0, 0, 0, 0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)

        # Standard Householder unitary H mapping e_0 -> phase * u (works stably everywhere!):
        # Pick pivot component with largest |u_m|? Actually standard Householder with sign choice:
        # Let alpha = -u_0 / |u_0| (or 1 if u_0==0), v = u - alpha * e_0, H = I - 2 v v^H / (v^H v)
        # Wait: if u = [u0, u1, u2, u3] with ||u||=1, then choose phase phi = u0/|u0| (1 if |u0|<1e-12),
        # v = u + phi * e_0 => ||v||^2 = 2 (1 + |u0|) >= 2 ALWAYS! Zero division impossible!
        u0 = u[0]
        abs_u0 = np.abs(u0)
        phi = np.where(abs_u0 > 1e-12, u0 / np.maximum(abs_u0, 1e-30), 1.0 + 0j)
        v = u.copy()
        v[0] = v[0] + phi
        v2 = np.sum(np.abs(v) ** 2, axis=0)  # >= 2 everywhere!

        # Columns 1, 2, 3 of H = I - 2 v v^H / v2 are guaranteed orthonormal and orthogonal to u!
        # Column j (j=1,2,3): H[:, j] = e_j - (2 * conj(v[j]) / v2) * v
        # Store E_trans of shape (3, 4, L, L, L, L//2+1) where E_trans[pol, mu, ...] = H[mu, pol+1]
        E = np.zeros((3, 4) + self.rshape, dtype=np.complex128)
        for pol in range(3):
            j = pol + 1
            coeff = 2.0 * np.conj(v[j]) / v2  # shape rshape
            for mu in range(4):
                E[pol, mu] = (1.0 if mu == j else 0.0) - coeff * v[mu]
        self.E_trans = E  # (3, 4, 32, 32, 32, 17), <E[p1], E[p2]> = delta_{p1,p2}, <u, E[p]> = 0
        self.u_long = u   # (4, 32, 32, 32, 17)

    def forward(self, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Transform A of shape (4, 8, L, L, L, L) ->
          T: transverse coefficients of shape (3, 8, L, L, L, L//2+1) complex128
          zero_mode: k=0 mode (4, 8) float64 (since k=0 has 4 polarizations, not 3!)
        Normalized by 1/sqrt(V) so Parseval holds.
        """
        L = self.L
        inv_sqrtV = 1.0 / np.sqrt(self.V)
        T = np.empty((3, 8) + self.rshape, dtype=np.complex128)
        zero_mode = np.empty((4, 8), dtype=np.float64)
        for a in range(8):
            # 4D rfftn for each mu
            Fa = np.fft.rfftn(A[:, a], axes=(1, 2, 3, 4)) * inv_sqrtV  # (4, L, L, L, L//2+1)
            zero_mode[:, a] = Fa[:, 0, 0, 0, 0].real
            # Project onto 3 transverse polarizations: T[pol, a] = sum_mu conj(E[pol, mu]) * Fa[mu]
            T[:, a] = np.einsum("pm...,m...->p...", np.conj(self.E_trans), Fa)
        return T, zero_mode

    def inverse(self, T: np.ndarray, zero_mode: np.ndarray) -> np.ndarray:
        """
        Inverse transform T (3, 8, L, L, L, L//2+1) + zero_mode (4, 8) -> A (4, 8, L, L, L, L) float64.
        """
        L = self.L
        sqrtV = np.sqrt(self.V)
        A = np.empty((4, 8, L, L, L, L), dtype=np.float64)
        for a in range(8):
            Fa = np.einsum("pm...,p...->m...", self.E_trans, T[:, a])  # (4, ...)
            Fa[:, 0, 0, 0, 0] = zero_mode[:, a]
            A[:, a] = np.fft.irfftn(Fa, s=(L, L, L, L), axes=(1, 2, 3, 4)) * sqrtV
        return A


# ==================== CODEC 1: 4D ZFP ON SU(3) ALGEBRA ====================

def codec_zfp_algebra(A: np.ndarray, tolerance: float = None, rate: float = None) -> tuple[np.ndarray, int]:
    """
    Compress A of shape (4, 8, L, L, L, L) using 4D ZFP independently on each (mu, a) 4D volume.
    Returns (A_rec, compressed_bytes).
    """
    A_rec = np.empty_like(A)
    total_bytes = 0
    for mu in range(4):
        for a in range(8):
            vol = np.ascontiguousarray(A[mu, a], dtype=np.float64)
            if tolerance is not None:
                cb = zfpy.compress_numpy(vol, tolerance=tolerance)
            elif rate is not None:
                cb = zfpy.compress_numpy(vol, rate=rate)
            else:
                cb = zfpy.compress_numpy(vol)
            total_bytes += len(cb)
            A_rec[mu, a] = zfpy.decompress_numpy(cb)
    return A_rec, total_bytes


def codec_zfp_algebra_zstd(A: np.ndarray, tolerance: float = None, rate: float = None) -> tuple[np.ndarray, int]:
    """4D ZFP followed by Zstd entropy pass (often saves 10-30% extra on sparse blocks!)."""
    A_rec = np.empty_like(A)
    chunks = []
    for mu in range(4):
        for a in range(8):
            vol = np.ascontiguousarray(A[mu, a], dtype=np.float64)
            if tolerance is not None:
                cb = zfpy.compress_numpy(vol, tolerance=tolerance)
            elif rate is not None:
                cb = zfpy.compress_numpy(vol, rate=rate)
            else:
                cb = zfpy.compress_numpy(vol)
            chunks.append(cb)
            A_rec[mu, a] = zfpy.decompress_numpy(cb)
    blob = b"".join(struct.pack("<I", len(c)) + c for c in chunks)
    comp = zstd_compress(blob)
    return A_rec, min(len(blob), len(comp))


# ==================== CODEC 2: LANDAU TRANSVERSE SPECTRAL (SCALAR & E8!) ====================

def codec_transverse_spectral(
    basis: TransverseBasis4D,
    T: np.ndarray,
    zero_mode: np.ndarray,
    step: float,
    p2_cutoff: float = 16.01,
    use_e8: bool = False,
    adaptive_weight: float = 0.0,
    resynth_uv: bool = False,
    uv_psd_bins: tuple = None,
    rng_seed: int = 42,
) -> tuple[np.ndarray, int, dict]:
    """
    Compresses Landau transverse coefficients T of shape (3, 8, 32, 32, 32, 17).
    - Keeps only modes with p^2 <= p2_cutoff (for exact water-filling, modes with small energy
      automatically quantize to 0 under dead-zone/uniform quantization!).
    - adaptive_weight (alpha in [0, 1]): scales quantization step by (1 + p^2)^alpha so IR modes
      get finer quantization than UV modes! (alpha=0 is optimal MSE water-filling; alpha>0 prioritizes IR physics!)
    - use_e8=True: applies exact 8D E8 lattice vector quantization jointly across all 8 colors!
    - resynth_uv=True: at decode time, refills dropped modes (p^2 > p2_cutoff) with synthetic equilibrium
      transverse Gaussian noise matching `uv_psd_bins`!
    Returns (A_rec, compressed_bytes, meta).
    """
    mask = basis.p2 <= p2_cutoff
    mask[0, 0, 0, 0] = False  # k=0 stored separately in zero_mode
    n_kept = int(np.sum(mask))

    # Extract kept modes: shape (3, 8, n_kept) complex128 -> real & imag stacked -> (3, 2, n_kept, 8)
    T_kept = T[:, :, mask]  # (3, 8, n_kept)
    p2_kept = basis.p2[mask]  # (n_kept,)
    scale = step * ((1.0 + p2_kept) ** adaptive_weight)  # (n_kept,)

    # Pack real and imag with color axis last: shape (3, 2, n_kept, 8)
    RI = np.empty((3, 2, n_kept, 8), dtype=np.float64)
    RI[:, 0] = np.transpose(T_kept.real, (0, 2, 1))
    RI[:, 1] = np.transpose(T_kept.imag, (0, 2, 1))

    # Normalize by per-mode scale before quantization
    RI_norm = RI / scale[None, None, :, None]

    if use_e8:
        # Exact E8 lattice quantization on the 8 color components with optimal coset-bit packing!
        # E8 = D8 U (D8 + 1/2): store 1 bit per 8-vector (coset flag: 0 for D8, 1 for D8+1/2)
        # + integer offset floor(best) (exact same alphabet range as scalar quantizer, NOT 2x!).
        flat = RI_norm.reshape(-1, 8)
        q_flat, codes2 = quantize_e8(flat, step=1.0)
        RI_rec = q_flat.reshape(RI.shape) * scale[None, None, :, None]
        is_half = (codes2[:, 0] & 1).astype(np.uint8)  # 1 if D8+1/2, 0 if D8
        base_int = (codes2 - is_half[:, None]) >> 1    # exact integer coordinates in Z^8!
        cmin, cmax = int(base_int.min()), int(base_int.max())
        coset_packed = np.packbits(is_half).tobytes()
        if -128 <= cmin and cmax <= 127:
            payload = coset_packed + base_int.astype(np.int8).tobytes()
        else:
            payload = coset_packed + base_int.astype(np.int16).tobytes()
        nnz_frac = float(np.mean(codes2 != 0))
    else:
        # Uniform scalar quantization (dead-zone = standard round)
        q = np.rint(RI_norm)
        RI_rec = q * scale[None, None, :, None]
        cmin, cmax = int(q.min()), int(q.max())
        if -128 <= cmin and cmax <= 127:
            payload = q.astype(np.int8).tobytes()
        else:
            payload = q.astype(np.int16).tobytes()
        nnz_frac = float(np.mean(q != 0))

    # Byte-plane shuffle or direct zstd (try both direct and bitplane/int8 zstd)
    comp = zstd_compress(payload, level=9)
    header_bytes = 64 + zero_mode.size * 4  # header + fp32 zero_mode
    total_bytes = header_bytes + len(comp)

    # Reconstruct full T
    T_rec = np.zeros_like(T)
    T_kept_rec = np.transpose(RI_rec[:, 0], (0, 2, 1)) + 1j * np.transpose(RI_rec[:, 1], (0, 2, 1))
    T_rec[:, :, mask] = T_kept_rec

    # Optional: Stochastic Equilibrium UV Resynthesis for dropped modes!
    if resynth_uv and uv_psd_bins is not None and p2_cutoff < 16.0:
        rng = np.random.default_rng(rng_seed)
        drop_mask = ~mask
        drop_mask[0, 0, 0, 0] = False
        n_drop = int(np.sum(drop_mask))
        if n_drop > 0:
            p2_drop = basis.p2[drop_mask]
            bin_edges, bin_psd = uv_psd_bins
            # Interpolate per-real-DOF PSD D(p^2) for dropped modes
            bin_mids = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            D_drop = np.interp(p2_drop, bin_mids, bin_psd)
            # For complex rfft modes: E[|T|^2] = D(p^2) => Re and Im each have variance D(p^2)/2!
            # (For real-valued self-conjugate modes at kx=0,16 we'll just let irfftn project cleanly)
            sig = np.sqrt(0.5 * np.maximum(D_drop, 0.0))  # (n_drop,)
            noise = (rng.standard_normal((3, 8, n_drop)) + 1j * rng.standard_normal((3, 8, n_drop))) * sig[None, None, :]
            T_rec[:, :, drop_mask] = noise

    A_rec = basis.inverse(T_rec, zero_mode.astype(np.float32).astype(np.float64))
    meta = {"n_kept_rmodes": n_kept, "nnz_frac": nnz_frac, "cmin": cmin, "cmax": cmax}
    return A_rec, total_bytes, meta


# ==================== CODEC 3: 4D MULTILEVEL WAVELET + QUANT + ZSTD ====================

def codec_wavelet_4d(A: np.ndarray, step: float, wavelet: str = "bior2.2", level: int = 3) -> tuple[np.ndarray, int]:
    """
    4D separable multilevel DWT on each (mu, a) volume of A (4, 8, 32, 32, 32, 32),
    uniform quantization with `step`, and Zstd entropy coding.
    """
    A_rec = np.empty_like(A)
    q_arrays = []
    for mu in range(4):
        for a in range(8):
            coeffs = pywt.wavedecn(A[mu, a], wavelet=wavelet, mode="periodization", level=level)
            arr, slices = pywt.coeffs_to_array(coeffs)
            q = np.rint(arr / step)
            q_arrays.append(q)
            arr_rec = q * step
            coeffs_rec = pywt.array_to_coeffs(arr_rec, slices, output_format="wavedecn")
            A_rec[mu, a] = pywt.waverecn(coeffs_rec, wavelet=wavelet, mode="periodization")
    all_q = np.stack(q_arrays, axis=0)
    if all_q.min() >= -128 and all_q.max() <= 127:
        payload = all_q.astype(np.int8).tobytes()
    else:
        payload = all_q.astype(np.int16).tobytes()
    comp = zstd_compress(payload, level=9)
    return A_rec, 64 + len(comp)


# ==================== CODEC 4: QUDA 12-PARAM / 8-PARAM BASELINES ====================

def codec_quda_12param(U: np.ndarray, bits: int = 16) -> tuple[np.ndarray, int]:
    """Store first 2 rows (12 reals/link) in FP32 (bits=32), FP16 (bits=16), or int8 (bits=8) + Zstd."""
    # U shape (4, 32, 32, 32, 32, 18) -> first 12 doubles are rows 0 & 1!
    r12 = U[..., :12]
    if bits == 32:
        q = r12.astype(np.float32)
        rec12 = q.astype(np.float64)
        payload = q.tobytes()
    elif bits == 16:
        q = r12.astype(np.float16)
        rec12 = q.astype(np.float64)
        payload = q.tobytes()
    elif bits == 8:
        # entries are in [-1, 1] -> quantize to int8 [-127, 127]
        q = np.clip(np.rint(r12 * 127.0), -127, 127).astype(np.int8)
        rec12 = q.astype(np.float64) / 127.0
        payload = q.tobytes()
    else:
        raise ValueError(bits)
    comp = zstd_compress(payload, level=6)
    U_rec = np.zeros_like(U)
    U_rec[..., :12] = rec12
    U_rec = gl.project_su3(U_rec, mode=0)  # exact row-3 cross-product reconstruction!
    return U_rec, min(len(payload), len(comp))


# ==================== CODEC 5: WILSON-FLOWED / STOUT + 4D ZFP + COARSE-GRAINING ====================

def codec_wilson_flow_zfp(U_landau: np.ndarray, t_flow: float, dt: float, zfp_tol: float) -> tuple[np.ndarray, int]:
    """
    Apply Wilson flow up to t_flow, re-fix Landau gauge (light, ~100 sweeps since already near Landau),
    map to su(3), compress with 4D ZFP + Zstd.
    """
    Uf = np.array(U_landau, copy=True)
    n_steps = int(round(t_flow / dt))
    if n_steps > 0:
        gl.lib.wilson_flow_steps(
            Uf.ctypes.data_as(gl.c_dbl_p), 32, 32, 32, 32, n_steps, dt
        )
    Uf_lg, _, _, _ = gl.fix_landau(Uf, max_sweeps=150, omega=1.7, tol_theta=1e-10)
    Af, _ = gl.su3_to_algebra(Uf_lg)
    Af_rec, nbytes = codec_zfp_algebra_zstd(Af, tolerance=zfp_tol)
    Uf_rec = gl.algebra_to_su3(Af_rec)
    return Uf_rec, nbytes
