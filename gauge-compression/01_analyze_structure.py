"""
01_analyze_structure.py — Deep structural, spectral, and information-theoretic analysis
of real 32^4 Nf=2 Wilson dynamical SU(3) gauge configurations.
"""
import json
import os
import time
import numpy as np
import zstandard as zstd
from scipy.stats import kurtosis

import gauge_lib as gl

os.makedirs("cache", exist_ok=True)
os.makedirs("results", exist_ok=True)

gl.set_threads(8)
CFG_PATH = "/home/vjordan/Code/quda-thermalize-32/campaign-32x4/chain-above-1/configs/cfg_004450.bin"

t0_wall = time.time()
print("=== Loading real 32^4 gauge config (read-only) ===")
U_raw = gl.load_qdp(CFG_PATH)
print(f"Loaded shape={U_raw.shape}, size={U_raw.nbytes / 1024**2:.1f} MiB in {time.time()-t0_wall:.2f}s")

# 1. Exact observables verification against manifest.jsonl
obs_raw = gl.compute_obs(U_raw)
print("\n[RAW] Observables:", json.dumps(obs_raw, indent=2))
W_raw = gl.compute_wilson_loops(U_raw, maxR=5, maxT=5)
print("[RAW] Wilson loops W(R,T) diagonal:", [round(W_raw[i, i], 6) for i in range(5)])

# 2. Exact Wilson flow curve (up to t=3.0 so we cross t^2 E = 0.3 cleanly!)
t_wf = time.time()
wf_curve, t0_scale, _ = gl.wilson_flow_curve(U_raw, t_max=3.0, dt=0.05, measure_every=2)
print(f"\n[WILSON FLOW] Done in {time.time()-t_wf:.2f}s | t0={t0_scale}")
for row in wf_curve[::3]:
    print(f"  t={row['t']:4.2f}: t2E_clov={row['t2E_clov']:.5f}, t2E_plaq={row['t2E_plaq']:.5f}, Q={row['Q_clov']:+.4f}, plaq={row['plaq']:.6f}")

# 3. Exact Lie algebra round-trip check on RAW gauge
t_alg = time.time()
A_raw, rt_err_raw = gl.su3_to_algebra(U_raw)
print(f"\n[RAW->su(3)] Computed in {time.time()-t_alg:.2f}s | max round-trip Frobenius err = {rt_err_raw:.3e}")
print(f"  A_raw: std={A_raw.std():.5f}, min={A_raw.min():.4f}, max={A_raw.max():.4f}, kurt={float(kurtosis(A_raw.ravel()[:500000])):.4f}")

# 4. Maximal-Tree Gauge Fixing
t_mt = time.time()
U_tree = gl.fix_maximal_tree(U_raw)
obs_tree = gl.compute_obs(U_tree)
A_tree, rt_err_tree = gl.su3_to_algebra(U_tree)
zero_links = np.sum(np.max(np.abs(A_tree), axis=1) < 1e-12)
print(f"\n[MAXIMAL TREE] Done in {time.time()-t_mt:.2f}s | exact-identity links = {zero_links} / {4*32**4} ({100*zero_links/(4*32**4):.3f}%)")
print(f"  dPlaq={obs_tree['plaq']-obs_raw['plaq']:+.3e}, dRect={obs_tree['rect']-obs_raw['rect']:+.3e}, dQ={obs_tree['Q_clov']-obs_raw['Q_clov']:+.3e}")
print(f"  A_tree (nonzero links): std={A_tree[np.abs(A_tree)>1e-12].std():.5f}")

# 5. Landau Gauge Fixing (save to cache so all codecs can reuse!)
t_lg = time.time()
U_landau, F_lg, theta_lg, sw_lg = gl.fix_landau(U_raw, max_sweeps=800, omega=1.7, tol_theta=1e-11)
obs_lg = gl.compute_obs(U_landau)
A_lg, rt_err_lg = gl.su3_to_algebra(U_landau)
print(f"\n[LANDAU GAUGE] Done in {time.time()-t_lg:.2f}s | sweeps={sw_lg}, F={F_lg:.6f}, theta={theta_lg:.3e}")
print(f"  dPlaq={obs_lg['plaq']-obs_raw['plaq']:+.3e}, dRect={obs_lg['rect']-obs_raw['rect']:+.3e}, dQ={obs_lg['Q_clov']-obs_raw['Q_clov']:+.3e}, dPloop={abs(obs_lg['ploop_abs']-obs_raw['ploop_abs']):.3e}")
print(f"  su(3) round-trip err={rt_err_lg:.3e}")
print(f"  A_landau: std={A_lg.std():.5f}, min={A_lg.min():.4f}, max={A_lg.max():.4f}, kurt={float(kurtosis(A_lg.ravel()[:500000])):.4f}")
print(f"  Variance reduction Raw -> Landau: {(A_raw.var()/A_lg.var()):.3f}x (std ratio {A_raw.std()/A_lg.std():.3f}x)")

np.save("cache/U_landau_4450.npy", U_landau)
np.save("cache/A_landau_4450.npy", A_lg)

# 6. Exact 4D Momentum-Space Power Spectrum & Landau Transversality Analysis!
print("\n=== 4D Fourier Spectrum, Transversality & Shannon Rate-Distortion Analysis ===")
L = 32
V = L**4
# Lattice momentum p_hat_mu = 2 * sin(pi * k_mu / L), axis order in A is (mu, a, t, z, y, x) -> mu=0 is x, 1 is y, 2 is z, 3 is t
ks = np.fft.fftfreq(L, d=1.0 / L)  # 0, 1, ..., 15, -16, ..., -1
# Note: in numpy 4D rfftn over axes (t, z, y, x), last axis x has rfft freqs 0..16
kt, kz, ky, kx = np.meshgrid(ks, ks, ks, ks, indexing="ij")
# Note phase factor for midpoint lattice derivative: (1 - e^{-i p_mu}) = 2i sin(p_mu/2) e^{-i p_mu/2}
# For link U_mu(x) = exp(i A_mu(x)), lattice divergence is sum_mu [A_mu(x) - A_mu(x - mu)]
# In Fourier space: sum_mu (1 - exp(-i 2 pi k_mu / L)) A_tilde_mu(k) = 0!
ph_x = 1.0 - np.exp(-2j * np.pi * kx / L)
ph_y = 1.0 - np.exp(-2j * np.pi * ky / L)
ph_z = 1.0 - np.exp(-2j * np.pi * kz / L)
ph_t = 1.0 - np.exp(-2j * np.pi * kt / L)
# Map mu=0->x, 1->y, 2->z, 3->t
ph = np.stack([ph_x, ph_y, ph_z, ph_t], axis=0)  # (4, L, L, L, L)
p2 = np.sum(np.abs(ph)**2, axis=0)  # sum_mu 4 sin^2(p_mu / 2) in [0, 16]
ph_norm = np.sqrt(np.maximum(p2, 1e-30))
ph_unit = ph / ph_norm[None, ...]

def analyze_spectrum(A, name):
    # Compute 4D FFT normalized by 1/sqrt(V) so Parseval holds: mean(|F|^2) = mean(A^2)
    # Process color by color to save RAM
    total_pow = np.zeros((L, L, L, L), dtype=np.float64)
    long_pow = np.zeros((L, L, L, L), dtype=np.float64)
    for a in range(8):
        Fa = np.empty((4, L, L, L, L), dtype=np.complex128)
        for mu in range(4):
            Fa[mu] = np.fft.fftn(A[mu, a]) / np.sqrt(V)
        tot_a = np.sum(np.abs(Fa)**2, axis=0)
        # Longitudinal projection: |sum_mu conj(ph_unit[mu]) * Fa[mu]|^2  (wait: div is sum ph * Fa -> inner prod with conj(ph_unit))
        # Exact divergence: sum_mu ph[mu] * Fa[mu]
        div_a = np.sum(ph * Fa, axis=0) / ph_norm
        div_a[0, 0, 0, 0] = 0.0
        total_pow += tot_a
        long_pow += np.abs(div_a)**2

    total_E = float(np.sum(total_pow))
    long_E = float(np.sum(long_pow))
    trans_E = total_E - long_E
    # Per-DOF PSD for 3 transverse polarizations x 8 colors = 24 real DOFs (total_pow summed over 32 DOFs -> trans_pow summed over 24 DOFs)
    trans_psd = np.maximum(total_pow - long_pow, 0.0) / 24.0
    full_psd = total_pow / 32.0

    # Bin by p^2
    bins = np.linspace(0, 16.01, 17)
    p2_flat = p2.ravel()
    psd_flat = (trans_psd if name == "Landau" else full_psd).ravel()
    binned = []
    for i in range(len(bins) - 1):
        m = (p2_flat >= bins[i]) & (p2_flat < bins[i + 1])
        if np.any(m):
            binned.append({
                "p2_mid": float(0.5 * (bins[i] + bins[i + 1])),
                "count": int(np.sum(m)),
                "frac_modes": float(np.mean(m)),
                "mean_psd": float(np.mean(psd_flat[m])),
                "energy_frac": float(np.sum(psd_flat[m]) / np.sum(psd_flat)),
            })

    # Spectral flatness (Wiener entropy): geom_mean(S) / arith_mean(S)
    pos = psd_flat[psd_flat > 1e-18]
    spectral_flatness = float(np.exp(np.mean(np.log(pos))) / np.mean(pos))
    # Theoretical coding gain of optimal 4D orthogonal transform over scalar quantization (in dB and bits/DOF):
    # G_tc = arith_mean / geom_mean = 1 / spectral_flatness; bit saving = 0.5 * log2(G_tc) per DOF!
    bits_saved_per_dof = float(0.5 * np.log2(1.0 / spectral_flatness))

    # Shannon Rate-Distortion Curve via exact reverse water-filling on the 4D PSD!
    # R(theta) = (n_dof / 2) * mean( max(0, log2(S(p) / theta)) ) bits/site
    # D(theta) = mean( min(S(p), theta) )  (per-DOF MSE, or RMS = sqrt(D) in Lie algebra units)
    n_dof = 24 if name == "Landau" else 32
    rd_curve = []
    s_sorted = np.sort(psd_flat)
    for rms_target in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 1e-1, 1.5e-1, 2e-1, 3e-1, 4e-1]:
        # Binary search water-level theta so mean(min(S, theta)) == rms_target^2
        D_tgt = rms_target**2
        if D_tgt >= float(np.mean(s_sorted)):
            rd_curve.append({"rms": rms_target, "bits_per_site": 0.0, "max_CR": float("inf"), "active_mode_frac": 0.0})
            continue
        lo, hi = 0.0, float(s_sorted[-1])
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if float(np.mean(np.minimum(s_sorted, mid))) < D_tgt:
                lo = mid
            else:
                hi = mid
        theta = 0.5 * (lo + hi)
        active = s_sorted > theta
        bits_per_site = float(0.5 * n_dof * np.mean(np.where(active, np.log2(np.maximum(s_sorted, theta) / theta), 0.0)))
        max_cr = 4608.0 / bits_per_site if bits_per_site > 0 else float("inf")
        rd_curve.append({
            "rms": rms_target,
            "bits_per_site": round(bits_per_site, 3),
            "bits_per_dof": round(bits_per_site / n_dof, 4),
            "max_CR_vs_FP64": round(max_cr, 2),
            "active_mode_frac": round(float(np.mean(active)), 5),
        })

    print(f"\n  [{name}] total_E={total_E:.2f}, long_frac={100*long_E/total_E:.3f}%, trans_frac={100*trans_E/total_E:.3f}%")
    print(f"  [{name}] spectral_flatness={spectral_flatness:.5f}, optimal 4D transform gain={bits_saved_per_dof:.3f} bits/DOF")
    print(f"  [{name}] PSD ratio IR(p2<1) / UV(p2>12): {binned[0]['mean_psd'] / binned[-1]['mean_psd']:.2f}x")
    print(f"  [{name}] Shannon R(D) lower bound (4608 raw bits/site -> CR):")
    for r in rd_curve:
        print(f"    RMS={r['rms']:<7.1e} -> {r['bits_per_site']:7.2f} bits/site ({r['bits_per_dof']:.3f} b/DOF) => max CR = {r['max_CR_vs_FP64']:7.1f}x (active modes={100*r['active_mode_frac']:.1f}%)")
    return {
        "long_frac": long_E / total_E,
        "spectral_flatness": spectral_flatness,
        "bits_saved_per_dof": bits_saved_per_dof,
        "binned_psd": binned,
        "shannon_rd": rd_curve,
    }

spec_raw = analyze_spectrum(A_raw, "Raw")
spec_tree = analyze_spectrum(A_tree, "MaximalTree")
spec_lg = analyze_spectrum(A_lg, "Landau")

# 7. Lossless zstd baselines
cctx = zstd.ZstdCompressor(level=6)
raw_bytes = U_raw.nbytes
z_raw = len(cctx.compress(U_raw.tobytes()))
z_alg = len(cctx.compress(A_raw.tobytes()))
z_lg = len(cctx.compress(A_lg.tobytes()))
z_lg32 = len(cctx.compress(A_lg.astype(np.float32).tobytes()))
print("\n=== Lossless Zstd Baselines (vs 576 MiB raw FP64) ===")
print(f"  Raw FP64 + zstd6:            {z_raw/1024**2:.2f} MiB ({raw_bytes/z_raw:.2f}x)")
print(f"  Raw su(3) FP64 + zstd6:      {z_alg/1024**2:.2f} MiB ({raw_bytes/z_alg:.2f}x)")
print(f"  Landau su(3) FP64 + zstd6:   {z_lg/1024**2:.2f} MiB ({raw_bytes/z_lg:.2f}x)")
print(f"  Landau su(3) FP32 + zstd6:   {z_lg32/1024**2:.2f} MiB ({raw_bytes/z_lg32:.2f}x)")

summary = {
    "config": CFG_PATH,
    "obs_raw": obs_raw,
    "W_raw": W_raw.tolist(),
    "wilson_flow": {"t0": t0_scale, "curve": wf_curve},
    "su3_roundtrip_err_raw": rt_err_raw,
    "su3_roundtrip_err_landau": rt_err_lg,
    "landau": {"sweeps": sw_lg, "F": F_lg, "theta": theta_lg, "A_std": float(A_lg.std()), "A_raw_std": float(A_raw.std())},
    "spectra": {"raw": spec_raw, "maximal_tree": spec_tree, "landau": spec_lg},
    "zstd_baselines_CR": {
        "raw_fp64": raw_bytes / z_raw,
        "raw_su3_fp64": raw_bytes / z_alg,
        "landau_su3_fp64": raw_bytes / z_lg,
        "landau_su3_fp32": raw_bytes / z_lg32,
    },
}
with open("results/01_structure_analysis.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved results/01_structure_analysis.json")
