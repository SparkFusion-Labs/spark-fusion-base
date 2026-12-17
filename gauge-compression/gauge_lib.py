import ctypes
import os
import numpy as np

_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgauge_core.so")
lib = ctypes.CDLL(_LIB_PATH)

c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_int = ctypes.c_int
c_dbl = ctypes.c_double
c_u64 = ctypes.c_uint64
c_char_p = ctypes.c_char_p

lib.set_num_threads.argtypes = [c_int]
lib.load_qdp_to_lex.argtypes = [c_char_p, c_dbl_p, c_int, c_int, c_int, c_int]
lib.load_qdp_to_lex.restype = c_int

lib.su3_to_algebra.argtypes = [c_dbl_p, c_dbl_p, c_int, c_int, c_int, c_int, c_dbl_p]
lib.algebra_to_su3.argtypes = [c_dbl_p, c_dbl_p, c_int, c_int, c_int, c_int]
lib.project_su3_field.argtypes = [c_dbl_p, c_int, c_int, c_int, c_int, c_int]
lib.fix_maximal_tree_gauge.argtypes = [c_dbl_p, c_dbl_p, c_int, c_int, c_int, c_int]
lib.fix_landau_gauge.argtypes = [
    c_dbl_p, c_dbl_p, c_int, c_int, c_int, c_int,
    c_int, c_dbl, c_dbl, c_dbl_p, c_dbl_p, ctypes.POINTER(c_int)
]
lib.wilson_flow_steps.argtypes = [c_dbl_p, c_int, c_int, c_int, c_int, c_int, c_dbl]
lib.compute_observables.argtypes = [c_dbl_p, c_int, c_int, c_int, c_int, c_dbl_p]
lib.compute_wilson_loops.argtypes = [c_dbl_p, c_int, c_int, c_int, c_int, c_int, c_int, c_dbl_p]
lib.compare_fields.argtypes = [c_dbl_p, c_dbl_p, c_int, c_int, c_int, c_int, c_dbl_p]
lib.compute_pion_correlator.argtypes = [
    c_dbl_p, c_int, c_int, c_int, c_int, c_dbl, c_dbl, c_int, c_int, c_dbl_p, ctypes.POINTER(c_int)
]
lib.tethered_uv_heatbath.argtypes = [
    c_dbl_p, c_dbl_p, c_int, c_int, c_int, c_int, c_dbl, c_dbl, c_int, c_u64
]


def set_threads(n=8):
    lib.set_num_threads(n)


def load_qdp(path, L=(32, 32, 32, 32)):
    Lx, Ly, Lz, Lt = L
    V = Lx * Ly * Lz * Lt
    arr = np.empty((4, Lt, Lz, Ly, Lx, 18), dtype=np.float64)
    rc = lib.load_qdp_to_lex(path.encode("utf-8"), arr.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt)
    if rc != 0:
        raise RuntimeError(f"load_qdp_to_lex failed with code {rc} for {path}")
    return arr


def su3_to_algebra(U):
    """Returns A with shape (4, 8, Lt, Lz, Ly, Lx) float64 and max roundtrip Frobenius error."""
    _, Lt, Lz, Ly, Lx, _ = U.shape
    A = np.empty((4, 8, Lt, Lz, Ly, Lx), dtype=np.float64)
    err = c_dbl(0.0)
    lib.su3_to_algebra(U.ctypes.data_as(c_dbl_p), A.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, ctypes.byref(err))
    return A, float(err.value)


def algebra_to_su3(A):
    """Maps A with shape (4, 8, Lt, Lz, Ly, Lx) float64 -> U with shape (4, Lt, Lz, Ly, Lx, 18)."""
    _, _, Lt, Lz, Ly, Lx = A.shape
    A_c = np.ascontiguousarray(A, dtype=np.float64)
    U = np.empty((4, Lt, Lz, Ly, Lx, 18), dtype=np.float64)
    lib.algebra_to_su3(A_c.ctypes.data_as(c_dbl_p), U.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt)
    return U


def project_su3(U, mode=0):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    U_c = np.ascontiguousarray(U, dtype=np.float64)
    lib.project_su3_field(U_c.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, mode)
    return U_c


def fix_maximal_tree(U):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    U_out = np.empty_like(U)
    lib.fix_maximal_tree_gauge(U.ctypes.data_as(c_dbl_p), U_out.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt)
    return U_out


def fix_landau(U, max_sweeps=800, omega=1.7, tol_theta=1e-11):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    U_out = np.empty_like(U)
    F = c_dbl(0.0)
    th = c_dbl(0.0)
    sw = c_int(0)
    lib.fix_landau_gauge(
        U.ctypes.data_as(c_dbl_p), U_out.ctypes.data_as(c_dbl_p),
        Lx, Ly, Lz, Lt, max_sweeps, omega, tol_theta,
        ctypes.byref(F), ctypes.byref(th), ctypes.byref(sw)
    )
    return U_out, float(F.value), float(th.value), int(sw.value)


def compute_obs(U):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    out = np.zeros(12, dtype=np.float64)
    lib.compute_observables(U.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, out.ctypes.data_as(c_dbl_p))
    return {
        "plaq": float(out[0]),
        "rect": float(out[1]),
        "E_plaq": float(out[2]),
        "E_clov": float(out[3]),
        "Q_clov": float(out[4]),
        "ploop_re": float(out[5]),
        "ploop_im": float(out[6]),
        "ploop_abs": float(out[7]),
        "su3_u_err": float(out[8]),
        "su3_det_err": float(out[9]),
    }


def compute_wilson_loops(U, maxR=5, maxT=5):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    W = np.zeros((maxR, maxT), dtype=np.float64)
    lib.compute_wilson_loops(U.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, maxR, maxT, W.ctypes.data_as(c_dbl_p))
    return W


def wilson_flow_curve(U, t_max=2.5, dt=0.05, measure_every=2):
    """Runs Luscher RK3 Wilson flow on a copy of U and records observables + interpolated t0."""
    _, Lt, Lz, Ly, Lx, _ = U.shape
    Uf = np.array(U, copy=True)
    n_total = int(round(t_max / dt))
    curve = []
    obs0 = compute_obs(Uf)
    curve.append({"t": 0.0, "t2E_clov": 0.0, "t2E_plaq": 0.0, **obs0})
    for s in range(0, n_total, measure_every):
        steps = min(measure_every, n_total - s)
        lib.wilson_flow_steps(Uf.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, steps, dt)
        t_cur = (s + steps) * dt
        o = compute_obs(Uf)
        curve.append({
            "t": round(t_cur, 6),
            "t2E_clov": t_cur * t_cur * o["E_clov"],
            "t2E_plaq": t_cur * t_cur * o["E_plaq"],
            **o,
        })
    # Interpolate t0 where t^2 E_clov(t) = 0.3
    t0 = None
    for i in range(1, len(curve)):
        y0, y1 = curve[i - 1]["t2E_clov"], curve[i]["t2E_clov"]
        if y0 <= 0.3 <= y1:
            frac = (0.3 - y0) / (y1 - y0)
            t0 = curve[i - 1]["t"] + frac * (curve[i]["t"] - curve[i - 1]["t"])
            break
    return curve, t0, Uf


def compare_fields(U1, U2):
    _, Lt, Lz, Ly, Lx, _ = U1.shape
    out = np.zeros(4, dtype=np.float64)
    lib.compare_fields(U1.ctypes.data_as(c_dbl_p), U2.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, out.ctypes.data_as(c_dbl_p))
    return {
        "link_rms": float(out[0]),
        "link_max": float(out[1]),
        "plaq_local_rms": float(out[2]),
        "plaq_bias": float(out[3]),
    }


def compute_pion(U, kappa=0.156, tol=1e-8, max_iter=800, n_src=1):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    C = np.zeros(Lt, dtype=np.float64)
    iters = c_int(0)
    lib.compute_pion_correlator(
        U.ctypes.data_as(c_dbl_p), Lx, Ly, Lz, Lt, kappa, tol, max_iter, n_src,
        C.ctypes.data_as(c_dbl_p), ctypes.byref(iters)
    )
    return C, int(iters.value)


def tethered_uv_heatbath(U, U_ref, beta=5.6, lambda_tether=0.0, n_sweeps=1, seed=12345):
    _, Lt, Lz, Ly, Lx, _ = U.shape
    U_out = np.array(U, copy=True)
    ref_ptr = U_ref.ctypes.data_as(c_dbl_p) if U_ref is not None else c_dbl_p()
    lib.tethered_uv_heatbath(
        U_out.ctypes.data_as(c_dbl_p), ref_ptr, Lx, Ly, Lz, Lt,
        beta, lambda_tether, n_sweeps, seed
    )
    return U_out
