"""
06_calibrate_0001pct.py — Precision ZFP tolerance calibration around 0.001% (1e-5 relative)
accuracy for BOTH ZFP champs:
  1. Flowed IR Champ: WF(t=1.0) + Landau + su(3) + 4D ZFP + Zstd (exact matched dt=0.05 reference!)
  2. Full-Physics Champ: Unflowed Landau + su(3) + 4D ZFP + Zstd (bare P, W33, t0, Q, AND pion mass a*m_pi!)
"""
import json
import time
import numpy as np
import gauge_lib as gl
import gauge_codecs as cdx

gl.set_threads(6)
RAW_BYTES = 4 * (32 ** 4) * 18 * 8
CFG_PATH = "/home/vjordan/Code/quda-thermalize-32/campaign-32x4/chain-above-1/configs/cfg_004450.bin"

print("=== Loading cfg_004450.bin & Landau-fixing ===", flush=True)
U_raw = gl.load_qdp(CFG_PATH)
U_lg, F_lg, th_lg, sw_lg = gl.fix_landau(U_raw, max_sweeps=800, omega=1.7, tol_theta=1e-11)
A_lg, _ = gl.su3_to_algebra(U_lg)
print(f"Landau fixed: sweeps={sw_lg}, F={F_lg:.6f}, theta={th_lg:.2e}", flush=True)

# Helper: exact matched-step Wilson flow from t_start to t_end with dt=0.05
def flow_t0_Q(U_start, t_start=0.0, t_end=2.75, dt=0.05):
    Uf = np.array(U_start, copy=True)
    n_steps = int(round((t_end - t_start) / dt))
    # Only measure near t=2.40 and t=2.50..2.70 to make it blazing fast!
    t_cur = t_start
    prev_t, prev_y = t_start, (t_start ** 2) * gl.compute_obs(Uf)["E_clov"] if t_start > 0 else 0.0
    t0_val = None
    Q24_val = None
    E24_val = None
    for s in range(1, n_steps + 1):
        gl.lib.wilson_flow_steps(Uf.ctypes.data_as(gl.c_dbl_p), 32, 32, 32, 32, 1, dt)
        t_cur = t_start + s * dt
        if abs(t_cur - 2.40) < 1e-4 or (t_cur >= 2.49 and t_cur <= 2.71):
            o = gl.compute_obs(Uf)
            y = (t_cur ** 2) * o["E_clov"]
            if abs(t_cur - 2.40) < 1e-4:
                Q24_val = o["Q_clov"]
                E24_val = y
            if t0_val is None and prev_y <= 0.3 <= y and prev_t >= 2.39:
                t0_val = prev_t + (0.3 - prev_y) / (y - prev_y) * (t_cur - prev_t)
            prev_t, prev_y = t_cur, y
    return t0_val, E24_val, Q24_val


# ==============================================================================
# PART 1: WF(t=1.0) + Landau + 4D ZFP + Zstd Calibration (Exact matched dt=0.05!)
# ==============================================================================
print("\n=== PART 1: Flowed IR Champ — WF(t=1.0) + Landau + 4D ZFP + Zstd ===", flush=True)
Uf1 = np.array(U_lg, copy=True)
gl.lib.wilson_flow_steps(Uf1.ctypes.data_as(gl.c_dbl_p), 32, 32, 32, 32, 20, 0.05)
Uf1_lg, F1, th1, sw1 = gl.fix_landau(Uf1, max_sweeps=300, omega=1.7, tol_theta=1e-11)
Af1, _ = gl.su3_to_algebra(Uf1_lg)
obs_wf1_ref = gl.compute_obs(Uf1_lg)
t0_wf1_ref, E24_wf1_ref, Q24_wf1_ref = flow_t0_Q(Uf1_lg, t_start=1.0, t_end=2.70, dt=0.05)
print(f"WF1.0 EXACT REF (dt=0.05): plaq(1.0)={obs_wf1_ref['plaq']:.8f}, t0={t0_wf1_ref:.7f}, "
      f"t2E(2.4)={E24_wf1_ref:.7f}, Q(2.4)={Q24_wf1_ref:+.6f}", flush=True)

wf1_rows = []
for tol in [0.005, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0]:
    Af_r, nb = cdx.codec_zfp_algebra_zstd(Af1, tolerance=tol)
    Uf_r = gl.algebra_to_su3(Af_r)
    o = gl.compute_obs(Uf_r)
    t0_v, E24_v, Q24_v = flow_t0_Q(Uf_r, t_start=1.0, t_end=2.70, dt=0.05)
    cr = RAW_BYTES / nb
    dp_pct = 100.0 * (o["plaq"] - obs_wf1_ref["plaq"]) / obs_wf1_ref["plaq"]
    dt0_pct = 100.0 * (t0_v - t0_wf1_ref) / t0_wf1_ref
    dE_pct = 100.0 * (E24_v - E24_wf1_ref) / E24_wf1_ref
    dQ = Q24_v - Q24_wf1_ref
    row = {
        "tol": tol, "CR": round(cr, 2), "bits_per_site": round(nb * 8.0 / 32**4, 2),
        "archive_640_gb": round(nb * 640 / 1e9, 3),
        "dPlaq1_pct": dp_pct, "dt0_pct": dt0_pct, "dt2E24_pct": dE_pct, "dQ24": dQ,
    }
    wf1_rows.append(row)
    print(f"  WF1.0_ZFP tol={tol:<6g} | CR={cr:6.2f}x ({row['archive_640_gb']:5.2f}GB, {row['bits_per_site']:5.1f}b/s) | "
          f"dP(1.0)={dp_pct:+.5f}% | dt0={dt0_pct:+.5f}% | dt2E(2.4)={dE_pct:+.5f}% | dQ={dQ:+.5f}", flush=True)


# ==============================================================================
# PART 2: Unflowed Full-Physics Champ — Landau + 4D ZFP + Zstd (incl. Pion Mass!)
# ==============================================================================
print("\n=== PART 2: Unflowed Full-Physics Champ — Landau + 4D ZFP + Zstd ===", flush=True)
obs_ref = gl.compute_obs(U_lg)
t0_ref, E24_ref, Q24_ref = flow_t0_Q(U_lg, t_start=0.0, t_end=2.70, dt=0.05)

def get_mpi(U):
    C, iters = gl.compute_pion(U, kappa=0.156, tol=1e-7, max_iter=600, n_src=1)
    L = len(C)
    Cf = np.array([C[0]] + [0.5 * (C[t] + C[L - t]) for t in range(1, L // 2)] + [C[L // 2]])
    meffs = []
    for t in range(6, 11):
        r = Cf[t] / Cf[t + 1]
        lo, hi = 1e-4, 3.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if np.cosh(mid * (L // 2 - t)) / np.cosh(mid * (L // 2 - t - 1)) < r:
                lo = mid
            else:
                hi = mid
        meffs.append(0.5 * (lo + hi))
    return float(np.mean(meffs)), iters

mpi_ref, it_ref = get_mpi(U_lg)
print(f"UNFLOWED REF: plaq={obs_ref['plaq']:.8f}, t0={t0_ref:.7f}, Q(2.4)={Q24_ref:+.6f}, mpi={mpi_ref:.7f} (it={it_ref})", flush=True)

full_rows = []
for tol in [0.005, 0.02, 0.05, 0.10, 0.15, 0.35]:
    A_r, nb = cdx.codec_zfp_algebra_zstd(A_lg, tolerance=tol)
    U_r = gl.algebra_to_su3(A_r)
    o = gl.compute_obs(U_r)
    t0_v, E24_v, Q24_v = flow_t0_Q(U_r, t_start=0.0, t_end=2.70, dt=0.05)
    mpi_v, it_v = get_mpi(U_r)
    cr = RAW_BYTES / nb
    dp_pct = 100.0 * (o["plaq"] - obs_ref["plaq"]) / obs_ref["plaq"]
    dt0_pct = 100.0 * (t0_v - t0_ref) / t0_ref
    dE_pct = 100.0 * (E24_v - E24_ref) / E24_ref
    dQ = Q24_v - Q24_ref
    dmpi_pct = 100.0 * (mpi_v - mpi_ref) / mpi_ref
    row = {
        "tol": tol, "CR": round(cr, 2), "bits_per_site": round(nb * 8.0 / 32**4, 2),
        "archive_640_gb": round(nb * 640 / 1e9, 3),
        "dPlaq_pct": dp_pct, "dt0_pct": dt0_pct, "dt2E24_pct": dE_pct, "dQ24": dQ, "dmpi_pct": dmpi_pct,
    }
    full_rows.append(row)
    print(f"  Landau_ZFP tol={tol:<5g} | CR={cr:6.2f}x ({row['archive_640_gb']:5.2f}GB, {row['bits_per_site']:5.1f}b/s) | "
          f"dP={dp_pct:+.5f}% | dt0={dt0_pct:+.5f}% | dQ={dQ:+.5f} | dmpi={dmpi_pct:+.5f}%", flush=True)

with open("results/06_calibrate_0001pct.json", "w") as f:
    json.dump({"wf1": wf1_rows, "unflowed": full_rows}, f, indent=2)
print("\nSaved results/06_calibrate_0001pct.json", flush=True)
