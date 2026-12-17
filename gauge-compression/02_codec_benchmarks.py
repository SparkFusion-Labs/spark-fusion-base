"""
02_codec_benchmarks.py — Systematic Pareto-frontier benchmark of 6 deterministic lossy
compression architectures on the real 32^4 Nf=2 Wilson dynamical SU(3) gauge field.
Measures Compression Ratio (up to 500x+) against full short- and long-distance QCD physics:
  - Plaquette, Rectangle, Polyakov loop
  - Wilson loops W(R,T) up to 4x4 & Creutz ratios
  - Exact Luscher RK3 Wilson flow: t^2 E(t), scale t0, and flowed topological charge Q(t=2.0)
"""
import json
import os
import time
import numpy as np

import gauge_lib as gl
import gauge_codecs as cdx

gl.set_threads(6)
RAW_BYTES = 4 * (32 ** 4) * 18 * 8  # 603,979,776 bytes = 576 MiB
CFG_PATH = "/home/vjordan/Code/quda-thermalize-32/campaign-32x4/chain-above-1/configs/cfg_004450.bin"

print("=== Loading reference 32^4 config & cached Landau gauge field ===")
U_raw = gl.load_qdp(CFG_PATH)
U_lg = np.load("cache/U_landau_4450.npy")
A_lg = np.load("cache/A_landau_4450.npy")
A_raw, _ = gl.su3_to_algebra(U_raw)

# Compute reference physics (Luscher RK3 Wilson flow to t=3.2 with dt=0.08 -> 40 steps, brackets t0~2.56 cleanly!)
obs_ref = gl.compute_obs(U_lg)
W_ref = gl.compute_wilson_loops(U_lg, maxR=4, maxT=4)
wf_ref, t0_ref, _ = gl.wilson_flow_curve(U_lg, t_max=3.2, dt=0.08, measure_every=5)
Q2_ref = [r for r in wf_ref if abs(r["t"] - 2.4) < 1e-4][0]["Q_clov"]
t2E2_ref = [r for r in wf_ref if abs(r["t"] - 2.4) < 1e-4][0]["t2E_clov"]
print(f"REF: plaq={obs_ref['plaq']:.6f}, rect={obs_ref['rect']:.6f}, W(3,3)={W_ref[2,2]:.6f}, "
      f"t0={t0_ref:.5f}, Q(t=2.4)={Q2_ref:+.4f}, t2E(2.4)={t2E2_ref:.5f}")


def eval_physics(name, U_rec, comp_bytes, U_cmp, extra=None):
    cr = RAW_BYTES / comp_bytes
    bps = (comp_bytes * 8.0) / (32 ** 4)
    o = gl.compute_obs(U_rec)
    cmp_m = gl.compare_fields(U_cmp, U_rec)
    W = gl.compute_wilson_loops(U_rec, maxR=4, maxT=4)
    wf, t0, _ = gl.wilson_flow_curve(U_rec, t_max=3.2, dt=0.08, measure_every=5)
    r2 = [r for r in wf if abs(r["t"] - 2.4) < 1e-4][0]
    Q2 = r2["Q_clov"]
    t2E2 = r2["t2E_clov"]

    res = {
        "name": name,
        "bytes": int(comp_bytes),
        "mib": round(comp_bytes / 1024**2, 3),
        "archive_640_gb": round(comp_bytes * 640 / 1e9, 3),
        "CR": round(cr, 2),
        "bits_per_site": round(bps, 2),
        "link_rms": cmp_m["link_rms"],
        "plaq_local_rms": cmp_m["plaq_local_rms"],
        "plaq": o["plaq"],
        "dPlaq": o["plaq"] - obs_ref["plaq"],
        "dPlaq_rel_pct": 100.0 * (o["plaq"] - obs_ref["plaq"]) / obs_ref["plaq"],
        "rect": o["rect"],
        "dRect_rel_pct": 100.0 * (o["rect"] - obs_ref["rect"]) / obs_ref["rect"],
        "ploop_abs": o["ploop_abs"],
        "dPloop_abs": o["ploop_abs"] - obs_ref["ploop_abs"],
        "W22": float(W[1, 1]),
        "dW22_rel_pct": float(100.0 * (W[1, 1] - W_ref[1, 1]) / W_ref[1, 1]),
        "W33": float(W[2, 2]),
        "dW33_rel_pct": float(100.0 * (W[2, 2] - W_ref[2, 2]) / W_ref[2, 2]),
        "W44": float(W[3, 3]),
        "dW44_rel_pct": float(100.0 * (W[3, 3] - W_ref[3, 3]) / W_ref[3, 3]),
        "t0": t0,
        "dt0_rel_pct": (100.0 * (t0 - t0_ref) / t0_ref) if (t0 is not None and t0_ref is not None) else None,
        "t2E_t2": t2E2,
        "dt2E_t2_rel_pct": 100.0 * (t2E2 - t2E2_ref) / t2E2_ref,
        "Q_t0": o["Q_clov"],
        "Q_t2": Q2,
        "dQ_t2": Q2 - Q2_ref,
        "su3_u_err": o["su3_u_err"],
    }
    if extra:
        res.update(extra)
    dt0_s = f"{res['dt0_rel_pct']:+6.2f}%" if res["dt0_rel_pct"] is not None else "   N/A "
    print(f"  {name:34s} | CR={cr:6.1f}x ({bps:6.1f} b/s, {res['archive_640_gb']:5.2f}GB) | "
          f"dP={res['dPlaq']:+.2e} ({res['dPlaq_rel_pct']:+5.2f}%) | "
          f"dW33={res['dW33_rel_pct']:+6.2f}% | dt0={dt0_s} | dQ(2.4)={res['dQ_t2']:+.3f}", flush=True)
    return res


def save_ckpt(results, trans_proj_rms=None):
    with open("results/02_codec_benchmarks.json", "w") as f:
        json.dump({"ref": {"obs": obs_ref, "W": W_ref.tolist(), "t0": t0_ref, "Q_t24": Q2_ref, "t2E_t24": t2E2_ref},
                   "trans_proj_rms": trans_proj_rms,
                   "benchmarks": results}, f, indent=2)


results = []

print("\n=== Family A: Raw Gauge Baselines (QUDA 12-param & Raw su(3) + 4D ZFP) ===")
for bits in [32, 16, 8]:
    U_r, nb = cdx.codec_quda_12param(U_raw, bits=bits)
    results.append(eval_physics(f"Raw_QUDA12_{bits}bit", U_r, nb, U_raw))

for tol in [1e-2, 1e-1, 0.5, 1.5]:
    A_r, nb = cdx.codec_zfp_algebra_zstd(A_raw, tolerance=tol)
    U_r = gl.algebra_to_su3(A_r)
    results.append(eval_physics(f"Raw_su3_ZFP_tol={tol:g}", U_r, nb, U_raw, {"family": "Raw_ZFP", "tol": tol}))
save_ckpt(results)

print("\n=== Family B1: Landau Gauge + su(3) + 4D ZFP + Zstd ===", flush=True)
for tol in [1e-3, 1e-2, 5e-2, 0.15, 0.35, 0.7, 1.2, 2.0]:
    A_r, nb = cdx.codec_zfp_algebra_zstd(A_lg, tolerance=tol)
    U_r = gl.algebra_to_su3(A_r)
    results.append(eval_physics(f"Landau_ZFP_tol={tol:g}", U_r, nb, U_lg, {"family": "Landau_ZFP", "tol": tol}))
save_ckpt(results)

print("\n=== Family B2: Landau Transverse Momentum-Space (24 DOFs/site) — Scalar Water-Filling ===", flush=True)
t_b = time.time()
basis = cdx.TransverseBasis4D(L=32)
T_lg, zm_lg = basis.forward(A_lg)
# Check exact reconstruction error of Landau transverse projection alone (no quant!)
A_trans_exact = basis.inverse(T_lg, zm_lg)
trans_proj_rms = float(np.sqrt(np.mean((A_lg - A_trans_exact) ** 2)))
print(f"  [Transverse basis built & transformed in {time.time()-t_b:.2f}s | exact longitudinal drop RMS = {trans_proj_rms:.3e}]", flush=True)
# Also evaluate the EXACT unquantized transverse projection physics!
U_trans_exact = gl.algebra_to_su3(A_trans_exact)
results.append(eval_physics("LandauTrans_Exact_NoQuant", U_trans_exact, RAW_BYTES // 3, U_lg, {"family": "Trans_Exact"}))

# Sweep uniform spectral step (alpha=0: exact reverse water-filling MSE optimal!)
for step in [0.02, 0.05, 0.12, 0.25, 0.45, 0.70, 1.00, 1.40]:
    A_r, nb, meta = cdx.codec_transverse_spectral(basis, T_lg, zm_lg, step=step, p2_cutoff=16.01, use_e8=False, adaptive_weight=0.0)
    U_r = gl.algebra_to_su3(A_r)
    results.append(eval_physics(f"LandauTrans_WF_step={step:g}", U_r, nb, U_lg, {"family": "Trans_WF_Scalar", "step": step, **meta}))
save_ckpt(results, trans_proj_rms)

print("\n=== Family B3: Landau Transverse Momentum-Space + E8 Lattice Vector Quantization ===", flush=True)
for step in [0.05, 0.15, 0.35, 0.65, 1.00, 1.50]:
    A_r, nb, meta = cdx.codec_transverse_spectral(basis, T_lg, zm_lg, step=step, p2_cutoff=16.01, use_e8=True, adaptive_weight=0.0)
    U_r = gl.algebra_to_su3(A_r)
    results.append(eval_physics(f"LandauTrans_E8_step={step:g}", U_r, nb, U_lg, {"family": "Trans_WF_E8", "step": step, **meta}))
save_ckpt(results, trans_proj_rms)

print("\n=== Family B4: Landau Transverse IR-Weighted (alpha=0.5) + Hard p^2 Cutoff (50x - 500x) ===", flush=True)
for (p2c, step, alpha) in [
    (10.0, 0.10, 0.5),
    (8.0,  0.12, 0.5),
    (6.0,  0.10, 0.5),
    (4.5,  0.08, 0.5),
    (3.0,  0.08, 0.5),
    (2.0,  0.06, 0.5),
    (1.2,  0.05, 0.5),
]:
    A_r, nb, meta = cdx.codec_transverse_spectral(basis, T_lg, zm_lg, step=step, p2_cutoff=p2c, use_e8=False, adaptive_weight=alpha)
    U_r = gl.algebra_to_su3(A_r)
    results.append(eval_physics(f"LandauTrans_IR_p2={p2c:g}_s={step:g}", U_r, nb, U_lg,
                                {"family": "Trans_IR_Cutoff", "p2_cutoff": p2c, "step": step, "alpha": alpha, **meta}))
save_ckpt(results, trans_proj_rms)

print("\n=== Family B5: Landau 4D Multilevel Wavelets (bior2.2) ===", flush=True)
for step in [0.05, 0.15, 0.35, 0.70, 1.20]:
    A_r, nb = cdx.codec_wavelet_4d(A_lg, step=step, wavelet="bior2.2", level=3)
    U_r = gl.algebra_to_su3(A_r)
    results.append(eval_physics(f"Landau_DWT4D_bior22_s={step:g}", U_r, nb, U_lg, {"family": "Landau_DWT4D", "step": step}))

save_ckpt(results, trans_proj_rms)
print(f"\nSaved {len(results)} benchmark operating points to results/02_codec_benchmarks.json", flush=True)
