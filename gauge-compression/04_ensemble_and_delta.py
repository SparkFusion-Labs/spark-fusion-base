"""
04_ensemble_and_delta.py — Multi-configuration ensemble validation (systematic bias vs variance),
inter-trajectory delta compression (cfg_n vs cfg_{n+10}), and encode/decode throughput benchmarks
across multiple independent chains of the live 32^4 Nf=2 Wilson production campaign (strictly read-only!).
"""
import glob
import json
import os
import time
import numpy as np

import gauge_lib as gl
import gauge_codecs as cdx
import hybrid_codecs as hcdx

gl.set_threads(6)
RAW_BYTES = 4 * (32 ** 4) * 18 * 8
CAMP_ROOT = "/home/vjordan/Code/quda-thermalize-32/campaign-32x4"

# Discover all completed archived configs (read-only!)
cfg_files = sorted(glob.glob(os.path.join(CAMP_ROOT, "chain-*", "configs", "cfg_*.bin")))
print(f"Discovered {len(cfg_files)} archived configs:", flush=True)
for f in cfg_files:
    print(" ", f, flush=True)

# Pick up to 4 independent configs (1 per chain) for ensemble bias vs variance validation
by_chain = {}
for f in cfg_files:
    chain = f.split("/")[-3]
    by_chain.setdefault(chain, []).append(f)

independent_cfgs = [v[0] for k, v in sorted(by_chain.items())][:4]
print(f"\nSelected {len(independent_cfgs)} independent-chain configs for bias/variance study.", flush=True)

# Load ensemble 1D propagator from results/03_hybrid_100x.json (learned ONLY on chain-above-1 -> true out-of-sample test on other chains!)
h3 = json.load(open("results/03_hybrid_100x.json"))
bin_edges = np.array(h3["bin_edges"], dtype=np.float64)
bin_psd = np.array(h3["bin_psd"], dtype=np.float64)

basis = cdx.TransverseBasis4D(L=32)

# Winning representative codecs spanning 4 tiers (16x, 44x, 112x hybrid, 285x hybrid, 400x WF-ZFP):
# We'll test each on EVERY independent chain config using the fixed out-of-sample D(p^2) from chain-above-1!
ensemble_rows = []
landau_cache = {}

for idx_c, path in enumerate(independent_cfgs):
    chain = path.split("/")[-3]
    fname = os.path.basename(path)
    print(f"\n================ [{idx_c+1}/{len(independent_cfgs)}] {chain}/{fname} ================", flush=True)

    t0 = time.time()
    U_raw = gl.load_qdp(path)
    if chain == "chain-above-1" and fname == "cfg_004450.bin" and os.path.exists("cache/U_landau_4450.npy"):
        U_lg = np.load("cache/U_landau_4450.npy")
        A_lg = np.load("cache/A_landau_4450.npy")
        t_lg = 0.0
    else:
        t_l0 = time.time()
        U_lg, F_lg, th_lg, sw_lg = gl.fix_landau(U_raw, max_sweeps=800, omega=1.7, tol_theta=1e-11)
        A_lg, _ = gl.su3_to_algebra(U_lg)
        t_lg = time.time() - t_l0
        print(f"  Landau fixed in {t_lg:.1f}s (sweeps={sw_lg}, F={F_lg:.5f}, theta={th_lg:.2e})", flush=True)

    landau_cache[path] = A_lg
    T_lg, zm_lg = basis.forward(A_lg)

    obs_ref = gl.compute_obs(U_lg)
    W_ref = gl.compute_wilson_loops(U_lg, maxR=4, maxT=4)
    wf_ref, t0_ref, _ = gl.wilson_flow_curve(U_lg, t_max=3.2, dt=0.08, measure_every=5)
    Q24_ref = [r for r in wf_ref if abs(r["t"] - 2.4) < 1e-4][0]["Q_clov"]
    C_ref, _ = gl.compute_pion(U_lg, kappa=0.156, tol=1e-6, max_iter=500, n_src=1)

    def get_mpi(C):
        L = len(C)
        Cf = np.array([C[0]] + [0.5 * (C[t] + C[L - t]) for t in range(1, L // 2)] + [C[L // 2]])
        meffs = []
        for t in range(6, 11):
            if Cf[t] > 0 and Cf[t + 1] > 0 and Cf[t] > Cf[t + 1]:
                r = Cf[t] / Cf[t + 1]
                lo, hi = 1e-4, 3.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if np.cosh(mid * (L // 2 - t)) / np.cosh(mid * (L // 2 - t - 1)) < r:
                        lo = mid
                    else:
                        hi = mid
                meffs.append(0.5 * (lo + hi))
        return float(np.mean(meffs)) if meffs else None

    mpi_ref = get_mpi(C_ref)
    print(f"  REF: plaq={obs_ref['plaq']:.6f}, W33={W_ref[2,2]:.5f}, t0={t0_ref:.5f}, Q(2.4)={Q24_ref:+.4f}, mpi={mpi_ref:.5f}", flush=True)

    tiers = [
        ("T1_Landau_ZFP_tol=0.15", "full", lambda: (lambda ar, nb: (gl.algebra_to_su3(ar), nb))(*cdx.codec_zfp_algebra_zstd(A_lg, tolerance=0.15))),
        ("T2_LandauTrans_CosetE8_s=0.12", "full", lambda: (lambda ar, nb, _: (gl.algebra_to_su3(ar), nb))(*cdx.codec_transverse_spectral(basis, T_lg, zm_lg, step=0.12, p2_cutoff=16.01, use_e8=True, adaptive_weight=0.0))),
        ("T3_Hybrid112x_SpecUV_HB2_b579", "full", lambda: (
            lambda ar, nb, _: (gl.tethered_uv_heatbath(gl.algebra_to_su3(ar), None, beta=5.79, lambda_tether=0.0, n_sweeps=2, seed=700 + idx_c), nb)
        )(*cdx.codec_transverse_spectral(basis, T_lg, zm_lg, step=0.12, p2_cutoff=8.0, use_e8=False, adaptive_weight=0.5, resynth_uv=True, uv_psd_bins=(bin_edges, bin_psd), rng_seed=2000 + idx_c))),
        ("T4_WF1.0_ZFP_tol=1.0_IR103x", "wf1", lambda: cdx.codec_wilson_flow_zfp(U_lg, t_flow=1.0, dt=0.05, zfp_tol=1.0)),
    ]

    for tname, mode, fn in tiers:
        tc0 = time.time()
        U_rec, nb = fn()
        dt_codec = time.time() - tc0
        cr = RAW_BYTES / nb
        if mode == "full":
            o = gl.compute_obs(U_rec)
            W = gl.compute_wilson_loops(U_rec, maxR=4, maxT=4)
            wf, t0_v, _ = gl.wilson_flow_curve(U_rec, t_max=3.2, dt=0.08, measure_every=5)
            Q24 = [r for r in wf if abs(r["t"] - 2.4) < 1e-4][0]["Q_clov"]
            C_pi, it_pi = gl.compute_pion(U_rec, kappa=0.156, tol=1e-6, max_iter=500, n_src=1)
            mpi = get_mpi(C_pi)
            row = {
                "chain": chain, "file": fname, "tier": tname, "CR": round(cr, 2), "codec_sec": round(dt_codec, 2),
                "dPlaq": o["plaq"] - obs_ref["plaq"],
                "dPlaq_pct": 100.0 * (o["plaq"] - obs_ref["plaq"]) / obs_ref["plaq"],
                "dW33_pct": 100.0 * (W[2, 2] - W_ref[2, 2]) / W_ref[2, 2],
                "dt0_pct": 100.0 * (t0_v - t0_ref) / t0_ref if (t0_v and t0_ref) else None,
                "dQ24": Q24 - Q24_ref,
                "dmpi_pct": 100.0 * (mpi - mpi_ref) / mpi_ref if (mpi and mpi_ref) else None,
            }
            print(f"    {tname:30s} | CR={cr:6.1f}x ({dt_codec:4.1f}s) | dP={row['dPlaq_pct']:+5.2f}% | "
                  f"dW33={row['dW33_pct']:+6.2f}% | dt0={row['dt0_pct']:+5.2f}% | dQ={row['dQ24']:+.3f} | dmpi={row['dmpi_pct']:+5.2f}%", flush=True)
        else:
            # Flowed t_flow=1.0 IR archive: integrate remaining 2.24 flow time
            wf_rem, _, _ = gl.wilson_flow_curve(U_rec, t_max=2.24, dt=0.08, measure_every=2)
            t0_v, Q24 = None, None
            for ii in range(1, len(wf_rem)):
                t_e0, t_e1 = 1.0 + wf_rem[ii - 1]["t"], 1.0 + wf_rem[ii]["t"]
                y0, y1 = (t_e0 ** 2) * wf_rem[ii - 1]["E_clov"], (t_e1 ** 2) * wf_rem[ii]["E_clov"]
                if t0_v is None and y0 <= 0.3 <= y1:
                    t0_v = t_e0 + (0.3 - y0) / (y1 - y0) * (t_e1 - t_e0)
                if abs(t_e1 - 2.4) < 0.09:
                    Q24 = wf_rem[ii]["Q_clov"]
            dt0_p = 100.0 * (t0_v - t0_ref) / t0_ref if (t0_v and t0_ref) else None
            dQ_v = (Q24 - Q24_ref) if (Q24 is not None) else None
            row = {
                "chain": chain, "file": fname, "tier": tname, "CR": round(cr, 2), "codec_sec": round(dt_codec, 2),
                "dPlaq": None, "dPlaq_pct": None, "dW33_pct": None,
                "dt0_pct": dt0_p, "dQ24": dQ_v, "dmpi_pct": None,
            }
            print(f"    {tname:30s} | CR={cr:6.1f}x ({dt_codec:4.1f}s) | (flowed IR archive) dt0={dt0_p:+5.2f}% | dQ={dQ_v:+.3f}", flush=True)
        ensemble_rows.append(row)

# Check if any chain has >= 2 consecutive configs (e.g. 4450 and 4460) for Inter-Trajectory Delta Compression!
delta_results = []
for chain, flist in sorted(by_chain.items()):
    if len(flist) >= 2:
        f0, f1 = flist[0], flist[1]
        print(f"\n=== Inter-Trajectory Delta Study: {chain} ({os.path.basename(f0)} -> {os.path.basename(f1)}) ===", flush=True)
        A0 = landau_cache.get(f0)
        if A0 is None:
            U0 = gl.load_qdp(f0)
            U0_lg, _, _, _ = gl.fix_landau(U0, max_sweeps=800, omega=1.7, tol_theta=1e-11)
            A0, _ = gl.su3_to_algebra(U0_lg)
        U1 = gl.load_qdp(f1)
        U1_lg, _, _, _ = gl.fix_landau(U1, max_sweeps=800, omega=1.7, tol_theta=1e-11)
        A1, _ = gl.su3_to_algebra(U1_lg)
        # Note: global SU(3) gauge rotation ambiguity between two Landau-fixed configs! Check mode-by-mode correlation!
        T0, _ = basis.forward(A0)
        T1, _ = basis.forward(A1)
        # Check gauge-invariant power correlation and direct Landau delta variance
        dA = A1 - A0
        ratio_var = float(dA.var() / A1.var())
        # Check IR modes (p^2 <= 2.0) variance ratio
        m_ir = basis.p2 <= 2.0
        ir_ratio = float(np.mean(np.abs(T1[:, :, m_ir] - T0[:, :, m_ir]) ** 2) / np.mean(np.abs(T1[:, :, m_ir]) ** 2))
        print(f"  Full var(A1-A0)/var(A1) = {ratio_var:.3f} (2.0 = uncorrelated, <1.0 = compressible delta!)")
        print(f"  IR (p2<=2) var(T1-T0)/var(T1) = {ir_ratio:.3f}")
        delta_results.append({"chain": chain, "f0": os.path.basename(f0), "f1": os.path.basename(f1),
                              "full_var_ratio": ratio_var, "ir_var_ratio": ir_ratio})
        break

# Aggregate ensemble bias & std per tier
tier_summary = {}
for tname in sorted(set(r["tier"] for r in ensemble_rows)):
    sub = [r for r in ensemble_rows if r["tier"] == tname]
    def stats(key):
        vals = [x[key] for x in sub if x[key] is not None]
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}
    tier_summary[tname] = {
        "CR_mean": float(np.mean([x["CR"] for x in sub])),
        "codec_sec_mean": float(np.mean([x["codec_sec"] for x in sub])),
        "dPlaq_pct": stats("dPlaq_pct"),
        "dW33_pct": stats("dW33_pct"),
        "dt0_pct": stats("dt0_pct"),
        "dQ24": stats("dQ24"),
        "dmpi_pct": stats("dmpi_pct"),
    }

with open("results/04_ensemble_validation.json", "w") as f:
    json.dump({"configs_used": independent_cfgs, "rows": ensemble_rows, "tier_summary": tier_summary, "delta": delta_results}, f, indent=2)
print("\n=== Ensemble Summary (Mean Bias ± Std across independent chains) ===", flush=True)
print(json.dumps(tier_summary, indent=2), flush=True)
