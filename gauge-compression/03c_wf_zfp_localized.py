"""
03c_wf_zfp_localized.py — Verifying our spatial-localization discovery on Wilson-flowed gauge fields:
Localized 4D ZFP (fixed-rate & high-tol) + 4D Wavelets on WF_t=1.00 vs global Fourier truncation!
"""
import json
import numpy as np
import gauge_lib as gl
import gauge_codecs as cdx

gl.set_threads(6)
RAW_BYTES = 4 * (32 ** 4) * 18 * 8
U_lg = np.load("cache/U_landau_4450.npy")
h3 = json.load(open("results/03_hybrid_100x.json"))
Q24_ref = h3["ref"]["Q_t24"]
t0_exact = 2.55884

t_flow = 1.00
Uf = np.array(U_lg, copy=True)
gl.lib.wilson_flow_steps(Uf.ctypes.data_as(gl.c_dbl_p), 32, 32, 32, 32, 20, 0.05)
Uf_lg, F_f, th_f, sw_f = gl.fix_landau(Uf, max_sweeps=300, omega=1.7, tol_theta=1e-11)
Af, _ = gl.su3_to_algebra(Uf_lg)
print(f"WF t=1.0 Landau: F={F_f:.6f}, theta={th_f:.2e}, Af_std={Af.std():.5f}, Af_max={np.abs(Af).max():.4f}", flush=True)

rows = []

def eval_wf_comp(name, Af_r, nb):
    Uf_r = gl.algebra_to_su3(Af_r)
    wf_rem, _, _ = gl.wilson_flow_curve(Uf_r, t_max=2.24, dt=0.08, measure_every=2)
    t0_eff, Q24_eff = None, None
    for i in range(1, len(wf_rem)):
        t_e0 = t_flow + wf_rem[i - 1]["t"]
        t_e1 = t_flow + wf_rem[i]["t"]
        y0 = (t_e0 ** 2) * wf_rem[i - 1]["E_clov"]
        y1 = (t_e1 ** 2) * wf_rem[i]["E_clov"]
        if t0_eff is None and y0 <= 0.3 <= y1:
            t0_eff = t_e0 + (0.3 - y0) / (y1 - y0) * (t_e1 - t_e0)
        if abs(t_e1 - 2.4) < 0.09:
            Q24_eff = wf_rem[i]["Q_clov"]
    cr = RAW_BYTES / nb
    dt0_pct = 100.0 * (t0_eff - t0_exact) / t0_exact if t0_eff is not None else None
    dQ = (Q24_eff - Q24_ref) if Q24_eff is not None else None
    t0_s = f"{t0_eff:.5f} ({dt0_pct:+.3f}%)" if t0_eff is not None else "N/A"
    q_s = f"{Q24_eff:+.4f} (dQ={dQ:+.4f})" if Q24_eff is not None else "N/A"
    print(f"  {name:34s} | CR={cr:6.1f}x ({nb*640/1e9:4.2f}GB) | t0_eff={t0_s} | Q(2.4)={q_s}", flush=True)
    rows.append({
        "name": name, "bytes": int(nb), "archive_640_gb": round(nb * 640 / 1e9, 3),
        "CR": round(cr, 2), "bits_per_site": round(nb * 8.0 / 32**4, 2),
        "t0_eff": t0_eff, "dt0_rel_pct": dt0_pct, "Q_t24": Q24_eff, "dQ_t24": dQ,
    })

print("\n=== WF_t=1.00 + Localized 4D ZFP (Tol & Fixed-Rate) ===", flush=True)
for tol in [0.5, 1.0, 2.0]:
    Af_r, nb = cdx.codec_zfp_algebra_zstd(Af, tolerance=tol)
    eval_wf_comp(f"WF1.0_ZFP_tol={tol:g}", Af_r, nb)

for rate in [2.0, 1.0, 0.5, 0.25]:
    Af_r, nb = cdx.codec_zfp_algebra_zstd(Af, rate=rate)
    eval_wf_comp(f"WF1.0_ZFP_rate={rate:g}", Af_r, nb)

print("\n=== WF_t=1.00 + Localized 4D Wavelet (bior2.2) ===", flush=True)
for step in [0.05, 0.15, 0.35]:
    Af_r, nb = cdx.codec_wavelet_4d(Af, step=step, wavelet="bior2.2", level=3)
    eval_wf_comp(f"WF1.0_DWT4D_s={step:g}", Af_r, nb)

with open("results/03c_wf_localized.json", "w") as f:
    json.dump({"results": rows}, f, indent=2)
print("\nSaved results/03c_wf_localized.json", flush=True)
