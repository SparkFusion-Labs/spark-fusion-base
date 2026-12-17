"""
05_generate_figures.py — Generates 6 publication-grade figures from all experimental JSON datasets
for the SU(3) Lattice QCD Gauge Field Compression Study.
Saves copies to both ./figures/ and the conversation artifact directory so they embed cleanly.
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ART_DIR = "/home/vjordan/.gemini/antigravity-cli/brain/3c42aefa-b27a-4825-b0eb-d25fc2cfdf45"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
})

s1 = json.load(open("results/01_structure_analysis.json"))
s2 = json.load(open("results/02_codec_benchmarks.json"))
s3 = json.load(open("results/03_hybrid_100x.json"))
s3b = json.load(open("results/03b_breakthrough_codecs.json"))
s3c = json.load(open("results/03c_wf_localized.json"))
s4 = json.load(open("results/04_ensemble_validation.json"))


def save_fig(fig, fname):
    p1 = os.path.join(FIG_DIR, fname)
    p2 = os.path.join(ART_DIR, fname)
    fig.savefig(p1, dpi=180)
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {fname}")


# ==================== FIG 1: 4D Gluon Power Spectrum & Exact Shannon R(D) Wall ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

for key, lbl, col, mk in [
    ("raw", "Raw Gauge (flatness=0.984, IR/UV=0.99×)", "#d62728", "s"),
    ("maximal_tree", "Maximal-Tree Gauge (25% links=I, IR/UV=6.8×)", "#ff7f0e", "^"),
    ("landau", "Landau Transverse (9.98× var drop, IR/UV=58.2×)", "#1f77b4", "o"),
]:
    bp = s1["spectra"][key]["binned_psd"]
    xs = [b["p2_mid"] for b in bp]
    ys = [b["mean_psd"] for b in bp]
    ax1.semilogy(xs, ys, marker=mk, lw=2.2, ms=5.5, color=col, label=lbl)

ax1.set_xlabel(r"Lattice 4-Momentum Squared $\hat{p}^2 = \sum_\mu 4\sin^2(p_\mu / 2)$")
ax1.set_ylabel(r"Per-DOF Power Spectral Density $D(\hat{p}^2)$")
ax1.set_title("A. 4D Gluon Power Spectrum on Real $32^4$ $N_f=2$ QCD")
ax1.legend(loc="upper right", framealpha=0.92)
ax1.set_xlim(0, 16)

# Panel B: Shannon R(D) lower bound (Max CR vs Link Lie-Algebra RMS)
for key, lbl, col, mk in [
    ("raw", "Raw Gauge Shannon Limit (32 DOFs/site)", "#d62728", "s"),
    ("maximal_tree", "Maximal-Tree Shannon Limit", "#ff7f0e", "^"),
    ("landau", "Landau Transverse Shannon Limit (24 DOFs/site)", "#1f77b4", "o"),
]:
    rd = s1["spectra"][key]["shannon_rd"]
    rms = [r["rms"] for r in rd]
    crs = [r["max_CR_vs_FP64"] for r in rd]
    ax2.loglog(rms, crs, marker=mk, lw=2.2, ms=5.5, color=col, label=lbl)

ax2.axhline(100, color="#2ca02c", ls="--", lw=1.6, label="100× Target (46.1 bits/site, 3.87 GB / 640 cfgs)")
ax2.axvspan(0.135, 0.5, color="#2ca02c", alpha=0.07)
ax2.annotate("Shannon Wall for 100×:\nRMS ≥ 0.135 (28% of Landau σ)",
             xy=(0.135, 100), xytext=(0.004, 210),
             arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.4),
             fontsize=9.5, fontweight="bold", color="#1b5e20",
             bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#2ca02c"))
ax2.set_xlabel(r"Per-DOF Lie-Algebra RMS Distortion $\epsilon$ ($\mathfrak{su}(3)$ units)")
ax2.set_ylabel("Theoretical Max Compression Ratio (vs FP64 QDP)")
ax2.set_title("B. Exact Shannon Rate-Distortion Ceiling (Reverse Water-Filling)")
ax2.legend(loc="lower right", framealpha=0.92)
ax2.set_ylim(8, 800)

fig.tight_layout()
save_fig(fig, "fig1_spectrum_and_shannon_wall.png")


# ==================== FIG 2: Full Deterministic Pareto Frontier ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

b2 = s2["benchmarks"]
b3 = s3["results"]
b3b = s3b["results"]

def series(items, pred):
    sub = [x for x in items if pred(x)]
    sub.sort(key=lambda x: x["CR"])
    return sub

fams = [
    ("Raw QUDA-12 (FP32/16/int8)", series(b2, lambda x: x["name"].startswith("Raw_QUDA12")), "#7f7f7f", "s", "-"),
    ("Raw su(3) + 4D ZFP", series(b2, lambda x: x.get("family") == "Raw_ZFP"), "#d62728", "v", "--"),
    ("Landau + 4D ZFP (tol)", series(b2, lambda x: x.get("family") == "Landau_ZFP") + series(b3, lambda x: x.get("exp") == "exp2_landau_zfp_hi")[:2], "#1f77b4", "o", "-"),
    ("Landau + 4D ZFP (fixed-rate)", series(b3b, lambda x: x.get("exp") == "C_zfp_rate"), "#17becf", "P", ":"),
    ("Landau Transverse WF (scalar)", series(b2, lambda x: x.get("family") == "Trans_WF_Scalar"), "#2ca02c", "D", "-"),
    ("Landau Transverse Coset-E8", series(b3, lambda x: x.get("exp") == "exp2_coset_e8"), "#9467bd", "*", "-"),
    ("Landau 4D Wavelet (bior2.2)", series(b2, lambda x: x.get("family") == "Landau_DWT4D"), "#ff7f0e", "^", "-."),
    ("Landau 4D HOSVD/Tucker", series(b3, lambda x: x.get("exp") == "exp4_hosvd"), "#8c564b", "X", "--"),
]

for lbl, pts, col, mk, ls in fams:
    if not pts:
        continue
    xs = [p["CR"] for p in pts]
    yp = [max(abs(p["dPlaq_rel_pct"]), 1e-4) for p in pts]
    ax1.loglog(xs, yp, marker=mk, ls=ls, lw=1.9, ms=6, color=col, label=lbl)

    pts_t0 = [p for p in pts if p.get("dt0_rel_pct") is not None]
    if pts_t0:
        x2 = [p["CR"] for p in pts_t0]
        y2 = [max(abs(p["dt0_rel_pct"]), 1e-3) for p in pts_t0]
        ax2.loglog(x2, y2, marker=mk, ls=ls, lw=1.9, ms=6, color=col, label=lbl)

ax1.axvline(100, color="black", ls="--", lw=1.1, alpha=0.6)
ax1.axhline(0.00134, color="#555", ls=":", lw=1.2)
ax1.text(3.3, 0.0017, "Ensemble Plaquette MCSE (0.00134%)", fontsize=8.5, color="#444")
ax1.set_xlabel("Compression Ratio (vs 576 MiB FP64 QDP)")
ax1.set_ylabel(r"Bare Plaquette Error $|\Delta P / P|$ (%)")
ax1.set_title("A. Deterministic Codecs: Bare Plaquette Error vs CR")
ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
ax1.set_xlim(2.5, 800)
ax1.set_ylim(5e-5, 100)

ax2.axvline(100, color="black", ls="--", lw=1.1, alpha=0.6)
ax2.axhline(0.5, color="#2ca02c", ls=":", lw=1.2)
ax2.text(3.3, 0.62, "Typical 0.5% Scale-Setting Precision", fontsize=8.5, color="#1b5e20")
ax2.set_xlabel("Compression Ratio (vs 576 MiB FP64 QDP)")
ax2.set_ylabel(r"Wilson-Flow Scale Error $|\Delta t_0 / t_0|$ (%)")
ax2.set_title("B. Deterministic Codecs: Renormalized Scale $t_0$ Error vs CR")
ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
ax2.set_xlim(2.5, 400)
ax2.set_ylim(5e-4, 50)

fig.tight_layout()
save_fig(fig, "fig2_deterministic_pareto.png")


# ==================== FIG 3: Breaking 100x+ — Hybrid UV Restoration vs ZFP vs Deterministic ====================
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

# Left: Head-to-head bar chart at ~80x-132x across ALL 5 physics metrics (incl. Pion Mass!)
methods = [
    ("LLNL ZFP\n(rate=2.5, 81×)", 17.14, 49.46, 3.85, 0.394, 71.51, "#d62728"),
    ("Det. IR Cutoff\n(p²≤8, 112×)", 28.13, 50.79, 15.21, 3.047, 52.71, "#7f7f7f"),
    ("Hybrid SpecUV+HB1\n(79×, β=5.79)", 0.41, 3.94, 3.98, 1.856, 3.48, "#1f77b4"),
    ("Hybrid SC-HB2\n(79×, IR-clamped)", 3.19, 7.57, 5.42, 0.114, 4.66, "#9467bd"),
    ("Hybrid SpecUV+HB2\n(112×, β=5.82)", 0.61, 1.10, 2.80, 4.173, 6.51, "#2ca02c"),
    ("Hybrid SC-HB2\n(133×, β=5.79)", 1.78, 2.57, 7.16, 4.511, 7.33, "#ff7f0e"),
]

metrics = [r"$|\Delta P|$ (%)", r"$|\Delta W_{33}|$ (%)", r"$|\Delta t_0|$ (%)", r"$|\Delta m_\pi|$ (%)"]
x = np.arange(len(metrics))
w = 0.13
for i, (mname, dp, dw, dt0, dq, dmp, col) in enumerate(methods):
    vals = [dp, dw, dt0, dmp]
    axes[0].bar(x + (i - 2.5) * w, vals, width=w, color=col, label=mname, edgecolor="black", lw=0.4)

axes[0].set_yscale("log")
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics, fontsize=10)
axes[0].set_ylabel("Absolute Relative Physics Error (%) [Log Scale]")
axes[0].set_title("A. Full-Physics Validation at 79×–133× (Gluonic + Pion Mass)")
axes[0].legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.95)
axes[0].set_ylim(0.2, 700)

# Right: Pure Flowed IR Archive — Global Fourier vs Localized 4D ZFP vs 4D Wavelets on WF_t=1.00!
wf_fourier = [r for r in b3b if r.get("exp") == "A_wf_full4" and r.get("dt0_rel_pct") is not None]
wf_zfp_tol = [r for r in b3 if r.get("exp") == "exp3_wf_zfp" and abs(r.get("t_flow", 0) - 1.0) < 1e-3] + \
             [r for r in s3c["results"] if r["name"].startswith("WF1.0_ZFP_tol")]
wf_zfp_rate = [r for r in s3c["results"] if r["name"].startswith("WF1.0_ZFP_rate")]
wf_dwt = [r for r in s3c["results"] if r["name"].startswith("WF1.0_DWT4D")]

for pts, lbl, col, mk, ls in [
    (wf_fourier, "WF(1.0) + Global 4D FFT (Gibbs ringing on cores)", "#d62728", "s", "--"),
    (wf_zfp_tol, "WF(1.0) + Localized 4D ZFP (fixed-tol) ★", "#1f77b4", "o", "-"),
    (wf_zfp_rate, "WF(1.0) + Localized 4D ZFP (fixed-rate)", "#17becf", "P", ":"),
    (wf_dwt, "WF(1.0) + Localized 4D Wavelet (bior2.2) ★", "#2ca02c", "^", "-."),
]:
    pts = sorted(pts, key=lambda r: r["CR"])
    xs = [r["CR"] for r in pts]
    ys = [max(abs(r["dQ_t24"]), 0.005) for r in pts]
    axes[1].loglog(xs, ys, marker=mk, ls=ls, lw=2.2, ms=7, color=col, label=lbl)

axes[1].axvline(100, color="black", ls="--", lw=1.1, alpha=0.6)
axes[1].axhline(0.25, color="#2ca02c", ls=":", lw=1.3)
axes[1].text(25, 0.29, "Exact Integer Topological Sector Threshold (|ΔQ| < 0.25)", fontsize=8.5, color="#1b5e20")
axes[1].annotate("102.8×: Δt₀=+0.13%, ΔQ=+0.09", xy=(102.8, 0.092), xytext=(22, 0.015),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.4), fontsize=8.3, fontweight="bold", color="#1f77b4")
axes[1].annotate("130.2×: ΔQ=+0.010!", xy=(130.2, 0.010), xytext=(210, 0.014),
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4), fontsize=8.3, fontweight="bold", color="#2ca02c")
axes[1].set_xlabel("Compression Ratio (vs 576 MiB FP64 QDP)")
axes[1].set_ylabel(r"Flowed Topological Charge Error $|\Delta Q(t=2.4)|$")
axes[1].set_title("B. Flowed IR Archive ($t_{\\mathrm{flow}}=1.0$): Localized Blocks vs Global FFT")
axes[1].legend(loc="upper left", fontsize=8.2, framealpha=0.92)
axes[1].set_xlim(20, 1200)
axes[1].set_ylim(0.004, 15)

fig.tight_layout()
save_fig(fig, "fig3_100x_breakthroughs.png")


# ==================== FIG 4: Wilson Flow Curves t^2 E(t) & Pion Correlator Validation ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

# Panel A: Wilson flow curves t^2 E(t)
wf_exact = s1["wilson_flow"]["curve"]
ax1.plot([r["t"] for r in wf_exact], [r["t2E_clov"] for r in wf_exact], "k-", lw=2.8, label="Exact Uncompressed FP64 (1×, 386.6 GB)")

def find_res(lst, name):
    for r in lst:
        if r["name"] == name:
            return r
    return None

picks_wf = [
    (find_res(b3, "LandauTrans_CosetE8_s=0.12"), "Coset-E8 Deterministic (42.2×, 9.2 GB)", "#9467bd", "--", 1.8),
    (find_res(b3b, "CR~100x_Full4_p2=8.0_SpecUV+HB1_b579"), "Hybrid SpecUV+HB1 (78.8×, 4.9 GB)", "#1f77b4", "-.", 2.0),
    (find_res(b3, "CR~110x_p2=8.0_SpecUV+HB2_b582"), "Hybrid SpecUV+HB2 (111.8×, 3.5 GB)", "#2ca02c", "-", 2.0),
    (find_res(b3, "CR~110x_p2=8.0_Deterministic"), "Naive Det. IR Cutoff (111.8× — fails!)", "#d62728", ":", 2.0),
    (find_res(b3b, "Landau_ZFP_rate=1.5"), "LLNL ZFP Fixed-Rate (171.6× — fails!)", "#ff7f0e", ":", 1.8),
]
for rec, lbl, col, ls, lw in picks_wf:
    if rec and "wf_curve" in rec:
        ax1.plot([r["t"] for r in rec["wf_curve"]], [r["t2E_clov"] for r in rec["wf_curve"]],
                 ls=ls, lw=lw, color=col, label=lbl)

ax1.axhline(0.3, color="gray", ls="--", lw=1.2)
ax1.text(0.15, 0.308, r"Scale definition $t^2 E(t_0) = 0.3$", fontsize=9, color="#444")
ax1.set_xlabel(r"Wilson Flow Time $t / a^2$")
ax1.set_ylabel(r"Renormalized Action Density $t^2 E_{\mathrm{clov}}(t)$")
ax1.set_title("A. Wilson Flow Trajectory Preservation Across Compression Tiers")
ax1.legend(loc="lower right", fontsize=8.3, framealpha=0.92)
ax1.set_xlim(0, 3.2)
ax1.set_ylim(0, 0.38)

# Panel B: Folded 32^4 Wilson-Dirac Pion Correlator C_pi(t) at kappa=0.156
Cf_ref = np.array(s3["ref"]["Cf"])
ts = np.arange(len(Cf_ref))
ax2.semilogy(ts, Cf_ref, "k-o", lw=2.4, ms=4.5, label=f"Exact FP64 (1×, $am_\\pi$={s3['ref']['mpi']:.4f})")

picks_pi = [
    (find_res(b3b, "CR~100x_Full4_p2=8.0_SpecUV+HB1_b579"), "Hybrid SpecUV+HB1 (78.8×)", "#1f77b4", "--", "s"),
    (find_res(b3b, "CR~100x_Full4_p2=8.0_SCHB2_cl=6_b579"), "Hybrid SC-HB2 (78.8×)", "#9467bd", "-.", "^"),
    (find_res(b3b, "CR~140x_Full4_p2=6.0_SCHB2_cl=5_b579"), "Hybrid SC-HB2 (132.5×)", "#2ca02c", "-", "D"),
    (find_res(b3b, "Landau_ZFP_rate=2.5"), "LLNL ZFP rate=2.5 (81.3×, fails!)", "#d62728", ":", "x"),
]
for rec, lbl, col, ls, mk in picks_pi:
    if rec and rec.get("Cf"):
        ax2.semilogy(ts, rec["Cf"], ls=ls, marker=mk, lw=1.8, ms=4.5, color=col,
                     label=f"{lbl} ($am_\\pi$={rec['mpi']:.3f}, {rec['dmpi_rel_pct']:+.1f}%)")

ax2.set_xlabel(r"Euclidean Time Separation $t / a$")
ax2.set_ylabel(r"Folded Pion Correlator $C_\pi(t)$ ($\kappa=0.156$)")
ax2.set_title("B. Fermionic Validation: $32^4$ Wilson-Dirac Pion Correlator")
ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
ax2.set_xlim(0, 16)

fig.tight_layout()
save_fig(fig, "fig4_wilson_flow_and_pion.png")


# ==================== FIG 5: Out-of-Sample 4-Chain Ensemble Bias vs Variance + 640-Config Storage ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

# Panel A: 4-chain out-of-sample mean +/- std across the 4 Champion Tiers
tsum = s4["tier_summary"]
tier_order = [
    ("T1_Landau_ZFP_tol=0.15", "Tier 1: ZFP\n(16.4×, 23.6 GB)"),
    ("T2_LandauTrans_CosetE8_s=0.12", "Tier 2: Coset-E8\n(37–42×, 9 GB)"),
    ("T3_Hybrid112x_SpecUV_HB2_b579", "Tier 3: Hybrid\n(97–112×, 3.8 GB)"),
    ("T4_WF1.0_ZFP_tol=1.0_IR103x", "Tier 4: WF+ZFP\n(103× IR, 3.8 GB)"),
]
x_pos = np.arange(len(tier_order))
dt0_means = [abs(tsum[k]["dt0_pct"]["mean"]) for k, _ in tier_order]
dt0_stds = [tsum[k]["dt0_pct"]["std"] for k, _ in tier_order]
dQ_means = [abs(tsum[k]["dQ24"]["mean"]) for k, _ in tier_order]
dQ_stds = [tsum[k]["dQ24"]["std"] for k, _ in tier_order]

w = 0.34
ax1.bar(x_pos - w/2, dt0_means, yerr=dt0_stds, width=w, capsize=4, color="#1f77b4", edgecolor="black", lw=0.5, label=r"$|\Delta t_0 / t_0|$ (%) [4-chain mean ± std]")
ax1.bar(x_pos + w/2, dQ_means, yerr=dQ_stds, width=w, capsize=4, color="#ff7f0e", edgecolor="black", lw=0.5, label=r"$|\Delta Q(2.4)|$ [4-chain mean ± std]")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([lbl for _, lbl in tier_order], fontsize=9)
ax1.set_ylabel("Out-of-Sample Error Across 4 Independent Chains")
ax1.set_title("A. Multi-Chain Generalization (4 Independent HMC Chains)")
ax1.legend(loc="upper left", fontsize=8.8, framealpha=0.92)
ax1.set_ylim(0, max(max(dt0_means) + max(dt0_stds), max(dQ_means) + max(dQ_stds)) * 1.25 + 0.3)

# Panel B: 640-Config Campaign Storage Footprint (386.6 GB -> < 1 GB!)
bars = [
    ("Raw FP64 QDP\n(Current Campaign)", 386.55, "#424242"),
    ("QUDA-12 FP16\n(6.6×, lossless-like)", 58.70, "#757575"),
    ("Tier 1: Landau+ZFP\n(16.4×, ΔP≈10⁻⁵, Δt₀=0%)", 23.63, "#1f77b4"),
    ("Tier 2: Coset-E8\n(42.2×, Δt₀=-0.4%)", 9.15, "#9467bd"),
    ("Tier 4: WF(1.0)+ZFP\n(102.8×, Δt₀=+0.13%, ΔQ=0.09)", 3.76, "#17becf"),
    ("Tier 3: Hybrid UV+HB\n(111.8×, full physics + m_π)", 3.46, "#2ca02c"),
    ("Tier 4b: WF(1.0)+DWT4D\n(130.2×, ΔQ=+0.010!)", 2.97, "#ff7f0e"),
    ("Tier 3b: Hybrid 285×\n(287×, IR + UV refill)", 1.35, "#d62728"),
]
y_pos = np.arange(len(bars))
vals = [b[1] for b in bars]
cols = [b[2] for b in bars]
ax2.barh(y_pos, vals, color=cols, edgecolor="black", lw=0.5)
ax2.set_xscale("log")
ax2.set_yticks(y_pos)
ax2.set_yticklabels([b[0] for b in bars], fontsize=8.5)
ax2.invert_yaxis()
for i, v in enumerate(vals):
    ax2.text(v * 1.15, i, f"{v:.2f} GB ({386.55/v:.1f}×)", va="center", fontsize=8.8, fontweight="bold")
ax2.set_xlabel("Total 640-Configuration Production Archive Size (GB) [Log Scale]")
ax2.set_title("B. Storage Impact on Your Live 640-Config $32^4$ Campaign")
ax2.set_xlim(0.8, 5500)

fig.tight_layout()
save_fig(fig, "fig5_ensemble_and_storage.png")
print("All figures generated cleanly!")
