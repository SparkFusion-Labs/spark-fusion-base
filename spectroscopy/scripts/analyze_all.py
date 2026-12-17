#!/usr/bin/env python3
"""
Rigorous Lattice QCD Scale Determination (Wilson Gradient Flow: t0, w0, Q)
and Meson Spectroscopy (pi, rho, PCAC quark mass, bare f_pi) Analysis Suite.

Features:
  - Per-chain & combined Madras-Sokal / Gamma-method autocorrelation analysis
  - Block jackknife (block sizes B = 1, 2, 4, 8 + leave-one-chain-out)
  - Inter-chain consistency checks (4 independent HMC chains: 2 cold, 2 hot)
  - Gradient flow t0/a^2, sqrt(t0)/a, w0/a (Clover & Plaquette, spatial/temporal isotropy)
  - Topological charge Q(t0) distribution & topological susceptibility chi_t
  - Fully correlated chi^2 fits for C_PP, C_AP, C_VV, 2-state cross-checks,
    systematic fit-window scans + AIC model averaging
  - Simultaneous jackknife propagation for dimensionless products (sqrt(t0)*m_pi, w0*m_pi, m_pi/m_rho)
  - Publication-quality multi-panel figures
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HBAR_C_MEV_FM = 197.3269804

# Reference physical scales (fm)
REF_SCALES = {
    "Nf2_ALPHA_CLS_2013": {
        "label": "Nf=2 ALPHA/CLS (Bruno & Sommer 2013)",
        "sqrt_t0_fm": 0.1535, "sqrt_t0_err": 0.0012,
        "w0_fm": 0.1757, "w0_err": 0.0013,
    },
    "Nf2p1_FLAG_2024": {
        "label": "Nf=2+1 FLAG 2024",
        "sqrt_t0_fm": 0.14464, "sqrt_t0_err": 0.00087,
        "w0_fm": 0.17355, "w0_err": 0.00092,
    },
}


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dedup_and_sort(rows, key_fn=lambda r: (r["chain_id"], r["trajectory"])):
    seen = {}
    for r in rows:
        seen[key_fn(r)] = r
    return [seen[k] for k in sorted(seen.keys())]


def gamma_autocorr(chains_dict):
    """Wolff Gamma-method / Madras-Sokal integrated autocorrelation time across independent chains.
    chains_dict: {chain_id: 1D np.array of time-ordered measurements}
    Returns (mean, err_naive, err_gamma, tau_int, tau_int_err, W_opt).
    """
    all_vals = np.concatenate([v for v in chains_dict.values() if len(v) > 0])
    N = len(all_vals)
    mean = float(np.mean(all_vals))
    if N < 4:
        return mean, float(np.std(all_vals, ddof=1) / np.sqrt(max(1, N))), np.nan, 0.5, np.nan, 0

    # Pool autocovariance Gamma(t) across chains using global mean
    max_len = max(len(v) for v in chains_dict.values())
    max_lag = max(1, max_len // 2)
    Gamma = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        num = 0.0
        den = 0
        for v in chains_dict.values():
            if len(v) > lag:
                dv = v - mean
                num += float(np.dot(dv[:len(v) - lag], dv[lag:]))
                den += len(v) - lag
        Gamma[lag] = num / den if den > 0 else 0.0

    c0 = Gamma[0]
    err_naive = math.sqrt(max(0.0, c0) / N)
    if c0 <= 0:
        return mean, 0.0, 0.0, 0.5, 0.0, 0

    rho = Gamma / c0
    # Madras-Sokal automatic windowing (S = 1.5, Wolff 2004 Eq. 52)
    S = 1.5
    tau_int = 0.5
    W_opt = 0
    for W in range(1, max_lag + 1):
        tau_int = 0.5 + float(np.sum(rho[1:W + 1]))
        if tau_int <= 0.5:
            gW = -1.0
        else:
            tau = S / math.log((2.0 * tau_int + 1.0) / (2.0 * tau_int - 1.0))
            gW = math.exp(-W / tau) - tau / math.sqrt(W * N)
        W_opt = W
        if gW < 0:
            break
    tau_int = max(0.5, 0.5 + float(np.sum(rho[1:W_opt + 1])))
    # Bias correction (1 + (2W+1)/N)
    C_F = Gamma[0] + 2.0 * float(np.sum(Gamma[1:W_opt + 1]))
    C_F = max(C_F, Gamma[0])
    err_gamma = math.sqrt(C_F / N)
    tau_int_err = tau_int * math.sqrt(2.0 * (2.0 * W_opt + 1.0) / N)
    return mean, err_naive, err_gamma, tau_int, tau_int_err, W_opt


def make_jackknife_blocks(rows, block_size=1):
    """Build contiguous trajectory blocks within each chain, then concatenate blocks across chains.
    Returns list of index arrays (each block is a list of indices into rows).
    """
    by_chain = defaultdict(list)
    for idx, r in enumerate(rows):
        by_chain[r["chain_id"]].append((r["trajectory"], idx))
    blocks = []
    for cid in sorted(by_chain.keys()):
        items = [idx for _, idx in sorted(by_chain[cid])]
        n_full = len(items) // block_size
        for b in range(n_full):
            blocks.append(items[b * block_size:(b + 1) * block_size])
        # If remainder >= block_size/2, keep as final block; otherwise merge into last block if exists
        rem = items[n_full * block_size:]
        if rem:
            if not blocks or len(rem) >= max(1, block_size // 2):
                blocks.append(rem)
            else:
                blocks[-1].extend(rem)
    return blocks


def jackknife_mean_err(vals):
    """Standard leave-one-block-out jackknife estimate (mean, std_err) from array of jackknife replicates."""
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    if n <= 1:
        return float(vals[0]) if n == 1 else np.nan, np.nan
    m = float(np.mean(vals))
    err = math.sqrt((n - 1.0) / n * float(np.sum((vals - m) ** 2)))
    return m, err


def extract_wflow_scales(t, E):
    """From ensemble-averaged E(t), extract (t0, sqrt_t0, w0sq, w0, w0_over_sqrt_t0) via CubicSpline."""
    y = (t ** 2) * E
    cs = CubicSpline(t, y)
    i0 = np.where(y >= 0.3)[0]
    if len(i0) == 0 or i0[0] == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    k0 = int(i0[0])
    t0 = float(brentq(lambda x: float(cs(x)) - 0.3, t[k0 - 1], t[k0]))
    W = t * cs(t, 1)
    iw = np.where(W >= 0.3)[0]
    if len(iw) == 0 or iw[0] == 0:
        return t0, math.sqrt(t0), np.nan, np.nan, np.nan
    kw = int(iw[0])
    w0sq = float(brentq(lambda x: float(x * cs(x, 1)) - 0.3, t[kw - 1], t[kw]))
    return t0, math.sqrt(t0), w0sq, math.sqrt(w0sq), math.sqrt(w0sq / t0)


def fold_sym(C):
    """Fold periodic symmetric correlator C[0..T-1] -> C_f[0..T/2]."""
    T = C.shape[-1]
    out = np.empty(C.shape[:-1] + (T // 2 + 1,), dtype=float)
    out[..., 0] = C[..., 0]
    for t in range(1, T // 2):
        out[..., t] = 0.5 * (C[..., t] + C[..., T - t])
    out[..., T // 2] = C[..., T // 2]
    return out


def fold_antisym(C):
    """Fold periodic antisymmetric correlator C_AP[0..T-1] -> C_f[0..T/2]."""
    T = C.shape[-1]
    out = np.empty(C.shape[:-1] + (T // 2 + 1,), dtype=float)
    out[..., 0] = 0.0
    for t in range(1, T // 2):
        out[..., t] = 0.5 * (C[..., t] - C[..., T - t])
    out[..., T // 2] = 0.0
    return out


def cosh_meff(C_f, T):
    """Exact cosh effective mass meff[t] for t=0..T/2-1."""
    meff = np.full(T // 2, np.nan)
    for t in range(T // 2):
        if C_f[t] <= 0 or C_f[t + 1] <= 0:
            continue
        ratio = C_f[t] / C_f[t + 1]
        if ratio <= 1.0:
            continue
        try:
            meff[t] = brentq(
                lambda m: math.cosh(m * (T / 2 - t)) / math.cosh(m * (T / 2 - (t + 1))) - ratio,
                1e-5, 5.0
            )
        except Exception:
            meff[t] = np.nan
    return meff


def pcac_meff(C_pp_f, C_ap_f):
    """Symmetric derivative PCAC mass m_PCAC(t) = (C_AP(t+1) - C_AP(t-1)) / (4 C_PP(t)) for t=1..T/2-1."""
    n = len(C_pp_f)
    out = np.full(n, np.nan)
    for t in range(1, n - 1):
        if C_pp_f[t] != 0:
            out[t] = (C_ap_f[t + 1] - C_ap_f[t - 1]) / (4.0 * C_pp_f[t])
    return out


def fit_cosh_1state(t_fit, y_mean, cov_inv, T, m_init=0.45):
    """Fit y(t) = A * cosh(m * (t - T/2)) using weighted/correlated chi^2.
    For fixed m, optimal A(m) is exact linear least squares! Reduces to 1D minimization in m.
    """
    t_fit = np.asarray(t_fit, dtype=float)
    halfT = T / 2.0

    def profile_chi2(m):
        if m <= 1e-4 or m > 4.0:
            return 1e30
        b = np.cosh(m * (t_fit - halfT))
        Cb = cov_inv @ b
        denom = float(b @ Cb)
        if denom <= 0:
            return 1e30
        A = float(y_mean @ Cb) / denom
        r = y_mean - A * b
        return float(r @ (cov_inv @ r))

    res = minimize(lambda x: profile_chi2(x[0]), [m_init], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 2000})
    m_opt = float(res.x[0])
    b = np.cosh(m_opt * (t_fit - halfT))
    Cb = cov_inv @ b
    A_opt = float(y_mean @ Cb) / float(b @ Cb)
    r = y_mean - A_opt * b
    chi2 = float(r @ (cov_inv @ r))
    return m_opt, A_opt, chi2


def fit_cosh_2state(t_fit, y_mean, cov_inv, T, m0_init=0.45, dm_init=0.5):
    """Fit y(t) = A0 * cosh(m0*(t - T/2)) + A1 * cosh((m0+dm)*(t - T/2)) with linear elimination of (A0, A1)."""
    t_fit = np.asarray(t_fit, dtype=float)
    halfT = T / 2.0

    def profile_chi2(params):
        m0, dm = params
        if m0 <= 0.05 or m0 > 2.5 or dm <= 0.05 or dm > 3.5:
            return 1e30
        B = np.column_stack([np.cosh(m0 * (t_fit - halfT)),
                             np.cosh((m0 + dm) * (t_fit - halfT))])
        M = B.T @ cov_inv @ B
        try:
            A = np.linalg.solve(M, B.T @ cov_inv @ y_mean)
        except np.linalg.LinAlgError:
            return 1e30
        if A[0] <= 0 or A[1] < 0:
            return 1e30
        r = y_mean - B @ A
        return float(r @ (cov_inv @ r))

    res = minimize(profile_chi2, [m0_init, dm_init], method="Nelder-Mead",
                   options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000})
    m0, dm = float(res.x[0]), float(res.x[1])
    B = np.column_stack([np.cosh(m0 * (t_fit - halfT)),
                         np.cosh((m0 + dm) * (t_fit - halfT))])
    A = np.linalg.solve(B.T @ cov_inv @ B, B.T @ cov_inv @ y_mean)
    r = y_mean - B @ A
    chi2 = float(r @ (cov_inv @ r))
    return m0, m0 + dm, float(A[0]), float(A[1]), chi2


def build_block_means(data_arr, blocks):
    """Given data_arr shape (N_cfg, ...), return block means shape (N_blk, ...)."""
    return np.array([np.mean(data_arr[blk], axis=0) for blk in blocks], dtype=float)


def jackknife_replicates_from_blocks(blk_means):
    """Given block means shape (N_blk, ...), return leave-one-block-out means shape (N_blk, ...)."""
    nb = len(blk_means)
    tot = np.sum(blk_means, axis=0)
    return np.array([(tot - blk_means[i]) / (nb - 1) for i in range(nb)], dtype=float)


def safe_cov_inv(blk_means_sub, correlated=True, diag_shrink=0.0):
    """Compute covariance matrix of the mean of blocks, and its inverse."""
    nb = len(blk_means_sub)
    cov_blk = np.cov(blk_means_sub, rowvar=False, ddof=1)
    if cov_blk.ndim == 0:
        cov_blk = np.array([[float(cov_blk)]])
    cov_mean = cov_blk / nb
    if not correlated:
        cov_use = np.diag(np.diag(cov_mean))
    else:
        if diag_shrink > 0:
            cov_use = (1.0 - diag_shrink) * cov_mean + diag_shrink * np.diag(np.diag(cov_mean))
        else:
            cov_use = cov_mean
    # Check condition number
    eigs = np.linalg.eigvalsh(cov_use)
    cond = float(eigs[-1] / max(eigs[0], 1e-300))
    cov_inv = np.linalg.inv(cov_use)
    return cov_use, cov_inv, cond


def run_analysis(wflow_path, pion_path, out_json, fig_dir, source_type="z4wall", block_size=2):
    out_json = Path(out_json)
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ------------------------------------------------------------------
    # 1. GRADIENT FLOW ANALYSIS
    # ------------------------------------------------------------------
    wf_rows = dedup_and_sort(load_jsonl(wflow_path)) if wflow_path and Path(wflow_path).exists() else []
    print(f"\n================ GRADIENT FLOW ({len(wf_rows)} configs) ================")

    wf_by_key = {}
    if wf_rows:
        t_grid = np.array(wf_rows[0]["t"], dtype=float)
        Ec_all = np.array([r["E_clov"] for r in wf_rows], dtype=float)
        Ecs_all = np.array([r["E_clov_s"] for r in wf_rows], dtype=float)
        Ect_all = np.array([r["E_clov_t"] for r in wf_rows], dtype=float)
        Ep_all = np.array([r["E_plaq"] for r in wf_rows], dtype=float)
        Q_all = np.array([r["qcharge"] for r in wf_rows], dtype=float)
        plaq0_all = np.array([r["plaq"] for r in wf_rows], dtype=float)
        for idx, r in enumerate(wf_rows):
            wf_by_key[(r["chain_id"], r["trajectory"])] = idx

        chains_wf = sorted(set(r["chain_id"] for r in wf_rows))
        chain_counts_wf = {c: sum(1 for r in wf_rows if r["chain_id"] == c) for c in chains_wf}
        print("Configs per chain:", chain_counts_wf)

        # Autocorrelation check on E_clov near t0 (~2.5) and Q(t~2.5) and plaq0
        idx_t25 = int(np.argmin(np.abs(t_grid - 2.5)))
        autocorr_wf = {}
        for name, arr in [
            ("plaq_t0", plaq0_all),
            (f"E_clov(t={t_grid[idx_t25]:.2f})", Ec_all[:, idx_t25]),
            (f"E_plaq(t={t_grid[idx_t25]:.2f})", Ep_all[:, idx_t25]),
            (f"Q(t={t_grid[idx_t25]:.2f})", Q_all[:, idx_t25]),
            (f"Q^2(t={t_grid[idx_t25]:.2f})", Q_all[:, idx_t25] ** 2),
        ]:
            cdict = defaultdict(list)
            for idx, r in enumerate(wf_rows):
                cdict[r["chain_id"]].append(arr[idx])
            cdict = {k: np.array(v) for k, v in cdict.items()}
            m, en, eg, ti, tie, W = gamma_autocorr(cdict)
            autocorr_wf[name] = dict(mean=m, err_naive=en, err_gamma=eg, tau_int_steps=ti, tau_int_err=tie, W=W)
            print(f"  Gamma autocorr {name:20s}: mean={m:+.6f} err_naive={en:.2e} err_gamma={eg:.2e} tau_int={ti:.2f}±{tie:.2f} (W={W})")

        # Block size stability scan for t0 and w0 (Clover & Plaquette)
        block_scan_wf = {}
        for bs in [1, 2, 4, 8]:
            blks = make_jackknife_blocks(wf_rows, block_size=bs)
            if len(blks) < 4:
                continue
            Ec_jk = jackknife_replicates_from_blocks(build_block_means(Ec_all, blks))
            Ep_jk = jackknife_replicates_from_blocks(build_block_means(Ep_all, blks))
            res_c = np.array([extract_wflow_scales(t_grid, Ec_jk[i]) for i in range(len(blks))])
            res_p = np.array([extract_wflow_scales(t_grid, Ep_jk[i]) for i in range(len(blks))])
            block_scan_wf[str(bs)] = {
                "n_blocks": len(blks),
                "clov_t0": jackknife_mean_err(res_c[:, 0]),
                "clov_sqrt_t0": jackknife_mean_err(res_c[:, 1]),
                "clov_w0": jackknife_mean_err(res_c[:, 3]),
                "clov_w0_over_st0": jackknife_mean_err(res_c[:, 4]),
                "plaq_t0": jackknife_mean_err(res_p[:, 0]),
                "plaq_sqrt_t0": jackknife_mean_err(res_p[:, 1]),
                "plaq_w0": jackknife_mean_err(res_p[:, 3]),
                "plaq_w0_over_st0": jackknife_mean_err(res_p[:, 4]),
            }
            c_t0 = block_scan_wf[str(bs)]["clov_t0"]
            c_w0 = block_scan_wf[str(bs)]["clov_w0"]
            print(f"  Block B={bs} (Nblk={len(blks):3d}): t0_clov={c_t0[0]:.5f}±{c_t0[1]:.5f}  w0_clov={c_w0[0]:.5f}±{c_w0[1]:.5f}")

        # Primary block size
        use_bs = block_size if str(block_size) in block_scan_wf else 1
        blks_wf = make_jackknife_blocks(wf_rows, block_size=use_bs)
        Ec_mean = np.mean(Ec_all, axis=0)
        Ep_mean = np.mean(Ep_all, axis=0)
        Ec_jk = jackknife_replicates_from_blocks(build_block_means(Ec_all, blks_wf))
        Ep_jk = jackknife_replicates_from_blocks(build_block_means(Ep_all, blks_wf))
        Ecs_jk = jackknife_replicates_from_blocks(build_block_means(Ecs_all, blks_wf))
        Ect_jk = jackknife_replicates_from_blocks(build_block_means(Ect_all, blks_wf))

        # Full-sample central values + jackknife errors
        c_full = extract_wflow_scales(t_grid, Ec_mean)
        p_full = extract_wflow_scales(t_grid, Ep_mean)
        res_c_jk = np.array([extract_wflow_scales(t_grid, Ec_jk[i]) for i in range(len(blks_wf))])
        res_p_jk = np.array([extract_wflow_scales(t_grid, Ep_jk[i]) for i in range(len(blks_wf))])

        # Spatial vs Temporal isotropy check at t0
        iso_diff_jk = (Ecs_jk[:, idx_t25] - Ect_jk[:, idx_t25]) / (0.5 * (Ecs_jk[:, idx_t25] + Ect_jk[:, idx_t25]))
        iso_m, iso_e = jackknife_mean_err(iso_diff_jk)
        print(f"  Isotropy (E_s - E_t)/E_avg at t={t_grid[idx_t25]:.2f}: {iso_m:+.5f} ± {iso_e:.5f} ({abs(iso_m)/max(iso_e,1e-12):.2f} sigma)")

        # Leave-one-chain-out & per-chain breakdown
        per_chain_wf = {}
        for cid in chains_wf:
            sub = [idx for idx, r in enumerate(wf_rows) if r["chain_id"] == cid]
            c_m = extract_wflow_scales(t_grid, np.mean(Ec_all[sub], axis=0))
            p_m = extract_wflow_scales(t_grid, np.mean(Ep_all[sub], axis=0))
            # Per-chain error with block_size=use_bs
            sub_rows = [wf_rows[idx] for idx in sub]
            sblks = make_jackknife_blocks(sub_rows, block_size=min(use_bs, max(1, len(sub) // 4)))
            s_jk = jackknife_replicates_from_blocks(build_block_means(Ec_all[sub], sblks))
            s_res = np.array([extract_wflow_scales(t_grid, s_jk[i]) for i in range(len(sblks))])
            per_chain_wf[cid] = {
                "n": len(sub),
                "clov_t0": [c_m[0], jackknife_mean_err(s_res[:, 0])[1]],
                "clov_sqrt_t0": [c_m[1], jackknife_mean_err(s_res[:, 1])[1]],
                "clov_w0": [c_m[3], jackknife_mean_err(s_res[:, 3])[1]],
                "plaq_t0": p_m[0],
                "plaq_w0": p_m[3],
                "Q_mean_t0": float(np.mean(Q_all[sub, idx_t25])),
                "Q_std_t0": float(np.std(Q_all[sub, idx_t25], ddof=1)),
            }
            print(f"  Chain {cid:14s} (n={len(sub):3d}): t0_clov={c_m[0]:.5f}±{per_chain_wf[cid]['clov_t0'][1]:.5f}  "
                  f"w0_clov={c_m[3]:.5f}±{per_chain_wf[cid]['clov_w0'][1]:.5f}  <Q(t0)>={per_chain_wf[cid]['Q_mean_t0']:+.2f} (std={per_chain_wf[cid]['Q_std_t0']:.2f})")

        # Leave-one-chain-out jackknife (4 completely independent chains!)
        if len(chains_wf) >= 2:
            c_loco = []
            for cid in chains_wf:
                sub = [idx for idx, r in enumerate(wf_rows) if r["chain_id"] != cid]
                c_loco.append(extract_wflow_scales(t_grid, np.mean(Ec_all[sub], axis=0)))
            c_loco = np.array(c_loco)
            loco_t0 = jackknife_mean_err(c_loco[:, 0])
            loco_st0 = jackknife_mean_err(c_loco[:, 1])
            loco_w0 = jackknife_mean_err(c_loco[:, 3])
            print(f"  4-chain LOCO jackknife: t0_clov={loco_t0[0]:.5f}±{loco_t0[1]:.5f}  sqrt(t0)={loco_st0[0]:.5f}±{loco_st0[1]:.5f}  w0_clov={loco_w0[0]:.5f}±{loco_w0[1]:.5f}")
        else:
            loco_t0 = loco_st0 = loco_w0 = (np.nan, np.nan)

        # Topological charge & susceptibility at t ~ t0
        Q_t0 = Q_all[:, idx_t25]
        Q_blk = build_block_means(Q_t0, blks_wf)
        Q2_blk = build_block_means(Q_t0 ** 2, blks_wf)
        Q_jk = jackknife_replicates_from_blocks(Q_blk)
        Q2_jk = jackknife_replicates_from_blocks(Q2_blk)
        Q_mean, Q_err = jackknife_mean_err(Q_jk)
        V = 32.0 ** 4
        chi_t_jk = (Q2_jk - Q_jk ** 2) / V
        chi_t_m, chi_t_e = jackknife_mean_err(chi_t_jk)
        t0sq_chi_jk = (res_c_jk[:, 0] ** 2) * chi_t_jk
        t0sq_chi_m, t0sq_chi_e = jackknife_mean_err(t0sq_chi_jk)
        print(f"  Topology at t={t_grid[idx_t25]:.2f}: <Q>={Q_mean:+.3f}±{Q_err:.3f}, <Q^2>={np.mean(Q_t0**2):.2f}, "
              f"a^4 chi_t = {chi_t_m:.3e}±{chi_t_e:.3e}, t0^2 chi_t = {t0sq_chi_m:.4e}±{t0sq_chi_e:.4e}")

        # Physical lattice spacing conversions
        st0_c_m, st0_c_e = c_full[1], jackknife_mean_err(res_c_jk[:, 1])[1]
        t0_c_m, t0_c_e = c_full[0], jackknife_mean_err(res_c_jk[:, 0])[1]
        w0_c_m, w0_c_e = c_full[3], jackknife_mean_err(res_c_jk[:, 3])[1]
        rat_c_m, rat_c_e = c_full[4], jackknife_mean_err(res_c_jk[:, 4])[1]

        st0_p_m, st0_p_e = p_full[1], jackknife_mean_err(res_p_jk[:, 1])[1]
        t0_p_m, t0_p_e = p_full[0], jackknife_mean_err(res_p_jk[:, 0])[1]
        w0_p_m, w0_p_e = p_full[3], jackknife_mean_err(res_p_jk[:, 3])[1]
        rat_p_m, rat_p_e = p_full[4], jackknife_mean_err(res_p_jk[:, 4])[1]

        scale_conversions = {}
        print("\n  Physical Lattice Spacing Conversions:")
        for rk, ref in REF_SCALES.items():
            a_t0_c = ref["sqrt_t0_fm"] / st0_c_m
            a_t0_c_stat = a_t0_c * (st0_c_e / st0_c_m)
            a_t0_c_ref = a_t0_c * (ref["sqrt_t0_err"] / ref["sqrt_t0_fm"])
            a_w0_c = ref["w0_fm"] / w0_c_m
            a_w0_c_stat = a_w0_c * (w0_c_e / w0_c_m)
            a_w0_c_ref = a_w0_c * (ref["w0_err"] / ref["w0_fm"])
            ainv_t0_c = HBAR_C_MEV_FM / a_t0_c / 1000.0  # GeV
            ainv_w0_c = HBAR_C_MEV_FM / a_w0_c / 1000.0  # GeV
            scale_conversions[rk] = {
                "label": ref["label"],
                "a_from_sqrt_t0_clov_fm": [a_t0_c, a_t0_c_stat, a_t0_c_ref],
                "ainv_from_sqrt_t0_clov_GeV": ainv_t0_c,
                "a_from_w0_clov_fm": [a_w0_c, a_w0_c_stat, a_w0_c_ref],
                "ainv_from_w0_clov_GeV": ainv_w0_c,
                "a_from_w0_plaq_fm": ref["w0_fm"] / w0_p_m,
                "a_from_sqrt_t0_plaq_fm": ref["sqrt_t0_fm"] / st0_p_m,
            }
            print(f"    [{ref['label']}]")
            print(f"      via sqrt(t0)_clov: a = {a_t0_c:.5f} ± {a_t0_c_stat:.5f}(stat) ± {a_t0_c_ref:.5f}(ref) fm  | a^-1 = {ainv_t0_c:.4f} GeV")
            print(f"      via w0_clov      : a = {a_w0_c:.5f} ± {a_w0_c_stat:.5f}(stat) ± {a_w0_c_ref:.5f}(ref) fm  | a^-1 = {ainv_w0_c:.4f} GeV")

        summary["wflow"] = {
            "n_configs": len(wf_rows),
            "chains": chain_counts_wf,
            "block_size_primary": use_bs,
            "n_blocks": len(blks_wf),
            "t0_clov": [t0_c_m, t0_c_e],
            "sqrt_t0_clov": [st0_c_m, st0_c_e],
            "w0_clov": [w0_c_m, w0_c_e],
            "w0_over_sqrt_t0_clov": [rat_c_m, rat_c_e],
            "t0_plaq": [t0_p_m, t0_p_e],
            "sqrt_t0_plaq": [st0_p_m, st0_p_e],
            "w0_plaq": [w0_p_m, w0_p_e],
            "w0_over_sqrt_t0_plaq": [rat_p_m, rat_p_e],
            "loco_4chain": {"t0_clov": list(loco_t0), "sqrt_t0_clov": list(loco_st0), "w0_clov": list(loco_w0)},
            "isotropy_rel_diff_at_t0": [iso_m, iso_e],
            "topology_at_t0": {
                "t_eval": float(t_grid[idx_t25]),
                "Q_mean": [Q_mean, Q_err],
                "Q2_mean": float(np.mean(Q_t0 ** 2)),
                "chi_t_lat": [chi_t_m, chi_t_e],
                "t0sq_chi_t": [t0sq_chi_m, t0sq_chi_e],
            },
            "autocorr": autocorr_wf,
            "block_scan": block_scan_wf,
            "per_chain": per_chain_wf,
            "scale_conversions": scale_conversions,
        }

        # --- Plot Gradient Flow figures ---
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
        # (a) t^2 E(t) for Clover and Plaquette
        ax = axes[0, 0]
        yc_m = (t_grid ** 2) * Ec_mean
        yc_e = np.array([jackknife_mean_err((t_grid[k] ** 2) * Ec_jk[:, k])[1] for k in range(len(t_grid))])
        yp_m = (t_grid ** 2) * Ep_mean
        yp_e = np.array([jackknife_mean_err((t_grid[k] ** 2) * Ep_jk[:, k])[1] for k in range(len(t_grid))])
        ax.errorbar(t_grid, yc_m, yerr=yc_e, fmt="o-", ms=3, lw=1.5, color="#1f77b4", label=f"Clover: $t_0/a^2 = {t0_c_m:.4f}({int(round(t0_c_e*1e4))})$")
        ax.errorbar(t_grid, yp_m, yerr=yp_e, fmt="s--", ms=3, lw=1.2, color="#ff7f0e", label=f"Plaquette: $t_0/a^2 = {t0_p_m:.4f}({int(round(t0_p_e*1e4))})$")
        ax.axhline(0.3, color="k", ls=":", lw=1.1, label="$t^2 \\langle E(t)\\rangle = 0.3$")
        ax.axvline(t0_c_m, color="#1f77b4", ls=":", alpha=0.6)
        ax.set_xlabel("Flow time $t / a^2$")
        ax.set_ylabel("$t^2 \\langle E(t) \\rangle$")
        ax.set_title("(a) Gradient Flow Scale $t_0 / a^2$")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # (b) W(t) = t d/dt (t^2 E(t))
        ax = axes[0, 1]
        cs_c = CubicSpline(t_grid, yc_m)
        cs_p = CubicSpline(t_grid, yp_m)
        Wc_m = t_grid * cs_c(t_grid, 1)
        Wp_m = t_grid * cs_p(t_grid, 1)
        Wc_jk = np.array([t_grid * CubicSpline(t_grid, (t_grid ** 2) * Ec_jk[i])(t_grid, 1) for i in range(len(blks_wf))])
        Wp_jk = np.array([t_grid * CubicSpline(t_grid, (t_grid ** 2) * Ep_jk[i])(t_grid, 1) for i in range(len(blks_wf))])
        Wc_e = np.array([jackknife_mean_err(Wc_jk[:, k])[1] for k in range(len(t_grid))])
        Wp_e = np.array([jackknife_mean_err(Wp_jk[:, k])[1] for k in range(len(t_grid))])
        ax.errorbar(t_grid, Wc_m, yerr=Wc_e, fmt="o-", ms=3, lw=1.5, color="#2ca02c", label=f"Clover: $w_0/a = {w0_c_m:.4f}({int(round(w0_c_e*1e4))})$")
        ax.errorbar(t_grid, Wp_m, yerr=Wp_e, fmt="s--", ms=3, lw=1.2, color="#d62728", label=f"Plaquette: $w_0/a = {w0_p_m:.4f}({int(round(w0_p_e*1e4))})$")
        ax.axhline(0.3, color="k", ls=":", lw=1.1, label="$W(t) = 0.3$")
        ax.axvline(w0_c_m ** 2, color="#2ca02c", ls=":", alpha=0.6)
        ax.set_xlabel("Flow time $t / a^2$")
        ax.set_ylabel("$W(t) = t\\,\\frac{d}{dt}[t^2 \\langle E(t) \\rangle]$")
        ax.set_title("(b) BMW Gradient Flow Scale $w_0 / a$")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # (c) MC history of E_clov(t~t0) across 4 chains
        ax = axes[1, 0]
        colors_c = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for ci, cid in enumerate(chains_wf):
            trajs = [r["trajectory"] for r in wf_rows if r["chain_id"] == cid]
            vals = [r["E_clov"][idx_t25] * (t_grid[idx_t25] ** 2) for r in wf_rows if r["chain_id"] == cid]
            ax.plot(trajs, vals, ".-", ms=3, lw=0.8, alpha=0.8, color=colors_c[ci % 4], label=cid)
        ax.axhline(yc_m[idx_t25], color="k", ls="--", lw=1.0)
        ax.set_xlabel("HMC Trajectory")
        ax.set_ylabel(f"$t^2 E_{{\\mathrm{{clov}}}}(t={t_grid[idx_t25]:.2f})$")
        ax.set_title("(c) Monte Carlo History Across 4 Independent Chains")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)

        # (d) Topological charge Q(t0) history + histogram inset
        ax = axes[1, 1]
        for ci, cid in enumerate(chains_wf):
            trajs = [r["trajectory"] for r in wf_rows if r["chain_id"] == cid]
            vals = [r["qcharge"][idx_t25] for r in wf_rows if r["chain_id"] == cid]
            ax.plot(trajs, vals, ".-", ms=3, lw=0.8, alpha=0.8, color=colors_c[ci % 4], label=cid)
        ax.axhline(0.0, color="k", ls=":", lw=1.0)
        ax.set_xlabel("HMC Trajectory")
        ax.set_ylabel(f"$Q(t={t_grid[idx_t25]:.2f})$")
        ax.set_title(f"(d) Flowed Topological Charge ($\\langle Q \\rangle = {Q_mean:+.2f} \\pm {Q_err:.2f}$)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)

        fig.suptitle(f"$32^4$ $N_f=2$ Wilson ($\\beta=5.6, \\kappa=0.156$) Gradient Flow Scale Determination ($N={len(wf_rows)}$)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(fig_dir / "gradient_flow_scale.png", dpi=180)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 2. PION, PCAC, AND RHO SPECTROSCOPY
    # ------------------------------------------------------------------
    pion_raw = load_jsonl(pion_path) if pion_path and Path(pion_path).exists() else []
    # Filter to chosen source_type (average multiple sources per config if present)
    pion_filtered = [r for r in pion_raw if r.get("source_type") == source_type]
    # Group by (chain_id, trajectory) and average over source_index
    grouped_p = defaultdict(list)
    for r in pion_filtered:
        grouped_p[(r["chain_id"], r["trajectory"])].append(r)
    pion_rows = []
    for k in sorted(grouped_p.keys()):
        rs = grouped_p[k]
        avg = dict(rs[0])
        for fld in ("C_PP", "C_AP", "C_AA", "C_VV", "C_PP_p1"):
            if fld in rs[0]:
                avg[fld] = np.mean([r[fld] for r in rs], axis=0).tolist()
        avg["n_sources_avg"] = len(rs)
        pion_rows.append(avg)

    print(f"\n================ MESON SPECTROSCOPY [{source_type}] ({len(pion_rows)} configs) ================")
    if pion_rows:
        T = len(pion_rows[0]["C_PP"])
        kappa = float(pion_rows[0]["kappa"])
        Cpp_all = fold_sym(np.array([r["C_PP"] for r in pion_rows], dtype=float))
        Cap_all = fold_antisym(np.array([r["C_AP"] for r in pion_rows], dtype=float))
        Caa_all = fold_sym(np.array([r["C_AA"] for r in pion_rows], dtype=float))
        Cvv_all = fold_sym(np.array([r["C_VV"] for r in pion_rows], dtype=float))

        chains_p = sorted(set(r["chain_id"] for r in pion_rows))
        chain_counts_p = {c: sum(1 for r in pion_rows if r["chain_id"] == c) for c in chains_p}
        print("Configs per chain:", chain_counts_p)

        # Autocorrelation on C_PP(10), C_VV(10), C_AP(10)
        autocorr_p = {}
        for name, arr in [("C_PP(t=10)", Cpp_all[:, 10]), ("C_VV(t=10)", Cvv_all[:, 10]), ("C_AP(t=10)", Cap_all[:, 10])]:
            cdict = defaultdict(list)
            for idx, r in enumerate(pion_rows):
                cdict[r["chain_id"]].append(arr[idx])
            cdict = {k: np.array(v) for k, v in cdict.items()}
            m, en, eg, ti, tie, W = gamma_autocorr(cdict)
            autocorr_p[name] = dict(mean=m, err_naive=en, err_gamma=eg, tau_int_steps=ti, tau_int_err=tie, W=W)
            print(f"  Gamma autocorr {name:12s}: mean={m:+.5e} err_naive={en:.2e} err_gamma={eg:.2e} tau_int={ti:.2f}±{tie:.2f} (W={W})")

        use_bs_p = block_size if len(make_jackknife_blocks(pion_rows, block_size)) >= 8 else 1
        blks_p = make_jackknife_blocks(pion_rows, block_size=use_bs_p)
        n_blk_p = len(blks_p)

        Cpp_blk = build_block_means(Cpp_all, blks_p)
        Cap_blk = build_block_means(Cap_all, blks_p)
        Caa_blk = build_block_means(Caa_all, blks_p)
        Cvv_blk = build_block_means(Cvv_all, blks_p)

        Cpp_jk = jackknife_replicates_from_blocks(Cpp_blk)
        Cap_jk = jackknife_replicates_from_blocks(Cap_blk)
        Cvv_jk = jackknife_replicates_from_blocks(Cvv_blk)

        Cpp_mean = np.mean(Cpp_all, axis=0)
        Cap_mean = np.mean(Cap_all, axis=0)
        Cvv_mean = np.mean(Cvv_all, axis=0)

        # Effective masses with jackknife errors
        meff_pi_jk = np.array([cosh_meff(Cpp_jk[i], T) for i in range(n_blk_p)])
        meff_rho_jk = np.array([cosh_meff(Cvv_jk[i], T) for i in range(n_blk_p)])
        mpcac_jk = np.array([pcac_meff(Cpp_jk[i], Cap_jk[i]) for i in range(n_blk_p)])

        meff_pi_m = cosh_meff(Cpp_mean, T)
        meff_pi_e = np.array([jackknife_mean_err(meff_pi_jk[:, t])[1] for t in range(T // 2)])
        meff_rho_m = cosh_meff(Cvv_mean, T)
        meff_rho_e = np.array([jackknife_mean_err(meff_rho_jk[:, t])[1] for t in range(T // 2)])
        mpcac_m = pcac_meff(Cpp_mean, Cap_mean)
        mpcac_e = np.array([jackknife_mean_err(mpcac_jk[:, t])[1] for t in range(T // 2 + 1)])

        print("\n  Effective mass table:")
        for t in range(1, T // 2):
            print(f"    t={t:2d}: m_eff(pi)={meff_pi_m[t]:.5f}±{meff_pi_e[t]:.5f} | "
                  f"m_eff(rho)={meff_rho_m[t]:.5f}±{meff_rho_e[t]:.5f} | "
                  f"m_PCAC={mpcac_m[t]:.5f}±{mpcac_e[t]:.5f}")

        # --- Systematic correlated & uncorrelated fit-window scan for Pion (1-state cosh) ---
        def scan_1state(C_mean, C_blk, C_jk, m_init, tmins, tmaxs, label):
            results = []
            print(f"\n  Fit-window scan for {label}:")
            for tmin in tmins:
                for tmax in tmaxs:
                    if tmax - tmin < 3:
                        continue
                    t_fit = np.arange(tmin, tmax + 1)
                    dof = len(t_fit) - 2
                    # Correlated if n_blk > len(t_fit) + 4 else uncorrelated
                    use_corr = (n_blk_p > len(t_fit) + 6)
                    cov_c, cinv_c, cond_c = safe_cov_inv(C_blk[:, t_fit], correlated=use_corr)
                    m_c, A_c, chi2_c = fit_cosh_1state(t_fit, C_mean[t_fit], cinv_c, T, m_init=m_init)
                    # Jackknife with frozen covariance
                    jk_m = np.empty(n_blk_p)
                    jk_A = np.empty(n_blk_p)
                    for i in range(n_blk_p):
                        jk_m[i], jk_A[i], _ = fit_cosh_1state(t_fit, C_jk[i, t_fit], cinv_c, T, m_init=m_c)
                    _, m_err = jackknife_mean_err(jk_m)
                    _, A_err = jackknife_mean_err(jk_A)
                    # Also uncorrelated cross-check
                    _, cinv_u, _ = safe_cov_inv(C_blk[:, t_fit], correlated=False)
                    m_u, _, chi2_u = fit_cosh_1state(t_fit, C_mean[t_fit], cinv_u, T, m_init=m_init)
                    jk_mu = np.array([fit_cosh_1state(t_fit, C_jk[i, t_fit], cinv_u, T, m_init=m_u)[0] for i in range(n_blk_p)])
                    _, mu_err = jackknife_mean_err(jk_mu)
                    # AIC weight (Jay & Neil 2021: AIC = chi2 + 2*k + 2*N_cut)
                    n_cut = tmin + (T // 2 - tmax)
                    aic = chi2_c + 2 * 2 + 2 * n_cut
                    rec = {
                        "tmin": int(tmin), "tmax": int(tmax), "dof": int(dof),
                        "correlated": bool(use_corr), "cov_cond": cond_c,
                        "m": m_c, "m_err": m_err, "A": A_c, "A_err": A_err,
                        "chi2": chi2_c, "chi2_dof": chi2_c / dof, "aic": aic,
                        "m_uncorr": m_u, "m_uncorr_err": mu_err,
                        "jk_m": jk_m, "jk_A": jk_A,
                    }
                    results.append(rec)
                    print(f"    [{tmin:2d},{tmax:2d}] {'CORR' if use_corr else 'UNCR'} m={m_c:.5f}±{m_err:.5f} "
                          f"chi2/dof={chi2_c/dof:5.2f} (dof={dof:2d}, cond={cond_c:.1e}) | uncorr={m_u:.5f}±{mu_err:.5f}")
            return results

        pi_scan = scan_1state(Cpp_mean, Cpp_blk, Cpp_jk, 0.446, [6, 7, 8, 9, 10, 11, 12], [15, 16], "Pion (C_PP)")
        rho_scan = scan_1state(Cvv_mean, Cvv_blk, Cvv_jk, 0.533, [6, 7, 8, 9, 10, 11], [14, 15, 16], "Rho (C_VV)")

        # Pick canonical plateau fit windows (and compute AIC model average across tmin >= 8 for pi, tmin >= 7 for rho)
        def pick_and_average(scan, tmin_min, default_win):
            cands = [r for r in scan if r["tmin"] >= tmin_min and r["tmax"] == 16]
            if not cands:
                cands = scan
            # AIC model averaging (Jay & Neil 2021)
            aics = np.array([r["aic"] for r in cands])
            w = np.exp(-0.5 * (aics - np.min(aics)))
            w /= np.sum(w)
            m_avg = float(np.sum(w * np.array([r["m"] for r in cands])))
            stat_var = float(np.sum(w * np.array([r["m_err"] ** 2 for r in cands])))
            sys_var = float(np.sum(w * np.array([(r["m"] - m_avg) ** 2 for r in cands])))
            # Also find default window
            prim = next((r for r in scan if (r["tmin"], r["tmax"]) == default_win), cands[0])
            return prim, m_avg, math.sqrt(stat_var), math.sqrt(sys_var), list(zip([(r["tmin"], r["tmax"]) for r in cands], w.tolist()))

        pi_prim, pi_aic_m, pi_aic_stat, pi_aic_sys, pi_weights = pick_and_average(pi_scan, 8, (9, 16))
        rho_prim, rho_aic_m, rho_aic_stat, rho_aic_sys, rho_weights = pick_and_average(rho_scan, 9, (10, 16))

        print(f"\n  Pion canonical [9,16]: a*m_pi = {pi_prim['m']:.5f} ± {pi_prim['m_err']:.5f} (chi2/dof={pi_prim['chi2_dof']:.2f})")
        print(f"  Pion AIC avg (tmin>=8): a*m_pi = {pi_aic_m:.5f} ± {pi_aic_stat:.5f}(stat) ± {pi_aic_sys:.5f}(sys)")
        print(f"  Rho  canonical [10,16]: a*m_rho = {rho_prim['m']:.5f} ± {rho_prim['m_err']:.5f} (chi2/dof={rho_prim['chi2_dof']:.2f})")
        print(f"  Rho  AIC avg (tmin>=9): a*m_rho = {rho_aic_m:.5f} ± {rho_aic_stat:.5f}(stat) ± {rho_aic_sys:.5f}(sys)")

        # 2-state fit cross-check on Pion and Rho starting from tmin = 3 and 4
        two_state_pi = {}
        for tmin2 in [3, 4]:
            t_fit2 = np.arange(tmin2, 17)
            use_corr2 = (n_blk_p > len(t_fit2) + 6)
            _, cinv2, _ = safe_cov_inv(Cpp_blk[:, t_fit2], correlated=use_corr2)
            m0, m1, A0, A1, chi2_2 = fit_cosh_2state(t_fit2, Cpp_mean[t_fit2], cinv2, T, m0_init=pi_prim["m"], dm_init=0.5)
            jk_m0 = np.array([fit_cosh_2state(t_fit2, Cpp_jk[i, t_fit2], cinv2, T, m0_init=m0, dm_init=m1 - m0)[0] for i in range(n_blk_p)])
            _, m0_e = jackknife_mean_err(jk_m0)
            dof2 = len(t_fit2) - 4
            two_state_pi[f"[{tmin2},16]"] = dict(m0=m0, m0_err=m0_e, m1=m1, chi2_dof=chi2_2 / dof2, dof=dof2)
            print(f"  Pion 2-state [{tmin2:2d},16]: a*m_pi = {m0:.5f}±{m0_e:.5f}, a*m_pi' = {m1:.4f}, chi2/dof = {chi2_2/dof2:.2f}")

        two_state_rho = {}
        for tmin2 in [4, 5]:
            t_fit2 = np.arange(tmin2, 17)
            use_corr2 = (n_blk_p > len(t_fit2) + 6)
            _, cinv2, _ = safe_cov_inv(Cvv_blk[:, t_fit2], correlated=use_corr2)
            m0, m1, A0, A1, chi2_2 = fit_cosh_2state(t_fit2, Cvv_mean[t_fit2], cinv2, T, m0_init=rho_prim["m"], dm_init=0.5)
            jk_m0 = np.array([fit_cosh_2state(t_fit2, Cvv_jk[i, t_fit2], cinv2, T, m0_init=m0, dm_init=m1 - m0)[0] for i in range(n_blk_p)])
            _, m0_e = jackknife_mean_err(jk_m0)
            dof2 = len(t_fit2) - 4
            two_state_rho[f"[{tmin2},16]"] = dict(m0=m0, m0_err=m0_e, m1=m1, chi2_dof=chi2_2 / dof2, dof=dof2)
            print(f"  Rho  2-state [{tmin2:2d},16]: a*m_rho = {m0:.5f}±{m0_e:.5f}, a*m_rho' = {m1:.4f}, chi2/dof = {chi2_2/dof2:.2f}")

        # PCAC mass plateau fit on [8, 14]
        t_pcac = np.arange(8, 15)
        pcac_blk_vals = np.array([pcac_meff(Cpp_blk[i], Cap_blk[i])[t_pcac] for i in range(n_blk_p)])
        # Correlated constant fit
        use_corr_pcac = (n_blk_p > len(t_pcac) + 6)
        _, cinv_pcac, _ = safe_cov_inv(pcac_blk_vals, correlated=use_corr_pcac)
        ones = np.ones(len(t_pcac))
        mpcac_fit = float((ones @ cinv_pcac @ mpcac_m[t_pcac]) / (ones @ cinv_pcac @ ones))
        mpcac_jk_fit = np.array([float((ones @ cinv_pcac @ mpcac_jk[i, t_pcac]) / (ones @ cinv_pcac @ ones)) for i in range(n_blk_p)])
        _, mpcac_fit_err = jackknife_mean_err(mpcac_jk_fit)
        r_pcac = mpcac_m[t_pcac] - mpcac_fit
        chi2_pcac = float(r_pcac @ cinv_pcac @ r_pcac)
        print(f"  PCAC plateau [8,14]: a*m_PCAC = {mpcac_fit:.5f} ± {mpcac_fit_err:.5f} (chi2/dof={chi2_pcac/(len(t_pcac)-1):.2f})")

        # Bare pion decay constant a*f_pi^bare (using 2*kappa Wilson normalization)
        # Note: C_PP(t) = A_cosh * cosh(m*(t - T/2)) = (A_cosh / 2 * exp(m*T/2)) * (exp(-m*t) + exp(-m*(T-t)))
        # Wait: at t << T/2, cosh(m*(T/2 - t)) = 0.5 * exp(m*T/2) * exp(-m*t)
        # So A_exp = 0.5 * A_cosh * exp(m * T / 2)
        # Standard QCD convention (f_pi ~ 130 MeV):
        #   <0|P|pi> = G_pi, <0|A_4|pi> = m_pi * f_pi (with f_pi ~ 130 MeV; or F_pi = f_pi/sqrt(2) ~ 92 MeV)
        #   C_PP^phys(t) = (2*kappa)^2 C_PP^QUDA(t) -> |G_pi|^2 / (2 m_pi) * (e^{-m t} + e^{-m(T-t)})
        #   From PCAC: 2 m_PCAC G_pi = m_pi^2 f_pi^bare  =>  f_pi^bare = (2 m_PCAC / m_pi^2) * G_pi
        #   where G_pi = (2*kappa) * sqrt(2 * m_pi * A_exp)
        def compute_fpi_bare(m_pi, A_cosh, m_pcac_val):
            A_exp = 0.5 * A_cosh * math.exp(m_pi * T / 2.0)
            G_pi = (2.0 * kappa) * math.sqrt(max(0.0, 2.0 * m_pi * A_exp))
            return (2.0 * m_pcac_val / (m_pi ** 2)) * G_pi

        fpi_m = compute_fpi_bare(pi_prim["m"], pi_prim["A"], mpcac_fit)
        fpi_jk = np.array([compute_fpi_bare(pi_prim["jk_m"][i], pi_prim["jk_A"][i], mpcac_jk_fit[i]) for i in range(n_blk_p)])
        _, fpi_e = jackknife_mean_err(fpi_jk)
        print(f"  Bare f_pi (130 MeV conv): a*f_pi^bare = {fpi_m:.5f} ± {fpi_e:.5f} (multiply by Z_A ~ 0.78 -> ~{0.78*fpi_m:.4f})")

        # m_pi / m_rho ratio (exact jackknife correlation!)
        ratio_pi_rho_m = pi_prim["m"] / rho_prim["m"]
        ratio_pi_rho_jk = pi_prim["jk_m"] / rho_prim["jk_m"]
        _, ratio_pi_rho_e = jackknife_mean_err(ratio_pi_rho_jk)
        print(f"  Mass ratio m_pi / m_rho = {ratio_pi_rho_m:.5f} ± {ratio_pi_rho_e:.5f} (SESAM ref ~0.837)")

        # Per-chain pion & rho consistency check
        per_chain_p = {}
        print("\n  Per-chain spectroscopy consistency:")
        t_pi_win = np.arange(pi_prim["tmin"], pi_prim["tmax"] + 1)
        t_rho_win = np.arange(rho_prim["tmin"], rho_prim["tmax"] + 1)
        for cid in chains_p:
            sub = [idx for idx, r in enumerate(pion_rows) if r["chain_id"] == cid]
            sub_rows = [pion_rows[idx] for idx in sub]
            sblks = make_jackknife_blocks(sub_rows, block_size=min(use_bs_p, max(1, len(sub) // 4)))
            s_pp_blk = build_block_means(Cpp_all[sub], sblks)
            s_pp_jk = jackknife_replicates_from_blocks(s_pp_blk)
            _, cinv_s, _ = safe_cov_inv(s_pp_blk[:, t_pi_win], correlated=False)
            m_s, _, _ = fit_cosh_1state(t_pi_win, np.mean(Cpp_all[sub], axis=0)[t_pi_win], cinv_s, T, m_init=pi_prim["m"])
            jkm_s = np.array([fit_cosh_1state(t_pi_win, s_pp_jk[i, t_pi_win], cinv_s, T, m_init=m_s)[0] for i in range(len(sblks))])
            _, e_s = jackknife_mean_err(jkm_s)

            s_vv_blk = build_block_means(Cvv_all[sub], sblks)
            s_vv_jk = jackknife_replicates_from_blocks(s_vv_blk)
            _, cinv_sr, _ = safe_cov_inv(s_vv_blk[:, t_rho_win], correlated=False)
            mr_s, _, _ = fit_cosh_1state(t_rho_win, np.mean(Cvv_all[sub], axis=0)[t_rho_win], cinv_sr, T, m_init=rho_prim["m"])
            jkmr_s = np.array([fit_cosh_1state(t_rho_win, s_vv_jk[i, t_rho_win], cinv_sr, T, m_init=mr_s)[0] for i in range(len(sblks))])
            _, er_s = jackknife_mean_err(jkmr_s)

            per_chain_p[cid] = {"n": len(sub), "am_pi": [m_s, e_s], "am_rho": [mr_s, er_s]}
            print(f"    {cid:14s} (n={len(sub):3d}): a*m_pi = {m_s:.5f}±{e_s:.5f} | a*m_rho = {mr_s:.5f}±{er_s:.5f}")

        # 4-chain LOCO jackknife for pion mass
        if len(chains_p) >= 2:
            loco_pi = []
            _, cinv_loco, _ = safe_cov_inv(Cpp_blk[:, t_pi_win], correlated=False)
            for cid in chains_p:
                sub = [idx for idx, r in enumerate(pion_rows) if r["chain_id"] != cid]
                m_l, _, _ = fit_cosh_1state(t_pi_win, np.mean(Cpp_all[sub], axis=0)[t_pi_win], cinv_loco, T, m_init=pi_prim["m"])
                loco_pi.append(m_l)
            loco_pi_res = jackknife_mean_err(loco_pi)
            print(f"  4-chain LOCO jackknife: a*m_pi = {loco_pi_res[0]:.5f} ± {loco_pi_res[1]:.5f}")
        else:
            loco_pi_res = (np.nan, np.nan)

        # Strip raw jk arrays before JSON serialization
        def clean_scan(sc):
            return [{k: v for k, v in r.items() if not k.startswith("jk_")} for r in sc]

        summary["spectroscopy"] = {
            "source_type": source_type,
            "n_configs": len(pion_rows),
            "chains": chain_counts_p,
            "block_size_primary": use_bs_p,
            "n_blocks": n_blk_p,
            "am_pi_canonical": {"window": [pi_prim["tmin"], pi_prim["tmax"]], "val": pi_prim["m"], "err": pi_prim["m_err"], "chi2_dof": pi_prim["chi2_dof"], "dof": pi_prim["dof"]},
            "am_pi_aic": {"val": pi_aic_m, "stat": pi_aic_stat, "sys": pi_aic_sys, "tot": math.hypot(pi_aic_stat, pi_aic_sys)},
            "am_pi_2state": two_state_pi,
            "am_pi_loco_4chain": list(loco_pi_res),
            "am_rho_canonical": {"window": [rho_prim["tmin"], rho_prim["tmax"]], "val": rho_prim["m"], "err": rho_prim["m_err"], "chi2_dof": rho_prim["chi2_dof"], "dof": rho_prim["dof"]},
            "am_rho_aic": {"val": rho_aic_m, "stat": rho_aic_stat, "sys": rho_aic_sys, "tot": math.hypot(rho_aic_stat, rho_aic_sys)},
            "am_rho_2state": two_state_rho,
            "am_pcac": {"window": [8, 14], "val": mpcac_fit, "err": mpcac_fit_err, "chi2_dof": chi2_pcac / (len(t_pcac) - 1)},
            "af_pi_bare": {"val": fpi_m, "err": fpi_e},
            "m_pi_over_m_rho": {"val": ratio_pi_rho_m, "err": ratio_pi_rho_e},
            "autocorr": autocorr_p,
            "per_chain": per_chain_p,
            "pi_window_scan": clean_scan(pi_scan),
            "rho_window_scan": clean_scan(rho_scan),
        }

        # ------------------------------------------------------------------
        # 3. COMBINED DIMENSIONLESS & PHYSICAL OBSERVABLES (matched configs!)
        # ------------------------------------------------------------------
        common_keys = sorted(set(wf_by_key.keys()) & set((r["chain_id"], r["trajectory"]) for r in pion_rows))
        if len(common_keys) >= 4:
            print(f"\n================ COMBINED SCALE + SPECTROSCOPY ({len(common_keys)} matched configs) ================")
            p_by_key = {(r["chain_id"], r["trajectory"]): idx for idx, r in enumerate(pion_rows)}
            m_rows = [{"chain_id": k[0], "trajectory": k[1]} for k in common_keys]
            m_wf_idx = [wf_by_key[k] for k in common_keys]
            m_p_idx = [p_by_key[k] for k in common_keys]

            m_bs = block_size if len(make_jackknife_blocks(m_rows, block_size)) >= 8 else 1
            m_blks = make_jackknife_blocks(m_rows, block_size=m_bs)
            n_mblk = len(m_blks)

            m_Ec_jk = jackknife_replicates_from_blocks(build_block_means(Ec_all[m_wf_idx], m_blks))
            m_Ep_jk = jackknife_replicates_from_blocks(build_block_means(Ep_all[m_wf_idx], m_blks))
            m_Cpp_blk = build_block_means(Cpp_all[m_p_idx], m_blks)
            m_Cpp_jk = jackknife_replicates_from_blocks(m_Cpp_blk)
            m_Cvv_blk = build_block_means(Cvv_all[m_p_idx], m_blks)
            m_Cvv_jk = jackknife_replicates_from_blocks(m_Cvv_blk)

            use_corr_m = (n_mblk > len(t_pi_win) + 6)
            _, cinv_mp, _ = safe_cov_inv(m_Cpp_blk[:, t_pi_win], correlated=use_corr_m)
            _, cinv_mr, _ = safe_cov_inv(m_Cvv_blk[:, t_rho_win], correlated=use_corr_m)

            st0_jk = np.empty(n_mblk)
            w0_jk = np.empty(n_mblk)
            mpi_jk = np.empty(n_mblk)
            mrho_jk = np.empty(n_mblk)
            for i in range(n_mblk):
                sc = extract_wflow_scales(t_grid, m_Ec_jk[i])
                st0_jk[i] = sc[1]
                w0_jk[i] = sc[3]
                mpi_jk[i], _, _ = fit_cosh_1state(t_pi_win, m_Cpp_jk[i, t_pi_win], cinv_mp, T, m_init=pi_prim["m"])
                mrho_jk[i], _, _ = fit_cosh_1state(t_rho_win, m_Cvv_jk[i, t_rho_win], cinv_mr, T, m_init=rho_prim["m"])

            st0_mpi_m, st0_mpi_e = jackknife_mean_err(st0_jk * mpi_jk)
            w0_mpi_m, w0_mpi_e = jackknife_mean_err(w0_jk * mpi_jk)
            st0_mrho_m, st0_mrho_e = jackknife_mean_err(st0_jk * mrho_jk)
            w0_mrho_m, w0_mrho_e = jackknife_mean_err(w0_jk * mrho_jk)
            mpiL_m, mpiL_e = jackknife_mean_err(32.0 * mpi_jk)

            print(f"  Dimensionless products (correlated jackknife):")
            print(f"    sqrt(t0) * m_pi  = {st0_mpi_m:.5f} ± {st0_mpi_e:.5f}")
            print(f"    w0 * m_pi        = {w0_mpi_m:.5f} ± {w0_mpi_e:.5f}")
            print(f"    sqrt(t0) * m_rho = {st0_mrho_m:.5f} ± {st0_mrho_e:.5f}")
            print(f"    w0 * m_rho       = {w0_mrho_m:.5f} ± {w0_mrho_e:.5f}")
            print(f"    m_pi * L         = {mpiL_m:.3f} ± {mpiL_e:.3f}  (infinite-volume regime: m_pi*L >> 4!)")

            phys_masses = {}
            for rk, ref in REF_SCALES.items():
                mpi_t0 = (st0_mpi_m / ref["sqrt_t0_fm"]) * HBAR_C_MEV_FM
                mpi_t0_stat = (st0_mpi_e / ref["sqrt_t0_fm"]) * HBAR_C_MEV_FM
                mpi_t0_ref = mpi_t0 * (ref["sqrt_t0_err"] / ref["sqrt_t0_fm"])

                mpi_w0 = (w0_mpi_m / ref["w0_fm"]) * HBAR_C_MEV_FM
                mpi_w0_stat = (w0_mpi_e / ref["w0_fm"]) * HBAR_C_MEV_FM
                mpi_w0_ref = mpi_w0 * (ref["w0_err"] / ref["w0_fm"])

                mrho_t0 = (st0_mrho_m / ref["sqrt_t0_fm"]) * HBAR_C_MEV_FM
                mrho_w0 = (w0_mrho_m / ref["w0_fm"]) * HBAR_C_MEV_FM
                phys_masses[rk] = {
                    "label": ref["label"],
                    "m_pi_from_sqrt_t0_MeV": [mpi_t0, mpi_t0_stat, mpi_t0_ref],
                    "m_pi_from_w0_MeV": [mpi_w0, mpi_w0_stat, mpi_w0_ref],
                    "m_rho_from_sqrt_t0_MeV": mrho_t0,
                    "m_rho_from_w0_MeV": mrho_w0,
                }
                print(f"  [{ref['label']}]:")
                print(f"    m_pi (via sqrt(t0)) = {mpi_t0:.2f} ± {mpi_t0_stat:.2f}(stat) ± {mpi_t0_ref:.2f}(ref) MeV  | m_rho = {mrho_t0:.1f} MeV")
                print(f"    m_pi (via w0)       = {mpi_w0:.2f} ± {mpi_w0_stat:.2f}(stat) ± {mpi_w0_ref:.2f}(ref) MeV  | m_rho = {mrho_w0:.1f} MeV")

            summary["combined"] = {
                "n_matched": len(common_keys),
                "sqrt_t0_m_pi": [st0_mpi_m, st0_mpi_e],
                "w0_m_pi": [w0_mpi_m, w0_mpi_e],
                "sqrt_t0_m_rho": [st0_mrho_m, st0_mrho_e],
                "w0_m_rho": [w0_mrho_m, w0_mrho_e],
                "m_pi_L": [mpiL_m, mpiL_e],
                "physical_masses": phys_masses,
            }

        # --- Plot Spectroscopy figure ---
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
        t_arr = np.arange(1, T // 2)

        # (a) Pion & Rho effective mass plateaus
        ax = axes[0, 0]
        ax.errorbar(t_arr, meff_pi_m[1:], yerr=meff_pi_e[1:], fmt="o", ms=5, color="#1f77b4", label="$\\pi$ ($C_{PP}$)")
        ax.errorbar(t_arr, meff_rho_m[1:], yerr=meff_rho_e[1:], fmt="s", ms=5, color="#d62728", label="$\\rho$ ($C_{VV}$)")
        ax.axhspan(pi_prim["m"] - pi_prim["m_err"], pi_prim["m"] + pi_prim["m_err"],
                   xmin=(pi_prim["tmin"] - 0.5) / 16.0, xmax=1.0, color="#1f77b4", alpha=0.25)
        ax.hlines(pi_prim["m"], pi_prim["tmin"], 15.5, color="#1f77b4", lw=2,
                  label=f"$a m_\\pi = {pi_prim['m']:.4f}({int(round(pi_prim['m_err']*1e4))})$")
        ax.axhspan(rho_prim["m"] - rho_prim["m_err"], rho_prim["m"] + rho_prim["m_err"],
                   xmin=(rho_prim["tmin"] - 0.5) / 16.0, xmax=1.0, color="#d62728", alpha=0.25)
        ax.hlines(rho_prim["m"], rho_prim["tmin"], 15.5, color="#d62728", lw=2,
                  label=f"$a m_\\rho = {rho_prim['m']:.4f}({int(round(rho_prim['m_err']*1e4))})$")
        ax.axhline(0.446, color="#1f77b4", ls="--", alpha=0.5, label="SESAM $a m_\\pi = 0.446(3)$")
        ax.axhline(0.533, color="#d62728", ls="--", alpha=0.5, label="SESAM $a m_\\rho = 0.533(6)$")
        ax.set_xlim(0.5, 15.8)
        ax.set_ylim(0.38, 0.85)
        ax.set_xlabel("$t / a$")
        ax.set_ylabel("$a m_{\\mathrm{eff}}(t)$")
        ax.set_title("(a) Pion and Rho Effective Mass Plateaus")
        ax.legend(fontsize=8.5, ncol=2)
        ax.grid(alpha=0.3)

        # (b) PCAC quark mass plateau
        ax = axes[0, 1]
        t_p_plot = np.arange(3, T // 2)
        ax.errorbar(t_p_plot, mpcac_m[3:T // 2], yerr=mpcac_e[3:T // 2], fmt="o", ms=5, color="#2ca02c", label="$a m_{\\mathrm{PCAC}}(t)$")
        ax.axhspan(mpcac_fit - mpcac_fit_err, mpcac_fit + mpcac_fit_err, color="#2ca02c", alpha=0.2)
        ax.hlines(mpcac_fit, 8, 14, color="#2ca02c", lw=2,
                  label=f"Plateau [8,14]: ${mpcac_fit:.5f} \\pm {mpcac_fit_err:.5f}$")
        ax.set_xlabel("$t / a$")
        ax.set_ylabel("$a m_{\\mathrm{PCAC}}(t)$")
        ax.set_title("(b) PCAC Bare Quark Mass Plateau")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # (c) Fit window stability for a*m_pi
        ax = axes[1, 0]
        scan16 = [r for r in pi_scan if r["tmax"] == 16]
        tmins_s = [r["tmin"] for r in scan16]
        ms_s = [r["m"] for r in scan16]
        es_s = [r["m_err"] for r in scan16]
        ax.errorbar(tmins_s, ms_s, yerr=es_s, fmt="o-", color="#1f77b4", label="1-state correlated fit [$t_{\\min}, 16$]")
        for k2, v2 in two_state_pi.items():
            ax.errorbar([int(k2[1]) - 0.15], [v2["m0"]], yerr=[v2["m0_err"]], fmt="D", color="#9467bd",
                        label=f"2-state {k2}: {v2['m0']:.5f}({int(round(v2['m0_err']*1e5))})")
        ax.axhspan(pi_aic_m - math.hypot(pi_aic_stat, pi_aic_sys), pi_aic_m + math.hypot(pi_aic_stat, pi_aic_sys),
                   color="#1f77b4", alpha=0.18, label=f"AIC avg: {pi_aic_m:.5f}±{math.hypot(pi_aic_stat, pi_aic_sys):.5f}")
        ax.set_xlabel("$t_{\\min} / a$")
        ax.set_ylabel("$a m_\\pi$")
        ax.set_title("(c) Pion Fit-Window Stability & 2-State Cross-Check")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # (d) Per-chain consistency for a*m_pi and t0/a^2
        ax = axes[1, 1]
        x_pos = np.arange(len(chains_p))
        y_pi = [per_chain_p[c]["am_pi"][0] for c in chains_p]
        e_pi = [per_chain_p[c]["am_pi"][1] for c in chains_p]
        ax.errorbar(x_pos, y_pi, yerr=e_pi, fmt="o", ms=7, capsize=4, color="#1f77b4", label="Per-chain $a m_\\pi$")
        ax.axhspan(pi_prim["m"] - pi_prim["m_err"], pi_prim["m"] + pi_prim["m_err"], color="#1f77b4", alpha=0.2, label="Combined $a m_\\pi$")
        ax.axhline(pi_prim["m"], color="#1f77b4", lw=1.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(chains_p, rotation=15, fontsize=9)
        ax.set_ylabel("$a m_\\pi$")
        ax.set_title("(d) Inter-Chain Consistency (Cold vs Hot Starts)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        fig.suptitle(f"$32^4$ $N_f=2$ Wilson ($\\beta=5.6, \\kappa=0.156$) Meson Spectroscopy ({source_type}, $N={len(pion_rows)}$)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(fig_dir / "meson_spectroscopy.png", dpi=180)
        plt.close(fig)

    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved full summary JSON to {out_json} and figures to {fig_dir}/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wflow", required=True)
    p.add_argument("--pion", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--fig-dir", required=True)
    p.add_argument("--source-type", default="z4wall")
    p.add_argument("--block-size", type=int, default=2)
    a = p.parse_args()
    run_analysis(a.wflow, a.pion, a.out_json, a.fig_dir, a.source_type, a.block_size)


if __name__ == "__main__":
    main()
