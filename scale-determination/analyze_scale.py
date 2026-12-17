"""
Publication-grade scale determination analysis for the 32^4 Nf=2 Wilson ensemble
(beta=5.6, kappa=0.156, c_sw=0, periodic temporal BC — SESAM point).

Computes:
  1. Wilson flow scales t0/a^2, sqrt(t0)/a, w0/a (clover & plaquette) with
     block jackknife, 4-chain consistency, and topological charge diagnostics.
  2. Static quark-antiquark potential V(r) from spatially APE-smeared Wilson loops
     W(r, T) across 22 on-axis and off-axis orbits -> Cornell fit (with lattice
     tree-level improved distance r_I) -> Sommer scales r0/a and r1/a.
  3. Cross-scale dimensionless ratios and physical lattice spacing a [fm], a^-1 [GeV],
     physical box size L = 32a [fm], and comparison with SESAM (hep-lat/0003012).
  4. High-resolution 4-panel figure and JSON summary.
"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES_DIR = HERE / 'results'
FIG_DIR = HERE / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

HBAR_C = 0.1973269804  # GeV * fm
CHAINS = ['chain-above-1', 'chain-above-2', 'chain-below-1', 'chain-below-2']


# ==================== TREE-LEVEL IMPROVED LATTICE DISTANCE r_I ====================

def compute_tree_level_rI(orbit_vecs, L_fft=128):
    """
    Exact 3D infinite-volume-like lattice Coulomb Green's function (Sommer 1994):
      G_lat(r) = (1/L^3) sum_{k != 0} cos(k.r) / (4 sum_{i=1}^3 sin^2(k_i/2))
      r_I(r)   = 1 / (4 pi G_lat(r))
    Note: includes finite-volume shift correction for L_fft=128 (accurate to < 1e-5).
    """
    k1 = 2.0 * np.pi * np.fft.fftfreq(L_fft)
    s2 = 4.0 * np.sin(0.5 * k1) ** 2
    denom = s2[:, None, None] + s2[None, :, None] + s2[None, None, :]
    denom[0, 0, 0] = 1.0
    inv_k2 = 1.0 / denom
    inv_k2[0, 0, 0] = 0.0
    G = np.fft.ifftn(inv_k2).real
    # Exact zero-mode / finite-L additive constant c_L = 2.837297479 / (4 pi L)
    # G_inf(r) = G_L(r) + 2.837297479 / (4 pi L)
    c_shift = 2.837297479485 / (4.0 * np.pi * L_fft)
    rI_map = {}
    for label, v in orbit_vecs.items():
        dx, dy, dz = abs(v[0]), abs(v[1]), abs(v[2])
        g_val = G[dx, dy, dz] + c_shift
        rI_map[label] = float(1.0 / (4.0 * np.pi * g_val))
    return rI_map


# ==================== WILSON FLOW ANALYSIS ====================

def solve_t0_w0_from_curve(t, E):
    """Solve t^2 E(t) = 0.3 and t d/dt [t^2 E(t)] = 0.3 using cubic spline interpolation."""
    y = t * t * E
    sp = CubicSpline(t, y)
    ts = np.linspace(0.4, t[-1], 8000)

    # t0
    vals = sp(ts) - 0.3
    idx = np.where(np.diff(np.sign(vals)) > 0)[0]
    t0 = np.nan
    if len(idx):
        lo, hi = ts[idx[0]], ts[idx[0] + 1]
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if sp(m) - 0.3 < 0: lo = m
            else: hi = m
        t0 = 0.5 * (lo + hi)

    # w0^2
    W = ts * sp(ts, 1) - 0.3
    idxw = np.where(np.diff(np.sign(W)) > 0)[0]
    w0 = np.nan
    if len(idxw):
        lo, hi = ts[idxw[0]], ts[idxw[0] + 1]
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if m * sp(m, 1) - 0.3 < 0: lo = m
            else: hi = m
        w0 = np.sqrt(0.5 * (lo + hi))

    return float(t0), float(w0), sp


def jackknife_err(samples):
    """Standard delete-1 jackknife error from N jackknife replicas."""
    arr = np.asarray(samples, dtype=np.float64)
    n = len(arr)
    mean = np.mean(arr)
    var = (n - 1.0) / n * np.sum((arr - mean) ** 2)
    return float(np.sqrt(var))


def analyze_wilson_flow(wf_records):
    t = np.array(wf_records[0]['t'], dtype=np.float64)
    E_clov = np.array([r['E_clov'] for r in wf_records], dtype=np.float64)
    E_plaq = np.array([r['E_plaq'] for r in wf_records], dtype=np.float64)
    Q_arr  = np.array([r['Q'] for r in wf_records], dtype=np.float64)
    chains = [r['chain'] for r in wf_records]
    N = len(wf_records)

    # Full ensemble mean curves
    mean_Ec = np.mean(E_clov, axis=0)
    mean_Ep = np.mean(E_plaq, axis=0)
    t0_c, w0_c, sp_c = solve_t0_w0_from_curve(t, mean_Ec)
    t0_p, w0_p, sp_p = solve_t0_w0_from_curve(t, mean_Ep)

    # Delete-1 jackknife (config level)
    jk_t0_c, jk_w0_c, jk_t0_p, jk_w0_p, jk_ratio = [], [], [], [], []
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        tc, wc, _ = solve_t0_w0_from_curve(t, np.mean(E_clov[mask], axis=0))
        tp, wp, _ = solve_t0_w0_from_curve(t, np.mean(E_plaq[mask], axis=0))
        jk_t0_c.append(tc); jk_w0_c.append(wc)
        jk_t0_p.append(tp); jk_w0_p.append(wp)
        jk_ratio.append(np.sqrt(tc) / wc)

    # Block jackknife (blocks of 2 and 3 contiguous configs within each chain)
    block_errs = {}
    for bsize in (2, 3):
        blocks = []
        for cid in CHAINS:
            cidx = [i for i, ch in enumerate(chains) if ch == cid]
            for s in range(0, len(cidx), bsize):
                blk = cidx[s:s + bsize]
                if len(blk) == bsize:
                    blocks.append(blk)
        nb = len(blocks)
        if nb >= 4:
            bt0, bw0 = [], []
            for b in range(nb):
                drop = set(blocks[b])
                keep = [i for i in range(N) if i not in drop]
                tc, wc, _ = solve_t0_w0_from_curve(t, np.mean(E_clov[keep], axis=0))
                bt0.append(tc); bw0.append(wc)
            block_errs[f'block_{bsize}'] = dict(
                n_blocks=nb,
                t0_clov_err=jackknife_err(bt0),
                w0_clov_err=jackknife_err(bw0),
            )

    # Independent 4-chain breakdown & 4-chain jackknife (exact zero-autocorrelation error!)
    per_chain = {}
    chain_t0s, chain_w0s = [], []
    jk4_t0, jk4_w0 = [], []
    for cid in CHAINS:
        cidx = [i for i, ch in enumerate(chains) if ch == cid]
        keep = [i for i, ch in enumerate(chains) if ch != cid]
        tc, wc, _ = solve_t0_w0_from_curve(t, np.mean(E_clov[cidx], axis=0))
        per_chain[cid] = dict(n=len(cidx), t0_clov=tc, sqrt_t0_clov=float(np.sqrt(tc)), w0_clov=wc)
        chain_t0s.append(tc); chain_w0s.append(wc)
        tc_jk, wc_jk, _ = solve_t0_w0_from_curve(t, np.mean(E_clov[keep], axis=0))
        jk4_t0.append(tc_jk); jk4_w0.append(wc_jk)

    # Conservative final statistical error = max(delete-1, block-2, block-3, 4-chain-std/sqrt(4))
    err_t0_jk1 = jackknife_err(jk_t0_c)
    err_w0_jk1 = jackknife_err(jk_w0_c)
    err_t0_4ch = float(np.std(chain_t0s, ddof=1) / np.sqrt(len(CHAINS)))
    err_w0_4ch = float(np.std(chain_w0s, ddof=1) / np.sqrt(len(CHAINS)))

    err_t0_final = max([err_t0_jk1, err_t0_4ch] + [v['t0_clov_err'] for v in block_errs.values()])
    err_w0_final = max([err_w0_jk1, err_w0_4ch] + [v['w0_clov_err'] for v in block_errs.values()])
    err_st0_final = err_t0_final / (2.0 * np.sqrt(t0_c))

    # Topological charge at t = t0_c
    Q_at_t0 = np.array([float(CubicSpline(t, Q_arr[i])(t0_c)) for i in range(N)])
    chi_top_a4 = float(np.mean(Q_at_t0 ** 2) / (32.0 ** 4))

    # Curves for plotting (mean +/- jackknife err)
    t2Ec_err = np.std(E_clov, axis=0, ddof=1) / np.sqrt(N) * (t * t)
    t2Ep_err = np.std(E_plaq, axis=0, ddof=1) / np.sqrt(N) * (t * t)
    W_curves_c = np.array([t * CubicSpline(t, t * t * E_clov[i])(t, 1) for i in range(N)])
    W_curves_p = np.array([t * CubicSpline(t, t * t * E_plaq[i])(t, 1) for i in range(N)])

    return dict(
        n_configs=N,
        t=t,
        t0_clov=t0_c, t0_clov_err=err_t0_final,
        t0_clov_err_jk1=err_t0_jk1, t0_clov_err_4ch=err_t0_4ch,
        sqrt_t0_clov=float(np.sqrt(t0_c)), sqrt_t0_clov_err=err_st0_final,
        w0_clov=w0_c, w0_clov_err=err_w0_final,
        w0_clov_err_jk1=err_w0_jk1, w0_clov_err_4ch=err_w0_4ch,
        t0_plaq=t0_p, t0_plaq_err=jackknife_err(jk_t0_p),
        sqrt_t0_plaq=float(np.sqrt(t0_p)), sqrt_t0_plaq_err=jackknife_err(jk_t0_p) / (2.0 * np.sqrt(t0_p)),
        w0_plaq=w0_p, w0_plaq_err=jackknife_err(jk_w0_p),
        sqrt_t0_over_w0=float(np.sqrt(t0_c) / w0_c),
        sqrt_t0_over_w0_err=jackknife_err(jk_ratio),
        block_errs=block_errs,
        per_chain=per_chain,
        Q_t0_mean=float(np.mean(Q_at_t0)),
        Q_t0_std=float(np.std(Q_at_t0, ddof=1)),
        Q_t0_min=float(np.min(Q_at_t0)),
        Q_t0_max=float(np.max(Q_at_t0)),
        chi_top_a4=chi_top_a4,
        curves=dict(
            t=t,
            t2Ec=t * t * mean_Ec, t2Ec_err=t2Ec_err,
            t2Ep=t * t * mean_Ep, t2Ep_err=t2Ep_err,
            Wc=t * sp_c(t, 1), Wc_err=np.std(W_curves_c, axis=0, ddof=1) / np.sqrt(N),
            Wp=t * sp_p(t, 1), Wp_err=np.std(W_curves_p, axis=0, ddof=1) / np.sqrt(N),
        ),
    )


# ==================== STATIC POTENTIAL & SOMMER SCALES r0, r1 ====================

def fit_V_from_W(W_mean_r, W_err_r, T_min=3, T_max=6):
    """
    Extract V(r) from W(r, T) over [T_min, T_max] via weighted log-linear fit
    log W(r, T) = log C - V * T (equivalent to weighted effective-mass plateau).
    Uses inverse-variance weights on log W(r, T).
    """
    Ts = np.arange(T_min, T_max + 1, dtype=np.float64)
    Ws = W_mean_r[T_min - 1:T_max]
    Es = W_err_r[T_min - 1:T_max]
    # Keep only positive points with SNR > 2.5
    good = (Ws > 0) & (Es > 0) & (Ws / Es > 2.5)
    if np.sum(good) < 2:
        return np.nan, np.nan
    Ts, Ws, Es = Ts[good], Ws[good], Es[good]
    y = np.log(Ws)
    sy = Es / Ws
    w = 1.0 / (sy * sy)
    S0 = np.sum(w)
    S1 = np.sum(w * Ts)
    S2 = np.sum(w * Ts * Ts)
    Sy = np.sum(w * y)
    STy = np.sum(w * Ts * y)
    det = S0 * S2 - S1 * S1
    if det <= 0:
        return np.nan, np.nan
    slope = (S0 * STy - S1 * Sy) / det
    intercept = (S2 * Sy - S1 * STy) / det
    V = -slope
    chi2 = np.sum(w * (y - (intercept + slope * Ts)) ** 2)
    dof = max(1, len(Ts) - 2)
    return float(V), float(chi2 / dof)


def fit_V_2exp_from_W(W_mean_r, W_err_r, T_max=7):
    """
    2-exponential ground-state extraction:
      W(r, T) = c0 * exp(-V0 * T) * (1 + a1 * exp(-dE * T)),  a1 >= 0, dE >= 0.15
    Removes residual excited-state contamination at larger r (r = 5..7) where
    single-exponential plateaus only settle by T = 4-5.
    """
    Ts = np.arange(1, T_max + 1, dtype=np.float64)
    Ws = W_mean_r[:T_max]
    Es = W_err_r[:T_max]
    good = (Ws > 0) & (Es > 0) & (Ws / Es > 2.5)
    Ts, Ws, Es = Ts[good], Ws[good], Es[good]
    if len(Ts) < 5:
        return np.nan, np.nan
    v0_init = np.log(Ws[2] / Ws[3]) if len(Ws) >= 4 else 0.5
    c0_init = Ws[2] * np.exp(v0_init * Ts[2])
    def res(p):
        c0, v0, a1, dE = p
        model = c0 * np.exp(-v0 * Ts) * (1.0 + a1 * np.exp(-dE * Ts))
        return (model - Ws) / Es
    try:
        sol = least_squares(res, [c0_init, v0_init, 0.1, 0.5],
                            bounds=([0.0, 0.0, 0.0, 0.15], [10.0, 3.0, 5.0, 5.0]),
                            max_nfev=400)
        chi2 = float(np.sum(sol.fun ** 2))
        dof = max(1, len(Ts) - 4)
        return float(sol.x[1]), float(chi2 / dof)
    except Exception:
        return np.nan, np.nan


def fit_cornell(r_vals, rI_vals, V_vals, V_errs, labels=None,
                coulomb_rI=False, fit_gamma=False, on_axis_only=False,
                r_min=1.7, r_max=6.5):
    """
    Fit Cornell potential:
      - default:    V(r) = V0 + sigma * r - c / r
      - coulomb_rI: V(r) = V0 + sigma * r - c / r_I(r)  (tree-level lattice Coulomb propagator)
      - fit_gamma:  V(r) = V0 + sigma * r - c / r - gamma * (1/r_I(r) - 1/r) (Michael-Bali / SESAM)
    Returns dict with V0, sigma, c, gamma, r0, r1, chi2_dof, n_pts.
    """
    mask = np.isfinite(V_vals) & np.isfinite(V_errs) & (V_errs > 0) & (r_vals >= r_min) & (r_vals <= r_max)
    if on_axis_only and labels is not None:
        mask &= np.array([lbl.endswith(',0,0') for lbl in labels], dtype=bool)
    r_raw = r_vals[mask]
    rI_m = rI_vals[mask]
    V_m = V_vals[mask]
    E_m = V_errs[mask]
    w = 1.0 / (E_m * E_m)

    if fit_gamma:
        X = np.column_stack([
            np.ones_like(r_raw),
            r_raw,
            -1.0 / r_raw,
            -(1.0 / rI_m - 1.0 / r_raw),
        ])
    elif coulomb_rI:
        X = np.column_stack([np.ones_like(r_raw), r_raw, -1.0 / rI_m])
    else:
        X = np.column_stack([np.ones_like(r_raw), r_raw, -1.0 / r_raw])

    XtW = X.T * w
    beta = np.linalg.solve(XtW @ X, XtW @ V_m)
    pred = X @ beta
    chi2 = float(np.sum(w * (V_m - pred) ** 2))
    dof = max(1, len(V_m) - X.shape[1])

    V0, sigma, c = float(beta[0]), float(beta[1]), float(beta[2])
    gamma = float(beta[3]) if fit_gamma else (c if coulomb_rI else 0.0)
    r0 = float(np.sqrt((1.65 - c) / sigma)) if (sigma > 0 and 1.65 > c) else np.nan
    r1 = float(np.sqrt((1.00 - c) / sigma)) if (sigma > 0 and 1.00 > c) else np.nan
    return dict(V0=V0, sigma=sigma, c=c, gamma=gamma, r0=r0, r1=r1, chi2_dof=chi2 / dof, n_pts=int(len(V_m)))


def analyze_static_potential(wl_records, meta):
    orbits = meta['orbits']
    labels = [o['label'] for o in orbits]
    r_raw = np.array([o['r'] for o in orbits], dtype=np.float64)
    orbit_vecs = {o['label']: o['vecs'][0] for o in orbits}
    rI_map = compute_tree_level_rI(orbit_vecs, L_fft=128)
    r_I = np.array([rI_map[lbl] for lbl in labels], dtype=np.float64)
    max_T = meta['max_T']
    N = len(wl_records)
    chains = [r['chain'] for r in wl_records]

    # Shape: [N, n_orbits, max_T]
    W_all = np.zeros((N, len(labels), max_T), dtype=np.float64)
    for i, rec in enumerate(wl_records):
        for j, lbl in enumerate(labels):
            W_all[i, j, :] = rec['W'][lbl]

    W_mean = np.mean(W_all, axis=0)
    W_err  = np.std(W_all, axis=0, ddof=1) / np.sqrt(N)

    # Effective potential V_eff(r, T) = ln(W(r, T) / W(r, T+1)) with jackknife errors
    Veff = np.full((len(labels), max_T - 1), np.nan)
    Veff_err = np.full((len(labels), max_T - 1), np.nan)
    for j in range(len(labels)):
        for T in range(max_T - 1):
            if W_mean[j, T] > 0 and W_mean[j, T + 1] > 0:
                Veff[j, T] = np.log(W_mean[j, T] / W_mean[j, T + 1])
                jk_v = []
                for i in range(N):
                    m0 = (N * W_mean[j, T] - W_all[i, j, T]) / (N - 1)
                    m1 = (N * W_mean[j, T + 1] - W_all[i, j, T + 1]) / (N - 1)
                    if m0 > 0 and m1 > 0:
                        jk_v.append(np.log(m0 / m1))
                if len(jk_v) == N:
                    Veff_err[j, T] = jackknife_err(jk_v)

    # Build 20 contiguous blocks across the 4 chains (5 blocks/chain) for block jackknife
    n_blocks_per_chain = 5
    blocks = []
    for cid in CHAINS:
        cidx = [i for i, ch in enumerate(chains) if ch == cid]
        for b in np.array_split(cidx, n_blocks_per_chain):
            if len(b) > 0:
                blocks.append(list(b))
    nb = len(blocks)

    def extract_V(W_sub_mean, W_sub_err, mode, T_min, T_max):
        V_arr = np.full(len(labels), np.nan)
        for j in range(len(labels)):
            if mode == '2exp':
                v, _ = fit_V_2exp_from_W(W_sub_mean[j], W_sub_err[j], T_max=T_max)
            else:
                v, _ = fit_V_from_W(W_sub_mean[j], W_sub_err[j], T_min=T_min, T_max=T_max)
            V_arr[j] = v
        return V_arr

    def run_full_fit(mode='1exp', T_min=3, T_max=6, coulomb_rI=False, fit_gamma=True,
                     on_axis_only=False, r_min=1.7, r_max=6.5):
        V_blk = np.zeros((nb, len(labels)))
        for b in range(nb):
            drop = set(blocks[b])
            keep = [i for i in range(N) if i not in drop]
            Wm = np.mean(W_all[keep], axis=0)
            We = np.std(W_all[keep], axis=0, ddof=1) / np.sqrt(len(keep))
            V_blk[b] = extract_V(Wm, We, mode, T_min, T_max)

        V_central = extract_V(W_mean, W_err, mode, T_min, T_max)
        V_errs = np.array([jackknife_err(V_blk[:, j]) if np.all(np.isfinite(V_blk[:, j])) else np.nan for j in range(len(labels))])

        fit_c = fit_cornell(r_raw, r_I, V_central, V_errs, labels=labels,
                            coulomb_rI=coulomb_rI, fit_gamma=fit_gamma,
                            on_axis_only=on_axis_only, r_min=r_min, r_max=r_max)

        jk_r0, jk_r1, jk_sig, jk_c = [], [], [], []
        for b in range(nb):
            fb = fit_cornell(r_raw, r_I, V_blk[b], V_errs, labels=labels,
                             coulomb_rI=coulomb_rI, fit_gamma=fit_gamma,
                             on_axis_only=on_axis_only, r_min=r_min, r_max=r_max)
            jk_r0.append(fb['r0']); jk_r1.append(fb['r1'])
            jk_sig.append(fb['sigma']); jk_c.append(fb['c'])

        fit_c['r0_err'] = jackknife_err(jk_r0)
        fit_c['r1_err'] = jackknife_err(jk_r1)
        fit_c['sigma_err'] = jackknife_err(jk_sig)
        fit_c['c_err'] = jackknife_err(jk_c)
        fit_c['V'] = V_central
        fit_c['V_err'] = V_errs
        return fit_c

    # Primary: 2-exponential ground state (T=1..7) + Michael-Bali gamma-corrected Cornell fit (r in [1.7, 6.5])
    primary = run_full_fit(mode='2exp', T_min=1, T_max=7, coulomb_rI=False, fit_gamma=True, r_min=1.7, r_max=6.5)

    # Systematic variations across plateau windows, Coulomb treatment, and r-range
    variations = {}
    configs = [
        ('2exp_T1-8_gamma',     dict(mode='2exp', T_min=1, T_max=8, fit_gamma=True,  r_min=1.7, r_max=6.5)),
        ('2exp_T1-7_coulombRI', dict(mode='2exp', T_min=1, T_max=7, coulomb_rI=True, fit_gamma=False, r_min=1.7, r_max=6.5)),
        ('2exp_T1-7_r2.0-7.0',  dict(mode='2exp', T_min=1, T_max=7, fit_gamma=True,  r_min=2.0, r_max=7.0)),
        ('1exp_T4-7_gamma',     dict(mode='1exp', T_min=4, T_max=7, fit_gamma=True,  r_min=1.7, r_max=6.5)),
        ('1exp_T4-7_coulombRI', dict(mode='1exp', T_min=4, T_max=7, coulomb_rI=True, fit_gamma=False, r_min=1.7, r_max=6.5)),
        ('1exp_T3-6_gamma',     dict(mode='1exp', T_min=3, T_max=6, fit_gamma=True,  r_min=1.7, r_max=6.5)),
        ('1exp_T3-7_gamma',     dict(mode='1exp', T_min=3, T_max=7, fit_gamma=True,  r_min=1.7, r_max=6.5)),
        ('1exp_T4-7_onaxis',    dict(mode='1exp', T_min=4, T_max=7, fit_gamma=False, on_axis_only=True, r_min=2.0, r_max=7.0)),
    ]
    for name, kw in configs:
        res = run_full_fit(**kw)
        variations[name] = {k: v for k, v in res.items() if k not in ('V', 'V_err')}

    # Independent 4-chain check for r0/a (using T=4..7 clean plateau per chain)
    per_chain_r0 = {}
    for cid in CHAINS:
        cidx = [i for i, ch in enumerate(chains) if ch == cid]
        Wm = np.mean(W_all[cidx], axis=0)
        We = np.std(W_all[cidx], axis=0, ddof=1) / np.sqrt(len(cidx))
        Vc = extract_V(Wm, We, '1exp', 4, 7)
        fc = fit_cornell(r_raw, r_I, Vc, primary['V_err'] * 2.0, labels=labels,
                         fit_gamma=True, r_min=1.7, r_max=6.5)
        per_chain_r0[cid] = dict(n=len(cidx), r0=fc['r0'], r1=fc['r1'], sigma=fc['sigma'], c=fc['c'])

    # Systematic error estimate = half-spread across all clean ground-state variations (2-exp + T>=4)
    clean_keys = [k for k in variations if k.startswith('2exp_') or k.startswith('1exp_T4-')]
    clean_r0s = [primary['r0']] + [variations[k]['r0'] for k in clean_keys if np.isfinite(variations[k]['r0'])]
    clean_r1s = [primary['r1']] + [variations[k]['r1'] for k in clean_keys if np.isfinite(variations[k]['r1'])]
    r0_sys = 0.5 * (max(clean_r0s) - min(clean_r0s))
    r1_sys = 0.5 * (max(clean_r1s) - min(clean_r1s))

    return dict(
        n_configs=N,
        labels=labels,
        r_raw=r_raw,
        r_I=r_I,
        V=primary['V'],
        V_err=primary['V_err'],
        Veff=Veff,
        Veff_err=Veff_err,
        primary={k: v for k, v in primary.items() if k not in ('V', 'V_err')},
        r0_sys=float(r0_sys),
        r1_sys=float(r1_sys),
        variations=variations,
        per_chain=per_chain_r0,
    )


# ==================== PLOTTING ====================

def make_figures(wf, sp):
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'legend.fontsize': 8.5,
        'figure.dpi': 160,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))

    # --- Panel A: t^2 E(t) -> t0 ---
    ax = axes[0, 0]
    cv = wf['curves']
    t = cv['t']
    ax.plot(t, cv['t2Ec'], color='#1f77b4', lw=2.0, label=f"Clover: $t_0/a^2 = {wf['t0_clov']:.4f} \\pm {wf['t0_clov_err']:.4f}$")
    ax.fill_between(t, cv['t2Ec'] - cv['t2Ec_err'], cv['t2Ec'] + cv['t2Ec_err'], color='#1f77b4', alpha=0.25)
    ax.plot(t, cv['t2Ep'], color='#ff7f0e', lw=1.6, ls='--', label=f"Plaquette: $t_0/a^2 = {wf['t0_plaq']:.4f} \\pm {wf['t0_plaq_err']:.4f}$")
    ax.fill_between(t, cv['t2Ep'] - cv['t2Ep_err'], cv['t2Ep'] + cv['t2Ep_err'], color='#ff7f0e', alpha=0.18)
    ax.axhline(0.3, color='k', ls=':', lw=1.0)
    ax.axvline(wf['t0_clov'], color='#1f77b4', ls=':', lw=1.1)
    ax.scatter([wf['t0_clov']], [0.3], color='#1f77b4', zorder=5, s=45)
    ax.set_xlabel(r'Wilson flow time $t / a^2$')
    ax.set_ylabel(r'$t^2 \langle E(t) \rangle$')
    ax.set_title(r'(a) Gradient Flow Scale $t_0$ ($32^4$, $N_f=2$, $\beta=5.6, \kappa=0.156$)')
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, max(0.45, np.max(cv['t2Ec']) * 1.05))
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')

    # --- Panel B: W(t) = t d/dt [t^2 E(t)] -> w0 ---
    ax = axes[0, 1]
    ax.plot(t, cv['Wc'], color='#2ca02c', lw=2.0, label=f"Clover: $w_0/a = {wf['w0_clov']:.4f} \\pm {wf['w0_clov_err']:.4f}$")
    ax.fill_between(t, cv['Wc'] - cv['Wc_err'], cv['Wc'] + cv['Wc_err'], color='#2ca02c', alpha=0.25)
    ax.plot(t, cv['Wp'], color='#d62728', lw=1.6, ls='--', label=f"Plaquette: $w_0/a = {wf['w0_plaq']:.4f} \\pm {wf['w0_plaq_err']:.4f}$")
    ax.fill_between(t, cv['Wp'] - cv['Wp_err'], cv['Wp'] + cv['Wp_err'], color='#d62728', alpha=0.18)
    ax.axhline(0.3, color='k', ls=':', lw=1.0)
    ax.axvline(wf['w0_clov'] ** 2, color='#2ca02c', ls=':', lw=1.1)
    ax.scatter([wf['w0_clov'] ** 2], [0.3], color='#2ca02c', zorder=5, s=45)
    ax.set_xlabel(r'Wilson flow time $t / a^2$')
    ax.set_ylabel(r'$W(t) = t\,\frac{d}{dt}[t^2 \langle E(t) \rangle]$')
    ax.set_title(r'(b) BMW Flow Scale $w_0$ ($W(w_0^2) = 0.3$)')
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, max(0.45, np.max(cv['Wc']) * 1.08))
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')

    # --- Panel C: Static Quark-Antiquark Potential V(r) & Cornell fit ---
    ax = axes[1, 0]
    p = sp['primary']
    r_raw = sp['r_raw']
    r_I = sp['r_I']
    V = sp['V']
    Ve = sp['V_err']
    labels = sp['labels']
    on_axis = np.array([lbl.endswith(',0,0') for lbl in labels])
    # Tree-level corrected potential points: V_corr = V + gamma * (1/r_I - 1/r)
    V_corr = V + p['gamma'] * (1.0 / r_I - 1.0 / r_raw)
    ok = np.isfinite(V_corr) & np.isfinite(Ve)
    ax.errorbar(r_raw[ok & on_axis], V_corr[ok & on_axis], yerr=Ve[ok & on_axis],
                fmt='o', color='#1f77b4', ms=5.5, capsize=2.5, label='On-axis (tree-level corrected)')
    ax.errorbar(r_raw[ok & ~on_axis], V_corr[ok & ~on_axis], yerr=Ve[ok & ~on_axis],
                fmt='s', color='#9467bd', ms=4.8, capsize=2.5, label='Off-axis (tree-level corrected)')

    r_line = np.linspace(1.0, 7.5, 400)
    V_line = p['V0'] + p['sigma'] * r_line - p['c'] / r_line
    ax.plot(r_line, V_line, 'k-', lw=1.8,
            label=f"Cornell fit ($\\chi^2/\\mathrm{{dof}}={p['chi2_dof']:.2f}$)\n"
                  f"$\\sigma a^2={p['sigma']:.5f}$, $c={p['c']:.3f}$")
    ax.axvline(p['r1'], color='#ff7f0e', ls=':', lw=1.2, label=f"$r_1/a = {p['r1']:.3f} \\pm {p['r1_err']:.3f}$")
    ax.axvline(p['r0'], color='#d62728', ls='--', lw=1.4, label=f"$r_0/a = {p['r0']:.3f} \\pm {p['r0_err']:.3f}$ (stat) $\\pm {sp['r0_sys']:.3f}$ (sys)")
    ax.axvspan(5.11 - 0.03, 5.11 + 0.03, color='gray', alpha=0.28, label='SESAM ref: $r_0/a = 5.11(3)$')
    ax.set_xlabel(r'Static quark separation $r / a$')
    ax.set_ylabel(r'Static potential $a V(r)$')
    ax.set_title(r'(c) Static Quark Potential $V(r)$ & Sommer Scales $r_0, r_1$')
    ax.set_xlim(0.7, 7.8)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=7.8)

    # --- Panel D: Effective Potential Plateaus V_eff(r, T) ---
    ax = axes[1, 1]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    show_orbits = ['1,0,0', '2,0,0', '3,0,0', '4,0,0', '5,0,0', '6,0,0']
    Ts = np.arange(1, sp['Veff'].shape[1] + 1)
    for idx_c, lbl in enumerate(show_orbits):
        j = labels.index(lbl)
        ve = sp['Veff'][j]
        vee = sp['Veff_err'][j]
        good = np.isfinite(ve) & np.isfinite(vee) & (vee < 0.08)
        ax.errorbar(Ts[good] + 0.04 * (idx_c - 2.5), ve[good], yerr=vee[good],
                    fmt='o-', ms=4.5, lw=1.2, capsize=2.5, color=colors[idx_c], label=f'$r={lbl[0]}a$')
        if np.isfinite(V[j]):
            ax.hlines(V[j], 3.8, 7.2, colors=colors[idx_c], linestyles='--', lw=1.1, alpha=0.8)
    ax.axvspan(3.85, 7.15, color='#2ca02c', alpha=0.07, label='Asymptotic plateau ($T \\geq 4$, 2-exp)')
    ax.set_xlabel(r'Euclidean time $T / a$')
    ax.set_ylabel(r'$a V_{\mathrm{eff}}(r, T) = \ln[W(r,T)/W(r,T+1)]$')
    ax.set_title(r'(d) APE-Smeared Effective Potential Plateaus ($N_{\mathrm{APE}}=20, \alpha=0.5$)')
    ax.set_xlim(0.6, 7.6)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', ncol=2, fontsize=8)

    fig.suptitle(r'Scale Determination: $32^4$ $N_f=2$ Dynamical Wilson QCD ($\beta=5.60, \kappa=0.1560$)',
                 fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = FIG_DIR / 'scale_determination.png'
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main():
    meta = json.loads((RES_DIR / 'measurement_meta.json').read_text())
    wf_records = [json.loads(l) for l in (RES_DIR / 'wilson_flow.jsonl').open() if l.strip()]
    wl_records = [json.loads(l) for l in (RES_DIR / 'wilson_loops.jsonl').open() if l.strip()]

    wf = analyze_wilson_flow(wf_records)
    sp = analyze_static_potential(wl_records, meta)
    fig_path = make_figures(wf, sp)

    # Physical lattice spacing conversions
    p = sp['primary']
    r0_tot_err = float(np.hypot(p['r0_err'], sp['r0_sys']))
    r1_tot_err = float(np.hypot(p['r1_err'], sp['r1_sys']))

    def a_from(phys_fm, phys_err, lat_val, lat_err):
        a = phys_fm / lat_val
        rel = np.hypot(phys_err / phys_fm, lat_err / lat_val)
        a_err = a * rel
        ainv = HBAR_C / a
        ainv_err = ainv * rel
        return dict(a_fm=float(a), a_fm_err=float(a_err), ainv_gev=float(ainv), ainv_gev_err=float(ainv_err), L_fm=float(32.0 * a))

    conversions = {
        'r0_SESAM_0.50fm':         a_from(0.500,   0.000,   p['r0'],           r0_tot_err),
        'r0_Nf2_0.474fm':          a_from(0.474,   0.011,   p['r0'],           r0_tot_err),
        'sqrt_t0_Nf2_0.1535fm':    a_from(0.1535,  0.0012,  wf['sqrt_t0_clov'], wf['sqrt_t0_clov_err']),
        'sqrt_t0_Nf2p1_0.14464fm': a_from(0.14464, 0.00087, wf['sqrt_t0_clov'], wf['sqrt_t0_clov_err']),
        'w0_Nf2_0.1757fm':         a_from(0.1757,  0.0012,  wf['w0_clov'],      wf['w0_clov_err']),
        'w0_Nf2p1_0.17355fm':      a_from(0.17355, 0.00092, wf['w0_clov'],      wf['w0_clov_err']),
    }

    ratios = dict(
        sqrt_t0_over_w0=wf['sqrt_t0_over_w0'],
        sqrt_t0_over_w0_err=wf['sqrt_t0_over_w0_err'],
        r0_over_sqrt_t0=float(p['r0'] / wf['sqrt_t0_clov']),
        r0_over_sqrt_t0_err=float((p['r0'] / wf['sqrt_t0_clov']) * np.hypot(r0_tot_err / p['r0'], wf['sqrt_t0_clov_err'] / wf['sqrt_t0_clov'])),
        r0_over_w0=float(p['r0'] / wf['w0_clov']),
        r0_over_w0_err=float((p['r0'] / wf['w0_clov']) * np.hypot(r0_tot_err / p['r0'], wf['w0_clov_err'] / wf['w0_clov'])),
        r0_over_r1=float(p['r0'] / p['r1']),
        r0_over_r1_err=float((p['r0'] / p['r1']) * np.hypot(r0_tot_err / p['r0'], r1_tot_err / p['r1'])),
    )

    summary = dict(
        wilson_flow={k: v for k, v in wf.items() if k not in ('t', 'curves')},
        static_potential=dict(
            n_configs=sp['n_configs'],
            primary=p,
            r0_sys=sp['r0_sys'],
            r1_sys=sp['r1_sys'],
            r0_tot_err=r0_tot_err,
            r1_tot_err=r1_tot_err,
            variations=sp['variations'],
            per_chain=sp['per_chain'],
            potential_table=[
                dict(label=sp['labels'][i], r=float(sp['r_raw'][i]), r_I=float(sp['r_I'][i]),
                     V=float(sp['V'][i]) if np.isfinite(sp['V'][i]) else None,
                     V_err=float(sp['V_err'][i]) if np.isfinite(sp['V_err'][i]) else None)
                for i in range(len(sp['labels']))
            ],
        ),
        ratios=ratios,
        physical_scale=conversions,
        figure=str(fig_path),
    )
    out_json = RES_DIR / 'scale_summary.json'
    out_json.write_text(json.dumps(summary, indent=2) + '\n')

    # Print crisp terminal report
    print("=" * 78)
    print("32^4 Nf=2 WILSON ENSEMBLE (beta=5.6, kappa=0.156) — SCALE DETERMINATION")
    print("=" * 78)
    print(f"\n[1] WILSON FLOW (N = {wf['n_configs']} configs across 4 independent chains)")
    print(f"  Clover (primary):")
    print(f"    t0 / a^2     = {wf['t0_clov']:.5f} +/- {wf['t0_clov_err']:.5f}  (jk1={wf['t0_clov_err_jk1']:.5f}, 4ch={wf['t0_clov_err_4ch']:.5f})")
    print(f"    sqrt(t0) / a = {wf['sqrt_t0_clov']:.5f} +/- {wf['sqrt_t0_clov_err']:.5f}")
    print(f"    w0 / a       = {wf['w0_clov']:.5f} +/- {wf['w0_clov_err']:.5f}  (jk1={wf['w0_clov_err_jk1']:.5f}, 4ch={wf['w0_clov_err_4ch']:.5f})")
    print(f"  Plaquette (discretization check):")
    print(f"    t0 / a^2     = {wf['t0_plaq']:.5f} +/- {wf['t0_plaq_err']:.5f}")
    print(f"    w0 / a       = {wf['w0_plaq']:.5f} +/- {wf['w0_plaq_err']:.5f}")
    print(f"  Per-chain consistency (Clover):")
    for cid, d in wf['per_chain'].items():
        print(f"    {cid:14s} (n={d['n']:2d}): t0/a^2={d['t0_clov']:.5f}, sqrt(t0)/a={d['sqrt_t0_clov']:.5f}, w0/a={d['w0_clov']:.5f}")
    print(f"  Topology at t=t0: <Q>={wf['Q_t0_mean']:+.3f}, std(Q)={wf['Q_t0_std']:.3f}, range=[{wf['Q_t0_min']:+.2f}, {wf['Q_t0_max']:+.2f}], chi_top*a^4={wf['chi_top_a4']:.3e}")

    print(f"\n[2] STATIC QUARK POTENTIAL & SOMMER SCALES (N = {sp['n_configs']} configs, 20 APE sweeps)")
    print(f"  Primary fit (2-exp T=1..7, r in [1.7, 6.5], tree-level gamma corrected, chi2/dof={p['chi2_dof']:.2f}, n_pts={p['n_pts']}):")
    print(f"    r0 / a   = {p['r0']:.4f} +/- {p['r0_err']:.4f} (stat) +/- {sp['r0_sys']:.4f} (sys)  [total: +/- {r0_tot_err:.4f}]")
    print(f"    SESAM ref (Bali et al. hep-lat/0003012): r0 / a = 5.11(3)")
    print(f"    r1 / a   = {p['r1']:.4f} +/- {p['r1_err']:.4f} (stat) +/- {sp['r1_sys']:.4f} (sys)  [total: +/- {r1_tot_err:.4f}]")
    print(f"    sigma*a^2 = {p['sigma']:.6f} +/- {p['sigma_err']:.6f}  |  c = {p['c']:.4f} +/- {p['c_err']:.4f}  |  gamma = {p['gamma']:.4f}")
    print("  Fit-window & method stability:")
    for k, v in sp['variations'].items():
        print(f"    {k:20s}: r0/a={v['r0']:.4f}({v['r0_err']:.4f}), r1/a={v['r1']:.4f}({v['r1_err']:.4f}), c={v['c']:.3f}, chi2/dof={v['chi2_dof']:.2f}")
    print("  Per-chain Sommer r0/a (T=4..7):")
    for cid, d in sp['per_chain'].items():
        print(f"    {cid:14s} (n={d['n']:2d}): r0/a={d['r0']:.4f}, r1/a={d['r1']:.4f}, sigma*a^2={d['sigma']:.5f}")

    print("\n[3] DIMENSIONLESS UNIVERSAL RATIOS")
    w0_over_st0 = 1.0 / ratios['sqrt_t0_over_w0']
    w0_over_st0_err = ratios['sqrt_t0_over_w0_err'] / (ratios['sqrt_t0_over_w0'] ** 2)
    print(f"    w0 / sqrt(t0) = {w0_over_st0:.4f} +/- {w0_over_st0_err:.4f}  (pure-gauge continuum ~1.03, light Nf=2 ~1.14)")
    print(f"    sqrt(t0) / w0 = {ratios['sqrt_t0_over_w0']:.4f} +/- {ratios['sqrt_t0_over_w0_err']:.4f}")
    print(f"    r0 / sqrt(t0) = {ratios['r0_over_sqrt_t0']:.4f} +/- {ratios['r0_over_sqrt_t0_err']:.4f}  (continuum Nf=0..2 ~3.04-3.15)")
    print(f"    r0 / w0       = {ratios['r0_over_w0']:.4f} +/- {ratios['r0_over_w0_err']:.4f}  (pure-gauge/heavy Nf=2 ~2.95-3.05)")
    print(f"    r0 / r1       = {ratios['r0_over_r1']:.4f} +/- {ratios['r0_over_r1_err']:.4f}")

    print("\n[4] PHYSICAL LATTICE SPACING a [fm], a^-1 [GeV], AND BOX SIZE L = 32a [fm]")
    for k, d in conversions.items():
        print(f"    {k:25s}: a = {d['a_fm']:.5f} +/- {d['a_fm_err']:.5f} fm  |  a^-1 = {d['ainv_gev']:.4f} +/- {d['ainv_gev_err']:.4f} GeV  |  L = {d['L_fm']:.2f} fm")

    print(f"\nSaved summary: {out_json}")
    print(f"Saved figure:  {fig_path}")


if __name__ == '__main__':
    main()
