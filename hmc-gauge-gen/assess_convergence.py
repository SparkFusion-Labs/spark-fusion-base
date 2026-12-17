"""Exact four-chain thermalization & convergence monitor (ArviZ 0.22.0 + independent rank R-hat cross-check)."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, rankdata

REQUIRED_OBSERVABLES = [
    'plaquette',
    'plaquette_imag',
    'plaquette_trace_squared',
    'power_axis0_wave1',
    'power_axis0_wave2',
    'power_axis1_wave1',
    'power_axis1_wave2',
    'power_axis2_wave1',
    'power_axis2_wave2',
    'power_axis3_wave1',
    'power_axis3_wave2',
    'rectangle',
]

EXTRA_OBSERVABLES = ['qcharge', 'ploop_abs']


def classical_rhat(x):
    m, n = x.shape
    w = np.var(x, axis=1, ddof=1).mean()
    b = n * np.var(x.mean(axis=1), ddof=1)
    return float(np.sqrt(((n - 1) * w / n + b / n) / w))


def independent_rank_rhat(x):
    half = x.shape[1] // 2
    split = np.concatenate([x[:, :half], x[:, -half:]], axis=0)

    def ranked(z):
        ranks = rankdata(z, method='average').reshape(z.shape)
        scores = norm.ppf((ranks - 3.0 / 8.0) / (z.size + 0.25))
        return classical_rhat(scores)

    bulk = ranked(split)
    folded = ranked(np.abs(split - np.median(split)))
    return dict(rank_split=bulk, folded_split=folded, maximum=max(bulk, folded))


def num(val):
    f = float(np.asarray(val).reshape(-1)[0])
    return f if math.isfinite(f) else None


def diagnose_window(x, rhat_max=1.01, ess_min=400, min_draws=100, strict=True):
    x = np.asarray(x, dtype=float)
    m, n = x.shape
    if m < 2 or n < 16 or not np.isfinite(x).all():
        return dict(gate_passed=False, reason='Need >=2 finite chains with >=16 draws')
    if np.ptp(x) == 0 or any(np.ptp(row) == 0 for row in x):
        return dict(gate_passed=False, reason='Constant chain')

    rhat = num(az.rhat(x, method='rank'))
    ind = independent_rank_rhat(x)
    rhat_diff = abs(rhat - ind['maximum']) if rhat is not None else None
    assert rhat_diff is not None and rhat_diff < 1e-11, f'ArviZ vs independent R-hat mismatch: {rhat} vs {ind["maximum"]}'

    bulk = num(az.ess(x, method='bulk'))
    tail = num(az.ess(x, method='tail'))
    mean_ess = num(az.ess(x, method='mean'))
    mcse = num(az.mcse(x, method='mean'))

    if strict:
        passed = (
            n >= min_draws
            and all(v is not None for v in (rhat, bulk, tail, mean_ess, mcse))
            and rhat < rhat_max
            and bulk > ess_min
            and tail > ess_min
        )
    else:
        passed = (
            n >= min_draws
            and all(v is not None for v in (rhat, bulk, tail, mean_ess, mcse))
            and rhat <= rhat_max
            and bulk >= ess_min
            and tail >= ess_min
        )

    tau_int = (x.size / mean_ess) if (mean_ess and mean_ess > 0) else None
    return dict(
        chains=m,
        draws_per_chain=n,
        mean=float(x.mean()),
        std=float(x.std(ddof=1)),
        chain_means=[float(v) for v in x.mean(axis=1)],
        rank_split_rhat=rhat,
        independent_rank_rhat=ind['maximum'],
        rhat_crosscheck_diff=rhat_diff,
        bulk_ess=bulk,
        tail_ess=tail,
        mean_ess=mean_ess,
        mcse=mcse,
        tau_int_steps=tau_int,
        gate_passed=bool(passed),
    )


def load_chain(chain_dir):
    path = chain_dir / 'results.jsonl'
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    rows.sort(key=lambda r: r['trajectory'])
    expected = list(range(1, len(rows) + 1))
    assert [r['trajectory'] for r in rows] == expected, f'Noncontiguous trajectories in {chain_dir}'
    for r in rows:
        assert not r.get('aborted', False), f'Aborted traj in {chain_dir}: {r["trajectory"]}'
        assert r.get('solver_breakdowns', 0) == 0, f'Breakdown in {chain_dir}: {r["trajectory"]}'
        assert r['su3_u_err'] <= 1e-11 and r['su3_det_err'] <= 1e-11, f'SU3 error in {chain_dir}: {r["trajectory"]}'
        if not r['accepted']:
            assert r['full_observables'] == r['full_observables_before'], f'Lost rejection self-transition in {chain_dir}: {r["trajectory"]}'
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--chains', nargs='+', required=True)
    p.add_argument('--rhat-max', type=float, default=1.01)
    p.add_argument('--ess-min', type=float, default=400.0)
    p.add_argument('--min-window-draws', type=int, default=100)
    p.add_argument('--check-every', type=int, default=100)
    p.add_argument('--consecutive-checks', type=int, default=3)
    p.add_argument('--tol', type=float, default=1e-10)
    a = p.parse_args()

    chains = {cid: load_chain(a.root / cid) for cid in a.chains}
    common = min(len(rows) for rows in chains.values())
    status_path = a.root / 'convergence-status.json'
    old = json.loads(status_path.read_text()) if status_path.exists() else {}

    chain_summaries = {}
    for cid, rows in chains.items():
        if not rows:
            chain_summaries[cid] = dict(completed=0, accepted=0)
            continue
        acc = sum(1 for r in rows if r['accepted'])
        rec = rows[-50:]
        rec_acc = sum(1 for r in rec if r['accepted']) / len(rec)
        mean_sec = sum(r['seconds'] for r in rec) / len(rec)
        max_res = max(r['max_true_res'] for r in rows)
        assert max_res <= 1.2 * a.tol, f'Solver residual violation in {cid}: {max_res}'
        chain_summaries[cid] = dict(
            completed=len(rows),
            accepted=acc,
            acceptance_overall=acc / len(rows),
            acceptance_recent50=rec_acc,
            mean_seconds_recent50=mean_sec,
            max_true_res=max_res,
            latest_plaquette=rows[-1]['full_observables']['plaquette'],
            latest_rectangle=rows[-1]['full_observables']['rectangle'],
            latest_qcharge=rows[-1]['qcharge'],
        )

    result = dict(
        updated_unix=time.time(),
        arviz_version=az.__version__,
        common_trajectory=common,
        chains=chain_summaries,
        policy=dict(
            rhat_max=a.rhat_max,
            ess_min=a.ess_min,
            min_window_draws=a.min_window_draws,
            check_every=a.check_every,
            consecutive_checks=a.consecutive_checks,
            strict_bounds=True,
        ),
        all_12_gate_passed=False,
        observables_qualified=False,
        qualification_checks=old.get('qualification_checks', []),
    )

    if common >= 32:
        diagnostics = {}
        all_passed = True
        worst_rhat = 0.0
        min_bulk_ess = float('inf')
        min_tail_ess = float('inf')

        for obs in REQUIRED_OBSERVABLES + EXTRA_OBSERVABLES:
            if obs == 'qcharge':
                vals = np.array([[r['qcharge'] for r in chains[cid][:common]] for cid in a.chains], dtype=float)
            elif obs == 'ploop_abs':
                vals = np.array([[math.hypot(r['ploop_re'], r['ploop_im']) for r in chains[cid][:common]] for cid in a.chains], dtype=float)
            else:
                vals = np.array([[r['full_observables'][obs] for r in chains[cid][:common]] for cid in a.chains], dtype=float)

            d_full = diagnose_window(vals, a.rhat_max, a.ess_min, a.min_window_draws, strict=True)
            d_half = diagnose_window(vals[:, common // 2:], a.rhat_max, a.ess_min, a.min_window_draws, strict=True)
            d_qtr = diagnose_window(vals[:, (3 * common) // 4:], a.rhat_max, a.ess_min, a.min_window_draws, strict=True)
            diagnostics[obs] = dict(full=d_full, last_half=d_half, last_quarter=d_qtr)

            if obs in REQUIRED_OBSERVABLES:
                for w in (d_half, d_qtr):
                    if not w['gate_passed']:
                        all_passed = False
                    if w.get('rank_split_rhat') is not None:
                        worst_rhat = max(worst_rhat, w['rank_split_rhat'])
                    if w.get('bulk_ess') is not None:
                        min_bulk_ess = min(min_bulk_ess, w['bulk_ess'])
                    if w.get('tail_ess') is not None:
                        min_tail_ess = min(min_tail_ess, w['tail_ess'])

        result['diagnostics'] = diagnostics
        result['all_12_gate_passed'] = bool(all_passed)
        result['summary_metrics'] = dict(
            worst_rhat_12obs_windows=worst_rhat,
            min_bulk_ess_12obs_windows=min_bulk_ess if math.isfinite(min_bulk_ess) else None,
            min_tail_ess_12obs_windows=min_tail_ess if math.isfinite(min_tail_ess) else None,
        )

        # Record formal check milestones every `check_every` trajectories once common >= 4 * min_window_draws
        checks = list(old.get('qualification_checks', []))
        min_first = 4 * a.min_window_draws
        if common >= min_first:
            if not checks or common >= checks[-1]['trajectory'] + a.check_every:
                checks.append(dict(
                    trajectory=common,
                    unix=time.time(),
                    passed=bool(all_passed),
                    worst_rhat=worst_rhat,
                    min_bulk_ess=min_bulk_ess,
                    min_tail_ess=min_tail_ess,
                ))
        result['qualification_checks'] = checks
        recent = checks[-a.consecutive_checks:]
        result['observables_qualified'] = (
            len(recent) == a.consecutive_checks
            and all(c['passed'] for c in recent)
            and bool(all_passed)
        )

        # Generate convergence plot
        fig, axes = plt.subplots(4, 2, figsize=(13, 12))
        plot_specs = [
            ('plaquette', 'Plaquette'),
            ('rectangle', 'Rectangle (2x1)'),
            ('power_axis0_wave1', 'Low-k Plaquette Power (axis0 wave1)'),
            ('qcharge', 'Topological Charge Q'),
        ]
        for row_idx, (key, title) in enumerate(plot_specs):
            if key == 'qcharge':
                vals = np.array([[r['qcharge'] for r in chains[cid][:common]] for cid in a.chains], dtype=float)
            else:
                vals = np.array([[r['full_observables'][key] for r in chains[cid][:common]] for cid in a.chains], dtype=float)
            half_vals = vals[:, common // 2:]
            ranks = rankdata(half_vals.flatten()).reshape(len(a.chains), -1)
            for i, cid in enumerate(a.chains):
                axes[row_idx, 0].plot(range(1, common + 1), vals[i], label=cid, linewidth=0.9, alpha=0.85)
                axes[row_idx, 1].hist(ranks[i], bins=np.linspace(0.5, ranks.size + 0.5, 21), histtype='step', linewidth=1.2, label=cid)
            axes[row_idx, 0].axvline(common // 2, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
            axes[row_idx, 0].set_title(f'{title} — all {common} trajectories')
            axes[row_idx, 0].grid(alpha=0.2)
            d_h = diagnostics[key]['last_half']
            r_str = f"Rhat={d_h.get('rank_split_rhat', float('nan')):.4f}, ESS_b={d_h.get('bulk_ess', 0):.0f}, ESS_t={d_h.get('tail_ess', 0):.0f}"
            axes[row_idx, 1].set_title(f'{title} — last-half ranks ({r_str})')
            axes[row_idx, 1].grid(alpha=0.2)
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        tmp_png = a.root / 'convergence.tmp.png'
        fig.savefig(tmp_png, dpi=140)
        plt.close(fig)
        tmp_png.replace(a.root / 'convergence.png')

    tmp_json = status_path.with_suffix('.tmp')
    tmp_json.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp_json.replace(status_path)

    print(json.dumps(dict(
        common_trajectory=common,
        all_12_gate_passed=result['all_12_gate_passed'],
        observables_qualified=result['observables_qualified'],
        summary_metrics=result.get('summary_metrics'),
        checks_passed=sum(1 for c in result['qualification_checks'][-a.consecutive_checks:] if c['passed']),
        plaquettes={cid: round(s['latest_plaquette'], 6) for cid, s in chain_summaries.items() if 'latest_plaquette' in s},
    )), flush=True)


if __name__ == '__main__':
    main()
