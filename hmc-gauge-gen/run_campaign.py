"""Resumable round-robin 4-chain 32^4 Nf=2 Wilson thermalization campaign orchestrator."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

IMAGE = 'nvcr.io/nvidia/pytorch@sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6'
ANALYSIS_DEPS = '/home/vjordan/.local/state/experiment-playground/teams/research-lab/artifacts/sampling-20261030/analysis-deps'

STOP = False
def _sig(signum, frame):
    global STOP
    STOP = True

def main():
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--integrator', default='hasenbusch')
    p.add_argument('--tau', type=float, default=1.0)
    p.add_argument('--n-steps', type=int, default=6)
    p.add_argument('--n-mid-steps', type=int, default=1)
    p.add_argument('--n-inner-steps', type=int, default=2)
    p.add_argument('--hb-kappa', type=float, default=0.148)
    p.add_argument('--chrono-dim', type=int, default=4)
    p.add_argument('--tol', type=float, default=1e-10)
    p.add_argument('--force-tol', type=float, default=1e-8)
    p.add_argument('--reliable-delta', type=float, default=0.1)
    p.add_argument('--pipeline', type=int, default=1)
    p.add_argument('--sloppy-accum', type=int, default=1)
    p.add_argument('--sloppy-prec', default='half')
    p.add_argument('--sloppy-recon', type=int, default=12)
    p.add_argument('--t-boundary', default='periodic')
    p.add_argument('--segment-trajs', type=int, default=25)
    p.add_argument('--max-trajs-per-chain', type=int, default=2000)
    p.add_argument('--save-config-every', type=int, default=0)
    p.add_argument('--save-config-start', type=int, default=0)
    p.add_argument('--max-configs-total', type=int, default=0)
    p.add_argument('--max-config-gb', type=float, default=0.0)
    p.add_argument('--init-beta-above', type=float, default=5.81)
    p.add_argument('--init-beta-below', type=float, default=5.65)
    p.add_argument('--init-sweeps', type=int, default=30)
    a = p.parse_args()

    here = Path(__file__).resolve().parent
    binary = here / 'quda_thermalize'
    tunecache = here / 'tunecache'
    tunecache.mkdir(parents=True, exist_ok=True)
    a.root.mkdir(parents=True, exist_ok=True)

    chains = [
        dict(id='chain-above-1', seed=810001, init_from='cold', init_beta=a.init_beta_above),
        dict(id='chain-above-2', seed=810002, init_from='cold', init_beta=a.init_beta_above),
        dict(id='chain-below-1', seed=810003, init_from='hot',  init_beta=a.init_beta_below),
        dict(id='chain-below-2', seed=810004, init_from='hot',  init_beta=a.init_beta_below),
    ]

    manifest_path = a.root / 'campaign-manifest.json'
    if not manifest_path.exists():
        manifest = dict(
            created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            physics=dict(lattice=[32, 32, 32, 32], beta=5.6, kappa=0.156, csw=0.0, temporal_boundary=1 if a.t_boundary == 'periodic' else -1),
            integrator=a.integrator,
            tau=a.tau,
            n_steps=a.n_steps,
            n_mid_steps=a.n_mid_steps,
            n_inner_steps=a.n_inner_steps,
            hb_kappa=a.hb_kappa,
            chrono_dim=a.chrono_dim,
            tol=a.tol,
            force_tol=a.force_tol,
            reliable_delta=a.reliable_delta,
            pipeline=a.pipeline,
            sloppy_accum=a.sloppy_accum,
            sloppy_prec=a.sloppy_prec,
            sloppy_recon=a.sloppy_recon,
            segment_trajs=a.segment_trajs,
            max_trajs_per_chain=a.max_trajs_per_chain,
            chains=chains,
            convergence_gate=dict(
                rhat_max=1.01,
                ess_min=400,
                min_window_draws=100,
                check_every=100,
                consecutive_checks=3,
                strict_bounds=True,
                observables=12,
                windows=['last_half', 'last_quarter'],
            ),
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    env = os.environ.copy()
    env['QUDA_RESOURCE_PATH'] = str(tunecache)
    env['OMP_NUM_THREADS'] = '16'

    def run_assess():
        cmd = [
            'docker', 'run', '--rm',
            '--user', f'{os.getuid()}:{os.getgid()}',
            '-v', f'{a.root}:/results',
            '-v', f'{here}:/work:ro',
            '-v', f'{ANALYSIS_DEPS}:/analysis-deps:ro',
            '-e', 'PYTHONPATH=/analysis-deps:/work',
            IMAGE,
            'python3', '/work/assess_convergence.py',
            '--root', '/results',
            '--chains', *[c['id'] for c in chains],
            '--tol', str(max(a.tol, a.force_tol)),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print('ASSESS FAILED:', res.stderr, file=sys.stderr, flush=True)
            raise RuntimeError('Convergence assessment failed')
        line = [l for l in res.stdout.splitlines() if l.strip().startswith('{')][-1]
        print('ASSESS:', line, flush=True)
        return json.loads(line)

    def current_completed(cid):
        meta = a.root / cid / 'checkpoint.json'
        if not meta.exists():
            return 0
        return json.loads(meta.read_text()).get('completed', 0)

    def archived_config_stats():
        n_cfg = 0
        total_bytes = 0
        for c in chains:
            cdir = a.root / c['id'] / 'configs'
            if cdir.exists():
                for f in cdir.glob('cfg_*.bin'):
                    n_cfg += 1
                    total_bytes += f.stat().st_size
            ckpt = a.root / c['id'] / 'checkpoint.bin'
            if ckpt.exists():
                total_bytes += ckpt.stat().st_size
        return n_cfg, total_bytes / 1e9

    round_num = 0
    while not STOP and not (a.root / 'STOP').exists():
        round_num += 1
        counts = {c['id']: current_completed(c['id']) for c in chains}
        if min(counts.values()) >= a.max_trajs_per_chain:
            print(f'Reached max_trajs_per_chain={a.max_trajs_per_chain}', flush=True)
            break
        n_cfg, used_gb = archived_config_stats()
        if a.max_configs_total > 0 and n_cfg >= a.max_configs_total:
            print(f'Reached max_configs_total={a.max_configs_total} (actual={n_cfg}, disk={used_gb:.2f} GB)', flush=True)
            break
        if a.max_config_gb > 0.0 and used_gb >= a.max_config_gb:
            print(f'Reached max_config_gb={a.max_config_gb:.2f} GB (configs={n_cfg}, disk={used_gb:.2f} GB)', flush=True)
            break

        target_this_round = min(min(counts.values()) + a.segment_trajs, a.max_trajs_per_chain)
        print(f'\n=== ROUND {round_num}: advancing all 4 chains to {target_this_round} (archived={n_cfg}, disk={used_gb:.2f} GB) ===', flush=True)

        for c in chains:
            if STOP or (a.root / 'STOP').exists():
                break
            cur = current_completed(c['id'])
            if cur >= target_this_round:
                continue
            cdir = a.root / c['id']
            cdir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(binary),
                '--mode', 'run',
                '--xdim', '32', '--ydim', '32', '--zdim', '32', '--tdim', '32',
                '--beta', '5.6', '--kappa', '0.156',
                '--t-boundary', a.t_boundary,
                '--integrator', a.integrator,
                '--tau', str(a.tau),
                '--n-steps', str(a.n_steps),
                '--n-mid-steps', str(a.n_mid_steps),
                '--n-inner-steps', str(a.n_inner_steps),
                '--hb-kappa', str(a.hb_kappa),
                '--chrono-dim', str(a.chrono_dim),
                '--tol', str(a.tol),
                '--force-tol', str(a.force_tol),
                '--reliable-delta', str(a.reliable_delta),
                '--pipeline', str(a.pipeline),
                '--sloppy-accum', str(a.sloppy_accum),
                '--maxiter', '4000',
                '--sloppy-prec', a.sloppy_prec,
                '--sloppy-recon', str(a.sloppy_recon),
                '--init', 'heatbath',
                '--init-from', c['init_from'],
                '--init-beta', str(c['init_beta']),
                '--init-sweeps', str(a.init_sweeps),
                '--seed', str(c['seed']),
                '--chain-id', c['id'],
                '--target-trajs', str(target_this_round),
                '--checkpoint-every', str(a.segment_trajs),
                '--save-config-every', str(a.save_config_every),
                '--save-config-start', str(a.save_config_start),
                '--out-dir', str(cdir),
            ]
            log_path = cdir / 'runner.log'
            with log_path.open('a') as lf:
                proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    if line.startswith('[') or line.startswith('START') or line.startswith('RESUMED') or line.startswith('HEATBATH') or line.startswith('SAVED_CONFIG') or 'FATAL' in line:
                        print(line, end='', flush=True)
                rc = proc.wait()
            if rc != 0:
                print(f'FATAL: chain {c["id"]} exited with code {rc}', file=sys.stderr, flush=True)
                sys.exit(rc)

        if STOP or (a.root / 'STOP').exists():
            break

        status = run_assess()
        n_cfg, used_gb = archived_config_stats()
        print(f'PRODUCTION_ARCHIVE: configs={n_cfg} disk_gb={used_gb:.2f}', flush=True)
        if a.max_configs_total > 0:
            if n_cfg >= a.max_configs_total or (a.max_config_gb > 0.0 and used_gb >= a.max_config_gb):
                print(f'\n*** PRODUCTION ENSEMBLE COMPLETE: {n_cfg} configs ({used_gb:.2f} GB) ***', flush=True)
                break
        elif status.get('observables_qualified'):
            print('\n*** ALL FOUR CHAINS PASSED STRICT CONVERGENCE GATE (3 CONSECUTIVE CHECKS) ***', flush=True)
            break

    print('Campaign loop exited cleanly.', flush=True)

if __name__ == '__main__':
    main()
