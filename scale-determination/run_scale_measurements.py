"""
GPU-accelerated scale determination driver for 32^4 Nf=2 Wilson ensemble (beta=5.6, kappa=0.156).
Measures:
  1. Wilson flow (t0, w0, Q(t)) on 48 well-separated configs (12 per chain, dt_hmc ~ 70-80)
  2. Spatially APE-smeared static Wilson loops W(r, T) on 120 configs (30 per chain, dt_hmc = 30)
     across 22 on-axis and off-axis radial orbits (66 symmetry-averaged vectors) and T = 1..9.
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
CAMPAIGN_ROOT = Path('/home/vjordan/Code/quda-thermalize-32/campaign-32x4')
OUT_DIR = HERE / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHAINS = ['chain-above-1', 'chain-above-2', 'chain-below-1', 'chain-below-2']
L = 32
MAX_T = 9
APE_SWEEPS = 20
APE_ALPHA = 0.5
WF_EPS = 0.04
WF_STEPS = 90       # t_max = 3.60 (brackets t0 ~ 2.63 and w0^2 ~ 2.78 cleanly)
WF_MEAS_EVERY = 2   # 46 points, dt = 0.08

# 22 distinct spatial displacement orbits covering r in [1.0, 8.0]
ORBITS = [
    # On-axis
    ('1,0,0', [(1,0,0), (0,1,0), (0,0,1)]),
    ('2,0,0', [(2,0,0), (0,2,0), (0,0,2)]),
    ('3,0,0', [(3,0,0), (0,3,0), (0,0,3)]),
    ('4,0,0', [(4,0,0), (0,4,0), (0,0,4)]),
    ('5,0,0', [(5,0,0), (0,5,0), (0,0,5)]),
    ('6,0,0', [(6,0,0), (0,6,0), (0,0,6)]),
    ('7,0,0', [(7,0,0), (0,7,0), (0,0,7)]),
    ('8,0,0', [(8,0,0), (0,8,0), (0,0,8)]),
    # Off-axis 2D
    ('1,1,0', [(1,1,0), (0,1,1), (1,0,1)]),
    ('2,1,0', [(2,1,0), (0,2,1), (1,0,2)]),
    ('2,2,0', [(2,2,0), (0,2,2), (2,0,2)]),
    ('3,1,0', [(3,1,0), (0,3,1), (1,0,3)]),
    ('3,2,0', [(3,2,0), (0,3,2), (2,0,3)]),
    ('3,3,0', [(3,3,0), (0,3,3), (3,0,3)]),
    ('4,2,0', [(4,2,0), (0,4,2), (2,0,4)]),
    ('4,3,0', [(4,3,0), (0,4,3), (3,0,4)]),
    ('4,4,0', [(4,4,0), (0,4,4), (4,0,4)]),
    ('5,3,0', [(5,3,0), (0,5,3), (3,0,5)]),
    # Off-axis 3D
    ('1,1,1', [(1,1,1), (1,-1,1), (1,1,-1)]),
    ('2,1,1', [(2,1,1), (1,2,1), (1,1,2)]),
    ('2,2,1', [(2,2,1), (1,2,2), (2,1,2)]),
    ('3,2,1', [(3,2,1), (1,3,2), (2,1,3)]),
]


def load_gpu_lib():
    fg = ctypes.CDLL(str(HERE / 'libscale_gpu_fast.so'))
    fg.fgpu_ctx_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fg.fgpu_ctx_create.restype = ctypes.c_void_p
    fg.fgpu_ctx_destroy.argtypes = [ctypes.c_void_p]
    fg.fgpu_load_qdp.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    fg.fgpu_load_qdp.restype = ctypes.c_int
    fg.fgpu_restore_orig.argtypes = [ctypes.c_void_p]
    fg.fgpu_restore_orig.restype = ctypes.c_int
    fg.fgpu_wilson_flow_trajectory.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
    fg.fgpu_wilson_flow_trajectory.restype = ctypes.c_int
    fg.fgpu_spatial_ape_smear.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
    fg.fgpu_spatial_ape_smear.restype = ctypes.c_double
    fg.fgpu_compute_static_wilson_loops.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    fg.fgpu_compute_static_wilson_loops.restype = ctypes.c_int
    return fg


def quick_t0_w0(rows):
    t = rows[:, 0]
    y = t * t * rows[:, 3]
    sp = CubicSpline(t, y)
    ts = np.linspace(0.5, t[-1], 4000)
    idx = np.where(np.diff(np.sign(sp(ts) - 0.3)) > 0)[0]
    t0v = np.nan
    if len(idx):
        lo, hi = ts[idx[0]], ts[idx[0] + 1]
        for _ in range(50):
            m = 0.5 * (lo + hi)
            if sp(m) - 0.3 < 0: lo = m
            else: hi = m
        t0v = 0.5 * (lo + hi)
    idxw = np.where(np.diff(np.sign(ts * sp(ts, 1) - 0.3)) > 0)[0]
    w0v = np.nan
    if len(idxw):
        lo, hi = ts[idxw[0]], ts[idxw[0] + 1]
        for _ in range(50):
            m = 0.5 * (lo + hi)
            if m * sp(m, 1) - 0.3 < 0: lo = m
            else: hi = m
        w0v = np.sqrt(0.5 * (lo + hi))
    return t0v, w0v


def select_configs():
    """Select 30 configs per chain (120 total) for Wilson loops and 12 per chain (48 total) for Wilson flow."""
    selected = []
    for cid in CHAINS:
        cdir = CAMPAIGN_ROOT / cid / 'configs'
        files = sorted(cdir.glob('cfg_*.bin'))
        # Filter to full-size configs <= traj 5350 so we never race with currently writing files
        valid = []
        for f in files:
            if f.stat().st_size == 603979776:
                traj = int(f.stem.split('_')[1])
                valid.append((traj, f))
        # Use up to common available range cleanly; pick 30 evenly spaced indices for loops
        n = len(valid)
        idx_wl = np.linspace(0, n - 1, min(30, n), dtype=int)
        idx_wl = sorted(set(int(i) for i in idx_wl))
        # Pick 12 evenly spaced among idx_wl for Wilson flow
        sub_pos = np.linspace(0, len(idx_wl) - 1, min(12, len(idx_wl)), dtype=int)
        wf_set = set(idx_wl[int(p)] for p in sub_pos)
        for i in idx_wl:
            traj, path = valid[i]
            selected.append(dict(chain=cid, traj=traj, path=str(path), do_wf=(i in wf_set)))
    # Interleave across chains so partial runs always stay balanced across all 4 chains!
    by_chain = {cid: [s for s in selected if s['chain'] == cid] for cid in CHAINS}
    interleaved = []
    max_len = max(len(v) for v in by_chain.values())
    for k in range(max_len):
        for cid in CHAINS:
            if k < len(by_chain[cid]):
                interleaved.append(by_chain[cid][k])
    return interleaved


def main():
    wf_path = OUT_DIR / 'wilson_flow.jsonl'
    wl_path = OUT_DIR / 'wilson_loops.jsonl'

    done_wf = set()
    if wf_path.exists():
        for line in wf_path.open():
            if line.strip():
                r = json.loads(line)
                done_wf.add((r['chain'], r['traj']))

    done_wl = set()
    if wl_path.exists():
        for line in wl_path.open():
            if line.strip():
                r = json.loads(line)
                done_wl.add((r['chain'], r['traj']))

    plan = select_configs()
    n_wf_plan = sum(1 for x in plan if x['do_wf'])
    print(f"Scale measurement plan: {len(plan)} configs for static Wilson loops, {n_wf_plan} configs for Wilson flow.", flush=True)
    print(f"Already completed: WF={len(done_wf)}, WL={len(done_wl)}", flush=True)

    # Flatten vector table
    flat_vecs = []
    orbit_slices = []
    for label, vlist in ORBITS:
        start = len(flat_vecs)
        for v in vlist:
            flat_vecs.append(v)
        orbit_slices.append((label, float(np.linalg.norm(vlist[0])), start, len(flat_vecs)))
    vecs_arr = np.array(flat_vecs, dtype=np.int32)
    n_vecs = len(flat_vecs)

    # Save metadata
    meta = dict(
        lattice=[L, L, L, L],
        beta=5.6,
        kappa=0.156,
        csw=0.0,
        wf_eps=WF_EPS,
        wf_steps=WF_STEPS,
        wf_meas_every=WF_MEAS_EVERY,
        ape_sweeps=APE_SWEEPS,
        ape_alpha=APE_ALPHA,
        max_T=MAX_T,
        orbits=[dict(label=lbl, r=r, vecs=ORBITS[i][1]) for i, (lbl, r, _, _) in enumerate(orbit_slices)],
    )
    (OUT_DIR / 'measurement_meta.json').write_text(json.dumps(meta, indent=2) + '\n')

    fg = load_gpu_lib()
    ctx = fg.fgpu_ctx_create(L, L, L, L, MAX_T)
    assert ctx, "Failed to create GPU context"

    t0_list = []
    w0_list = []
    t_start_all = time.time()

    try:
        wf_f = wf_path.open('a')
        wl_f = wl_path.open('a')

        for idx, item in enumerate(plan, 1):
            key = (item['chain'], item['traj'])
            need_wl = key not in done_wl
            need_wf = item['do_wf'] and (key not in done_wf)
            if not need_wl and not need_wf:
                continue

            t_cfg0 = time.time()
            rc = fg.fgpu_load_qdp(ctx, item['path'].encode())
            if rc != 0:
                print(f"WARN: failed loading {item['path']} rc={rc}", flush=True)
                continue

            msg = [f"[{idx:3d}/{len(plan)}] {item['chain']} traj={item['traj']}"]

            if need_wl:
                splaq = fg.fgpu_spatial_ape_smear(ctx, APE_SWEEPS, APE_ALPHA)
                W_raw = np.zeros((n_vecs, MAX_T), dtype=np.float64)
                rc_w = fg.fgpu_compute_static_wilson_loops(ctx, MAX_T, n_vecs, vecs_arr.ctypes.data, W_raw.ctypes.data)
                assert rc_w == 0
                W_orbits = {}
                for lbl, r, s0, s1 in orbit_slices:
                    W_orbits[lbl] = [float(x) for x in np.mean(W_raw[s0:s1], axis=0)]
                rec_wl = dict(
                    chain=item['chain'],
                    traj=item['traj'],
                    spatial_plaq_ape=float(splaq),
                    W=W_orbits,
                )
                wl_f.write(json.dumps(rec_wl) + '\n')
                wl_f.flush()
                done_wl.add(key)
                msg.append(f"WL(splaq={splaq:.5f})")

            if need_wf:
                if need_wl:
                    assert fg.fgpu_restore_orig(ctx) == 0
                out = np.zeros((WF_STEPS // WF_MEAS_EVERY + 2, 5), dtype=np.float64)
                nr = fg.fgpu_wilson_flow_trajectory(ctx, WF_STEPS, WF_EPS, WF_MEAS_EVERY, out.ctypes.data)
                assert nr > 0
                rows = out[:nr]
                t0v, w0v = quick_t0_w0(rows)
                t0_list.append(t0v)
                w0_list.append(w0v)
                rec_wf = dict(
                    chain=item['chain'],
                    traj=item['traj'],
                    t=[float(x) for x in rows[:, 0]],
                    plaq=[float(x) for x in rows[:, 1]],
                    E_plaq=[float(x) for x in rows[:, 2]],
                    E_clov=[float(x) for x in rows[:, 3]],
                    Q=[float(x) for x in rows[:, 4]],
                )
                wf_f.write(json.dumps(rec_wf) + '\n')
                wf_f.flush()
                done_wf.add(key)
                msg.append(f"WF(t0={t0v:.4f}, w0={w0v:.4f}, mean_t0={np.mean(t0_list):.4f}+/-{np.std(t0_list,ddof=1)/np.sqrt(len(t0_list)) if len(t0_list)>1 else 0:.4f})")

            dt = time.time() - t_cfg0
            elapsed = time.time() - t_start_all
            msg.append(f"dt={dt:.1f}s elapsed={elapsed/60:.1f}m")
            print(" | ".join(msg), flush=True)

        wf_f.close()
        wl_f.close()
    finally:
        fg.fgpu_ctx_destroy(ctx)

    print(f"\nDONE! Total elapsed: {(time.time()-t_start_all)/60:.2f} min | WF={len(done_wf)}, WL={len(done_wl)}", flush=True)


if __name__ == '__main__':
    main()
