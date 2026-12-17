"""Verify exact machine-precision agreement between quda_thermalize and WilsonReference/field_fingerprint."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/code')
from correctness_reference import WilsonReference
from field_fingerprint import loop_density, summarize

def load_qdp_bin(path, dims):
    V = math.prod(dims)
    Vh = V // 2
    raw = np.fromfile(path, dtype=np.float64).reshape(4, 2, Vh, 3, 3, 2)
    u_cb = torch.complex(torch.from_numpy(raw[..., 0]), torch.from_numpy(raw[..., 1])).cuda()
    ref = WilsonReference(dims, kappa=0.156, beta=5.6, boundary=1, device='cuda')
    u = ref.from_checkerboard(u_cb, site_axis=1)
    return ref, u

def main():
    gauge_bin = Path(sys.argv[1])
    cpp_json = json.loads(sys.argv[2])
    sg_quda = float(sys.argv[3])
    dims = [int(x) for x in sys.argv[4:8]]
    ref, u = load_qdp_bin(gauge_bin, dims)
    sg_ref = float(ref.gauge_action(u))
    sg_diff = abs(sg_quda - sg_ref)
    fields = loop_density(ref, u)
    summ = summarize(ref, fields, translations=0)
    py_obs = {**summ['full'], **{f'power_{k}': v for k, v in summ['low_momentum_plaquette_power'].items()}}
    max_diff = 0.0
    print(f"S_g QUDA = {sg_quda:.15g}, S_g WilsonReference = {sg_ref:.15g}, |diff| = {sg_diff:.3e}")
    assert sg_diff < 1e-10, f"Gauge action mismatch: {sg_diff}"
    for k, v_py in sorted(py_obs.items()):
        v_cpp = cpp_json[k]
        d = abs(v_py - v_cpp)
        max_diff = max(max_diff, d)
        print(f"  {k:26s}: py={v_py:+.15e}  cpp={v_cpp:+.15e}  |diff|={d:.3e}")
        assert d < 1e-12, f"Observable mismatch on {k}: {d}"
    print(f"ALL_12_OBSERVABLES_AND_ACTION_MATCH_PASS max_diff={max_diff:.3e}")

if __name__ == '__main__':
    main()
