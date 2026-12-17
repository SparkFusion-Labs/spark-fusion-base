# `quda-spark` — Focused QUDA Source & DGX Spark (`sm_121`) Build Recipe

This directory contains a clean copy of the **[QUDA](https://github.com/lattice/quda)**
C++/CUDA source tree (`src/`) together with DGX Spark (NVIDIA GB10, `sm_121`, aarch64 SBSA)
build configurations and precision benchmarks (`RESULTS_FP4_SPARK.md`).

> **Upstream QUDA first:** We strongly encourage users to follow, cite, and contribute
> upstream at **[https://github.com/lattice/quda](https://github.com/lattice/quda)**.
> This vendored copy exists so `spark-fusion-base` provides a self-contained, single-node
> DGX Spark baseline with reproducible `sm_121` build flags and our low-precision/accumulator
> probes intact.

## Building QUDA for DGX Spark (with Multigrid & Improved Gauge Actions)

```bash
chmod +x build_quda_spark.sh
./build_quda_spark.sh
```

By default, `build_quda_spark.sh` configures:
* **Architecture:** `QUDA_GPU_ARCH=sm_121` (NVIDIA GB10 Blackwell)
* **Multigrid (`QUDA_MULTIGRID=ON`):** Adaptive aggregation multigrid (`NVEC = 6, 24, 32`)
  ready for $48^4$ / $64^4$ volumes and light/physical quark masses where Krylov solvers
  suffer critical slowing down.
* **Dirac & Gauge Actions:** Wilson, $O(a)$-improved Wilson-Clover (`QUDA_DIRAC_CLOVER=ON`),
  Clover-Hasenbusch (`QUDA_DIRAC_CLOVER_HASENBUSCH=ON`), plus `QUDA_FORCE_GAUGE=ON`,
  `QUDA_GAUGE_ALG=ON`, and `QUDA_GAUGE_TOOLS=ON` — unlocking **Wilson**, **tree-level /
  1-loop Symanzik**, **Iwasaki**, and **DBW2** gauge forces, gradient flow, and gauge fixing.
* **Precision & Reconstruction:** `QUDA_PRECISION=14` (FP64 / FP32 / FP16) and
  `QUDA_RECONSTRUCT=7` (18 / 12 / 8 link reconstruction).

To build faster without Multigrid (sufficient for $32^4$ heavy-quark tests):
```bash
QUDA_MULTIGRID=OFF ./build_quda_spark.sh
```

## License & Attribution

All files under `src/` are Copyright © 2009–2022, **QUDA Developers** (MIT License) with
NVIDIA CUB/generics components under BSD 3-Clause. See [`LICENSE`](LICENSE) and the root
[`ATTRIBUTION.md`](../ATTRIBUTION.md).
