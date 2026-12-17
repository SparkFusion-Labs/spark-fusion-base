# AGENTS.md — Spark Fusion Base Operating Guide

This file guides AI coding agents and human contributors working inside **`spark-fusion-base`**.

---

## 1. Mission & Scope

`spark-fusion-base` is a focused, single-node **NVIDIA DGX Spark (GB10, `sm_121`)** Lattice QCD repository built on **QUDA**. Its five modules cover the complete lifecycle of a Lattice QCD ensemble:

1. `quda-spark/` — Vendored copy of QUDA source + DGX Spark `sm_121` build recipe (with Multigrid & improved gauge action flags).
2. `hmc-gauge-gen/` — Dynamical Hasenbusch HMC runner (`quda_thermalize.cpp`), 4-chain resumable campaign orchestrator, and $\hat{R}$ / ESS convergence gate.
3. `gauge-compression/` — CPU OpenMP $SU(3)$ gauge compression & physics-validation benchmarks.
4. `scale-determination/` — Native Blackwell `sm_121` CUDA + CPU OpenMP Wilson flow ($t_0, w_0$) and APE-smeared static quark potential ($r_0, r_1$).
5. `spectroscopy/` — QUDA-backed pion/$\rho$ correlators ($Z_4$ wall & point sources) and independent QUDA gradient-flow cross-checks.

Always preserve clear attribution to upstream **[lattice/quda](https://github.com/lattice/quda)** (`ATTRIBUTION.md` and `quda-spark/LICENSE`), and keep QUDA interfaces compatible with upstream QUDA so users can swap `QUDA_BUILD_DIR` to upstream `lattice/quda` cleanly.

---

## 2. DGX Spark (GB10 / `sm_121`) Hardware Constraints

* **Architecture:** NVIDIA GB10 Blackwell (`compute_cap = 12.1`, compile with `-arch=sm_121` / `QUDA_GPU_ARCH=sm_121`), ARM64 (`aarch64` SBSA), 20 CPU cores, **128 GB unified LPDDR5X memory** (~273 GB/s).
* **FP64 vs FP32 roofline:** GB10 has **~64× higher FP32 throughput than FP64**.
  * Use **FP64** for exact HMC Metropolis accept/reject Hamiltonians, checkpoint storage, global reductions (`atomicAdd` into `double`), and reference validation kernels (`scale_gpu.cu`, `scale_core.c`).
  * Use **FP32 / FP16** (with **FP64 reductions**) for bandwidth/ALU-bound bulk link loops (e.g. `scale_gpu_fast.cu`, QUDA sloppy inner solves with reliable updates) — and **always** cross-validate against the FP64 reference before production runs (target $< 10^{-5}$ relative error on $t_0, w_0$).
* **Coexisting with live HMC runs:** Before launching any heavy GPU job, check `nvidia-smi` and `ps`. Never starve, OOM, or interrupt a running `quda_thermalize` production campaign; keep auxiliary GPU memory footprints compact (< 4 GB) or run CPU-only OpenMP workloads (`OMP_NUM_THREADS <= 14`) when zero GPU contention is required.

---

## 3. Physics & Numerical Invariants (Do Not Break)

1. **Exact QDP binary gauge format:**
   * Layout: `[dir=0..3][parity=0..1][cb=0..V/2-1][18 float64]` (row-major $3\times 3$ complex128; `603,979,776` bytes for $32^4$).
   * Never change this binary layout without updating loaders across `hmc-gauge-gen`, `gauge-compression`, `scale-determination`, and `spectroscopy`.
2. **Wilson flow normalization (Lüscher 2010 / BMW 2012):**
   * Flow generator: $Z_\mu(x) = -\mathrm{TA}(U_\mu(x) S_\mu(x))$ with Lüscher RK3 ($\dot B_\mu = D_\nu G_{\nu\mu}$, exact coefficient $+1$).
   * Energy densities: $E_{\text{plaq}} = 36(1 - \langle P \rangle)$, $E_{\text{clov}} = -\frac{1}{V}\sum_{x,\mu<\nu}\operatorname{Tr}(F_{\mu\nu}^2)$.
   * Always cross-validate any flow kernel change against both `scale_core.c` (CPU FP64) and `spectroscopy/src/measure_ensemble.cpp` (QUDA) — target $< 10^{-12}$ (FP64) / $< 10^{-5}$ (FP32) agreement.
3. **Static potential transfer-matrix positivity:**
   * Spatial APE smearing (`scale_core.c`, `scale_gpu*.cu`) MUST modify **only spatial links** ($\mu \in \{0,1,2\}$) and leave temporal links ($\mu = 3$) **bit-for-bit untouched**.
   * Always fit $V(r)$ with tree-level Coulomb improvement (Michael–Bali $\gamma$ term or $1/r_I$ on the Coulomb term only — never substitute $r_I$ into the linear $\sigma r$ term) and verify 2-exponential vs asymptotic single-exponential plateau stability.
4. **Resumable HMC & JSONL integrity:**
   * `quda_thermalize.cpp` opens `results.jsonl` and `configs/manifest.jsonl` in append mode. After any unclean shutdown (e.g. power outage), **always** verify `checkpoint.bin` SHA-256 hashes against `checkpoint.json` and trim any post-checkpoint rows (`trajectory > completed`) before resuming so logs never contain duplicate trajectories.
5. **Statistical error bars:**
   * Report errors from **block jackknife** and **leave-one-chain-out (4-chain)** checks across independent chains, never naive uncorrelated standard errors alone.

---

## 4. Roadmap Guidance: Multigrid & Improved Gauge Actions

When extending this repository toward larger lattices ($48^4, 64^4$) or lighter/physical quark masses:
* **Multigrid:** Build `quda-spark` with `QUDA_MULTIGRID=ON` (`build_quda_spark.sh` default) and wire `QudaMultigridParam` (`newMultigridQuda` / `updateMultigridQuda`) into `hmc-gauge-gen/quda_thermalize.cpp` and `spectroscopy/src/measure_ensemble.cpp` for outer GCR solves.
* **Improved gauge actions:** Use QUDA's built-in `computeGaugeForceQuda` with Symanzik / Iwasaki / DBW2 path coefficients (`QUDA_FORCE_GAUGE=ON`), and enable $O(a)$-improved Wilson-Clover (`QUDA_DIRAC_CLOVER=ON`, $c_{\text{SW}} > 0$) with multi-level Hasenbusch / RHMC mass preconditioning.
* **Always gate physics upgrades** with: (a) free-field check (`verify_free_field.py`), (b) HMC reversibility audit ($\|\Delta U\|, |\Delta H|$), and (c) multi-chain $\hat{R} < 1.01$ convergence check.

---

## 5. Git & Repository Hygiene

* **NEVER commit:** `*.bin` / `*.lime` gauge configs (600 MB each), compiled `*.so` / `*.o` / executables, `build/`, `tunecache/`, `.venv/`, or live in-progress campaign directories.
* **DO commit:** Clean C/C++/CUDA/Python source, reproducible build scripts, compact JSON/JSONL summary datasets (< 1 MB), publication figures, and clear doc updates.
* Keep build scripts portable via environment variables (`QUDA_SRC_DIR`, `QUDA_BUILD_DIR`, `GPU_ARCH`, `CUDA_HOME`) — avoid hardcoding user-specific `/home/...` paths.
