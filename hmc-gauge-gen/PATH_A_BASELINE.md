# Path A Baseline: Symanzik + 2-Stout Wilson-Clover + Hasenbusch + QUDA Multigrid

**Branch / Worktree:** `feat/path-a-stout-clover-mg` (`/home/vjordan/Code/spark-fusion-path-a`)  
**Target Platform:** NVIDIA DGX Spark (GB10, `sm_121`, 20 ARM cores, 119 GiB unified memory, 1:64 FP64:FP32 ALU ratio)  
**QUDA Backend:** `quda-spark/build/lib/libquda.so` built with `QUDA_GPU_ARCH=sm_121`, `QUDA_DIRAC_WILSON=ON`, `QUDA_DIRAC_CLOVER=ON`, `QUDA_DIRAC_CLOVER_HASENBUSCH=ON`, `QUDA_MULTIGRID=ON` (`QUDA_MULTIGRID_NVEC_LIST="24,32"`), `QUDA_PRECISION=14`, `QUDA_RECONSTRUCT=7`.  
**Execution:** **100% GPU-resident during HMC** — zero CPU/OpenMP host bounce for stout smearing, reverse-mode pullback, Symanzik gauge action, Metropolis accept/reject backup, or SU(3) unitarity audit, with full QUDA kernel autotuning (`QUDA_ENABLE_TUNING=1`) enabled and verified NaN-free.

---

## 1. Physics Action & Algorithm

Path A implements a BMW / SLiNC-style $O(a)$-improved lattice QCD action designed for pushing toward physical pion masses without exceptional-configuration instabilities:

1. **Tree-level Symanzik (Lüscher–Weisz) gauge action** on thin links $U$:
   $$S_g[U] = \frac{\beta}{3} \sum_x \left[ c_0 \sum_{\mu<\nu} \operatorname{Re}\operatorname{Tr}(1 - P_{\mu\nu}(x)) + c_1 \sum_{\mu\neq\nu} \operatorname{Re}\operatorname{Tr}(1 - R_{\mu\nu}(x)) \right]$$
   with $c_0 = \frac{5}{3}$, $c_1 = -\frac{1}{12}$ ($c_0 + 8c_1 = 1$), evaluated on GPU via QUDA's 24-path `quda::gaugeForce` and FP64 CUDA `path_a_gpu::symanzik_gauge_action`.

2. **$N_{\text{stout}} = 2$ steps of 4D analytic stout smearing** ($\rho = 0.12$) with exact Morningstar–Peardon reverse-mode force pullback on GPU ([stout_smear_gpu.cu](stout_smear_gpu.cu), [stout_smear_gpu.hpp](stout_smear_gpu.hpp)):
   - Forward step: $U'_\mu(x) = e^{i Q_\mu(x)} U_\mu(x)$, $Q_\mu = -i\,\mathrm{TA}(C_\mu U_\mu^\dagger)$, computed on GPU in FP64 via exact $3\times 3$ complex Jacobi Hermitian eigendecomposition (singularity-free at $Q \to 0$ and degenerate eigenvalues).
   - Reverse pullback: exact Daleckii–Krein Fréchet derivative of $e^{iQ}$ + race-free pure-gather 6-staple chain rule pulling QUDA's projected smeared momentum force $F'_{\text{mom}}$ (unpacked directly from `QUDA_RECONSTRUCT_10` on GPU) back onto thin links via the $SU(3)$ tangent-space identity $\Sigma'_{\text{eff}} = {U'_\mu}^\dagger F'_{\text{mom}}$.
   - Operates directly on GPU-resident `QUDA_MILC_GAUGE_ORDER` device buffers (`QUDA_CUDA_FIELD_LOCATION`) with zero host memory bounce during HMC.

3. **$O(a)$-improved Wilson–Clover fermions** ($c_{\text{SW}} = 1.0$) on smeared links $U' = \mathrm{Stout}^2(U)$ with temporal antiperiodic boundary conditions (`QUDA_ANTI_PERIODIC_T`), even-odd asymmetric preconditioning:
   $$\det(M^\dagger M) = \det(C_{oo}^2)\,\det(\hat{M}_{ee}^\dagger \hat{M}_{ee}), \qquad \hat{M}_{ee} = C_{ee} - \kappa^2 D_{eo} C_{oo}^{-1} D_{oe}$$
   and **exact 2-level twisted-mass Hasenbusch preconditioning** ($\hat{Q} = \gamma_5 \hat{M}_{ee}$, $\mu > 0$):
   $$S_{\text{clov\_det}} = -2\,\mathrm{TrLog}(C_{oo}[U']), \qquad S_{f1} = \phi_1^\dagger (\hat{Q}^2 + \mu^2)^{-1} \phi_1, \qquad S_{f2} = \|\phi_2\|^2 + \mu^2 \phi_2^\dagger \hat{Q}^{-2} \phi_2$$
   using QUDA's `QUDA_CLOVER_HASENBUSCH_TWIST_DSLASH` for the heavy level, and a 3-level nested Omelyan (2MN, $\lambda = 0.1931833275037836$) symplectic integrator.

4. **QUDA Adaptive Multigrid light-quark solver** ([quda_path_a.cpp](quda_path_a.cpp)):
   - 2-level MG (`block = 4^4`, `n_vec = 24`, `spin_block_size = 2`, `QUDA_DEGRAND_ROSSI_GAMMA_BASIS` null-space coarsening, `QUDA_MATPC_EVEN_EVEN` smoother).
   - Exact two-pass $\gamma_5$ Schur-complement solve on the full Dirac operator $M$:
     $$M \begin{pmatrix} y_e \\ y_o \end{pmatrix} = \begin{pmatrix} \gamma_5 b_e \\ 0 \end{pmatrix} \;\Longrightarrow\; \hat{M}_{ee}^{\text{asym}} y_e = \gamma_5 b_e$$
     followed by a second pass $M (x_e, x_o)^T = (\gamma_5 y_e, 0)^T \implies x_e = (\hat{M}_{ee}^\dagger \hat{M}_{ee})^{-1} b_e$.
   - Resident gauge/clover state is refreshed strictly **in-place** via `quda::hmcRefreshResidentGaugeState` and `updateMultigridQuda(..., thin_update_only = QUDA_BOOLEAN_TRUE)` so MG hierarchy pointers never dangle.

---

## 2. Root-Cause Fix of `sm_121` Clover Autotuner `NaN`

During initial $32^4$ bring-up with `QUDA_ENABLE_TUNING=1`, the FP32 sloppy `WilsonCloverPreconditioned` kernel produced `NaN` on `16x32x32x32` (`|Dslash_sloppy rs| = nan`) while passing with `QUDA_ENABLE_TUNING=0`.

- **Root Cause:** Our vendored `quda-spark/src/include/kernels/dslash_wilson.cuh` (inherited from `quda-direct-fp4-20261022`) had an experimental `QUDA_WILSON_MMA_SMEM=1`, `QUDA_WILSON_MMA_MODE=1`, `QUDA_WILSON_MMA_DIRS=2` override enabled by default, which declared:
  ```cpp
  __shared__ __align__(8) unsigned quda_tc_smem[4][32][24];
  const int warp_id = ((threadIdx.z * blockDim.y + threadIdx.y) * (blockDim.x >> 5) + (threadIdx.x >> 5)) & 3;
  ```
  Because `quda_tc_smem` only provisioned **4 warp slots** (128 threads), whenever QUDA's autotuner launched blocks with `>128` threads (`256`, `512` on $32^4$), warps 4..15 aliased onto warps 0..3's shared memory with no synchronization and race-corrupted the matrix multiply into `NaN` (while also silently truncating FP32 `d == 3` hops to FP16).
- **Fix:** Disabled the experimental override by default (`QUDA_WILSON_MMA_MODE=0`, `QUDA_WILSON_MMA_SMEM=0`, `QUDA_WILSON_MMA_DIRS=0`) in `quda-spark/src/include/kernels/dslash_wilson.cuh` and guarded the `tc_mma` tune-key tag in `quda-spark/src/include/dslash.h`, restoring exact standard QUDA Wilson/Clover kernels across all block sizes.
- **Verification:** With `QUDA_ENABLE_TUNING=1`, `--sloppy-recon 12`, `--pipeline 1 --sloppy-accum 1`, all $4^4$ and $32^4$ CG, Multigrid, and HMC tests now pass with **zero NaNs**, **1.82× faster CG** (`65.57 s → 35.95 s`), and **10% fewer CG iterations** (`1,741 → 1,586`, confirming elimination of the silent FP16 truncation!).

---

## 3. Numerical Verification Gates ($4^4$ and $8^4$)

All 5 exact $4^4$ verification gates (`--mode verify`, **100% GPU CUDA stout/pullback/Symanzik**, `QUDA_ENABLE_TUNING=1`, $\beta=3.5$, $\kappa=0.1365$, $c_{\text{SW}}=1.0$, $N_{\text{stout}}=2$, $\rho=0.12$, $\mu=0.15$, antiperiodic temporal BC, FP64 everywhere, 4th-order central finite differences $\epsilon=10^{-3}$) **PASSED**:

| Gate | Description | Result (GPU CUDA + Tuned QUDA) | Threshold | Status |
|---|---|---|---|---|
| **TEST 1** | Symanzik gauge force ($c_0=5/3, c_1=-1/12$) vs FD | `max_abs = 1.239e-09`, `rel = 2.755e-10` | `rel < 1e-9` | **PASS** |
| **TEST 2** | 2-step 4D GPU stout chain-rule pullback ($\rho=0.12$) vs FD | `max_abs = 1.213e-09`, `rel = 2.737e-10` | `rel < 1e-9` | **PASS** |
| **TEST 3** | Full Stout-Clover 1-level force (hop + $\sigma F$ + $-2\mathrm{TrLog}(C_{oo})$ + 2-stout, antiperiodic $t$) vs FD | `max_abs = 3.878e-10`, `rel = 2.706e-10` | `rel < 1e-7` | **PASS** |
| **TEST 4a** | Hasenbusch twist identity $\|\hat{M}_{\text{HB}} v\|^2 = \|\hat{M}_0 v\|^2 + \mu^2\|v\|^2$ | `rel = 0.000e+00` | `rel < 1e-13` | **PASS** |
| **TEST 4b** | Hasenbusch heavy force $(\hat{Q}^2+\mu^2)^{-1}$ + 2-stout GPU pullback vs FD | `max_abs = 2.418e-10`, `rel = 1.864e-10` | `rel < 1e-7` | **PASS** |
| **TEST 5** | 2-level Hasenbusch nested Omelyan $O(h^2)$ scaling & reversibility ($\tau=0.5$, $N=4$ vs $N=8$) | $\Delta H(4) = -1.299750\times 10^{-2}$, $\Delta H(8) = -3.216330\times 10^{-3}$, **ratio = 4.041**; `dH_roundtrip = +0.000e+00`, `rev_link_rms = 7.525e-16` | `3.2 < ratio < 4.8`, `dH_rt < 1e-9`, `rms < 1e-12` | **PASS** |
| **$8^4$ MG** | 2-pass $\gamma_5$ QUDA MG GCR vs CG (`block=2, nvec=24`, $\kappa=0.124$) | `true_res = 7.445e-12`, `sol_rel_diff = 8.437e-10` | `sol_rel < 1e-7` | **PASS** |

---

## 4. $32^4$ Benchmarks & Smoke Tests

All $32^4$ measurements were run on thermalized $32^4$ gauge config `cfg_005440.bin` (`plaq_thin = 0.569526`, `rect_thin = 0.354573`, 2-stout `plaq_stout = 0.937876`, `rect_stout = 0.841035`) **while sharing the GB10 GPU with our live $32^4$ Wilson HMC production archiving campaign (`quda_thermalize`, ~67–69% GPU load)** — solo-GPU wall times will be roughly **~1.8–2× faster** than the shared-GPU numbers below.

### 4.1 $32^4$ CG vs QUDA Multigrid Solver Benchmark (`--mode mg_bench`)

2-level QUDA Multigrid (`block = 4^4`, `n_vec = 24`, FP32 coarse/sloppy operator, FP16 smoother/null-space, `tol = 1e-10`, antiperiodic $t$-BC):

| Run / $\kappa$ | Tuning | CG Iters | CG Time (s) | CG True Res | MG 2-Pass Iters | MG Time (s) | MG True Res | Solve Speedup | `sol_rel_diff` | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| $\kappa=0.1270$ (moderate) | `TUNING=0` | 584 | 22.676 | `9.899e-11` | 74 | 11.385 | `8.487e-12` | **1.99×** | `4.077e-09` | **PASS** |
| $\kappa=0.1282$ (near-critical) | `TUNING=0` | 1,741 | 65.569 | `9.969e-11` | 94 | 12.287 | `7.325e-12` | **5.34×** | `5.615e-09` | **PASS** |
| **$\kappa=0.1282$ (fixed + tuned)** | **`TUNING=1`** | **1,586** | **35.949** | **`9.972e-11`** | **94** | **10.035** | **`6.219e-12`** | **3.58×** | **`3.969e-09`** | **PASS** |

Warm-cache `MG_SETUP` on $32^4$ takes **`29.18 s`** (shared GPU).

### 4.2 $32^4$ Formal Reversibility Audit (`--mode reversibility`, `--use-mg 1`)

Parameters: $\beta=3.5$, $\kappa=0.1270$, $c_{\text{SW}}=1.0$, $N_{\text{stout}}=2$, $\rho=0.12$, $\mu=0.15$, $\tau=0.5$, `steps = 4/2/2`, `tol = 1e-10`, `force_tol = 1e-8`, antiperiodic $t$-BC, `MG levels=2 block=4 nvec=24`:
- `dH_fwd = +8.373006e+00`, `dH_bwd = -8.373006e+00`, **`dH_roundtrip = -2.794e-07`**
- `fwd_link_rms = 1.2574e+00`, **`rev_link_rms = 7.854e-11`**, **`rev_link_max = 3.198e-10`** → **`passed = 1`**

### 4.3 $32^4$ HMC Trajectory Comparison: CPU-Stout Untuned vs 100%-GPU Tuned (`--mode run`)

Identical physics and integrator (`32^4`, $\beta=3.5$, $\kappa=0.1270$, $c_{\text{SW}}=1.0$, $N_{\text{stout}}=2$, $\rho=0.12$, $\mu=0.15$, $\tau=0.20$, `steps = 2/2/4`, `--use-mg 1`, `--mg-refresh 1`, warm tunecache steady-state trajectory):

| Phase | Initial Baseline (CPU OpenMP stout + `TUNING=0`, `chrono=0`, `pipeline=0`) | Current 100%-GPU Baseline (GPU CUDA stout + fixed `TUNING=1`, `chrono=4`, `pipeline=1`) | Speedup | Share of Current Total |
|---|---:|---:|---:|---:|
| **`stout_fwd`** | 30.56 s | **16.51 s** | **1.85×** | 8.0% |
| **`stout_bwd`** | 125.54 s | **45.46 s** | **2.76×** | 22.2% |
| **`stout` total** | 156.10 s | **61.97 s** | **2.52×** | **30.2%** |
| **`gauge`** (24-path Symanzik) | 77.85 s | **73.35 s** | **1.06×** | **35.7%** |
| **`heavy`** (CG on $\hat{Q}^2+\mu^2$) | 42.30 s (`1,317` iters) | **24.26 s** (`740` iters) | **1.74×** | 11.8% |
| **`light`** (QUDA 2-level MG) | 35.20 s (`326` iters) | **28.41 s** (`317` iters) | **1.24×** | 13.8% |
| **`force`** (Clover hop+$\sigma$+leaf) | 16.29 s | **13.72 s** | **1.19×** | 6.7% |
| **`clov_ref`** | 4.20 s | **2.55 s** | **1.65×** | 1.2% |
| **Total / trajectory (shared GPU)** | **335.14 s** | **205.21 s** | **1.63×** | **100%** |

Trajectory log (3/3 accepted, 100% acceptance, live `updateMultigridQuda` thin refresh between trajectories):
- Traj 1 (includes 1st-time HMC force/gauge kernel autotuning): `acc=1`, `dH = +0.0817`, `plaq: 0.569526 → 0.561675`, `u_err = 2.5e-13`, `det_err = 2.4e-13`
- Traj 2 (warm cache): `acc=1`, `dH = +0.1145`, `plaq: 0.561675 → 0.555702`, `u_err = 2.5e-13`, `det_err = 2.4e-13`, `t = 207.97 s`
- Traj 3 (warm cache): `acc=1`, `dH = +0.0814`, `plaq: 0.555702 → 0.550652`, `u_err = 2.4e-13`, `det_err = 2.3e-13`, `t = 205.21 s`

---

## 5. Next-Phase Optimization Roadmap (GB10 FP64-ALU Findings)

With all CPU host bounce eliminated and `QUDA_ENABLE_TUNING=1` fixed, **65.9% (`135.3 s / 205.2 s`)** of wall time is now dominated by two **FP64-ALU-bound GPU phases** on GB10's 1:64 FP64:FP32 architecture:

1. **Symanzik Gauge Force (`73.35 s`, `35.7%`):**
   - Currently runs QUDA's 24-path `quda::gaugeForce` in FP64 (`d_U_thin` is FP64).
   - Running the inner Symanzik gauge kick in **FP32** (or fused 24-path Symanzik CUDA kernel with FP32 matmuls + FP64 momentum accumulation) unlocks GB10's 64× FP32 ALU rate (`73 s → ~2–4 s`) while preserving symplectic reversibility.
2. **GPU Stout Smear & Reverse Pullback (`61.97 s`, `30.2%`):**
   - Currently uses 14-sweep complex Jacobi eigendecomposition in FP64 + separate MILC layout copies.
   - Replacing 14-sweep Jacobi with exact **analytic Morningstar–Peardon Cayley–Hamilton** ($e^{iQ} = f_0 I + f_1 Q + f_2 Q^2$, with Taylor series for small $|Q|$) cuts FP64 FLOPs by **~8–10×**; fusing native QUDA `Float2` reads removes the MILC layout copy overhead (`62 s → ~5–8 s`).
3. **Multigrid & Hasenbusch Tuning (`52.7 s`, `25.6%`):**
   - Tune 2-level vs 3-level MG (`block = 4^4`, `n_vec = 24/32`, `nu_post`, `mg_refresh`) and 2-level vs 3-level Hasenbusch $\mu$ ladder at lighter physical-ish pion masses ($m_\pi \lesssim 300\text{ MeV}$).
   - Benchmark solo-GPU (once background `quda_thermalize` finishes its 640-config campaign) — expected solo-GPU throughput after items #1–#2 is **~30–50 s/traj** for full $32^4$ Path A.

---

## 6. Build & Reproduce Commands

```bash
# 1. Build QUDA with Multigrid + Clover for DGX Spark (sm_121)
./quda-spark/build_quda_spark.sh

# 2. Build 100%-GPU Path A runner (compiles stout_smear_gpu.cu + quda_path_a.cpp)
./hmc-gauge-gen/build_path_a.sh

# 3. Run all 5 exact 4^4 numerical verification gates (with full QUDA autotuning)
QUDA_RESOURCE_PATH=./tunecache_path_a ./hmc-gauge-gen/quda_path_a \
  --mode verify --xdim 4 --ydim 4 --zdim 4 --tdim 4 \
  --beta 3.5 --kappa 0.1365 --csw 1.0 --n-stout 2 --stout-rho 0.12 --hb-mu 0.15 \
  --t-boundary antiperiodic

# 4. Run 32^4 tuned CG vs QUDA Multigrid benchmark
QUDA_RESOURCE_PATH=./tunecache_path_a ./hmc-gauge-gen/quda_path_a \
  --mode mg_bench --xdim 32 --ydim 32 --zdim 32 --tdim 32 \
  --load-file /path/to/cfg_32x4.bin \
  --beta 3.5 --kappa 0.1282 --csw 1.0 --n-stout 2 --stout-rho 0.12 \
  --sloppy-prec half --sloppy-recon 12 --pipeline 1 --sloppy-accum 1 \
  --t-boundary antiperiodic --mg-levels 2 --mg-block 4 --mg-nvec 24 --tol 1e-10
```
