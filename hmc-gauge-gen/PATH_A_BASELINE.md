# Path A Baseline: Symanzik + 2-Stout Wilson-Clover + Hasenbusch + QUDA Multigrid

**Branch / Worktree:** `feat/path-a-stout-clover-mg` (`/home/vjordan/Code/spark-fusion-path-a`)  
**Target Platform:** NVIDIA DGX Spark (GB10, `sm_121`, 20 ARM cores, 119 GiB unified memory)  
**QUDA Backend:** `quda-spark/build/lib/libquda.so` built with `QUDA_GPU_ARCH=sm_121`, `QUDA_DIRAC_WILSON=ON`, `QUDA_DIRAC_CLOVER=ON`, `QUDA_DIRAC_CLOVER_HASENBUSCH=ON`, `QUDA_MULTIGRID=ON` (`QUDA_MULTIGRID_NVEC_LIST="24,32"`), `QUDA_PRECISION=14`, `QUDA_RECONSTRUCT=7`.  
**Scope:** Verified mathematical baseline and $32^4$ smoke test only (no kernel micro-optimization yet; optimization roadmap is prioritized below from baseline profiling).

---

## 1. Physics Action & Algorithm

Path A implements a BMW / SLiNC-style $O(a)$-improved lattice QCD action designed for pushing toward physical pion masses without exceptional-configuration instabilities:

1. **Tree-level Symanzik (Lüscher–Weisz) gauge action** on thin links $U$:
   $$S_g[U] = \frac{\beta}{3} \sum_x \left[ c_0 \sum_{\mu<\nu} \operatorname{Re}\operatorname{Tr}(1 - P_{\mu\nu}(x)) + c_1 \sum_{\mu\neq\nu} \operatorname{Re}\operatorname{Tr}(1 - R_{\mu\nu}(x)) \right]$$
   with $c_0 = \frac{5}{3}$, $c_1 = -\frac{1}{12}$ ($c_0 + 8c_1 = 1$), evaluated via QUDA's 24-path `quda::gaugeForce`.

2. **$N_{\text{stout}} = 2$ steps of 4D analytic stout smearing** ($\rho = 0.12$) with exact Morningstar–Peardon reverse-mode force pullback ([stout_smear.hpp](stout_smear.hpp)):
   - Forward step: $U'_\mu(x) = e^{i Q_\mu(x)} U_\mu(x)$, $Q_\mu = -i\,\mathrm{TA}(C_\mu U_\mu^\dagger)$, computed via exact $3\times 3$ complex Jacobi Hermitian eigendecomposition (singularity-free at $Q \to 0$ and degenerate eigenvalues).
   - Reverse pullback: exact Daleckii–Krein Fréchet derivative of $e^{iQ}$ + thread-safe pure-gather 6-staple chain rule pulling QUDA's projected smeared momentum force $F'_{\text{mom}}$ back onto thin links via the $SU(3)$ tangent-space identity $\Sigma'_{\text{eff}} = {U'_\mu}^\dagger F'_{\text{mom}}$.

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

## 2. Numerical Verification Gates ($4^4$ and $8^4$)

All 5 exact $4^4$ verification gates (`--mode verify`, $\beta=3.5$, $\kappa=0.1365$, $c_{\text{SW}}=1.0$, $N_{\text{stout}}=2$, $\rho=0.12$, $\mu=0.15$, antiperiodic temporal BC, FP64 everywhere, 4th-order central finite differences $\epsilon=10^{-3}$) **PASSED**:

| Gate | Description | Result | Threshold | Status |
|---|---|---|---|---|
| **TEST 1** | Symanzik gauge force ($c_0=5/3, c_1=-1/12$) vs FD | `max_abs = 1.239e-09`, `rel = 2.755e-10` | `rel < 1e-9` | **PASS** |
| **TEST 2** | 2-step 4D stout chain-rule pullback ($\rho=0.12$) vs FD | `max_abs = 8.467e-10`, `rel = 1.911e-10` | `rel < 1e-9` | **PASS** |
| **TEST 3** | Full Stout-Clover 1-level force (hop + $\sigma F$ + $-2\mathrm{TrLog}(C_{oo})$ + 2-stout, antiperiodic $t$) vs FD | `max_abs = 3.858e-10`, `rel = 2.692e-10` | `rel < 1e-7` | **PASS** |
| **TEST 4a** | Hasenbusch twist identity $\|\hat{M}_{\text{HB}} v\|^2 = \|\hat{M}_0 v\|^2 + \mu^2\|v\|^2$ | `rel = 1.310e-16` | `rel < 1e-13` | **PASS** |
| **TEST 4b** | Hasenbusch heavy force $(\hat{Q}^2+\mu^2)^{-1}$ + 2-stout pullback vs FD | `max_abs = 1.212e-10`, `rel = 9.341e-11` | `rel < 1e-7` | **PASS** |
| **TEST 5** | 2-level Hasenbusch nested Omelyan $O(h^2)$ scaling & reversibility ($\tau=0.5$, $N=4$ vs $N=8$) | $\Delta H(4) = -1.299750\times 10^{-2}$, $\Delta H(8) = -3.216330\times 10^{-3}$, **ratio = 4.041**; `dH_roundtrip = +0.000e+00`, `rev_link_rms = 7.608e-16` | `3.2 < ratio < 4.8`, `dH_rt < 1e-9`, `rms < 1e-12` | **PASS** |
| **$8^4$ MG** | 2-pass $\gamma_5$ QUDA MG GCR vs FP32/FP16 CG (`block=2, nvec=24`, $\kappa=0.124$) | `true_res = 7.445e-12`, `sol_rel_diff = 8.437e-10` | `sol_rel < 1e-7` | **PASS** |

---

## 3. $32^4$ Baseline Benchmarks & Smoke Tests

All $32^4$ tests were executed on thermalized $32^4$ gauge configuration `cfg_005440.bin` (`plaq_thin = 0.569526`, `rect_thin = 0.354573`, 2-stout `plaq_stout = 0.937876`, `rect_stout = 0.841035`) with `QUDA_ENABLE_TUNING=0` (see Section 4) while sharing the GB10 GPU with our live $32^4$ Wilson HMC production archiving campaign (`quda_thermalize`).

### 3.1 $32^4$ CG vs QUDA Multigrid Solver Benchmark (`--mode mg_bench`)

2-level QUDA Multigrid (`block = 4^4`, `n_vec = 24`, FP32 coarse/sloppy operator, FP16 smoother/null-space, `tol = 1e-10`, antiperiodic $t$-BC):

| $\kappa$ (2-stout Clover, $c_{\text{SW}}=1$) | CG Iters | CG Time (s) | CG True Res | MG Setup (s) | MG 2-Pass Iters | MG Time (s) | MG True Res | Solve Speedup | `sol_rel_diff` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0.1270** (moderate) | 584 | 22.676 | `9.899e-11` | 51.44 | 74 | 11.385 | `8.487e-12` | **1.99×** | `4.077e-09` | **PASS** |
| **0.1282** (near-critical) | 1,741 | 65.569 | `9.969e-11` | 65.24 | 94 | 12.287 | `7.325e-12` | **5.34×** | `5.615e-09` | **PASS** |

As the quark mass decreases toward criticality, CG iterations jump **2.98×** (`584 → 1,741`) while QUDA Multigrid remains nearly mass-independent (**1.08×** wall time, `11.39s → 12.29s`), already delivering a **5.34× solve speedup** before autotuning or 3-level MG optimization.

### 3.2 $32^4$ Formal Reversibility Audit (`--mode reversibility`, `--use-mg 1`)

Parameters: $\beta=3.5$, $\kappa=0.1270$, $c_{\text{SW}}=1.0$, $N_{\text{stout}}=2$, $\rho=0.12$, $\mu=0.15$, $\tau=0.5$, `steps = 4/2/2`, `tol = 1e-10`, `force_tol = 1e-8`, antiperiodic $t$-BC, `MG levels=2 block=4 nvec=24`.

- **MG setup time:** `35.93 s`
- **Forward / backward trajectory time:** `614.59 s` / `583.38 s`
- **Hamiltonian conservation & reversibility:**
  - `dH_fwd = +8.373006e+00`, `dH_bwd = -8.373006e+00`, **`dH_roundtrip = -2.794e-07`**
  - `fwd_link_rms = 1.2574e+00`, **`rev_link_rms = 7.854e-11`**, **`rev_link_max = 3.198e-10`** → **`passed = 1`**

### 3.3 $32^4$ HMC Smoke Tests (`--mode run`, `--use-mg 1`)

1. **Run A ($\tau=0.4$, `steps = 2/2/4`, 3 trajectories):**
   - `MG_SETUP = 36.48 s`
   - Traj 1: `dH = +2.5072`, `t = 342.28 s`, `u_err = 2.7e-13`, `det_err = 2.4e-13`
   - Traj 2: `dH = +3.0961`, `t = 340.14 s`, `u_err = 2.7e-13`, `det_err = 2.4e-13`
   - Traj 3: `dH = +3.6337`, `t = 336.00 s`, `u_err = 2.7e-13`, `det_err = 2.4e-13`
   - (All 3 rejected as expected because `cfg_005440.bin` is thermalized at $\beta=5.6$ Wilson rather than $\beta=3.5$ Symanzik, so `h_out=0.20` has `dH ~ 3`.)
2. **Run B ($\tau=0.20$, `steps = 2/2/4`, 2 trajectories — verifying Metropolis acceptance & live `updateMultigridQuda` thin refresh between accepted trajectories):**
   - `MG_SETUP = 35.61 s`
   - Traj 1: **`acc = 1` (100%)**, `dH = +0.0818`, `plaq: 0.569526 → 0.561675`, `rect: 0.354573 → 0.341948`, `u_err = 2.7e-13`, `det_err = 2.4e-13`, `t = 332.31 s` (`gauge=76.30 stout=30.56+122.12 clov=4.13 heavy=42.16(1317) light=35.49(329) force=16.85`)
   - Traj 2 (after live in-place `updateMultigridQuda` thin refresh): **`acc = 1` (100%)**, `dH = +0.1143`, `plaq: 0.561675 → 0.555702`, `rect: 0.341948 → 0.332780`, `u_err = 2.7e-13`, `det_err = 2.4e-13`, `t = 335.14 s` (`gauge=77.85 stout=29.50+125.54 clov=4.20 heavy=42.30(1317) light=35.20(326) force=16.29`)

### 3.4 Baseline Phase Timing Breakdown ($32^4$, `reversibility` fwd, `steps = 4/2/2`)

| Phase | Time (s) | Share | Implementation (Baseline) |
|---|---:|---:|---|
| **`stout_bwd`** | **252.08 s** | **41.0%** | Host CPU OpenMP FP64 Jacobi + 6-staple pullback + D2H/H2D |
| **`gauge`** | **86.96 s** | **14.1%** | GPU `quda::gaugeForce` (24 Symanzik paths, untuned) + host `symanzik_gauge_action` |
| **`heavy`** | **86.83 s** | **14.1%** | GPU CG on $\hat{Q}^2+\mu^2$ (34 solves, 2,436 iters, untuned FP32, `chrono=0`, `pipeline=0`) |
| **`light`** | **69.00 s** | **11.2%** | GPU QUDA 2-level MG 2-pass GCR (9 solves, 574 iters, untuned) |
| **`stout_fwd`** | **65.57 s** | **10.7%** | Host CPU OpenMP FP64 2-step stout smear + H2D |
| **`force`** | **35.23 s** | **5.7%** | GPU Clover hop + $\sigma F$ + leaf derivative (34 calls, untuned) |
| **`clov_ref`** | **7.72 s** | **1.3%** | GPU in-place `hmcRefreshResidentGaugeState` |
| **Total** | **614.59 s** | **100%** | **51.7% (`317.65 s`) is host CPU stout smearing/pullback** |

---

## 4. Known Baseline Finding (`sm_121` Clover Autotuner)

During $32^4$ bring-up, we isolated a Blackwell (`sm_121`) QUDA kernel autotuner bug in `WilsonCloverPreconditioned`:
- With `QUDA_ENABLE_TUNING=1`, the autotuned `WilsonCloverPreconditioned` FP32 sloppy kernel (`tc_mma` / shared carveout path inherited from the FP4 experiment branch) produced `NaN` on `16x32x32x32` (`|Dslash_sloppy rs| = nan`), even though FP64 `|Mhat rhs| = 2.622e+03` was exact.
- With `QUDA_ENABLE_TUNING=0`, both `recon=12` and `recon=18` match FP64 identically (`|Dslash_sloppy rs| = 1.011e+04`, `|Mhat_sloppy rhs| = 2.622e+03`) and every $32^4$ CG, MG, reversibility, and HMC test passes cleanly.

Resolving this `sm_121` Clover autotuner issue is Priority #2 in the optimization phase.

---

## 5. Prioritized Optimization Roadmap (Next Phase)

1. **Port 4D Stout Smearing & Reverse Pullback to GPU CUDA (`51.7%` of wall time, ~`318s → ~2s`):**
   - Replace host OpenMP `stout_smear_stack` with QUDA's native GPU `STOUTStep` (or fused CUDA kernel).
   - Write a fused GPU CUDA kernel for the 3x3 Hermitian Daleckii–Krein pullback + 6-staple gather (`stout_pullback_step`), eliminating all 34× H2D/D2H 576 MiB gauge/momentum transfers per trajectory.
2. **Fix `sm_121` `WilsonCloverPreconditioned` Autotuner & Enable Persistent Tunecache (`~3–5×` speedup on all GPU phases):**
   - Isolate which autotune dimension (`tc_mma`, `carve_out`, or non-multiple-of-32 `block.x`) produces `NaN` on `16x32x32x32`, disable only that unsafe candidate in `quda-spark/src/`, and run with tuned kernels + persistent `QUDA_RESOURCE_PATH`.
3. **Move `symanzik_gauge_action` to GPU (`quda::plaq` + `quda::gaugeLoopTrace`):**
   - Eliminate the remaining host gauge download at the start/end of every trajectory.
4. **Re-enable Solver Optimizations on Heavy & Light Levels:**
   - Enable chronological initial guesses (`--chrono-dim 4–6`), pipelined CG (`--pipeline 1`), and FP16 sloppy CG on the heavy Hasenbusch solve.
   - Tune 2-level vs 3-level QUDA MG (`block = 4^4`, `n_vec = 24/32`, `nu_post = 4/6/8`, `setup_tol`, `mg_refresh`) and move Hasenbusch $\mu$ ladder (2-level vs 3-level $\mu_1, \mu_2$) for optimal $\Delta H$ vs solve cost at physical-ish pion masses ($m_\pi \lesssim 300\text{ MeV}$).

---

## 6. Build & Reproduce Commands

```bash
# 1. Build QUDA with Multigrid + Clover for DGX Spark (sm_121)
./quda-spark/build_quda_spark.sh

# 2. Build Path A baseline runner
./hmc-gauge-gen/build_path_a.sh

# 3. Run all 5 exact 4^4 numerical verification gates
QUDA_ENABLE_TUNING=0 OMP_NUM_THREADS=16 ./hmc-gauge-gen/quda_path_a \
  --mode verify --xdim 4 --ydim 4 --zdim 4 --tdim 4 \
  --beta 3.5 --kappa 0.1365 --csw 1.0 --n-stout 2 --stout-rho 0.12 --hb-mu 0.15 \
  --t-boundary antiperiodic

# 4. Run 32^4 CG vs QUDA Multigrid benchmark
QUDA_ENABLE_TUNING=0 OMP_NUM_THREADS=16 ./hmc-gauge-gen/quda_path_a \
  --mode mg_bench --xdim 32 --ydim 32 --zdim 32 --tdim 32 \
  --load-file /path/to/cfg_32x4.bin \
  --beta 3.5 --kappa 0.1282 --csw 1.0 --n-stout 2 --stout-rho 0.12 \
  --sloppy-prec half --sloppy-recon 12 --pipeline 0 --sloppy-accum 0 \
  --t-boundary antiperiodic --mg-levels 2 --mg-block 4 --mg-nvec 24 --tol 1e-10
```
