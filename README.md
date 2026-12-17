# Spark Fusion Base (`spark-fusion-base`)

**A focused, end-to-end Lattice QCD stack engineered for NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory) — built on [QUDA](https://github.com/lattice/quda).**

> **Built on & encouraging upstream QUDA:** Core fermion inversions, Hasenbusch HMC forces, multigrid preconditioning, and improved gauge actions in this repository come directly from **[QUDA (`lattice/quda`)](https://github.com/lattice/quda)**. If you need multi-node / exascale MPI scaling, additional discretizations, or upstream support, **start with and contribute directly to [lattice/quda](https://github.com/lattice/quda)**. `spark-fusion-base` packages a focused, self-contained DGX Spark (`sm_121`) copy of QUDA alongside our single-node production HMC orchestrator, 100×+ gauge-field compression suite, native Blackwell CUDA scale-setting kernels, and meson spectroscopy pipeline.

---

## Why Spark Fusion Base?

An **NVIDIA DGX Spark** (Grace-Blackwell GB10, `sm_121`, 20 ARM cores, **128 GB unified LPDDR5X memory**, 273 GB/s) has an unusual superpower for desktop Lattice QCD: its **128 GB unified memory** easily holds full $32^4$, $48^4$, and even $64^4$ gauge fields, multigrid null-space vectors, and chronological solver histories on a single silent workstation — without multi-node MPI overhead — while demanding careful precision engineering (GB10's FP32/FP16/FP4 throughput is 64×+ higher than its FP64 ALU rate, and memory bandwidth is the primary roofline).

`spark-fusion-base` brings together five tightly integrated components validated end-to-end on a **$32^4$, $N_f = 2$ dynamical Wilson production ensemble** ($\beta = 5.60, \kappa = 0.1560$, SESAM benchmark):

| Module | Directory | What It Does | Hardware Target |
| :--- | :--- | :--- | :--- |
| **QUDA for Spark** | [`quda-spark/`](quda-spark/) | Focused copy of QUDA source + `sm_121` CMake recipe enabling **Multigrid** (`QUDA_MULTIGRID=ON`) & **improved gauge actions** (Symanzik / Iwasaki / Clover), plus GB10 FP4/low-precision benchmarks. | GB10 CUDA (`sm_121`) |
| **Gauge Field Generation** | [`hmc-gauge-gen/`](hmc-gauge-gen/) | Hasenbusch-preconditioned $N_f = 2$ dynamical HMC (`quda_thermalize.cpp`), resumable 4-chain round-robin campaign orchestrator, SHA-256 checkpointing, and multi-window $\hat{R}$ / ESS convergence gate. | GB10 GPU (QUDA) |
| **Gauge Field Compression** | [`gauge-compression/`](gauge-compression/) | Physics-validated lossy & hybrid $SU(3)$ gauge compression benchmarks reaching **168×** (Wilson flow → Landau gauge → $\mathfrak{su}(3)$ → 4D ZFP) with accuracy calibration and full physics audit. | CPU OpenMP |
| **Scale Determination** | [`scale-determination/`](scale-determination/) | Native `sm_121` CUDA + CPU OpenMP libraries for **Lüscher RK3 Wilson flow** ($t_0, w_0, Q$) and **3D spatial APE-smeared static quark potential** ($V(r)$, $r_0, r_1$) with tree-level $r_I$ improvement & block jackknife. | GB10 CUDA (`sm_121`) + CPU ref |
| **Meson Spectroscopy** | [`spectroscopy/`](spectroscopy/) | QUDA-backed $Z_4$-wall & point-source **pion & $\rho$ correlators** + independent QUDA RK3 Wilson-flow cross-validation, AIC fit averaging, and free-field verification. | GB10 GPU (QUDA) |

---

## Verified Physics Results ($32^4$ $N_f = 2$ Dynamical Wilson, $\beta = 5.60, \kappa = 0.1560$)

All modules have been cross-validated on our 4-chain $32^4$ production ensemble (frozen Hasenbusch HMC: $\tau=1.0$, $\kappa_{\text{HB}}=0.150$, `6/2/2` nested steps, `chrono=4`, half-precision recon-12 sloppy inner solves, `~70 s/traj`, `~78.5%` acceptance):

| Observable | Measured (`spark-fusion-base`) | Cross-Check / Literature Reference |
| :--- | :--- | :--- |
| **Plaquette $\langle P \rangle$** | `0.5698626(76)` | SESAM ref: `0.56985(6)` |
| **Wilson flow $t_0 / a^2$ (Clover)** | `2.6064 ± 0.0087` (`N=48`, native CUDA) | QUDA `measure_ensemble` (`N=8`): `2.6058 ± 0.0249` |
| **Wilson flow $\sqrt{t_0} / a$ (Clover)** | `1.6144 ± 0.0027` | $N_f=2$ ($\sqrt{t_0}=0.1535\text{ fm}$) $\Rightarrow a = 0.0951(8)\text{ fm}$ |
| **BMW flow $w_0 / a$ (Clover)** | `1.6564 ± 0.0034` | QUDA `measure_ensemble`: `1.6545 ± 0.0090` |
| **Ratio $w_0 / \sqrt{t_0}$** | `1.0260 ± 0.0006` | Heavy-quark / pure-gauge continuum $\approx 1.03$ |
| **Sommer scale $r_0 / a$ (2-exp, $\gamma$-corr.)** | `4.995 ± 0.025 (stat) ± 0.043 (sys)` | SESAM (`hep-lat/0003012`, $16^3\times 32$): `5.11(3)` |
| **Sommer scale $r_1 / a$** | `3.585 ± 0.013 (stat) ± 0.050 (sys)` | $r_0 / \sqrt{t_0} = 3.094(31)$ (continuum `3.04–3.15`) |
| **Lattice spacing $a$ & box $L=32a$** | **`a ≈ 0.095 fm` (`a⁻¹ ≈ 2.08 GeV`, `L ≈ 3.04 fm`)** | $\sqrt{t_0}$ (`0.0951 fm`) & $r_0$ (`0.0949 fm`) agree to **0.2%** |
| **Pion mass $a m_\pi$ ($Z_4$ wall)** | `0.4511 ± 0.0037` ($m_\pi L = 14.44$) | $m_\pi \approx 936\text{ MeV}$ (heavy SESAM sea quarks) |
| **Vector mass $a m_\rho$ & $m_\pi/m_\rho$** | `0.5409 ± 0.0051`, **$m_\pi/m_\rho = 0.834$** | SESAM published $m_\pi/m_\rho \approx 0.83$ |
| **Topological charge $Q(t_0)$** | $\langle Q \rangle = -0.45$, $\mathrm{std}(Q) = 9.27$ | Range $[-23.5, +21.9]$ across 45+ sectors (unfrozen) |
| **Gauge field compression** | **168.1×** (`WF1.0_ZFP_tol=2.0`, 640 configs → 2.3 GB) | Tunable accuracy-calibrated ZFP (see [`gauge-compression/REPORT.md`](gauge-compression/REPORT.md)) |

![Scale Determination 4-Panel Summary](scale-determination/figures/scale_determination.png)

---

## Pushing Toward Larger Lattices & Physical Quark Masses (Multigrid + Improved Actions)

To move from heavy-quark $32^4$ Wilson benchmarks ($m_\pi \approx 936\text{ MeV}$) to **$48^4 / 64^4$ lattices near the physical pion mass ($m_\pi \approx 135\text{–}300\text{ MeV}$)**, two QUDA capabilities are already compiled in via [`quda-spark/build_quda_spark.sh`](quda-spark/build_quda_spark.sh):

1. **QUDA Adaptive Multigrid (`QUDA_MULTIGRID=ON`):**
   * Critical slowing down of Krylov solvers scales as $\sim 1/m_\pi^2$ on larger lattices; QUDA's GPU adaptive aggregation multigrid (`newMultigridQuda` / `QUDA_GCR_INVERTER` with `inv_type_precondition = QUDA_MG_INVERTER`) removes critical slowing down for both HMC fermion forces and spectroscopy inversions.
   * `quda_thermalize.cpp` already carries the MG lifecycle hook (`mg_prec` / `destroyMultigridQuda`), and `quda-spark/build_quda_spark.sh` builds `NVEC = 6, 24, 32` out of the box for 128 GB unified memory (where null-space vectors easily stay resident).
2. **Improved Gauge & Fermion Actions (`QUDA_FORCE_GAUGE=ON`, `QUDA_DIRAC_CLOVER=ON`):**
   * **Gauge actions:** QUDA supports **tree-level / 1-loop Symanzik**, **Iwasaki**, and **DBW2** rectangular-loop gauge actions (`QUDA_GAUGE_SYMANZIK`, `QUDA_GAUGE_IWASAKI`, `QUDA_GAUGE_DBW2`) in addition to Wilson plaquette — drastically reducing $O(a^2)$ discretization errors and improving topological tunneling at fine lattice spacing.
   * **Fermion actions:** Enable $O(a)$-improved **Wilson-Clover** (`c_sw > 0`, `QUDA_CLOVER_WILSON_DSLASH`) with multi-level Hasenbusch / RHMC mass preconditioning (or `QUDA_DIRAC_STAGGERED=ON` for HISQ $N_f = 2+1+1$).

---

## Quick Start

### 1. Build QUDA for DGX Spark (`sm_121`)
```bash
cd quda-spark
chmod +x build_quda_spark.sh
./build_quda_spark.sh        # Builds quda-spark/build/lib/libquda.so with Multigrid + Clover + Gauge Forces
```
*(Or point `QUDA_SRC_DIR` and `QUDA_BUILD_DIR` to an existing upstream `lattice/quda` installation.)*

### 2. Build & Run HMC Gauge Field Generation
```bash
cd hmc-gauge-gen
chmod +x build.sh && ./build.sh
python3 -u run_campaign.py \
  --root /path/to/campaign-32x4 \
  --integrator hasenbusch --tau 1.0 --n-steps 6 --n-mid-steps 2 --n-inner-steps 2 \
  --hb-kappa 0.150 --chrono-dim 4 --tol 1e-10 --force-tol 1e-8 \
  --sloppy-prec half --sloppy-recon 12 --segment-trajs 50 \
  --save-config-every 10 --save-config-start 4450 --max-configs-total 640
```

### 3. Build & Run GPU Scale Determination ($t_0, w_0, r_0, r_1$)
```bash
cd scale-determination
chmod +x build.sh && ./build.sh
python3 -u run_scale_measurements.py
python3 analyze_scale.py
```

### 4. Build & Run Gauge Field Compression Suite
```bash
cd gauge-compression
chmod +x build.sh && ./build.sh
python3 02_codec_benchmarks.py
```

### 5. Build & Run QUDA Pion / $\rho$ Spectroscopy
```bash
cd spectroscopy
chmod +x build.sh && ./build.sh
./build/measure_ensemble --help
```

---

## Attribution & License

* **Spark Fusion Base code:** MIT License (see [`LICENSE`](LICENSE)).
* **QUDA (`quda-spark/src/`):** Copyright © 2009–2022, **QUDA Developers** (MIT License; NVIDIA CUB/generics BSD 3-Clause). See [`quda-spark/LICENSE`](quda-spark/LICENSE) and [`ATTRIBUTION.md`](ATTRIBUTION.md) for full copyright notices and required academic citations.
* **Please support upstream QUDA:** <https://github.com/lattice/quda>
