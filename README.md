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

## How We Optimized HMC Specifically for DGX Spark (GB10 `sm_121`)

Running production $32^4$ dynamical $N_f = 2$ HMC on a single desktop GPU required matching both the **QUDA solver** and the **HMC integrator** to the exact bottlenecks of the **NVIDIA GB10** architecture (**273 GB/s unified LPDDR5X bandwidth**, **1:64 FP64:FP32 ALU ratio**, **128 GB unified memory**, single-GPU topology) while keeping the **Metropolis target distribution strictly exact in FP64**.

Starting from a standard native C++ QUDA HMC baseline, our GB10-focused optimizations delivered:
* **`4.00×` faster Dirac CG iterations** (`455 → 1,822 iter/s`) over QUDA's pure-FP64 solver via FP16 recon-12 sloppy operators + pipelined CG + sloppy partial accumulation.
* **`2.4–2.5×` faster full $32^4$ $\tau=1.0$ HMC trajectories** (`166–177 s → 69.7–70.3 s / MDTU`) on top of single-timescale FP16 QUDA HMC via 2-level Hasenbusch mass preconditioning, 3-timescale nested Omelyan integration, chronological guesses, and zero-copy single-GPU inner gauge updates — running **14.4 days / 17,664 MDTU at 99.85% GPU duty cycle with zero solver breakdowns (~900,000+ CG solves)**.

### 1. Measured C++ QUDA HMC Optimization Ladder ($32^4$ $N_f=2$ Wilson, $\beta=5.60, \kappa=0.1560$, $\tau=1.0$)

| Optimization Stage | Native C++ QUDA Configuration | Wall Time / 1.0 MDTU | Acceptance | Speedup vs Stage 0 (QUDA FP16) | What Changed |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **0. Baseline C++ QUDA (FP16 single-timescale)** | `quda_thermalize.cpp`, 4th-order `FGI` (`τ = 1.0, N = 20, h = 0.05, chrono = 0`), FP16 recon-12 sloppy CG + FP64 reliable updates *(already ~3.3× faster per CG iter than pure-FP64 QUDA)* | `166–177 s` | `~85%` | `1.0×` | Single-timescale integration forces ~63 expensive light-mass ($\kappa=0.156$) solves per trajectory |
| **1. Pipelined CG + Sloppy Accumulator** | Added `pipeline=1`, `sloppy_accum=1`, `reliable_delta=0.1`, persistent $32^4$ `tunecache.tsv` | `~140–145 s` | `~85%` | **`~1.2×`** | Fewer LPDDR5X memory passes inside the CG loop (+18–22% solver iter/s on GB10; **4.00×** total vs pure-FP64 QUDA CG) |
| **2. 2-Level Hasenbusch + 3-Timescale Nested Omelyan** | Exact determinant split ($\kappa_1 = 0.150$) on 3 nested 2MN levels (`n_out=6, n_mid=2, n_in=2`) | `~75–80 s` | `78–85%` | **`~2.2×`** | Slashed expensive light-mass ($\kappa=0.156$) solves from **~63 → 13 per trajectory** (3.2–4.5× fewer CG iters); isolated stiff UV gauge force onto cheap inner steps |
| **3. Chronological Guess + Single-GPU Zero-Copy** | `chrono=4` minimal-residual extrapolation, endpoint/commuting-kick reuse, hoisted scratch buffers, removed redundant single-GPU `updateExtendedGaugeResident` halo copies, `force_tol=1e-8` / endpoint `tol=1e-10` | **`69.7–70.3 s`** | **`78.2%`** (`85.3%` expected) | **`~2.4–2.5×`** | Zero wasted halo copies on single-GPU Spark; ~120 archived $32^4$ configs/day (`dn=10`) at **11.8 GiB GPU / 1.8 GiB host RSS** |

*(Combined with the `4.00×` solver gain over pure-FP64 QUDA CG, the full stack achieves roughly an **~8–10×** speedup over an unpreconditioned pure-FP64 C++ QUDA baseline on GB10.)*

---

### 2. Deep Dive: *How* Each Spark-Specific Optimization Works

#### A. Breaking the GB10 FP64 & LPDDR5X Wall with Mixed-Precision Pipelined CG
Because GB10's FP64 throughput is 1/64th of its FP32/FP16 rate and $32^4$ Dslash is strictly memory-bandwidth-bound at 273 GB/s, pure FP64 Krylov iterations leave >75% of the chip idle. Matched 200-iteration fixed-work benchmarks on GB10 (`sm_121a`, $16^3\times 32$, $\beta=5.6, \kappa=0.156$; full report in [`quda-spark/RESULTS_FP4_SPARK.md`](quda-spark/RESULTS_FP4_SPARK.md)) show exactly where the speedup comes from:

| QUDA Sloppy Operator Configuration | Median Time / 200 Iters | Iterations / sec | Speedup vs FP64 |
| :--- | ---: | ---: | ---: |
| FP64 reference | `439.110 ms` | `455` | `1.00×` |
| FP32 sloppy operator | `197.017 ms` | `1,015` | `2.23×` |
| FP16 tensor contractions (default CG) | `134.043 ms` | `1,492` | `3.28×` |
| FP4 E2M1 experimental (default CG) | `131.211 ms` | `1,524` | `3.35×` |
| FP4 E2M1 + `pipeline=1` + `sloppy_accum=1` | `111.675 ms` | `1,791` | `3.93×` |
| **FP16 + `pipeline=1` + `sloppy_accum=1` (Production)** | **`109.782 ms`** | **`1,822`** | **`4.00×`** |

* **Key engineering finding:** On GB10, experimental FP4 E2M1 contractions overlap with FP16 within noise because the bottleneck is spinor/gauge memory traffic rather than MMA ALU throughput. Combining **FP16 sloppy storage**, **12-parameter $SU(3)$ link reconstruction (`sloppy_recon=12`, cutting gauge traffic by 33%)**, **QUDA's pipelined CG (`pipeline=1`)**, and **low-precision partial solution accumulation (`sloppy_accum=1`)** with **FP64 reliable updates (`reliable_delta=0.1`)** delivers the full **4.00× solver speedup** with zero loss of exactness.

#### B. 2-Level Hasenbusch Mass Preconditioning & 3-Timescale Nested Omelyan (`6 / 2 / 2`)
With single-timescale integration, both the stiff UV Wilson plaquette force and the expensive IR light-quark force are evaluated on the same fine step size ($h \le 0.05$, requiring ~63 expensive $\kappa=0.156$ solves per $\tau=1.0$ trajectory). Even a 2-timescale Sexton–Weingarten split (`sw_omelyan`) hit a genuine reversible symplectic instability above $h_{\text{out}} \approx 0.08$ due to the unpreconditioned fermion force norm.

In [`hmc-gauge-gen/quda_thermalize.cpp`](hmc-gauge-gen/quda_thermalize.cpp), we implemented **exact 2-level Hasenbusch mass preconditioning**:

$$\det\!\big(M^\dagger(\kappa) M(\kappa)\big) = \det\!\big(M^\dagger(\kappa_1) M(\kappa_1)\big) \cdot \det\!\Big(M_1^{-\dagger}\, M^\dagger(\kappa) M(\kappa)\, M_1^{-1}\Big), \qquad \kappa = 0.1560,\; \kappa_1 = 0.1500$$

mapped onto a **3-level nested 2nd-order Omelyan (2MN, $\lambda = 0.1931833275$) integrator**:
1. **Outer level (`n_out = 6`, $h_{\text{out}} = 1/6$):** Evaluates the infrared Hasenbusch ratio force. Because the heavy preconditioner $\kappa_1 = 0.150$ cancels the UV fermion force modes, the outer force norm drops dramatically — cutting light-mass $\kappa = 0.156$ solves from **~63 down to just 13 per trajectory**.
2. **Middle level (`n_mid = 2`, $h_{\text{mid}} = 1/12$):** Evaluates the heavy auxiliary fermion force ($\kappa_1 = 0.150$), whose much larger mass gap converges in a fraction of the CG iterations.
3. **Inner level (`n_in = 2`, $h_{\text{in}} = 1/24$):** Evaluates the pure-gauge Wilson plaquette force (`~70 ms/call` on $32^4$).
   * **Data-driven error-budget tuning:** A single-trajectory ablation on the quenched $\beta=5.82$ start showed that `n_in=1` contributed **61%** of the $\Delta H$ error (causing `0/9` acceptance out of the gate), while `n_in=4` over-spent `46 s/traj` in `gaugeForce` (`110 s/traj` total). Locking **`n_out=6, n_mid=2, n_in=2`** balanced all three timescales at **`~70 s/traj`** and **`78.2%` steady-state acceptance** (`~19 s/traj` in pure gauge).

#### C. Single-GPU Unified-Memory & Solver-Reuse Optimizations
* **Zero-copy inner gauge loop:** Eliminated redundant per-step `updateExtendedGaugeResident` halo transfers inside the single-GPU inner gauge loop (verified bit-for-bit on $4^4$: `dH_roundtrip = 0.0`, `rev_link_rms = 2.58e-16`), and hoisted temporary gauge scratch buffers out of the MD loop.
* **Chronological initial guesses (`chrono=4`):** Maintains a 4-vector minimal-residual chronological history per pseudofermion in GB10's 128 GB unified memory, cutting MD force solve iterations while preserving reversibility.
* **Endpoint & commuting-kick solution reuse:** Reuses the exact converged solution vectors $x_0$ and $x_\tau$ between the initial/final Hamiltonian evaluations and the adjacent commuting force kicks.
* **Split MD vs. Metropolis tolerances:** Uses `force_tol = 1e-8` during MD force steps and strict `tol = 1e-10` true FP64 residual at the $H_{\text{init}}$ / $H_{\text{final}}$ Metropolis endpoints.
* **Persistent QUDA autotuning (`tunecache.tsv`):** Caches optimal `sm_121` block/grid launch parameters on disk so restarts immediately hit peak throughput without warm-up overhead.

---

### 3. Exactness, Reversibility & 17,664-MDTU Production Proof

Every optimization above is **strictly exact** — there is zero approximation to the FP64 Wilson action or Metropolis accept/reject step:

| Component | Precision / Format |
| :--- | :--- |
| **Gauge fields (`cfg_*.bin`, `checkpoint.bin`)** | **Full FP64**, full 18-real $SU(3)$ (`QUDA_RECONSTRUCT_NO`, `576 MiB` each, `u_err ~ 1e-15`, `det_err ~ 1e-15`) |
| **MD gauge links, momenta, forces, pseudofermions** | **Full FP64 (`double`)** |
| **Hamiltonian $H_{\text{init}}, H_{\text{final}}$ & Metropolis step** | **Full FP64 (`double`)**, true residual `tol = 1e-10` |
| **Inner CG Krylov iterations** | **FP64 outer + FP16 recon-12 sloppy inner** (`reliable_delta = 0.1`, `pipeline = 1`, `sloppy_accum = 1`) |

#### Formal 3-Regime $32^4$ Reversibility Audit (Locked Policy: `hasenbusch 6/2/2, hb_kappa=0.150, chrono=4`)
| Regime | Initial Plaquette | Fwd Time | $\Delta H_{\text{fwd}}$ | $\Delta H_{\text{roundtrip}}$ | `rev_link_rms` | $SU(3)$ `u_err` / `det_err` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Equilibrium dynamical** | `0.57050` | `75.94 s` | `-0.1258` | `-2.20e-3` | `7.24e-9` | `1.24e-14` / `1.20e-14` |
| **Above (`cold → β=5.81`)** | `0.57220` | `72.62 s` | `+0.8104` | `+2.54e-3` | `7.00e-9` | `6.22e-15` / `5.11e-15` |
| **Below (`hot → β=5.65`)** | `0.52918` | `51.92 s` | `-8.9104` | `-6.97e-5` | `3.28e-9` | `6.22e-15` / `5.13e-15` |

#### Long-Run Production Stability (`17,664` Trajectories across 4 Independent Chains)
* **Thermalization:** Hot (`β=5.65`) and cold (`β=5.81`) chains met and crossed on the SESAM equilibrium plaquette (`0.56985(6)`) in **13.5 hours** (`common = 175` traj/chain).
* **Convergence & Creutz/Jarzynski check:** At `common = 4,400` (**17,600 MDTU**, 14.34 days wall time, **99.85% GPU duty cycle**), all 14 monitored observables reached `last_half` $\hat{R} \le 1.0043$, $\langle P \rangle = 0.5698626(76)$ ($0.21\sigma$ from SESAM), $\langle e^{-\Delta H} \rangle = 0.990\text{–}1.006$, and **zero solver errors or numerical breakdowns**.
* **Footprint:** Steady **11.8 GiB GPU + 1.8 GiB host RSS** (~11% of DGX Spark's 119 GiB unified memory), leaving >100 GiB headroom for concurrent CPU/GPU analysis.

---

## Pushing Toward Larger Lattices & Physical Quark Masses (Multigrid + Improved Actions)

To move from our heavy-quark $32^4$ Wilson baseline ($m_\pi \approx 936\text{ MeV}$) down toward **near-physical and physical pion masses ($m_\pi \approx 135\text{–}300\text{ MeV}$)** on a single DGX Spark, two QUDA capabilities are already enabled in [`quda-spark/build_quda_spark.sh`](quda-spark/build_quda_spark.sh):

| Target Regime ($m_\pi$ / $m_q^{\overline{\text{MS}}}$) | Recommended Action & Solver Stack | Realistic Single-GB10 Throughput | Notes |
| :--- | :--- | :--- | :--- |
| **`~936 MeV` / `~100 MeV` (Current baseline)** | $32^4$ Wilson + 2-level Hasenbusch + FP16 pipelined CG | `~70 s/traj` | Validated over 21,000+ MDTU; 640 configs in ~5 days |
| **`~500 MeV` / `~25 MeV`** | $32^4$ Wilson + 3-level Hasenbusch | `~2.5–3.5 min/traj` | Direct drop-in extension of `quda_thermalize.cpp` |
| **`~280–380 MeV` / `~12–20 MeV`** | $32^4$ **$O(a)$-improved Clover + Symanzik** + **`QUDA_MULTIGRID=ON`** | `~1.5–3 min/traj` | **DGX Spark sweet spot** ($m_\pi L \approx 3.7\text{–}5.0$); avoids unimproved Wilson's Aoki/exceptional-config wall |
| **`~180–220 MeV` / `~6–9 MeV`** | $32^3\times 64$ ($a \approx 0.11\text{–}0.12\text{ fm}$, $L \approx 3.8\text{ fm}$) stout-Clover + Symanzik + **QUDA Multigrid** | `~5–12 min/traj` | Reachable on 1 GB10 (only 2× current volume; fits easily in 128 GB unified memory) |
| **Physical (`135 MeV` / `3.4 MeV`)** | $48^3\times 96$–$64^3\times 128$ ($L \gtrsim 5.8\text{ fm}$) + MG + Clover + Symanzik/HISQ | `~30–120 min/traj` | Fits in GB10's 128 GB unified memory for development & prototyping; multi-GPU QUDA recommended for large ensembles |

1. **QUDA Adaptive Multigrid (`QUDA_MULTIGRID=ON`):**
   * Krylov solver iterations diverge as $\sim 1/m_\pi^2$ on larger lattices; QUDA's GPU adaptive aggregation multigrid (`newMultigridQuda` + outer GCR with `inv_type_precondition = QUDA_MG_INVERTER`) keeps Dirac solves at ~15–25 iterations down to near-physical quark masses.
   * `quda_thermalize.cpp` already carries the MG lifecycle hook (`mg_prec` / `destroyMultigridQuda`), and `quda-spark/build_quda_spark.sh` builds `NVEC = 6, 24, 32` out of the box so coarse null-space vectors stay resident in GB10's 128 GB unified memory.
2. **Improved Gauge & Fermion Actions (`QUDA_FORCE_GAUGE=ON`, `QUDA_DIRAC_CLOVER=ON`):**
   * **Gauge actions:** QUDA supports **tree-level / 1-loop Symanzik**, **Iwasaki**, and **DBW2** rectangular-loop gauge actions (`QUDA_GAUGE_SYMANZIK`, `QUDA_GAUGE_IWASAKI`, `QUDA_GAUGE_DBW2`) — sharply reducing $O(a^2)$ lattice artifacts and improving topological tunneling at fine spacing.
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
