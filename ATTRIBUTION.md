# Attribution & Upstream Citations

`spark-fusion-base` is built directly on top of **QUDA** and decades of foundational
Lattice QCD algorithms and physics benchmarks. We strongly encourage researchers and
developers who need general multi-GPU / exascale capabilities, additional fermion
discretizations, or upstream bug fixes to use and contribute directly to upstream
**[lattice/quda](https://github.com/lattice/quda)**.

---

## 1. QUDA (Core GPU Lattice QCD Library)

* **Repository:** <https://github.com/lattice/quda>
* **License:** MIT License (Copyright © 2009–2022, QUDA Developers), with NVIDIA-licensed
  CUB/generics components under BSD 3-Clause. Full verbatim license preserved in
  [`quda-spark/LICENSE`](quda-spark/LICENSE) and [`quda-spark/src/LICENSE`](quda-spark/src/LICENSE).
* **How it is used here:**
  * `quda-spark/src/` contains a focused copy of QUDA (including Grace-Blackwell `sm_121`
    precision/accumulator experiments) so DGX Spark users have a self-contained, reproducible
    build with **Multigrid** (`QUDA_MULTIGRID=ON`) and **improved gauge actions**
    (Wilson, Symanzik, Iwasaki, DBW2, Clover) ready to enable.
  * `hmc-gauge-gen/` links directly against `libquda.so` for Hasenbusch-preconditioned
    $N_f = 2$ dynamical HMC trajectories.
  * `spectroscopy/` links directly against `libquda.so` for Wilson Dirac inversions
    ($Z_4$ wall & point sources) and independent gradient-flow cross-validation.

### Primary QUDA Citations
If you use this repository or any QUDA-backed module in published work, please cite QUDA:

1. **M. A. Clark, R. Babich, K. Barros, R. C. Brower, and C. Rebbi**,
   *"Solving Lattice QCD systems of equations using mixed precision solvers on GPUs"*,
   Comput. Phys. Commun. **181** (2010) 1517–1528, [arXiv:0911.3191](https://arxiv.org/abs/0911.3191).
2. **R. Babich, M. A. Clark, B. Joó, G. Shi, R. C. Brower, and S. Gottlieb**,
   *"Scaling Lattice QCD beyond 100 GPUs"*,
   SC11 International Conference for High Performance Computing, Networking, Storage and Analysis (2011),
   [arXiv:1109.2935](https://arxiv.org/abs/1109.2935).
3. **M. A. Clark, B. Joó, A. Strelchenko, M. Cheng, A. Gambhir, and R. Brower**,
   *"Accelerating Lattice QCD Multigrid on GPUs Using Fine-Grained Parallelization"*,
   SC16 (2016), [arXiv:1612.07873](https://arxiv.org/abs/1612.07873) *(cite when using QUDA Multigrid)*.

---

## 2. Physics & Algorithmic References

* **Hasenbusch Mass Preconditioning:** M. Hasenbusch, Phys. Lett. B **519** (2001) 177,
  [hep-lat/0107019](https://arxiv.org/abs/hep-lat/0107019).
* **SESAM $N_f=2$ Wilson Reference Ensemble ($\beta=5.6, \kappa=0.156$):**
  G. S. Bali *et al.* (SESAM/T$\chi$L Collaboration), Phys. Rev. D **62** (2000) 054503,
  [hep-lat/0003012](https://arxiv.org/abs/hep-lat/0003012).
* **Wilson Gradient Flow ($t_0$):** M. Lüscher, JHEP **08** (2010) 071,
  [arXiv:1006.4518](https://arxiv.org/abs/1006.4518).
* **BMW Gradient Flow Scale ($w_0$):** Sz. Borsányi *et al.*, JHEP **09** (2012) 010,
  [arXiv:1203.4469](https://arxiv.org/abs/1203.4469).
* **Sommer Scale ($r_0, r_1$) & Tree-Level Improvement:**
  R. Sommer, Nucl. Phys. B **411** (1994) 839, [hep-lat/9310022](https://arxiv.org/abs/hep-lat/9310022);
  R. Sommer, PoS **LATTICE2013** (2014) 015, [arXiv:1401.3270](https://arxiv.org/abs/1401.3270).
* **$N_f = 2$ Gradient-Flow Physical Scale:** M. Bruno and R. Sommer (ALPHA Collaboration),
  JHEP **04** (2013) 024, [arXiv:1301.4388](https://arxiv.org/abs/1301.4388).
* **Cayley–Hamilton $SU(3)$ Exponentiation:** C. Morningstar and M. J. Peardon,
  Phys. Rev. D **69** (2004) 054501, [hep-lat/0311018](https://arxiv.org/abs/hep-lat/0311018).
* **Gauge Field Compression Benchmarks:** LLNL ZFP (P. Lindstrom, IEEE TVCG 2014),
  plus literature surveyed in [`gauge-compression/REPORT.md`](gauge-compression/REPORT.md).
