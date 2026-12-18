/*
 * quda_path_a.cpp — Path A Baseline HMC for NVIDIA DGX Spark (GB10 sm_121)
 *
 * Physics Action (Path A — BMW / SLiNC-style O(a)-improved Wilson-Clover):
 *   1. Tree-level Symanzik (Luscher-Weisz) gauge action:
 *        S_g[U] = (beta/3) * sum_x [ c0 * sum_{mu<nu} Re Tr(1 - P_{mu,nu})
 *                                  + c1 * sum_{mu!=nu} Re Tr(1 - R_{mu,nu}) ]
 *      with default c0 = 5/3, c1 = -1/12 (c0 + 8*c1 = 1).
 *   2. N_stout-step 4D analytic stout smearing (default N_stout=2, rho=0.12)
 *      with exact Morningstar-Peardon reverse-mode force pullback (stout_smear.hpp).
 *   3. O(a)-improved Wilson-Clover fermions on smeared links U' = Stout^n(U):
 *        M(kappa, c_sw) = C(U') - kappa * D(U')
 *      Even-odd asymmetric preconditioned:
 *        det(M^dag M) = det(C_oo^2) * det(Mhat_ee^dag Mhat_ee)
 *      Exact 2-level twisted-mass Hasenbusch preconditioning (when hb_mu > 0):
 *        det(Q^2) = det(Q^2 + mu^2) * det(Q^2 / (Q^2 + mu^2)),  Q = gamma5 * Mhat_ee
 *        S_clov_det = -2 * TrLog(C_oo[U'])
 *        S_f1       = phi1^dag (Q^2 + mu^2)^{-1} phi1
 *        S_f2       = ||phi2||^2 + mu^2 * phi2^dag Q^{-2} phi2
 *   4. QUDA Adaptive Multigrid (QUDA_MULTIGRID=ON) preconditioned two-pass gamma5 GCR
 *      on the lightest fermion solve, with clean CG fallback for baseline comparison.
 *
 * Modes:
 *   --mode verify        : Exact 4^4 finite-difference force checks (Symanzik, stout,
 *                          1-level & 2-level Hasenbusch Clover) + O(h^2) dH scaling & reversibility
 *   --mode mg_bench      : Direct CG vs QUDA Multigrid GCR solver benchmark on target lattice
 *   --mode reversibility : Formal forward+backward HMC reversibility audit (CG or MG)
 *   --mode run           : Baseline Path A HMC smoke-test / production trajectory runner
 */

#include <quda.h>
#include <quda_internal.h>
#include <gauge_field.h>
#include <clover_field.h>
#include <color_spinor_field.h>
#include <dirac_quda.h>
#include <dslash_quda.h>
#include <blas_quda.h>
#include <gauge_path_quda.h>
#include <gauge_tools.h>
#include <gauge_update_quda.h>
#include <hmc_quda.h>
#include <hmc_integrator.h>
#include <invert_quda.h>
#include <momentum.h>
#include <random_quda.h>
#include <timer.h>
#include <util_quda.h>

#include "stout_smear.hpp"
#include "stout_smear_gpu.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

// QUDA file-scope resident fields (same extern linkage used by quda/lib/hmc.cpp)
extern quda::GaugeField *gaugePrecise;
extern quda::GaugeField *gaugeSloppy;
extern quda::GaugeField *gaugePrecondition;
extern quda::GaugeField *gaugeRefinement;
extern quda::GaugeField *extendedGaugeResident;
extern quda::GaugeField momResident;
extern quda::CloverField *cloverPrecise;

using namespace path_a;

static inline double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static inline void apply_gamma5(quda::ColorSpinorField &out, const quda::ColorSpinorField &in) {
  quda::vector_ref<quda::ColorSpinorField> vo(out);
  quda::vector_ref<const quda::ColorSpinorField> vi(in);
  quda::gamma5(vo, vi);
}

/* ==================== SYMANZIK GAUGE FORCE PATH TABLE ==================== */

struct SymanzikPaths {
  int num_paths = 0;
  int max_length = 6;
  std::vector<int> lengths;
  std::vector<double> coeffs;
  std::vector<int *> storage[4];
  int **dir_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
  std::vector<int **> input_v;

  void init(double c0, double c1) {
    clear();
    // 6 plaquette staples (length 3, coeff c0)
    // + 18 rectangle staples (length 5, coeff c1) if c1 != 0
    bool has_rect = (std::fabs(c1) > 1e-15);
    num_paths = has_rect ? 24 : 6;
    max_length = has_rect ? 6 : 4;
    lengths.resize(num_paths);
    coeffs.resize(num_paths);
    for (int p = 0; p < 6; p++) { lengths[p] = 3; coeffs[p] = c0; }
    if (has_rect) {
      for (int p = 6; p < 24; p++) { lengths[p] = 5; coeffs[p] = c1; }
    }
    input_v.resize(4);
    for (int dir = 0; dir < 4; dir++) {
      storage[dir].resize(num_paths);
      int opp_d = 7 - dir;
      int idx = 0;
      // Plaquette staples
      for (int i = 0; i < 4; i++) {
        if (i == dir) continue;
        int opp_i = 7 - i;
        storage[dir][idx++] = new int[3]{i, opp_d, opp_i};
        storage[dir][idx++] = new int[3]{opp_i, opp_d, i};
      }
      // 1x2 & 2x1 Rectangle staples (6 per transverse direction i != dir -> 18 total)
      if (has_rect) {
        for (int i = 0; i < 4; i++) {
          if (i == dir) continue;
          int opp_i = 7 - i;
          // Tall +i (1x2): +i, +i, -dir, -i, -i
          storage[dir][idx++] = new int[5]{i, i, opp_d, opp_i, opp_i};
          // Tall -i (1x2): -i, -i, -dir, +i, +i
          storage[dir][idx++] = new int[5]{opp_i, opp_i, opp_d, i, i};
          // Long ahead +i (2x1): +dir, +i, -dir, -dir, -i
          storage[dir][idx++] = new int[5]{dir, i, opp_d, opp_d, opp_i};
          // Long ahead -i (2x1): +dir, -i, -dir, -dir, +i
          storage[dir][idx++] = new int[5]{dir, opp_i, opp_d, opp_d, i};
          // Long behind +i (2x1): +i, -dir, -dir, -i, +dir
          storage[dir][idx++] = new int[5]{i, opp_d, opp_d, opp_i, dir};
          // Long behind -i (2x1): -i, -dir, -dir, +i, +dir
          storage[dir][idx++] = new int[5]{opp_i, opp_d, opp_d, i, dir};
        }
      }
      dir_ptrs[dir] = storage[dir].data();
      input_v[dir] = dir_ptrs[dir];
    }
  }

  void clear() {
    for (int d = 0; d < 4; d++) {
      for (int *p : storage[d]) delete[] p;
      storage[d].clear();
      dir_ptrs[d] = nullptr;
    }
    lengths.clear();
    coeffs.clear();
    input_v.clear();
    num_paths = 0;
  }
  ~SymanzikPaths() { clear(); }
};

/* ==================== RANDOM / HEATBATH GAUGE INITIALIZATION ==================== */

static Mat3 random_small_su3(std::mt19937_64 &rng, double amp) {
  std::normal_distribution<double> nd(0.0, amp);
  Mat3 H{};
  for (int i = 0; i < 3; i++) {
    H.e[i][i] = cd(nd(rng), 0.0);
    for (int j = i + 1; j < 3; j++) {
      cd z(nd(rng), nd(rng));
      H.e[i][j] = z;
      H.e[j][i] = std::conj(z);
    }
  }
  return m3_exp_iQ(m3_th(H));
}

static void init_gauge_field(std::vector<double> &U, const int X[4], const std::string &kind,
                             double amp, uint64_t seed) {
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  size_t n_links = 4 * V;
  U.resize(n_links * 18);
  std::mt19937_64 rng(seed);
  for (size_t idx = 0; idx < n_links; idx++) {
    Mat3 m = (kind == "cold") ? m3_eye() : random_small_su3(rng, amp);
    m3_store(U.data() + 18 * idx, m);
  }
}

static void apply_t_boundary_phase(std::vector<double> &U, const int X[4], bool anti_periodic) {
  if (!anti_periodic) return;
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  size_t Vh = V / 2;
  int t = X[3] - 1;
  #pragma omp parallel for collapse(2) schedule(static)
  for (int z = 0; z < X[2]; z++)
    for (int y = 0; y < X[1]; y++)
      for (int x = 0; x < X[0]; x++) {
        size_t off = qdp_idx(3, x, y, z, t, X, V, Vh);
        for (int k = 0; k < 18; k++) U[18 * off + k] = -U[18 * off + k];
      }
}

/* ==================== PATH A ENGINE ==================== */

struct PathAConfig {
  int X[4] = {4, 4, 4, 4};
  double beta = 3.50;         // Tree-level Symanzik beta (BMW/CLS scale ~0.10-0.11 fm)
  double c0 = 5.0 / 3.0;      // Tree-level Symanzik plaquette coeff
  double c1 = -1.0 / 12.0;    // Tree-level Symanzik rectangle coeff
  int n_stout = 2;            // Number of 4D analytic stout smearing steps
  double stout_rho = 0.12;    // 4D isotropic stout smearing weight
  double kappa = 0.1365;      // Hopping parameter (smeared Clover)
  double c_sw = 1.0;          // Clover coefficient (tree-level ~1.0 for 2-step stout)
  double hb_mu = 0.15;        // Hasenbusch twisted-mass shift mu (0 = 1-level Clover)
  bool anti_periodic = true;  // Fermion temporal BC

  // Integrator
  double tau = 1.0;
  int n_out = 6;
  int n_mid = 2;
  int n_in = 2;

  // Solver & Multigrid
  double tol = 1e-10;
  double force_tol = 1e-8;
  QudaPrecision sloppy_prec = QUDA_HALF_PRECISION;
  QudaReconstructType sloppy_recon = QUDA_RECONSTRUCT_12;
  double reliable_delta = 0.1;
  int pipeline = 1;
  int sloppy_accum = 1;
  int chrono_dim = 0;
  bool use_mg = false;
  int mg_block = 4;
  int mg_nvec = 24;
  int mg_levels = 2;
  int mg_refresh = 0;

  // Run control
  std::string mode = "verify";
  std::string init_kind = "warm";
  double init_amp = 0.25;
  std::string load_file = "";
  int n_trajs = 4;
  uint64_t seed = 20261217ULL;
};

struct TimingStats {
  double t_gauge = 0.0;
  double t_stout_fwd = 0.0;
  double t_stout_bwd = 0.0;
  double t_clover_refresh = 0.0;
  double t_mg_setup = 0.0;
  double t_mg_update = 0.0;
  double t_heavy_solve = 0.0;
  double t_light_solve = 0.0;
  double t_ferm_force = 0.0;
  long long iters_heavy = 0;
  long long iters_light = 0;
  int solves_heavy = 0;
  int solves_light = 0;
  void reset() { *this = TimingStats{}; }
};

class PathAEngine {
public:
  PathAConfig cfg;
  size_t V = 0, Vh = 0;
  QudaGaugeParam gp;
  QudaInvertParam ip_clov;   // Standard Wilson-Clover (light / 1-level)
  QudaInvertParam ip_hb;     // Hasenbusch twisted Clover (heavy shifted)
  QudaInvertParam mg_ip;
  QudaMultigridParam mg_param;
  void *mg_prec = nullptr;

  SymanzikPaths sym_paths;

  // Thin gauge field (strictly periodic) on GPU + GPU stout/pullback workspace (zero host bounce!)
  std::unique_ptr<quda::GaugeField> d_U_thin;
  std::unique_ptr<quda::GaugeField> d_U_thin_tmp;
  std::unique_ptr<quda::GaugeField> d_U_thin_saved;
  std::unique_ptr<quda::GaugeField> d_mom_smear;
  std::unique_ptr<quda::GaugeField> d_force_host_mirror;

  // GPU MILC-ordered buffers (QUDA_CUDA_FIELD_LOCATION, QUDA_MILC_GAUGE_ORDER) for pure-GPU stout/Symanzik
  std::vector<std::unique_ptr<quda::GaugeField>> d_stout_milc; // [0]=thin U, [n_stout]=smeared U' (periodic)
  std::unique_ptr<quda::GaugeField> d_smear_bc_milc;           // smeared U' with optional antiperiodic t-BC
  std::unique_ptr<quda::GaugeField> d_mom_smear_milc;          // RECONSTRUCT_10 smeared momentum on GPU
  std::unique_ptr<quda::GaugeField> d_force_thin_milc;         // 18-real thin force on GPU
  double *d_stout_sigma_a = nullptr;
  double *d_stout_sigma_b = nullptr;
  double *d_stout_W = nullptr;

  int thin_ver = 0;
  int smeared_ver = -1;
  bool clover_loaded = false;
  TimingStats stats;

  // Cached pseudofermions for reversibility tests
  std::unique_ptr<quda::ColorSpinorField> saved_phi1;
  std::unique_ptr<quda::ColorSpinorField> saved_phi2;

  explicit PathAEngine(const PathAConfig &c) : cfg(c) {
    V = (size_t)cfg.X[0] * cfg.X[1] * cfg.X[2] * cfg.X[3];
    Vh = V / 2;
    sym_paths.init(cfg.c0, cfg.c1);
    setup_params();
  }

  ~PathAEngine() {
    if (mg_prec) {
      destroyMultigridQuda(mg_prec);
      mg_prec = nullptr;
    }
    saved_phi1.reset();
    saved_phi2.reset();
    if (d_stout_sigma_a) { cudaFree(d_stout_sigma_a); d_stout_sigma_a = nullptr; }
    if (d_stout_sigma_b) { cudaFree(d_stout_sigma_b); d_stout_sigma_b = nullptr; }
    if (d_stout_W)       { cudaFree(d_stout_W);       d_stout_W = nullptr; }
    d_stout_milc.clear();
    d_smear_bc_milc.reset();
    d_mom_smear_milc.reset();
    d_force_thin_milc.reset();
    d_U_thin.reset();
    d_U_thin_tmp.reset();
    d_U_thin_saved.reset();
    d_mom_smear.reset();
    d_force_host_mirror.reset();
    if (clover_loaded) freeCloverQuda();
    freeGaugeQuda();
  }

  void setup_params() {
    // QUDA Multigrid coarse operator construction (calculateY) requires FP32 fine gauge/clover sloppy precision
    QudaPrecision sloppy_eff = (cfg.use_mg && cfg.sloppy_prec < QUDA_SINGLE_PRECISION)
                                 ? QUDA_SINGLE_PRECISION
                                 : cfg.sloppy_prec;

    gp = newQudaGaugeParam();
    for (int d = 0; d < 4; d++) gp.X[d] = cfg.X[d];
    gp.anisotropy = 1.0;
    gp.type = QUDA_WILSON_LINKS;
    gp.gauge_order = QUDA_QDP_GAUGE_ORDER;
    // Matches the -1 phase applied to U_smear_bc_host at t = Lt-1 so RECONSTRUCT_12/8 unpack row 3 with det = -1!
    gp.t_boundary = cfg.anti_periodic ? QUDA_ANTI_PERIODIC_T : QUDA_PERIODIC_T;
    gp.cpu_prec = QUDA_DOUBLE_PRECISION;
    gp.cuda_prec = QUDA_DOUBLE_PRECISION;
    gp.reconstruct = QUDA_RECONSTRUCT_NO;
    gp.cuda_prec_sloppy = sloppy_eff;
    gp.reconstruct_sloppy = cfg.sloppy_recon;
    gp.cuda_prec_precondition = cfg.sloppy_prec;
    gp.reconstruct_precondition = cfg.sloppy_recon;
    gp.cuda_prec_refinement_sloppy = sloppy_eff;
    gp.reconstruct_refinement_sloppy = cfg.sloppy_recon;
    gp.cuda_prec_eigensolver = sloppy_eff;
    gp.reconstruct_eigensolver = cfg.sloppy_recon;
    gp.gauge_fix = QUDA_GAUGE_FIXED_NO;
    gp.ga_pad = 0;
    gp.mom_ga_pad = 0;
    gp.use_resident_gauge = 0;
    gp.make_resident_gauge = 1;
    gp.return_result_gauge = 0;
    gp.use_resident_mom = 1;
    gp.make_resident_mom = 1;
    gp.return_result_mom = 0;

    ip_clov = newQudaInvertParam();
    ip_clov.dslash_type = QUDA_CLOVER_WILSON_DSLASH;
    ip_clov.kappa = cfg.kappa;
    ip_clov.mass = 0.5 / cfg.kappa - 4.0;
    ip_clov.clover_csw = cfg.c_sw;
    ip_clov.clover_coeff = cfg.c_sw * cfg.kappa;
    ip_clov.clover_order = QUDA_PACKED_CLOVER_ORDER;
    ip_clov.clover_cpu_prec = QUDA_DOUBLE_PRECISION;
    ip_clov.clover_cuda_prec = QUDA_DOUBLE_PRECISION;
    ip_clov.clover_cuda_prec_sloppy = sloppy_eff;
    ip_clov.clover_cuda_prec_precondition = cfg.sloppy_prec;
    ip_clov.clover_cuda_prec_refinement_sloppy = sloppy_eff;
    ip_clov.clover_cuda_prec_eigensolver = sloppy_eff;
    ip_clov.compute_clover = 1;
    ip_clov.compute_clover_inverse = 1;
    ip_clov.compute_clover_trlog = 1;
    ip_clov.return_clover = 0;
    ip_clov.return_clover_inverse = 0;

    ip_clov.inv_type = QUDA_CG_INVERTER;
    ip_clov.gcrNkrylov = 12;
    ip_clov.precondition_cycle = 1;
    ip_clov.tol_precondition = 1e-1;
    ip_clov.maxiter_precondition = 1;
    ip_clov.schwarz_type = QUDA_INVALID_SCHWARZ;
    ip_clov.omega = 1.0;
    ip_clov.solution_type = QUDA_MATPCDAG_MATPC_SOLUTION;
    ip_clov.solve_type = QUDA_NORMOP_PC_SOLVE;
    ip_clov.matpc_type = QUDA_MATPC_EVEN_EVEN_ASYMMETRIC;
    ip_clov.dagger = QUDA_DAG_NO;
    ip_clov.mass_normalization = QUDA_KAPPA_NORMALIZATION;
    ip_clov.solver_normalization = QUDA_DEFAULT_NORMALIZATION;
    ip_clov.preserve_source = QUDA_PRESERVE_SOURCE_YES;
    ip_clov.tol = cfg.tol;
    ip_clov.tol_restart = 1e-3;
    ip_clov.maxiter = 8000;
    ip_clov.reliable_delta = cfg.reliable_delta;
    ip_clov.use_alternative_reliable = 1;
    ip_clov.use_sloppy_partial_accumulator = cfg.sloppy_accum;
    ip_clov.pipeline = cfg.pipeline;
    ip_clov.cpu_prec = QUDA_DOUBLE_PRECISION;
    ip_clov.cuda_prec = QUDA_DOUBLE_PRECISION;
    ip_clov.cuda_prec_sloppy = sloppy_eff;
    ip_clov.cuda_prec_precondition = cfg.sloppy_prec;
    ip_clov.cuda_prec_refinement_sloppy = sloppy_eff;
    ip_clov.cuda_prec_eigensolver = sloppy_eff;
    ip_clov.input_location = QUDA_CUDA_FIELD_LOCATION;
    ip_clov.output_location = QUDA_CUDA_FIELD_LOCATION;
    ip_clov.gamma_basis = QUDA_UKQCD_GAMMA_BASIS;
    ip_clov.dirac_order = QUDA_DIRAC_ORDER;
    ip_clov.verbosity = QUDA_SILENT;
    ip_clov.preconditioner = nullptr;

    ip_hb = ip_clov;
    ip_hb.dslash_type = QUDA_CLOVER_HASENBUSCH_TWIST_DSLASH;
    ip_hb.mu = cfg.hb_mu;
    ip_hb.twist_flavor = QUDA_TWIST_SINGLET;
  }

  void make_qdp_ptrs(std::vector<double> &buf, void *ptrs[4]) {
    for (int d = 0; d < 4; d++) ptrs[d] = buf.data() + (size_t)d * V * 18;
  }

  void copy_host_to_device_gauge(const std::vector<double> &hbuf, quda::GaugeField &dfield) {
    void *ptrs[4];
    make_qdp_ptrs(const_cast<std::vector<double> &>(hbuf), ptrs);
    quda::GaugeFieldParam cpuParam(gp, ptrs, dfield.LinkType());
    cpuParam.t_boundary = dfield.TBoundary();
    cpuParam.location = QUDA_CPU_FIELD_LOCATION;
    cpuParam.order = QUDA_QDP_GAUGE_ORDER;
    cpuParam.reconstruct = QUDA_RECONSTRUCT_NO;
    cpuParam.setPrecision(QUDA_DOUBLE_PRECISION, false);
    quda::GaugeField cpuG(cpuParam);
    dfield.copy(cpuG);
  }

  void copy_device_to_host_gauge(const quda::GaugeField &dfield, std::vector<double> &hbuf) {
    hbuf.resize(4 * V * 18);
    void *ptrs[4];
    make_qdp_ptrs(hbuf, ptrs);
    quda::GaugeFieldParam cpuParam(gp, ptrs, dfield.LinkType());
    cpuParam.t_boundary = dfield.TBoundary();
    cpuParam.location = QUDA_CPU_FIELD_LOCATION;
    cpuParam.order = QUDA_QDP_GAUGE_ORDER;
    cpuParam.reconstruct = QUDA_RECONSTRUCT_NO;
    cpuParam.setPrecision(QUDA_DOUBLE_PRECISION, false);
    quda::GaugeField cpuG(cpuParam);
    cpuG.copy(dfield);
  }

  /* Copy a device momentum field (QUDA_ASQTAD_MOM_LINKS, RECONSTRUCT_10) to host 18-real 3x3 QDP */
  void copy_device_to_host_mom(const quda::GaugeField &dmom, std::vector<double> &hbuf18) {
    std::vector<double> m10(4 * V * 10);
    void *ptrs[4];
    for (int d = 0; d < 4; d++) ptrs[d] = m10.data() + (size_t)d * V * 10;
    quda::GaugeFieldParam cpuParam(gp, ptrs, QUDA_ASQTAD_MOM_LINKS);
    cpuParam.location = QUDA_CPU_FIELD_LOCATION;
    cpuParam.order = QUDA_QDP_GAUGE_ORDER;
    cpuParam.reconstruct = QUDA_RECONSTRUCT_10;
    cpuParam.anisotropy = 1.0;
    cpuParam.setPrecision(QUDA_DOUBLE_PRECISION, false);
    quda::GaugeField cpuM(cpuParam);
    cpuM.copy(dmom);

    hbuf18.resize(4 * V * 18);
    #pragma omp parallel for schedule(static)
    for (size_t l = 0; l < 4 * V; l++) {
      const double *m = m10.data() + 10 * l;
      double *o = hbuf18.data() + 18 * l;
      o[0]  = 0.0;   o[1]  = m[6];
      o[2]  = m[0];  o[3]  = m[1];
      o[4]  = m[2];  o[5]  = m[3];
      o[6]  = -m[0]; o[7]  = m[1];
      o[8]  = 0.0;   o[9]  = m[7];
      o[10] = m[4];  o[11] = m[5];
      o[12] = -m[2]; o[13] = m[3];
      o[14] = -m[4]; o[15] = m[5];
      o[16] = 0.0;   o[17] = m[8];
    }
  }

  void init_fields(const std::vector<double> &U_init) {
    // 1. Bootstrap QUDA resident gauge & clover hierarchy on GPU
    std::vector<double> U_boot = U_init;
    apply_t_boundary_phase(U_boot, cfg.X, cfg.anti_periodic);
    void *boot_ptrs[4];
    make_qdp_ptrs(U_boot, boot_ptrs);
    loadGaugeQuda(boot_ptrs, &gp);
    loadCloverQuda(nullptr, nullptr, &ip_clov);
    clover_loaded = true;

    // 2. Allocate device thin-gauge field (strictly periodic!), temp/backup buffers, and smeared-momentum scratch
    quda::GaugeFieldParam gParam(*gaugePrecise);
    gParam.t_boundary = QUDA_PERIODIC_T;
    gParam.create = QUDA_ZERO_FIELD_CREATE;
    d_U_thin = std::make_unique<quda::GaugeField>(gParam);
    d_U_thin_tmp = std::make_unique<quda::GaugeField>(gParam);
    d_U_thin_saved = std::make_unique<quda::GaugeField>(gParam);
    copy_host_to_device_gauge(U_init, *d_U_thin);
    d_U_thin_saved->copy(*d_U_thin);

    quda::GaugeFieldParam mParam(gp, nullptr, QUDA_ASQTAD_MOM_LINKS);
    mParam.location = QUDA_CUDA_FIELD_LOCATION;
    mParam.create = QUDA_ZERO_FIELD_CREATE;
    mParam.reconstruct = QUDA_RECONSTRUCT_10;
    mParam.anisotropy = 1.0;
    mParam.setPrecision(QUDA_DOUBLE_PRECISION, true);
    d_mom_smear = std::make_unique<quda::GaugeField>(mParam);
    if (momResident.empty()) {
      momResident = quda::GaugeField(mParam);
    }

    quda::GaugeFieldParam fParam(*gaugePrecise);
    fParam.link_type = QUDA_GENERAL_LINKS;
    fParam.reconstruct = QUDA_RECONSTRUCT_NO;
    fParam.create = QUDA_ZERO_FIELD_CREATE;
    d_force_host_mirror = std::make_unique<quda::GaugeField>(fParam);

    // 3. Allocate pure-GPU MILC-ordered stout/Symanzik/pullback workspace (zero host bounce during HMC!)
    quda::GaugeFieldParam milcG(gp, nullptr, QUDA_WILSON_LINKS);
    milcG.location = QUDA_CUDA_FIELD_LOCATION;
    milcG.order = QUDA_MILC_GAUGE_ORDER;
    milcG.reconstruct = QUDA_RECONSTRUCT_NO;
    milcG.t_boundary = QUDA_PERIODIC_T;
    milcG.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    milcG.create = QUDA_ZERO_FIELD_CREATE;
    milcG.setPrecision(QUDA_DOUBLE_PRECISION, false);
    d_stout_milc.clear();
    for (int k = 0; k <= cfg.n_stout; k++) {
      d_stout_milc.push_back(std::make_unique<quda::GaugeField>(milcG));
    }

    quda::GaugeFieldParam milcBC(milcG);
    milcBC.t_boundary = gaugePrecise->TBoundary();
    d_smear_bc_milc = std::make_unique<quda::GaugeField>(milcBC);

    quda::GaugeFieldParam milcM(gp, nullptr, QUDA_ASQTAD_MOM_LINKS);
    milcM.location = QUDA_CUDA_FIELD_LOCATION;
    milcM.order = QUDA_MILC_GAUGE_ORDER;
    milcM.reconstruct = QUDA_RECONSTRUCT_10;
    milcM.anisotropy = 1.0;
    milcM.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    milcM.create = QUDA_ZERO_FIELD_CREATE;
    milcM.setPrecision(QUDA_DOUBLE_PRECISION, false);
    d_mom_smear_milc = std::make_unique<quda::GaugeField>(milcM);

    quda::GaugeFieldParam milcF(milcG);
    milcF.link_type = QUDA_GENERAL_LINKS;
    milcF.t_boundary = gaugePrecise->TBoundary();
    d_force_thin_milc = std::make_unique<quda::GaugeField>(milcF);

    if (cfg.n_stout > 0) {
      size_t bytes = 4 * V * 18 * sizeof(double);
      cudaMalloc(&d_stout_sigma_a, bytes);
      cudaMalloc(&d_stout_sigma_b, bytes);
      cudaMalloc(&d_stout_W, bytes);
    }

    // 4. Perform initial GPU stout smear + load into gaugePrecise & cloverPrecise
    thin_ver = 1;
    smeared_ver = 0;
    sync_smeared_and_clover();
  }

  void setup_multigrid() {
    if (!cfg.use_mg) return;
    double t0 = now_sec();
    QudaPrecision mg_sloppy = (cfg.sloppy_prec < QUDA_SINGLE_PRECISION) ? QUDA_SINGLE_PRECISION : cfg.sloppy_prec;
    QudaPrecision mg_pre = cfg.sloppy_prec;
    QudaPrecision null_p = (cfg.sloppy_prec == QUDA_DOUBLE_PRECISION) ? QUDA_SINGLE_PRECISION : cfg.sloppy_prec;
    mg_ip = ip_clov;
    mg_ip.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    mg_ip.solve_type = QUDA_DIRECT_SOLVE;
    mg_ip.solution_type = QUDA_MAT_SOLUTION;
    // QUDA coarse_op requires symmetric EO (QUDA_MATPC_EVEN_EVEN); full-volume Schur solve matches asymmetric Mhat_ee exactly!
    mg_ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
    mg_ip.cuda_prec = QUDA_DOUBLE_PRECISION;
    mg_ip.cuda_prec_sloppy = mg_sloppy;
    mg_ip.cuda_prec_precondition = mg_pre;
    mg_ip.cuda_prec_eigensolver = mg_sloppy;
    mg_ip.clover_cuda_prec = QUDA_DOUBLE_PRECISION;
    mg_ip.clover_cuda_prec_sloppy = mg_sloppy;
    mg_ip.clover_cuda_prec_precondition = mg_pre;

    mg_param = newQudaMultigridParam();
    mg_param.invert_param = &mg_ip;
    mg_param.n_level = cfg.mg_levels;

    for (int i = 0; i < QUDA_MAX_MG_LEVEL; i++) {
      for (int d = 0; d < 4; d++) mg_param.geo_block_size[i][d] = cfg.mg_block;
      mg_param.n_vec[i] = (i == 0) ? cfg.mg_nvec : 32;
      mg_param.spin_block_size[i] = (i == 0) ? 2 : 1;
      mg_param.nu_pre[i] = 0;
      mg_param.nu_post[i] = 8;
      mg_param.smoother[i] = (i < cfg.mg_levels - 1) ? QUDA_MR_INVERTER : QUDA_GCR_INVERTER;
      mg_param.smoother_tol[i] = 0.25;
      mg_param.smoother_solve_type[i] = QUDA_DIRECT_PC_SOLVE;
      mg_param.setup_inv_type[i] = QUDA_BICGSTAB_INVERTER;
      mg_param.setup_tol[i] = 5e-6;
      mg_param.setup_maxiter[i] = 500;
      mg_param.num_setup_iter[i] = 1;
      mg_param.n_block_ortho[i] = 1;
      mg_param.precision_null[i] = null_p;
      mg_param.coarse_solver[i] = QUDA_GCR_INVERTER;
      mg_param.coarse_solver_tol[i] = 0.25;
      mg_param.coarse_solver_maxiter[i] = (i == cfg.mg_levels - 1) ? 64 : 16;
      mg_param.coarse_grid_solution_type[i] = QUDA_MATPC_SOLUTION;
      mg_param.location[i] = QUDA_CUDA_FIELD_LOCATION;
      mg_param.setup_location[i] = QUDA_CUDA_FIELD_LOCATION;
      mg_param.cycle_type[i] = QUDA_MG_CYCLE_RECURSIVE;
      mg_param.verbosity[i] = QUDA_SILENT;
      mg_param.transfer_type[i] = QUDA_TRANSFER_AGGREGATE;
      mg_param.n_vec_batch[i] = 1;
      mg_param.omega[i] = 0.85;
      mg_param.setup_ca_basis[i] = QUDA_POWER_BASIS;
      mg_param.setup_ca_basis_size[i] = 4;
      mg_param.setup_ca_lambda_min[i] = 0.0;
      mg_param.setup_ca_lambda_max[i] = -1.0;
      mg_param.coarse_solver_ca_basis[i] = QUDA_POWER_BASIS;
      mg_param.coarse_solver_ca_basis_size[i] = 4;
      mg_param.coarse_solver_ca_lambda_min[i] = 0.0;
      mg_param.coarse_solver_ca_lambda_max[i] = -1.0;
      mg_param.smoother_halo_precision[i] = QUDA_INVALID_PRECISION;
      mg_param.setup_maxiter_refresh[i] = 0;
    }
    if (cfg.mg_levels == 3) {
      for (int d = 0; d < 4; d++) mg_param.geo_block_size[1][d] = 2;
    }
    mg_param.compute_null_vector = QUDA_COMPUTE_NULL_VECTOR_YES;
    mg_param.generate_all_levels = QUDA_BOOLEAN_TRUE;
    mg_param.run_verify = QUDA_BOOLEAN_FALSE;

    mg_prec = newMultigridQuda(&mg_param);
    stats.t_mg_setup += now_sec() - t0;
    printf("MG_SETUP levels=%d block=%d nvec=%d sec=%.2f\n",
           cfg.mg_levels, cfg.mg_block, cfg.mg_nvec, now_sec() - t0);
  }

  /* Synchronize smeared gauge + resident Clover (+ thin MG update) from current d_U_thin — 100% ON GPU! */
  void sync_smeared_and_clover(bool full_mg_refresh = false) {
    if (smeared_ver == thin_ver) return;

    double t0 = now_sec();
    d_stout_milc[0]->copy(*d_U_thin);
    for (int k = 0; k < cfg.n_stout; k++) {
      path_a_gpu::stout_smear_step(d_stout_milc[k]->data<const double *>(),
                                   d_stout_milc[k + 1]->data<double *>(),
                                   cfg.X, cfg.stout_rho);
    }
    path_a_gpu::apply_t_boundary_phase(d_stout_milc[cfg.n_stout]->data<const double *>(),
                                       d_smear_bc_milc->data<double *>(),
                                       cfg.X, cfg.anti_periodic);
    cudaDeviceSynchronize();
    stats.t_stout_fwd += now_sec() - t0;

    double t1 = now_sec();
    // In-place GPU-to-GPU copy into gaugePrecise (MANDATORY so MG hierarchy pointers never dangle!)
    gaugePrecise->copy(*d_smear_bc_milc);
    quda::hmcRefreshResidentGaugeState(ip_clov);
    stats.t_clover_refresh += now_sec() - t1;

    if (mg_prec) {
      double t2 = now_sec();
      mg_param.thin_update_only = full_mg_refresh ? QUDA_BOOLEAN_FALSE : QUDA_BOOLEAN_TRUE;
      updateMultigridQuda(mg_prec, &mg_param);
      stats.t_mg_update += now_sec() - t2;
    }

    smeared_ver = thin_ver;
  }

  /* Exact Symanzik gauge action on current d_U_thin — 100% ON GPU! */
  double compute_symanzik_action(double *plaq_out = nullptr, double *rect_out = nullptr) {
    d_stout_milc[0]->copy(*d_U_thin);
    return path_a_gpu::symanzik_gauge_action(d_stout_milc[0]->data<const double *>(),
                                             cfg.X, cfg.beta, cfg.c0, cfg.c1, plaq_out, rect_out);
  }

  /* Odd-site Clover log-determinant contribution: S_clov_det = -2 * TrLog(C_oo[U']) */
  double compute_clover_det_action() {
    sync_smeared_and_clover();
    return -2.0 * cloverPrecise->TrLog()[QUDA_ODD_PARITY];
  }

  /* Symanzik pure-gauge kick on thin links (GPU) */
  void symanzik_gauge_kick(double dt) {
    double t0 = now_sec();
    double eb3 = dt * cfg.beta / 3.0;
    quda::gaugeForce(momResident, *d_U_thin, eb3,
                     sym_paths.input_v, sym_paths.lengths, sym_paths.coeffs,
                     sym_paths.num_paths, sym_paths.max_length);
    stats.t_gauge += now_sec() - t0;
  }

  /* Thin-link drift: U_thin <- exp(dt * momResident) * U_thin (GPU) */
  void thin_gauge_drift(double dt) {
    double t0 = now_sec();
    quda::updateGaugeField(*d_U_thin_tmp, dt, *d_U_thin, momResident, false, true);
    d_U_thin->copy(*d_U_thin_tmp);
    thin_ver++;
    stats.t_gauge += now_sec() - t0;
  }

  /* Negate resident momentum field bit-exactly on GPU (for reversibility tests) */
  void negate_mom_resident() {
    d_mom_smear_milc->copy(momResident);
    path_a_gpu::negate_mom10(d_mom_smear_milc->data<double *>(), 4 * V);
    momResident.copy(*d_mom_smear_milc);
  }

  /* Apply even-odd preconditioned Dirac operator M or M^dag on smeared gauge */
  quda::ColorSpinorField apply_dirac_pc(const QudaInvertParam &ip_tmpl,
                                        const quda::ColorSpinorField &in, bool dagger) {
    QudaInvertParam ip = ip_tmpl;
    quda::DiracParam dp;
    quda::setDiracParam(dp, &ip, true);
    quda::Dirac *d = quda::Dirac::create(dp);
    quda::ColorSpinorParam csParam(in);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    quda::ColorSpinorField out(csParam);
    if (dagger) d->Mdag(out, in);
    else d->M(out, in);
    delete d;
    return out;
  }

  /* Solve (M^dag M) x = rhs via CG (for heavy Hasenbusch or CG baseline) */
  quda::ColorSpinorField solve_normal_cg(const QudaInvertParam &ip_tmpl,
                                         const quda::ColorSpinorField &rhs,
                                         double tol_use, int chrono_idx, bool is_heavy) {
    double t0 = now_sec();
    QudaInvertParam ip = ip_tmpl;
    ip.inv_type = QUDA_CG_INVERTER;
    ip.preconditioner = nullptr;
    ip.inv_type_precondition = QUDA_INVALID_INVERTER;
    ip.solve_type = QUDA_NORMOP_PC_SOLVE;
    ip.solution_type = QUDA_MATPCDAG_MATPC_SOLUTION;
    ip.tol = tol_use;
    if (cfg.chrono_dim > 0 && chrono_idx >= 0) {
      ip.chrono_make_resident = 1;
      ip.chrono_use_resident = 1;
      ip.chrono_max_dim = cfg.chrono_dim;
      ip.chrono_index = chrono_idx;
      ip.chrono_replace_last = 0;
      ip.chrono_precision = QUDA_DOUBLE_PRECISION;
      ip.use_init_guess = QUDA_USE_INIT_GUESS_YES;
    } else {
      ip.chrono_make_resident = 0;
      ip.chrono_use_resident = 0;
      ip.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    }

    quda::Dirac *d = nullptr, *dS = nullptr, *dP = nullptr, *dE = nullptr;
    quda::createDiracWithEig(d, dS, dP, dE, ip, true, false);
    quda::ColorSpinorParam csParam(rhs);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    std::vector<quda::ColorSpinorField> x(1, csParam);
    std::vector<quda::ColorSpinorField> b(1, quda::ColorSpinorField(rhs));
    quda::solve(x, b, *d, *dS, *dP, *dE, ip);
    delete d;
    delete dS;
    if (dP != dS) delete dP;
    if (dE != dP) delete dE;

    double dt = now_sec() - t0;
    if (is_heavy) { stats.t_heavy_solve += dt; stats.iters_heavy += ip.iter; stats.solves_heavy++; }
    else          { stats.t_light_solve += dt; stats.iters_light += ip.iter; stats.solves_light++; }
    return std::move(x[0]);
  }

  /*
   * Solve (Mhat_ee^dag Mhat_ee) x_e = rhs_e via two-pass gamma5 MG-preconditioned GCR
   * using the exact Schur-complement identity on the full Dirac operator M = C - kappa D:
   *   M * (y_e, y_o)^T = (b_e, 0)^T  <=>  (C_ee - kappa^2 D_eo C_oo^{-1} D_oe) y_e = b_e  (exact Mhat_ee^asym!)
   *   Pass 1: M y_full = (gamma5 * rhs_e, 0)  =>  y_e = Mhat_ee^{-1} gamma5 rhs_e
   *   Pass 2: M x_full = (gamma5 * y_e,   0)  =>  x_e = (Mhat_ee^dag Mhat_ee)^{-1} rhs_e
   */
  quda::ColorSpinorField solve_normal_mg(const quda::ColorSpinorField &rhs, double tol_use) {
    double t0 = now_sec();
    QudaInvertParam ip = ip_clov;
    ip.inv_type = QUDA_GCR_INVERTER;
    ip.preconditioner = mg_prec;
    ip.inv_type_precondition = QUDA_MG_INVERTER;
    ip.solve_type = QUDA_DIRECT_SOLVE;
    ip.solution_type = QUDA_MAT_SOLUTION;
    ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
    ip.gcrNkrylov = 12;
    ip.maxiter = 500;
    // Tighten each single-pass tolerance slightly so 2-pass normal residual easily beats tol_use
    ip.tol = std::min(tol_use * 0.1, 1e-9);
    ip.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    ip.chrono_make_resident = 0;
    ip.chrono_use_resident = 0;

    quda::Dirac *d = nullptr, *dS = nullptr, *dP = nullptr, *dE = nullptr;
    quda::createDiracWithEig(d, dS, dP, dE, ip, false, false);

    quda::ColorSpinorParam parityParam(rhs);
    parityParam.create = QUDA_ZERO_FIELD_CREATE;
    quda::ColorSpinorParam fullParam(nullptr, ip, gaugePrecise->X(), false, QUDA_CUDA_FIELD_LOCATION);
    fullParam.create = QUDA_ZERO_FIELD_CREATE;
    fullParam.setPrecision(QUDA_DOUBLE_PRECISION);
    fullParam.fieldOrder = QUDA_NATIVE_FIELD_ORDER;
    fullParam.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;

    // Pass 1: M * y_full = (gamma5 * rhs, 0)
    quda::ColorSpinorField g5_rhs(parityParam);
    apply_gamma5(g5_rhs, rhs);
    std::vector<quda::ColorSpinorField> b1(1, fullParam);
    b1[0][QUDA_EVEN_PARITY] = g5_rhs;
    std::vector<quda::ColorSpinorField> y(1, fullParam);
    quda::solve(y, b1, *d, *dS, *dP, *dE, ip);
    long long it1 = ip.iter;

    // Pass 2: M * x_full = (gamma5 * y_even, 0)
    quda::ColorSpinorField g5_y(parityParam);
    apply_gamma5(g5_y, y[0][QUDA_EVEN_PARITY]);
    std::vector<quda::ColorSpinorField> b2(1, fullParam);
    b2[0][QUDA_EVEN_PARITY] = g5_y;
    std::vector<quda::ColorSpinorField> x(1, fullParam);
    quda::solve(x, b2, *d, *dS, *dP, *dE, ip);
    long long it2 = ip.iter;

    quda::ColorSpinorField x_even(parityParam);
    x_even = x[0][QUDA_EVEN_PARITY];

    delete d;
    delete dS;
    if (dP != dS) delete dP;
    if (dE != dP) delete dE;

    stats.t_light_solve += now_sec() - t0;
    stats.iters_light += (it1 + it2);
    stats.solves_light++;
    return x_even;
  }

  quda::ColorSpinorField solve_light(const quda::ColorSpinorField &rhs, double tol_use, int chrono_idx) {
    if (mg_prec) return solve_normal_mg(rhs, tol_use);
    return solve_normal_cg(ip_clov, rhs, tol_use, chrono_idx, false);
  }

  /*
   * Compute exact Wilson-Clover fermion force on smeared links U', pull back through
   * N_stout 4D stout layers onto thin links U_thin, and update momResident += dt_eff * F_thin!
   *
   * - If include_trlog is true, includes force from S_clov_det = -2 TrLog(C_oo[U'])
   *   with weight dt_trlog (which may differ from dt_ferm, e.g. dt_ferm = mu^2 * dt!).
   * - If x_even != nullptr, includes force from S_pf = phi^dag (Q^2 + mu^2)^{-1} phi
   *   with weight dt_ferm: dS_pf = -2 Re[ (Mhat_ee x)^dag (dMhat_ee) x ].
   *   (Works identically for both mu = 0 and mu > 0 because d(mu^2) = 0!)
   */
  void add_stout_clover_force(const quda::ColorSpinorField *x_even, double dt_ferm,
                              bool include_trlog, double dt_trlog) {
    sync_smeared_and_clover();
    double t0 = now_sec();

    // 1. Assemble smeared-link momentum force into d_mom_smear (zeroed!)
    d_mom_smear->zero();

    quda::GaugeFieldParam fParam(*d_mom_smear);
    fParam.link_type = QUDA_GENERAL_LINKS;
    fParam.reconstruct = QUDA_RECONSTRUCT_NO;
    fParam.create = QUDA_ZERO_FIELD_CREATE;
    fParam.setPrecision(QUDA_DOUBLE_PRECISION, true);
    quda::GaugeField force_smear(fParam);

    quda::GaugeFieldParam oParam(force_smear);
    oParam.geometry = QUDA_TENSOR_GEOMETRY;
    oParam.create = QUDA_ZERO_FIELD_CREATE;
    quda::GaugeField oprod(oParam);

    // Note: TrLog kernel ASSIGNS its parity plane, so always call it BEFORE sigma oprod!
    if (include_trlog && std::fabs(dt_trlog) > 0.0) {
      quda::computeCloverSigmaTrace(oprod, *cloverPrecise, 4.0 * dt_trlog, QUDA_ODD_PARITY);
    }

    if (x_even != nullptr && std::fabs(dt_ferm) > 0.0) {
      double kap = cfg.kappa;
      double kap2 = kap * kap;
      QudaInvertParam fip = ip_clov;
      quda::DiracParam dp;
      quda::setDiracParam(dp, &fip, true);
      quda::Dirac *dirac = quda::Dirac::create(dp);

      quda::ColorSpinorParam fullParam(*x_even);
      fullParam.siteSubset = QUDA_FULL_SITE_SUBSET;
      fullParam.x[0] *= 2;
      fullParam.create = QUDA_NULL_FIELD_CREATE;
      quda::ColorSpinorField psi_full(fullParam);
      quda::ColorSpinorField chi_full(fullParam);

      quda::ColorSpinorParam parityParam(*x_even);
      parityParam.create = QUDA_ZERO_FIELD_CREATE;
      quda::ColorSpinorField y_even(parityParam);
      quda::ColorSpinorField psi_odd(parityParam);
      quda::ColorSpinorField chi_odd(parityParam);

      dirac->M(y_even, *x_even);
      dirac->Dslash(psi_odd, *x_even, QUDA_ODD_PARITY);
      dirac->Dagger(QUDA_DAG_YES);
      dirac->Dslash(chi_odd, y_even, QUDA_ODD_PARITY);
      dirac->Dagger(QUDA_DAG_NO);

      psi_full[QUDA_EVEN_PARITY] = *x_even;
      psi_full[QUDA_ODD_PARITY] = psi_odd;
      chi_full[QUDA_EVEN_PARITY] = y_even;
      chi_full[QUDA_ODD_PARITY] = chi_odd;

      // Hopping force: coeff = 2 * kappa^2 * dt_ferm
      quda::computeCloverOprod(force_smear, *gaugePrecise, {chi_full}, {psi_full}, {2.0 * kap2 * dt_ferm});
      // Clover sigma force: epsilon = {2 * dt_ferm, 2 * kappa^2 * dt_ferm}
      quda::computeCloverSigmaOprod(oprod, {psi_full}, {chi_full}, {{2.0 * dt_ferm, 2.0 * kap2 * dt_ferm}});
      delete dirac;
    }

    // Clover leaf derivative into force_smear
    quda::cloverDerivative(force_smear, *extendedGaugeResident, oprod, cloverPrecise->Coeff() / 8.0);

    // Project smeared force into traceless anti-Hermitian momentum d_mom_smear (coeff = +1.0)
    quda::updateMomentum(*d_mom_smear, 1.0, force_smear, "stout_clover_smear");
    stats.t_ferm_force += now_sec() - t0;

    if (cfg.n_stout <= 0) {
      // No stout smearing: directly accumulate smeared force into momResident!
      quda::updateMomentum(momResident, 1.0, force_smear, "clover_thin");
      return;
    }

    // 2. Pull back d_mom_smear through N_stout analytic stout layers onto thin links — 100% ON GPU!
    double t1 = now_sec();
    d_mom_smear_milc->copy(*d_mom_smear);
    std::vector<const double *> lvl_ptrs(cfg.n_stout + 1);
    for (int k = 0; k <= cfg.n_stout; k++) lvl_ptrs[k] = d_stout_milc[k]->data<const double *>();
    path_a_gpu::stout_pullback_mom10(lvl_ptrs.data(), cfg.n_stout,
                                     d_mom_smear_milc->data<const double *>(),
                                     d_force_thin_milc->data<double *>(),
                                     d_stout_sigma_a, d_stout_sigma_b, d_stout_W,
                                     cfg.X, cfg.stout_rho);
    d_force_host_mirror->copy(*d_force_thin_milc);
    quda::updateMomentum(momResident, 1.0, *d_force_host_mirror, "stout_pullback");
    cudaDeviceSynchronize();
    stats.t_stout_bwd += now_sec() - t1;
  }

  /* Run one full Path A HMC trajectory (returns dH = H_final - H_init) */
  double run_trajectory(uint64_t traj_seed, bool reuse_mom_and_pf, bool full_mg_refresh = false) {
    using namespace quda;
    sync_smeared_and_clover(full_mg_refresh);

    const bool use_hb = (cfg.hb_mu > 0.0);
    const double mu2 = cfg.hb_mu * cfg.hb_mu;

    // 1. Gaussian momenta
    if (!reuse_mom_and_pf) {
      setHMCBaseSeed(traj_seed);
      gaugeGauss(momResident, getHMCGaugeRNG(momResident), 1.0);
    }

    // 2. Pseudofermion heatbath draws
    ColorSpinorField phi1, phi2;
    double eta1_n2 = -1.0, eta2_n2 = -1.0;

    if (reuse_mom_and_pf && saved_phi1 && (!use_hb || saved_phi2)) {
      phi1 = *saved_phi1;
      if (use_hb) phi2 = *saved_phi2;
    } else {
      setHMCBaseSeed(traj_seed + 1000003ULL);
      RNG &srng = getHMCSpinorRNG(ip_clov);
      ColorSpinorParam csParam(nullptr, ip_clov, gaugePrecise->X(), true, QUDA_CUDA_FIELD_LOCATION);
      csParam.create = QUDA_ZERO_FIELD_CREATE;
      csParam.setPrecision(QUDA_DOUBLE_PRECISION);
      csParam.fieldOrder = QUDA_NATIVE_FIELD_ORDER;
      csParam.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;

      if (!use_hb) {
        // 1-level: phi1 = Mhat_ee^dag eta1
        ColorSpinorField eta1(csParam);
        spinorNoise(eta1, srng, QUDA_NOISE_GAUSS);
        eta1_n2 = blas::norm2(eta1);
        phi1 = apply_dirac_pc(ip_clov, eta1, true);
        saved_phi1 = std::make_unique<ColorSpinorField>(phi1);
      } else {
        // 2-level twisted Hasenbusch:
        //   S_f1 = phi1^dag (Q^2 + mu^2)^{-1} phi1  =>  phi1 = M_HB^dag eta1
        //   S_f2 = ||phi2||^2 + mu^2 phi2^dag Q^{-2} phi2  =>  phi2 = (Q + i mu)^{-1} Q eta2
        //        = M_HB^{-1} Mhat_ee eta2 = M_HB^dag (M_HB M_HB^dag)^{-1} Mhat_ee eta2
        //        Wait: since M_HB = Mhat_ee + i mu gamma5, gamma5 M_HB = Q + i mu and
        //        M_HB^dag = gamma5 (Q - i mu), so (M_HB^dag M_HB)^{-1} = (Q^2 + mu^2)^{-1}!
        //        Compute w = M_HB^dag (Mhat_ee eta2) -> wait:
        //        (Q + i mu)^{-1} Q = (Q^2 + mu^2)^{-1} (Q - i mu) Q
        //        = (M_HB^dag M_HB)^{-1} (gamma5 M_HB^dag) (gamma5 Mhat_ee)
        //        Wait: (gamma5 M_HB^dag) = (Q - i mu), and (gamma5 Mhat_ee) = Q!
        //        Check: (Q + i mu) * phi2 = (Q + i mu) (Q^2 + mu^2)^{-1} (Q - i mu) Q eta2 = Q eta2! EXACT!
        ColorSpinorField eta1(csParam);
        spinorNoise(eta1, srng, QUDA_NOISE_GAUSS);
        eta1_n2 = blas::norm2(eta1);
        phi1 = apply_dirac_pc(ip_hb, eta1, true);

        ColorSpinorField eta2(csParam);
        spinorNoise(eta2, srng, QUDA_NOISE_GAUSS);
        eta2_n2 = blas::norm2(eta2);
        // Since M_0 = gamma5 Q and M_HB = gamma5 (Q + i mu),
        //   M_HB^dag * M_0 = (Q - i mu) gamma5 * gamma5 Q = (Q - i mu) Q
        //   phi2 = (M_HB^dag M_HB)^{-1} (M_HB^dag M_0 eta2) = (Q + i mu)^{-1} Q eta2
        // Check: S_f2 = ||phi2||^2 + mu^2 phi2^dag Q^{-2} phi2 = ||eta2||^2! EXACT!
        ColorSpinorField m_eta2 = apply_dirac_pc(ip_clov, eta2, false);
        ColorSpinorField rhs_phi2 = apply_dirac_pc(ip_hb, m_eta2, true);
        phi2 = solve_normal_cg(ip_hb, rhs_phi2, cfg.tol, -1, true);

        saved_phi1 = std::make_unique<ColorSpinorField>(phi1);
        saved_phi2 = std::make_unique<ColorSpinorField>(phi2);
      }
    }

    // 3. Initial Hamiltonian
    double kin_init = computeMomAction(momResident);
    double gauge_init = compute_symanzik_action();
    double clov_det_init = compute_clover_det_action();
    double sf1_init = 0.0, sf2_init = 0.0;
    ColorSpinorField x1_0, x2_0;

    if (!use_hb) {
      x1_0 = solve_light(phi1, cfg.tol, 0);
      sf1_init = blas::cDotProduct(phi1, x1_0).real();
    } else {
      x1_0 = solve_normal_cg(ip_hb, phi1, cfg.tol, 0, true);
      sf1_init = blas::cDotProduct(phi1, x1_0).real();
      x2_0 = solve_light(phi2, cfg.tol, 1);
      sf2_init = blas::norm2(phi2) + mu2 * blas::cDotProduct(phi2, x2_0).real();
    }

    if (eta1_n2 > 0.0) {
      double rel1 = std::fabs(sf1_init - eta1_n2) / std::max(1.0, eta1_n2);
      double rel2 = (use_hb && eta2_n2 > 0.0) ? std::fabs(sf2_init - eta2_n2) / std::max(1.0, eta2_n2) : 0.0;
      if (rel1 > 1e-7 || rel2 > 1e-7) {
        fprintf(stderr, "FATAL: Heatbath identity violation! rel1=%.3e rel2=%.3e (sf1=%.6e eta1=%.6e sf2=%.6e eta2=%.6e)\n",
                rel1, rel2, sf1_init, eta1_n2, sf2_init, eta2_n2);
        return std::numeric_limits<double>::quiet_NaN();
      }
    }
    double H_init = kin_init + gauge_init + clov_det_init + sf1_init + sf2_init;

    // 4. Nested Omelyan (2MN) Integration
    const double lam = 0.1931833275037836;
    const double f_tol = (cfg.force_tol > 0.0) ? cfg.force_tol : cfg.tol;

    auto inner_gauge_omelyan = [&](double dt_total) {
      double hin = dt_total / (double)cfg.n_in;
      symanzik_gauge_kick(lam * hin);
      for (int k = 0; k < cfg.n_in; k++) {
        thin_gauge_drift(0.5 * hin);
        symanzik_gauge_kick((1.0 - 2.0 * lam) * hin);
        thin_gauge_drift(0.5 * hin);
        symanzik_gauge_kick((k < cfg.n_in - 1) ? 2.0 * lam * hin : lam * hin);
      }
    };

    int cached_x1_ver = thin_ver;
    ColorSpinorField cached_x1 = x1_0;
    int cached_x2_ver = thin_ver;
    ColorSpinorField cached_x2 = x2_0;

    if (!use_hb) {
      // 2-timescale Omelyan: outer = Clover fermion + TrLog, inner = Symanzik gauge
      double h = cfg.tau / (double)cfg.n_out;
      add_stout_clover_force(&cached_x1, lam * h, true, lam * h);
      for (int s = 0; s < cfg.n_out; s++) {
        inner_gauge_omelyan(0.5 * h);
        cached_x1 = solve_light(phi1, f_tol, 0);
        cached_x1_ver = thin_ver;
        add_stout_clover_force(&cached_x1, (1.0 - 2.0 * lam) * h, true, (1.0 - 2.0 * lam) * h);
        inner_gauge_omelyan(0.5 * h);
        bool is_last = (s == cfg.n_out - 1);
        cached_x1 = solve_light(phi1, is_last ? cfg.tol : f_tol, 0);
        cached_x1_ver = thin_ver;
        add_stout_clover_force(&cached_x1, is_last ? lam * h : 2.0 * lam * h, true, is_last ? lam * h : 2.0 * lam * h);
      }
    } else {
      // 3-timescale Omelyan:
      //   Outer (n_out): light Hasenbusch ratio S_f2 (weight mu^2)
      //   Mid   (n_mid): heavy Hasenbusch S_f1 + S_clov_det (-2 TrLog C_oo)
      //   Inner (n_in) : pure Symanzik gauge S_g
      auto heavy_and_trlog_kick = [&](double dt, double tol_use) {
        if (cached_x1_ver != thin_ver) {
          sync_smeared_and_clover();
          cached_x1 = solve_normal_cg(ip_hb, phi1, tol_use, 0, true);
          cached_x1_ver = thin_ver;
        }
        add_stout_clover_force(&cached_x1, dt, true, dt);
      };

      auto mid_heavy_omelyan = [&](double dt_total, bool final_half_step) {
        double hm = dt_total / (double)cfg.n_mid;
        heavy_and_trlog_kick(lam * hm, f_tol);
        for (int m = 0; m < cfg.n_mid; m++) {
          inner_gauge_omelyan(0.5 * hm);
          heavy_and_trlog_kick((1.0 - 2.0 * lam) * hm, f_tol);
          inner_gauge_omelyan(0.5 * hm);
          bool is_very_last = final_half_step && (m == cfg.n_mid - 1);
          heavy_and_trlog_kick((m < cfg.n_mid - 1) ? 2.0 * lam * hm : lam * hm,
                               is_very_last ? cfg.tol : f_tol);
        }
      };

      auto light_ratio_kick = [&](double dt, double tol_use) {
        if (cached_x2_ver != thin_ver) {
          sync_smeared_and_clover();
          cached_x2 = solve_light(phi2, tol_use, 1);
          cached_x2_ver = thin_ver;
        }
        add_stout_clover_force(&cached_x2, mu2 * dt, false, 0.0);
      };

      double h = cfg.tau / (double)cfg.n_out;
      light_ratio_kick(lam * h, cfg.tol);
      for (int s = 0; s < cfg.n_out; s++) {
        mid_heavy_omelyan(0.5 * h, false);
        light_ratio_kick((1.0 - 2.0 * lam) * h, f_tol);
        bool is_last_outer = (s == cfg.n_out - 1);
        mid_heavy_omelyan(0.5 * h, is_last_outer);
        light_ratio_kick(is_last_outer ? lam * h : 2.0 * lam * h,
                         is_last_outer ? cfg.tol : f_tol);
      }
    }

    // 5. Final Hamiltonian
    double kin_final = computeMomAction(momResident);
    double gauge_final = compute_symanzik_action();
    double clov_det_final = compute_clover_det_action();
    double sf1_final = blas::cDotProduct(phi1, cached_x1).real();
    double sf2_final = use_hb ? (blas::norm2(phi2) + mu2 * blas::cDotProduct(phi2, cached_x2).real()) : 0.0;
    double H_final = kin_final + gauge_final + clov_det_final + sf1_final + sf2_final;
    return H_final - H_init;
  }
};

/* ==================== NUMERICAL VERIFICATION SUITE (4^4) ==================== */

// 8 anti-Hermitian traceless SU(3) generators T_a = i * lambda_a / 2  (Tr(T_a T_b) = -0.5 delta_ab)
static Mat3 su3_gen(int a) {
  static const double inv_s3 = 1.0 / std::sqrt(3.0);
  Mat3 L{};
  switch (a) {
    case 0: L.e[0][1] = 1.0; L.e[1][0] = 1.0; break;
    case 1: L.e[0][1] = cd(0, -1); L.e[1][0] = cd(0, 1); break;
    case 2: L.e[0][0] = 1.0; L.e[1][1] = -1.0; break;
    case 3: L.e[0][2] = 1.0; L.e[2][0] = 1.0; break;
    case 4: L.e[0][2] = cd(0, -1); L.e[2][0] = cd(0, 1); break;
    case 5: L.e[1][2] = 1.0; L.e[2][1] = 1.0; break;
    case 6: L.e[1][2] = cd(0, -1); L.e[2][1] = cd(0, 1); break;
    case 7: L.e[0][0] = inv_s3; L.e[1][1] = inv_s3; L.e[2][2] = -2.0 * inv_s3; break;
  }
  return m3_scale(L, cd(0.0, 0.5)); // T_a = i * lambda_a / 2 (anti-Hermitian!)
}

static int run_verify_suite(PathAConfig base_cfg) {
  printf("===========================================================================\n");
  printf("PATH A NUMERICAL VERIFICATION SUITE (%dx%dx%dx%d, n_stout=%d, rho=%.3f, c_sw=%.2f)\n",
         base_cfg.X[0], base_cfg.X[1], base_cfg.X[2], base_cfg.X[3],
         base_cfg.n_stout, base_cfg.stout_rho, base_cfg.c_sw);
  printf("===========================================================================\n");

  // Use strict FP64 everywhere for finite-difference verification
  PathAConfig cfg = base_cfg;
  cfg.sloppy_prec = QUDA_DOUBLE_PRECISION;
  cfg.sloppy_recon = QUDA_RECONSTRUCT_NO;
  cfg.tol = 1e-13;
  cfg.force_tol = 1e-13;
  cfg.use_mg = false;
  cfg.chrono_dim = 0;

  std::vector<double> U0;
  init_gauge_field(U0, cfg.X, "warm", 0.35, cfg.seed);
  PathAEngine eng(cfg);
  eng.init_fields(U0);

  size_t test_links[3] = {
    qdp_idx(0, 1, 2, 1, 0, cfg.X, eng.V, eng.Vh),
    qdp_idx(3, 0, 1, 2, cfg.X[3] - 1, cfg.X, eng.V, eng.Vh), // temporal boundary link!
    qdp_idx(2, 2, 0, 3, 1, cfg.X, eng.V, eng.Vh),
  };
  const double eps = 1e-3;
  int failures = 0;

  auto fd4 = [&](auto &&eval_S) -> double {
    double sp1 = eval_S(+eps), sm1 = eval_S(-eps);
    double sp2 = eval_S(+2.0 * eps), sm2 = eval_S(-2.0 * eps);
    return (8.0 * (sp1 - sm1) - (sp2 - sm2)) / (12.0 * eps);
  };

  auto extract_mom_component = [&](const quda::GaugeField &mom, size_t link_idx, int a) -> double {
    std::vector<double> Fh;
    eng.copy_device_to_host_mom(mom, Fh);
    Mat3 F = m3_load(Fh.data() + 18 * link_idx);
    // QUDA momentum convention: F_mom = sum_a f_a T_a where dS/du_a = -0.5 * f_a
    // Since Tr(T_a T_b) = -0.5 delta_ab: Re Tr(T_a * F) = -0.5 * f_a = +dS/du_a!
    // Wait: let's check sign! For U -> exp(+eps * T_a) U:
    //   dS/d(eps) = -Re Tr(T_a * F_mom)  ?  Let's check directly:
    //   With T = -0.5 Tr(P^2) = 0.25 sum p_a^2, P_dot = F_mom = sum f_a T_a,
    //   dT/dt = 0.5 sum p_a f_a, dS/dt = sum p_a (dS/du_a) => dS/du_a = -0.5 * f_a = +Re Tr(T_a * F_mom)!
    return m3_tr(m3_mul(su3_gen(a), F)).real();
  };

  auto perturb_link = [&](const std::vector<double> &U_base, size_t link_idx, int a, double delta) {
    std::vector<double> Up = U_base;
    Mat3 U = m3_load(Up.data() + 18 * link_idx);
    Mat3 Q = m3_scale(su3_gen(a), cd(0.0, -delta)); // i Q = delta * T_a
    m3_store(Up.data() + 18 * link_idx, m3_mul(m3_exp_iQ(Q), U));
    return Up;
  };

  // --- TEST 1: Symanzik gauge force vs finite difference ---
  {
    momResident.zero();
    eng.symanzik_gauge_kick(1.0);
    double max_err = 0.0, max_ref = 0.0;
    for (size_t lidx : test_links) {
      for (int a = 0; a < 8; a++) {
        double fd = fd4([&](double d) {
          return symanzik_gauge_action(perturb_link(U0, lidx, a, d), cfg.X, cfg.beta, cfg.c0, cfg.c1);
        });
        double an = extract_mom_component(momResident, lidx, a);
        max_ref = std::max(max_ref, std::fabs(fd));
        max_err = std::max(max_err, std::fabs(an - fd));
      }
    }
    double rel = max_err / std::max(1.0, max_ref);
    printf("[TEST 1] Symanzik gauge force (c0=%.4f, c1=%.4f): max_abs=%.3e rel=%.3e %s\n",
           cfg.c0, cfg.c1, max_err, rel, (rel < 1e-9) ? "PASS" : "FAIL");
    if (rel >= 1e-9) failures++;
  }

  // --- TEST 2: Pure 2-step 4D stout chain-rule pullback on Symanzik action of smeared field ---
  {
    // Evaluate S_test[U'] = S_g[U'] (plaquette on smeared field U') via exact stout pullback!
    eng.copy_host_to_device_gauge(U0, *eng.d_U_thin);
    eng.thin_ver++;
    eng.sync_smeared_and_clover();

    // Compute smeared-link gauge force on U' (periodic!) — 100% ON GPU!
    quda::GaugeFieldParam gParam(*eng.d_U_thin);
    gParam.create = QUDA_ZERO_FIELD_CREATE;
    quda::GaugeField d_U_sm_per(gParam);
    d_U_sm_per.copy(*eng.d_stout_milc[cfg.n_stout]);

    eng.d_mom_smear->zero();
    SymanzikPaths wpaths;
    wpaths.init(1.0, 0.0);
    quda::gaugeForce(*eng.d_mom_smear, d_U_sm_per, cfg.beta / 3.0,
                     wpaths.input_v, wpaths.lengths, wpaths.coeffs, wpaths.num_paths, wpaths.max_length);

    eng.d_mom_smear_milc->copy(*eng.d_mom_smear);
    std::vector<const double *> lvl_ptrs(cfg.n_stout + 1);
    for (int k = 0; k <= cfg.n_stout; k++) lvl_ptrs[k] = eng.d_stout_milc[k]->data<const double *>();
    path_a_gpu::stout_pullback_mom10(lvl_ptrs.data(), cfg.n_stout,
                                     eng.d_mom_smear_milc->data<const double *>(),
                                     eng.d_force_thin_milc->data<double *>(),
                                     eng.d_stout_sigma_a, eng.d_stout_sigma_b, eng.d_stout_W,
                                     cfg.X, cfg.stout_rho);
    eng.d_force_host_mirror->copy(*eng.d_force_thin_milc);
    momResident.zero();
    quda::updateMomentum(momResident, 1.0, *eng.d_force_host_mirror, "stout_test");

    double max_err = 0.0, max_ref = 0.0;
    for (size_t lidx : test_links) {
      for (int a = 0; a < 8; a++) {
        double fd = fd4([&](double d) {
          std::vector<std::vector<double>> lv;
          stout_smear_stack(perturb_link(U0, lidx, a, d), cfg.n_stout, cfg.stout_rho, cfg.X, lv);
          return symanzik_gauge_action(lv[cfg.n_stout], cfg.X, cfg.beta, 1.0, 0.0);
        });
        double an = extract_mom_component(momResident, lidx, a);
        max_ref = std::max(max_ref, std::fabs(fd));
        max_err = std::max(max_err, std::fabs(an - fd));
      }
    }
    double rel = max_err / std::max(1.0, max_ref);
    printf("[TEST 2] %d-step 4D stout chain-rule pullback (rho=%.3f): max_abs=%.3e rel=%.3e %s\n",
           cfg.n_stout, cfg.stout_rho, max_err, rel, (rel < 1e-9) ? "PASS" : "FAIL");
    if (rel >= 1e-9) failures++;
  }

  // --- TEST 3: Full 1-level Stout-Clover fermion force (hopping + clover sigma + TrLog + stout pullback) ---
  {
    eng.copy_host_to_device_gauge(U0, *eng.d_U_thin);
    eng.thin_ver++;
    eng.sync_smeared_and_clover();

    quda::setHMCBaseSeed(cfg.seed + 777);
    quda::RNG &srng = quda::getHMCSpinorRNG(eng.ip_clov);
    quda::ColorSpinorParam csParam(nullptr, eng.ip_clov, gaugePrecise->X(), true, QUDA_CUDA_FIELD_LOCATION);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    csParam.setPrecision(QUDA_DOUBLE_PRECISION);
    csParam.fieldOrder = QUDA_NATIVE_FIELD_ORDER;
    csParam.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;
    quda::ColorSpinorField phi(csParam);
    quda::spinorNoise(phi, srng, QUDA_NOISE_GAUSS);

    auto x0 = eng.solve_normal_cg(eng.ip_clov, phi, 1e-13, -1, false);
    momResident.zero();
    eng.add_stout_clover_force(&x0, 1.0, true, 1.0);

    auto eval_Sf1 = [&](const std::vector<double> &U_try) -> double {
      eng.copy_host_to_device_gauge(U_try, *eng.d_U_thin);
      eng.thin_ver++;
      eng.sync_smeared_and_clover();
      double s_det = eng.compute_clover_det_action();
      auto x = eng.solve_normal_cg(eng.ip_clov, phi, 1e-13, -1, false);
      return s_det + quda::blas::cDotProduct(phi, x).real();
    };

    double max_err = 0.0, max_ref = 0.0;
    for (size_t lidx : test_links) {
      for (int a = 0; a < 8; a++) {
        double fd = fd4([&](double d) { return eval_Sf1(perturb_link(U0, lidx, a, d)); });
        double an = extract_mom_component(momResident, lidx, a);
        max_ref = std::max(max_ref, std::fabs(fd));
        max_err = std::max(max_err, std::fabs(an - fd));
      }
    }
    double rel = max_err / std::max(1.0, max_ref);
    printf("[TEST 3] Full Stout-Clover 1-level force (hop+sigma+TrLog+stout, anti_t=%d): max_abs=%.3e rel=%.3e %s\n",
           (int)cfg.anti_periodic, max_err, rel, (rel < 1e-7) ? "PASS" : "FAIL");
    if (rel >= 1e-7) failures++;
  }

  // --- TEST 4: 2-level Hasenbusch Twisted-Mass Clover identity & total force ---
  if (cfg.hb_mu > 0.0) {
    eng.copy_host_to_device_gauge(U0, *eng.d_U_thin);
    eng.thin_ver++;
    eng.sync_smeared_and_clover();

    quda::setHMCBaseSeed(cfg.seed + 999);
    quda::RNG &srng = quda::getHMCSpinorRNG(eng.ip_clov);
    quda::ColorSpinorParam csParam(nullptr, eng.ip_clov, gaugePrecise->X(), true, QUDA_CUDA_FIELD_LOCATION);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    csParam.setPrecision(QUDA_DOUBLE_PRECISION);
    csParam.fieldOrder = QUDA_NATIVE_FIELD_ORDER;
    csParam.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;
    quda::ColorSpinorField v(csParam);
    quda::spinorNoise(v, srng, QUDA_NOISE_GAUSS);

    auto m0_v = eng.apply_dirac_pc(eng.ip_clov, v, false);
    auto mhb_v = eng.apply_dirac_pc(eng.ip_hb, v, false);
    double n_v = quda::blas::norm2(v);
    double n_m0 = quda::blas::norm2(m0_v);
    double n_mhb = quda::blas::norm2(mhb_v);
    double id_rel = std::fabs(n_mhb - (n_m0 + cfg.hb_mu * cfg.hb_mu * n_v)) / n_mhb;
    printf("[TEST 4a] Hasenbusch twist identity ||M_HB v||^2 == ||M_0 v||^2 + mu^2 ||v||^2: rel=%.3e %s\n",
           id_rel, (id_rel < 1e-13) ? "PASS" : "FAIL");
    if (id_rel >= 1e-13) failures++;

    // Force check for S_hb1 = v^dag (Q^2 + mu^2)^{-1} v
    auto x1 = eng.solve_normal_cg(eng.ip_hb, v, 1e-13, -1, true);
    momResident.zero();
    eng.add_stout_clover_force(&x1, 1.0, false, 0.0);

    auto eval_Shb1 = [&](const std::vector<double> &U_try) -> double {
      eng.copy_host_to_device_gauge(U_try, *eng.d_U_thin);
      eng.thin_ver++;
      eng.sync_smeared_and_clover();
      auto x = eng.solve_normal_cg(eng.ip_hb, v, 1e-13, -1, true);
      return quda::blas::cDotProduct(v, x).real();
    };

    double max_err = 0.0, max_ref = 0.0;
    for (int a = 0; a < 8; a++) {
      double fd = fd4([&](double d) { return eval_Shb1(perturb_link(U0, test_links[0], a, d)); });
      double an = extract_mom_component(momResident, test_links[0], a);
      max_ref = std::max(max_ref, std::fabs(fd));
      max_err = std::max(max_err, std::fabs(an - fd));
    }
    double rel = max_err / std::max(1.0, max_ref);
    printf("[TEST 4b] Hasenbusch heavy force (Q^2+mu^2)^{-1} + stout pullback: max_abs=%.3e rel=%.3e %s\n",
           max_err, rel, (rel < 1e-7) ? "PASS" : "FAIL");
    if (rel >= 1e-7) failures++;
  }

  // --- TEST 5: Exact O(h^2) dH scaling & machine-precision FP64 reversibility ---
  {
    eng.copy_host_to_device_gauge(U0, *eng.d_U_thin);
    eng.thin_ver++;
    eng.cfg.tau = 0.5;
    eng.cfg.n_out = 4; eng.cfg.n_mid = 2; eng.cfg.n_in = 2;
    double dH_4 = eng.run_trajectory(cfg.seed + 42, false);

    // Reverse momenta & run backward trajectory!
    eng.negate_mom_resident();
    double dH_4_bwd = eng.run_trajectory(cfg.seed + 42, true);
    std::vector<double> U_back;
    eng.copy_device_to_host_gauge(*eng.d_U_thin, U_back);
    double rev_sq = 0.0;
    for (size_t i = 0; i < U0.size(); i++) {
      double d = U_back[i] - U0[i];
      rev_sq += d * d;
    }
    double rev_rms = std::sqrt(rev_sq / (double)(4 * eng.V));

    // Halve all step sizes (n_out=8) with exact same initial momenta & pseudofermions!
    eng.copy_host_to_device_gauge(U0, *eng.d_U_thin);
    eng.thin_ver++;
    eng.cfg.n_out = 8; eng.cfg.n_mid = 2; eng.cfg.n_in = 2;
    double dH_8 = eng.run_trajectory(cfg.seed + 42, false);
    double ratio = std::fabs(dH_4) / std::max(1e-16, std::fabs(dH_8));

    printf("[TEST 5] 2-level Hasenbusch Omelyan scaling & reversibility:\n");
    printf("         dH(N=4)=%+.6e  dH(N=8)=%+.6e  ratio=%.3f (expect ~4.0)\n", dH_4, dH_8, ratio);
    printf("         dH_roundtrip=%+.3e  rev_link_rms=%.3e  %s\n",
           dH_4 + dH_4_bwd, rev_rms,
           (std::fabs(dH_4 + dH_4_bwd) < 1e-9 && rev_rms < 1e-12 && ratio > 3.2 && ratio < 4.8) ? "PASS" : "FAIL");
    if (std::fabs(dH_4 + dH_4_bwd) >= 1e-9 || rev_rms >= 1e-12 || ratio < 3.2 || ratio > 4.8) failures++;
  }

  if (failures == 0) {
    printf("ALL 5 PATH A VERIFICATION TESTS PASSED!\n");
    return 0;
  } else {
    printf("PATH A VERIFICATION FAILED (%d test(s) failed)!\n", failures);
    return 1;
  }
}

/* ==================== MULTIGRID vs CG BENCHMARK MODE ==================== */

static int run_mg_benchmark(PathAConfig cfg) {
  printf("===========================================================================\n");
  printf("PATH A SOLVER BENCHMARK: CG vs QUDA MULTIGRID (%dx%dx%dx%d)\n",
         cfg.X[0], cfg.X[1], cfg.X[2], cfg.X[3]);
  printf("  beta=%.3f kappa=%.5f c_sw=%.3f n_stout=%d rho=%.3f anti_t=%d\n",
         cfg.beta, cfg.kappa, cfg.c_sw, cfg.n_stout, cfg.stout_rho, (int)cfg.anti_periodic);
  printf("  MG: levels=%d block=%d nvec=%d sloppy=%d\n",
         cfg.mg_levels, cfg.mg_block, cfg.mg_nvec, (int)cfg.sloppy_prec);
  printf("===========================================================================\n");

  std::vector<double> U0;
  if (!cfg.load_file.empty()) {
    size_t n_dbl = 4 * (size_t)cfg.X[0] * cfg.X[1] * cfg.X[2] * cfg.X[3] * 18;
    U0.resize(n_dbl);
    FILE *f = fopen(cfg.load_file.c_str(), "rb");
    if (!f || fread(U0.data(), sizeof(double), n_dbl, f) != n_dbl) {
      fprintf(stderr, "FATAL: failed loading %s\n", cfg.load_file.c_str());
      return 1;
    }
    fclose(f);
    printf("Loaded gauge field: %s\n", cfg.load_file.c_str());
  } else {
    init_gauge_field(U0, cfg.X, cfg.init_kind, cfg.init_amp, cfg.seed);
  }

  cfg.use_mg = true;
  PathAEngine eng(cfg);
  eng.init_fields(U0);
  double plaq_thin = 0.0, rect_thin = 0.0, plaq_sm = 0.0, rect_sm = 0.0;
  path_a_gpu::symanzik_gauge_action(eng.d_stout_milc[0]->data<const double *>(), cfg.X, cfg.beta, cfg.c0, cfg.c1, &plaq_thin, &rect_thin);
  path_a_gpu::symanzik_gauge_action(eng.d_stout_milc[cfg.n_stout]->data<const double *>(), cfg.X, cfg.beta, cfg.c0, cfg.c1, &plaq_sm, &rect_sm);
  printf("Thin  gauge: plaq=%.6f rect=%.6f\n", plaq_thin, rect_thin);
  printf("Stout gauge: plaq=%.6f rect=%.6f (n_stout=%d, rho=%.3f)\n", plaq_sm, rect_sm, cfg.n_stout, cfg.stout_rho);

  // Random Gaussian RHS
  quda::setHMCBaseSeed(cfg.seed + 555);
  quda::RNG &srng = quda::getHMCSpinorRNG(eng.ip_clov);
  quda::ColorSpinorParam csParam(nullptr, eng.ip_clov, gaugePrecise->X(), true, QUDA_CUDA_FIELD_LOCATION);
  csParam.create = QUDA_ZERO_FIELD_CREATE;
  csParam.setPrecision(QUDA_DOUBLE_PRECISION);
  csParam.fieldOrder = QUDA_NATIVE_FIELD_ORDER;
  csParam.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;
  quda::ColorSpinorField rhs(csParam);
  quda::spinorNoise(rhs, srng, QUDA_NOISE_GAUSS);
  double rhs_n = std::sqrt(quda::blas::norm2(rhs));

  // 1. CG solve (warm-up + timed)
  eng.stats.reset();
  auto x_cg_w = eng.solve_normal_cg(eng.ip_clov, rhs, cfg.tol, -1, false);
  eng.stats.reset();
  auto x_cg = eng.solve_normal_cg(eng.ip_clov, rhs, cfg.tol, -1, false);
  double cg_sec = eng.stats.t_light_solve;
  long long cg_it = eng.stats.iters_light;

  // Verify true normal residual of CG
  auto r_cg = eng.apply_dirac_pc(eng.ip_clov, eng.apply_dirac_pc(eng.ip_clov, x_cg, false), true);
  quda::blas::axpy(-1.0, rhs, r_cg); // r_cg = M^dag M x_cg - rhs
  double cg_res = std::sqrt(quda::blas::norm2(r_cg)) / rhs_n;
  const char *sloppy_lbl = (eng.ip_clov.cuda_prec_sloppy == QUDA_HALF_PRECISION) ? "FP16"
                         : (eng.ip_clov.cuda_prec_sloppy == QUDA_SINGLE_PRECISION) ? "FP32" : "FP64";
  printf("CG  (%s sloppy): iters=%5lld  time=%7.3fs  true_res=%.3e\n", sloppy_lbl, cg_it, cg_sec, cg_res);

  // 2. Setup Multigrid + 2-pass gamma5 GCR solve (warm-up + timed)
  eng.stats.reset();
  eng.setup_multigrid();
  double mg_setup_sec = eng.stats.t_mg_setup;
  auto x_mg_w = eng.solve_normal_mg(rhs, cfg.tol);
  eng.stats.reset();
  auto x_mg = eng.solve_normal_mg(rhs, cfg.tol);
  double mg_sec = eng.stats.t_light_solve;
  long long mg_it = eng.stats.iters_light;

  auto r_mg = eng.apply_dirac_pc(eng.ip_clov, eng.apply_dirac_pc(eng.ip_clov, x_mg, false), true);
  quda::blas::axpy(-1.0, rhs, r_mg); // r_mg = M^dag M x_mg - rhs
  double mg_res = std::sqrt(quda::blas::norm2(r_mg)) / rhs_n;

  quda::ColorSpinorField diff(x_mg);
  quda::blas::axpy(-1.0, x_cg, diff);
  double sol_rel = std::sqrt(quda::blas::norm2(diff)) / std::sqrt(quda::blas::norm2(x_cg));

  printf("MG  (2-pass GCR) : iters=%5lld  time=%7.3fs  true_res=%.3e  setup=%.2fs\n",
         mg_it, mg_sec, mg_res, mg_setup_sec);
  printf("MG vs CG         : speedup=%.2fx (solve)  sol_rel_diff=%.3e  %s\n",
         cg_sec / std::max(1e-9, mg_sec), sol_rel, (sol_rel < 1e-7) ? "PASS" : "FAIL");
  return (sol_rel < 1e-7) ? 0 : 1;
}

/* ==================== MAIN CLI ==================== */

static QudaPrecision parse_prec(const std::string &s) {
  if (s == "double" || s == "fp64") return QUDA_DOUBLE_PRECISION;
  if (s == "single" || s == "fp32") return QUDA_SINGLE_PRECISION;
  if (s == "half"   || s == "fp16") return QUDA_HALF_PRECISION;
  return QUDA_HALF_PRECISION;
}

static QudaReconstructType parse_recon(int r) {
  if (r == 18) return QUDA_RECONSTRUCT_NO;
  if (r == 12) return QUDA_RECONSTRUCT_12;
  if (r == 8)  return QUDA_RECONSTRUCT_8;
  return QUDA_RECONSTRUCT_12;
}

int main(int argc, char **argv) {
  PathAConfig cfg;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next_s = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
    auto next_i = [&]() { return std::stoi(next_s()); };
    auto next_d = [&]() { return std::stod(next_s()); };
    if      (a == "--mode")           cfg.mode = next_s();
    else if (a == "--xdim")           cfg.X[0] = next_i();
    else if (a == "--ydim")           cfg.X[1] = next_i();
    else if (a == "--zdim")           cfg.X[2] = next_i();
    else if (a == "--tdim")           cfg.X[3] = next_i();
    else if (a == "--beta")           cfg.beta = next_d();
    else if (a == "--c0")             cfg.c0 = next_d();
    else if (a == "--c1")             cfg.c1 = next_d();
    else if (a == "--n-stout")        cfg.n_stout = next_i();
    else if (a == "--stout-rho")      cfg.stout_rho = next_d();
    else if (a == "--kappa")          cfg.kappa = next_d();
    else if (a == "--csw")            cfg.c_sw = next_d();
    else if (a == "--hb-mu")          cfg.hb_mu = next_d();
    else if (a == "--t-boundary")     cfg.anti_periodic = (next_s() == "antiperiodic");
    else if (a == "--tau")            cfg.tau = next_d();
    else if (a == "--n-out")          cfg.n_out = next_i();
    else if (a == "--n-mid")          cfg.n_mid = next_i();
    else if (a == "--n-in")           cfg.n_in = next_i();
    else if (a == "--tol")            cfg.tol = next_d();
    else if (a == "--force-tol")      cfg.force_tol = next_d();
    else if (a == "--sloppy-prec")    cfg.sloppy_prec = parse_prec(next_s());
    else if (a == "--sloppy-recon")   cfg.sloppy_recon = parse_recon(next_i());
    else if (a == "--chrono-dim")     cfg.chrono_dim = next_i();
    else if (a == "--use-mg")         cfg.use_mg = (next_i() != 0);
    else if (a == "--mg-block")       cfg.mg_block = next_i();
    else if (a == "--mg-nvec")        cfg.mg_nvec = next_i();
    else if (a == "--mg-levels")      cfg.mg_levels = next_i();
    else if (a == "--mg-refresh")     cfg.mg_refresh = next_i();
    else if (a == "--init")           cfg.init_kind = next_s();
    else if (a == "--init-amp")       cfg.init_amp = next_d();
    else if (a == "--load-file")      cfg.load_file = next_s();
    else if (a == "--n-trajs")        cfg.n_trajs = next_i();
    else if (a == "--seed")           cfg.seed = std::stoull(next_s());
    else if (a == "--pipeline")       cfg.pipeline = next_i();
    else if (a == "--sloppy-accum")   cfg.sloppy_accum = next_i();
    else { fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str()); return 1; }
  }

  int gridSize[4] = {1, 1, 1, 1};
  initCommsGridQuda(4, gridSize, nullptr, nullptr);
  setVerbosityQuda(QUDA_SILENT, "", stdout);
  initQuda(0);

  int rc = 0;
  if (cfg.mode == "verify") {
    rc = run_verify_suite(cfg);
  } else if (cfg.mode == "mg_bench") {
    rc = run_mg_benchmark(cfg);
  } else if (cfg.mode == "reversibility" || cfg.mode == "run") {
    std::vector<double> U0;
    if (!cfg.load_file.empty()) {
      size_t n_dbl = 4 * (size_t)cfg.X[0] * cfg.X[1] * cfg.X[2] * cfg.X[3] * 18;
      U0.resize(n_dbl);
      FILE *f = fopen(cfg.load_file.c_str(), "rb");
      if (!f || fread(U0.data(), sizeof(double), n_dbl, f) != n_dbl) {
        fprintf(stderr, "FATAL: failed loading %s\n", cfg.load_file.c_str());
        endQuda();
        return 1;
      }
      fclose(f);
    } else {
      init_gauge_field(U0, cfg.X, cfg.init_kind, cfg.init_amp, cfg.seed);
    }

    PathAEngine eng(cfg);
    eng.init_fields(U0);
    if (cfg.use_mg) eng.setup_multigrid();

    if (cfg.mode == "reversibility") {
      double plaq0 = 0.0, rect0 = 0.0;
      symanzik_gauge_action(U0, cfg.X, cfg.beta, cfg.c0, cfg.c1, &plaq0, &rect0);
      printf("PATH_A_REV_START dims=%dx%dx%dx%d beta=%.3f kappa=%.5f csw=%.2f n_stout=%d rho=%.3f hb_mu=%.3f use_mg=%d plaq=%.6f rect=%.6f\n",
             cfg.X[0], cfg.X[1], cfg.X[2], cfg.X[3], cfg.beta, cfg.kappa, cfg.c_sw,
             cfg.n_stout, cfg.stout_rho, cfg.hb_mu, (int)cfg.use_mg, plaq0, rect0);

      eng.stats.reset();
      double tf0 = now_sec();
      double dH_fwd = eng.run_trajectory(cfg.seed, false);
      double fwd_sec = now_sec() - tf0;
      std::vector<double> U_fwd;
      eng.copy_device_to_host_gauge(*eng.d_U_thin, U_fwd);
      double fwd_sq = 0.0;
      for (size_t i = 0; i < U0.size(); i++) { double d = U_fwd[i] - U0[i]; fwd_sq += d * d; }
      double fwd_rms = std::sqrt(fwd_sq / (double)(4 * eng.V));
      TimingStats st_fwd = eng.stats;

      eng.negate_mom_resident();
      double tb0 = now_sec();
      double dH_bwd = eng.run_trajectory(cfg.seed, true);
      double bwd_sec = now_sec() - tb0;
      std::vector<double> U_back;
      eng.copy_device_to_host_gauge(*eng.d_U_thin, U_back);
      double rev_sq = 0.0, rev_max = 0.0;
      for (size_t i = 0; i < U0.size(); i++) {
        double d = U_back[i] - U0[i];
        rev_sq += d * d;
        rev_max = std::max(rev_max, std::fabs(d));
      }
      double rev_rms = std::sqrt(rev_sq / (double)(4 * eng.V));
      double dH_rt = dH_fwd + dH_bwd;
      bool pass = std::isfinite(dH_rt) && std::fabs(dH_rt) < 0.05 && rev_rms < 1e-6;
      printf("PATH_A_REV_RESULT passed=%d fwd_sec=%.2f bwd_sec=%.2f dH_fwd=%+.6e dH_bwd=%+.6e dH_roundtrip=%+.3e "
             "fwd_link_rms=%.4e rev_link_rms=%.3e rev_link_max=%.3e\n",
             (int)pass, fwd_sec, bwd_sec, dH_fwd, dH_bwd, dH_rt, fwd_rms, rev_rms, rev_max);
      printf("PATH_A_TIMING_FWD gauge=%.2fs stout_fwd=%.2fs stout_bwd=%.2fs clov_ref=%.2fs mg_upd=%.2fs "
             "heavy=%.2fs(%lld/%d) light=%.2fs(%lld/%d) force=%.2fs\n",
             st_fwd.t_gauge, st_fwd.t_stout_fwd, st_fwd.t_stout_bwd, st_fwd.t_clover_refresh,
             st_fwd.t_mg_update, st_fwd.t_heavy_solve, st_fwd.iters_heavy, st_fwd.solves_heavy,
             st_fwd.t_light_solve, st_fwd.iters_light, st_fwd.solves_light, st_fwd.t_ferm_force);
      rc = pass ? 0 : 1;
    } else {
      // Run N trajectories with GPU-resident Metropolis accept/reject & SU(3) audit
      std::mt19937_64 acc_rng(cfg.seed + 314159ULL);
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      int n_acc = 0;
      double p0 = 0.0, r0 = 0.0;
      eng.compute_symanzik_action(&p0, &r0);
      printf("PATH_A_RUN_START dims=%dx%dx%dx%d beta=%.3f kappa=%.5f csw=%.2f n_stout=%d rho=%.3f hb_mu=%.3f "
             "tau=%.2f steps=%d/%d/%d use_mg=%d plaq=%.6f rect=%.6f\n",
             cfg.X[0], cfg.X[1], cfg.X[2], cfg.X[3], cfg.beta, cfg.kappa, cfg.c_sw,
             cfg.n_stout, cfg.stout_rho, cfg.hb_mu, cfg.tau, cfg.n_out, cfg.n_mid, cfg.n_in,
             (int)cfg.use_mg, p0, r0);

      for (int tr = 1; tr <= cfg.n_trajs; tr++) {
        eng.stats.reset();
        double t0 = now_sec();
        bool do_mg_ref = (cfg.use_mg && cfg.mg_refresh > 0 && tr > 1 && ((tr - 1) % cfg.mg_refresh == 0));
        double dH = eng.run_trajectory(cfg.seed + (uint64_t)tr * 10007ULL, false, do_mg_ref);
        double dt = now_sec() - t0;

        bool accepted = std::isfinite(dH) && (dH <= 0.0 || u01(acc_rng) < std::exp(-dH));
        if (accepted) {
          n_acc++;
          eng.d_U_thin_saved->copy(*eng.d_U_thin);
        } else {
          eng.d_U_thin->copy(*eng.d_U_thin_saved);
          eng.thin_ver++;
          eng.sync_smeared_and_clover();
        }
        double plaq = 0.0, rect = 0.0;
        eng.compute_symanzik_action(&plaq, &rect);
        double max_u = 0.0, max_d = 0.0;
        path_a_gpu::check_su3_errors(eng.d_stout_milc[0]->data<const double *>(), 4 * eng.V, &max_u, &max_d);
        const auto &st = eng.stats;
        printf("[pathA] traj=%3d acc=%d (%5.1f%%) dH=%+8.4f plaq=%.6f rect=%.6f u_err=%.1e det_err=%.1e t=%6.2fs | "
               "gauge=%.2f stout=%.2f+%.2f clov=%.2f mg=%.2f heavy=%.2f(%lld) light=%.2f(%lld) force=%.2f\n",
               tr, (int)accepted, 100.0 * n_acc / tr, dH, plaq, rect, max_u, max_d, dt,
               st.t_gauge, st.t_stout_fwd, st.t_stout_bwd, st.t_clover_refresh, st.t_mg_update,
               st.t_heavy_solve, st.iters_heavy, st.t_light_solve, st.iters_light, st.t_ferm_force);
        fflush(stdout);
      }
    }
  }

  destroyHMCQuda();
  endQuda();
  return rc;
}
