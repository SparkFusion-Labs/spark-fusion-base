#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <blas_quda.h>
#include <color_spinor_field.h>
#include <dirac_quda.h>
#include <gauge_field.h>
#include <gauge_path_quda.h>
#include <gauge_tools.h>
#include <gauge_update_quda.h>
#include <hmc_quda.h>
#include <invert_quda.h>
#include <malloc_quda.h>
#include <momentum.h>
#include <quda.h>
#include <quda_internal.h>
#include <timer.h>
#include "command_line_params.h"
#include "gauge_utils.h"
#include "host_utils.h"
#include "util_quda.h"

extern quda::GaugeField *gaugePrecise;
extern quda::GaugeField *extendedGaugeResident;
extern quda::GaugeField momResident;
void updateExtendedGaugeResident(bool new_gauge, const quda::lat_dim_t &R, quda::TimeProfile &profile,
                                 bool redundant_comms = false, QudaReconstructType recon = QUDA_RECONSTRUCT_INVALID);

namespace quda {
  void hmcRefreshResidentGaugeState(QudaInvertParam &inv_param);
  void setHMCBaseSeed(unsigned long long seed);
  double hmcMetropolisUniform();
  void integratorResetCGStats();
  void integratorBumpCGStats(int iters);
  int integratorCGIters();
  int integratorCGSolves();
  void setExtendedGaugeReconOverride(QudaReconstructType recon);
} // namespace quda

// 2-timescale Sexton-Weingarten nested Omelyan trajectory (outer: fermion, inner: Wilson gauge)
static double run_sw_omelyan_trajectory(QudaHMCParam &hp, QudaGaugeParam &gp, QudaInvertParam &ip_base,
                                        int n_inner_steps, double force_tol, int chrono_dim) {
  using namespace quda;
  integratorResetCGStats();

  if (!gaugePrecise) {
    fprintf(stderr, "FATAL: gaugePrecise is null\n");
    return std::numeric_limits<double>::quiet_NaN();
  }

  // 1. Momentum: generate Gaussian or reuse resident
  if (hp.generate_momentum) {
    if (momResident.empty()) {
      GaugeFieldParam mParam(gp, nullptr, QUDA_ASQTAD_MOM_LINKS);
      mParam.location = QUDA_CUDA_FIELD_LOCATION;
      mParam.create = QUDA_ZERO_FIELD_CREATE;
      mParam.reconstruct = QUDA_RECONSTRUCT_10;
      mParam.anisotropy = 1.0;
      mParam.setPrecision(gp.cuda_prec, true);
      momResident = GaugeField(mParam);
    }
    unsigned long long seed = hp.momentum_seed;
    setHMCBaseSeed(seed);
    gaugeGauss(momResident, getHMCGaugeRNG(momResident), 1.0);
  }
  if (momResident.empty()) {
    fprintf(stderr, "FATAL: momResident is empty\n");
    return std::numeric_limits<double>::quiet_NaN();
  }

  // 2. Pseudofermion: generate or reuse
  ColorSpinorField phi;
  if (hp.reuse_pseudofermion && getStoredPhi()) {
    phi = *getStoredPhi();
  } else {
    setHMCBaseSeed(hp.momentum_seed);
    phi = generateEOPseudofermion(ip_base, getHMCSpinorRNG(ip_base));
    setStoredPhi(phi);
  }

  // Wilson plaquette gauge force paths (6 staples per direction, length 3)
  static bool paths_ready = false;
  static int *path_storage[4][6];
  static int **input_paths[4];
  static std::vector<int> path_length_v(6, 3);
  static std::vector<double> path_coeff_v(6, 1.0);
  static std::vector<int **> input_path_v(4, nullptr);
  if (!paths_ready) {
    for (int dir = 0; dir < 4; dir++) {
      input_paths[dir] = path_storage[dir];
      int idx = 0;
      for (int i = 0; i < 4; i++) {
        if (i == dir) continue;
        int opp_dir = 7 - dir;
        int opp_i = 7 - i;
        path_storage[dir][idx] = new int[3]{i, opp_dir, opp_i};
        idx++;
        path_storage[dir][idx] = new int[3]{opp_i, opp_dir, i};
        idx++;
      }
      input_path_v[dir] = input_paths[dir];
    }
    paths_ready = true;
  }

  lat_dim_t R_shell;
  for (int d = 0; d < 4; d++) R_shell[d] = (d == 0 ? 2 : 1) * commDimPartitioned(d);

  auto gauge_kick = [&](double dt) {
    updateExtendedGaugeResident(false, R_shell, getProfile());
    double eb3 = dt * hp.beta / 3.0;
    gaugeForce(momResident, *extendedGaugeResident, eb3, input_path_v, path_length_v, path_coeff_v, 6, 4);
  };

  auto gauge_drift_fast = [&](double dt) {
    GaugeFieldParam gParam(*gaugePrecise);
    gParam.create = QUDA_NULL_FIELD_CREATE;
    GaugeField u_out(gParam);
    updateGaugeField(u_out, dt, *gaugePrecise, momResident, false, true);
    gaugePrecise->copy(u_out);
    gaugePrecise->exchangeGhost();
    updateExtendedGaugeResident(true, R_shell, getProfile());
  };

  const double lam_in = 0.1931833275037836;
  auto inner_gauge_omelyan = [&](double dt_total) {
    const double hin = dt_total / (double)n_inner_steps;
    gauge_kick(lam_in * hin);
    for (int k = 0; k < n_inner_steps; k++) {
      gauge_drift_fast(0.5 * hin);
      gauge_kick((1.0 - 2.0 * lam_in) * hin);
      gauge_drift_fast(0.5 * hin);
      gauge_kick((k < n_inner_steps - 1) ? 2.0 * lam_in * hin : lam_in * hin);
    }
    // Sync sloppy/precondition gauge copies once before the next fermion solve
    hmcRefreshResidentGaugeState(ip_base);
  };

  auto fermion_solve = [&](double tol_use) -> ColorSpinorField {
    QudaInvertParam ip = ip_base;
    ip.tol = tol_use;
    ip.solve_type = QUDA_NORMOP_PC_SOLVE;
    ip.solution_type = QUDA_MATPCDAG_MATPC_SOLUTION;
    if (chrono_dim > 0) {
      ip.chrono_make_resident = 1;
      ip.chrono_use_resident = 1;
      ip.chrono_max_dim = chrono_dim;
      ip.chrono_index = 0;
      ip.chrono_replace_last = 0;
      ip.chrono_precision = QUDA_DOUBLE_PRECISION;
      ip.use_init_guess = QUDA_USE_INIT_GUESS_YES;
    } else {
      ip.chrono_make_resident = 0;
      ip.chrono_use_resident = 0;
      ip.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    }

    Dirac *dirac = nullptr, *diracSloppy = nullptr, *diracPre = nullptr, *diracEig = nullptr;
    createDiracWithEig(dirac, diracSloppy, diracPre, diracEig, ip, true, false);

    ColorSpinorParam csParam(phi);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    std::vector<ColorSpinorField> x(1, csParam);
    std::vector<ColorSpinorField> b(1, ColorSpinorField(phi));

    solve(x, b, *dirac, *diracSloppy, *diracPre, *diracEig, ip);
    integratorBumpCGStats(ip.iter);

    delete dirac;
    delete diracSloppy;
    if (diracPre != diracSloppy) delete diracPre;
    if (diracEig != diracPre) delete diracEig;
    return std::move(x[0]);
  };

  const int n_out = hp.n_steps;
  const double h = hp.tau / (double)n_out;
  const double lam_out = hp.omelyan_lambda;
  const double f_tol = (force_tol > 0.0) ? force_tol : ip_base.tol;

  // 3. Initial Hamiltonian + first fermion kick reuse exact x0 at U(0)
  double kin_init = computeMomAction(momResident);
  double gauge_init = computeGaugeActionHMC(hp.beta);
  ColorSpinorField x0 = fermion_solve(ip_base.tol);
  double ferm_init = blas::cDotProduct(phi, x0).real();
  double H_init = kin_init + gauge_init + ferm_init;
  logQuda(QUDA_SUMMARIZE, "hmcTrajectoryQuda: H_init = %e (kinetic=%e, gauge=%e, fermion=%e)\n",
          H_init, kin_init, gauge_init, ferm_init);

  // First outer fermion kick K_f(lam_out * h)
  computeEOFermionForce(momResident, x0, ip_base, lam_out * h);

  // 4. Outer Omelyan loop on fermion force, inner Omelyan on gauge force
  ColorSpinorField x_last;
  for (int s = 0; s < n_out; s++) {
    inner_gauge_omelyan(0.5 * h);
    {
      ColorSpinorField xm = fermion_solve(f_tol);
      computeEOFermionForce(momResident, xm, ip_base, (1.0 - 2.0 * lam_out) * h);
    }
    inner_gauge_omelyan(0.5 * h);
    if (s < n_out - 1) {
      ColorSpinorField xb = fermion_solve(f_tol);
      computeEOFermionForce(momResident, xb, ip_base, 2.0 * lam_out * h);
    } else {
      // Final kick at U(tau) uses exact endpoint tol and is reused for H_final
      x_last = fermion_solve(ip_base.tol);
      computeEOFermionForce(momResident, x_last, ip_base, lam_out * h);
    }
  }

  // 5. Final Hamiltonian
  double kin_final = computeMomAction(momResident);
  double gauge_final = computeGaugeActionHMC(hp.beta);
  double ferm_final = blas::cDotProduct(phi, x_last).real();
  double H_final = kin_final + gauge_final + ferm_final;
  double dH = H_final - H_init;
  logQuda(QUDA_SUMMARIZE, "hmcTrajectoryQuda: H_final = %e (kinetic=%e, gauge=%e, fermion=%e), dH = %e\n",
          H_final, kin_final, gauge_final, ferm_final, dH);
  return dH;
}

static std::unique_ptr<quda::ColorSpinorField> g_hb_phi1;
static std::unique_ptr<quda::ColorSpinorField> g_hb_phi2;

static void release_hasenbusch_state() {
  g_hb_phi1.reset();
  g_hb_phi2.reset();
}

// 2-level Hasenbusch mass-preconditioned 3-timescale nested Omelyan trajectory
// Exact action: det(D^dag D) = det(D1^dag D1) * det(D1^{-1} D^dag D D1^{-dag})
// Outer (n_steps): Hasenbusch ratio (kappa / hb_kappa)
// Middle (n_mid_steps per outer half-step): Heavy Wilson (hb_kappa)
// Inner (n_inner_steps per middle half-step): Pure Wilson plaquette gauge
static double run_hasenbusch_trajectory(QudaHMCParam &hp, QudaGaugeParam &gp, QudaInvertParam &ip_base,
                                        double hb_kappa, int n_mid_steps, int n_inner_steps,
                                        double force_tol, int chrono_dim) {
  using namespace quda;
  integratorResetCGStats();

  if (!gaugePrecise) {
    fprintf(stderr, "FATAL: gaugePrecise is null\n");
    return std::numeric_limits<double>::quiet_NaN();
  }

  // 1. Momentum: generate Gaussian or reuse resident
  if (hp.generate_momentum) {
    if (momResident.empty()) {
      GaugeFieldParam mParam(gp, nullptr, QUDA_ASQTAD_MOM_LINKS);
      mParam.location = QUDA_CUDA_FIELD_LOCATION;
      mParam.create = QUDA_ZERO_FIELD_CREATE;
      mParam.reconstruct = QUDA_RECONSTRUCT_10;
      mParam.anisotropy = 1.0;
      mParam.setPrecision(gp.cuda_prec, true);
      momResident = GaugeField(mParam);
    }
    setHMCBaseSeed(hp.momentum_seed);
    gaugeGauss(momResident, getHMCGaugeRNG(momResident), 1.0);
  }
  if (momResident.empty()) {
    fprintf(stderr, "FATAL: momResident is empty\n");
    return std::numeric_limits<double>::quiet_NaN();
  }

  QudaInvertParam ip1_base = ip_base;
  ip1_base.kappa = hb_kappa;
  ip1_base.mass = 0.5 / hb_kappa - 4.0;

  auto solve_normal = [&](const QudaInvertParam &ip_tmpl, const ColorSpinorField &rhs,
                          double tol_use, int c_idx, bool use_chrono) -> ColorSpinorField {
    QudaInvertParam ip = ip_tmpl;
    ip.tol = tol_use;
    ip.solve_type = QUDA_NORMOP_PC_SOLVE;
    ip.solution_type = QUDA_MATPCDAG_MATPC_SOLUTION;
    if (use_chrono && chrono_dim > 0) {
      ip.chrono_make_resident = 1;
      ip.chrono_use_resident = 1;
      ip.chrono_max_dim = chrono_dim;
      ip.chrono_index = c_idx;
      ip.chrono_replace_last = 0;
      ip.chrono_precision = QUDA_DOUBLE_PRECISION;
      ip.use_init_guess = QUDA_USE_INIT_GUESS_YES;
    } else {
      ip.chrono_make_resident = 0;
      ip.chrono_use_resident = 0;
      ip.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    }

    Dirac *dirac = nullptr, *diracSloppy = nullptr, *diracPre = nullptr, *diracEig = nullptr;
    createDiracWithEig(dirac, diracSloppy, diracPre, diracEig, ip, true, false);

    ColorSpinorParam csParam(rhs);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    std::vector<ColorSpinorField> x(1, csParam);
    std::vector<ColorSpinorField> b(1, ColorSpinorField(rhs));

    solve(x, b, *dirac, *diracSloppy, *diracPre, *diracEig, ip);
    integratorBumpCGStats(ip.iter);

    delete dirac;
    delete diracSloppy;
    if (diracPre != diracSloppy) delete diracPre;
    if (diracEig != diracPre) delete diracEig;
    return std::move(x[0]);
  };

  auto apply_dirac_op = [&](const QudaInvertParam &ip_tmpl, const ColorSpinorField &in, bool dagger) -> ColorSpinorField {
    QudaInvertParam ip = ip_tmpl;
    DiracParam dp;
    setDiracParam(dp, &ip, true);
    Dirac *d = Dirac::create(dp);
    ColorSpinorParam csParam(in);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    ColorSpinorField out(csParam);
    if (dagger) d->Mdag(out, in);
    else d->M(out, in);
    delete d;
    return out;
  };

  // 2. Pseudofermions: phi1 = D1^dag eta1, phi2 = (D1^dag)^{-1} D^dag eta2 = D1 (D1^dag D1)^{-1} D^dag eta2
  ColorSpinorField phi1, phi2;
  double eta1_n2 = -1.0, eta2_n2 = -1.0;
  if (hp.reuse_pseudofermion && g_hb_phi1 && g_hb_phi2) {
    phi1 = *g_hb_phi1;
    phi2 = *g_hb_phi2;
  } else {
    setHMCBaseSeed(hp.momentum_seed);
    RNG &srng = getHMCSpinorRNG(ip_base);

    ColorSpinorParam csParam(nullptr, ip_base, gaugePrecise->X(), true, QUDA_CUDA_FIELD_LOCATION);
    csParam.create = QUDA_ZERO_FIELD_CREATE;
    csParam.setPrecision(gaugePrecise->Precision());
    csParam.fieldOrder = QUDA_NATIVE_FIELD_ORDER;
    csParam.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;

    ColorSpinorField eta1(csParam);
    spinorNoise(eta1, srng, QUDA_NOISE_GAUSS);
    eta1_n2 = blas::norm2(eta1);
    phi1 = apply_dirac_op(ip1_base, eta1, true);

    ColorSpinorField eta2(csParam);
    spinorNoise(eta2, srng, QUDA_NOISE_GAUSS);
    eta2_n2 = blas::norm2(eta2);
    ColorSpinorField w = apply_dirac_op(ip_base, eta2, true); // w = D^dag eta2
    // Solve (D1^dag D1) z = w at tight tol, then phi2 = D1 z so D1^dag phi2 = D^dag eta2
    ColorSpinorField z = solve_normal(ip1_base, w, ip_base.tol, 0, false);
    phi2 = apply_dirac_op(ip1_base, z, false);

    g_hb_phi1 = std::make_unique<ColorSpinorField>(phi1);
    g_hb_phi2 = std::make_unique<ColorSpinorField>(phi2);
  }

  // Exact Hasenbusch ratio force:
  // S_f2 = phi2^dag D1 (D^dag D)^{-1} D1^dag phi2, x2 = (D^dag D)^{-1} D1^dag phi2
  // dS_f2 = -2 Re[ (D x2 - (hb_kappa/kappa)^2 phi2)^dag (dD) x2 ]
  auto compute_hb_ratio_force = [&](GaugeField &mom, const ColorSpinorField &x2, double dt) {
    double kap = ip_base.kappa;
    double kap2 = kap * kap;
    double alpha = (hb_kappa * hb_kappa) / kap2;

    QudaInvertParam fip = ip_base;
    DiracParam dp;
    setDiracParam(dp, &fip, true);
    Dirac *dirac = Dirac::create(dp);

    ColorSpinorParam fullParam(x2);
    fullParam.siteSubset = QUDA_FULL_SITE_SUBSET;
    fullParam.x[0] *= 2;
    fullParam.create = QUDA_NULL_FIELD_CREATE;
    ColorSpinorField psi_full(fullParam);
    ColorSpinorField chi_full(fullParam);

    ColorSpinorParam parityParam(x2);
    parityParam.create = QUDA_NULL_FIELD_CREATE;
    ColorSpinorField y_even(parityParam);

    psi_full[QUDA_EVEN_PARITY] = x2;
    dirac->Dslash(psi_full[QUDA_ODD_PARITY], x2, QUDA_ODD_PARITY);
    dirac->DslashXpay(y_even, psi_full[QUDA_ODD_PARITY], QUDA_EVEN_PARITY, x2, -kap2);
    blas::axpy(-alpha, const_cast<ColorSpinorField &>(phi2), y_even);
    chi_full[QUDA_EVEN_PARITY] = y_even;
    dirac->Dagger(QUDA_DAG_YES);
    dirac->Dslash(chi_full[QUDA_ODD_PARITY], y_even, QUDA_ODD_PARITY);
    dirac->Dagger(QUDA_DAG_NO);

    GaugeFieldParam fParam(mom);
    fParam.link_type = QUDA_GENERAL_LINKS;
    fParam.reconstruct = QUDA_RECONSTRUCT_NO;
    fParam.create = QUDA_ZERO_FIELD_CREATE;
    fParam.setPrecision(fParam.Precision(), true);
    GaugeField force(fParam);

    computeCloverOprod(force, *gaugePrecise, {chi_full}, {psi_full}, {2.0 * kap2});
    updateMomentum(mom, dt, force, "hb_ratio_fermion");
    delete dirac;
  };

  // Wilson plaquette gauge force paths
  static bool hb_paths_ready = false;
  static int *hb_path_storage[4][6];
  static int **hb_input_paths[4];
  static std::vector<int> hb_path_length_v(6, 3);
  static std::vector<double> hb_path_coeff_v(6, 1.0);
  static std::vector<int **> hb_input_path_v(4, nullptr);
  if (!hb_paths_ready) {
    for (int dir = 0; dir < 4; dir++) {
      hb_input_paths[dir] = hb_path_storage[dir];
      int idx = 0;
      for (int i = 0; i < 4; i++) {
        if (i == dir) continue;
        int opp_dir = 7 - dir;
        int opp_i = 7 - i;
        hb_path_storage[dir][idx] = new int[3]{i, opp_dir, opp_i};
        idx++;
        hb_path_storage[dir][idx] = new int[3]{opp_i, opp_dir, i};
        idx++;
      }
      hb_input_path_v[dir] = hb_input_paths[dir];
    }
    hb_paths_ready = true;
  }

  lat_dim_t R_shell;
  for (int d = 0; d < 4; d++) R_shell[d] = (d == 0 ? 2 : 1) * commDimPartitioned(d);

  int gauge_ver = 0;
  int cached_x1_ver = -1;
  ColorSpinorField cached_x1;

  GaugeFieldParam gTmpParam(*gaugePrecise);
  gTmpParam.create = QUDA_NULL_FIELD_CREATE;
  GaugeField u_tmp(gTmpParam);

  double t_light = 0.0, t_heavy = 0.0, t_gauge = 0.0, t_force = 0.0;
  auto now_s = []() { return std::chrono::steady_clock::now(); };
  auto dur_s = [](std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  };

  const bool single_gpu = !(commDimPartitioned(0) || commDimPartitioned(1) || commDimPartitioned(2) || commDimPartitioned(3));

  auto gauge_kick = [&](double dt) {
    auto t0 = now_s();
    double eb3 = dt * hp.beta / 3.0;
    if (single_gpu) {
      gaugeForce(momResident, *gaugePrecise, eb3, hb_input_path_v, hb_path_length_v, hb_path_coeff_v, 6, 4);
    } else {
      updateExtendedGaugeResident(false, R_shell, getProfile());
      gaugeForce(momResident, *extendedGaugeResident, eb3, hb_input_path_v, hb_path_length_v, hb_path_coeff_v, 6, 4);
    }
    t_gauge += dur_s(t0);
  };

  auto gauge_drift_fast = [&](double dt) {
    auto t0 = now_s();
    updateGaugeField(u_tmp, dt, *gaugePrecise, momResident, false, true);
    gaugePrecise->copy(u_tmp);
    if (!single_gpu) {
      gaugePrecise->exchangeGhost();
      updateExtendedGaugeResident(true, R_shell, getProfile());
    }
    gauge_ver++;
    t_gauge += dur_s(t0);
  };

  const double lam_in = 0.1931833275037836;
  const double lam_mid = 0.1931833275037836;
  const double lam_out = hp.omelyan_lambda;
  const double f_tol = (force_tol > 0.0) ? force_tol : ip_base.tol;

  auto inner_gauge_omelyan = [&](double dt_total) {
    const double hin = dt_total / (double)n_inner_steps;
    gauge_kick(lam_in * hin);
    for (int k = 0; k < n_inner_steps; k++) {
      gauge_drift_fast(0.5 * hin);
      gauge_kick((1.0 - 2.0 * lam_in) * hin);
      gauge_drift_fast(0.5 * hin);
      gauge_kick((k < n_inner_steps - 1) ? 2.0 * lam_in * hin : lam_in * hin);
    }
    auto t0 = now_s();
    hmcRefreshResidentGaugeState(ip_base);
    t_gauge += dur_s(t0);
  };

  auto heavy_kick = [&](double dt, double tol_use) {
    if (cached_x1_ver != gauge_ver) {
      auto t0 = now_s();
      cached_x1 = solve_normal(ip1_base, phi1, tol_use, 0, true);
      cached_x1_ver = gauge_ver;
      t_heavy += dur_s(t0);
    }
    auto t1 = now_s();
    computeEOFermionForce(momResident, cached_x1, ip1_base, dt);
    t_force += dur_s(t1);
  };

  auto mid_heavy_omelyan = [&](double dt_total, bool final_half_step) {
    const double hm = dt_total / (double)n_mid_steps;
    heavy_kick(lam_mid * hm, f_tol);
    for (int m = 0; m < n_mid_steps; m++) {
      inner_gauge_omelyan(0.5 * hm);
      heavy_kick((1.0 - 2.0 * lam_mid) * hm, f_tol);
      inner_gauge_omelyan(0.5 * hm);
      bool is_very_last = final_half_step && (m == n_mid_steps - 1);
      heavy_kick((m < n_mid_steps - 1) ? 2.0 * lam_mid * hm : lam_mid * hm,
                 is_very_last ? ip_base.tol : f_tol);
    }
  };

  auto ratio_solve_and_action = [&](double tol_use, ColorSpinorField &x2_out) -> double {
    auto t0 = now_s();
    ColorSpinorField rhs2 = apply_dirac_op(ip1_base, phi2, true); // D1^dag phi2
    x2_out = solve_normal(ip_base, rhs2, tol_use, 1, true);
    double act = blas::cDotProduct(rhs2, x2_out).real();
    t_light += dur_s(t0);
    return act;
  };

  const int n_out = hp.n_steps;
  const double h = hp.tau / (double)n_out;

  // 3. Initial Hamiltonian at U(0) — reuses x1 and x2 for the first kicks at U(0)!
  double kin_init = computeMomAction(momResident);
  double gauge_init = computeGaugeActionHMC(hp.beta);
  cached_x1 = solve_normal(ip1_base, phi1, ip_base.tol, 0, true);
  cached_x1_ver = gauge_ver;
  double sf1_init = blas::cDotProduct(phi1, cached_x1).real();
  ColorSpinorField x2_0;
  double sf2_init = ratio_solve_and_action(ip_base.tol, x2_0);
  double ferm_init = sf1_init + sf2_init;
  double H_init = kin_init + gauge_init + ferm_init;
  if (eta1_n2 > 0.0) {
    double rel1 = std::fabs(sf1_init - eta1_n2) / std::max(1.0, eta1_n2);
    double rel2 = std::fabs(sf2_init - eta2_n2) / std::max(1.0, eta2_n2);
    if (rel1 > 1e-8 || rel2 > 1e-8) {
      fprintf(stderr, "FATAL: Hasenbusch heatbath identity violation! rel1=%.3e rel2=%.3e\n", rel1, rel2);
      return std::numeric_limits<double>::quiet_NaN();
    }
  }
  logQuda(QUDA_SUMMARIZE, "hmcTrajectoryQuda: H_init = %e (kinetic=%e, gauge=%e, fermion=%e)\n",
          H_init, kin_init, gauge_init, ferm_init);

  // First outer ratio kick K_f2(lam_out * h) at U(0)
  compute_hb_ratio_force(momResident, x2_0, lam_out * h);

  // 4. Outer Omelyan on Hasenbusch ratio, middle on heavy Wilson, inner on Wilson gauge
  double sf2_final = 0.0;
  for (int s = 0; s < n_out; s++) {
    mid_heavy_omelyan(0.5 * h, false);
    {
      ColorSpinorField x2_m;
      ratio_solve_and_action(f_tol, x2_m);
      compute_hb_ratio_force(momResident, x2_m, (1.0 - 2.0 * lam_out) * h);
    }
    bool is_last_outer = (s == n_out - 1);
    mid_heavy_omelyan(0.5 * h, is_last_outer);
    if (!is_last_outer) {
      ColorSpinorField x2_b;
      ratio_solve_and_action(f_tol, x2_b);
      compute_hb_ratio_force(momResident, x2_b, 2.0 * lam_out * h);
    } else {
      ColorSpinorField x2_last;
      sf2_final = ratio_solve_and_action(ip_base.tol, x2_last);
      compute_hb_ratio_force(momResident, x2_last, lam_out * h);
    }
  }

  // 5. Final Hamiltonian at U(tau) — cached_x1 was just solved at ip_base.tol at U(tau)!
  double kin_final = computeMomAction(momResident);
  double gauge_final = computeGaugeActionHMC(hp.beta);
  double sf1_final = blas::cDotProduct(phi1, cached_x1).real();
  double ferm_final = sf1_final + sf2_final;
  double H_final = kin_final + gauge_final + ferm_final;
  double dH = H_final - H_init;
  logQuda(QUDA_SUMMARIZE, "hmcTrajectoryQuda: H_final = %e (kinetic=%e, gauge=%e, fermion=%e), dH = %e\n",
          H_final, kin_final, gauge_final, ferm_final, dH);
  if (std::getenv("HB_PROFILE")) {
    fprintf(stderr, "HB_TIMING light=%.2fs heavy=%.2fs gauge=%.2fs force=%.2fs\n", t_light, t_heavy, t_gauge, t_force);
  }
  return dH;
}

static volatile sig_atomic_t g_stop_requested = 0;
static void handle_signal(int) { g_stop_requested = 1; }

using cd = std::complex<double>;

struct Mat3 {
  cd e[3][3];
};

static inline Mat3 mat3_eye() {
  Mat3 m{};
  m.e[0][0] = m.e[1][1] = m.e[2][2] = cd(1.0, 0.0);
  return m;
}

static inline Mat3 mat3_load(const double *p, double sign = 1.0) {
  Mat3 m;
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) {
      int k = 2 * (r * 3 + c);
      m.e[r][c] = cd(sign * p[k], sign * p[k + 1]);
    }
  return m;
}

static inline void mat3_store(double *p, const Mat3 &m, double sign = 1.0) {
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) {
      int k = 2 * (r * 3 + c);
      p[k] = sign * m.e[r][c].real();
      p[k + 1] = sign * m.e[r][c].imag();
    }
}

static inline Mat3 mat3_mul(const Mat3 &a, const Mat3 &b) {
  Mat3 o{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      cd s(0.0, 0.0);
      for (int k = 0; k < 3; k++) s += a.e[i][k] * b.e[k][j];
      o.e[i][j] = s;
    }
  return o;
}

static inline Mat3 mat3_mul_dag(const Mat3 &a, const Mat3 &b) {
  Mat3 o{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      cd s(0.0, 0.0);
      for (int k = 0; k < 3; k++) s += a.e[i][k] * std::conj(b.e[j][k]);
      o.e[i][j] = s;
    }
  return o;
}

static inline Mat3 mat3_dag_mul(const Mat3 &a, const Mat3 &b) {
  Mat3 o{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      cd s(0.0, 0.0);
      for (int k = 0; k < 3; k++) s += std::conj(a.e[k][i]) * b.e[k][j];
      o.e[i][j] = s;
    }
  return o;
}

static inline Mat3 mat3_add(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o.e[i][j] = a.e[i][j] + b.e[i][j];
  return o;
}

static inline cd mat3_trace(const Mat3 &a) { return a.e[0][0] + a.e[1][1] + a.e[2][2]; }

static inline Mat3 mat3_project_su3(const Mat3 &in) {
  Mat3 m = in;
  // Normalize row 0
  double n0 = 0.0;
  for (int c = 0; c < 3; c++) n0 += std::norm(m.e[0][c]);
  n0 = 1.0 / std::sqrt(n0);
  for (int c = 0; c < 3; c++) m.e[0][c] *= n0;
  // Orthogonalize row 1 against row 0
  cd dot(0.0, 0.0);
  for (int c = 0; c < 3; c++) dot += std::conj(m.e[0][c]) * m.e[1][c];
  for (int c = 0; c < 3; c++) m.e[1][c] -= dot * m.e[0][c];
  double n1 = 0.0;
  for (int c = 0; c < 3; c++) n1 += std::norm(m.e[1][c]);
  n1 = 1.0 / std::sqrt(n1);
  for (int c = 0; c < 3; c++) m.e[1][c] *= n1;
  // Row 2 = conj(row0 x row1)
  m.e[2][0] = std::conj(m.e[0][1] * m.e[1][2] - m.e[0][2] * m.e[1][1]);
  m.e[2][1] = std::conj(m.e[0][2] * m.e[1][0] - m.e[0][0] * m.e[1][2]);
  m.e[2][2] = std::conj(m.e[0][0] * m.e[1][1] - m.e[0][1] * m.e[1][0]);
  return m;
}

static inline Mat3 random_haar_su3(std::mt19937_64 &rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  Mat3 z;
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) z.e[r][c] = cd(nd(rng), nd(rng));
  // Gram-Schmidt QR with diagonal phase fix for exact Haar measure
  Mat3 q = mat3_project_su3(z);
  return q;
}

static inline size_t qdp_offset(int dir, int x, int y, int z, int t, const int X[4], size_t V, size_t Vh) {
  size_t lex = (size_t)x + (size_t)X[0] * ((size_t)y + (size_t)X[1] * ((size_t)z + (size_t)X[2] * (size_t)t));
  size_t parity = (size_t)((x + y + z + t) & 1);
  size_t cb = lex >> 1;
  return (size_t)dir * V + parity * Vh + cb;
}

static inline double bc_sign_for(int dir, int t, const int X[4], bool anti_periodic) {
  return (anti_periodic && dir == 3 && t == X[3] - 1) ? -1.0 : 1.0;
}

// Kennedy-Pendleton SU(2) heatbath draw: P(a0) ~ sqrt(1 - a0^2) exp(alpha * a0)
static inline void kp_su2_heatbath(double alpha, std::mt19937_64 &rng, double &a0, double &a1, double &a2, double &a3) {
  std::uniform_real_distribution<double> ud(0.0, 1.0);
  if (alpha < 1e-12) {
    // Uniform on S^3
    std::normal_distribution<double> nd(0.0, 1.0);
    a0 = nd(rng);
    a1 = nd(rng);
    a2 = nd(rng);
    a3 = nd(rng);
    double inv = 1.0 / std::sqrt(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
    a0 *= inv;
    a1 *= inv;
    a2 *= inv;
    a3 *= inv;
    return;
  }
  double delta = 0.0;
  for (;;) {
    double r1 = std::max(ud(rng), 1e-16);
    double r2 = std::max(ud(rng), 1e-16);
    double r3 = ud(rng);
    double c = std::cos(2.0 * M_PI * r3);
    delta = -(std::log(r1) + c * c * std::log(r2)) / alpha;
    if (delta > 2.0) continue;
    double r4 = ud(rng);
    if (r4 * r4 <= 1.0 - 0.5 * delta) break;
  }
  a0 = 1.0 - delta;
  double r_sin = std::sqrt(std::max(0.0, 1.0 - a0 * a0));
  double cos_th = 2.0 * ud(rng) - 1.0;
  double sin_th = std::sqrt(std::max(0.0, 1.0 - cos_th * cos_th));
  double phi = 2.0 * M_PI * ud(rng);
  a1 = r_sin * sin_th * std::cos(phi);
  a2 = r_sin * sin_th * std::sin(phi);
  a3 = r_sin * cos_th;
}

// Cabibbo-Marinari SU(3) pure-gauge heatbath sweep on host QDP buffer (stores physical SU(3) without APBC sign)
static void su3_heatbath_sweeps(double *buf, const int X[4], double beta, int n_sweeps, unsigned long long seed) {
  const size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  const size_t Vh = V / 2;
  const int sub_i[3] = {0, 0, 1};
  const int sub_j[3] = {1, 2, 2};

  // Pre-seed per-thread RNGs deterministically
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = omp_get_max_threads();
#endif
  std::vector<std::mt19937_64> rngs(max_threads);
  for (int t = 0; t < max_threads; t++) rngs[t].seed(seed + 104729ULL * (unsigned long long)(t + 1));

  for (int sweep = 0; sweep < n_sweeps; sweep++) {
    for (int dir = 0; dir < 4; dir++) {
      for (int parity = 0; parity < 2; parity++) {
#pragma omp parallel for schedule(static)
        for (size_t cb = 0; cb < Vh; cb++) {
          int tid = 0;
#ifdef _OPENMP
          tid = omp_get_thread_num();
#endif
          auto &rng = rngs[tid];
          size_t lex = 2 * cb;
          int x0 = (int)(lex % X[0]);
          int y = (int)((lex / X[0]) % X[1]);
          int z = (int)((lex / ((size_t)X[0] * X[1])) % X[2]);
          int t = (int)(lex / ((size_t)X[0] * X[1] * X[2]));
          int x = (x0 & ~1) + ((y + z + t + parity) & 1);
          int c[4] = {x, y, z, t};

          // Compute sum of 6 staples A_mu(x) such that S_g ~ -(beta/3) Re Tr(U_mu(x) * A)
          Mat3 staple{};
          int cp[4] = {c[0], c[1], c[2], c[3]};
          cp[dir] = (cp[dir] + 1) % X[dir];
          for (int nu = 0; nu < 4; nu++) {
            if (nu == dir) continue;
            // Forward staple: U_nu(x+mu) * U_mu^\dag(x+nu) * U_nu^\dag(x)
            int cnu[4] = {c[0], c[1], c[2], c[3]};
            cnu[nu] = (cnu[nu] + 1) % X[nu];
            Mat3 u1 = mat3_load(buf + 18 * qdp_offset(nu, cp[0], cp[1], cp[2], cp[3], X, V, Vh));
            Mat3 u2 = mat3_load(buf + 18 * qdp_offset(dir, cnu[0], cnu[1], cnu[2], cnu[3], X, V, Vh));
            Mat3 u3 = mat3_load(buf + 18 * qdp_offset(nu, c[0], c[1], c[2], c[3], X, V, Vh));
            staple = mat3_add(staple, mat3_mul_dag(mat3_mul_dag(u1, u2), u3));

            // Backward staple: U_nu^\dag(x+mu-nu) * U_mu^\dag(x-nu) * U_nu(x-nu)
            int cmnu[4] = {c[0], c[1], c[2], c[3]};
            cmnu[nu] = (cmnu[nu] + X[nu] - 1) % X[nu];
            int cpmnu[4] = {cp[0], cp[1], cp[2], cp[3]};
            cpmnu[nu] = (cpmnu[nu] + X[nu] - 1) % X[nu];
            Mat3 b1 = mat3_load(buf + 18 * qdp_offset(nu, cpmnu[0], cpmnu[1], cpmnu[2], cpmnu[3], X, V, Vh));
            Mat3 b2 = mat3_load(buf + 18 * qdp_offset(dir, cmnu[0], cmnu[1], cmnu[2], cmnu[3], X, V, Vh));
            Mat3 b3 = mat3_load(buf + 18 * qdp_offset(nu, cmnu[0], cmnu[1], cmnu[2], cmnu[3], X, V, Vh));
            staple = mat3_add(staple, mat3_mul(mat3_dag_mul(b1, mat3_dag_mul(b2, mat3_eye())), b3));
          }

          size_t off = (size_t)dir * V + (size_t)parity * Vh + cb;
          Mat3 U = mat3_load(buf + 18 * off);
          for (int s = 0; s < 3; s++) {
            int p = sub_i[s], q = sub_j[s];
            Mat3 W = mat3_mul(U, staple);
            // Project 2x2 subblock of W onto a_0 I + i a . sigma
            double w0 = W.e[p][p].real() + W.e[q][q].real();
            double w1 = W.e[p][q].imag() + W.e[q][p].imag();
            double w2 = W.e[p][q].real() - W.e[q][p].real();
            double w3 = W.e[p][p].imag() - W.e[q][q].imag();
            double k = std::sqrt(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3);
            if (k < 1e-14) continue;
            // Normalized V = (w0 I + i w . sigma) / k  => W_2x2 = k V
            double v0 = w0 / k, v1 = w1 / k, v2 = w2 / k, v3 = w3 / k;
            // Draw X in SU(2) with weight exp((beta/3) * Re Tr(X W_2x2)) = exp((beta/3)*k * x0) since k = 2*sqrt(det W_2x2)
            double x0, x1, x2, x3;
            kp_su2_heatbath((beta / 3.0) * k, rng, x0, x1, x2, x3);
            // R = X * V^\dag (quaternion multiply: (x0, x) * (v0, -v))
            double r0 = x0 * v0 + x1 * v1 + x2 * v2 + x3 * v3;
            double r1 = -x0 * v1 + x1 * v0 - x2 * v3 + x3 * v2;
            double r2 = -x0 * v2 + x1 * v3 + x2 * v0 - x3 * v1;
            double r3 = -x0 * v3 - x1 * v2 + x2 * v1 + x3 * v0;
            cd Rpp(r0, r3), Rpq(r2, r1), Rqp(-r2, r1), Rqq(r0, -r3);
            // Left multiply U by embedded SU(2) matrix R
            for (int col = 0; col < 3; col++) {
              cd up = U.e[p][col], uq = U.e[q][col];
              U.e[p][col] = Rpp * up + Rpq * uq;
              U.e[q][col] = Rqp * up + Rqq * uq;
            }
          }
          U = mat3_project_su3(U);
          mat3_store(buf + 18 * off, U);
        }
      }
    }
  }
}

struct FullObservables {
  double plaquette = 0.0;
  double rectangle = 0.0;
  double plaquette_trace_squared = 0.0;
  double plaquette_imag = 0.0;
  double power[4][2] = {{0.0}};
  double su3_u_err = 0.0;
  double su3_det_err = 0.0;
};

// Computes the EXACT 12 full-volume observables matching field_fingerprint.py + SU(3) unitarity/det errors
static FullObservables compute_full_observables(const double *buf, const int X[4], bool anti_periodic) {
  const size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  const size_t Vh = V / 2;
  FullObservables out;

  double sum_plaq = 0.0, sum_rect = 0.0, sum_tr2 = 0.0, sum_imag = 0.0;
  double max_u_err = 0.0, max_det_err = 0.0;

  // 1D slice sums for exact low-momentum plaquette Fourier powers (axes 0..3)
  std::vector<double> slice_sum0(X[0], 0.0), slice_sum1(X[1], 0.0), slice_sum2(X[2], 0.0), slice_sum3(X[3], 0.0);
  int max_t = 1;
#ifdef _OPENMP
  max_t = omp_get_max_threads();
#endif
  std::vector<double> t_s0(max_t * X[0], 0.0), t_s1(max_t * X[1], 0.0), t_s2(max_t * X[2], 0.0), t_s3(max_t * X[3], 0.0);

#pragma omp parallel for collapse(2) reduction(+ : sum_plaq, sum_rect, sum_tr2, sum_imag) reduction(max : max_u_err, max_det_err)
  for (int t = 0; t < X[3]; t++) {
    for (int z = 0; z < X[2]; z++) {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      double *ls0 = &t_s0[tid * X[0]];
      double *ls1 = &t_s1[tid * X[1]];
      double *ls2 = &t_s2[tid * X[2]];
      double *ls3 = &t_s3[tid * X[3]];

      for (int y = 0; y < X[1]; y++) {
        for (int x = 0; x < X[0]; x++) {
          int c[4] = {x, y, z, t};
          Mat3 U_here[4];
          for (int d = 0; d < 4; d++) {
            double s = bc_sign_for(d, t, X, anti_periodic);
            U_here[d] = mat3_load(buf + 18 * qdp_offset(d, x, y, z, t, X, V, Vh), s);
            // SU(3) check
            for (int i = 0; i < 3; i++) {
              for (int j = 0; j < 3; j++) {
                cd dot(0.0, 0.0);
                for (int k = 0; k < 3; k++) dot += std::conj(U_here[d].e[k][i]) * U_here[d].e[k][j];
                double err = std::abs(dot - (i == j ? cd(1.0, 0.0) : cd(0.0, 0.0)));
                if (err > max_u_err) max_u_err = err;
              }
            }
            cd det = U_here[d].e[0][0] * (U_here[d].e[1][1] * U_here[d].e[2][2] - U_here[d].e[1][2] * U_here[d].e[2][1])
                   - U_here[d].e[0][1] * (U_here[d].e[1][0] * U_here[d].e[2][2] - U_here[d].e[1][2] * U_here[d].e[2][0])
                   + U_here[d].e[0][2] * (U_here[d].e[1][0] * U_here[d].e[2][1] - U_here[d].e[1][1] * U_here[d].e[2][0]);
            double derr = std::abs(det - cd(1.0, 0.0));
            if (derr > max_det_err) max_det_err = derr;
          }

          double loc_pl = 0.0, loc_im = 0.0, loc_tr2 = 0.0, loc_rect = 0.0;
          for (int mu = 0; mu < 4; mu++) {
            int cm[4] = {c[0], c[1], c[2], c[3]};
            cm[mu] = (cm[mu] + 1) % X[mu];
            int c2m[4] = {cm[0], cm[1], cm[2], cm[3]};
            c2m[mu] = (c2m[mu] + 1) % X[mu];

            Mat3 U_mu_xm = mat3_load(buf + 18 * qdp_offset(mu, cm[0], cm[1], cm[2], cm[3], X, V, Vh),
                                     bc_sign_for(mu, cm[3], X, anti_periodic));
            Mat3 U_mu_2 = mat3_mul(U_here[mu], U_mu_xm);

            for (int nu = mu + 1; nu < 4; nu++) {
              int cv[4] = {c[0], c[1], c[2], c[3]};
              cv[nu] = (cv[nu] + 1) % X[nu];
              int cmv[4] = {cm[0], cm[1], cm[2], cm[3]};
              cmv[nu] = (cmv[nu] + 1) % X[nu];

              Mat3 U_nu_xm = mat3_load(buf + 18 * qdp_offset(nu, cm[0], cm[1], cm[2], cm[3], X, V, Vh),
                                       bc_sign_for(nu, cm[3], X, anti_periodic));
              Mat3 U_mu_xv = mat3_load(buf + 18 * qdp_offset(mu, cv[0], cv[1], cv[2], cv[3], X, V, Vh),
                                       bc_sign_for(mu, cv[3], X, anti_periodic));

              // Plaquette: U_mu(x) U_nu(x+mu) U_mu^\dag(x+nu) U_nu^\dag(x)
              Mat3 P = mat3_mul_dag(mat3_mul_dag(mat3_mul(U_here[mu], U_nu_xm), U_mu_xv), U_here[nu]);
              cd trP = mat3_trace(P);
              loc_pl += trP.real() / 18.0;
              loc_im += trP.imag() / 18.0;
              loc_tr2 += std::norm(trP) / 6.0;

              // Rectangle (exact field_fingerprint.py orientation: 2 in mu, 1 in nu):
              // U_mu(x) U_mu(x+mu) U_nu(x+2mu) U_mu^\dag(x+mu+nu) U_mu^\dag(x+nu) U_nu^\dag(x)
              Mat3 U_nu_x2m = mat3_load(buf + 18 * qdp_offset(nu, c2m[0], c2m[1], c2m[2], c2m[3], X, V, Vh),
                                        bc_sign_for(nu, c2m[3], X, anti_periodic));
              Mat3 U_mu_xmv = mat3_load(buf + 18 * qdp_offset(mu, cmv[0], cmv[1], cmv[2], cmv[3], X, V, Vh),
                                        bc_sign_for(mu, cmv[3], X, anti_periodic));
              Mat3 R = mat3_mul_dag(mat3_mul_dag(mat3_mul_dag(mat3_mul(U_mu_2, U_nu_x2m), U_mu_xmv), U_mu_xv), U_here[nu]);
              loc_rect += mat3_trace(R).real() / 18.0;
            }
          }

          sum_plaq += loc_pl;
          sum_imag += loc_im;
          sum_tr2 += loc_tr2;
          sum_rect += loc_rect;
          ls0[x] += loc_pl;
          ls1[y] += loc_pl;
          ls2[z] += loc_pl;
          ls3[t] += loc_pl;
        }
      }
    }
  }

  for (int tid = 0; tid < max_t; tid++) {
    for (int i = 0; i < X[0]; i++) slice_sum0[i] += t_s0[tid * X[0] + i];
    for (int i = 0; i < X[1]; i++) slice_sum1[i] += t_s1[tid * X[1] + i];
    for (int i = 0; i < X[2]; i++) slice_sum2[i] += t_s2[tid * X[2] + i];
    for (int i = 0; i < X[3]; i++) slice_sum3[i] += t_s3[tid * X[3] + i];
  }

  out.plaquette = sum_plaq / (double)V;
  out.rectangle = sum_rect / (double)V;
  out.plaquette_trace_squared = sum_tr2 / (double)V;
  out.plaquette_imag = sum_imag / (double)V;
  out.su3_u_err = max_u_err;
  out.su3_det_err = max_det_err;

  const std::vector<double> *slices[4] = {&slice_sum0, &slice_sum1, &slice_sum2, &slice_sum3};
  for (int axis = 0; axis < 4; axis++) {
    int L = X[axis];
    double slice_vol = (double)(V / L);
    for (int wave = 1; wave <= 2; wave++) {
      double re = 0.0, im = 0.0;
      for (int k = 0; k < L; k++) {
        double centered = (*slices[axis])[k] - out.plaquette * slice_vol;
        double ang = -2.0 * M_PI * (double)(wave * k) / (double)L;
        re += centered * std::cos(ang);
        im += centered * std::sin(ang);
      }
      out.power[axis][wave - 1] = (re * re + im * im) / (double)V;
    }
  }
  return out;
}

static std::string compute_sha256(const void *data, size_t len) {
  EVP_MD_CTX *ctx = EVP_MD_CTX_new();
  EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
  EVP_DigestUpdate(ctx, data, len);
  unsigned char h[EVP_MAX_MD_SIZE];
  unsigned int hlen = 0;
  EVP_DigestFinal_ex(ctx, h, &hlen);
  EVP_MD_CTX_free(ctx);
  std::ostringstream ss;
  for (unsigned int i = 0; i < hlen; i++) ss << std::hex << std::setw(2) << std::setfill('0') << (int)h[i];
  return ss.str();
}

static bool write_atomic(const std::string &path, const void *data, size_t len) {
  std::string tmp = path + ".tmp." + std::to_string(getpid());
  FILE *f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  if (len > 0 && fwrite(data, 1, len, f) != len) {
    fclose(f);
    unlink(tmp.c_str());
    return false;
  }
  fflush(f);
  fsync(fileno(f));
  fclose(f);
  if (rename(tmp.c_str(), path.c_str()) != 0) {
    unlink(tmp.c_str());
    return false;
  }
  return true;
}

static bool file_exists(const std::string &path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static std::string obs_json(const FullObservables &o) {
  std::ostringstream s;
  s << std::setprecision(17);
  s << "{"
    << "\"plaquette\":" << o.plaquette << ","
    << "\"rectangle\":" << o.rectangle << ","
    << "\"plaquette_trace_squared\":" << o.plaquette_trace_squared << ","
    << "\"plaquette_imag\":" << o.plaquette_imag << ","
    << "\"power_axis0_wave1\":" << o.power[0][0] << ","
    << "\"power_axis0_wave2\":" << o.power[0][1] << ","
    << "\"power_axis1_wave1\":" << o.power[1][0] << ","
    << "\"power_axis1_wave2\":" << o.power[1][1] << ","
    << "\"power_axis2_wave1\":" << o.power[2][0] << ","
    << "\"power_axis2_wave2\":" << o.power[2][1] << ","
    << "\"power_axis3_wave1\":" << o.power[3][0] << ","
    << "\"power_axis3_wave2\":" << o.power[3][1]
    << "}";
  return s.str();
}

struct SolveAudit {
  int parsed_solves = 0;
  int quda_solves = 0;
  int parsed_iters = 0;
  int quda_iters = 0;
  int iter_max = 0;
  double max_true_res = 0.0;
  double h_init = 0.0, h_final = 0.0, logged_dh = 0.0;
  double kin_init = 0.0, gauge_init = 0.0, ferm_init = 0.0;
  double kin_final = 0.0, gauge_final = 0.0, ferm_final = 0.0;
  bool healthy = false;
  std::string fail_reason;
};

static SolveAudit parse_quda_log(const std::string &txt, int expected_solves, int q_solves, int q_iters, int maxiter, double tol) {
  SolveAudit a;
  a.quda_solves = q_solves;
  a.quda_iters = q_iters;
  bool has_hi = false, has_hf = false;
  std::istringstream iss(txt);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.find("Exceeded maximum iterations") != std::string::npos ||
        line.find("appears to have diverged") != std::string::npos ||
        line.find("ERROR:") != std::string::npos) {
      a.fail_reason = "QUDA solver warning/error: " + line;
    }
    int it = -1;
    double ir = -1, tr = -1, rt = -1;
    char sname[32] = {0};
    if (std::sscanf(line.c_str(),
                    "%31[^:]: Convergence at %d iterations, L2 relative residual: iterated = %lf, true = %lf (requested = %lf)",
                    sname, &it, &ir, &tr, &rt) == 5) {
      a.parsed_solves++;
      a.parsed_iters += it;
      if (it > a.iter_max) a.iter_max = it;
      if (tr > a.max_true_res) a.max_true_res = tr;
      if (it < 0 || it >= maxiter || !std::isfinite(tr) || tr > 1.15 * rt || rt > 1.001 * tol) {
        a.fail_reason = std::string(sname) + " solve convergence failed (iters=" + std::to_string(it) + ", true_res=" + std::to_string(tr) + ", req=" + std::to_string(rt) + ")";
      }
    }
    double hi, ki, gi, fi;
    if (std::sscanf(line.c_str(), "hmcTrajectoryQuda: H_init = %lf (kinetic=%lf, gauge=%lf, fermion=%lf)", &hi, &ki, &gi, &fi) == 4) {
      has_hi = true;
      a.h_init = hi;
      a.kin_init = ki;
      a.gauge_init = gi;
      a.ferm_init = fi;
    }
    double hf, kf, gf, ff, dh;
    if (std::sscanf(line.c_str(), "hmcTrajectoryQuda: H_final = %lf (kinetic=%lf, gauge=%lf, fermion=%lf), dH = %lf", &hf, &kf, &gf, &ff, &dh) == 5) {
      has_hf = true;
      a.h_final = hf;
      a.kin_final = kf;
      a.gauge_final = gf;
      a.ferm_final = ff;
      a.logged_dh = dh;
    }
  }
  if (a.fail_reason.empty()) {
    if (expected_solves > 0 && (a.parsed_solves != expected_solves || a.quda_solves != expected_solves)) {
      a.fail_reason = "Solve count mismatch: parsed=" + std::to_string(a.parsed_solves) +
                      " quda=" + std::to_string(a.quda_solves) + " expected=" + std::to_string(expected_solves);
    } else if (a.parsed_iters != a.quda_iters) {
      a.fail_reason = "Iter sum mismatch: parsed=" + std::to_string(a.parsed_iters) + " quda=" + std::to_string(a.quda_iters);
    } else if (!has_hi || !has_hf || !std::isfinite(a.h_init) || !std::isfinite(a.h_final)) {
      a.fail_reason = "Missing or non-finite H_init/H_final";
    } else {
      a.healthy = true;
    }
  }
  return a;
}

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  setvbuf(stderr, nullptr, _IOLBF, 0);
  std::signal(SIGTERM, handle_signal);
  std::signal(SIGINT, handle_signal);

  int lx = 32, ly = 32, lz = 32, lt = 32;
  double beta_val = 5.6, kappa_val = 0.156, tau_val = 0.5;
  int n_steps_val = 12, n_mid_steps_val = 2, n_inner_steps_val = 4, maxiter_val = 4000;
  double tol_val = 1e-10, force_tol_val = 0.0, hb_kappa_val = 0.148, reliable_delta_val = 0.01;
  std::string mode = "run"; // run | reversibility | action-check
  std::string integrator_str = "fgi"; // fgi | omelyan | leapfrog | sw_omelyan | hasenbusch
  std::string t_boundary_str = "periodic"; // periodic | antiperiodic
  std::string sloppy_prec_str = "half"; // double | single | half
  int sloppy_recon_int = 12;
  int chrono_dim = 0;
  int pipeline_val = 0;
  int sloppy_accum_val = 0;
  int use_mg = 0;
  int mg_block = 4;
  int mg_nvec = 24;
  int mg_refresh = 20;
  std::string init_kind = "cold"; // cold | hot | heatbath | load
  std::string init_from = "cold"; // for heatbath: cold | hot
  double init_beta = 6.0;
  int init_sweeps = 40;
  std::string init_file = "";
  std::string out_dir = "";
  std::string chain_id = "chain0";
  unsigned long long seed_base = 810001ULL;
  unsigned long long seed_stride = 100000ULL;
  int target_trajs = 10;
  int max_trajs_this_run = 0;
  int checkpoint_every = 20;
  int save_config_every = 0;
  int save_config_start = 0;
  std::string config_dir = "";

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "Missing value for %s\n", arg.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--mode") mode = next();
    else if (arg == "--xdim") lx = std::stoi(next());
    else if (arg == "--ydim") ly = std::stoi(next());
    else if (arg == "--zdim") lz = std::stoi(next());
    else if (arg == "--tdim") lt = std::stoi(next());
    else if (arg == "--beta") beta_val = std::stod(next());
    else if (arg == "--kappa") kappa_val = std::stod(next());
    else if (arg == "--tau") tau_val = std::stod(next());
    else if (arg == "--n-steps") n_steps_val = std::stoi(next());
    else if (arg == "--n-mid-steps") n_mid_steps_val = std::stoi(next());
    else if (arg == "--n-inner-steps") n_inner_steps_val = std::stoi(next());
    else if (arg == "--hb-kappa") hb_kappa_val = std::stod(next());
    else if (arg == "--integrator") integrator_str = next();
    else if (arg == "--t-boundary") t_boundary_str = next();
    else if (arg == "--tol") tol_val = std::stod(next());
    else if (arg == "--force-tol") force_tol_val = std::stod(next());
    else if (arg == "--maxiter") maxiter_val = std::stoi(next());
    else if (arg == "--reliable-delta") reliable_delta_val = std::stod(next());
    else if (arg == "--sloppy-prec") sloppy_prec_str = next();
    else if (arg == "--sloppy-recon") sloppy_recon_int = std::stoi(next());
    else if (arg == "--chrono-dim") chrono_dim = std::stoi(next());
    else if (arg == "--pipeline") pipeline_val = std::stoi(next());
    else if (arg == "--sloppy-accum") sloppy_accum_val = std::stoi(next());
    else if (arg == "--use-mg") use_mg = std::stoi(next());
    else if (arg == "--mg-block") mg_block = std::stoi(next());
    else if (arg == "--mg-nvec") mg_nvec = std::stoi(next());
    else if (arg == "--mg-refresh") mg_refresh = std::stoi(next());
    else if (arg == "--init") init_kind = next();
    else if (arg == "--init-from") init_from = next();
    else if (arg == "--init-beta") init_beta = std::stod(next());
    else if (arg == "--init-sweeps") init_sweeps = std::stoi(next());
    else if (arg == "--init-file") init_file = next();
    else if (arg == "--out-dir") out_dir = next();
    else if (arg == "--chain-id") chain_id = next();
    else if (arg == "--seed") seed_base = std::stoull(next());
    else if (arg == "--seed-stride") seed_stride = std::stoull(next());
    else if (arg == "--target-trajs") target_trajs = std::stoi(next());
    else if (arg == "--max-trajs") max_trajs_this_run = std::stoi(next());
    else if (arg == "--checkpoint-every") checkpoint_every = std::stoi(next());
    else if (arg == "--save-config-every") save_config_every = std::stoi(next());
    else if (arg == "--save-config-start") save_config_start = std::stoi(next());
    else if (arg == "--config-dir") config_dir = next();
    else {
      fprintf(stderr, "Unknown option: %s\n", arg.c_str());
      return 2;
    }
  }

  if (out_dir.empty()) {
    fprintf(stderr, "Must specify --out-dir\n");
    return 2;
  }
  mkdir(out_dir.c_str(), 0775);

  bool anti_periodic = (t_boundary_str == "antiperiodic");
  if (!anti_periodic && t_boundary_str != "periodic") {
    fprintf(stderr, "Invalid --t-boundary: %s\n", t_boundary_str.c_str());
    return 2;
  }

  QudaPrecision sloppy_prec = QUDA_HALF_PRECISION;
  if (sloppy_prec_str == "double") sloppy_prec = QUDA_DOUBLE_PRECISION;
  else if (sloppy_prec_str == "single") sloppy_prec = QUDA_SINGLE_PRECISION;
  else if (sloppy_prec_str == "half") sloppy_prec = QUDA_HALF_PRECISION;
  else {
    fprintf(stderr, "Invalid --sloppy-prec: %s\n", sloppy_prec_str.c_str());
    return 2;
  }

  QudaReconstructType sloppy_recon = QUDA_RECONSTRUCT_12;
  if (sloppy_recon_int == 18) sloppy_recon = QUDA_RECONSTRUCT_NO;
  else if (sloppy_recon_int == 12) sloppy_recon = QUDA_RECONSTRUCT_12;
  else if (sloppy_recon_int == 8) sloppy_recon = QUDA_RECONSTRUCT_8;
  else {
    fprintf(stderr, "Invalid --sloppy-recon: %d\n", sloppy_recon_int);
    return 2;
  }

  bool use_sw_omelyan = false;
  bool use_hasenbusch = false;
  QudaIntegratorType integ_type = QUDA_FORCE_GRADIENT_INTEGRATOR;
  if (integrator_str == "fgi") integ_type = QUDA_FORCE_GRADIENT_INTEGRATOR;
  else if (integrator_str == "omelyan") integ_type = QUDA_OMELYAN_INTEGRATOR;
  else if (integrator_str == "leapfrog") integ_type = QUDA_LEAPFROG_INTEGRATOR;
  else if (integrator_str == "sw_omelyan") {
    integ_type = QUDA_OMELYAN_INTEGRATOR;
    use_sw_omelyan = true;
  } else if (integrator_str == "hasenbusch") {
    integ_type = QUDA_OMELYAN_INTEGRATOR;
    use_hasenbusch = true;
  } else {
    fprintf(stderr, "Invalid --integrator: %s\n", integrator_str.c_str());
    return 2;
  }

  // Minimal initComms without allocating giant host_rand
  dim[0] = 2; dim[1] = 2; dim[2] = 2; dim[3] = 2;
  int d_argc = 1;
  char pname[] = "quda_thermalize";
  char *d_argv[] = {pname, nullptr};
  initComms(d_argc, d_argv, gridsize_from_cmdline);
  dim[0] = lx; dim[1] = ly; dim[2] = lz; dim[3] = lt;
  host_rand.clear();
  host_rand.shrink_to_fit();

  cpu_prec = QUDA_DOUBLE_PRECISION;
  host_gauge_data_type_size = sizeof(double);
  host_spinor_data_type_size = sizeof(double);
  host_clover_data_type_size = sizeof(double);
  prec = QUDA_DOUBLE_PRECISION;
  prec_sloppy = sloppy_prec;
  prec_precondition = sloppy_prec;
  prec_eigensolver = QUDA_DOUBLE_PRECISION;
  prec_refinement_sloppy = sloppy_prec;
  link_recon = QUDA_RECONSTRUCT_NO;
  link_recon_sloppy = sloppy_recon;
  link_recon_precondition = sloppy_recon;
  link_recon_eigensolver = QUDA_RECONSTRUCT_NO;
  setQudaPrecisions();
  quda::setExtendedGaugeReconOverride(QUDA_RECONSTRUCT_NO);

  dslash_type = QUDA_WILSON_DSLASH;
  inv_type = QUDA_CG_INVERTER;
  normalization = QUDA_KAPPA_NORMALIZATION;
  fermion_t_boundary = anti_periodic ? QUDA_ANTI_PERIODIC_T : QUDA_PERIODIC_T;
  anisotropy = 1.0;
  kappa = kappa_val;
  clover_csw = 0.0;
  niter = maxiter_val;
  tol = tol_val;
  reliable_delta = reliable_delta_val;
  pipeline = pipeline_val;

  QudaGaugeParam gp = newQudaGaugeParam();
  setWilsonGaugeParam(gp);
  gp.X[0] = lx; gp.X[1] = ly; gp.X[2] = lz; gp.X[3] = lt;
  gp.type = QUDA_WILSON_LINKS;
  gp.gauge_order = QUDA_QDP_GAUGE_ORDER;
  gp.t_boundary = anti_periodic ? QUDA_ANTI_PERIODIC_T : QUDA_PERIODIC_T;
  gp.anisotropy = 1.0;
  gp.cpu_prec = QUDA_DOUBLE_PRECISION;
  gp.cuda_prec = QUDA_DOUBLE_PRECISION;
  gp.cuda_prec_sloppy = sloppy_prec;
  gp.cuda_prec_precondition = sloppy_prec;
  gp.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
  gp.cuda_prec_refinement_sloppy = sloppy_prec;
  gp.reconstruct = QUDA_RECONSTRUCT_NO;
  gp.reconstruct_sloppy = sloppy_recon;
  gp.reconstruct_precondition = sloppy_recon;
  gp.reconstruct_eigensolver = QUDA_RECONSTRUCT_NO;
  gp.reconstruct_refinement_sloppy = sloppy_recon;
  gp.use_resident_gauge = 0;
  gp.make_resident_gauge = 1;

  QudaInvertParam ip = newQudaInvertParam();
  setInvertParam(ip);
  ip.dslash_type = QUDA_WILSON_DSLASH;
  ip.inv_type = QUDA_CG_INVERTER;
  ip.solve_type = QUDA_NORMOP_PC_SOLVE;
  ip.solution_type = QUDA_MATPCDAG_MATPC_SOLUTION;
  ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
  ip.mass_normalization = QUDA_KAPPA_NORMALIZATION;
  ip.dagger = QUDA_DAG_NO;
  ip.cpu_prec = QUDA_DOUBLE_PRECISION;
  ip.cuda_prec = QUDA_DOUBLE_PRECISION;
  ip.cuda_prec_sloppy = sloppy_prec;
  ip.cuda_prec_precondition = sloppy_prec;
  ip.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
  ip.cuda_prec_refinement_sloppy = sloppy_prec;
  ip.kappa = kappa_val;
  ip.mass = 0.5 / kappa_val - 4.0;
  ip.clover_csw = 0.0;
  ip.clover_coeff = 0.0;
  ip.compute_true_res = 1;
  ip.verbosity = QUDA_SUMMARIZE;
  ip.Ls = 1;
  ip.maxiter = maxiter_val;
  ip.tol = tol_val;
  ip.reliable_delta = reliable_delta_val;
  ip.pipeline = pipeline_val;
  ip.use_sloppy_partial_accumulator = sloppy_accum_val;
  ip.solution_accumulator_pipeline = 1;
  if (chrono_dim > 0) {
    ip.chrono_make_resident = 1;
    ip.chrono_use_resident = 1;
    ip.chrono_max_dim = chrono_dim;
    ip.chrono_index = 0;
    ip.chrono_replace_last = 0;
    ip.chrono_precision = QUDA_DOUBLE_PRECISION;
    ip.use_init_guess = QUDA_USE_INIT_GUESS_YES;
  }

  QudaHMCParam hp = newQudaHMCParam();
  hp.integrator = integ_type;
  hp.tau = tau_val;
  hp.n_steps = n_steps_val;
  hp.omelyan_lambda = 0.1931833275037836;
  hp.fgi_lambda = 1.0 / 6.0;
  hp.fgi_xi = 1.0 / 72.0;
  hp.beta = beta_val;
  hp.generate_momentum = 1;
  hp.use_resident_gauge = 1;
  hp.make_resident_gauge = 1;
  hp.use_resident_mom = 0;
  hp.make_resident_mom = 0;
  hp.return_result_gauge = 0;
  hp.return_result_mom = 0;
  hp.momentum_seed = seed_base;

  setDims(gp.X);
  initQuda(0);
  setVerbosityQuda(QUDA_SUMMARIZE, "", stdout);

  const int X[4] = {lx, ly, lz, lt};
  const size_t V_sites = (size_t)lx * ly * lz * lt;
  const size_t gauge_bytes = 4 * V_sites * 18 * sizeof(double);
  std::vector<double> gauge_buf(4 * V_sites * 18, 0.0);
  std::vector<double> gauge_bkup(4 * V_sites * 18, 0.0);
  void *hostGauge[4], *hostGaugeBkup[4];
  for (int d = 0; d < 4; d++) {
    hostGauge[d] = gauge_buf.data() + d * V_sites * 18;
    hostGaugeBkup[d] = gauge_bkup.data() + d * V_sites * 18;
  }

  std::string ckpt_bin = out_dir + "/checkpoint.bin";
  std::string ckpt_meta = out_dir + "/checkpoint.json";
  std::string results_path = out_dir + "/results.jsonl";
  int completed = 0;
  int total_accepted = 0;

  if (mode == "run" && file_exists(ckpt_bin) && file_exists(ckpt_meta)) {
    // Exact resume from checkpoint
    FILE *f = fopen(ckpt_bin.c_str(), "rb");
    if (!f || fread(gauge_buf.data(), 1, gauge_bytes, f) != gauge_bytes) {
      fprintf(stderr, "FATAL: Failed reading checkpoint %s\n", ckpt_bin.c_str());
      return 1;
    }
    fclose(f);
    std::ifstream mf(ckpt_meta);
    std::string content((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    auto get_int = [&](const std::string &k) -> int {
      size_t pos = content.find("\"" + k + "\"");
      if (pos == std::string::npos) return -1;
      pos = content.find(':', pos);
      return std::stoi(content.substr(pos + 1));
    };
    completed = get_int("completed");
    total_accepted = get_int("accepted");
    if (completed < 0) {
      fprintf(stderr, "FATAL: Corrupt checkpoint.json\n");
      return 1;
    }
    printf("RESUMED %s from trajectory %d (accepted=%d)\n", chain_id.c_str(), completed, total_accepted);
  } else if (init_kind == "load" && !init_file.empty()) {
    FILE *f = fopen(init_file.c_str(), "rb");
    if (!f || fread(gauge_buf.data(), 1, gauge_bytes, f) != gauge_bytes) {
      fprintf(stderr, "FATAL: Failed reading init file %s\n", init_file.c_str());
      return 1;
    }
    fclose(f);
    printf("LOADED initial gauge from %s\n", init_file.c_str());
  } else {
    // Initialize physical SU(3) links
    const size_t Vh = V_sites / 2;
    if (init_kind == "cold" || (init_kind == "heatbath" && init_from == "cold")) {
      Mat3 eye = mat3_eye();
#pragma omp parallel for
      for (size_t idx = 0; idx < 4 * V_sites; idx++) mat3_store(gauge_buf.data() + 18 * idx, eye);
    } else {
      std::mt19937_64 rng(seed_base ^ 0x9E3779B97F4A7C15ULL);
      for (size_t idx = 0; idx < 4 * V_sites; idx++) mat3_store(gauge_buf.data() + 18 * idx, random_haar_su3(rng));
    }
    if (init_kind == "heatbath") {
      auto t0 = std::chrono::steady_clock::now();
      su3_heatbath_sweeps(gauge_buf.data(), X, init_beta, init_sweeps, seed_base ^ 0xA5A5A5A512345678ULL);
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      printf("HEATBATH init (%s -> beta=%.3f, %d sweeps) finished in %.2fs\n", init_from.c_str(), init_beta, init_sweeps, sec);
    }
    // Apply APBC sign to temporal t=Lt-1 slice if anti_periodic
    if (anti_periodic) {
#pragma omp parallel for
      for (int z = 0; z < lt; z++) {} // dummy
      for (int z = 0; z < lz; z++)
        for (int y = 0; y < ly; y++)
          for (int x = 0; x < lx; x++) {
            size_t off = qdp_offset(3, x, y, z, lt - 1, X, V_sites, Vh);
            for (int k = 0; k < 18; k++) gauge_buf[18 * off + k] = -gauge_buf[18 * off + k];
          }
    }
  }

  loadGaugeQuda(hostGauge, &gp);
  quda::hmcRefreshResidentGaugeState(ip);

  // Optional 2-level QUDA Multigrid preconditioner (with two-pass gamma5 GCR)
  void *mg_prec = nullptr;
  QudaInvertParam mg_ip = ip;
  QudaMultigridParam mg_param = newQudaMultigridParam();
  if (use_mg) {
    auto t_mg0 = std::chrono::steady_clock::now();
    QudaPrecision mg_p = (sloppy_prec == QUDA_DOUBLE_PRECISION) ? QUDA_SINGLE_PRECISION : sloppy_prec;
    mg_ip.solve_type = QUDA_DIRECT_SOLVE;
    mg_ip.solution_type = QUDA_MAT_SOLUTION;
    mg_ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
    mg_ip.cuda_prec = QUDA_DOUBLE_PRECISION;
    mg_ip.cuda_prec_sloppy = mg_p;
    mg_ip.cuda_prec_precondition = mg_p;
    mg_ip.cuda_prec_eigensolver = mg_p;

    mg_param.invert_param = &mg_ip;
    mg_param.n_level = 2;
    for (int d = 0; d < 4; d++) mg_param.geo_block_size[0][d] = mg_block;
    mg_param.n_vec[0] = mg_nvec;
    mg_param.spin_block_size[0] = 2;
    mg_param.nu_pre[0] = 0;
    mg_param.nu_post[0] = 4;
    mg_param.smoother[0] = QUDA_MR_INVERTER;
    mg_param.smoother_tol[0] = 0.25;
    mg_param.smoother_solve_type[0] = QUDA_DIRECT_PC_SOLVE;
    mg_param.setup_inv_type[0] = QUDA_BICGSTAB_INVERTER;
    mg_param.setup_tol[0] = 5e-6;
    mg_param.setup_maxiter[0] = 500;
    mg_param.num_setup_iter[0] = 1;
    mg_param.n_block_ortho[0] = 1;
    mg_param.precision_null[0] = mg_p;
    mg_param.coarse_solver[0] = QUDA_GCR_INVERTER;
    mg_param.coarse_solver_tol[0] = 0.25;
    mg_param.coarse_solver_maxiter[0] = 16;
    mg_param.coarse_grid_solution_type[0] = QUDA_MATPC_SOLUTION;
    mg_param.location[0] = QUDA_CUDA_FIELD_LOCATION;
    mg_param.setup_location[0] = QUDA_CUDA_FIELD_LOCATION;

    mg_param.smoother[1] = QUDA_GCR_INVERTER;
    mg_param.smoother_tol[1] = 0.25;
    mg_param.smoother_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
    mg_param.coarse_solver[1] = QUDA_GCR_INVERTER;
    mg_param.coarse_solver_tol[1] = 0.25;
    mg_param.coarse_solver_maxiter[1] = 16;
    mg_param.coarse_grid_solution_type[1] = QUDA_MATPC_SOLUTION;
    mg_param.location[1] = QUDA_CUDA_FIELD_LOCATION;
    mg_param.setup_location[1] = QUDA_CUDA_FIELD_LOCATION;

    for (int i = 0; i < QUDA_MAX_MG_LEVEL; i++) {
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
    mg_param.compute_null_vector = QUDA_COMPUTE_NULL_VECTOR_YES;
    mg_param.generate_all_levels = QUDA_BOOLEAN_TRUE;
    mg_param.run_verify = QUDA_BOOLEAN_FALSE;

    mg_prec = newMultigridQuda(&mg_param);
    ip.preconditioner = mg_prec;
    ip.inv_type = QUDA_GCR_INVERTER;
    ip.inv_type_precondition = QUDA_MG_INVERTER;
    ip.solve_type = QUDA_DIRECT_PC_SOLVE;
    ip.gcrNkrylov = 10;
    ip.maxiter = 500;
    double mg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mg0).count();
    printf("MG_SETUP block=%d nvec=%d sec=%.2f\n", mg_block, mg_nvec, mg_sec);
  }

  // Helper to run 1 trajectory with strict memstream log capture and audit
  int expected_solves = 0;
  if (use_sw_omelyan) expected_solves = 2 * n_steps_val + 1;
  else if (integ_type == QUDA_LEAPFROG_INTEGRATOR) expected_solves = n_steps_val + 3;
  else if (integ_type == QUDA_OMELYAN_INTEGRATOR) expected_solves = 2 * n_steps_val + 3;
  else if (integ_type == QUDA_FORCE_GRADIENT_INTEGRATOR) expected_solves = 3 * n_steps_val + 3;
  if (use_mg) expected_solves *= 2;
  double max_allowed_tol = std::max(tol_val, force_tol_val);

  auto run_one_traj = [&](QudaHMCParam &hp_call, double &out_dH, SolveAudit &out_aud) -> bool {
    char *mbuf = nullptr;
    size_t msz = 0;
    FILE *fp = open_memstream(&mbuf, &msz);
    if (!fp) return false;
    if (chrono_dim > 0) {
      flushChronoQuda(0);
      if (use_hasenbusch) flushChronoQuda(1);
    }
    setVerbosityQuda(QUDA_SUMMARIZE, "", fp);
    int exp_solves_this = expected_solves;
    if (use_hasenbusch) {
      // Light: 2*n_steps + 1; Heavy: 4*n_steps*n_mid_steps + 1 (+1 if generating phi2)
      exp_solves_this = (2 * n_steps_val + 1) + (4 * n_steps_val * n_mid_steps_val + 1) + (hp_call.reuse_pseudofermion ? 0 : 1);
      out_dH = run_hasenbusch_trajectory(hp_call, gp, ip, hb_kappa_val, n_mid_steps_val, n_inner_steps_val, force_tol_val, chrono_dim);
    } else if (use_sw_omelyan) {
      out_dH = run_sw_omelyan_trajectory(hp_call, gp, ip, n_inner_steps_val, force_tol_val, chrono_dim);
    } else {
      out_dH = hmcTrajectoryQuda(nullptr, nullptr, &hp_call, &gp, &ip, mg_prec);
    }
    fflush(fp);
    setVerbosityQuda(QUDA_SUMMARIZE, "", stdout);
    if (chrono_dim > 0) {
      flushChronoQuda(0);
      if (use_hasenbusch) flushChronoQuda(1);
    }
    fclose(fp);
    std::string cap(mbuf ? mbuf : "", msz);
    free(mbuf);
    out_aud = parse_quda_log(cap, exp_solves_this, quda::integratorCGSolves(),
                             quda::integratorCGIters(), ip.maxiter, max_allowed_tol);
    if (use_mg && out_aud.fail_reason.find("Solve count mismatch") != std::string::npos) {
      // With MG two-pass, computeFermionAction logs GCR solves not counted in integratorCGSolves; trust parsed_solves
      if (out_aud.parsed_solves == expected_solves && std::isfinite(out_aud.h_init) && std::isfinite(out_aud.h_final)) {
        out_aud.fail_reason.clear();
        out_aud.healthy = true;
      }
    }
    if (!std::isfinite(out_dH)) {
      out_aud.healthy = false;
      out_aud.fail_reason = "Non-finite dH";
    }
    if (!out_aud.healthy) {
      fprintf(stderr, "SOLVE AUDIT FAILED: %s\n", out_aud.fail_reason.c_str());
      fwrite(cap.data(), 1, std::min<size_t>(cap.size(), 4000), stderr);
    }
    return out_aud.healthy;
  };

  if (mode == "action-check") {
    // Dump gauge binary and print exact QUDA plaquette + host observables + 1 trajectory H_init/H_final
    saveGaugeQuda(hostGauge, &gp);
    write_atomic(out_dir + "/check_gauge.bin", gauge_buf.data(), gauge_bytes);
    FullObservables fo = compute_full_observables(gauge_buf.data(), X, anti_periodic);
    double plaq[3];
    plaqQuda(plaq);
    double sg_quda = quda::computeGaugeActionHMC(beta_val);
    printf("ACTION_CHECK plaq_quda=%.17g plaq_host=%.17g diff=%.3e sg_quda=%.17g\n",
           plaq[0], fo.plaquette, std::fabs(plaq[0] - fo.plaquette), sg_quda);
    printf("OBS_JSON %s\n", obs_json(fo).c_str());
    release_hasenbusch_state(); destroyHMCQuda(); freeGaugeQuda(); endQuda(); finalizeComms();
    return 0;
  }

  if (mode == "reversibility") {
    saveGaugeQuda(hostGaugeBkup, &gp);
    FullObservables fo0 = compute_full_observables(gauge_bkup.data(), X, anti_periodic);
    double plaq0[3];
    plaqQuda(plaq0);
    printf("REV_START plaq=%.17g u_err=%.3e det_err=%.3e\n", plaq0[0], fo0.su3_u_err, fo0.su3_det_err);

    unsigned long long fwd_seed = seed_base + seed_stride;
    hp.tau = tau_val;
    hp.n_steps = n_steps_val;
    hp.momentum_seed = fwd_seed;
    hp.generate_momentum = 1;
    hp.use_resident_mom = 0;
    hp.make_resident_mom = 1;
    hp.reuse_pseudofermion = 0;
    quda::setHMCBaseSeed(fwd_seed);

    auto t0 = std::chrono::steady_clock::now();
    double dH_fwd = 0.0;
    SolveAudit aud_fwd;
    if (!run_one_traj(hp, dH_fwd, aud_fwd)) return 1;
    double fwd_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    saveGaugeQuda(hostGauge, &gp);
    double fwd_rms = 0.0;
    for (size_t k = 0; k < 4 * V_sites * 18; k++) {
      double d = gauge_buf[k] - gauge_bkup[k];
      fwd_rms += d * d;
    }
    fwd_rms = std::sqrt(fwd_rms / (double)(4 * V_sites * 18));

    hp.tau = -tau_val;
    hp.generate_momentum = 0;
    hp.use_resident_mom = 1;
    hp.make_resident_mom = 1;
    hp.reuse_pseudofermion = 1;

    auto t1 = std::chrono::steady_clock::now();
    double dH_bwd = 0.0;
    SolveAudit aud_bwd;
    if (!run_one_traj(hp, dH_bwd, aud_bwd)) return 1;
    double bwd_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    saveGaugeQuda(hostGauge, &gp);
    FullObservables fo_ret = compute_full_observables(gauge_buf.data(), X, anti_periodic);
    double rev_rms = 0.0, rev_max = 0.0;
    for (size_t m = 0; m < 4 * V_sites; m++) {
      double lsq = 0.0;
      for (int k = 0; k < 18; k++) {
        double d = gauge_buf[18 * m + k] - gauge_bkup[18 * m + k];
        lsq += d * d;
      }
      rev_rms += lsq;
      double f = std::sqrt(lsq);
      if (f > rev_max) rev_max = f;
    }
    rev_rms = std::sqrt(rev_rms / (double)(4 * V_sites * 18));
    double dH_rt = dH_fwd + dH_bwd;
    bool passed = (std::fabs(dH_rt) < 1e-2) && (rev_rms < 1e-6) && (fo_ret.su3_u_err < 1e-12) && (fo_ret.su3_det_err < 1e-12);
    printf("REVERSIBILITY_RESULT passed=%d integrator=%s tau=%.4f steps=%d chrono=%d sloppy=%s "
           "fwd_sec=%.2f bwd_sec=%.2f fwd_iters=%d bwd_iters=%d dH_fwd=%+.6e dH_bwd=%+.6e dH_roundtrip=%+.3e "
           "fwd_link_rms=%.4e rev_link_rms=%.3e rev_link_max=%.3e u_err=%.3e det_err=%.3e max_res=%.3e\n",
           passed ? 1 : 0, integrator_str.c_str(), tau_val, n_steps_val, chrono_dim, sloppy_prec_str.c_str(),
           fwd_sec, bwd_sec, aud_fwd.parsed_iters, aud_bwd.parsed_iters, dH_fwd, dH_bwd, dH_rt,
           fwd_rms, rev_rms, rev_max, fo_ret.su3_u_err, fo_ret.su3_det_err,
           std::max(aud_fwd.max_true_res, aud_bwd.max_true_res));
    release_hasenbusch_state(); destroyHMCQuda(); freeGaugeQuda(); endQuda(); finalizeComms();
    return passed ? 0 : 1;
  }

  // Standard HMC sampling mode
  saveGaugeQuda(hostGauge, &gp);
  FullObservables cur_obs = compute_full_observables(gauge_buf.data(), X, anti_periodic);
  QudaGaugeObservableParam gobs = newQudaGaugeObservableParam();
  gobs.su_project = QUDA_BOOLEAN_FALSE;
  gobs.compute_plaquette = QUDA_BOOLEAN_TRUE;
  gobs.compute_polyakov_loop = QUDA_BOOLEAN_TRUE;
  gobs.compute_qcharge = QUDA_BOOLEAN_TRUE;
  gobs.compute_gauge_loop_trace = QUDA_BOOLEAN_FALSE;
  gaugeObservablesQuda(&gobs);
  double cur_q = gobs.qcharge;
  double cur_ploop_re = gobs.ploop[0], cur_ploop_im = gobs.ploop[1];

  if (completed == 0) {
    // Save initial checkpoint before traj 1
    write_atomic(ckpt_bin, gauge_buf.data(), gauge_bytes);
    std::ostringstream ms;
    ms << std::setprecision(17)
       << "{\n  \"chain_id\": \"" << chain_id << "\",\n"
       << "  \"completed\": 0,\n  \"accepted\": 0,\n"
       << "  \"seed_base\": " << seed_base << ",\n"
       << "  \"seed_stride\": " << seed_stride << ",\n"
       << "  \"dims\": [" << lx << "," << ly << "," << lz << "," << lt << "],\n"
       << "  \"beta\": " << beta_val << ",\n  \"kappa\": " << kappa_val << ",\n"
       << "  \"t_boundary\": \"" << t_boundary_str << "\",\n"
       << "  \"integrator\": \"" << integrator_str << "\",\n"
       << "  \"tau\": " << tau_val << ",\n  \"n_steps\": " << n_steps_val << ",\n"
       << "  \"n_mid_steps\": " << n_mid_steps_val << ",\n  \"n_inner_steps\": " << n_inner_steps_val << ",\n"
       << "  \"hb_kappa\": " << hb_kappa_val << ",\n  \"force_tol\": " << force_tol_val << ",\n"
       << "  \"tol\": " << tol_val << ",\n  \"chrono_dim\": " << chrono_dim << ",\n"
       << "  \"sloppy_prec\": \"" << sloppy_prec_str << "\",\n  \"sloppy_recon\": " << sloppy_recon_int << ",\n"
       << "  \"init_kind\": \"" << init_kind << "\",\n  \"init_from\": \"" << init_from << "\",\n"
       << "  \"init_beta\": " << init_beta << ",\n  \"init_sweeps\": " << init_sweeps << ",\n"
       << "  \"plaquette\": " << cur_obs.plaquette << ",\n"
       << "  \"sha256\": \"" << compute_sha256(gauge_buf.data(), gauge_bytes) << "\"\n}\n";
    std::string mstr = ms.str();
    write_atomic(ckpt_meta, mstr.data(), mstr.size());
  }

  printf("START chain=%s completed=%d target=%d plaq=%.6f rect=%.6f Q=%.2f tau=%.3f steps=%d integ=%s chrono=%d\n",
         chain_id.c_str(), completed, target_trajs, cur_obs.plaquette, cur_obs.rectangle, cur_q,
         tau_val, n_steps_val, integrator_str.c_str(), chrono_dim);

  int ran_this_call = 0;
  std::ofstream jlog(results_path, std::ios::app);
  if (!jlog) {
    fprintf(stderr, "FATAL: Cannot open %s\n", results_path.c_str());
    return 1;
  }

  auto save_checkpoint = [&]() {
    write_atomic(ckpt_bin, gauge_buf.data(), gauge_bytes);
    std::ostringstream ms;
    ms << std::setprecision(17)
       << "{\n  \"chain_id\": \"" << chain_id << "\",\n"
       << "  \"completed\": " << completed << ",\n  \"accepted\": " << total_accepted << ",\n"
       << "  \"seed_base\": " << seed_base << ",\n"
       << "  \"seed_stride\": " << seed_stride << ",\n"
       << "  \"dims\": [" << lx << "," << ly << "," << lz << "," << lt << "],\n"
       << "  \"beta\": " << beta_val << ",\n  \"kappa\": " << kappa_val << ",\n"
       << "  \"t_boundary\": \"" << t_boundary_str << "\",\n"
       << "  \"integrator\": \"" << integrator_str << "\",\n"
       << "  \"tau\": " << tau_val << ",\n  \"n_steps\": " << n_steps_val << ",\n"
       << "  \"n_mid_steps\": " << n_mid_steps_val << ",\n  \"n_inner_steps\": " << n_inner_steps_val << ",\n"
       << "  \"hb_kappa\": " << hb_kappa_val << ",\n  \"force_tol\": " << force_tol_val << ",\n"
       << "  \"tol\": " << tol_val << ",\n  \"chrono_dim\": " << chrono_dim << ",\n"
       << "  \"sloppy_prec\": \"" << sloppy_prec_str << "\",\n  \"sloppy_recon\": " << sloppy_recon_int << ",\n"
       << "  \"plaquette\": " << cur_obs.plaquette << ",\n"
       << "  \"sha256\": \"" << compute_sha256(gauge_buf.data(), gauge_bytes) << "\"\n}\n";
    std::string mstr = ms.str();
    write_atomic(ckpt_meta, mstr.data(), mstr.size());
  };

  while (completed < target_trajs) {
    if (max_trajs_this_run > 0 && ran_this_call >= max_trajs_this_run) break;
    if (g_stop_requested || file_exists(out_dir + "/STOP")) {
      printf("STOP requested for %s at trajectory %d\n", chain_id.c_str(), completed);
      break;
    }

    auto t_start = std::chrono::steady_clock::now();
    // Backup current accepted host gauge before proposal
    std::memcpy(gauge_bkup.data(), gauge_buf.data(), gauge_bytes);
    FullObservables obs_before = cur_obs;

    int next_traj = completed + 1;
    unsigned long long seed_traj = seed_base + (unsigned long long)next_traj * seed_stride;
    hp.tau = tau_val;
    hp.n_steps = n_steps_val;
    hp.momentum_seed = seed_traj;
    hp.generate_momentum = 1;
    hp.use_resident_mom = 0;
    hp.make_resident_mom = 0;
    hp.reuse_pseudofermion = 0;
    quda::setHMCBaseSeed(seed_traj);

    double dH = 0.0;
    SolveAudit aud;
    if (!run_one_traj(hp, dH, aud)) {
      fprintf(stderr, "FATAL [%s traj %d]: solve audit failed: %s\n", chain_id.c_str(), next_traj, aud.fail_reason.c_str());
      save_checkpoint();
      release_hasenbusch_state(); destroyHMCQuda(); freeGaugeQuda(); endQuda(); finalizeComms();
      return 1;
    }

    // Exact Metropolis accept/reject (seeded deterministically per trajectory)
    std::mt19937_64 met_rng(seed_traj ^ 0xD1B54A32D192ED03ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double r_val = u01(met_rng);
    double acc_prob = (dH <= 0.0) ? 1.0 : std::exp(-dH);
    bool accepted = (dH <= 0.0) || (r_val < acc_prob);

    if (accepted) {
      total_accepted++;
      saveGaugeQuda(hostGauge, &gp);
      cur_obs = compute_full_observables(gauge_buf.data(), X, anti_periodic);
      gaugeObservablesQuda(&gobs);
      cur_q = gobs.qcharge;
      cur_ploop_re = gobs.ploop[0];
      cur_ploop_im = gobs.ploop[1];
      if (std::fabs(gobs.plaquette[0] - cur_obs.plaquette) > 1e-11 ||
          cur_obs.su3_u_err > 1e-11 || cur_obs.su3_det_err > 1e-11) {
        fprintf(stderr, "FATAL [%s traj %d]: observable/SU3 mismatch! plaq_diff=%.3e u_err=%.3e det_err=%.3e\n",
                chain_id.c_str(), next_traj, std::fabs(gobs.plaquette[0] - cur_obs.plaquette),
                cur_obs.su3_u_err, cur_obs.su3_det_err);
        if (mg_prec) destroyMultigridQuda(mg_prec);
        release_hasenbusch_state(); destroyHMCQuda(); freeGaugeQuda(); endQuda(); finalizeComms();
        return 1;
      }
      if (mg_prec) {
        mg_param.thin_update_only = (mg_refresh > 0 && total_accepted % mg_refresh == 0) ? QUDA_BOOLEAN_FALSE : QUDA_BOOLEAN_TRUE;
        updateMultigridQuda(mg_prec, &mg_param);
      }
    } else {
      // Exact rejection self-transition: restore gauge to device and retain exact prior observables
      std::memcpy(gauge_buf.data(), gauge_bkup.data(), gauge_bytes);
      loadGaugeQuda(hostGauge, &gp);
      quda::hmcRefreshResidentGaugeState(ip);
    }

    completed = next_traj;
    ran_this_call++;
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double end_unix = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();

    std::ostringstream row;
    row << std::setprecision(17)
        << "{\"chain_id\":\"" << chain_id << "\","
        << "\"trajectory\":" << completed << ","
        << "\"seed_traj\":" << seed_traj << ","
        << "\"accepted\":" << (accepted ? "true" : "false") << ","
        << "\"delta_h\":" << dH << ","
        << "\"h_initial\":" << aud.h_init << ","
        << "\"h_final\":" << aud.h_final << ","
        << "\"acceptance_uniform\":" << r_val << ","
        << "\"seconds\":" << elapsed << ","
        << "\"end_unix\":" << end_unix << ","
        << "\"solves_count\":" << aud.parsed_solves << ","
        << "\"cg_iters_total\":" << aud.parsed_iters << ","
        << "\"cg_iter_max\":" << aud.iter_max << ","
        << "\"max_true_res\":" << aud.max_true_res << ","
        << "\"su3_u_err\":" << cur_obs.su3_u_err << ","
        << "\"su3_det_err\":" << cur_obs.su3_det_err << ","
        << "\"qcharge\":" << cur_q << ","
        << "\"ploop_re\":" << cur_ploop_re << ","
        << "\"ploop_im\":" << cur_ploop_im << ","
        << "\"aborted\":false,"
        << "\"solver_breakdowns\":0,"
        << "\"full_observables_before\":" << obs_json(obs_before) << ","
        << "\"full_observables\":" << obs_json(cur_obs)
        << "}\n";
    jlog << row.str();
    jlog.flush();

    printf("[%s] traj=%4d acc=%d (%.1f%%) dH=%+8.4f plaq=%.6f rect=%.6f Q=%+6.2f iters=%5d res=%.2e t=%.2fs\n",
           chain_id.c_str(), completed, accepted ? 1 : 0, 100.0 * total_accepted / completed,
           dH, cur_obs.plaquette, cur_obs.rectangle, cur_q, aud.parsed_iters, aud.max_true_res, elapsed);

    if (checkpoint_every > 0 && completed % checkpoint_every == 0) {
      save_checkpoint();
    }

    if (save_config_every > 0 && completed >= save_config_start &&
        ((completed - save_config_start) % save_config_every == 0)) {
      std::string cdir = config_dir.empty() ? (out_dir + "/configs") : config_dir;
      mkdir(cdir.c_str(), 0775);
      char fname[64];
      std::snprintf(fname, sizeof(fname), "cfg_%06d.bin", completed);
      std::string cpath = cdir + "/" + fname;
      if (!write_atomic(cpath, gauge_buf.data(), gauge_bytes)) {
        fprintf(stderr, "FATAL [%s traj %d]: Failed writing archived config %s\n",
                chain_id.c_str(), completed, cpath.c_str());
        save_checkpoint();
        release_hasenbusch_state(); destroyHMCQuda(); freeGaugeQuda(); endQuda(); finalizeComms();
        return 1;
      }
      std::string sha = compute_sha256(gauge_buf.data(), gauge_bytes);
      std::ofstream cmf(cdir + "/manifest.jsonl", std::ios::app);
      if (cmf) {
        std::ostringstream mrow;
        mrow << std::setprecision(17)
             << "{\"chain_id\":\"" << chain_id << "\","
             << "\"trajectory\":" << completed << ","
             << "\"filename\":\"" << fname << "\","
             << "\"bytes\":" << gauge_bytes << ","
             << "\"sha256\":\"" << sha << "\","
             << "\"accepted\":" << (accepted ? "true" : "false") << ","
             << "\"plaquette\":" << cur_obs.plaquette << ","
             << "\"rectangle\":" << cur_obs.rectangle << ","
             << "\"qcharge\":" << cur_q << ","
             << "\"ploop_re\":" << cur_ploop_re << ","
             << "\"ploop_im\":" << cur_ploop_im << ","
             << "\"su3_u_err\":" << cur_obs.su3_u_err << ","
             << "\"su3_det_err\":" << cur_obs.su3_det_err
             << "}\n";
        cmf << mrow.str();
        cmf.flush();
      }
      printf("SAVED_CONFIG chain=%s traj=%d file=%s sha256=%s\n",
             chain_id.c_str(), completed, cpath.c_str(), sha.substr(0, 16).c_str());
    }
  }

  save_checkpoint();
  jlog.close();
  if (mg_prec) destroyMultigridQuda(mg_prec);
  release_hasenbusch_state();
  destroyHMCQuda();
  freeGaugeQuda();
  endQuda();
  finalizeComms();
  return 0;
}
