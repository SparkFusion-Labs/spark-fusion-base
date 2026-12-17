#pragma once
/*
 * stout_smear.hpp — Exact FP64 4D Analytic Stout Smearing & Reverse-Mode Force Pullback
 * (Morningstar & Peardon, Phys. Rev. D 69 (2004) 054501, hep-lat/0311018)
 *
 * Uses exact 3x3 Hermitian Jacobi eigendecomposition + Daleckii-Krein Frechet derivative
 * for exp(i Q), guaranteeing machine precision (~1e-15) across all Q including Q = 0 and
 * degenerate eigenvalues without Cayley-Hamilton denominator cancellation.
 *
 * Gauge layout: QUDA QDP host layout [dir=0..3][parity=0..1][cb=0..V/2-1][18 doubles]
 * (row-major 3x3 complex128, strictly periodic physical SU(3) links).
 */

#include <cmath>
#include <complex>
#include <cstring>
#include <vector>
#include <omp.h>

namespace path_a {

using cd = std::complex<double>;

struct Mat3 {
  cd e[3][3];
};

inline Mat3 m3_zero() {
  Mat3 m{};
  return m;
}

inline Mat3 m3_eye() {
  Mat3 m{};
  m.e[0][0] = m.e[1][1] = m.e[2][2] = cd(1.0, 0.0);
  return m;
}

inline Mat3 m3_load(const double *p) {
  Mat3 m;
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) {
      int k = 2 * (r * 3 + c);
      m.e[r][c] = cd(p[k], p[k + 1]);
    }
  return m;
}

inline void m3_store(double *p, const Mat3 &m) {
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) {
      int k = 2 * (r * 3 + c);
      p[k]     = m.e[r][c].real();
      p[k + 1] = m.e[r][c].imag();
    }
}

inline Mat3 m3_add(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o.e[i][j] = a.e[i][j] + b.e[i][j];
  return o;
}

inline Mat3 m3_sub(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o.e[i][j] = a.e[i][j] - b.e[i][j];
  return o;
}

inline Mat3 m3_scale(const Mat3 &a, cd s) {
  Mat3 o;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o.e[i][j] = a.e[i][j] * s;
  return o;
}

inline Mat3 m3_dag(const Mat3 &a) {
  Mat3 o;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o.e[i][j] = std::conj(a.e[j][i]);
  return o;
}

inline Mat3 m3_mul(const Mat3 &a, const Mat3 &b) {
  Mat3 o{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      o.e[i][j] = a.e[i][0] * b.e[0][j] + a.e[i][1] * b.e[1][j] + a.e[i][2] * b.e[2][j];
  return o;
}

inline Mat3 m3_mul_dag(const Mat3 &a, const Mat3 &b) {
  Mat3 o{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      o.e[i][j] = a.e[i][0] * std::conj(b.e[j][0]) + a.e[i][1] * std::conj(b.e[j][1]) + a.e[i][2] * std::conj(b.e[j][2]);
  return o;
}

inline Mat3 m3_dag_mul(const Mat3 &a, const Mat3 &b) {
  Mat3 o{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      o.e[i][j] = std::conj(a.e[0][i]) * b.e[0][j] + std::conj(a.e[1][i]) * b.e[1][j] + std::conj(a.e[2][i]) * b.e[2][j];
  return o;
}

inline cd m3_tr(const Mat3 &a) {
  return a.e[0][0] + a.e[1][1] + a.e[2][2];
}

inline cd m3_det(const Mat3 &a) {
  return a.e[0][0] * (a.e[1][1] * a.e[2][2] - a.e[1][2] * a.e[2][1])
       - a.e[0][1] * (a.e[1][0] * a.e[2][2] - a.e[1][2] * a.e[2][0])
       + a.e[0][2] * (a.e[1][0] * a.e[2][1] - a.e[1][1] * a.e[2][0]);
}

/* Traceless anti-Hermitian projection: TA(M) = 0.5*(M - M^dag) - (1/6)*Tr(M - M^dag)*I */
inline Mat3 m3_ta(const Mat3 &M) {
  Mat3 A;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      A.e[i][j] = 0.5 * (M.e[i][j] - std::conj(M.e[j][i]));
  cd tr = (A.e[0][0] + A.e[1][1] + A.e[2][2]) / 3.0;
  A.e[0][0] -= tr;
  A.e[1][1] -= tr;
  A.e[2][2] -= tr;
  return A;
}

/* Traceless Hermitian projection: TH(M) = 0.5*(M + M^dag) - (1/6)*Tr(M + M^dag)*I */
inline Mat3 m3_th(const Mat3 &M) {
  Mat3 H;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      H.e[i][j] = 0.5 * (M.e[i][j] + std::conj(M.e[j][i]));
  cd tr = (H.e[0][0] + H.e[1][1] + H.e[2][2]) / 3.0;
  H.e[0][0] -= tr;
  H.e[1][1] -= tr;
  H.e[2][2] -= tr;
  return H;
}

inline Mat3 m3_project_su3(const Mat3 &in) {
  Mat3 m = in;
  double n0 = std::norm(m.e[0][0]) + std::norm(m.e[0][1]) + std::norm(m.e[0][2]);
  if (n0 < 1e-30) return m3_eye();
  double inv0 = 1.0 / std::sqrt(n0);
  for (int c = 0; c < 3; c++) m.e[0][c] *= inv0;
  cd dot = std::conj(m.e[0][0]) * m.e[1][0] + std::conj(m.e[0][1]) * m.e[1][1] + std::conj(m.e[0][2]) * m.e[1][2];
  for (int c = 0; c < 3; c++) m.e[1][c] -= dot * m.e[0][c];
  double n1 = std::norm(m.e[1][0]) + std::norm(m.e[1][1]) + std::norm(m.e[1][2]);
  if (n1 < 1e-30) return m3_eye();
  double inv1 = 1.0 / std::sqrt(n1);
  for (int c = 0; c < 3; c++) m.e[1][c] *= inv1;
  m.e[2][0] = std::conj(m.e[0][1] * m.e[1][2] - m.e[0][2] * m.e[1][1]);
  m.e[2][1] = std::conj(m.e[0][2] * m.e[1][0] - m.e[0][0] * m.e[1][2]);
  m.e[2][2] = std::conj(m.e[0][0] * m.e[1][1] - m.e[0][1] * m.e[1][0]);
  return m;
}

/*
 * Exact 3x3 Hermitian eigendecomposition via complex Jacobi:
 *   Q = V * diag(eval[0], eval[1], eval[2]) * V^dag
 * Accurate to machine precision (~1e-16) for all Hermitian Q, including degenerate / zero Q.
 */
inline void hermitian3_eig(const Mat3 &Q, double eval[3], Mat3 &V) {
  Mat3 H = Q;
  for (int i = 0; i < 3; i++) {
    H.e[i][i] = cd(H.e[i][i].real(), 0.0);
    for (int j = i + 1; j < 3; j++) {
      cd avg = 0.5 * (H.e[i][j] + std::conj(H.e[j][i]));
      H.e[i][j] = avg;
      H.e[j][i] = std::conj(avg);
    }
  }
  V = m3_eye();
  static constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int sw = 0; sw < 14; sw++) {
    double off = 0.0;
    for (int p = 0; p < 3; p++) {
      int i = pairs[p][0], j = pairs[p][1];
      cd hij = H.e[i][j];
      double mag = std::abs(hij);
      off += mag;
      if (mag < 1e-16) continue;
      cd ph = hij / mag; // |ph| = 1, conj(ph) * hij = mag > 0
      double diff = H.e[j][j].real() - H.e[i][i].real();
      double tau = diff / (2.0 * mag);
      double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
      double c = 1.0 / std::sqrt(1.0 + t * t);
      double s = t * c;
      cd s_ph = s * ph;
      cd s_cph = s * std::conj(ph);
      // Apply Givens rotation G: col i' = c*col_i - s*conj(ph)*col_j, col j' = s*ph*col_i + c*col_j
      // So H <- G^dag H G
      for (int k = 0; k < 3; k++) {
        cd hki = H.e[k][i], hkj = H.e[k][j];
        H.e[k][i] = c * hki - s_cph * hkj;
        H.e[k][j] = s_ph * hki + c * hkj;
      }
      for (int k = 0; k < 3; k++) {
        cd hik = H.e[i][k], hjk = H.e[j][k];
        H.e[i][k] = c * hik - s_ph * hjk;
        H.e[j][k] = s_cph * hik + c * hjk;
      }
      H.e[i][j] = cd(0.0, 0.0);
      H.e[j][i] = cd(0.0, 0.0);
      H.e[i][i] = cd(H.e[i][i].real(), 0.0);
      H.e[j][j] = cd(H.e[j][j].real(), 0.0);
      for (int k = 0; k < 3; k++) {
        cd vki = V.e[k][i], vkj = V.e[k][j];
        V.e[k][i] = c * vki - s_cph * vkj;
        V.e[k][j] = s_ph * vki + c * vkj;
      }
    }
    if (off < 1e-15) break;
  }
  eval[0] = H.e[0][0].real();
  eval[1] = H.e[1][1].real();
  eval[2] = H.e[2][2].real();
}

/* Exact exp(i * Q) for 3x3 Hermitian traceless Q */
inline Mat3 m3_exp_iQ(const Mat3 &Q) {
  double eval[3];
  Mat3 V;
  hermitian3_eig(Q, eval, V);
  cd d[3] = {std::exp(cd(0.0, eval[0])), std::exp(cd(0.0, eval[1])), std::exp(cd(0.0, eval[2]))};
  Mat3 R{};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      R.e[i][j] = V.e[i][0] * d[0] * std::conj(V.e[j][0])
                + V.e[i][1] * d[1] * std::conj(V.e[j][1])
                + V.e[i][2] * d[2] * std::conj(V.e[j][2]);
  return R;
}

/*
 * Exact Daleckii-Krein Frechet derivative of exp(i Q):
 * Given Hermitian traceless Q and arbitrary 3x3 matrix M = U * Sigma',
 * returns (exp(i Q), Gamma) such that for any Hermitian traceless delta_Q:
 *   Tr( delta(exp(i Q)) * M ) = Tr( delta_Q * Gamma )
 */
inline void m3_exp_iQ_and_frechet(const Mat3 &Q, const Mat3 &M, Mat3 &expQ_out, Mat3 &Gamma_out) {
  double lam[3];
  Mat3 V;
  hermitian3_eig(Q, lam, V);
  cd e_lam[3] = {std::exp(cd(0.0, lam[0])), std::exp(cd(0.0, lam[1])), std::exp(cd(0.0, lam[2]))};

  // exp(i Q) = V diag(e^{i lam}) V^dag
  expQ_out = m3_zero();
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      expQ_out.e[i][j] = V.e[i][0] * e_lam[0] * std::conj(V.e[j][0])
                       + V.e[i][1] * e_lam[1] * std::conj(V.e[j][1])
                       + V.e[i][2] * e_lam[2] * std::conj(V.e[j][2]);

  // M_tilde = V^dag M V
  Mat3 Mt = m3_mul(m3_dag_mul(V, M), V);
  Mat3 Gt;
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b < 3; b++) {
      double diff = lam[a] - lam[b];
      cd phi;
      if (std::fabs(diff) > 1e-6) {
        phi = (e_lam[a] - e_lam[b]) / diff;
      } else {
        double avg = 0.5 * (lam[a] + lam[b]);
        double d2 = diff * diff;
        double sinc_half = 1.0 - d2 / 24.0 + (d2 * d2) / 1920.0;
        phi = cd(0.0, 1.0) * std::exp(cd(0.0, avg)) * sinc_half;
      }
      Gt.e[a][b] = Mt.e[a][b] * phi;
    }
  }
  Gamma_out = m3_mul_dag(m3_mul(V, Gt), V);
}

inline size_t qdp_idx(int dir, int x, int y, int z, int t, const int X[4], size_t V, size_t Vh) {
  size_t lex = (size_t)x + (size_t)X[0] * ((size_t)y + (size_t)X[1] * ((size_t)z + (size_t)X[2] * (size_t)t));
  size_t parity = (size_t)((x + y + z + t) & 1);
  return (size_t)dir * V + parity * Vh + (lex >> 1);
}

inline Mat3 load_link(const std::vector<double> &U, int dir, int x, int y, int z, int t,
                      const int X[4], size_t V, size_t Vh) {
  return m3_load(U.data() + 18 * qdp_idx(dir, x, y, z, t, X, V, Vh));
}

inline void store_link(std::vector<double> &U, int dir, int x, int y, int z, int t,
                       const int X[4], size_t V, size_t Vh, const Mat3 &m) {
  m3_store(U.data() + 18 * qdp_idx(dir, x, y, z, t, X, V, Vh), m);
}

/* Compute 4D weighted staple sum C_mu(x) = rho * sum_{nu != mu} (S_fwd + S_bwd) going x -> x + mu */
inline Mat3 compute_stout_staple(const std::vector<double> &U, int mu, int x, int y, int z, int t,
                                 const int X[4], size_t V, size_t Vh, double rho) {
  int c[4] = {x, y, z, t};
  int cpm[4] = {x, y, z, t};
  cpm[mu] = (cpm[mu] + 1) % X[mu];
  Mat3 C = m3_zero();
  for (int nu = 0; nu < 4; nu++) {
    if (nu == mu) continue;
    // Forward staple: U_nu(x) U_mu(x+nu) U_nu^dag(x+mu)
    int cpn[4] = {c[0], c[1], c[2], c[3]};
    cpn[nu] = (cpn[nu] + 1) % X[nu];
    Mat3 a1 = load_link(U, nu, c[0], c[1], c[2], c[3], X, V, Vh);
    Mat3 a2 = load_link(U, mu, cpn[0], cpn[1], cpn[2], cpn[3], X, V, Vh);
    Mat3 a3 = load_link(U, nu, cpm[0], cpm[1], cpm[2], cpm[3], X, V, Vh);
    C = m3_add(C, m3_mul_dag(m3_mul(a1, a2), a3));

    // Backward staple: U_nu^dag(x-nu) U_mu(x-nu) U_nu(x-nu+mu)
    int cmn[4] = {c[0], c[1], c[2], c[3]};
    cmn[nu] = (cmn[nu] + X[nu] - 1) % X[nu];
    int cmnpm[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
    cmnpm[nu] = (cmnpm[nu] + X[nu] - 1) % X[nu];
    Mat3 b1 = load_link(U, nu, cmn[0], cmn[1], cmn[2], cmn[3], X, V, Vh);
    Mat3 b2 = load_link(U, mu, cmn[0], cmn[1], cmn[2], cmn[3], X, V, Vh);
    Mat3 b3 = load_link(U, nu, cmnpm[0], cmnpm[1], cmnpm[2], cmnpm[3], X, V, Vh);
    C = m3_add(C, m3_mul(m3_dag_mul(b1, b2), b3));
  }
  return m3_scale(C, rho);
}

/* Single forward 4D stout smearing step: U_out = exp(i Q(U_in)) U_in */
inline void stout_smear_step(const std::vector<double> &U_in, std::vector<double> &U_out,
                             const int X[4], double rho) {
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  size_t Vh = V / 2;
  U_out.resize(4 * V * 18);

  #pragma omp parallel for collapse(2) schedule(static)
  for (int t = 0; t < X[3]; t++) {
    for (int z = 0; z < X[2]; z++) {
      for (int y = 0; y < X[1]; y++) {
        for (int x = 0; x < X[0]; x++) {
          for (int mu = 0; mu < 4; mu++) {
            Mat3 U = load_link(U_in, mu, x, y, z, t, X, V, Vh);
            Mat3 C = compute_stout_staple(U_in, mu, x, y, z, t, X, V, Vh, rho);
            Mat3 Omega = m3_mul_dag(C, U);
            // Q = (i/2)(Omega^dag - Omega) - (i/6)Tr(Omega^dag - Omega) = -i * TA(Omega)
            Mat3 Q = m3_scale(m3_ta(Omega), cd(0.0, -1.0));
            Mat3 Up = m3_mul(m3_exp_iQ(Q), U);
            store_link(U_out, mu, x, y, z, t, X, V, Vh, Up);
          }
        }
      }
    }
  }
}

/*
 * Exact reverse-mode pullback for one 4D stout smearing step U' = exp(i Q(U)) U:
 * Given Sigma_out (= Sigma' such that dS = Re Tr(dU' * Sigma')) on U',
 * computes Sigma_in (= Sigma such that dS = Re Tr(dU * Sigma)) on U.
 * Pure gather formulation -> 100% OpenMP thread-safe with zero race conditions!
 */
inline void stout_pullback_step(const std::vector<double> &U_in,
                                const std::vector<double> &Sigma_out,
                                std::vector<double> &Sigma_in,
                                const int X[4], double rho) {
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  size_t Vh = V / 2;
  Sigma_in.resize(4 * V * 18);

  // Pass 1: At every link (x, mu), compute:
  //   - direct term + C^dag Lambda term -> stored directly into Sigma_in
  //   - W_mu(x) = U_mu^dag(x) * Lambda_mu(x) -> stored in W_buf for gather Pass 2
  std::vector<double> W_buf(4 * V * 18, 0.0);

  #pragma omp parallel for collapse(2) schedule(static)
  for (int t = 0; t < X[3]; t++) {
    for (int z = 0; z < X[2]; z++) {
      for (int y = 0; y < X[1]; y++) {
        for (int x = 0; x < X[0]; x++) {
          for (int mu = 0; mu < 4; mu++) {
            Mat3 U = load_link(U_in, mu, x, y, z, t, X, V, Vh);
            Mat3 Sp = load_link(Sigma_out, mu, x, y, z, t, X, V, Vh);
            Mat3 C = compute_stout_staple(U_in, mu, x, y, z, t, X, V, Vh, rho);
            Mat3 Omega = m3_mul_dag(C, U);
            Mat3 Q = m3_scale(m3_ta(Omega), cd(0.0, -1.0));

            Mat3 M = m3_mul(U, Sp);
            Mat3 expQ, Gamma;
            m3_exp_iQ_and_frechet(Q, M, expQ, Gamma);

            // Lambda_H = TH(Gamma), Lambda = -i * Lambda_H (anti-Hermitian traceless)
            Mat3 LamH = m3_th(Gamma);
            Mat3 Lam = m3_scale(LamH, cd(0.0, -1.0));

            // Direct term: Sigma' * exp(i Q)
            // Omega = C U^dag -> dU^dag term gives -C^dag * Lambda
            Mat3 direct = m3_mul(Sp, expQ);
            Mat3 cdag_lam = m3_dag_mul(C, Lam);
            store_link(Sigma_in, mu, x, y, z, t, X, V, Vh, m3_sub(direct, cdag_lam));

            // W_mu(x) = U_mu^dag(x) * Lambda_mu(x)
            Mat3 W = m3_dag_mul(U, Lam);
            store_link(W_buf, mu, x, y, z, t, X, V, Vh, W);
          }
        }
      }
    }
  }

  // Pass 2: Gather all 6 staple-derivative contributions onto each link (x, mu)
  // Every link U_mu(x) appears in 6 staples of neighboring links:
  // For each nu != mu:
  //   (1) Forward staple of (x, nu) along +mu:  S_{nu,mu}^fwd(x) = U_mu(x) U_nu(x+mu) U_mu^dag(x+nu)
  //       -> dU_mu(x) gets:  rho * U_nu(x+mu) * U_mu^dag(x+nu) * W_nu(x)
  //   (2) Forward staple of (x-nu, mu) along +nu: S_{mu,nu}^fwd(x-nu) = U_nu(x-nu) U_mu(x) U_nu^dag(x-nu+mu)
  //       -> dU_mu(x) gets:  rho * U_nu^dag(x-nu+mu) * W_mu(x-nu) * U_nu(x-nu)
  //   (3) Forward staple of (x-nu, nu) along +mu: S_{nu,mu}^fwd(x-nu) = U_mu(x-nu) U_nu(x-nu+mu) U_mu^dag(x)
  //       -> dU_mu^dag(x) -> dagger gives: rho * (W_nu(x-nu) * U_mu(x-nu) * U_nu(x-nu+mu))^dag
  //          = rho * U_nu^dag(x-nu+mu) * U_mu^dag(x-nu) * W_nu^dag(x-nu)
  //   (4) Backward staple of (x+mu, nu) along -mu: S_{nu,mu}^bwd(x+mu) = U_mu^dag(x) U_nu(x) U_mu(x+nu)
  //       -> dU_mu^dag(x) -> dagger gives: rho * W_nu^dag(x+mu) * U_mu^dag(x+nu) * U_nu^dag(x)
  //   (5) Backward staple of (x+nu, mu) along -nu: S_{mu,nu}^bwd(x+nu) = U_nu^dag(x) U_mu(x) U_nu(x+mu)
  //       -> dU_mu(x) gets:  rho * U_nu(x+mu) * W_mu(x+nu) * U_nu^dag(x)
  //   (6) Backward staple of (x+mu-nu, nu) along -mu: S_{nu,mu}^bwd(x+mu-nu) = U_mu^dag(x-nu) U_nu(x-nu) U_mu(x)
  //       -> dU_mu(x) gets:  rho * W_nu(x+mu-nu) * U_mu^dag(x-nu) * U_nu(x-nu)
  #pragma omp parallel for collapse(2) schedule(static)
  for (int t = 0; t < X[3]; t++) {
    for (int z = 0; z < X[2]; z++) {
      for (int y = 0; y < X[1]; y++) {
        for (int x = 0; x < X[0]; x++) {
          int c[4] = {x, y, z, t};
          for (int mu = 0; mu < 4; mu++) {
            int cpm[4] = {c[0], c[1], c[2], c[3]};
            cpm[mu] = (cpm[mu] + 1) % X[mu];
            Mat3 acc = load_link(Sigma_in, mu, c[0], c[1], c[2], c[3], X, V, Vh);

            for (int nu = 0; nu < 4; nu++) {
              if (nu == mu) continue;
              int cpn[4] = {c[0], c[1], c[2], c[3]};
              cpn[nu] = (cpn[nu] + 1) % X[nu];
              int cmn[4] = {c[0], c[1], c[2], c[3]};
              cmn[nu] = (cmn[nu] + X[nu] - 1) % X[nu];
              int cpm_mn[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
              cpm_mn[nu] = (cpm_mn[nu] + X[nu] - 1) % X[nu];

              Mat3 U_nu_x       = load_link(U_in, nu, c[0], c[1], c[2], c[3], X, V, Vh);
              Mat3 U_nu_xpm     = load_link(U_in, nu, cpm[0], cpm[1], cpm[2], cpm[3], X, V, Vh);
              Mat3 U_mu_xpn     = load_link(U_in, mu, cpn[0], cpn[1], cpn[2], cpn[3], X, V, Vh);
              Mat3 U_nu_xmn     = load_link(U_in, nu, cmn[0], cmn[1], cmn[2], cmn[3], X, V, Vh);
              Mat3 U_mu_xmn     = load_link(U_in, mu, cmn[0], cmn[1], cmn[2], cmn[3], X, V, Vh);
              Mat3 U_nu_xpm_mn  = load_link(U_in, nu, cpm_mn[0], cpm_mn[1], cpm_mn[2], cpm_mn[3], X, V, Vh);

              Mat3 W_nu_x       = load_link(W_buf, nu, c[0], c[1], c[2], c[3], X, V, Vh);
              Mat3 W_mu_xmn     = load_link(W_buf, mu, cmn[0], cmn[1], cmn[2], cmn[3], X, V, Vh);
              Mat3 W_nu_xmn     = load_link(W_buf, nu, cmn[0], cmn[1], cmn[2], cmn[3], X, V, Vh);
              Mat3 W_nu_xpm     = load_link(W_buf, nu, cpm[0], cpm[1], cpm[2], cpm[3], X, V, Vh);
              Mat3 W_mu_xpn     = load_link(W_buf, mu, cpn[0], cpn[1], cpn[2], cpn[3], X, V, Vh);
              Mat3 W_nu_xpm_mn  = load_link(W_buf, nu, cpm_mn[0], cpm_mn[1], cpm_mn[2], cpm_mn[3], X, V, Vh);

              Mat3 sum_nu = m3_zero();
              // (1)
              sum_nu = m3_add(sum_nu, m3_mul(m3_mul_dag(U_nu_xpm, U_mu_xpn), W_nu_x));
              // (2)
              sum_nu = m3_add(sum_nu, m3_mul(m3_dag_mul(U_nu_xpm_mn, W_mu_xmn), U_nu_xmn));
              // (3)
              sum_nu = m3_add(sum_nu, m3_dag(m3_mul(m3_mul(W_nu_xmn, U_mu_xmn), U_nu_xpm_mn)));
              // (4)
              sum_nu = m3_add(sum_nu, m3_mul_dag(m3_mul_dag(m3_dag(W_nu_xpm), U_mu_xpn), U_nu_x));
              // (5)
              sum_nu = m3_add(sum_nu, m3_mul_dag(m3_mul(U_nu_xpm, W_mu_xpn), U_nu_x));
              // (6)
              sum_nu = m3_add(sum_nu, m3_mul(m3_mul_dag(W_nu_xpm_mn, U_mu_xmn), U_nu_xmn));

              acc = m3_add(acc, m3_scale(sum_nu, rho));
            }
            store_link(Sigma_in, mu, c[0], c[1], c[2], c[3], X, V, Vh, acc);
          }
        }
      }
    }
  }
}

/* Multi-level 4D stout smearing stack: levels[0] = thin U, levels[n_stout] = fully smeared U' */
inline void stout_smear_stack(const std::vector<double> &U_thin, int n_stout, double rho,
                              const int X[4], std::vector<std::vector<double>> &levels) {
  levels.resize(n_stout + 1);
  levels[0] = U_thin;
  for (int k = 0; k < n_stout; k++) {
    stout_smear_step(levels[k], levels[k + 1], X, rho);
  }
}

/*
 * Pull back a traceless anti-Hermitian momentum force F_mom_smeared (QUDA convention:
 * delta S = -0.5 * Re Tr(eps * F_mom) for U' -> exp(eps) U') from U^{(n_stout)} to U^{(0)}.
 * Returns traceless anti-Hermitian F_mom_thin on U^{(0)} in the exact same QUDA convention!
 */
inline void stout_pullback_mom_force(const std::vector<std::vector<double>> &levels,
                                     const std::vector<double> &F_mom_smeared,
                                     std::vector<double> &F_mom_thin,
                                     const int X[4], double rho) {
  int n_stout = (int)levels.size() - 1;
  if (n_stout <= 0) {
    F_mom_thin = F_mom_smeared;
    return;
  }
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  size_t n_links = 4 * V;

  // By SU(3) tangent-space identity: Sigma_eff = U'^dag * F_mom'
  std::vector<double> Sigma_cur(n_links * 18);
  const auto &U_top = levels[n_stout];
  #pragma omp parallel for schedule(static)
  for (size_t idx = 0; idx < n_links; idx++) {
    Mat3 Up = m3_load(U_top.data() + 18 * idx);
    Mat3 Fp = m3_load(F_mom_smeared.data() + 18 * idx);
    m3_store(Sigma_cur.data() + 18 * idx, m3_dag_mul(Up, Fp));
  }

  std::vector<double> Sigma_prev;
  for (int k = n_stout - 1; k >= 0; k--) {
    stout_pullback_step(levels[k], Sigma_cur, Sigma_prev, X, rho);
    Sigma_cur.swap(Sigma_prev);
  }

  // Project onto traceless anti-Hermitian momentum on thin links: F_mom_thin = TA(U_0 * Sigma_0)
  F_mom_thin.resize(n_links * 18);
  const auto &U0 = levels[0];
  #pragma omp parallel for schedule(static)
  for (size_t idx = 0; idx < n_links; idx++) {
    Mat3 U = m3_load(U0.data() + 18 * idx);
    Mat3 S = m3_load(Sigma_cur.data() + 18 * idx);
    m3_store(F_mom_thin.data() + 18 * idx, m3_ta(m3_mul(U, S)));
  }
}

/* Tree-level Symanzik (Luscher-Weisz) gauge action:
   S_g = (beta/3) * sum_x [ c0 * sum_{mu<nu} Re Tr(1 - P_{mu,nu}) + c1 * sum_{mu!=nu} Re Tr(1 - R_{mu,nu}) ]
   Also outputs average plaquette and rectangle (normalized to 1 on unit gauge). */
inline double symanzik_gauge_action(const std::vector<double> &U, const int X[4],
                                    double beta, double c0, double c1,
                                    double *plaq_out = nullptr, double *rect_out = nullptr) {
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  size_t Vh = V / 2;
  int n_tz = X[3] * X[2];
  std::vector<double> tz_plaq(n_tz, 0.0), tz_rect(n_tz, 0.0);

  #pragma omp parallel for collapse(2) schedule(static)
  for (int t = 0; t < X[3]; t++) {
    for (int z = 0; z < X[2]; z++) {
      double lp = 0.0, lr = 0.0;
      for (int y = 0; y < X[1]; y++) {
        for (int x = 0; x < X[0]; x++) {
          int c[4] = {x, y, z, t};
          for (int mu = 0; mu < 4; mu++) {
            int cpm[4] = {c[0], c[1], c[2], c[3]};
            cpm[mu] = (cpm[mu] + 1) % X[mu];
            int cp2m[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
            cp2m[mu] = (cp2m[mu] + 1) % X[mu];
            Mat3 U_mu_x   = load_link(U, mu, c[0], c[1], c[2], c[3], X, V, Vh);
            Mat3 U_mu_xpm = load_link(U, mu, cpm[0], cpm[1], cpm[2], cpm[3], X, V, Vh);
            Mat3 U_mu_2   = m3_mul(U_mu_x, U_mu_xpm);

            for (int nu = 0; nu < 4; nu++) {
              if (nu == mu) continue;
              int cpn[4] = {c[0], c[1], c[2], c[3]};
              cpn[nu] = (cpn[nu] + 1) % X[nu];
              int cpmn[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
              cpmn[nu] = (cpmn[nu] + 1) % X[nu];

              Mat3 U_nu_x   = load_link(U, nu, c[0], c[1], c[2], c[3], X, V, Vh);
              Mat3 U_mu_xpn = load_link(U, mu, cpn[0], cpn[1], cpn[2], cpn[3], X, V, Vh);

              if (mu < nu) {
                Mat3 U_nu_xpm = load_link(U, nu, cpm[0], cpm[1], cpm[2], cpm[3], X, V, Vh);
                Mat3 P = m3_mul_dag(m3_mul_dag(m3_mul(U_mu_x, U_nu_xpm), U_mu_xpn), U_nu_x);
                lp += m3_tr(P).real();
              }

              // 2x1 rectangle: 2 steps in mu, 1 step in nu (all 12 ordered pairs mu != nu!)
              Mat3 U_nu_xp2m = load_link(U, nu, cp2m[0], cp2m[1], cp2m[2], cp2m[3], X, V, Vh);
              Mat3 U_mu_xpmn = load_link(U, mu, cpmn[0], cpmn[1], cpmn[2], cpmn[3], X, V, Vh);
              Mat3 R = m3_mul_dag(m3_mul_dag(m3_mul_dag(m3_mul(U_mu_2, U_nu_xp2m), U_mu_xpmn), U_mu_xpn), U_nu_x);
              lr += m3_tr(R).real();
            }
          }
        }
      }
      tz_plaq[t * X[2] + z] = lp;
      tz_rect[t * X[2] + z] = lr;
    }
  }
  double sum_plaq_tr = 0.0, sum_rect_tr = 0.0;
  for (int i = 0; i < n_tz; i++) { sum_plaq_tr += tz_plaq[i]; sum_rect_tr += tz_rect[i]; }

  double n_plaq = 6.0 * (double)V;
  double n_rect = 12.0 * (double)V;
  if (plaq_out) *plaq_out = sum_plaq_tr / (3.0 * n_plaq);
  if (rect_out) *rect_out = sum_rect_tr / (3.0 * n_rect);
  double S_plaq = c0 * (3.0 * n_plaq - sum_plaq_tr);
  double S_rect = c1 * (3.0 * n_rect - sum_rect_tr);
  return (beta / 3.0) * (S_plaq + S_rect);
}

/* Build MILC/QUDA 10-real anti-Hermitian momentum <-> 18-real 3x3 matrix conversions */
inline void mom10_to_mat18(const double *mom10, double *mat18, size_t n_links) {
  #pragma omp parallel for schedule(static)
  for (size_t idx = 0; idx < n_links; idx++) {
    const double *m = mom10 + 10 * idx;
    // QUDA MILC 10-float anti-Hermitian layout:
    // m[0],m[1] = (0,1); m[2],m[3] = (0,2); m[4],m[5] = (1,2);
    // m[6] = Im(0,0); m[7] = Im(1,1); m[8] = Im(2,2); m[9] = 0
    Mat3 A{};
    A.e[0][0] = cd(0.0, m[6]);
    A.e[1][1] = cd(0.0, m[7]);
    A.e[2][2] = cd(0.0, m[8]);
    A.e[0][1] = cd(m[0], m[1]);
    A.e[1][0] = cd(-m[0], m[1]);
    A.e[0][2] = cd(m[2], m[3]);
    A.e[2][0] = cd(-m[2], m[3]);
    A.e[1][2] = cd(m[4], m[5]);
    A.e[2][1] = cd(-m[4], m[5]);
    m3_store(mat18 + 18 * idx, A);
  }
}

inline void mat18_add_to_mom10(const double *mat18, double *mom10, size_t n_links, double scale) {
  #pragma omp parallel for schedule(static)
  for (size_t idx = 0; idx < n_links; idx++) {
    Mat3 A = m3_ta(m3_load(mat18 + 18 * idx));
    double *m = mom10 + 10 * idx;
    m[0] += scale * A.e[0][1].real();
    m[1] += scale * A.e[0][1].imag();
    m[2] += scale * A.e[0][2].real();
    m[3] += scale * A.e[0][2].imag();
    m[4] += scale * A.e[1][2].real();
    m[5] += scale * A.e[1][2].imag();
    m[6] += scale * A.e[0][0].imag();
    m[7] += scale * A.e[1][1].imag();
    m[8] += scale * A.e[2][2].imag();
    m[9]  = 0.0;
  }
}

} // namespace path_a
