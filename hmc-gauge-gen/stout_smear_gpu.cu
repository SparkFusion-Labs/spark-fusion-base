/*
 * stout_smear_gpu.cu — Exact FP64 CUDA kernels for 4D analytic stout smearing,
 * Morningstar-Peardon reverse-mode force pullback, and Symanzik gauge action.
 *
 * Designed for NVIDIA DGX Spark (GB10, sm_121) — zero host bounce during HMC.
 */

#include "stout_smear_gpu.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace path_a_gpu {

#define CUDA_CHECK(call)                                                                          \
  do {                                                                                            \
    cudaError_t _e = (call);                                                                      \
    if (_e != cudaSuccess) {                                                                      \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));      \
      std::abort();                                                                               \
    }                                                                                             \
  } while (0)

struct cpx {
  double re, im;
  __device__ __forceinline__ cpx() : re(0.0), im(0.0) {}
  __device__ __forceinline__ cpx(double r, double i = 0.0) : re(r), im(i) {}
};

__device__ __forceinline__ cpx c_add(cpx a, cpx b) { return {a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ cpx c_sub(cpx a, cpx b) { return {a.re - b.re, a.im - b.im}; }
__device__ __forceinline__ cpx c_mul(cpx a, cpx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
__device__ __forceinline__ cpx c_mul_conj(cpx a, cpx b) { return {a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im}; }
__device__ __forceinline__ cpx c_conj_mul(cpx a, cpx b) { return {a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re}; }
__device__ __forceinline__ cpx c_conj(cpx a) { return {a.re, -a.im}; }
__device__ __forceinline__ cpx c_scale(cpx a, double s) { return {a.re * s, a.im * s}; }
__device__ __forceinline__ double c_abs(cpx a) { return hypot(a.re, a.im); }
__device__ __forceinline__ double c_norm(cpx a) { return a.re * a.re + a.im * a.im; }

struct Mat3 {
  cpx e[3][3];
};

__device__ __forceinline__ Mat3 m3_zero() {
  Mat3 m;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) m.e[i][j] = {0.0, 0.0};
  return m;
}

__device__ __forceinline__ Mat3 m3_eye() {
  Mat3 m = m3_zero();
  m.e[0][0] = {1.0, 0.0};
  m.e[1][1] = {1.0, 0.0};
  m.e[2][2] = {1.0, 0.0};
  return m;
}

__device__ __forceinline__ Mat3 m3_load(const double *p) {
  Mat3 m;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      int k = 2 * (3 * i + j);
      m.e[i][j] = {p[k], p[k + 1]};
    }
  return m;
}

__device__ __forceinline__ void m3_store(double *p, const Mat3 &m) {
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      int k = 2 * (3 * i + j);
      p[k]     = m.e[i][j].re;
      p[k + 1] = m.e[i][j].im;
    }
}

__device__ __forceinline__ Mat3 m3_add(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) o.e[i][j] = c_add(a.e[i][j], b.e[i][j]);
  return o;
}

__device__ __forceinline__ Mat3 m3_sub(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) o.e[i][j] = c_sub(a.e[i][j], b.e[i][j]);
  return o;
}

__device__ __forceinline__ Mat3 m3_scale(const Mat3 &a, cpx s) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) o.e[i][j] = c_mul(a.e[i][j], s);
  return o;
}

__device__ __forceinline__ Mat3 m3_scale_r(const Mat3 &a, double s) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) o.e[i][j] = c_scale(a.e[i][j], s);
  return o;
}

__device__ __forceinline__ Mat3 m3_dag(const Mat3 &a) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) o.e[i][j] = c_conj(a.e[j][i]);
  return o;
}

__device__ __forceinline__ Mat3 m3_mul(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      cpx s = c_mul(a.e[i][0], b.e[0][j]);
      s = c_add(s, c_mul(a.e[i][1], b.e[1][j]));
      s = c_add(s, c_mul(a.e[i][2], b.e[2][j]));
      o.e[i][j] = s;
    }
  return o;
}

__device__ __forceinline__ Mat3 m3_mul_dag(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      cpx s = c_mul_conj(a.e[i][0], b.e[j][0]);
      s = c_add(s, c_mul_conj(a.e[i][1], b.e[j][1]));
      s = c_add(s, c_mul_conj(a.e[i][2], b.e[j][2]));
      o.e[i][j] = s;
    }
  return o;
}

__device__ __forceinline__ Mat3 m3_dag_mul(const Mat3 &a, const Mat3 &b) {
  Mat3 o;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      cpx s = c_conj_mul(a.e[0][i], b.e[0][j]);
      s = c_add(s, c_conj_mul(a.e[1][i], b.e[1][j]));
      s = c_add(s, c_conj_mul(a.e[2][i], b.e[2][j]));
      o.e[i][j] = s;
    }
  return o;
}

__device__ __forceinline__ double m3_tr_re(const Mat3 &a) {
  return a.e[0][0].re + a.e[1][1].re + a.e[2][2].re;
}

__device__ __forceinline__ cpx m3_det(const Mat3 &a) {
  cpx t0 = c_sub(c_mul(a.e[1][1], a.e[2][2]), c_mul(a.e[1][2], a.e[2][1]));
  cpx t1 = c_sub(c_mul(a.e[1][0], a.e[2][2]), c_mul(a.e[1][2], a.e[2][0]));
  cpx t2 = c_sub(c_mul(a.e[1][0], a.e[2][1]), c_mul(a.e[1][1], a.e[2][0]));
  return c_add(c_sub(c_mul(a.e[0][0], t0), c_mul(a.e[0][1], t1)), c_mul(a.e[0][2], t2));
}

__device__ __forceinline__ Mat3 m3_ta(const Mat3 &M) {
  Mat3 A;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++)
      A.e[i][j] = c_scale(c_sub(M.e[i][j], c_conj(M.e[j][i])), 0.5);
  cpx tr = c_scale(c_add(c_add(A.e[0][0], A.e[1][1]), A.e[2][2]), 1.0 / 3.0);
  A.e[0][0] = c_sub(A.e[0][0], tr);
  A.e[1][1] = c_sub(A.e[1][1], tr);
  A.e[2][2] = c_sub(A.e[2][2], tr);
  return A;
}

__device__ __forceinline__ Mat3 m3_th(const Mat3 &M) {
  Mat3 H;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++)
      H.e[i][j] = c_scale(c_add(M.e[i][j], c_conj(M.e[j][i])), 0.5);
  cpx tr = c_scale(c_add(c_add(H.e[0][0], H.e[1][1]), H.e[2][2]), 1.0 / 3.0);
  H.e[0][0] = c_sub(H.e[0][0], tr);
  H.e[1][1] = c_sub(H.e[1][1], tr);
  H.e[2][2] = c_sub(H.e[2][2], tr);
  return H;
}

/* Exact 3x3 complex Hermitian Jacobi eigendecomposition (singularity-free at Q -> 0 / degeneracies) */
__device__ __forceinline__ void hermitian3_eig(const Mat3 &Q, double eval[3], Mat3 &V) {
  Mat3 H = Q;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    H.e[i][i] = {H.e[i][i].re, 0.0};
    for (int j = i + 1; j < 3; j++) {
      cpx avg = c_scale(c_add(H.e[i][j], c_conj(H.e[j][i])), 0.5);
      H.e[i][j] = avg;
      H.e[j][i] = c_conj(avg);
    }
  }
  V = m3_eye();
  const int p_i[3] = {0, 0, 1};
  const int p_j[3] = {1, 2, 2};
  for (int sw = 0; sw < 14; sw++) {
    double off = 0.0;
#pragma unroll
    for (int p = 0; p < 3; p++) {
      int i = p_i[p], j = p_j[p];
      cpx hij = H.e[i][j];
      double mag = c_abs(hij);
      off += mag;
      if (mag < 1e-16) continue;
      cpx ph = {hij.re / mag, hij.im / mag};
      double diff = H.e[j][j].re - H.e[i][i].re;
      double tau = diff / (2.0 * mag);
      double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
      double c = rsqrt(1.0 + t * t);
      double s = t * c;
      cpx s_ph = {s * ph.re, s * ph.im};
      cpx s_cph = {s * ph.re, -s * ph.im};
#pragma unroll
      for (int k = 0; k < 3; k++) {
        cpx hki = H.e[k][i], hkj = H.e[k][j];
        H.e[k][i] = c_sub(c_scale(hki, c), c_mul(s_cph, hkj));
        H.e[k][j] = c_add(c_mul(s_ph, hki), c_scale(hkj, c));
      }
#pragma unroll
      for (int k = 0; k < 3; k++) {
        cpx hik = H.e[i][k], hjk = H.e[j][k];
        H.e[i][k] = c_sub(c_scale(hik, c), c_mul(s_ph, hjk));
        H.e[j][k] = c_add(c_mul(s_cph, hik), c_scale(hjk, c));
      }
      H.e[i][j] = {0.0, 0.0};
      H.e[j][i] = {0.0, 0.0};
      H.e[i][i] = {H.e[i][i].re, 0.0};
      H.e[j][j] = {H.e[j][j].re, 0.0};
#pragma unroll
      for (int k = 0; k < 3; k++) {
        cpx vki = V.e[k][i], vkj = V.e[k][j];
        V.e[k][i] = c_sub(c_scale(vki, c), c_mul(s_cph, vkj));
        V.e[k][j] = c_add(c_mul(s_ph, vki), c_scale(vkj, c));
      }
    }
    if (off < 1e-15) break;
  }
  eval[0] = H.e[0][0].re;
  eval[1] = H.e[1][1].re;
  eval[2] = H.e[2][2].re;
}

__device__ __forceinline__ Mat3 m3_exp_iQ(const Mat3 &Q) {
  double eval[3];
  Mat3 V;
  hermitian3_eig(Q, eval, V);
  cpx d[3];
#pragma unroll
  for (int a = 0; a < 3; a++) {
    double s, c;
    sincos(eval[a], &s, &c);
    d[a] = {c, s};
  }
  Mat3 R;
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      cpx acc = c_mul_conj(c_mul(V.e[i][0], d[0]), V.e[j][0]);
      acc = c_add(acc, c_mul_conj(c_mul(V.e[i][1], d[1]), V.e[j][1]));
      acc = c_add(acc, c_mul_conj(c_mul(V.e[i][2], d[2]), V.e[j][2]));
      R.e[i][j] = acc;
    }
  return R;
}

__device__ __forceinline__ void m3_exp_iQ_and_frechet(const Mat3 &Q, const Mat3 &M,
                                                      Mat3 &expQ_out, Mat3 &Gamma_out) {
  double lam[3];
  Mat3 V;
  hermitian3_eig(Q, lam, V);
  cpx e_lam[3];
#pragma unroll
  for (int a = 0; a < 3; a++) {
    double s, c;
    sincos(lam[a], &s, &c);
    e_lam[a] = {c, s};
  }
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int j = 0; j < 3; j++) {
      cpx acc = c_mul_conj(c_mul(V.e[i][0], e_lam[0]), V.e[j][0]);
      acc = c_add(acc, c_mul_conj(c_mul(V.e[i][1], e_lam[1]), V.e[j][1]));
      acc = c_add(acc, c_mul_conj(c_mul(V.e[i][2], e_lam[2]), V.e[j][2]));
      expQ_out.e[i][j] = acc;
    }

  Mat3 Mt = m3_mul(m3_dag_mul(V, M), V);
  Mat3 Gt;
#pragma unroll
  for (int a = 0; a < 3; a++) {
#pragma unroll
    for (int b = 0; b < 3; b++) {
      double diff = lam[a] - lam[b];
      cpx phi;
      if (fabs(diff) > 1e-6) {
        cpx num = c_sub(e_lam[a], e_lam[b]);
        phi = {num.re / diff, num.im / diff};
      } else {
        double avg = 0.5 * (lam[a] + lam[b]);
        double d2 = diff * diff;
        double sinc_half = 1.0 - d2 / 24.0 + (d2 * d2) / 1920.0;
        double s, c;
        sincos(avg, &s, &c);
        // i * e^{i avg} * sinc_half = (-sin(avg) + i cos(avg)) * sinc_half
        phi = {-s * sinc_half, c * sinc_half};
      }
      Gt.e[a][b] = c_mul(Mt.e[a][b], phi);
    }
  }
  Gamma_out = m3_mul_dag(m3_mul(V, Gt), V);
}

/* QUDA MILC even-odd site indexing: ((parity * Vh + (lex >> 1)) * 4 + dir) */
struct LatDims {
  int X0, X1, X2, X3;
  size_t V, Vh;
};

__device__ __forceinline__ size_t milc_link_idx(int dir, int x, int y, int z, int t, const LatDims &L) {
  size_t lex = (size_t)x + (size_t)L.X0 * ((size_t)y + (size_t)L.X1 * ((size_t)z + (size_t)L.X2 * (size_t)t));
  size_t parity = (size_t)((x + y + z + t) & 1);
  return (parity * L.Vh + (lex >> 1)) * 4 + (size_t)dir;
}

__device__ __forceinline__ void decode_lex(size_t lex, const LatDims &L, int c[4]) {
  c[0] = (int)(lex % (size_t)L.X0);
  size_t r = lex / (size_t)L.X0;
  c[1] = (int)(r % (size_t)L.X1);
  r /= (size_t)L.X1;
  c[2] = (int)(r % (size_t)L.X2);
  c[3] = (int)(r / (size_t)L.X2);
}

__device__ __forceinline__ Mat3 load_milc(const double *U, int dir, const int c[4], const LatDims &L) {
  return m3_load(U + 18 * milc_link_idx(dir, c[0], c[1], c[2], c[3], L));
}

__device__ __forceinline__ void store_milc(double *U, int dir, const int c[4], const LatDims &L, const Mat3 &m) {
  m3_store(U + 18 * milc_link_idx(dir, c[0], c[1], c[2], c[3], L), m);
}

__device__ __forceinline__ Mat3 compute_stout_staple_dev(const double *U, int mu, const int c[4],
                                                         const LatDims &L, double rho) {
  const int X[4] = {L.X0, L.X1, L.X2, L.X3};
  int cpm[4] = {c[0], c[1], c[2], c[3]};
  cpm[mu] = (cpm[mu] + 1 == X[mu]) ? 0 : (cpm[mu] + 1);

  Mat3 C = m3_zero();
#pragma unroll
  for (int nu = 0; nu < 4; nu++) {
    if (nu == mu) continue;
    int cpn[4] = {c[0], c[1], c[2], c[3]};
    cpn[nu] = (cpn[nu] + 1 == X[nu]) ? 0 : (cpn[nu] + 1);
    Mat3 a1 = load_milc(U, nu, c, L);
    Mat3 a2 = load_milc(U, mu, cpn, L);
    Mat3 a3 = load_milc(U, nu, cpm, L);
    C = m3_add(C, m3_mul_dag(m3_mul(a1, a2), a3));

    int cmn[4] = {c[0], c[1], c[2], c[3]};
    cmn[nu] = (cmn[nu] == 0) ? (X[nu] - 1) : (cmn[nu] - 1);
    int cmnpm[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
    cmnpm[nu] = (cmnpm[nu] == 0) ? (X[nu] - 1) : (cmnpm[nu] - 1);
    Mat3 b1 = load_milc(U, nu, cmn, L);
    Mat3 b2 = load_milc(U, mu, cmn, L);
    Mat3 b3 = load_milc(U, nu, cmnpm, L);
    C = m3_add(C, m3_mul(m3_dag_mul(b1, b2), b3));
  }
  return m3_scale_r(C, rho);
}

/* ==================== KERNEL 1: FORWARD 4D STOUT SMEARING ==================== */

__global__ void k_stout_smear_step(const double *__restrict__ U_in, double *__restrict__ U_out,
                                   LatDims L, double rho) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n_links = 4 * L.V;
  if (tid >= n_links) return;
  int mu = (int)(tid & 3);
  size_t lex = tid >> 2;
  int c[4];
  decode_lex(lex, L, c);

  Mat3 U = load_milc(U_in, mu, c, L);
  Mat3 C = compute_stout_staple_dev(U_in, mu, c, L, rho);
  Mat3 Omega = m3_mul_dag(C, U);
  Mat3 Q = m3_scale(m3_ta(Omega), {0.0, -1.0});
  Mat3 Up = m3_mul(m3_exp_iQ(Q), U);
  store_milc(U_out, mu, c, L, Up);
}

/* ==================== KERNEL 2: TEMPORAL ANTIPERIODIC BC PHASE ==================== */

__global__ void k_apply_t_boundary(const double *__restrict__ U_in, double *__restrict__ U_out,
                                   LatDims L, int anti_periodic) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n_links = 4 * L.V;
  if (tid >= n_links) return;
  int mu = (int)(tid & 3);
  size_t lex = tid >> 2;
  int c[4];
  decode_lex(lex, L, c);

  size_t idx = milc_link_idx(mu, c[0], c[1], c[2], c[3], L);
  double sign = (anti_periodic && mu == 3 && c[3] == L.X3 - 1) ? -1.0 : 1.0;
  const double *src = U_in + 18 * idx;
  double *dst = U_out + 18 * idx;
#pragma unroll
  for (int k = 0; k < 18; k++) dst[k] = sign * src[k];
}

/* ==================== KERNELS 3-6: EXACT STOUT REVERSE-MODE PULLBACK ==================== */

__global__ void k_init_sigma_from_mom10(const double *__restrict__ U_top,
                                        const double *__restrict__ mom10,
                                        double *__restrict__ Sigma,
                                        size_t n_links) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_links) return;
  const double *m = mom10 + 10 * idx;
  Mat3 Fp;
  Fp.e[0][0] = {0.0,   m[6]};
  Fp.e[0][1] = {m[0],  m[1]};
  Fp.e[0][2] = {m[2],  m[3]};
  Fp.e[1][0] = {-m[0], m[1]};
  Fp.e[1][1] = {0.0,   m[7]};
  Fp.e[1][2] = {m[4],  m[5]};
  Fp.e[2][0] = {-m[2], m[3]};
  Fp.e[2][1] = {-m[4], m[5]};
  Fp.e[2][2] = {0.0,   m[8]};

  Mat3 Up = m3_load(U_top + 18 * idx);
  m3_store(Sigma + 18 * idx, m3_dag_mul(Up, Fp));
}

__global__ void k_stout_pullback_pass1(const double *__restrict__ U_in,
                                       const double *__restrict__ Sigma_out,
                                       double *__restrict__ Sigma_in,
                                       double *__restrict__ W_buf,
                                       LatDims L, double rho) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n_links = 4 * L.V;
  if (tid >= n_links) return;
  int mu = (int)(tid & 3);
  size_t lex = tid >> 2;
  int c[4];
  decode_lex(lex, L, c);

  Mat3 U = load_milc(U_in, mu, c, L);
  Mat3 Sp = load_milc(Sigma_out, mu, c, L);
  Mat3 C = compute_stout_staple_dev(U_in, mu, c, L, rho);
  Mat3 Omega = m3_mul_dag(C, U);
  Mat3 Q = m3_scale(m3_ta(Omega), {0.0, -1.0});

  Mat3 M = m3_mul(U, Sp);
  Mat3 expQ, Gamma;
  m3_exp_iQ_and_frechet(Q, M, expQ, Gamma);

  Mat3 LamH = m3_th(Gamma);
  Mat3 Lam = m3_scale(LamH, {0.0, -1.0});

  Mat3 direct = m3_mul(Sp, expQ);
  Mat3 cdag_lam = m3_dag_mul(C, Lam);
  store_milc(Sigma_in, mu, c, L, m3_sub(direct, cdag_lam));

  Mat3 W = m3_dag_mul(U, Lam);
  store_milc(W_buf, mu, c, L, W);
}

__global__ void k_stout_pullback_pass2(const double *__restrict__ U_in,
                                       const double *__restrict__ W_buf,
                                       double *__restrict__ Sigma_in,
                                       LatDims L, double rho) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n_links = 4 * L.V;
  if (tid >= n_links) return;
  int mu = (int)(tid & 3);
  size_t lex = tid >> 2;
  int c[4];
  decode_lex(lex, L, c);
  const int X[4] = {L.X0, L.X1, L.X2, L.X3};

  int cpm[4] = {c[0], c[1], c[2], c[3]};
  cpm[mu] = (cpm[mu] + 1 == X[mu]) ? 0 : (cpm[mu] + 1);

  Mat3 acc = load_milc(Sigma_in, mu, c, L);

#pragma unroll
  for (int nu = 0; nu < 4; nu++) {
    if (nu == mu) continue;
    int cpn[4] = {c[0], c[1], c[2], c[3]};
    cpn[nu] = (cpn[nu] + 1 == X[nu]) ? 0 : (cpn[nu] + 1);
    int cmn[4] = {c[0], c[1], c[2], c[3]};
    cmn[nu] = (cmn[nu] == 0) ? (X[nu] - 1) : (cmn[nu] - 1);
    int cpm_mn[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
    cpm_mn[nu] = (cpm_mn[nu] == 0) ? (X[nu] - 1) : (cpm_mn[nu] - 1);

    Mat3 U_nu_x      = load_milc(U_in, nu, c, L);
    Mat3 U_nu_xpm    = load_milc(U_in, nu, cpm, L);
    Mat3 U_mu_xpn    = load_milc(U_in, mu, cpn, L);
    Mat3 U_nu_xmn    = load_milc(U_in, nu, cmn, L);
    Mat3 U_mu_xmn    = load_milc(U_in, mu, cmn, L);
    Mat3 U_nu_xpm_mn = load_milc(U_in, nu, cpm_mn, L);

    Mat3 W_nu_x      = load_milc(W_buf, nu, c, L);
    Mat3 W_mu_xmn    = load_milc(W_buf, mu, cmn, L);
    Mat3 W_nu_xmn    = load_milc(W_buf, nu, cmn, L);
    Mat3 W_nu_xpm    = load_milc(W_buf, nu, cpm, L);
    Mat3 W_mu_xpn    = load_milc(W_buf, mu, cpn, L);
    Mat3 W_nu_xpm_mn = load_milc(W_buf, nu, cpm_mn, L);

    Mat3 sum_nu = m3_zero();
    // (1)
    sum_nu = m3_add(sum_nu, m3_mul(m3_mul_dag(U_nu_xpm, U_mu_xpn), W_nu_x));
    // (2)
    sum_nu = m3_add(sum_nu, m3_mul(m3_dag_mul(U_nu_xpm_mn, W_mu_xmn), U_nu_xmn));
    // (3) exact adjoint: (W_nu(x-nu) * U_mu(x-nu) * U_nu(x-nu+mu))^dag
    sum_nu = m3_add(sum_nu, m3_dag(m3_mul(m3_mul(W_nu_xmn, U_mu_xmn), U_nu_xpm_mn)));
    // (4)
    sum_nu = m3_add(sum_nu, m3_mul_dag(m3_mul_dag(m3_dag(W_nu_xpm), U_mu_xpn), U_nu_x));
    // (5)
    sum_nu = m3_add(sum_nu, m3_mul_dag(m3_mul(U_nu_xpm, W_mu_xpn), U_nu_x));
    // (6)
    sum_nu = m3_add(sum_nu, m3_mul(m3_mul_dag(W_nu_xpm_mn, U_mu_xmn), U_nu_xmn));

    acc = m3_add(acc, m3_scale_r(sum_nu, rho));
  }
  store_milc(Sigma_in, mu, c, L, acc);
}

__global__ void k_finalize_thin_force(const double *__restrict__ U0,
                                      const double *__restrict__ Sigma0,
                                      double *__restrict__ F_thin,
                                      size_t n_links) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_links) return;
  Mat3 U = m3_load(U0 + 18 * idx);
  Mat3 S = m3_load(Sigma0 + 18 * idx);
  m3_store(F_thin + 18 * idx, m3_ta(m3_mul(U, S)));
}

/* ==================== KERNEL 7: SYMANZIK GAUGE ACTION (FP64) ==================== */

__global__ void k_symanzik_action(const double *__restrict__ U, LatDims L,
                                  double *__restrict__ block_plaq,
                                  double *__restrict__ block_rect) {
  __shared__ double s_plaq[256];
  __shared__ double s_rect[256];

  size_t lex = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  double lp = 0.0, lr = 0.0;
  if (lex < L.V) {
    int c[4];
    decode_lex(lex, L, c);
    const int X[4] = {L.X0, L.X1, L.X2, L.X3};
#pragma unroll
    for (int mu = 0; mu < 4; mu++) {
      int cpm[4] = {c[0], c[1], c[2], c[3]};
      cpm[mu] = (cpm[mu] + 1 == X[mu]) ? 0 : (cpm[mu] + 1);
      int cp2m[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
      cp2m[mu] = (cp2m[mu] + 1 == X[mu]) ? 0 : (cp2m[mu] + 1);

      Mat3 U_mu_x   = load_milc(U, mu, c, L);
      Mat3 U_mu_xpm = load_milc(U, mu, cpm, L);
      Mat3 U_mu_2   = m3_mul(U_mu_x, U_mu_xpm);

#pragma unroll
      for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        int cpn[4] = {c[0], c[1], c[2], c[3]};
        cpn[nu] = (cpn[nu] + 1 == X[nu]) ? 0 : (cpn[nu] + 1);
        int cpmn[4] = {cpm[0], cpm[1], cpm[2], cpm[3]};
        cpmn[nu] = (cpmn[nu] + 1 == X[nu]) ? 0 : (cpmn[nu] + 1);

        Mat3 U_nu_x   = load_milc(U, nu, c, L);
        Mat3 U_mu_xpn = load_milc(U, mu, cpn, L);

        if (mu < nu) {
          Mat3 U_nu_xpm = load_milc(U, nu, cpm, L);
          Mat3 P = m3_mul_dag(m3_mul_dag(m3_mul(U_mu_x, U_nu_xpm), U_mu_xpn), U_nu_x);
          lp += m3_tr_re(P);
        }

        Mat3 U_nu_xp2m = load_milc(U, nu, cp2m, L);
        Mat3 U_mu_xpmn = load_milc(U, mu, cpmn, L);
        Mat3 R = m3_mul_dag(m3_mul_dag(m3_mul_dag(m3_mul(U_mu_2, U_nu_xp2m), U_mu_xpmn), U_mu_xpn), U_nu_x);
        lr += m3_tr_re(R);
      }
    }
  }

  s_plaq[threadIdx.x] = lp;
  s_rect[threadIdx.x] = lr;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_plaq[threadIdx.x] += s_plaq[threadIdx.x + stride];
      s_rect[threadIdx.x] += s_rect[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_plaq[blockIdx.x] = s_plaq[0];
    block_rect[blockIdx.x] = s_rect[0];
  }
}

/* ==================== KERNEL 8-9: NEGATE MOM10 & SU(3) AUDIT ==================== */

__global__ void k_negate_doubles(double *buf, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) buf[i] = -buf[i];
}

__global__ void k_check_su3(const double *__restrict__ U, size_t n_links,
                            double *__restrict__ block_u, double *__restrict__ block_d) {
  __shared__ double su[256];
  __shared__ double sd[256];
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  double ue = 0.0, de = 0.0;
  if (idx < n_links) {
    Mat3 u = m3_load(U + 18 * idx);
    Mat3 p = m3_mul_dag(u, u);
#pragma unroll
    for (int i = 0; i < 3; i++)
#pragma unroll
      for (int j = 0; j < 3; j++) {
        cpx diff = c_sub(p.e[i][j], {(i == j) ? 1.0 : 0.0, 0.0});
        ue = fmax(ue, c_abs(diff));
      }
    cpx det = m3_det(u);
    de = c_abs(c_sub(det, {1.0, 0.0}));
  }
  su[threadIdx.x] = ue;
  sd[threadIdx.x] = de;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      su[threadIdx.x] = fmax(su[threadIdx.x], su[threadIdx.x + stride]);
      sd[threadIdx.x] = fmax(sd[threadIdx.x], sd[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_u[blockIdx.x] = su[0];
    block_d[blockIdx.x] = sd[0];
  }
}

/* ==================== HOST LAUNCH WRAPPERS ==================== */

static inline LatDims make_dims(const int X[4]) {
  size_t V = (size_t)X[0] * X[1] * X[2] * X[3];
  return {X[0], X[1], X[2], X[3], V, V / 2};
}

void stout_smear_step(const double *d_U_in, double *d_U_out, const int X[4], double rho) {
  LatDims L = make_dims(X);
  size_t n_links = 4 * L.V;
  const int blk = 128;
  int grd = (int)((n_links + blk - 1) / blk);
  k_stout_smear_step<<<grd, blk>>>(d_U_in, d_U_out, L, rho);
  CUDA_CHECK(cudaGetLastError());
}

void apply_t_boundary_phase(const double *d_U_in, double *d_U_out, const int X[4], bool anti_periodic) {
  LatDims L = make_dims(X);
  size_t n_links = 4 * L.V;
  const int blk = 256;
  int grd = (int)((n_links + blk - 1) / blk);
  k_apply_t_boundary<<<grd, blk>>>(d_U_in, d_U_out, L, anti_periodic ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void stout_pullback_mom10(const double *const *d_levels, int n_stout,
                          const double *d_mom10_smear, double *d_F_thin_18,
                          double *d_sigma_a, double *d_sigma_b, double *d_W,
                          const int X[4], double rho) {
  LatDims L = make_dims(X);
  size_t n_links = 4 * L.V;
  const int blk128 = 128;
  const int blk256 = 256;
  int grd128 = (int)((n_links + blk128 - 1) / blk128);
  int grd256 = (int)((n_links + blk256 - 1) / blk256);

  double *cur = d_sigma_a;
  double *nxt = d_sigma_b;

  k_init_sigma_from_mom10<<<grd256, blk256>>>(d_levels[n_stout], d_mom10_smear, cur, n_links);
  CUDA_CHECK(cudaGetLastError());

  for (int k = n_stout - 1; k >= 0; k--) {
    k_stout_pullback_pass1<<<grd128, blk128>>>(d_levels[k], cur, nxt, d_W, L, rho);
    CUDA_CHECK(cudaGetLastError());
    k_stout_pullback_pass2<<<grd128, blk128>>>(d_levels[k], d_W, nxt, L, rho);
    CUDA_CHECK(cudaGetLastError());
    double *tmp = cur; cur = nxt; nxt = tmp;
  }

  k_finalize_thin_force<<<grd256, blk256>>>(d_levels[0], cur, d_F_thin_18, n_links);
  CUDA_CHECK(cudaGetLastError());
}

double symanzik_gauge_action(const double *d_U, const int X[4],
                             double beta, double c0, double c1,
                             double *plaq_out, double *rect_out) {
  LatDims L = make_dims(X);
  const int blk = 256;
  int grd = (int)((L.V + blk - 1) / blk);

  static double *d_bp = nullptr, *d_br = nullptr;
  static int cap = 0;
  if (grd > cap) {
    if (d_bp) cudaFree(d_bp);
    if (d_br) cudaFree(d_br);
    CUDA_CHECK(cudaMalloc(&d_bp, (size_t)grd * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_br, (size_t)grd * sizeof(double)));
    cap = grd;
  }

  k_symanzik_action<<<grd, blk>>>(d_U, L, d_bp, d_br);
  CUDA_CHECK(cudaGetLastError());

  std::vector<double> h_bp(grd), h_br(grd);
  CUDA_CHECK(cudaMemcpy(h_bp.data(), d_bp, (size_t)grd * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_br.data(), d_br, (size_t)grd * sizeof(double), cudaMemcpyDeviceToHost));

  double sum_plaq_tr = 0.0, sum_rect_tr = 0.0;
  for (int i = 0; i < grd; i++) {
    sum_plaq_tr += h_bp[i];
    sum_rect_tr += h_br[i];
  }

  double n_plaq = 6.0 * (double)L.V;
  double n_rect = 12.0 * (double)L.V;
  if (plaq_out) *plaq_out = sum_plaq_tr / (3.0 * n_plaq);
  if (rect_out) *rect_out = sum_rect_tr / (3.0 * n_rect);
  double S_plaq = c0 * (3.0 * n_plaq - sum_plaq_tr);
  double S_rect = c1 * (3.0 * n_rect - sum_rect_tr);
  return (beta / 3.0) * (S_plaq + S_rect);
}

void negate_mom10(double *d_mom10, size_t n_links) {
  size_t n = n_links * 10;
  const int blk = 256;
  int grd = (int)((n + blk - 1) / blk);
  k_negate_doubles<<<grd, blk>>>(d_mom10, n);
  CUDA_CHECK(cudaGetLastError());
}

void check_su3_errors(const double *d_U, size_t n_links, double *max_u_err, double *max_det_err) {
  const int blk = 256;
  int grd = (int)((n_links + blk - 1) / blk);
  static double *d_bu = nullptr, *d_bd = nullptr;
  static int cap = 0;
  if (grd > cap) {
    if (d_bu) cudaFree(d_bu);
    if (d_bd) cudaFree(d_bd);
    CUDA_CHECK(cudaMalloc(&d_bu, (size_t)grd * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_bd, (size_t)grd * sizeof(double)));
    cap = grd;
  }
  k_check_su3<<<grd, blk>>>(d_U, n_links, d_bu, d_bd);
  CUDA_CHECK(cudaGetLastError());

  std::vector<double> hu(grd), hd(grd);
  CUDA_CHECK(cudaMemcpy(hu.data(), d_bu, (size_t)grd * sizeof(double), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hd.data(), d_bd, (size_t)grd * sizeof(double), cudaMemcpyDeviceToHost));
  double ue = 0.0, de = 0.0;
  for (int i = 0; i < grd; i++) {
    if (hu[i] > ue) ue = hu[i];
    if (hd[i] > de) de = hd[i];
  }
  if (max_u_err) *max_u_err = ue;
  if (max_det_err) *max_det_err = de;
}

} // namespace path_a_gpu
