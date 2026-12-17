/*
 * scale_gpu.cu — High-performance FP64 CUDA library (sm_121 / NVIDIA GB10) for
 * Lattice QCD scale determination:
 *   1. Luscher RK3 Wilson flow (low-storage 2-buffer formulation) -> plaq, E_plaq, E_clov, Q_clov
 *   2. 3D Spatial APE smearing (temporal links strictly untouched)
 *   3. On-axis & off-axis static quark-antiquark Wilson loops W(r, T)
 *
 * Uses ~1.8 GB GPU memory so it safely coexists with production HMC on 128 GB GB10.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

struct c128 {
    double r, i;
};

__host__ __device__ static inline c128 c_make(double r, double i) { c128 z = {r, i}; return z; }
__host__ __device__ static inline c128 c_add(c128 a, c128 b) { return c_make(a.r + b.r, a.i + b.i); }
__host__ __device__ static inline c128 c_sub(c128 a, c128 b) { return c_make(a.r - b.r, a.i - b.i); }
__host__ __device__ static inline c128 c_mul(c128 a, c128 b) { return c_make(a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r); }
__host__ __device__ static inline c128 c_mul_conj(c128 a, c128 b) { return c_make(a.r*b.r + a.i*b.i, a.i*b.r - a.r*b.i); }
__host__ __device__ static inline c128 c_conj_mul(c128 a, c128 b) { return c_make(a.r*b.r + a.i*b.i, a.r*b.i - a.i*b.r); }
__host__ __device__ static inline c128 c_conj(c128 a) { return c_make(a.r, -a.i); }
__host__ __device__ static inline c128 c_scale(c128 a, double s) { return c_make(a.r * s, a.i * s); }

struct Mat3 {
    c128 e[3][3];
};

__device__ static inline Mat3 m3_zero() {
    Mat3 m;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            m.e[i][j] = c_make(0.0, 0.0);
    return m;
}

__device__ static inline Mat3 m3_eye() {
    Mat3 m = m3_zero();
    m.e[0][0] = c_make(1.0, 0.0);
    m.e[1][1] = c_make(1.0, 0.0);
    m.e[2][2] = c_make(1.0, 0.0);
    return m;
}

__device__ static inline Mat3 m3_load(const double *p) {
    Mat3 m;
    #pragma unroll
    for (int r = 0; r < 3; r++) {
        #pragma unroll
        for (int c = 0; c < 3; c++) {
            int k = 2 * (r * 3 + c);
            m.e[r][c] = c_make(p[k], p[k + 1]);
        }
    }
    return m;
}

__device__ static inline void m3_store(double *p, const Mat3 &m) {
    #pragma unroll
    for (int r = 0; r < 3; r++) {
        #pragma unroll
        for (int c = 0; c < 3; c++) {
            int k = 2 * (r * 3 + c);
            p[k]     = m.e[r][c].r;
            p[k + 1] = m.e[r][c].i;
        }
    }
}

__device__ static inline Mat3 m3_mul(const Mat3 &a, const Mat3 &b) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            c128 s = c_mul(a.e[i][0], b.e[0][j]);
            s = c_add(s, c_mul(a.e[i][1], b.e[1][j]));
            s = c_add(s, c_mul(a.e[i][2], b.e[2][j]));
            o.e[i][j] = s;
        }
    }
    return o;
}

__device__ static inline Mat3 m3_mul_dag(const Mat3 &a, const Mat3 &b) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            c128 s = c_mul_conj(a.e[i][0], b.e[j][0]);
            s = c_add(s, c_mul_conj(a.e[i][1], b.e[j][1]));
            s = c_add(s, c_mul_conj(a.e[i][2], b.e[j][2]));
            o.e[i][j] = s;
        }
    }
    return o;
}

__device__ static inline Mat3 m3_dag_mul(const Mat3 &a, const Mat3 &b) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            c128 s = c_conj_mul(a.e[0][i], b.e[0][j]);
            s = c_add(s, c_conj_mul(a.e[1][i], b.e[1][j]));
            s = c_add(s, c_conj_mul(a.e[2][i], b.e[2][j]));
            o.e[i][j] = s;
        }
    }
    return o;
}

__device__ static inline Mat3 m3_dag(const Mat3 &a) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            o.e[i][j] = c_conj(a.e[j][i]);
    return o;
}

__device__ static inline Mat3 m3_add(const Mat3 &a, const Mat3 &b) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            o.e[i][j] = c_add(a.e[i][j], b.e[i][j]);
    return o;
}

__device__ static inline Mat3 m3_sub(const Mat3 &a, const Mat3 &b) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            o.e[i][j] = c_sub(a.e[i][j], b.e[i][j]);
    return o;
}

__device__ static inline Mat3 m3_scale(const Mat3 &a, double s) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            o.e[i][j] = c_scale(a.e[i][j], s);
    return o;
}

__device__ static inline Mat3 m3_scale_c(const Mat3 &a, c128 s) {
    Mat3 o;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            o.e[i][j] = c_mul(a.e[i][j], s);
    return o;
}

__device__ static inline c128 m3_tr(const Mat3 &a) {
    return c_add(c_add(a.e[0][0], a.e[1][1]), a.e[2][2]);
}

__device__ static inline double m3_re_tr_mul(const Mat3 &a, const Mat3 &b) {
    double s = 0.0;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            s += a.e[i][j].r * b.e[j][i].r - a.e[i][j].i * b.e[j][i].i;
    return s;
}

__device__ static inline double m3_re_tr_mul_dag(const Mat3 &a, const Mat3 &b) {
    double s = 0.0;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            s += a.e[i][j].r * b.e[i][j].r + a.e[i][j].i * b.e[i][j].i;
    return s;
}

__device__ static inline c128 m3_det(const Mat3 &a) {
    c128 t0 = c_mul(a.e[0][0], c_sub(c_mul(a.e[1][1], a.e[2][2]), c_mul(a.e[1][2], a.e[2][1])));
    c128 t1 = c_mul(a.e[0][1], c_sub(c_mul(a.e[1][0], a.e[2][2]), c_mul(a.e[1][2], a.e[2][0])));
    c128 t2 = c_mul(a.e[0][2], c_sub(c_mul(a.e[1][0], a.e[2][1]), c_mul(a.e[1][1], a.e[2][0])));
    return c_add(c_sub(t0, t1), t2);
}

__device__ static inline Mat3 m3_project_su3(Mat3 m) {
    double n0 = m.e[0][0].r*m.e[0][0].r + m.e[0][0].i*m.e[0][0].i
              + m.e[0][1].r*m.e[0][1].r + m.e[0][1].i*m.e[0][1].i
              + m.e[0][2].r*m.e[0][2].r + m.e[0][2].i*m.e[0][2].i;
    if (n0 < 1e-30) return m3_eye();
    double inv0 = rsqrt(n0);
    #pragma unroll
    for (int c = 0; c < 3; c++) m.e[0][c] = c_scale(m.e[0][c], inv0);
    c128 dot = c_add(c_add(c_conj_mul(m.e[0][0], m.e[1][0]),
                           c_conj_mul(m.e[0][1], m.e[1][1])),
                     c_conj_mul(m.e[0][2], m.e[1][2]));
    #pragma unroll
    for (int c = 0; c < 3; c++) m.e[1][c] = c_sub(m.e[1][c], c_mul(dot, m.e[0][c]));
    double n1 = m.e[1][0].r*m.e[1][0].r + m.e[1][0].i*m.e[1][0].i
              + m.e[1][1].r*m.e[1][1].r + m.e[1][1].i*m.e[1][1].i
              + m.e[1][2].r*m.e[1][2].r + m.e[1][2].i*m.e[1][2].i;
    if (n1 < 1e-30) return m3_eye();
    double inv1 = rsqrt(n1);
    #pragma unroll
    for (int c = 0; c < 3; c++) m.e[1][c] = c_scale(m.e[1][c], inv1);
    m.e[2][0] = c_conj(c_sub(c_mul(m.e[0][1], m.e[1][2]), c_mul(m.e[0][2], m.e[1][1])));
    m.e[2][1] = c_conj(c_sub(c_mul(m.e[0][2], m.e[1][0]), c_mul(m.e[0][0], m.e[1][2])));
    m.e[2][2] = c_conj(c_sub(c_mul(m.e[0][0], m.e[1][1]), c_mul(m.e[0][1], m.e[1][0])));
    return m;
}

__device__ static inline Mat3 m3_polar_su3(const Mat3 &M) {
    Mat3 X = M;
    double f2 = 0.0;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            f2 += X.e[i][j].r * X.e[i][j].r + X.e[i][j].i * X.e[i][j].i;
    if (f2 < 1e-30) return m3_eye();
    double sc = sqrt(3.0 / f2);
    X = m3_scale(X, sc);

    for (int it = 0; it < 10; it++) {
        Mat3 XdX = m3_dag_mul(X, X);
        Mat3 T;
        #pragma unroll
        for (int i = 0; i < 3; i++)
            #pragma unroll
            for (int j = 0; j < 3; j++)
                T.e[i][j] = c_make((i == j ? 3.0 : 0.0) - XdX.e[i][j].r, -XdX.e[i][j].i);
        X = m3_scale(m3_mul(X, T), 0.5);
    }
    c128 d = m3_det(X);
    double ang = atan2(d.i, d.r) / 3.0;
    X = m3_scale_c(X, c_make(cos(-ang), sin(-ang)));
    X = m3_project_su3(X);

    const int sub[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 4; sw++) {
        for (int s = 0; s < 3; s++) {
            int p = sub[s][0], q = sub[s][1];
            Mat3 W = m3_mul_dag(M, X);
            double a0 = W.e[p][p].r + W.e[q][q].r;
            double a1 = W.e[p][q].i + W.e[q][p].i;
            double a2 = W.e[p][q].r - W.e[q][p].r;
            double a3 = W.e[p][p].i - W.e[q][q].i;
            double norm = sqrt(a0*a0 + a1*a1 + a2*a2 + a3*a3);
            if (norm < 1e-24) continue;
            double invn = 1.0 / norm;
            a0 *= invn; a1 *= invn; a2 *= invn; a3 *= invn;
            c128 r00 = c_make(a0, a3);
            c128 r01 = c_make(a2, a1);
            c128 r10 = c_make(-a2, a1);
            c128 r11 = c_make(a0, -a3);
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                c128 xp = X.e[p][c], xq = X.e[q][c];
                X.e[p][c] = c_add(c_mul(r00, xp), c_mul(r01, xq));
                X.e[q][c] = c_add(c_mul(r10, xp), c_mul(r11, xq));
            }
        }
    }
    return m3_project_su3(X);
}

__device__ static inline Mat3 m3_ta(const Mat3 &M) {
    Mat3 A;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            A.e[i][j] = c_scale(c_sub(M.e[i][j], c_conj(M.e[j][i])), 0.5);
    c128 tr = c_scale(c_add(c_add(A.e[0][0], A.e[1][1]), A.e[2][2]), 1.0 / 3.0);
    A.e[0][0] = c_sub(A.e[0][0], tr);
    A.e[1][1] = c_sub(A.e[1][1], tr);
    A.e[2][2] = c_sub(A.e[2][2], tr);
    return A;
}

/* Exact exp(Z) where Z is anti-Hermitian traceless -> Q = -i * Z is Hermitian traceless */
__device__ static inline Mat3 m3_exp_antiH(const Mat3 &Z) {
    Mat3 Q;
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            Q.e[i][j] = c_make(Z.e[i][j].i, -Z.e[i][j].r); /* -i * (r + i*im) = im - i*r */

    Mat3 Q2 = m3_mul(Q, Q);
    double c0 = m3_re_tr_mul(Q, Q2) / 3.0;
    double c1 = 0.5 * (Q2.e[0][0].r + Q2.e[1][1].r + Q2.e[2][2].r);

    if (c1 < 1e-24) {
        Mat3 R = m3_eye();
        #pragma unroll
        for (int i = 0; i < 3; i++)
            #pragma unroll
            for (int j = 0; j < 3; j++)
                R.e[i][j] = c_add(R.e[i][j], c_sub(Z.e[i][j], c_scale(Q2.e[i][j], 0.5)));
        return m3_project_su3(R);
    }

    int flip = 0;
    double c0_use = c0;
    if (c0_use < 0.0) { c0_use = -c0_use; flip = 1; }

    double c0_max = 2.0 * pow(c1 / 3.0, 1.5);
    double ratio = (c0_max > 1e-30) ? (c0_use / c0_max) : 0.0;
    if (ratio > 1.0) ratio = 1.0;
    if (ratio < -1.0) ratio = -1.0;
    double theta = acos(ratio);
    double u = sqrt(c1 / 3.0) * cos(theta / 3.0);
    double w = sqrt(c1) * sin(theta / 3.0);

    double u2 = u * u, w2 = w * w;
    double xi0 = (fabs(w) < 1e-4)
        ? (1.0 - w2 / 6.0 * (1.0 - w2 / 20.0 * (1.0 - w2 / 42.0)))
        : (sin(w) / w);

    double cos_u, sin_u, cos_2u, sin_2u;
    sincos(u, &sin_u, &cos_u);
    sincos(2.0 * u, &sin_2u, &cos_2u);
    double cos_w = cos(w);

    c128 e2iu = c_make(cos_2u, sin_2u);
    c128 emiu = c_make(cos_u, -sin_u);

    c128 h0 = c_add(c_scale(e2iu, u2 - w2),
                    c_mul(emiu, c_make(8.0 * u2 * cos_w, 2.0 * u * (3.0 * u2 + w2) * xi0)));
    c128 h1 = c_sub(c_scale(e2iu, 2.0 * u),
                    c_mul(emiu, c_make(2.0 * u * cos_w, -(3.0 * u2 - w2) * xi0)));
    c128 h2 = c_sub(e2iu,
                    c_mul(emiu, c_make(cos_w, 3.0 * u * xi0)));

    double inv_denom = 1.0 / (9.0 * u2 - w2);
    c128 f0 = c_scale(h0, inv_denom);
    c128 f1 = c_scale(h1, inv_denom);
    c128 f2 = c_scale(h2, inv_denom);

    if (flip) {
        f0 = c_conj(f0);
        f1 = c_make(-f1.r, f1.i); /* -conj(f1) */
        f2 = c_conj(f2);
    }

    Mat3 R;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            c128 val = c_add(c_mul(f1, Q.e[i][j]), c_mul(f2, Q2.e[i][j]));
            if (i == j) val = c_add(val, f0);
            R.e[i][j] = val;
        }
    }
    return R;
}

__device__ static inline size_t lex_site(int x, int y, int z, int t, int Lx, int Ly, int Lz) {
    return (((size_t)t * Lz + z) * Ly + y) * Lx + x;
}

__device__ static inline size_t lex_link(int mu, int x, int y, int z, int t, int Lx, int Ly, int Lz, size_t V) {
    return (size_t)mu * V + lex_site(x, y, z, t, Lx, Ly, Lz);
}

__device__ static inline void decode_site(size_t s, int Lx, int Ly, int Lz, int &x, int &y, int &z, int &t) {
    x = (int)(s % Lx); s /= Lx;
    y = (int)(s % Ly); s /= Ly;
    z = (int)(s % Lz);
    t = (int)(s / Lz);
}

/* ==================== QDP -> LEX UNPACK ON GPU ==================== */

__global__ void kernel_qdp_to_lex(const double *__restrict__ qdp, double *__restrict__ lex,
                                  int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * V) return;
    int mu = (int)(idx / V);
    size_t s = idx - (size_t)mu * V;
    int x, y, z, t;
    decode_site(s, Lx, Ly, Lz, x, y, z, t);
    int parity = (x + y + z + t) & 1;
    size_t cb = s >> 1;
    size_t Vh = V >> 1;
    size_t qoff = (size_t)mu * V + (size_t)parity * Vh + cb;
    const double *src = qdp + 18 * qoff;
    double *dst = lex + 18 * idx;
    #pragma unroll
    for (int k = 0; k < 18; k++) dst[k] = src[k];
}

/* ==================== WILSON FLOW KERNELS ==================== */

__global__ void kernel_wilson_Z(const double *__restrict__ U, double *__restrict__ Z_out,
                                int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * V) return;

    int mu = (int)(idx / V);
    size_t s = idx - (size_t)mu * V;
    int L[4] = {Lx, Ly, Lz, Lt};
    int c[4];
    decode_site(s, Lx, Ly, Lz, c[0], c[1], c[2], c[3]);
    int cp[4] = {c[0], c[1], c[2], c[3]};
    cp[mu] = (cp[mu] + 1) % L[mu];

    Mat3 u = m3_load(U + 18 * idx);
    Mat3 st = m3_zero();

    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        int cnu[4] = {c[0], c[1], c[2], c[3]};
        cnu[nu] = (cnu[nu] + 1) % L[nu];
        Mat3 u1 = m3_load(U + 18 * lex_link(nu, cp[0], cp[1], cp[2], cp[3], Lx, Ly, Lz, V));
        Mat3 u2 = m3_load(U + 18 * lex_link(mu, cnu[0], cnu[1], cnu[2], cnu[3], Lx, Ly, Lz, V));
        Mat3 u3 = m3_load(U + 18 * lex_link(nu, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
        st = m3_add(st, m3_mul_dag(m3_mul_dag(u1, u2), u3));

        int cmnu[4] = {c[0], c[1], c[2], c[3]};
        cmnu[nu] = (cmnu[nu] + L[nu] - 1) % L[nu];
        int cpmnu[4] = {cp[0], cp[1], cp[2], cp[3]};
        cpmnu[nu] = (cpmnu[nu] + L[nu] - 1) % L[nu];
        Mat3 b1 = m3_load(U + 18 * lex_link(nu, cpmnu[0], cpmnu[1], cpmnu[2], cpmnu[3], Lx, Ly, Lz, V));
        Mat3 b2 = m3_load(U + 18 * lex_link(mu, cmnu[0], cmnu[1], cmnu[2], cmnu[3], Lx, Ly, Lz, V));
        Mat3 b3 = m3_load(U + 18 * lex_link(nu, cmnu[0], cmnu[1], cmnu[2], cmnu[3], Lx, Ly, Lz, V));
        st = m3_add(st, m3_mul(m3_dag_mul(b1, m3_dag(b2)), b3));
    }
    Mat3 Z = m3_scale(m3_ta(m3_mul(u, st)), -1.0);
    m3_store(Z_out + 18 * idx, Z);
}

/* Low-storage Luscher RK3 update kernels (stage = 1, 2, 3) */
__global__ void kernel_rk3_update(double *__restrict__ U,
                                  const double *__restrict__ Z,
                                  double *__restrict__ X,
                                  size_t n_links, double eps, int stage) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_links) return;
    Mat3 u = m3_load(U + 18 * idx);
    Mat3 z = m3_load(Z + 18 * idx);

    if (stage == 1) {
        Mat3 xnew = m3_scale(z, -(17.0 / 36.0) * eps);
        m3_store(X + 18 * idx, xnew);
        Mat3 arg = m3_scale(z, 0.25 * eps);
        m3_store(U + 18 * idx, m3_mul(m3_exp_antiH(arg), u));
    } else if (stage == 2) {
        Mat3 xold = m3_load(X + 18 * idx);
        Mat3 xnew = m3_add(xold, m3_scale(z, (8.0 / 9.0) * eps));
        m3_store(X + 18 * idx, xnew);
        m3_store(U + 18 * idx, m3_mul(m3_exp_antiH(xnew), u));
    } else {
        Mat3 xold = m3_load(X + 18 * idx);
        Mat3 arg = m3_sub(m3_scale(z, 0.75 * eps), xold);
        m3_store(U + 18 * idx, m3_project_su3(m3_mul(m3_exp_antiH(arg), u)));
    }
}

/* Flow observables kernel: sums (plaq, E_clov, Q_clov) across all sites */
__global__ void kernel_flow_obs(const double *__restrict__ U, int Lx, int Ly, int Lz, int Lt,
                                double *__restrict__ d_sums) {
    __shared__ double sh_plaq[256];
    __shared__ double sh_eclov[256];
    __shared__ double sh_q[256];

    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double l_plaq = 0.0, l_eclov = 0.0, l_q = 0.0;

    if (s < V) {
        int L[4] = {Lx, Ly, Lz, Lt};
        int c[4];
        decode_site(s, Lx, Ly, Lz, c[0], c[1], c[2], c[3]);

        Mat3 U0[4];
        #pragma unroll
        for (int mu = 0; mu < 4; mu++) {
            U0[mu] = m3_load(U + 18 * ((size_t)mu * V + s));
        }

        Mat3 F[6];
        int pidx = 0;
        for (int mu = 0; mu < 4; mu++) {
            int cm[4] = {c[0], c[1], c[2], c[3]};
            cm[mu] = (cm[mu] + 1) % L[mu];
            int cmm[4] = {c[0], c[1], c[2], c[3]};
            cmm[mu] = (cmm[mu] + L[mu] - 1) % L[mu];
            Mat3 U_mu_xmm = m3_load(U + 18 * lex_link(mu, cmm[0], cmm[1], cmm[2], cmm[3], Lx, Ly, Lz, V));

            for (int nu = mu + 1; nu < 4; nu++) {
                int cv[4] = {c[0], c[1], c[2], c[3]};
                cv[nu] = (cv[nu] + 1) % L[nu];
                int cmn[4] = {c[0], c[1], c[2], c[3]};
                cmn[nu] = (cmn[nu] + L[nu] - 1) % L[nu];
                int cmmn[4] = {cmm[0], cmm[1], cmm[2], cmm[3]};
                cmmn[nu] = (cmmn[nu] + L[nu] - 1) % L[nu];
                int cmmv[4] = {cmm[0], cmm[1], cmm[2], cmm[3]};
                cmmv[nu] = (cmmv[nu] + 1) % L[nu];
                int cm_mn[4] = {cm[0], cm[1], cm[2], cm[3]};
                cm_mn[nu] = (cm_mn[nu] + L[nu] - 1) % L[nu];

                Mat3 U_nu_xm = m3_load(U + 18 * lex_link(nu, cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz, V));
                Mat3 U_mu_xv = m3_load(U + 18 * lex_link(mu, cv[0], cv[1], cv[2], cv[3], Lx, Ly, Lz, V));

                Mat3 P1 = m3_mul_dag(m3_mul_dag(m3_mul(U0[mu], U_nu_xm), U_mu_xv), U0[nu]);
                l_plaq += m3_tr(P1).r / 18.0;

                Mat3 U_mu_xmmv = m3_load(U + 18 * lex_link(mu, cmmv[0], cmmv[1], cmmv[2], cmmv[3], Lx, Ly, Lz, V));
                Mat3 U_nu_xmm  = m3_load(U + 18 * lex_link(nu, cmm[0], cmm[1], cmm[2], cmm[3], Lx, Ly, Lz, V));
                Mat3 P2 = m3_mul(m3_mul_dag(m3_mul_dag(U0[nu], U_mu_xmmv), U_nu_xmm), U_mu_xmm);

                Mat3 U_nu_xmmn = m3_load(U + 18 * lex_link(nu, cmmn[0], cmmn[1], cmmn[2], cmmn[3], Lx, Ly, Lz, V));
                Mat3 U_mu_xmmn = m3_load(U + 18 * lex_link(mu, cmmn[0], cmmn[1], cmmn[2], cmmn[3], Lx, Ly, Lz, V));
                Mat3 U_nu_xmn  = m3_load(U + 18 * lex_link(nu, cmn[0], cmn[1], cmn[2], cmn[3], Lx, Ly, Lz, V));
                Mat3 P3 = m3_mul(m3_mul(m3_dag_mul(U_mu_xmm, m3_dag(U_nu_xmmn)), U_mu_xmmn), U_nu_xmn);

                Mat3 U_mu_xmn   = m3_load(U + 18 * lex_link(mu, cmn[0], cmn[1], cmn[2], cmn[3], Lx, Ly, Lz, V));
                Mat3 U_nu_xm_mn = m3_load(U + 18 * lex_link(nu, cm_mn[0], cm_mn[1], cm_mn[2], cm_mn[3], Lx, Ly, Lz, V));
                Mat3 P4 = m3_mul_dag(m3_mul(m3_dag_mul(U_nu_xmn, U_mu_xmn), U_nu_xm_mn), U0[mu]);

                Mat3 Qcl = m3_add(m3_add(P1, P2), m3_add(P3, P4));
                F[pidx] = m3_scale(m3_ta(Qcl), 0.25);
                l_eclov += -m3_re_tr_mul(F[pidx], F[pidx]);
                pidx++;
            }
        }
        double t0 = m3_re_tr_mul(F[0], F[5]);
        double t1 = m3_re_tr_mul(F[1], F[4]);
        double t2 = m3_re_tr_mul(F[2], F[3]);
        l_q = -(t0 - t1 + t2) / (4.0 * M_PI * M_PI);
    }

    int tid = threadIdx.x;
    sh_plaq[tid]  = l_plaq;
    sh_eclov[tid] = l_eclov;
    sh_q[tid]     = l_q;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_plaq[tid]  += sh_plaq[tid + stride];
            sh_eclov[tid] += sh_eclov[tid + stride];
            sh_q[tid]     += sh_q[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&d_sums[0], sh_plaq[0]);
        atomicAdd(&d_sums[1], sh_eclov[0]);
        atomicAdd(&d_sums[2], sh_q[0]);
    }
}

/* ==================== 3D SPATIAL APE SMEARING KERNELS ==================== */

__global__ void kernel_spatial_ape_step(const double *__restrict__ U_in,
                                        double *__restrict__ U_out,
                                        int Lx, int Ly, int Lz, int Lt, double alpha) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * V) return;

    int i = (int)(idx / V);
    size_t s = idx - (size_t)i * V;
    int L[4] = {Lx, Ly, Lz, Lt};
    int c[4];
    decode_site(s, Lx, Ly, Lz, c[0], c[1], c[2], c[3]);
    int ci[4] = {c[0], c[1], c[2], c[3]};
    ci[i] = (ci[i] + 1) % L[i];

    Mat3 ui = m3_load(U_in + 18 * idx);
    Mat3 st = m3_zero();
    for (int j = 0; j < 3; j++) {
        if (j == i) continue;
        int cj[4] = {c[0], c[1], c[2], c[3]};
        cj[j] = (cj[j] + 1) % L[j];
        Mat3 a1 = m3_load(U_in + 18 * lex_link(j, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
        Mat3 a2 = m3_load(U_in + 18 * lex_link(i, cj[0], cj[1], cj[2], cj[3], Lx, Ly, Lz, V));
        Mat3 a3 = m3_load(U_in + 18 * lex_link(j, ci[0], ci[1], ci[2], ci[3], Lx, Ly, Lz, V));
        st = m3_add(st, m3_mul_dag(m3_mul(a1, a2), a3));

        int cmj[4] = {c[0], c[1], c[2], c[3]};
        cmj[j] = (cmj[j] + L[j] - 1) % L[j];
        int cimj[4] = {ci[0], ci[1], ci[2], ci[3]};
        cimj[j] = (cimj[j] + L[j] - 1) % L[j];
        Mat3 b1 = m3_load(U_in + 18 * lex_link(j, cmj[0], cmj[1], cmj[2], cmj[3], Lx, Ly, Lz, V));
        Mat3 b2 = m3_load(U_in + 18 * lex_link(i, cmj[0], cmj[1], cmj[2], cmj[3], Lx, Ly, Lz, V));
        Mat3 b3 = m3_load(U_in + 18 * lex_link(j, cimj[0], cimj[1], cimj[2], cimj[3], Lx, Ly, Lz, V));
        st = m3_add(st, m3_mul(m3_dag_mul(b1, b2), b3));
    }
    Mat3 comb = m3_add(m3_scale(ui, 1.0 - alpha), m3_scale(st, alpha / 4.0));
    m3_store(U_out + 18 * idx, m3_polar_su3(comb));
}

__global__ void kernel_spatial_plaq(const double *__restrict__ U, int Lx, int Ly, int Lz, int Lt, double *d_sum) {
    __shared__ double sh[256];
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double lp = 0.0;
    if (s < V) {
        int L[4] = {Lx, Ly, Lz, Lt};
        int c[4];
        decode_site(s, Lx, Ly, Lz, c[0], c[1], c[2], c[3]);
        for (int i = 0; i < 3; i++) {
            int ci[4] = {c[0], c[1], c[2], c[3]};
            ci[i] = (ci[i] + 1) % L[i];
            Mat3 u_i = m3_load(U + 18 * lex_link(i, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
            for (int j = i + 1; j < 3; j++) {
                int cj[4] = {c[0], c[1], c[2], c[3]};
                cj[j] = (cj[j] + 1) % L[j];
                Mat3 u_j    = m3_load(U + 18 * lex_link(j, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
                Mat3 u_j_xi = m3_load(U + 18 * lex_link(j, ci[0], ci[1], ci[2], ci[3], Lx, Ly, Lz, V));
                Mat3 u_i_xj = m3_load(U + 18 * lex_link(i, cj[0], cj[1], cj[2], cj[3], Lx, Ly, Lz, V));
                Mat3 P = m3_mul_dag(m3_mul_dag(m3_mul(u_i, u_j_xi), u_i_xj), u_j);
                lp += m3_tr(P).r / 9.0;
            }
        }
    }
    int tid = threadIdx.x;
    sh[tid] = lp;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(d_sum, sh[0]);
}

/* ==================== STATIC WILSON LOOP KERNELS ==================== */

__global__ void kernel_extend_T_line(const double *__restrict__ prev,
                                     const double *__restrict__ U3,
                                     double *__restrict__ curr,
                                     int Lx, int Ly, int Lz, int Lt, int T) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= V) return;
    int x, y, z, t;
    decode_site(s, Lx, Ly, Lz, x, y, z, t);
    int tn = (t + T - 1) % Lt;
    size_t sn = lex_site(x, y, z, tn, Lx, Ly, Lz);
    Mat3 a = m3_load(prev + 18 * s);
    Mat3 b = m3_load(U3 + 18 * sn);
    m3_store(curr + 18 * s, m3_mul(a, b));
}

__constant__ int c_dirs[64];
__constant__ int c_signs[64];

__global__ void kernel_build_S_path(const double *__restrict__ U,
                                    double *__restrict__ S_buf,
                                    int Lx, int Ly, int Lz, int Lt,
                                    int nsteps, int multi_axis) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t s0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s0 >= V) return;
    int L[4] = {Lx, Ly, Lz, Lt};
    int c0[4];
    decode_site(s0, Lx, Ly, Lz, c0[0], c0[1], c0[2], c0[3]);

    int c[4] = {c0[0], c0[1], c0[2], c0[3]};
    Mat3 P1 = m3_eye();
    for (int k = 0; k < nsteps; k++) {
        int d = c_dirs[k];
        if (c_signs[k] > 0) {
            Mat3 u = m3_load(U + 18 * lex_link(d, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
            P1 = m3_mul(P1, u);
            c[d] = (c[d] + 1) % L[d];
        } else {
            c[d] = (c[d] + L[d] - 1) % L[d];
            Mat3 u = m3_load(U + 18 * lex_link(d, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
            P1 = m3_mul_dag(P1, u);
        }
    }
    if (multi_axis) {
        int c2[4] = {c0[0], c0[1], c0[2], c0[3]};
        Mat3 P2 = m3_eye();
        for (int k = nsteps - 1; k >= 0; k--) {
            int d = c_dirs[k];
            if (c_signs[k] > 0) {
                Mat3 u = m3_load(U + 18 * lex_link(d, c2[0], c2[1], c2[2], c2[3], Lx, Ly, Lz, V));
                P2 = m3_mul(P2, u);
                c2[d] = (c2[d] + 1) % L[d];
            } else {
                c2[d] = (c2[d] + L[d] - 1) % L[d];
                Mat3 u = m3_load(U + 18 * lex_link(d, c2[0], c2[1], c2[2], c2[3], Lx, Ly, Lz, V));
                P2 = m3_mul_dag(P2, u);
            }
        }
        P1 = m3_scale(m3_add(P1, P2), 0.5);
    }
    m3_store(S_buf + 18 * s0, P1);
}

__global__ void kernel_contract_W(const double *__restrict__ S_buf,
                                  const double *__restrict__ TL,
                                  int Lx, int Ly, int Lz, int Lt,
                                  int dxs, int dys, int dzs, int T,
                                  double *__restrict__ d_sum) {
    __shared__ double sh[256];
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (s < V) {
        int x, y, z, t;
        decode_site(s, Lx, Ly, Lz, x, y, z, t);
        int xR = (x + dxs) % Lx;
        int yR = (y + dys) % Ly;
        int zR = (z + dzs) % Lz;
        int tT = (t + T) % Lt;
        size_t s_xRt = lex_site(xR, yR, zR, t,  Lx, Ly, Lz);
        size_t s_xtT = lex_site(x,  y,  z,  tT, Lx, Ly, Lz);
        Mat3 S0 = m3_load(S_buf + 18 * s);
        Mat3 TR = m3_load(TL + 18 * s_xRt);
        Mat3 ST = m3_load(S_buf + 18 * s_xtT);
        Mat3 T0 = m3_load(TL + 18 * s);
        Mat3 A = m3_mul(S0, TR);
        Mat3 B = m3_mul(T0, ST);
        val = m3_re_tr_mul_dag(A, B) / 3.0;
    }
    int tid = threadIdx.x;
    sh[tid] = val;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(d_sum, sh[0]);
}

/* ==================== PERSISTENT GPU CONTEXT ==================== */

struct GpuCtx {
    int Lx, Ly, Lz, Lt;
    size_t V;
    int maxT;
    double *h_qdp;    /* pinned host read buffer */
    double *d_U;      /* 4 * V * 18 */
    double *d_Z;      /* 4 * V * 18 */
    double *d_X;      /* 4 * V * 18 (also reused as APE tmp / QDP upload buf) */
    double *d_Tlines; /* maxT * V * 18 */
    double *d_Sbuf;   /* V * 18 */
    double *d_sums;   /* 4 doubles */
};

static int build_staircase_steps(int dx, int dy, int dz, int *dirs, int *signs) {
    int ad[3] = {abs(dx), abs(dy), abs(dz)};
    int sg[3] = {dx >= 0 ? 1 : -1, dy >= 0 ? 1 : -1, dz >= 0 ? 1 : -1};
    int cur[3] = {0, 0, 0};
    int total = ad[0] + ad[1] + ad[2];
    double r2 = (double)(ad[0]*ad[0] + ad[1]*ad[1] + ad[2]*ad[2]);
    for (int k = 0; k < total; k++) {
        int best_m = -1;
        double best_dist = 1e30;
        for (int m = 0; m < 3; m++) {
            if (cur[m] >= ad[m]) continue;
            int nxt[3] = {cur[0], cur[1], cur[2]};
            nxt[m]++;
            double dot = nxt[0]*ad[0] + nxt[1]*ad[1] + nxt[2]*ad[2];
            double n2 = nxt[0]*nxt[0] + nxt[1]*nxt[1] + nxt[2]*nxt[2];
            double d2 = n2 - (dot * dot) / r2;
            if (d2 < best_dist - 1e-12) { best_dist = d2; best_m = m; }
        }
        dirs[k] = best_m;
        signs[k] = sg[best_m];
        cur[best_m]++;
    }
    return total;
}

extern "C" {

void *gpu_ctx_create(int Lx, int Ly, int Lz, int Lt, int maxT) {
    GpuCtx *ctx = (GpuCtx *)calloc(1, sizeof(GpuCtx));
    if (!ctx) return NULL;
    ctx->Lx = Lx; ctx->Ly = Ly; ctx->Lz = Lz; ctx->Lt = Lt;
    ctx->V = (size_t)Lx * Ly * Lz * Lt;
    ctx->maxT = maxT;
    size_t gauge_bytes = 4 * ctx->V * 18 * sizeof(double);
    size_t site_bytes  = ctx->V * 18 * sizeof(double);

    ctx->h_qdp = (double *)malloc(gauge_bytes);
    if (!ctx->h_qdp) { free(ctx); return NULL; }
    if (cudaMalloc(&ctx->d_U, gauge_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_Z, gauge_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_X, gauge_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sums, 4 * sizeof(double)) != cudaSuccess) {
        free(ctx->h_qdp); cudaFree(ctx->d_U); cudaFree(ctx->d_Z); cudaFree(ctx->d_X); cudaFree(ctx->d_sums);
        free(ctx); return NULL;
    }
    if (maxT > 0) {
        if (cudaMalloc(&ctx->d_Tlines, (size_t)maxT * site_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_Sbuf, site_bytes) != cudaSuccess) {
            free(ctx->h_qdp); cudaFree(ctx->d_U); cudaFree(ctx->d_Z); cudaFree(ctx->d_X);
            cudaFree(ctx->d_sums); cudaFree(ctx->d_Tlines); cudaFree(ctx->d_Sbuf);
            free(ctx); return NULL;
        }
    }
    return ctx;
}

void gpu_ctx_destroy(void *vctx) {
    if (!vctx) return;
    GpuCtx *ctx = (GpuCtx *)vctx;
    free(ctx->h_qdp);
    cudaFree(ctx->d_U);
    cudaFree(ctx->d_Z);
    cudaFree(ctx->d_X);
    cudaFree(ctx->d_Tlines);
    cudaFree(ctx->d_Sbuf);
    cudaFree(ctx->d_sums);
    free(ctx);
}

int gpu_load_qdp(void *vctx, const char *path) {
    GpuCtx *ctx = (GpuCtx *)vctx;
    size_t n_doubles = 4 * ctx->V * 18;
    FILE *f = fopen(path, "rb");
    if (!f) return -2;
    size_t got = fread(ctx->h_qdp, sizeof(double), n_doubles, f);
    fclose(f);
    if (got != n_doubles) return -3;

    CUDA_CHECK(cudaMemcpy(ctx->d_X, ctx->h_qdp, n_doubles * sizeof(double), cudaMemcpyHostToDevice));
    int threads = 256;
    int blocks = (int)((4 * ctx->V + threads - 1) / threads);
    kernel_qdp_to_lex<<<blocks, threads>>>(ctx->d_X, ctx->d_U, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

static int measure_obs_device(GpuCtx *ctx, double out[4]) {
    CUDA_CHECK(cudaMemset(ctx->d_sums, 0, 3 * sizeof(double)));
    int threads = 256;
    int blocks = (int)((ctx->V + threads - 1) / threads);
    kernel_flow_obs<<<blocks, threads>>>(ctx->d_U, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt, ctx->d_sums);
    double h_sums[3];
    CUDA_CHECK(cudaMemcpy(h_sums, ctx->d_sums, 3 * sizeof(double), cudaMemcpyDeviceToHost));
    double plaq = h_sums[0] / (double)ctx->V;
    out[0] = plaq;
    out[1] = 36.0 * (1.0 - plaq);
    out[2] = h_sums[1] / (double)ctx->V;
    out[3] = h_sums[2];
    return 0;
}

int gpu_wilson_flow_trajectory(void *vctx, int n_steps, double eps, int measure_every, double *out_rows) {
    GpuCtx *ctx = (GpuCtx *)vctx;
    size_t n_links = 4 * ctx->V;
    int threads = 256;
    int blocks = (int)((n_links + threads - 1) / threads);

    int row = 0;
    double obs[4];
    if (measure_obs_device(ctx, obs) != 0) return -1;
    out_rows[5 * row + 0] = 0.0;
    out_rows[5 * row + 1] = obs[0];
    out_rows[5 * row + 2] = obs[1];
    out_rows[5 * row + 3] = obs[2];
    out_rows[5 * row + 4] = obs[3];
    row++;

    for (int step = 1; step <= n_steps; step++) {
        /* Stage 1 */
        kernel_wilson_Z<<<blocks, threads>>>(ctx->d_U, ctx->d_Z, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt);
        kernel_rk3_update<<<blocks, threads>>>(ctx->d_U, ctx->d_Z, ctx->d_X, n_links, eps, 1);
        /* Stage 2 */
        kernel_wilson_Z<<<blocks, threads>>>(ctx->d_U, ctx->d_Z, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt);
        kernel_rk3_update<<<blocks, threads>>>(ctx->d_U, ctx->d_Z, ctx->d_X, n_links, eps, 2);
        /* Stage 3 */
        kernel_wilson_Z<<<blocks, threads>>>(ctx->d_U, ctx->d_Z, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt);
        kernel_rk3_update<<<blocks, threads>>>(ctx->d_U, ctx->d_Z, ctx->d_X, n_links, eps, 3);

        if (measure_every > 0 && (step % measure_every == 0 || step == n_steps)) {
            if (measure_obs_device(ctx, obs) != 0) return -1;
            out_rows[5 * row + 0] = step * eps;
            out_rows[5 * row + 1] = obs[0];
            out_rows[5 * row + 2] = obs[1];
            out_rows[5 * row + 3] = obs[2];
            out_rows[5 * row + 4] = obs[3];
            row++;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return row;
}

double gpu_spatial_ape_smear(void *vctx, int n_sweeps, double alpha) {
    GpuCtx *ctx = (GpuCtx *)vctx;
    int threads = 256;
    int blocks3 = (int)((3 * ctx->V + threads - 1) / threads);
    size_t spat_bytes = 3 * ctx->V * 18 * sizeof(double);

    for (int sw = 0; sw < n_sweeps; sw++) {
        kernel_spatial_ape_step<<<blocks3, threads>>>(ctx->d_U, ctx->d_Z, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt, alpha);
        if (cudaMemcpy(ctx->d_U, ctx->d_Z, spat_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return -1.0;
    }

    if (cudaMemset(ctx->d_sums, 0, sizeof(double)) != cudaSuccess) return -1.0;
    int blocksV = (int)((ctx->V + threads - 1) / threads);
    kernel_spatial_plaq<<<blocksV, threads>>>(ctx->d_U, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt, ctx->d_sums);
    double sum_sp = 0.0;
    if (cudaMemcpy(&sum_sp, ctx->d_sums, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return -1.0;
    return sum_sp / (double)ctx->V;
}

int gpu_compute_static_wilson_loops(void *vctx, int maxT, int n_vecs, const int *vecs, double *W_out) {
    GpuCtx *ctx = (GpuCtx *)vctx;
    if (maxT > ctx->maxT) return -1;
    int threads = 256;
    int blocksV = (int)((ctx->V + threads - 1) / threads);
    size_t site_bytes = ctx->V * 18 * sizeof(double);
    const double *d_U3 = ctx->d_U + 3 * ctx->V * 18;

    /* 1. Build temporal transporters T_lines[T=1..maxT] */
    CUDA_CHECK(cudaMemcpy(ctx->d_Tlines, d_U3, site_bytes, cudaMemcpyDeviceToDevice));
    for (int T = 2; T <= maxT; T++) {
        const double *prev = ctx->d_Tlines + (size_t)(T - 2) * ctx->V * 18;
        double *curr       = ctx->d_Tlines + (size_t)(T - 1) * ctx->V * 18;
        kernel_extend_T_line<<<blocksV, threads>>>(prev, d_U3, curr, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt, T);
    }

    /* 2. For each spatial displacement vector, build S_buf and contract with all T=1..maxT */
    for (int v = 0; v < n_vecs; v++) {
        int dx = vecs[3 * v + 0];
        int dy = vecs[3 * v + 1];
        int dz = vecs[3 * v + 2];
        int dirs[64], signs[64];
        int nsteps = build_staircase_steps(dx, dy, dz, dirs, signs);
        if (nsteps <= 0 || nsteps > 64) {
            for (int T = 0; T < maxT; T++) W_out[v * maxT + T] = 0.0;
            continue;
        }
        int multi_axis = 0;
        for (int k = 1; k < nsteps; k++) if (dirs[k] != dirs[0]) { multi_axis = 1; break; }

        CUDA_CHECK(cudaMemcpyToSymbol(c_dirs, dirs, nsteps * sizeof(int)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_signs, signs, nsteps * sizeof(int)));
        kernel_build_S_path<<<blocksV, threads>>>(ctx->d_U, ctx->d_Sbuf, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt, nsteps, multi_axis);

        int dxs = ((dx % ctx->Lx) + ctx->Lx) % ctx->Lx;
        int dys = ((dy % ctx->Ly) + ctx->Ly) % ctx->Ly;
        int dzs = ((dz % ctx->Lz) + ctx->Lz) % ctx->Lz;

        for (int T = 1; T <= maxT; T++) {
            const double *TL = ctx->d_Tlines + (size_t)(T - 1) * ctx->V * 18;
            CUDA_CHECK(cudaMemset(ctx->d_sums, 0, sizeof(double)));
            kernel_contract_W<<<blocksV, threads>>>(ctx->d_Sbuf, TL, ctx->Lx, ctx->Ly, ctx->Lz, ctx->Lt,
                                                    dxs, dys, dzs, T, ctx->d_sums);
            double s_val = 0.0;
            CUDA_CHECK(cudaMemcpy(&s_val, ctx->d_sums, sizeof(double), cudaMemcpyDeviceToHost));
            W_out[v * maxT + (T - 1)] = s_val / (double)ctx->V;
        }
    }
    return 0;
}

} /* extern "C" */
