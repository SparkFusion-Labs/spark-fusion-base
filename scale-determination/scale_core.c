/*
 * scale_core.c — Fast CPU-only C11 + OpenMP library for Lattice QCD scale setting:
 *   1. Gradient flow (Luscher RK3 Wilson flow) measuring E_plaq(t), E_clov(t), Q_clov(t)
 *   2. 3D Spatial APE smearing (temporal links strictly untouched -> transfer matrix exact)
 *   3. On-axis & off-axis static quark-antiquark Wilson loops W(r, T)
 *
 * Strictly CPU-only (zero GPU usage) so production HMC on NVIDIA GB10 runs undisturbed.
 *
 * Layout:
 *   - QDP file format: [dir=0..3][parity=0..1][cb=0..V/2-1][18 doubles]
 *   - Lexicographic format: [dir=0..3][t=0..Lt-1][z=0..Lz-1][y=0..Ly-1][x=0..Lx-1][18 doubles]
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef double complex c128;

typedef struct {
    c128 e[3][3];
} Mat3;

static inline Mat3 m3_zero(void) {
    Mat3 m;
    memset(&m, 0, sizeof(m));
    return m;
}

static inline Mat3 m3_eye(void) {
    Mat3 m = m3_zero();
    m.e[0][0] = 1.0;
    m.e[1][1] = 1.0;
    m.e[2][2] = 1.0;
    return m;
}

static inline Mat3 m3_load(const double *p) {
    Mat3 m;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            int k = 2 * (r * 3 + c);
            m.e[r][c] = p[k] + I * p[k + 1];
        }
    }
    return m;
}

static inline void m3_store(double *p, Mat3 m) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            int k = 2 * (r * 3 + c);
            p[k] = creal(m.e[r][c]);
            p[k + 1] = cimag(m.e[r][c]);
        }
    }
}

static inline Mat3 m3_mul(Mat3 a, Mat3 b) {
    Mat3 o;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            o.e[i][j] = a.e[i][0] * b.e[0][j] + a.e[i][1] * b.e[1][j] + a.e[i][2] * b.e[2][j];
        }
    }
    return o;
}

static inline Mat3 m3_mul_dag(Mat3 a, Mat3 b) {
    Mat3 o;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            o.e[i][j] = a.e[i][0] * conj(b.e[j][0]) + a.e[i][1] * conj(b.e[j][1]) + a.e[i][2] * conj(b.e[j][2]);
        }
    }
    return o;
}

static inline Mat3 m3_dag_mul(Mat3 a, Mat3 b) {
    Mat3 o;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            o.e[i][j] = conj(a.e[0][i]) * b.e[0][j] + conj(a.e[1][i]) * b.e[1][j] + conj(a.e[2][i]) * b.e[2][j];
        }
    }
    return o;
}

static inline Mat3 m3_dag(Mat3 a) {
    Mat3 o;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            o.e[i][j] = conj(a.e[j][i]);
    return o;
}

static inline Mat3 m3_add(Mat3 a, Mat3 b) {
    Mat3 o;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            o.e[i][j] = a.e[i][j] + b.e[i][j];
    return o;
}

static inline Mat3 m3_sub(Mat3 a, Mat3 b) {
    Mat3 o;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            o.e[i][j] = a.e[i][j] - b.e[i][j];
    return o;
}

static inline Mat3 m3_scale(Mat3 a, c128 s) {
    Mat3 o;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            o.e[i][j] = a.e[i][j] * s;
    return o;
}

static inline c128 m3_tr(Mat3 a) {
    return a.e[0][0] + a.e[1][1] + a.e[2][2];
}

static inline double m3_re_tr_mul_dag(Mat3 a, Mat3 b) {
    double s = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            s += creal(a.e[i][j]) * creal(b.e[i][j]) + cimag(a.e[i][j]) * cimag(b.e[i][j]);
    return s;
}

static inline c128 m3_det(Mat3 a) {
    return a.e[0][0] * (a.e[1][1] * a.e[2][2] - a.e[1][2] * a.e[2][1])
         - a.e[0][1] * (a.e[1][0] * a.e[2][2] - a.e[1][2] * a.e[2][0])
         + a.e[0][2] * (a.e[1][0] * a.e[2][1] - a.e[1][1] * a.e[2][0]);
}

static inline Mat3 m3_project_su3(Mat3 in) {
    Mat3 m = in;
    double n0 = creal(m.e[0][0]*conj(m.e[0][0]) + m.e[0][1]*conj(m.e[0][1]) + m.e[0][2]*conj(m.e[0][2]));
    if (n0 < 1e-30) return m3_eye();
    double inv0 = 1.0 / sqrt(n0);
    for (int c = 0; c < 3; c++) m.e[0][c] *= inv0;
    c128 dot = conj(m.e[0][0])*m.e[1][0] + conj(m.e[0][1])*m.e[1][1] + conj(m.e[0][2])*m.e[1][2];
    for (int c = 0; c < 3; c++) m.e[1][c] -= dot * m.e[0][c];
    double n1 = creal(m.e[1][0]*conj(m.e[1][0]) + m.e[1][1]*conj(m.e[1][1]) + m.e[1][2]*conj(m.e[1][2]));
    if (n1 < 1e-30) return m3_eye();
    double inv1 = 1.0 / sqrt(n1);
    for (int c = 0; c < 3; c++) m.e[1][c] *= inv1;
    m.e[2][0] = conj(m.e[0][1]*m.e[1][2] - m.e[0][2]*m.e[1][1]);
    m.e[2][1] = conj(m.e[0][2]*m.e[1][0] - m.e[0][0]*m.e[1][2]);
    m.e[2][2] = conj(m.e[0][0]*m.e[1][1] - m.e[0][1]*m.e[1][0]);
    return m;
}

/* Gauge-covariant Frobenius-optimal polar projection onto SU(3) (used in APE smearing) */
static inline Mat3 m3_polar_su3(Mat3 M) {
    /* Maximize Re Tr(U^dag M) via Cabibbo-Marinari / Newton-Schulz + SU(3) phase refinement.
       First find U in U(3) closest to M via Newton-Schulz, then iteratively maximize Re Tr(U^dag M)
       over SU(2) subgroups so the final projection is exact argmax_{U in SU(3)} Re Tr(U^dag M)! */
    Mat3 X = M;
    double f2 = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            f2 += creal(X.e[i][j]) * creal(X.e[i][j]) + cimag(X.e[i][j]) * cimag(X.e[i][j]);
    if (f2 < 1e-30) return m3_eye();
    double sc = sqrt(3.0 / f2);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            X.e[i][j] *= sc;

    for (int it = 0; it < 10; it++) {
        Mat3 XdX = m3_dag_mul(X, X);
        Mat3 T;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                T.e[i][j] = (i == j ? 3.0 : 0.0) - XdX.e[i][j];
        X = m3_scale(m3_mul(X, T), 0.5);
    }
    c128 d = m3_det(X);
    double ang = atan2(cimag(d), creal(d)) / 3.0;
    X = m3_scale(X, cos(-ang) + I * sin(-ang));
    X = m3_project_su3(X);

    /* 4 sweeps of SU(2) subgroup maximization of Re Tr(X^dag M) -> exact SU(3) polar projection */
    const int sub[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 4; sw++) {
        for (int s = 0; s < 3; s++) {
            int p = sub[s][0], q = sub[s][1];
            /* W = X * M^dag; we want R in SU(2)_{pq} maximizing Re Tr(R^dag W) => X <- R * X?
               Actually: Re Tr(X'^dag M) = Re Tr(U^dag (X^dag M)) if X' = X U, or Re Tr(R (M X^dag)) if X' = R^dag X.
               Let W = M * X^dag. If X' = R * X, then Re Tr(X'^dag M) = Re Tr(X^dag R^dag M) = Re Tr(R^dag W). */
            Mat3 W = m3_mul_dag(M, X);
            double a0 = creal(W.e[p][p]) + creal(W.e[q][q]);
            double a1 = cimag(W.e[p][q]) + cimag(W.e[q][p]);
            double a2 = creal(W.e[p][q]) - creal(W.e[q][p]);
            double a3 = cimag(W.e[p][p]) - cimag(W.e[q][q]);
            double norm = sqrt(a0*a0 + a1*a1 + a2*a2 + a3*a3);
            if (norm < 1e-24) continue;
            a0 /= norm; a1 /= norm; a2 /= norm; a3 /= norm;
            /* R = a0 I + i (a1 sigma1 + a2 sigma2 + a3 sigma3) maximizes Re Tr(R^dag W) */
            c128 r00 = a0 + I * a3;
            c128 r01 = a2 + I * a1;
            c128 r10 = -a2 + I * a1;
            c128 r11 = a0 - I * a3;
            for (int c = 0; c < 3; c++) {
                c128 xp = X.e[p][c], xq = X.e[q][c];
                X.e[p][c] = r00 * xp + r01 * xq;
                X.e[q][c] = r10 * xp + r11 * xq;
            }
        }
    }
    return m3_project_su3(X);
}

static inline Mat3 m3_ta(Mat3 M) {
    Mat3 A;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            A.e[i][j] = 0.5 * (M.e[i][j] - conj(M.e[j][i]));
    c128 tr = (A.e[0][0] + A.e[1][1] + A.e[2][2]) / 3.0;
    A.e[0][0] -= tr;
    A.e[1][1] -= tr;
    A.e[2][2] -= tr;
    return A;
}

/* Exact exp(i * Q) for 3x3 Hermitian traceless Q (Morningstar-Peardon Cayley-Hamilton) */
static inline Mat3 m3_exp_iQ(Mat3 Q) {
    Mat3 Q2 = m3_mul(Q, Q);
    double c0 = creal(m3_tr(m3_mul(Q, Q2))) / 3.0;
    double c1 = 0.5 * creal(m3_tr(Q2));

    if (c1 < 1e-24) {
        Mat3 R = m3_eye();
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                R.e[i][j] += I * Q.e[i][j] - 0.5 * Q2.e[i][j];
        return m3_project_su3(R);
    }

    int flip = 0;
    double c0_use = c0;
    if (c0_use < 0.0) {
        c0_use = -c0_use;
        flip = 1;
    }

    double c0_max = 2.0 * pow(c1 / 3.0, 1.5);
    double ratio = (c0_max > 1e-30) ? (c0_use / c0_max) : 0.0;
    if (ratio > 1.0) ratio = 1.0;
    if (ratio < -1.0) ratio = -1.0;
    double theta = acos(ratio);
    double u = sqrt(c1 / 3.0) * cos(theta / 3.0);
    double w = sqrt(c1) * sin(theta / 3.0);

    double u2 = u * u, w2 = w * w;
    double xi0 = (fabs(w) < 1e-4) ? (1.0 - w2 / 6.0 * (1.0 - w2 / 20.0 * (1.0 - w2 / 42.0))) : (sin(w) / w);

    double cos_u = cos(u), sin_u = sin(u);
    double cos_2u = cos(2.0 * u), sin_2u = sin(2.0 * u);
    double cos_w = cos(w);

    c128 h0 = (u2 - w2) * (cos_2u + I * sin_2u)
            + (cos_u - I * sin_u) * (8.0 * u2 * cos_w + I * 2.0 * u * (3.0 * u2 + w2) * xi0);
    c128 h1 = 2.0 * u * (cos_2u + I * sin_2u)
            - (cos_u - I * sin_u) * (2.0 * u * cos_w - I * (3.0 * u2 - w2) * xi0);
    c128 h2 = (cos_2u + I * sin_2u)
            - (cos_u - I * sin_u) * (cos_w + I * 3.0 * u * xi0);

    double denom = 9.0 * u2 - w2;
    c128 f0 = h0 / denom;
    c128 f1 = h1 / denom;
    c128 f2 = h2 / denom;

    if (flip) {
        f0 = conj(f0);
        f1 = -conj(f1);
        f2 = conj(f2);
    }

    Mat3 R;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            R.e[i][j] = (i == j ? f0 : 0.0) + f1 * Q.e[i][j] + f2 * Q2.e[i][j];
    return R;
}

static inline size_t lex_site(int x, int y, int z, int t, int Lx, int Ly, int Lz) {
    return (((size_t)t * Lz + z) * Ly + y) * Lx + x;
}

static inline size_t lex_link(int mu, int x, int y, int z, int t, int Lx, int Ly, int Lz, size_t V) {
    return (size_t)mu * V + lex_site(x, y, z, t, Lx, Ly, Lz);
}

static inline size_t qdp_link(int mu, int x, int y, int z, int t, int Lx, int Ly, int Lz, size_t V, size_t Vh) {
    size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
    int parity = (x + y + z + t) & 1;
    size_t cb = s >> 1;
    return (size_t)mu * V + (size_t)parity * Vh + cb;
}

void set_num_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
}

int load_qdp_to_lex(const char *path, double *lex_out, int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t Vh = V / 2;
    size_t n_doubles = 4 * V * 18;
    double *qdp = (double *)malloc(n_doubles * sizeof(double));
    if (!qdp) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) { free(qdp); return -2; }
    size_t got = fread(qdp, sizeof(double), n_doubles, f);
    fclose(f);
    if (got != n_doubles) { free(qdp); return -3; }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                    for (int mu = 0; mu < 4; mu++) {
                        size_t qoff = qdp_link(mu, x, y, z, t, Lx, Ly, Lz, V, Vh);
                        memcpy(lex_out + 18 * ((size_t)mu * V + s), qdp + 18 * qoff, 18 * sizeof(double));
                    }
                }
            }
        }
    }
    free(qdp);
    return 0;
}

/* ==================== FAST FLOW OBSERVABLES (plaq, E_plaq, E_clov, Q_clov) ==================== */

void compute_flow_obs(const double *U, int Lx, int Ly, int Lz, int Lt, double out[4]) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};

    double sum_plaq = 0.0, sum_Eclov = 0.0, sum_Q = 0.0;

    #pragma omp parallel for collapse(2) reduction(+: sum_plaq, sum_Eclov, sum_Q) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    int c[4] = {x, y, z, t};
                    Mat3 U0[4];
                    for (int mu = 0; mu < 4; mu++) {
                        U0[mu] = m3_load(U + 18 * lex_link(mu, x, y, z, t, Lx, Ly, Lz, V));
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
                            sum_plaq += creal(m3_tr(P1)) / 18.0;

                            Mat3 U_mu_xmmv = m3_load(U + 18 * lex_link(mu, cmmv[0], cmmv[1], cmmv[2], cmmv[3], Lx, Ly, Lz, V));
                            Mat3 U_nu_xmm = m3_load(U + 18 * lex_link(nu, cmm[0], cmm[1], cmm[2], cmm[3], Lx, Ly, Lz, V));
                            Mat3 P2 = m3_mul(m3_mul_dag(m3_mul_dag(U0[nu], U_mu_xmmv), U_nu_xmm), U_mu_xmm);

                            Mat3 U_nu_xmmn = m3_load(U + 18 * lex_link(nu, cmmn[0], cmmn[1], cmmn[2], cmmn[3], Lx, Ly, Lz, V));
                            Mat3 U_mu_xmmn = m3_load(U + 18 * lex_link(mu, cmmn[0], cmmn[1], cmmn[2], cmmn[3], Lx, Ly, Lz, V));
                            Mat3 U_nu_xmn = m3_load(U + 18 * lex_link(nu, cmn[0], cmn[1], cmn[2], cmn[3], Lx, Ly, Lz, V));
                            Mat3 P3 = m3_mul(m3_mul(m3_dag_mul(U_mu_xmm, m3_dag(U_nu_xmmn)), U_mu_xmmn), U_nu_xmn);

                            Mat3 U_mu_xmn = m3_load(U + 18 * lex_link(mu, cmn[0], cmn[1], cmn[2], cmn[3], Lx, Ly, Lz, V));
                            Mat3 U_nu_xm_mn = m3_load(U + 18 * lex_link(nu, cm_mn[0], cm_mn[1], cm_mn[2], cm_mn[3], Lx, Ly, Lz, V));
                            Mat3 P4 = m3_mul_dag(m3_mul(m3_dag_mul(U_nu_xmn, U_mu_xmn), U_nu_xm_mn), U0[mu]);

                            Mat3 Qcl = m3_add(m3_add(P1, P2), m3_add(P3, P4));
                            F[pidx] = m3_scale(m3_ta(Qcl), 0.25);
                            Mat3 F2 = m3_mul(F[pidx], F[pidx]);
                            sum_Eclov += -creal(m3_tr(F2));
                            pidx++;
                        }
                    }

                    double t0 = creal(m3_tr(m3_mul(F[0], F[5])));
                    double t1 = creal(m3_tr(m3_mul(F[1], F[4])));
                    double t2 = creal(m3_tr(m3_mul(F[2], F[3])));
                    sum_Q += -(t0 - t1 + t2) / (4.0 * M_PI * M_PI);
                }
            }
        }
    }

    double plaq = sum_plaq / (double)V;
    out[0] = plaq;
    out[1] = 36.0 * (1.0 - plaq);
    out[2] = sum_Eclov / (double)V;
    out[3] = sum_Q;
}

/* ==================== WILSON FLOW (LUSCHER RK3) WITH PRE-ALLOCATED WORKSPACE ==================== */

static inline Mat3 compute_flow_staple_sum(const double *U, int mu, int x, int y, int z, int t,
                                           int Lx, int Ly, int Lz, int Lt, size_t V) {
    int L[4] = {Lx, Ly, Lz, Lt};
    int c[4] = {x, y, z, t};
    int cp[4] = {x, y, z, t};
    cp[mu] = (cp[mu] + 1) % L[mu];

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
    return st;
}

static void compute_wilson_Z(const double *U, double *Z_out, int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                    for (int mu = 0; mu < 4; mu++) {
                        size_t idx = (size_t)mu * V + s;
                        Mat3 u = m3_load(U + 18 * idx);
                        Mat3 st = compute_flow_staple_sum(U, mu, x, y, z, t, Lx, Ly, Lz, Lt, V);
                        Mat3 Z = m3_scale(m3_ta(m3_mul(u, st)), -1.0);
                        m3_store(Z_out + 18 * idx, Z);
                    }
                }
            }
        }
    }
}

/*
 * Run full Wilson flow trajectory on U_lex (in-place) for n_steps of size eps,
 * measuring (t, plaq, E_plaq, E_clov, Q_clov) at step 0 and every measure_every steps.
 * Returns number of measurement rows written to out_rows [n_meas * 5].
 * Pass persistent work buffer of size 3 * 4 * V * 18 doubles (or NULL to allocate internally).
 */
int wilson_flow_trajectory(double *U_lex, double *work_3U,
                           int Lx, int Ly, int Lz, int Lt,
                           int n_steps, double eps, int measure_every,
                           double *out_rows) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t n = 4 * V;
    int own_work = 0;
    if (!work_3U) {
        work_3U = (double *)malloc(3 * n * 18 * sizeof(double));
        if (!work_3U) return -1;
        own_work = 1;
    }
    double *Z0 = work_3U;
    double *Z1 = work_3U + n * 18;
    double *Z2 = work_3U + 2 * n * 18;

    int row = 0;
    double obs[4];
    compute_flow_obs(U_lex, Lx, Ly, Lz, Lt, obs);
    out_rows[5 * row + 0] = 0.0;
    out_rows[5 * row + 1] = obs[0];
    out_rows[5 * row + 2] = obs[1];
    out_rows[5 * row + 3] = obs[2];
    out_rows[5 * row + 4] = obs[3];
    row++;

    for (int step = 1; step <= n_steps; step++) {
        /* Stage 1 */
        compute_wilson_Z(U_lex, Z0, Lx, Ly, Lz, Lt);
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < n; idx++) {
            Mat3 u = m3_load(U_lex + 18 * idx);
            Mat3 z0 = m3_load(Z0 + 18 * idx);
            Mat3 Q = m3_scale(z0, -I * 0.25 * eps);
            m3_store(U_lex + 18 * idx, m3_mul(m3_exp_iQ(Q), u));
        }
        /* Stage 2 */
        compute_wilson_Z(U_lex, Z1, Lx, Ly, Lz, Lt);
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < n; idx++) {
            Mat3 u = m3_load(U_lex + 18 * idx);
            Mat3 z0 = m3_load(Z0 + 18 * idx);
            Mat3 z1 = m3_load(Z1 + 18 * idx);
            Mat3 comb = m3_sub(m3_scale(z1, (8.0 / 9.0) * eps), m3_scale(z0, (17.0 / 36.0) * eps));
            Mat3 Q = m3_scale(comb, -I);
            m3_store(U_lex + 18 * idx, m3_mul(m3_exp_iQ(Q), u));
        }
        /* Stage 3 */
        compute_wilson_Z(U_lex, Z2, Lx, Ly, Lz, Lt);
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < n; idx++) {
            Mat3 u = m3_load(U_lex + 18 * idx);
            Mat3 z0 = m3_load(Z0 + 18 * idx);
            Mat3 z1 = m3_load(Z1 + 18 * idx);
            Mat3 z2 = m3_load(Z2 + 18 * idx);
            Mat3 comb = m3_add(
                m3_sub(m3_scale(z2, 0.75 * eps), m3_scale(z1, (8.0 / 9.0) * eps)),
                m3_scale(z0, (17.0 / 36.0) * eps)
            );
            Mat3 Q = m3_scale(comb, -I);
            m3_store(U_lex + 18 * idx, m3_project_su3(m3_mul(m3_exp_iQ(Q), u)));
        }

        if (measure_every > 0 && (step % measure_every == 0 || step == n_steps)) {
            compute_flow_obs(U_lex, Lx, Ly, Lz, Lt, obs);
            out_rows[5 * row + 0] = step * eps;
            out_rows[5 * row + 1] = obs[0];
            out_rows[5 * row + 2] = obs[1];
            out_rows[5 * row + 3] = obs[2];
            out_rows[5 * row + 4] = obs[3];
            row++;
        }
    }

    if (own_work) free(work_3U);
    return row;
}

/* ==================== 3D SPATIAL APE SMEARING ==================== */

/*
 * Perform n_sweeps of 3D spatial APE smearing on U_lex in-place:
 *   U_i'(x) = PolarSU3( (1 - alpha) * U_i(x) + (alpha / 4) * sum_{j!=i, j in 0..2} (S_fwd + S_bwd) )
 * Temporal links U_3(x) are strictly NEVER modified.
 * Returns average spatial plaquette after smearing.
 */
double spatial_ape_smear(double *U_lex, int Lx, int Ly, int Lz, int Lt, int n_sweeps, double alpha) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};
    double *U_tmp = (double *)malloc(3 * V * 18 * sizeof(double));
    if (!U_tmp) return -1.0;

    const double w0 = 1.0 - alpha;
    const double ws = alpha / 4.0;

    for (int sw = 0; sw < n_sweeps; sw++) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < Lt; t++) {
            for (int z = 0; z < Lz; z++) {
                for (int y = 0; y < Ly; y++) {
                    for (int x = 0; x < Lx; x++) {
                        int c[4] = {x, y, z, t};
                        size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                        for (int i = 0; i < 3; i++) {
                            int ci[4] = {c[0], c[1], c[2], c[3]};
                            ci[i] = (ci[i] + 1) % L[i];
                            Mat3 ui = m3_load(U_lex + 18 * ((size_t)i * V + s));
                            Mat3 st = m3_zero();
                            for (int j = 0; j < 3; j++) {
                                if (j == i) continue;
                                /* Forward staple x -> x+j -> x+j+i -> x+i */
                                int cj[4] = {c[0], c[1], c[2], c[3]};
                                cj[j] = (cj[j] + 1) % L[j];
                                Mat3 a1 = m3_load(U_lex + 18 * lex_link(j, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
                                Mat3 a2 = m3_load(U_lex + 18 * lex_link(i, cj[0], cj[1], cj[2], cj[3], Lx, Ly, Lz, V));
                                Mat3 a3 = m3_load(U_lex + 18 * lex_link(j, ci[0], ci[1], ci[2], ci[3], Lx, Ly, Lz, V));
                                st = m3_add(st, m3_mul_dag(m3_mul(a1, a2), a3));

                                /* Backward staple x -> x-j -> x-j+i -> x+i */
                                int cmj[4] = {c[0], c[1], c[2], c[3]};
                                cmj[j] = (cmj[j] + L[j] - 1) % L[j];
                                int cimj[4] = {ci[0], ci[1], ci[2], ci[3]};
                                cimj[j] = (cimj[j] + L[j] - 1) % L[j];
                                Mat3 b1 = m3_load(U_lex + 18 * lex_link(j, cmj[0], cmj[1], cmj[2], cmj[3], Lx, Ly, Lz, V));
                                Mat3 b2 = m3_load(U_lex + 18 * lex_link(i, cmj[0], cmj[1], cmj[2], cmj[3], Lx, Ly, Lz, V));
                                Mat3 b3 = m3_load(U_lex + 18 * lex_link(j, cimj[0], cimj[1], cimj[2], cimj[3], Lx, Ly, Lz, V));
                                st = m3_add(st, m3_mul(m3_dag_mul(b1, b2), b3));
                            }
                            Mat3 comb = m3_add(m3_scale(ui, w0), m3_scale(st, ws));
                            m3_store(U_tmp + 18 * ((size_t)i * V + s), m3_polar_su3(comb));
                        }
                    }
                }
            }
        }
        memcpy(U_lex, U_tmp, 3 * V * 18 * sizeof(double));
    }
    free(U_tmp);

    /* Compute spatial plaquette to verify smearing */
    double sum_splaq = 0.0;
    #pragma omp parallel for collapse(2) reduction(+: sum_splaq) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    int c[4] = {x, y, z, t};
                    for (int i = 0; i < 3; i++) {
                        int ci[4] = {c[0], c[1], c[2], c[3]};
                        ci[i] = (ci[i] + 1) % L[i];
                        Mat3 u_i = m3_load(U_lex + 18 * lex_link(i, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
                        for (int j = i + 1; j < 3; j++) {
                            int cj[4] = {c[0], c[1], c[2], c[3]};
                            cj[j] = (cj[j] + 1) % L[j];
                            Mat3 u_j = m3_load(U_lex + 18 * lex_link(j, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
                            Mat3 u_j_xi = m3_load(U_lex + 18 * lex_link(j, ci[0], ci[1], ci[2], ci[3], Lx, Ly, Lz, V));
                            Mat3 u_i_xj = m3_load(U_lex + 18 * lex_link(i, cj[0], cj[1], cj[2], cj[3], Lx, Ly, Lz, V));
                            Mat3 P = m3_mul_dag(m3_mul_dag(m3_mul(u_i, u_j_xi), u_i_xj), u_j);
                            sum_splaq += creal(m3_tr(P)) / 9.0;
                        }
                    }
                }
            }
        }
    }
    return sum_splaq / (double)V;
}

/* ==================== STATIC QUARK-ANTIQUARK WILSON LOOPS W(r, T) ==================== */

/* Build minimal-length Bresenham staircase step sequence from (0,0,0) to (dx, dy, dz) */
static int build_staircase_steps(int dx, int dy, int dz, int *dirs, int *signs) {
    int ad[3] = {abs(dx), abs(dy), abs(dz)};
    int sg[3] = {dx >= 0 ? 1 : -1, dy >= 0 ? 1 : -1, dz >= 0 ? 1 : -1};
    int cur[3] = {0, 0, 0};
    int total = ad[0] + ad[1] + ad[2];
    for (int k = 0; k < total; k++) {
        /* Choose axis m with cur[m] < ad[m] minimizing squared deviation from straight line */
        int best_m = -1;
        double best_dist = 1e30;
        double r2 = (double)(ad[0]*ad[0] + ad[1]*ad[1] + ad[2]*ad[2]);
        for (int m = 0; m < 3; m++) {
            if (cur[m] >= ad[m]) continue;
            int nxt[3] = {cur[0], cur[1], cur[2]};
            nxt[m]++;
            double dot = nxt[0]*ad[0] + nxt[1]*ad[1] + nxt[2]*ad[2];
            double n2 = nxt[0]*nxt[0] + nxt[1]*nxt[1] + nxt[2]*nxt[2];
            double d2 = n2 - (dot * dot) / r2;
            if (d2 < best_dist - 1e-12) {
                best_dist = d2;
                best_m = m;
            }
        }
        dirs[k] = best_m;
        signs[k] = sg[best_m];
        cur[best_m]++;
    }
    return total;
}

/*
 * Compute static Wilson loops W(r_idx, T) for a list of n_vecs 3D spatial vectors
 * vecs[3*v + 0..2] = (dx, dy, dz) and temporal extents T = 1..maxT.
 * For each vector, averages the forward-ordered staircase path and reverse-ordered staircase path
 * (exact parity symmetry) and stores W_out[v * maxT + (T - 1)].
 * Note: U_lex should have spatially APE-smeared links in dirs 0..2 and UNTOUCHED temporal links in dir 3.
 */
int compute_static_wilson_loops(const double *U_lex, int Lx, int Ly, int Lz, int Lt,
                                int maxT, int n_vecs, const int *vecs, double *W_out) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};

    /* 1. Precompute temporal transporters T_lines[(T-1)*V + s] for T = 1..maxT */
    double *T_lines = (double *)malloc((size_t)maxT * V * 18 * sizeof(double));
    double *S_buf   = (double *)malloc(V * 18 * sizeof(double));
    if (!T_lines || !S_buf) {
        free(T_lines);
        free(S_buf);
        return -1;
    }

    memcpy(T_lines, U_lex + 3 * V * 18, V * 18 * sizeof(double));
    for (int T = 2; T <= maxT; T++) {
        double *prev = T_lines + (size_t)(T - 2) * V * 18;
        double *curr = T_lines + (size_t)(T - 1) * V * 18;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < Lt; t++) {
            for (int z = 0; z < Lz; z++) {
                int tn = (t + T - 1) % Lt;
                for (int y = 0; y < Ly; y++) {
                    for (int x = 0; x < Lx; x++) {
                        size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                        size_t sn = lex_site(x, y, z, tn, Lx, Ly, Lz);
                        Mat3 a = m3_load(prev + 18 * s);
                        Mat3 b = m3_load(U_lex + 18 * ((size_t)3 * V + sn));
                        m3_store(curr + 18 * s, m3_mul(a, b));
                    }
                }
            }
        }
    }

    /* 2. For each spatial displacement vector, build S(x, t; r) and contract with all T=1..maxT */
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

        /* Check if path is non-axis (more than 1 distinct axis) -> average forward + reversed step order */
        int multi_axis = 0;
        for (int k = 1; k < nsteps; k++) if (dirs[k] != dirs[0]) { multi_axis = 1; break; }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < Lt; t++) {
            for (int z = 0; z < Lz; z++) {
                for (int y = 0; y < Ly; y++) {
                    for (int x = 0; x < Lx; x++) {
                        size_t s0 = lex_site(x, y, z, t, Lx, Ly, Lz);
                        /* Forward order */
                        int c[4] = {x, y, z, t};
                        Mat3 P1 = m3_eye();
                        for (int k = 0; k < nsteps; k++) {
                            int d = dirs[k];
                            if (signs[k] > 0) {
                                Mat3 u = m3_load(U_lex + 18 * lex_link(d, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
                                P1 = m3_mul(P1, u);
                                c[d] = (c[d] + 1) % L[d];
                            } else {
                                c[d] = (c[d] + L[d] - 1) % L[d];
                                Mat3 u = m3_load(U_lex + 18 * lex_link(d, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
                                P1 = m3_mul_dag(P1, u);
                            }
                        }
                        if (multi_axis) {
                            /* Reverse step order for reflection symmetry */
                            int c2[4] = {x, y, z, t};
                            Mat3 P2 = m3_eye();
                            for (int k = nsteps - 1; k >= 0; k--) {
                                int d = dirs[k];
                                if (signs[k] > 0) {
                                    Mat3 u = m3_load(U_lex + 18 * lex_link(d, c2[0], c2[1], c2[2], c2[3], Lx, Ly, Lz, V));
                                    P2 = m3_mul(P2, u);
                                    c2[d] = (c2[d] + 1) % L[d];
                                } else {
                                    c2[d] = (c2[d] + L[d] - 1) % L[d];
                                    Mat3 u = m3_load(U_lex + 18 * lex_link(d, c2[0], c2[1], c2[2], c2[3], Lx, Ly, Lz, V));
                                    P2 = m3_mul_dag(P2, u);
                                }
                            }
                            P1 = m3_scale(m3_add(P1, P2), 0.5);
                        }
                        m3_store(S_buf + 18 * s0, P1);
                    }
                }
            }
        }

        int dxs = ((dx % Lx) + Lx) % Lx;
        int dys = ((dy % Ly) + Ly) % Ly;
        int dzs = ((dz % Lz) + Lz) % Lz;

        for (int T = 1; T <= maxT; T++) {
            const double *TL = T_lines + (size_t)(T - 1) * V * 18;
            double sum = 0.0;
            #pragma omp parallel for collapse(2) reduction(+: sum) schedule(static)
            for (int t = 0; t < Lt; t++) {
                for (int z = 0; z < Lz; z++) {
                    int tT = (t + T) % Lt;
                    int zR = (z + dzs) % Lz;
                    for (int y = 0; y < Ly; y++) {
                        int yR = (y + dys) % Ly;
                        for (int x = 0; x < Lx; x++) {
                            int xR = (x + dxs) % Lx;
                            size_t s_xt  = lex_site(x,  y,  z,  t,  Lx, Ly, Lz);
                            size_t s_xRt = lex_site(xR, yR, zR, t,  Lx, Ly, Lz);
                            size_t s_xtT = lex_site(x,  y,  z,  tT, Lx, Ly, Lz);
                            Mat3 S0 = m3_load(S_buf + 18 * s_xt);
                            Mat3 TR = m3_load(TL + 18 * s_xRt);
                            Mat3 ST = m3_load(S_buf + 18 * s_xtT);
                            Mat3 T0 = m3_load(TL + 18 * s_xt);
                            /* Re Tr( (S0 * TR) * (T0 * ST)^dag ) */
                            Mat3 A = m3_mul(S0, TR);
                            Mat3 B = m3_mul(T0, ST);
                            sum += m3_re_tr_mul_dag(A, B) / 3.0;
                        }
                    }
                }
            }
            W_out[v * maxT + (T - 1)] = sum / (double)V;
        }
    }

    free(S_buf);
    free(T_lines);
    return 0;
}
