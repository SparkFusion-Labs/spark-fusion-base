/*
 * gauge_core.c — High-performance C11 + OpenMP CPU library for 4D SU(3) gauge field
 * analysis, exact Lie algebra / gauge fixing transforms, Wilson flow, and physics validation.
 *
 * Strictly CPU-only (zero GPU usage) so production HMC on NVIDIA GB10 is untouched.
 * Layout:
 *   - QDP file format: [dir=0..3][parity=0..1][cb=0..V/2-1][18 doubles]
 *   - Lexicographic format: [dir=0..3][t=0..Lt-1][z=0..Lz-1][y=0..Ly-1][x=0..Lx-1][18 doubles]
 *     where 18 doubles = row-major 3x3 complex128 (re, im).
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

static inline c128 m3_det(Mat3 a) {
    return a.e[0][0] * (a.e[1][1] * a.e[2][2] - a.e[1][2] * a.e[2][1])
         - a.e[0][1] * (a.e[1][0] * a.e[2][2] - a.e[1][2] * a.e[2][0])
         + a.e[0][2] * (a.e[1][0] * a.e[2][1] - a.e[1][1] * a.e[2][0]);
}

/* Re-unitarize / project onto SU(3) via Gram-Schmidt (row 0, row 1, cross product) */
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

/* Optimal Frobenius (polar) projection onto SU(3): argmin_{U in SU(3)} ||U - M||_F */
static inline Mat3 m3_polar_su3(Mat3 M) {
    /* First compute U = M (M^dag M)^{-1/2} via Newton-Schulz iterations, then fix det phase */
    Mat3 X = M;
    /* Scale so singular values are O(1) */
    double f2 = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            f2 += creal(X.e[i][j] * conj(X.e[i][j]));
    if (f2 < 1e-30) return m3_eye();
    double sc = sqrt(3.0 / f2);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            X.e[i][j] *= sc;

    for (int it = 0; it < 12; it++) {
        Mat3 XdX = m3_dag_mul(X, X);
        /* 0.5 * X * (3I - X^dag X) */
        Mat3 T;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                T.e[i][j] = (i == j ? 3.0 : 0.0) - XdX.e[i][j];
        X = m3_scale(m3_mul(X, T), 0.5);
    }
    /* Remove global U(1) phase to get det = 1 */
    c128 d = m3_det(X);
    double ang = atan2(cimag(d), creal(d)) / 3.0;
    c128 ph = cos(-ang) + I * sin(-ang);
    X = m3_scale(X, ph);
    return m3_project_su3(X);
}

/* Traceless anti-Hermitian projection: TA(M) = 0.5*(M - M^dag) - (1/6)*Tr(M - M^dag)*I */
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

/*
 * Exact exp(i * Q) where Q is 3x3 Hermitian traceless, using Morningstar-Peardon
 * Cayley-Hamilton formula (hep-lat/0311018).
 */
static inline Mat3 m3_exp_iQ(Mat3 Q) {
    Mat3 Q2 = m3_mul(Q, Q);
    double c0 = creal(m3_tr(m3_mul(Q, Q2))) / 3.0; /* det(Q) */
    double c1 = 0.5 * creal(m3_tr(Q2));            /* 0.5 * Tr(Q^2) */

    if (c1 < 1e-24) {
        /* Small-norm Taylor series: I + i Q - 0.5 Q^2 */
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

/*
 * Exact su(3) Gell-Mann basis: Q = sum_{a=0}^7 c[a] * (lambda_a / 2)
 * Normalization: Tr(T_a T_b) = 0.5 * delta_ab, so c[a] = 2 * Re Tr(Q * T_a) = Re Tr(Q * lambda_a).
 */
static inline Mat3 gell_mann_to_Q(const double c[8]) {
    const double inv_s3 = 1.0 / sqrt(3.0);
    Mat3 Q;
    Q.e[0][0] = 0.5 * (c[2] + c[7] * inv_s3);
    Q.e[1][1] = 0.5 * (-c[2] + c[7] * inv_s3);
    Q.e[2][2] = -c[7] * inv_s3;

    Q.e[0][1] = 0.5 * (c[0] - I * c[1]);
    Q.e[1][0] = 0.5 * (c[0] + I * c[1]);

    Q.e[0][2] = 0.5 * (c[3] - I * c[4]);
    Q.e[2][0] = 0.5 * (c[3] + I * c[4]);

    Q.e[1][2] = 0.5 * (c[5] - I * c[6]);
    Q.e[2][1] = 0.5 * (c[5] + I * c[6]);
    return Q;
}

static inline void Q_to_gell_mann(Mat3 Q, double c[8]) {
    const double s3 = sqrt(3.0);
    c[0] = 2.0 * creal(Q.e[0][1]);
    c[1] = -2.0 * cimag(Q.e[0][1]);
    c[2] = creal(Q.e[0][0] - Q.e[1][1]);
    c[3] = 2.0 * creal(Q.e[0][2]);
    c[4] = -2.0 * cimag(Q.e[0][2]);
    c[5] = 2.0 * creal(Q.e[1][2]);
    c[6] = -2.0 * cimag(Q.e[1][2]);
    c[7] = s3 * creal(Q.e[0][0] + Q.e[1][1]);
}

/*
 * Exact principal matrix logarithm for U in SU(3): find Hermitian traceless Q such that U = exp(i Q),
 * with eigenvalues phi_k in (-pi, pi] and phi_0 + phi_1 + phi_2 = 0 (or +/- 2pi wrapped minimally).
 * Uses exact unitary eigendecomposition via Jacobi / Schur on Hermitian part + refinement!
 */
static inline Mat3 m3_log_su3_Q(Mat3 U) {
    /*
     * Fast, ultra-accurate method:
     * 1) For U close to I (||U - I||_F < 0.7), use exact inverse scaling & squaring / Padé or Newton!
     * 2) For general U in SU(3), compute eigenvalues exp(i phi_k) analytically from Tr(U):
     *    Characteristic polynomial of U in SU(3) is:
     *      p(lam) = lam^3 - t * lam^2 + conj(t) * lam - 1 = 0, where t = Tr(U)!
     *    Wait: since |lam_k| = 1, we can find eigenvectors via simultaneous diagonalization of
     *    the commuting Hermitian matrices H1 = (U + U^dag)/2 and H2 = (U - U^dag)/(2i)!
     *    Even simpler & 100% immune to degeneracy:
     *    Use 3x3 Hermitian Jacobi on H_comb = H1 + alpha * H2 (random-like irrational alpha = 0.37128391)
     *    which shares the EXACT SAME orthonormal eigenvectors as U (because [H1, H2] = 0 for unitary U)!
     *    Then V^dag U V = diag(e^{i phi_0}, e^{i phi_1}, e^{i phi_2})!
     *    Then Q = V diag(phi_0, phi_1, phi_2) V^dag, with exact sum(phi) = 0 mod 2pi!
     */
    const double alpha = 0.3712839147291;
    Mat3 H;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            c128 h1 = 0.5 * (U.e[i][j] + conj(U.e[j][i]));
            c128 h2 = -0.5 * I * (U.e[i][j] - conj(U.e[j][i]));
            H.e[i][j] = h1 + alpha * h2;
        }
    }
    /* Make strictly Hermitian */
    for (int i = 0; i < 3; i++) {
        H.e[i][i] = creal(H.e[i][i]);
        for (int j = i + 1; j < 3; j++) {
            c128 avg = 0.5 * (H.e[i][j] + conj(H.e[j][i]));
            H.e[i][j] = avg;
            H.e[j][i] = conj(avg);
        }
    }

    /* 3x3 complex Hermitian Jacobi eigensolver -> V^dag H V = diag */
    Mat3 V = m3_eye();
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 15; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 3; p++) {
            int i = pairs[p][0], j = pairs[p][1];
            c128 hij = H.e[i][j];
            double mag = cabs(hij);
            off += mag;
            if (mag < 1e-16) continue;
            c128 phase = hij / mag; /* |phase| = 1, conj(phase)*hij = mag (real > 0) */
            double hii = creal(H.e[i][i]);
            double hjj = creal(H.e[j][j]);
            double tau = (hjj - hii) / (2.0 * mag);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            /*
             * Givens matrix G acting on (i,j):
             *   G_ii = c, G_ij = s * phase
             *   G_ji = -s * conj(phase), G_jj = c
             * Update H <- G^dag H G and V <- V G
             */
            c128 sp = s * phase;
            c128 spc = s * conj(phase);
            /* Left multiply H <- G^dag H (rows i, j) */
            for (int k = 0; k < 3; k++) {
                c128 hi = H.e[i][k], hj = H.e[j][k];
                H.e[i][k] = c * hi - sp * hj;
                H.e[j][k] = spc * hi + c * hj;
            }
            /* Right multiply H <- H G (cols i, j) */
            for (int k = 0; k < 3; k++) {
                c128 hi = H.e[k][i], hj = H.e[k][j];
                H.e[k][i] = c * hi - spc * hj;
                H.e[k][j] = sp * hi + c * hj;
            }
            H.e[i][j] = 0.0;
            H.e[j][i] = 0.0;
            /* Right multiply V <- V G */
            for (int k = 0; k < 3; k++) {
                c128 vi = V.e[k][i], vj = V.e[k][j];
                V.e[k][i] = c * vi - spc * vj;
                V.e[k][j] = sp * vi + c * vj;
            }
        }
        if (off < 1e-15) break;
    }

    /* Compute D = V^dag U V; in case of near-degenerate eigenvalues in H_comb, do 2 sweeps on D^dag + D */
    Mat3 D = m3_mul(m3_dag(V), m3_mul(U, V));
    double phi[3];
    for (int k = 0; k < 3; k++) {
        phi[k] = atan2(cimag(D.e[k][k]), creal(D.e[k][k]));
    }
    /* Ensure sum(phi) == 0 (for SU(3), sum is 0 or +/- 2pi). Shift the largest-|phi| eigenvalue by -/+ 2pi if needed */
    double s = phi[0] + phi[1] + phi[2];
    if (s > M_PI) {
        int idx = 0;
        if (phi[1] > phi[idx]) idx = 1;
        if (phi[2] > phi[idx]) idx = 2;
        phi[idx] -= 2.0 * M_PI;
    } else if (s < -M_PI) {
        int idx = 0;
        if (phi[1] < phi[idx]) idx = 1;
        if (phi[2] < phi[idx]) idx = 2;
        phi[idx] += 2.0 * M_PI;
    }
    /* Reconstruct Q = V diag(phi) V^dag */
    Mat3 Q = m3_zero();
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            Q.e[i][j] = V.e[i][0] * phi[0] * conj(V.e[j][0])
                      + V.e[i][1] * phi[1] * conj(V.e[j][1])
                      + V.e[i][2] * phi[2] * conj(V.e[j][2]);
        }
    }
    /* Enforce exact Hermiticity and tracelessness */
    double tr = creal(Q.e[0][0] + Q.e[1][1] + Q.e[2][2]) / 3.0;
    for (int i = 0; i < 3; i++) {
        Q.e[i][i] = creal(Q.e[i][i]) - tr;
        for (int j = i + 1; j < 3; j++) {
            c128 avg = 0.5 * (Q.e[i][j] + conj(Q.e[j][i]));
            Q.e[i][j] = avg;
            Q.e[j][i] = conj(avg);
        }
    }
    /* 1-step Baker-Campbell-Hausdorff Newton polish: U_err = exp(-i Q) U => Q <- Q - i log_1(U_err) */
    for (int polish = 0; polish < 2; polish++) {
        Mat3 E = m3_exp_iQ(Q);
        Mat3 R = m3_dag_mul(E, U); /* should be close to I */
        double err = 0.0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                err += creal((R.e[i][j] - (i==j?1.0:0.0)) * conj(R.e[i][j] - (i==j?1.0:0.0)));
        if (err < 1e-28) break;
        /* Only polish if already very close (so we don't jump branches) */
        if (err < 1e-4) {
            Mat3 dA = m3_ta(R); /* ~ i dQ */
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    Q.e[i][j] += -I * dA.e[i][j];
        } else {
            break;
        }
    }
    return Q;
}

/* Index helpers for lexicographic layout [dir][t][z][y][x][18] */
static inline size_t lex_site(int x, int y, int z, int t, int Lx, int Ly, int Lz) {
    return (size_t)x + (size_t)Lx * ((size_t)y + (size_t)Ly * ((size_t)z + (size_t)Lz * (size_t)t));
}

static inline size_t lex_link(int mu, int x, int y, int z, int t, int Lx, int Ly, int Lz, size_t V) {
    return (size_t)mu * V + lex_site(x, y, z, t, Lx, Ly, Lz);
}

static inline size_t qdp_link(int mu, int x, int y, int z, int t, int Lx, int Ly, int Lz, size_t V, size_t Vh) {
    size_t lex = lex_site(x, y, z, t, Lx, Ly, Lz);
    size_t parity = (size_t)((x + y + z + t) & 1);
    size_t cb = lex >> 1;
    return (size_t)mu * V + parity * Vh + cb;
}

/* ==================== EXPORTED API ==================== */

void set_num_threads(int n) {
    if (n > 0) omp_set_num_threads(n);
}

/* Load QDP binary file into lexicographic double buffer [4 * V * 18] */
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

/* Convert SU(3) lex field [4, V, 18] -> Lie algebra Gell-Mann field [4, 8, V] (contiguous per mu, a for 4D ZFP/FFT!) */
void su3_to_algebra(const double *U_lex, double *A_out, int Lx, int Ly, int Lz, int Lt, double *max_roundtrip_err) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    double max_err = 0.0;
    #pragma omp parallel for reduction(max: max_err) schedule(static)
    for (size_t idx = 0; idx < 4 * V; idx++) {
        int mu = (int)(idx / V);
        size_t s = idx % V;
        Mat3 U = m3_load(U_lex + 18 * idx);
        Mat3 Q = m3_log_su3_Q(U);
        double c[8];
        Q_to_gell_mann(Q, c);
        for (int a = 0; a < 8; a++) {
            A_out[((size_t)mu * 8 + a) * V + s] = c[a];
        }
        if (max_roundtrip_err) {
            Mat3 U2 = m3_exp_iQ(gell_mann_to_Q(c));
            double e2 = 0.0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    e2 += creal((U.e[i][j] - U2.e[i][j]) * conj(U.e[i][j] - U2.e[i][j]));
            double e = sqrt(e2);
            if (e > max_err) max_err = e;
        }
    }
    if (max_roundtrip_err) *max_roundtrip_err = max_err;
}

/* Convert Lie algebra Gell-Mann field [4, 8, V] -> SU(3) lex field [4, V, 18] */
void algebra_to_su3(const double *A_in, double *U_lex, int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < 4 * V; idx++) {
        int mu = (int)(idx / V);
        size_t s = idx % V;
        double c[8];
        for (int a = 0; a < 8; a++) {
            c[a] = A_in[((size_t)mu * 8 + a) * V + s];
        }
        Mat3 U = m3_exp_iQ(gell_mann_to_Q(c));
        m3_store(U_lex + 18 * idx, U);
    }
}

/* Re-project every link in lex buffer onto SU(3) (mode=0: Gram-Schmidt, mode=1: optimal Frobenius polar) */
void project_su3_field(double *U_lex, int Lx, int Ly, int Lz, int Lt, int mode) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < 4 * V; idx++) {
        Mat3 M = m3_load(U_lex + 18 * idx);
        Mat3 U = (mode == 1) ? m3_polar_su3(M) : m3_project_su3(M);
        m3_store(U_lex + 18 * idx, U);
    }
}

/* Apply local gauge transformation: U'_mu(x) = g(x) U_mu(x) g^dag(x + mu) */
void apply_gauge_transform(const double *U_in, const double *G_site, double *U_out, int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};
    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    int c[4] = {x, y, z, t};
                    size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                    Mat3 gx = m3_load(G_site + 18 * s);
                    for (int mu = 0; mu < 4; mu++) {
                        int cp[4] = {c[0], c[1], c[2], c[3]};
                        cp[mu] = (cp[mu] + 1) % L[mu];
                        size_t sp = lex_site(cp[0], cp[1], cp[2], cp[3], Lx, Ly, Lz);
                        Mat3 gxp = m3_load(G_site + 18 * sp);
                        Mat3 U = m3_load(U_in + 18 * ((size_t)mu * V + s));
                        Mat3 Up = m3_mul_dag(m3_mul(gx, U), gxp);
                        m3_store(U_out + 18 * ((size_t)mu * V + s), Up);
                    }
                }
            }
        }
    }
}

/*
 * Exact Maximal-Tree Gauge Fixing (comb spanning tree):
 * Sets to I:
 *   - all t-links with t < Lt-1
 *   - all z-links on t=0 with z < Lz-1
 *   - all y-links on t=0, z=0 with y < Ly-1
 *   - all x-links on t=0, z=0, y=0 with x < Lx-1
 * Total links set to I = V - 1 (exact maximal spanning tree!).
 */
void fix_maximal_tree_gauge(const double *U_in, double *U_out, int Lx, int Ly, int Lz, int Lt) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    double *G = (double *)malloc(V * 18 * sizeof(double));
    /* Start at origin (0,0,0,0): g(0) = I */
    Mat3 eye = m3_eye();
    m3_store(G + 18 * lex_site(0, 0, 0, 0, Lx, Ly, Lz), eye);

    /* Walk x along y=0,z=0,t=0: g(x+1) = g(x) U_x(x) so g(x) U_x(x) g^dag(x+1) = I */
    for (int x = 0; x < Lx - 1; x++) {
        size_t s = lex_site(x, 0, 0, 0, Lx, Ly, Lz);
        size_t sp = lex_site(x + 1, 0, 0, 0, Lx, Ly, Lz);
        Mat3 gx = m3_load(G + 18 * s);
        Mat3 Ux = m3_load(U_in + 18 * ((size_t)0 * V + s));
        m3_store(G + 18 * sp, m3_project_su3(m3_mul(gx, Ux)));
    }
    /* Walk y along z=0,t=0 for every x */
    for (int x = 0; x < Lx; x++) {
        for (int y = 0; y < Ly - 1; y++) {
            size_t s = lex_site(x, y, 0, 0, Lx, Ly, Lz);
            size_t sp = lex_site(x, y + 1, 0, 0, Lx, Ly, Lz);
            Mat3 gx = m3_load(G + 18 * s);
            Mat3 Uy = m3_load(U_in + 18 * ((size_t)1 * V + s));
            m3_store(G + 18 * sp, m3_project_su3(m3_mul(gx, Uy)));
        }
    }
    /* Walk z along t=0 for every (x,y) */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < Ly; y++) {
        for (int x = 0; x < Lx; x++) {
            for (int z = 0; z < Lz - 1; z++) {
                size_t s = lex_site(x, y, z, 0, Lx, Ly, Lz);
                size_t sp = lex_site(x, y, z + 1, 0, Lx, Ly, Lz);
                Mat3 gx = m3_load(G + 18 * s);
                Mat3 Uz = m3_load(U_in + 18 * ((size_t)2 * V + s));
                m3_store(G + 18 * sp, m3_project_su3(m3_mul(gx, Uz)));
            }
        }
    }
    /* Walk t for every (x,y,z) */
    #pragma omp parallel for collapse(3) schedule(static)
    for (int z = 0; z < Lz; z++) {
        for (int y = 0; y < Ly; y++) {
            for (int x = 0; x < Lx; x++) {
                for (int t = 0; t < Lt - 1; t++) {
                    size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                    size_t sp = lex_site(x, y, z, t + 1, Lx, Ly, Lz);
                    Mat3 gx = m3_load(G + 18 * s);
                    Mat3 Ut = m3_load(U_in + 18 * ((size_t)3 * V + s));
                    m3_store(G + 18 * sp, m3_project_su3(m3_mul(gx, Ut)));
                }
            }
        }
    }
    apply_gauge_transform(U_in, G, U_out, Lx, Ly, Lz, Lt);
    free(G);
}

/*
 * Landau Gauge Fixing via checkerboard Cabibbo-Marinari SU(2) over-relaxation:
 * Maximizes F[U] = (1/(12*V)) sum_{x,mu} Re Tr U_mu(x).
 * Returns final theta = (1/(3*V)) sum_x ||Delta(x)||_F^2 where Delta(x) = sum_mu TA(U_mu(x) - U_mu(x-mu)).
 */
void fix_landau_gauge(const double *U_in, double *U_out, int Lx, int Ly, int Lz, int Lt,
                      int max_sweeps, double omega, double tol_theta,
                      double *out_F, double *out_theta, int *out_sweeps) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};
    memcpy(U_out, U_in, 4 * V * 18 * sizeof(double));

    /* Maintain g(x) explicitly, or update U_out directly in checkerboard order!
       Updating U_out directly in checkerboard order is exact because when updating site x of parity p,
       only links U_mu(x) and U_mu(x-mu) touch x, and NO two sites of the same parity share a link! */
    const int sub_i[3] = {0, 0, 1};
    const int sub_j[3] = {1, 2, 2};

    double theta = 1e9, Fval = 0.0;
    int sweep = 0;
    for (sweep = 1; sweep <= max_sweeps; sweep++) {
        for (int parity = 0; parity < 2; parity++) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (int t = 0; t < Lt; t++) {
                for (int z = 0; z < Lz; z++) {
                    for (int y = 0; y < Ly; y++) {
                        int xstart = (y + z + t + parity) & 1;
                        for (int x = xstart; x < Lx; x += 2) {
                            int c[4] = {x, y, z, t};
                            size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);

                            /* Build local sum W = sum_mu [ U_mu(x) + U_mu^dag(x - mu) ]
                               Under g(x): U_mu(x) -> g U_mu(x), U_mu(x-mu) -> U_mu(x-mu) g^dag
                               So Re Tr(g W) is maximized! */
                            Mat3 W = m3_zero();
                            Mat3 Uf[4], Ub[4];
                            size_t s_back[4];
                            for (int mu = 0; mu < 4; mu++) {
                                Uf[mu] = m3_load(U_out + 18 * ((size_t)mu * V + s));
                                int cm[4] = {c[0], c[1], c[2], c[3]};
                                cm[mu] = (cm[mu] + L[mu] - 1) % L[mu];
                                s_back[mu] = lex_site(cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz);
                                Ub[mu] = m3_load(U_out + 18 * ((size_t)mu * V + s_back[mu]));
                                W = m3_add(W, Uf[mu]);
                                W = m3_add(W, m3_dag(Ub[mu]));
                            }

                            /* Build local g in SU(3) via 3 SU(2) over-relaxed steps */
                            Mat3 g = m3_eye();
                            for (int sub = 0; sub < 3; sub++) {
                                int p = sub_i[sub], q = sub_j[sub];
                                /* Extract 2x2 block of current W */
                                double a0 = creal(W.e[p][p]) + creal(W.e[q][q]);
                                double a1 = cimag(W.e[p][q]) + cimag(W.e[q][p]);
                                double a2 = creal(W.e[p][q]) - creal(W.e[q][p]);
                                double a3 = cimag(W.e[p][p]) - cimag(W.e[q][q]);
                                double norm = sqrt(a0*a0 + a1*a1 + a2*a2 + a3*a3);
                                if (norm < 1e-15) continue;
                                /* Optimal r = (a0, -a1, -a2, -a3)/norm maximizes Re Tr(r * W_2x2) */
                                double r0 = a0 / norm;
                                double r1 = -a1 / norm;
                                double r2 = -a2 / norm;
                                double r3 = -a3 / norm;
                                /* Over-relaxation: r^omega using exact angle multiplication on SU(2) */
                                double s_norm = sqrt(r1*r1 + r2*r2 + r3*r3);
                                if (s_norm > 1e-15 && omega != 1.0) {
                                    double ang = atan2(s_norm, r0);
                                    double ang_w = omega * ang;
                                    r0 = cos(ang_w);
                                    double fac = sin(ang_w) / s_norm;
                                    r1 *= fac; r2 *= fac; r3 *= fac;
                                }
                                c128 Rpp = r0 + I * r3;
                                c128 Rpq = r2 + I * r1;
                                c128 Rqp = -r2 + I * r1;
                                c128 Rqq = r0 - I * r3;
                                /* Left-multiply W and g by R */
                                for (int col = 0; col < 3; col++) {
                                    c128 wp = W.e[p][col], wq = W.e[q][col];
                                    W.e[p][col] = Rpp * wp + Rpq * wq;
                                    W.e[q][col] = Rqp * wp + Rqq * wq;

                                    c128 gp = g.e[p][col], gq = g.e[q][col];
                                    g.e[p][col] = Rpp * gp + Rpq * gq;
                                    g.e[q][col] = Rqp * gp + Rqq * gq;
                                }
                            }
                            if ((sweep & 31) == 0) g = m3_project_su3(g);
                            for (int mu = 0; mu < 4; mu++) {
                                Mat3 new_f = m3_mul(g, Uf[mu]);
                                Mat3 new_b = m3_mul_dag(Ub[mu], g);
                                if ((sweep & 63) == 0) {
                                    new_f = m3_project_su3(new_f);
                                    new_b = m3_project_su3(new_b);
                                }
                                m3_store(U_out + 18 * ((size_t)mu * V + s), new_f);
                                m3_store(U_out + 18 * ((size_t)mu * V + s_back[mu]), new_b);
                            }
                        }
                    }
                }
            }
        }

        if (sweep % 20 == 0 || sweep == max_sweeps) {
            double sum_F = 0.0, sum_th = 0.0;
            #pragma omp parallel for collapse(2) reduction(+: sum_F, sum_th) schedule(static)
            for (int t = 0; t < Lt; t++) {
                for (int z = 0; z < Lz; z++) {
                    for (int y = 0; y < Ly; y++) {
                        for (int x = 0; x < Lx; x++) {
                            int c[4] = {x, y, z, t};
                            size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                            Mat3 delta = m3_zero();
                            for (int mu = 0; mu < 4; mu++) {
                                Mat3 Uf = m3_load(U_out + 18 * ((size_t)mu * V + s));
                                sum_F += creal(m3_tr(Uf));
                                int cm[4] = {c[0], c[1], c[2], c[3]};
                                cm[mu] = (cm[mu] + L[mu] - 1) % L[mu];
                                size_t sb = lex_site(cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz);
                                Mat3 Ub = m3_load(U_out + 18 * ((size_t)mu * V + sb));
                                delta = m3_add(delta, m3_ta(m3_sub(Uf, Ub)));
                            }
                            double n2 = 0.0;
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++)
                                    n2 += creal(delta.e[i][j] * conj(delta.e[i][j]));
                            sum_th += n2;
                        }
                    }
                }
            }
            Fval = sum_F / (12.0 * (double)V);
            theta = sum_th / (3.0 * (double)V);
            if (theta < tol_theta) break;
        }
    }
    /* Final re-unitarization */
    project_su3_field(U_out, Lx, Ly, Lz, Lt, 0);
    if (out_F) *out_F = Fval;
    if (out_theta) *out_theta = theta;
    if (out_sweeps) *out_sweeps = sweep;
}

/* ==================== WILSON FLOW (3rd-order RK Luscher) ==================== */

/* Compute sum of 6 staples (as sum of forward + backward U_staple such that plaq = U_mu * Staple^dag) */
static inline Mat3 compute_staple_sum(const double *U, int mu, int x, int y, int z, int t,
                                      int Lx, int Ly, int Lz, int Lt, size_t V) {
    int L[4] = {Lx, Ly, Lz, Lt};
    int c[4] = {x, y, z, t};
    int cp[4] = {x, y, z, t};
    cp[mu] = (cp[mu] + 1) % L[mu];

    Mat3 st = m3_zero();
    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        /* Forward staple: S_fwd = U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x), wait:
           Plaquette = U_mu(x) * U_nu(x+mu) * U_mu^dag(x+nu) * U_nu^dag(x) = U_mu(x) * S_fwd! */
        int cnu[4] = {c[0], c[1], c[2], c[3]};
        cnu[nu] = (cnu[nu] + 1) % L[nu];
        Mat3 u1 = m3_load(U + 18 * lex_link(nu, cp[0], cp[1], cp[2], cp[3], Lx, Ly, Lz, V));
        Mat3 u2 = m3_load(U + 18 * lex_link(mu, cnu[0], cnu[1], cnu[2], cnu[3], Lx, Ly, Lz, V));
        Mat3 u3 = m3_load(U + 18 * lex_link(nu, c[0], c[1], c[2], c[3], Lx, Ly, Lz, V));
        st = m3_add(st, m3_mul_dag(m3_mul_dag(u1, u2), u3));

        /* Backward staple: S_bwd = U_nu^dag(x+mu-nu) U_mu^dag(x-nu) U_nu(x-nu) */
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

/*
 * Single Luscher RK3 Wilson flow step of size eps:
 *   W0 = V_t
 *   Z0 = Z(W0);          W1 = exp( 1/4 * eps * Z0 ) * W0
 *   Z1 = Z(W1);          W2 = exp( 8/9 * eps * Z1 - 17/36 * eps * Z0 ) * W1
 *   Z2 = Z(W2);          V_{t+eps} = exp( 3/4 * eps * Z2 - 8/9 * eps * Z1 + 17/36 * eps * Z0 ) * W2
 * where Z_mu(x) = -TA( U_mu(x) * StapleSum_mu(x) ) (anti-Hermitian traceless, increases Re Tr P!).
 * Note: U' = exp(Z) U => d/dt Re Tr(U S) = Re Tr(Z U S) = -Re Tr(TA(US) * US) > 0 since TA is anti-Hermitian!
 */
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
                        Mat3 st = compute_staple_sum(U, mu, x, y, z, t, Lx, Ly, Lz, Lt, V);
                        /* Luscher convention: Z = -TA(U * st) so that exp(eps * Z) U increases Re Tr(U * st) */
                        Mat3 Z = m3_scale(m3_ta(m3_mul(u, st)), -1.0);
                        m3_store(Z_out + 18 * idx, Z);
                    }
                }
            }
        }
    }
}

void wilson_flow_steps(double *U_lex, int Lx, int Ly, int Lz, int Lt, int n_steps, double eps) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t n = 4 * V;
    double *Z0 = (double *)malloc(n * 18 * sizeof(double));
    double *Z1 = (double *)malloc(n * 18 * sizeof(double));
    double *Z2 = (double *)malloc(n * 18 * sizeof(double));

    for (int step = 0; step < n_steps; step++) {
        /* Stage 1 */
        compute_wilson_Z(U_lex, Z0, Lx, Ly, Lz, Lt);
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < n; idx++) {
            Mat3 u = m3_load(U_lex + 18 * idx);
            Mat3 z0 = m3_load(Z0 + 18 * idx);
            /* exp(0.25 * eps * z0) = exp(i * (-i * 0.25 * eps * z0)) */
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
    }
    free(Z0);
    free(Z1);
    free(Z2);
}

/* ==================== PHYSICS OBSERVABLES ==================== */

/* Compute plaquette, rectangle, clover energy E_clov, plaq energy E_plaq, clover topological charge Q,
   Polyakov loop (re, im), and max SU(3) unitarity/det errors */
void compute_observables(const double *U, int Lx, int Ly, int Lz, int Lt, double out[12]) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};

    double sum_plaq = 0.0, sum_rect = 0.0, sum_Eclov = 0.0, sum_Q = 0.0;
    double max_uerr = 0.0, max_derr = 0.0;

    #pragma omp parallel for collapse(2) reduction(+: sum_plaq, sum_rect, sum_Eclov, sum_Q) reduction(max: max_uerr, max_derr) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    int c[4] = {x, y, z, t};
                    Mat3 U0[4];
                    for (int mu = 0; mu < 4; mu++) {
                        U0[mu] = m3_load(U + 18 * lex_link(mu, x, y, z, t, Lx, Ly, Lz, V));
                        /* SU(3) check */
                        Mat3 UdU = m3_dag_mul(U0[mu], U0[mu]);
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++) {
                                double e = cabs(UdU.e[i][j] - (i == j ? 1.0 : 0.0));
                                if (e > max_uerr) max_uerr = e;
                            }
                        double de = cabs(m3_det(U0[mu]) - 1.0);
                        if (de > max_derr) max_derr = de;
                    }

                    /* Build 6 clover field-strength tensors F_{mu,nu} for (mu < nu):
                       index map: 0:(0,1), 1:(0,2), 2:(0,3), 3:(1,2), 4:(1,3), 5:(2,3) */
                    Mat3 F[6];
                    int pidx = 0;
                    for (int mu = 0; mu < 4; mu++) {
                        int cm[4] = {c[0], c[1], c[2], c[3]};
                        cm[mu] = (cm[mu] + 1) % L[mu];
                        int c2m[4] = {cm[0], cm[1], cm[2], cm[3]};
                        c2m[mu] = (c2m[mu] + 1) % L[mu];
                        int cmm[4] = {c[0], c[1], c[2], c[3]};
                        cmm[mu] = (cmm[mu] + L[mu] - 1) % L[mu];

                        Mat3 U_mu_xm = m3_load(U + 18 * lex_link(mu, cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz, V));
                        Mat3 U_mu_2 = m3_mul(U0[mu], U_mu_xm);
                        Mat3 U_mu_xmm = m3_load(U + 18 * lex_link(mu, cmm[0], cmm[1], cmm[2], cmm[3], Lx, Ly, Lz, V));

                        for (int nu = mu + 1; nu < 4; nu++) {
                            int cv[4] = {c[0], c[1], c[2], c[3]};
                            cv[nu] = (cv[nu] + 1) % L[nu];
                            int cmv[4] = {cm[0], cm[1], cm[2], cm[3]};
                            cmv[nu] = (cmv[nu] + 1) % L[nu];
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

                            /* Leaf 1 (+mu, +nu): U_mu(x) U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x) */
                            Mat3 P1 = m3_mul_dag(m3_mul_dag(m3_mul(U0[mu], U_nu_xm), U_mu_xv), U0[nu]);
                            sum_plaq += creal(m3_tr(P1)) / 18.0;

                            /* 2x1 Rectangle (exact match to quda_thermalize) */
                            Mat3 U_nu_x2m = m3_load(U + 18 * lex_link(nu, c2m[0], c2m[1], c2m[2], c2m[3], Lx, Ly, Lz, V));
                            Mat3 U_mu_xmv = m3_load(U + 18 * lex_link(mu, cmv[0], cmv[1], cmv[2], cmv[3], Lx, Ly, Lz, V));
                            Mat3 R = m3_mul_dag(m3_mul_dag(m3_mul_dag(m3_mul(U_mu_2, U_nu_x2m), U_mu_xmv), U_mu_xv), U0[nu]);
                            sum_rect += creal(m3_tr(R)) / 18.0;

                            /* Clover leaf 2 (+nu, -mu): U_nu(x) U_mu^dag(x-mu+nu) U_nu^dag(x-mu) U_mu(x-mu) */
                            Mat3 U_mu_xmmv = m3_load(U + 18 * lex_link(mu, cmmv[0], cmmv[1], cmmv[2], cmmv[3], Lx, Ly, Lz, V));
                            Mat3 U_nu_xmm = m3_load(U + 18 * lex_link(nu, cmm[0], cmm[1], cmm[2], cmm[3], Lx, Ly, Lz, V));
                            Mat3 P2 = m3_mul(m3_mul_dag(m3_mul_dag(U0[nu], U_mu_xmmv), U_nu_xmm), U_mu_xmm);

                            /* Clover leaf 3 (-mu, -nu): U_mu^dag(x-mu) U_nu^dag(x-mu-nu) U_mu(x-mu-nu) U_nu(x-nu) */
                            Mat3 U_nu_xmmn = m3_load(U + 18 * lex_link(nu, cmmn[0], cmmn[1], cmmn[2], cmmn[3], Lx, Ly, Lz, V));
                            Mat3 U_mu_xmmn = m3_load(U + 18 * lex_link(mu, cmmn[0], cmmn[1], cmmn[2], cmmn[3], Lx, Ly, Lz, V));
                            Mat3 U_nu_xmn = m3_load(U + 18 * lex_link(nu, cmn[0], cmn[1], cmn[2], cmn[3], Lx, Ly, Lz, V));
                            Mat3 P3 = m3_mul(m3_mul(m3_dag_mul(U_mu_xmm, m3_dag(U_nu_xmmn)), U_mu_xmmn), U_nu_xmn);

                            /* Clover leaf 4 (-nu, +mu): U_nu^dag(x-nu) U_mu(x-nu) U_nu(x+mu-nu) U_mu^dag(x) */
                            Mat3 U_mu_xmn = m3_load(U + 18 * lex_link(mu, cmn[0], cmn[1], cmn[2], cmn[3], Lx, Ly, Lz, V));
                            Mat3 U_nu_xm_mn = m3_load(U + 18 * lex_link(nu, cm_mn[0], cm_mn[1], cm_mn[2], cm_mn[3], Lx, Ly, Lz, V));
                            Mat3 P4 = m3_mul_dag(m3_mul(m3_dag_mul(U_nu_xmn, U_mu_xmn), U_nu_xm_mn), U0[mu]);

                            /* Clover sum Q_clov = P1 + P2 + P3 + P4; anti-Hermitian traceless F_{mu,nu} = (1/8)(Q - Q^dag)_traceless */
                            Mat3 Qcl = m3_add(m3_add(P1, P2), m3_add(P3, P4));
                            F[pidx] = m3_scale(m3_ta(Qcl), 0.25); /* note m3_ta already has 0.5 factor => 0.125*(Q - Q^dag) */
                            /* Energy density E = -0.5 * sum_{mu,nu} Tr(F_{mu,nu}^2) = -sum_{mu<nu} Tr(F_{mu,nu}^2) */
                            Mat3 F2 = m3_mul(F[pidx], F[pidx]);
                            sum_Eclov += -creal(m3_tr(F2));
                            pidx++;
                        }
                    }

                    /* Topological charge density:
                       q(x) = -1/(32 pi^2) * eps_{mu nu rho sig} Tr(F_{mu nu} F_{rho sig})
                            = -1/(4 pi^2) * Re Tr( F_{01} F_{23} - F_{02} F_{13} + F_{03} F_{12} )
                       With our index map: 0:(01), 1:(02), 2:(03), 3:(12), 4:(13), 5:(23) */
                    double t0 = creal(m3_tr(m3_mul(F[0], F[5])));
                    double t1 = creal(m3_tr(m3_mul(F[1], F[4])));
                    double t2 = creal(m3_tr(m3_mul(F[2], F[3])));
                    sum_Q += -(t0 - t1 + t2) / (4.0 * M_PI * M_PI);
                }
            }
        }
    }

    /* Polyakov loop along t */
    double pl_re = 0.0, pl_im = 0.0;
    size_t V3 = (size_t)Lx * Ly * Lz;
    #pragma omp parallel for collapse(2) reduction(+: pl_re, pl_im) schedule(static)
    for (int z = 0; z < Lz; z++) {
        for (int y = 0; y < Ly; y++) {
            for (int x = 0; x < Lx; x++) {
                Mat3 P = m3_eye();
                for (int t = 0; t < Lt; t++) {
                    P = m3_mul(P, m3_load(U + 18 * lex_link(3, x, y, z, t, Lx, Ly, Lz, V)));
                }
                c128 tr = m3_tr(P) / 3.0;
                pl_re += creal(tr);
                pl_im += cimag(tr);
            }
        }
    }
    pl_re /= (double)V3;
    pl_im /= (double)V3;

    double plaq = sum_plaq / (double)V;
    double rect = sum_rect / (double)V;
    double E_plaq = 36.0 * (1.0 - plaq); /* standard plaquette definition: 2 * sum_{mu<nu} Re Tr(1 - P) = 36*(1 - plaq) */
    double E_clov = sum_Eclov / (double)V;

    out[0] = plaq;
    out[1] = rect;
    out[2] = E_plaq;
    out[3] = E_clov;
    out[4] = sum_Q;
    out[5] = pl_re;
    out[6] = pl_im;
    out[7] = sqrt(pl_re*pl_re + pl_im*pl_im);
    out[8] = max_uerr;
    out[9] = max_derr;
    out[10] = 0.0;
    out[11] = 0.0;
}

/* Compute planar Wilson loops W(R, T) for R=1..maxR, T=1..maxT averaged over all 6 planes and all sites */
void compute_wilson_loops(const double *U, int Lx, int Ly, int Lz, int Lt, int maxR, int maxT, double *W_out) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};
    memset(W_out, 0, (size_t)maxR * maxT * sizeof(double));

    /* Precompute straight-line parallel transporters L_mu(x, len) for len=1..max(maxR,maxT) */
    int maxL = maxR > maxT ? maxR : maxT;
    double *lines = (double *)malloc((size_t)maxL * 4 * V * 18 * sizeof(double));
    /* len = 1 is just U */
    memcpy(lines, U, 4 * V * 18 * sizeof(double));
    for (int len = 2; len <= maxL; len++) {
        double *prev = lines + (size_t)(len - 2) * 4 * V * 18;
        double *curr = lines + (size_t)(len - 1) * 4 * V * 18;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < Lt; t++) {
            for (int z = 0; z < Lz; z++) {
                for (int y = 0; y < Ly; y++) {
                    for (int x = 0; x < Lx; x++) {
                        int c[4] = {x, y, z, t};
                        size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                        for (int mu = 0; mu < 4; mu++) {
                            int cp[4] = {c[0], c[1], c[2], c[3]};
                            cp[mu] = (cp[mu] + len - 1) % L[mu];
                            size_t sp = lex_site(cp[0], cp[1], cp[2], cp[3], Lx, Ly, Lz);
                            Mat3 a = m3_load(prev + 18 * ((size_t)mu * V + s));
                            Mat3 b = m3_load(U + 18 * ((size_t)mu * V + sp));
                            m3_store(curr + 18 * ((size_t)mu * V + s), m3_mul(a, b));
                        }
                    }
                }
            }
        }
    }

    for (int R = 1; R <= maxR; R++) {
        for (int T = 1; T <= maxT; T++) {
            double *LR = lines + (size_t)(R - 1) * 4 * V * 18;
            double *LT = lines + (size_t)(T - 1) * 4 * V * 18;
            double sum = 0.0;
            #pragma omp parallel for collapse(2) reduction(+: sum) schedule(static)
            for (int t = 0; t < Lt; t++) {
                for (int z = 0; z < Lz; z++) {
                    for (int y = 0; y < Ly; y++) {
                        for (int x = 0; x < Lx; x++) {
                            int c[4] = {x, y, z, t};
                            size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                            for (int mu = 0; mu < 4; mu++) {
                                int cm[4] = {c[0], c[1], c[2], c[3]};
                                cm[mu] = (cm[mu] + R) % L[mu];
                                size_t sm = lex_site(cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz);
                                Mat3 a = m3_load(LR + 18 * ((size_t)mu * V + s));
                                for (int nu = 0; nu < 4; nu++) {
                                    if (nu == mu) continue;
                                    int cn[4] = {c[0], c[1], c[2], c[3]};
                                    cn[nu] = (cn[nu] + T) % L[nu];
                                    size_t sn = lex_site(cn[0], cn[1], cn[2], cn[3], Lx, Ly, Lz);
                                    Mat3 b = m3_load(LT + 18 * ((size_t)nu * V + sm));
                                    Mat3 cc = m3_load(LR + 18 * ((size_t)mu * V + sn));
                                    Mat3 d = m3_load(LT + 18 * ((size_t)nu * V + s));
                                    Mat3 W = m3_mul_dag(m3_mul_dag(m3_mul(a, b), cc), d);
                                    sum += creal(m3_tr(W)) / 3.0;
                                }
                            }
                        }
                    }
                }
            }
            W_out[(R - 1) * maxT + (T - 1)] = sum / (12.0 * (double)V);
        }
    }
    free(lines);
}

/* Gauge-invariant RMS plaquette-matrix distance between two gauge fields U1 and U2 (even in different gauges?
   Note: Re Tr(P1) - Re Tr(P2) is gauge invariant! Full Frobenius ||P1 - P2||_F is exact in the same gauge.) */
void compare_fields(const double *U1, const double *U2, int Lx, int Ly, int Lz, int Lt, double out[4]) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};
    double sum_link_d2 = 0.0, max_link_d = 0.0;
    #pragma omp parallel for reduction(+: sum_link_d2) reduction(max: max_link_d) schedule(static)
    for (size_t idx = 0; idx < 4 * V; idx++) {
        Mat3 a = m3_load(U1 + 18 * idx);
        Mat3 b = m3_load(U2 + 18 * idx);
        double d2 = 0.0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                d2 += creal((a.e[i][j] - b.e[i][j]) * conj(a.e[i][j] - b.e[i][j]));
        sum_link_d2 += d2;
        double d = sqrt(d2);
        if (d > max_link_d) max_link_d = d;
    }

    /* Gauge-invariant local plaquette trace RMS difference: sqrt(mean((ReTr(P1)/3 - ReTr(P2)/3)^2)) */
    double sum_pdiff2 = 0.0, sum_pdiff = 0.0;
    #pragma omp parallel for collapse(2) reduction(+: sum_pdiff2, sum_pdiff) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    int c[4] = {x, y, z, t};
                    for (int mu = 0; mu < 4; mu++) {
                        int cm[4] = {c[0], c[1], c[2], c[3]};
                        cm[mu] = (cm[mu] + 1) % L[mu];
                        Mat3 a_m = m3_load(U1 + 18 * lex_link(mu, x, y, z, t, Lx, Ly, Lz, V));
                        Mat3 b_m = m3_load(U2 + 18 * lex_link(mu, x, y, z, t, Lx, Ly, Lz, V));
                        for (int nu = mu + 1; nu < 4; nu++) {
                            int cv[4] = {c[0], c[1], c[2], c[3]};
                            cv[nu] = (cv[nu] + 1) % L[nu];
                            Mat3 a1 = m3_load(U1 + 18 * lex_link(nu, cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz, V));
                            Mat3 a2 = m3_load(U1 + 18 * lex_link(mu, cv[0], cv[1], cv[2], cv[3], Lx, Ly, Lz, V));
                            Mat3 a3 = m3_load(U1 + 18 * lex_link(nu, x, y, z, t, Lx, Ly, Lz, V));
                            double p1 = creal(m3_tr(m3_mul_dag(m3_mul_dag(m3_mul(a_m, a1), a2), a3))) / 3.0;

                            Mat3 b1 = m3_load(U2 + 18 * lex_link(nu, cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz, V));
                            Mat3 b2 = m3_load(U2 + 18 * lex_link(mu, cv[0], cv[1], cv[2], cv[3], Lx, Ly, Lz, V));
                            Mat3 b3 = m3_load(U2 + 18 * lex_link(nu, x, y, z, t, Lx, Ly, Lz, V));
                            double p2 = creal(m3_tr(m3_mul_dag(m3_mul_dag(m3_mul(b_m, b1), b2), b3))) / 3.0;

                            double dp = p2 - p1;
                            sum_pdiff += dp;
                            sum_pdiff2 += dp * dp;
                        }
                    }
                }
            }
        }
    }
    out[0] = sqrt(sum_link_d2 / (4.0 * (double)V));     /* link Frobenius RMS */
    out[1] = max_link_d;                               /* link Frobenius Max */
    out[2] = sqrt(sum_pdiff2 / (6.0 * (double)V));     /* local plaquette RMS diff (gauge-inv!) */
    out[3] = sum_pdiff / (6.0 * (double)V);            /* mean plaquette bias (gauge-inv!) */
}

/* ==================== WILSON-DIRAC OPERATOR & PION CORRELATOR ==================== */
/*
 * Spinor layout: [V][4 spins][3 colors] complex128 (24 doubles per site).
 * Euclidean gamma matrices (chiral / Dirac-Pauli representation matching standard Wilson fermions):
 *   gamma_0 (x): [[0,0,0,-i],[0,0,-i,0],[0,i,0,0],[i,0,0,0]]
 *   gamma_1 (y): [[0,0,0,-1],[0,0,1,0],[0,1,0,0],[-1,0,0,0]]
 *   gamma_2 (z): [[0,0,-i,0],[0,0,0,i],[i,0,0,0],[0,-i,0,0]]
 *   gamma_3 (t): [[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]
 *   gamma_5    : diag(1, 1, -1, -1)
 * D_W psi(x) = psi(x) - kappa * sum_{mu=0}^3 [ (1 - gamma_mu) U_mu(x) psi(x+mu)
 *                                             + (1 + gamma_mu) U_mu^dag(x-mu) psi(x-mu) ]
 * (Periodic boundary conditions in all 4 directions, matching campaign-32x4!)
 */
static inline void gamma_proj(int mu, int sign, const c128 in[4][3], c128 out[4][3]) {
    /* out = (1 + sign * gamma_mu) * in */
    for (int c = 0; c < 3; c++) {
        c128 s0 = in[0][c], s1 = in[1][c], s2 = in[2][c], s3 = in[3][c];
        c128 g0, g1, g2, g3;
        if (mu == 0) {
            g0 = -I * s3; g1 = -I * s2; g2 = I * s1; g3 = I * s0;
        } else if (mu == 1) {
            g0 = -s3; g1 = s2; g2 = s1; g3 = -s0;
        } else if (mu == 2) {
            g0 = -I * s2; g1 = I * s3; g2 = I * s0; g3 = -I * s1;
        } else {
            g0 = s2; g1 = s3; g2 = s0; g3 = s1;
        }
        out[0][c] = s0 + sign * g0;
        out[1][c] = s1 + sign * g1;
        out[2][c] = s2 + sign * g2;
        out[3][c] = s3 + sign * g3;
    }
}

void wilson_dslash(const double *U, const double *psi_in, double *psi_out,
                   int Lx, int Ly, int Lz, int Lt, double kappa, int dagger) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    int L[4] = {Lx, Ly, Lz, Lt};
    int s_fwd = dagger ? +1 : -1;
    int s_bwd = dagger ? -1 : +1;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < Lt; t++) {
        for (int z = 0; z < Lz; z++) {
            for (int y = 0; y < Ly; y++) {
                for (int x = 0; x < Lx; x++) {
                    int c[4] = {x, y, z, t};
                    size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                    const c128 *p0 = (const c128 *)(psi_in + 24 * s);
                    c128 acc[4][3];
                    for (int sp = 0; sp < 4; sp++)
                        for (int col = 0; col < 3; col++)
                            acc[sp][col] = p0[sp * 3 + col];

                    for (int mu = 0; mu < 4; mu++) {
                        int cp[4] = {c[0], c[1], c[2], c[3]};
                        cp[mu] = (cp[mu] + 1) % L[mu];
                        int cm[4] = {c[0], c[1], c[2], c[3]};
                        cm[mu] = (cm[mu] + L[mu] - 1) % L[mu];
                        size_t sp_idx = lex_site(cp[0], cp[1], cp[2], cp[3], Lx, Ly, Lz);
                        size_t sm_idx = lex_site(cm[0], cm[1], cm[2], cm[3], Lx, Ly, Lz);

                        /* Forward: -kappa * (1 + s_fwd * gamma_mu) * U_mu(x) * psi(x+mu) */
                        Mat3 Uf = m3_load(U + 18 * ((size_t)mu * V + s));
                        const c128 *pf = (const c128 *)(psi_in + 24 * sp_idx);
                        c128 tmp[4][3], proj[4][3];
                        for (int sp = 0; sp < 4; sp++) {
                            for (int i = 0; i < 3; i++) {
                                tmp[sp][i] = Uf.e[i][0] * pf[sp*3+0] + Uf.e[i][1] * pf[sp*3+1] + Uf.e[i][2] * pf[sp*3+2];
                            }
                        }
                        gamma_proj(mu, s_fwd, tmp, proj);
                        for (int sp = 0; sp < 4; sp++)
                            for (int i = 0; i < 3; i++)
                                acc[sp][i] -= kappa * proj[sp][i];

                        /* Backward: -kappa * (1 + s_bwd * gamma_mu) * U_mu^dag(x-mu) * psi(x-mu) */
                        Mat3 Ub = m3_load(U + 18 * ((size_t)mu * V + sm_idx));
                        const c128 *pb = (const c128 *)(psi_in + 24 * sm_idx);
                        for (int sp = 0; sp < 4; sp++) {
                            for (int i = 0; i < 3; i++) {
                                tmp[sp][i] = conj(Ub.e[0][i]) * pb[sp*3+0] + conj(Ub.e[1][i]) * pb[sp*3+1] + conj(Ub.e[2][i]) * pb[sp*3+2];
                            }
                        }
                        gamma_proj(mu, s_bwd, tmp, proj);
                        for (int sp = 0; sp < 4; sp++)
                            for (int i = 0; i < 3; i++)
                                acc[sp][i] -= kappa * proj[sp][i];
                    }

                    c128 *po = (c128 *)(psi_out + 24 * s);
                    for (int sp = 0; sp < 4; sp++)
                        for (int col = 0; col < 3; col++)
                            po[sp * 3 + col] = acc[sp][col];
                }
            }
        }
    }
}

/* Solve D_W x = b via CGNE: solve (D_W^dag D_W) y = D_W^dag b -> x = y (exact SPD CG, zero breakdown!) */
int solve_wilson_bicgstab(const double *U, const double *b, double *x,
                          int Lx, int Ly, int Lz, int Lt, double kappa,
                          double tol, int max_iter, double *out_rel_res) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    size_t N = 12 * V;

    double *rhs_buf = (double *)calloc(2 * N, sizeof(double));
    double *r_buf   = (double *)calloc(2 * N, sizeof(double));
    double *p_buf   = (double *)calloc(2 * N, sizeof(double));
    double *tmp_buf = (double *)calloc(2 * N, sizeof(double));
    double *Ap_buf  = (double *)calloc(2 * N, sizeof(double));

    c128 *xc  = (c128 *)x;
    c128 *rhs = (c128 *)rhs_buf;
    c128 *r   = (c128 *)r_buf;
    c128 *p   = (c128 *)p_buf;
    c128 *Ap  = (c128 *)Ap_buf;

    /* rhs = D_W^dag b */
    wilson_dslash(U, b, rhs_buf, Lx, Ly, Lz, Lt, kappa, 1);

    /* Initial r = rhs - D^dag D x */
    wilson_dslash(U, x, tmp_buf, Lx, Ly, Lz, Lt, kappa, 0);
    wilson_dslash(U, tmp_buf, Ap_buf, Lx, Ly, Lz, Lt, kappa, 1);

    double rhs_n2 = 0.0, r_n2 = 0.0;
    #pragma omp parallel for reduction(+: rhs_n2, r_n2) schedule(static)
    for (size_t i = 0; i < N; i++) {
        r[i] = rhs[i] - Ap[i];
        p[i] = r[i];
        rhs_n2 += creal(rhs[i] * conj(rhs[i]));
        r_n2 += creal(r[i] * conj(r[i]));
    }
    double rhs_norm = sqrt(rhs_n2);
    if (rhs_norm < 1e-30) rhs_norm = 1.0;

    int iter = 0;
    double rel = sqrt(r_n2) / rhs_norm;
    for (iter = 1; iter <= max_iter; iter++) {
        if (rel < tol) break;
        /* Ap = D^dag D p, and p^dag Ap = ||D p||^2 (exact real positive!) */
        wilson_dslash(U, p_buf, tmp_buf, Lx, Ly, Lz, Lt, kappa, 0);
        c128 *Dp = (c128 *)tmp_buf;
        double pAp = 0.0;
        #pragma omp parallel for reduction(+: pAp) schedule(static)
        for (size_t i = 0; i < N; i++) {
            pAp += creal(Dp[i] * conj(Dp[i]));
        }
        if (pAp < 1e-30) break;
        wilson_dslash(U, tmp_buf, Ap_buf, Lx, Ly, Lz, Lt, kappa, 1);

        double alpha = r_n2 / pAp;
        double r_n2_new = 0.0;
        #pragma omp parallel for reduction(+: r_n2_new) schedule(static)
        for (size_t i = 0; i < N; i++) {
            xc[i] += alpha * p[i];
            r[i]  -= alpha * Ap[i];
            r_n2_new += creal(r[i] * conj(r[i]));
        }
        rel = sqrt(r_n2_new) / rhs_norm;
        if (rel < tol) break;
        double beta = r_n2_new / r_n2;
        r_n2 = r_n2_new;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i++) {
            p[i] = r[i] + beta * p[i];
        }
    }

    if (out_rel_res) *out_rel_res = rel;
    free(rhs_buf); free(r_buf); free(p_buf); free(tmp_buf); free(Ap_buf);
    return (rel < tol) ? iter : -iter;
}

/* Compute exact pion correlator C_pi(t) = sum_{x,y,z} ||S(x,t; 0,0)||_F^2 from 12 spin-color point sources
   (or a single spin-color probe for ultra-fast benchmarking if n_src < 12) */
void compute_pion_correlator(const double *U, int Lx, int Ly, int Lz, int Lt, double kappa,
                             double tol, int max_iter, int n_src, double *C_t_out, int *total_iters) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    double *b = (double *)calloc(24 * V, sizeof(double));
    double *x = (double *)calloc(24 * V, sizeof(double));
    memset(C_t_out, 0, (size_t)Lt * sizeof(double));
    int it_sum = 0;
    if (n_src > 12) n_src = 12;
    if (n_src < 1) n_src = 1;

    for (int sc = 0; sc < n_src; sc++) {
        memset(b, 0, 24 * V * sizeof(double));
        memset(x, 0, 24 * V * sizeof(double));
        b[2 * sc] = 1.0; /* point source at (0,0,0,0), spin-color index sc */
        double res = 0.0;
        int it = solve_wilson_bicgstab(U, b, x, Lx, Ly, Lz, Lt, kappa, tol, max_iter, &res);
        it_sum += abs(it);

        const c128 *xc = (const c128 *)x;
        size_t V3 = (size_t)Lx * Ly * Lz;
        for (int t = 0; t < Lt; t++) {
            double s = 0.0;
            #pragma omp parallel for reduction(+: s) schedule(static)
            for (size_t sp3 = 0; sp3 < V3; sp3++) {
                size_t site = (size_t)t * V3 + sp3;
                for (int k = 0; k < 12; k++) {
                    c128 z = xc[12 * site + k];
                    s += creal(z * conj(z));
                }
            }
            C_t_out[t] += s;
        }
    }
    if (total_iters) *total_iters = it_sum;
    free(b);
    free(x);
}

/* ==================== STOUT / RG BLOCKING & CONSTRAINED UV REFILL ==================== */

/* Perform n_sweeps of pure-gauge Cabibbo-Marinari heatbath with a quadratic harmonic tether
   toward reference field U_ref: S_eff = -(beta/3) Re Tr(U*S) - (lambda/3) Re Tr(U * U_ref^dag)
   Wait: this is an exact conditional UV refiller! When lambda=0 it's pure Wilson heatbath;
   when lambda > 0 it thermalizes UV fluctuations while anchoring the IR field to U_ref! */
static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline double rng_u01(uint64_t *st) {
    return (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void kp_su2(double alpha, uint64_t *st, double *a0, double *a1, double *a2, double *a3) {
    if (alpha < 1e-12) {
        double u1 = rng_u01(st), u2 = rng_u01(st), u3 = rng_u01(st);
        double s1 = sqrt(1.0 - u1), s2 = sqrt(u1);
        *a0 = s1 * sin(2.0 * M_PI * u2);
        *a1 = s1 * cos(2.0 * M_PI * u2);
        *a2 = s2 * sin(2.0 * M_PI * u3);
        *a3 = s2 * cos(2.0 * M_PI * u3);
        return;
    }
    double delta = 0.0;
    for (;;) {
        double r1 = rng_u01(st); if (r1 < 1e-16) r1 = 1e-16;
        double r2 = rng_u01(st); if (r2 < 1e-16) r2 = 1e-16;
        double r3 = rng_u01(st);
        double c = cos(2.0 * M_PI * r3);
        delta = -(log(r1) + c * c * log(r2)) / alpha;
        if (delta > 2.0) continue;
        double r4 = rng_u01(st);
        if (r4 * r4 <= 1.0 - 0.5 * delta) break;
    }
    *a0 = 1.0 - delta;
    double r_sin = sqrt(fmax(0.0, 1.0 - (*a0) * (*a0)));
    double cos_th = 2.0 * rng_u01(st) - 1.0;
    double sin_th = sqrt(fmax(0.0, 1.0 - cos_th * cos_th));
    double phi = 2.0 * M_PI * rng_u01(st);
    *a1 = r_sin * sin_th * cos(phi);
    *a2 = r_sin * sin_th * sin(phi);
    *a3 = r_sin * cos_th;
}

void tethered_uv_heatbath(double *U, const double *U_ref, int Lx, int Ly, int Lz, int Lt,
                          double beta, double lambda_tether, int n_sweeps, uint64_t seed) {
    size_t V = (size_t)Lx * Ly * Lz * Lt;
    const int sub_i[3] = {0, 0, 1};
    const int sub_j[3] = {1, 2, 2};

    int max_t = omp_get_max_threads();
    uint64_t *rngs = (uint64_t *)malloc((size_t)max_t * sizeof(uint64_t));
    for (int i = 0; i < max_t; i++) rngs[i] = seed + 104729ULL * (uint64_t)(i + 1);

    for (int sw = 0; sw < n_sweeps; sw++) {
        for (int mu = 0; mu < 4; mu++) {
            for (int parity = 0; parity < 2; parity++) {
                #pragma omp parallel for collapse(2) schedule(static)
                for (int t = 0; t < Lt; t++) {
                    for (int z = 0; z < Lz; z++) {
                        int tid = omp_get_thread_num();
                        uint64_t *st = &rngs[tid];
                        for (int y = 0; y < Ly; y++) {
                            int xstart = (y + z + t + parity) & 1;
                            for (int x = xstart; x < Lx; x += 2) {
                                size_t s = lex_site(x, y, z, t, Lx, Ly, Lz);
                                size_t idx = (size_t)mu * V + s;
                                Mat3 stp = compute_staple_sum(U, mu, x, y, z, t, Lx, Ly, Lz, Lt, V);
                                Mat3 A = m3_scale(stp, beta / 3.0);
                                if (U_ref && lambda_tether > 0.0) {
                                    Mat3 Ur = m3_load(U_ref + 18 * idx);
                                    A = m3_add(A, m3_scale(m3_dag(Ur), lambda_tether / 3.0));
                                }
                                Mat3 u = m3_load(U + 18 * idx);
                                for (int sub = 0; sub < 3; sub++) {
                                    int p = sub_i[sub], q = sub_j[sub];
                                    Mat3 W = m3_mul(u, A);
                                    double w0 = creal(W.e[p][p]) + creal(W.e[q][q]);
                                    double w1 = cimag(W.e[p][q]) + cimag(W.e[q][p]);
                                    double w2 = creal(W.e[p][q]) - creal(W.e[q][p]);
                                    double w3 = cimag(W.e[p][p]) - cimag(W.e[q][q]);
                                    double k = sqrt(w0*w0 + w1*w1 + w2*w2 + w3*w3);
                                    if (k < 1e-14) continue;
                                    double v0 = w0/k, v1 = w1/k, v2 = w2/k, v3 = w3/k;
                                    double x0, x1, x2, x3;
                                    kp_su2(k, st, &x0, &x1, &x2, &x3);
                                    double r0 =  x0*v0 + x1*v1 + x2*v2 + x3*v3;
                                    double r1 = -x0*v1 + x1*v0 - x2*v3 + x3*v2;
                                    double r2 = -x0*v2 + x1*v3 + x2*v0 - x3*v1;
                                    double r3 = -x0*v3 - x1*v2 + x2*v1 + x3*v0;
                                    c128 Rpp = r0 + I*r3, Rpq = r2 + I*r1, Rqp = -r2 + I*r1, Rqq = r0 - I*r3;
                                    for (int col = 0; col < 3; col++) {
                                        c128 up = u.e[p][col], uq = u.e[q][col];
                                        u.e[p][col] = Rpp*up + Rpq*uq;
                                        u.e[q][col] = Rqp*up + Rqq*uq;
                                    }
                                }
                                u = m3_project_su3(u);
                                m3_store(U + 18 * idx, u);
                            }
                        }
                    }
                }
            }
        }
    }
    free(rngs);
}
