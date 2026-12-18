#pragma once
/*
 * stout_smear_gpu.hpp — Pure GPU CUDA interface for Path A:
 *   - 4D analytic stout smearing (forward stack) in FP64
 *   - Exact Morningstar-Peardon reverse-mode force pullback in FP64
 *     (3x3 Hermitian Jacobi + Daleckii-Krein Frechet derivative + pure-gather 6-staple pullback)
 *   - Temporal antiperiodic boundary phase application on GPU
 *   - Tree-level Symanzik (Luscher-Weisz) gauge action + plaquette/rectangle on GPU
 *   - SU(3) unitarity/determinant audit and bit-exact momentum negation on GPU
 *
 * All GPU gauge buffers use QUDA MILC even-odd site order:
 *   link_index(dir, x, y, z, t) = ((parity * Vh + (lex >> 1)) * 4 + dir)
 *   with 18 doubles/link (3x3 complex row-major) for SU(3)/general links,
 *   and 10 doubles/link (QUDA_RECONSTRUCT_10) for anti-Hermitian momentum fields.
 */

#include <cstddef>

namespace path_a_gpu {

void stout_smear_step(const double *d_U_in, double *d_U_out, const int X[4], double rho);

void apply_t_boundary_phase(const double *d_U_in, double *d_U_out, const int X[4], bool anti_periodic);

/*
 * Pull back traceless anti-Hermitian smeared momentum force d_mom10_smear (QUDA RECONSTRUCT_10)
 * through n_stout levels d_levels[0..n_stout] onto thin links, producing 18-double traceless
 * anti-Hermitian force d_F_thin_18 on d_levels[0].
 * Scratch buffers d_sigma_a, d_sigma_b, d_W must each hold at least 4*V*18 doubles on device.
 */
void stout_pullback_mom10(const double *const *d_levels, int n_stout,
                          const double *d_mom10_smear, double *d_F_thin_18,
                          double *d_sigma_a, double *d_sigma_b, double *d_W,
                          const int X[4], double rho);

/* Exact FP64 Symanzik gauge action on GPU MILC-ordered gauge field */
double symanzik_gauge_action(const double *d_U, const int X[4],
                             double beta, double c0, double c1,
                             double *plaq_out = nullptr, double *rect_out = nullptr);

/* Bit-exact sign flip of 10-real GPU momentum field (for reversibility tests) */
void negate_mom10(double *d_mom10, size_t n_links);

/* GPU SU(3) unitarity and determinant drift audit */
void check_su3_errors(const double *d_U, size_t n_links, double *max_u_err, double *max_det_err);

} // namespace path_a_gpu
