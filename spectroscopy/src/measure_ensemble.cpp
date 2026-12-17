#include <quda.h>
#include <comm_quda.h>
#include <host_utils.h>
#include <misc.h>
#include <omp.h>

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
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using cd = std::complex<double>;

static inline size_t site_eo_index(int x, int y, int z, int t, const int X[4], size_t Vh) {
  size_t lex = (size_t)x + (size_t)X[0] * ((size_t)y + (size_t)X[1] * ((size_t)z + (size_t)X[2] * (size_t)t));
  size_t parity = (size_t)((x + y + z + t) & 1);
  return parity * Vh + (lex >> 1);
}

static inline size_t spinor_idx(size_t site_eo, int s, int c) {
  return ((site_eo * 4 + (size_t)s) * 3 + (size_t)c);
}

// DeGrand-Rossi gamma matrices (matching QUDA_DEGRAND_ROSSI_GAMMA_BASIS in enum_quda.h):
// gam1 = ((0, i*s1), (-i*s1, 0))
// gam2 = ((0, -i*s2), (i*s2, 0))
// gam3 = ((0, i*s3), (-i*s3, 0))
// gam4 = ((0, I), (I, 0))
// gam5 = ((I, 0), (0, -I))
struct Gamma4 {
  cd e[4][4];
};

static Gamma4 make_gamma(int mu) {
  Gamma4 g{};
  const cd I(0.0, 1.0);
  const cd mI(0.0, -1.0);
  const cd ONE(1.0, 0.0);
  const cd mONE(-1.0, 0.0);
  if (mu == 1) {
    // s1 = ((0,1),(1,0)), i*s1 = ((0,i),(i,0))
    g.e[0][3] = I;  g.e[1][2] = I;
    g.e[2][1] = mI; g.e[3][0] = mI;
  } else if (mu == 2) {
    // s2 = ((0,-i),(i,0)), -i*s2 = ((0,-1),(1,0))
    g.e[0][3] = mONE; g.e[1][2] = ONE;
    g.e[2][1] = ONE;  g.e[3][0] = mONE;
  } else if (mu == 3) {
    // s3 = ((1,0),(0,-1)), i*s3 = ((i,0),(0,-i))
    g.e[0][2] = I;  g.e[1][3] = mI;
    g.e[2][0] = mI; g.e[3][1] = I;
  } else if (mu == 4) {
    g.e[0][2] = ONE; g.e[1][3] = ONE;
    g.e[2][0] = ONE; g.e[3][1] = ONE;
  } else if (mu == 5) {
    g.e[0][0] = ONE;  g.e[1][1] = ONE;
    g.e[2][2] = mONE; g.e[3][3] = mONE;
  }
  return g;
}

static Gamma4 gamma_mul(const Gamma4 &A, const Gamma4 &B) {
  Gamma4 C{};
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) {
      cd s(0.0, 0.0);
      for (int k = 0; k < 4; k++) s += A.e[i][k] * B.e[k][j];
      C.e[i][j] = s;
    }
  return C;
}

struct CorrelatorResult {
  std::string source_type;
  int origin[4] = {0, 0, 0, 0};
  int total_iters = 0;
  double max_true_res = 0.0;
  double elapsed_s = 0.0;
  std::vector<double> C_PP;       // Pseudoscalar-Pseudoscalar (pion), p=0
  std::vector<double> C_AP;       // Axial(4)-Pseudoscalar (PCAC), p=0
  std::vector<double> C_AA;       // Axial(4)-Axial(4), p=0
  std::vector<double> C_VV;       // Vector(k)-Vector(k) avg k=1..3 (rho), p=0
  std::vector<double> C_PP_p1;    // Pion at |p|=2*pi/L (averaged over 3 axes, valid for point src)
};

// Contract 12 propagator solutions M[src_sc][site_eo, s, c] -> correlators shifted by t0
static void contract_correlators(
    const std::vector<std::vector<double>> &sols,
    const int X[4],
    const int origin[4],
    double norm_factor,
    bool compute_p1,
    CorrelatorResult &res)
{
  const int Lx = X[0], Ly = X[1], Lz = X[2], Lt = X[3];
  const size_t V = (size_t)Lx * Ly * Lz * Lt;
  const size_t Vh = V / 2;

  res.C_PP.assign(Lt, 0.0);
  res.C_AP.assign(Lt, 0.0);
  res.C_AA.assign(Lt, 0.0);
  res.C_VV.assign(Lt, 0.0);
  res.C_PP_p1.assign(Lt, 0.0);

  // Precompute Hermitian matrices B_k = i * gamma_k * gamma_5 for k = 1,2,3
  // and gamma_4 for AP and AA
  Gamma4 g4 = make_gamma(4);
  Gamma4 g5 = make_gamma(5);
  Gamma4 Bk[3];
  for (int k = 0; k < 3; k++) {
    Gamma4 gk5 = gamma_mul(make_gamma(k + 1), g5);
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        Bk[k].e[i][j] = cd(0.0, 1.0) * gk5.e[i][j];
  }

  // Precompute cos(2*pi*(x - x0)/L) tables
  std::vector<double> cosx(Lx), cosy(Ly), cosz(Lz);
  for (int x = 0; x < Lx; x++) cosx[x] = std::cos(2.0 * M_PI * (double)(x - origin[0]) / (double)Lx);
  for (int y = 0; y < Ly; y++) cosy[y] = std::cos(2.0 * M_PI * (double)(y - origin[1]) / (double)Ly);
  for (int z = 0; z < Lz; z++) cosz[z] = std::cos(2.0 * M_PI * (double)(z - origin[2]) / (double)Lz);

#pragma omp parallel for schedule(static)
  for (int t = 0; t < Lt; t++) {
    int dt = (t - origin[3] + Lt) % Lt;
    double sum_pp = 0.0;
    double sum_ap = 0.0;
    double sum_aa = 0.0;
    double sum_vv = 0.0;
    double sum_pp_p1 = 0.0;

    for (int z = 0; z < Lz; z++) {
      for (int y = 0; y < Ly; y++) {
        for (int x = 0; x < Lx; x++) {
          size_t seo = site_eo_index(x, y, z, t, X, Vh);

          // Load 12x12 spin-color matrix M_{(s,c), (s0,c0)}
          // Actually compute spin-reduced A_{s1, s2} = sum_{c, s0, c0} M_{s1,c; s0,c0} * conj(M_{s2,c; s0,c0})
          // Wait: for PP and AP, we only need S * S^dag traced over color!
          // Let's load M[s][c][s0][c0] as compact 4x3x12:
          cd M[4][3][12];
          for (int sc0 = 0; sc0 < 12; sc0++) {
            const double *p = sols[sc0].data() + 24 * seo;
            for (int s = 0; s < 4; s++) {
              for (int c = 0; c < 3; c++) {
                size_t idx = (size_t)(s * 3 + c) * 2;
                M[s][c][sc0] = cd(p[idx], p[idx + 1]);
              }
            }
          }

          // 1) PP = Tr(M M^dag) = sum_{s,c,sc0} |M_{s,c,sc0}|^2
          // 2) AP = -Tr(gamma_4 M M^dag)  (sign verified via free-field PCAC!)
          //    Notice: Tr(gamma_4 M M^dag) = sum_{s1,s2} (gamma_4)_{s1,s2} * sum_{c,sc0} M_{s2,c,sc0} conj(M_{s1,c,sc0})
          //    In DeGrand-Rossi basis, gamma_4 swaps s=0<->2 and s=1<->3!
          //    So Tr(gamma_4 M M^dag) = 2 * Re sum_{c,sc0} (M[2][c][sc0]*conj(M[0][c][sc0]) + M[3][c][sc0]*conj(M[1][c][sc0]))
          double loc_pp = 0.0;
          double loc_ap_tr = 0.0;
          for (int s = 0; s < 4; s++)
            for (int c = 0; c < 3; c++)
              for (int sc0 = 0; sc0 < 12; sc0++)
                loc_pp += std::norm(M[s][c][sc0]);

          for (int c = 0; c < 3; c++) {
            for (int sc0 = 0; sc0 < 12; sc0++) {
              loc_ap_tr += 2.0 * (M[2][c][sc0] * std::conj(M[0][c][sc0]) +
                                  M[3][c][sc0] * std::conj(M[1][c][sc0])).real();
            }
          }
          sum_pp += loc_pp;
          sum_ap += (-loc_ap_tr);
          if (compute_p1) {
            double cavg = (cosx[x] + cosy[y] + cosz[z]) / 3.0;
            sum_pp_p1 += loc_pp * cavg;
          }

          // 3) AA = Tr(gamma_4 M gamma_4 M^dag)
          //    = sum_{s,c,s0,c0} (gamma_4 M)_{s,c,s0,c0} * conj((M gamma_4)_{s,c,s0,c0})
          //    In DeGrand-Rossi, gamma_4 maps s -> s^2 (0<->2, 1<->3)
          double loc_aa = 0.0;
          for (int s = 0; s < 4; s++) {
            int sg4 = s ^ 2;
            for (int c = 0; c < 3; c++) {
              for (int s0 = 0; s0 < 4; s0++) {
                int s0g4 = s0 ^ 2;
                for (int c0 = 0; c0 < 3; c0++) {
                  loc_aa += (M[sg4][c][s0 * 3 + c0] * std::conj(M[s][c][s0g4 * 3 + c0])).real();
                }
              }
            }
          }
          sum_aa += loc_aa;

          // 4) VV = (1/3) sum_{k=1..3} Tr(B_k M B_k M^dag) where B_k = i * gamma_k * gamma_5 (Hermitian)
          //    Note: each row of B_k has only 1 nonzero entry!
          //    Let's do general sparse loop over the 1 nonzero entry per row of B_k:
          //    Actually B_k has exact monomial structure:
          //    k=0 (B1 = i*g1*g5): g1*g5 = ((0,-i*s1),(-i*s1,0)) => i*g1*g5 = ((0, s1),(s1, 0))
          //      row 0->col 3 (+1), row 1->col 2 (+1), row 2->col 1 (+1), row 3->col 0 (+1)
          //    k=1 (B2 = i*g2*g5): g2*g5 = ((0,i*s2),(i*s2,0)) => i*g2*g5 = ((0,-s2),(-s2,0))
          //      row 0->col 3 (+i), row 1->col 2 (-i), row 2->col 1 (+i), row 3->col 0 (-i)
          //    k=2 (B3 = i*g3*g5): g3*g5 = ((0,-i*s3),(-i*s3,0)) => i*g3*g5 = ((0, s3),(s3, 0))
          //      row 0->col 2 (+1), row 1->col 3 (-1), row 2->col 0 (+1), row 3->col 1 (-1)
          //    Let's verify using Bk[k] directly via exact 1-nonzero map!
          static const int perm[3][4] = {
            {3, 2, 1, 0},
            {3, 2, 1, 0},
            {2, 3, 0, 1}
          };
          static const cd val[3][4] = {
            {cd(1,0), cd(1,0), cd(1,0), cd(1,0)},
            {cd(0,1), cd(0,-1), cd(0,1), cd(0,-1)},
            {cd(1,0), cd(-1,0), cd(1,0), cd(-1,0)}
          };
          double loc_vv = 0.0;
          for (int k = 0; k < 3; k++) {
            for (int s = 0; s < 4; s++) {
              int sp = perm[k][s];
              cd vs = val[k][s];
              for (int s0 = 0; s0 < 4; s0++) {
                int s0p = perm[k][s0];
                cd factor = vs * val[k][s0]; // Tr(B_k M B_k M^dag), B_k Hermitian
                for (int c = 0; c < 3; c++) {
                  for (int c0 = 0; c0 < 3; c0++) {
                    loc_vv += (factor * M[sp][c][s0 * 3 + c0] * std::conj(M[s][c][s0p * 3 + c0])).real();
                  }
                }
              }
            }
          }
          sum_vv += loc_vv / 3.0;
        }
      }
    }
    res.C_PP[dt] = sum_pp * norm_factor;
    res.C_AP[dt] = sum_ap * norm_factor;
    res.C_AA[dt] = sum_aa * norm_factor;
    res.C_VV[dt] = sum_vv * norm_factor;
    res.C_PP_p1[dt] = sum_pp_p1 * norm_factor;
  }
}

static bool load_raw_gauge(const std::string &path, std::vector<double> &buf, size_t expected_bytes) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
    return false;
  }
  fseek(f, 0, SEEK_END);
  long fsize = ftell(f);
  fseek(f, 0, SEEK_SET);
  if ((size_t)fsize != expected_bytes) {
    fprintf(stderr, "ERROR: file %s size %ld != expected %zu\n", path.c_str(), fsize, expected_bytes);
    fclose(f);
    return false;
  }
  size_t nread = fread(buf.data(), 1, expected_bytes, f);
  fclose(f);
  return nread == expected_bytes;
}

static void init_unit_gauge(std::vector<double> &buf, size_t V) {
  std::fill(buf.begin(), buf.end(), 0.0);
  for (size_t idx = 0; idx < 4 * V; idx++) {
    double *m = buf.data() + 18 * idx;
    m[0] = 1.0;   // (0,0).re
    m[8] = 1.0;   // (1,1).re
    m[16] = 1.0;  // (2,2).re
  }
}

static void run_meson_source(
    const int X[4],
    double kappa,
    double tol,
    int maxiter,
    const std::string &source_type,
    const int origin[4],
    uint64_t rng_seed,
    QudaInvertParam &ip_bicg,
    QudaInvertParam &ip_cg,
    CorrelatorResult &out)
{
  const int Lx = X[0], Ly = X[1], Lz = X[2], Lt = X[3];
  const size_t V = (size_t)Lx * Ly * Lz * Lt;
  const size_t Vh = V / 2;
  const size_t spinor_doubles = V * 24;

  out.source_type = source_type;
  for (int d = 0; d < 4; d++) out.origin[d] = origin[d];
  out.total_iters = 0;
  out.max_true_res = 0.0;

  // Generate Z4 phases on time slice origin[3] if z4wall
  std::vector<cd> z4_slice;
  if (source_type == "z4wall") {
    size_t V3 = (size_t)Lx * Ly * Lz;
    z4_slice.resize(V3);
    std::mt19937_64 rng(rng_seed);
    static const cd Z4[4] = {cd(1.0, 0.0), cd(-1.0, 0.0), cd(0.0, 1.0), cd(0.0, -1.0)};
    for (size_t i = 0; i < V3; i++) z4_slice[i] = Z4[rng() & 3ULL];
  }

  std::vector<double> h_src(spinor_doubles, 0.0);
  std::vector<std::vector<double>> sols(12, std::vector<double>(spinor_doubles, 0.0));

  auto t0 = std::chrono::steady_clock::now();

  for (int s0 = 0; s0 < 4; s0++) {
    for (int c0 = 0; c0 < 3; c0++) {
      int sc0 = s0 * 3 + c0;
      std::fill(h_src.begin(), h_src.end(), 0.0);

      if (source_type == "point") {
        size_t seo = site_eo_index(origin[0], origin[1], origin[2], origin[3], X, Vh);
        size_t idx = spinor_idx(seo, s0, c0);
        h_src[2 * idx] = 1.0;
        h_src[2 * idx + 1] = 0.0;
      } else if (source_type == "z4wall") {
        int t = origin[3];
        for (int z = 0; z < Lz; z++) {
          for (int y = 0; y < Ly; y++) {
            for (int x = 0; x < Lx; x++) {
              size_t seo = site_eo_index(x, y, z, t, X, Vh);
              size_t i3 = (size_t)x + (size_t)Lx * ((size_t)y + (size_t)Ly * (size_t)z);
              size_t idx = spinor_idx(seo, s0, c0);
              h_src[2 * idx] = z4_slice[i3].real();
              h_src[2 * idx + 1] = z4_slice[i3].imag();
            }
          }
        }
      }

      std::fill(sols[sc0].begin(), sols[sc0].end(), 0.0);
      QudaInvertParam ip = ip_bicg;
      ip.iter = 0;
      ip.true_res[0] = 1.0;
      invertQuda(sols[sc0].data(), h_src.data(), &ip);

      // Fallback to CG if BiCGStab did not reach tolerance
      if (!std::isfinite(ip.true_res[0]) || ip.true_res[0] > 10.0 * tol) {
        fprintf(stderr, "WARN: BiCGStab sc0=%d true_res=%.3e (iters=%d); falling back to CG\n",
                sc0, ip.true_res[0], ip.iter);
        std::fill(sols[sc0].begin(), sols[sc0].end(), 0.0);
        QudaInvertParam ip2 = ip_cg;
        ip2.iter = 0;
        ip2.true_res[0] = 1.0;
        invertQuda(sols[sc0].data(), h_src.data(), &ip2);
        out.total_iters += ip2.iter;
        if (ip2.true_res[0] > out.max_true_res) out.max_true_res = ip2.true_res[0];
      } else {
        out.total_iters += ip.iter;
        if (ip.true_res[0] > out.max_true_res) out.max_true_res = ip.true_res[0];
      }
    }
  }

  double norm_factor = (source_type == "z4wall") ? (1.0 / (double)((size_t)Lx * Ly * Lz)) : 1.0;
  bool compute_p1 = (source_type == "point");
  contract_correlators(sols, X, origin, norm_factor, compute_p1, out);

  auto t1 = std::chrono::steady_clock::now();
  out.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
}

static void write_double_vec_json(std::ostringstream &os, const std::vector<double> &v) {
  os << "[";
  for (size_t i = 0; i < v.size(); i++) {
    if (i > 0) os << ",";
    os << std::setprecision(15) << v[i];
  }
  os << "]";
}

int main(int argc, char **argv) {
  int Lx = 32, Ly = 32, Lz = 32, Lt = 32;
  std::string mode = "measure"; // measure | free
  std::string config_path;
  std::string config_list_path;
  bool do_wflow = false;
  bool do_pion = false;
  bool wflow_rect = false;
  bool skip_existing = false;
  double wflow_eps = 0.01;
  double wflow_tmax = 6.0;
  double wflow_meas_dt = 0.05;
  int wflow_rk = 3;
  std::string wflow_type = "wilson"; // wilson | symanzik
  double kappa = 0.156;
  std::string t_boundary_str = "periodic";
  double tol = 1e-10;
  int maxiter = 4000;
  std::string source_type = "z4wall"; // point | z4wall | both
  int n_sources = 1;
  uint64_t seed = 20261217ULL;
  std::string wflow_out = "wflow.jsonl";
  std::string pion_out = "pion.jsonl";
  int device_id = 0;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); exit(1); }
      return argv[++i];
    };
    if (a == "--xdim") Lx = std::stoi(next());
    else if (a == "--ydim") Ly = std::stoi(next());
    else if (a == "--zdim") Lz = std::stoi(next());
    else if (a == "--tdim") Lt = std::stoi(next());
    else if (a == "--mode") mode = next();
    else if (a == "--config") config_path = next();
    else if (a == "--config-list") config_list_path = next();
    else if (a == "--do-wflow") do_wflow = true;
    else if (a == "--do-pion") do_pion = true;
    else if (a == "--wflow-rect") wflow_rect = true;
    else if (a == "--skip-existing") skip_existing = true;
    else if (a == "--wflow-eps") wflow_eps = std::stod(next());
    else if (a == "--wflow-tmax") wflow_tmax = std::stod(next());
    else if (a == "--wflow-meas-dt") wflow_meas_dt = std::stod(next());
    else if (a == "--wflow-rk") wflow_rk = std::stoi(next());
    else if (a == "--wflow-type") wflow_type = next();
    else if (a == "--kappa") kappa = std::stod(next());
    else if (a == "--t-boundary") t_boundary_str = next();
    else if (a == "--tol") tol = std::stod(next());
    else if (a == "--maxiter") maxiter = std::stoi(next());
    else if (a == "--source-type") source_type = next();
    else if (a == "--n-sources") n_sources = std::stoi(next());
    else if (a == "--seed") seed = std::stoull(next());
    else if (a == "--wflow-out") wflow_out = next();
    else if (a == "--pion-out") pion_out = next();
    else if (a == "--device") device_id = std::stoi(next());
    else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
  }

  // Verify Bk matrices against make_gamma at startup!
  {
    Gamma4 g5 = make_gamma(5);
    static const int perm[3][4] = {{3, 2, 1, 0}, {3, 2, 1, 0}, {2, 3, 0, 1}};
    static const cd val[3][4] = {
      {cd(1,0), cd(1,0), cd(1,0), cd(1,0)},
      {cd(0,1), cd(0,-1), cd(0,1), cd(0,-1)},
      {cd(1,0), cd(-1,0), cd(1,0), cd(-1,0)}
    };
    for (int k = 0; k < 3; k++) {
      Gamma4 gk5 = gamma_mul(make_gamma(k + 1), g5);
      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          cd expected = cd(0.0, 1.0) * gk5.e[i][j];
          cd got = (j == perm[k][i]) ? val[k][i] : cd(0.0, 0.0);
          if (std::abs(expected - got) > 1e-12) {
            fprintf(stderr, "FATAL: B_%d[%d][%d] mismatch! expected=(%.1f,%.1f) got=(%.1f,%.1f)\n",
                    k + 1, i, j, expected.real(), expected.imag(), got.real(), got.imag());
            return 1;
          }
        }
      }
    }
    // Check g4^2 = I, g5^2 = I, g4*g5 = -g5*g4
    Gamma4 g4 = make_gamma(4);
    Gamma4 g45 = gamma_mul(g4, g5), g54 = gamma_mul(g5, g4);
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        if (std::abs(g45.e[i][j] + g54.e[i][j]) > 1e-12) {
          fprintf(stderr, "FATAL: gamma4/gamma5 anticommutation failed!\n");
          return 1;
        }
  }

  // Build config job list
  struct Job {
    std::string chain_id;
    int trajectory;
    std::string path;
    double expected_plaq;
  };
  std::vector<Job> jobs;
  if (mode == "free") {
    jobs.push_back({"free", 0, "UNIT_GAUGE", 1.0});
  } else if (!config_path.empty()) {
    jobs.push_back({"single", 0, config_path, -1.0});
  } else if (!config_list_path.empty()) {
    std::ifstream ifs(config_list_path);
    if (!ifs) { fprintf(stderr, "ERROR: cannot open config list %s\n", config_list_path.c_str()); return 1; }
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream iss(line);
      Job j;
      j.expected_plaq = -1.0;
      if (iss >> j.chain_id >> j.trajectory >> j.path) {
        double ep;
        if (iss >> ep) j.expected_plaq = ep;
        jobs.push_back(j);
      }
    }
  } else {
    fprintf(stderr, "ERROR: specify --mode free, --config, or --config-list\n");
    return 1;
  }

  printf("measure_ensemble: lattice=%dx%dx%dx%d jobs=%zu do_wflow=%d do_pion=%d\n",
         Lx, Ly, Lz, Lt, jobs.size(), (int)do_wflow, (int)do_pion);
  fflush(stdout);

  // Initialize QUDA
  int grid[4] = {1, 1, 1, 1};
  initCommsGridQuda(4, grid, nullptr, nullptr);
  initQuda(device_id);
  setVerbosityQuda(QUDA_SILENT, "", stdout);

  const int X[4] = {Lx, Ly, Lz, Lt};
  const size_t V = (size_t)Lx * Ly * Lz * Lt;
  const size_t gauge_doubles = 4 * V * 18;
  const size_t gauge_bytes = gauge_doubles * sizeof(double);

  bool anti_periodic = (t_boundary_str == "antiperiodic");

  QudaGaugeParam gp = newQudaGaugeParam();
  gp.X[0] = Lx; gp.X[1] = Ly; gp.X[2] = Lz; gp.X[3] = Lt;
  gp.anisotropy = 1.0;
  gp.type = QUDA_WILSON_LINKS;
  gp.gauge_order = QUDA_QDP_GAUGE_ORDER;
  gp.t_boundary = anti_periodic ? QUDA_ANTI_PERIODIC_T : QUDA_PERIODIC_T;
  gp.cpu_prec = QUDA_DOUBLE_PRECISION;
  gp.cuda_prec = QUDA_DOUBLE_PRECISION;
  gp.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
  gp.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
  gp.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
  gp.cuda_prec_refinement_sloppy = QUDA_SINGLE_PRECISION;
  gp.reconstruct = QUDA_RECONSTRUCT_NO;
  gp.reconstruct_sloppy = QUDA_RECONSTRUCT_12;
  gp.reconstruct_precondition = QUDA_RECONSTRUCT_12;
  gp.reconstruct_eigensolver = QUDA_RECONSTRUCT_NO;
  gp.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_12;
  gp.gauge_fix = QUDA_GAUGE_FIXED_NO;
  gp.ga_pad = 0;
  gp.use_resident_gauge = 0;
  gp.make_resident_gauge = 1;

  auto make_inv_param = [&](QudaInverterType itype, QudaSolveType stype) {
    QudaInvertParam ip = newQudaInvertParam();
    ip.dslash_type = QUDA_WILSON_DSLASH;
    ip.inv_type = itype;
    ip.solve_type = stype;
    ip.solution_type = QUDA_MAT_SOLUTION;
    ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
    ip.mass_normalization = QUDA_KAPPA_NORMALIZATION;
    ip.solver_normalization = QUDA_DEFAULT_NORMALIZATION;
    ip.dagger = QUDA_DAG_NO;
    ip.kappa = kappa;
    ip.mass = 0.5 / kappa - 4.0;
    ip.clover_csw = 0.0;
    ip.clover_coeff = 0.0;
    ip.cpu_prec = QUDA_DOUBLE_PRECISION;
    ip.cuda_prec = QUDA_DOUBLE_PRECISION;
    ip.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
    ip.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
    ip.cuda_prec_refinement_sloppy = QUDA_SINGLE_PRECISION;
    ip.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
    ip.preserve_source = QUDA_PRESERVE_SOURCE_YES;
    ip.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    ip.dirac_order = QUDA_DIRAC_ORDER;
    ip.input_location = QUDA_CPU_FIELD_LOCATION;
    ip.output_location = QUDA_CPU_FIELD_LOCATION;
    ip.tol = tol;
    ip.tol_restart = 5e3 * tol;
    ip.maxiter = maxiter;
    ip.reliable_delta = 0.1;
    ip.use_sloppy_partial_accumulator = 0;
    ip.solution_accumulator_pipeline = 0;
    ip.pipeline = 0;
    ip.compute_true_res = 1;
    ip.verbosity = QUDA_SILENT;
    ip.Ls = 1;
    ip.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    return ip;
  };

  QudaInvertParam ip_bicg = make_inv_param(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE);
  QudaInvertParam ip_cg   = make_inv_param(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE);

  std::vector<double> gauge_buf(gauge_doubles);
  void *gauge_ptrs[4];
  for (int d = 0; d < 4; d++) gauge_ptrs[d] = gauge_buf.data() + (size_t)d * V * 18;

  std::ofstream wf_ofs, pi_ofs;
  if (do_wflow) {
    wf_ofs.open(wflow_out, std::ios::app);
    if (!wf_ofs) { fprintf(stderr, "ERROR: cannot open %s\n", wflow_out.c_str()); return 1; }
  }
  if (do_pion) {
    pi_ofs.open(pion_out, std::ios::app);
    if (!pi_ofs) { fprintf(stderr, "ERROR: cannot open %s\n", pion_out.c_str()); return 1; }
  }

  // Parse existing (chain_id, trajectory) keys if --skip-existing is set
  auto load_done_keys = [](const std::string &path) {
    std::set<std::pair<std::string, int>> keys;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
      auto p1 = line.find("\"chain_id\":\"");
      auto p2 = line.find("\"trajectory\":");
      if (p1 == std::string::npos || p2 == std::string::npos) continue;
      p1 += 12;
      auto e1 = line.find("\"", p1);
      if (e1 == std::string::npos) continue;
      std::string cid = line.substr(p1, e1 - p1);
      p2 += 13;
      int tr = std::atoi(line.c_str() + p2);
      keys.insert({cid, tr});
    }
    return keys;
  };
  std::set<std::pair<std::string, int>> done_wflow, done_pion;
  if (skip_existing) {
    if (do_wflow) done_wflow = load_done_keys(wflow_out);
    if (do_pion) done_pion = load_done_keys(pion_out);
    printf("skip-existing: already done wflow=%zu pion=%zu\n", done_wflow.size(), done_pion.size());
  }

  for (size_t ji = 0; ji < jobs.size(); ji++) {
    const Job &job = jobs[ji];
    bool run_this_pion = do_pion && !(skip_existing && done_pion.count({job.chain_id, job.trajectory}));
    bool run_this_wflow = do_wflow && !(skip_existing && done_wflow.count({job.chain_id, job.trajectory}));
    if (!run_this_pion && !run_this_wflow) continue;

    if (mode == "free") {
      init_unit_gauge(gauge_buf, V);
    } else {
      if (!load_raw_gauge(job.path, gauge_buf, gauge_bytes)) return 1;
    }

    freeGaugeSmearedQuda();
    freeGaugeQuda();
    loadGaugeQuda(gauge_ptrs, &gp);

    double plaq0[3] = {0.0, 0.0, 0.0};
    plaqQuda(plaq0);
    if (job.expected_plaq > 0.0 && std::fabs(plaq0[0] - job.expected_plaq) > 1e-10) {
      fprintf(stderr, "FATAL: plaquette mismatch on %s! got=%.15f expected=%.15f\n",
              job.path.c_str(), plaq0[0], job.expected_plaq);
      return 1;
    }

    printf("[%zu/%zu] %s traj=%d plaq=%.10f\n", ji + 1, jobs.size(), job.chain_id.c_str(), job.trajectory, plaq0[0]);
    fflush(stdout);

    // Run pion spectroscopy BEFORE Wilson flow (on unflowed resident gauge!)
    if (run_this_pion) {
      // Deterministic per-config RNG from seed + hash(chain_id) + trajectory
      uint64_t h = seed ^ ((uint64_t)job.trajectory * 0x9e3779b97f4a7c15ULL);
      for (char ch : job.chain_id) h = h * 1315423911ULL + (uint64_t)(unsigned char)ch;
      std::mt19937_64 cfg_rng(h);

      std::vector<std::string> stypes;
      if (source_type == "both") { stypes.push_back("point"); stypes.push_back("z4wall"); }
      else stypes.push_back(source_type);

      // Base random origin for this config
      int base_orig[4] = {0, 0, 0, 0};
      if (mode != "free") {
        base_orig[0] = (int)(cfg_rng() % (uint64_t)Lx);
        base_orig[1] = (int)(cfg_rng() % (uint64_t)Ly);
        base_orig[2] = (int)(cfg_rng() % (uint64_t)Lz);
        base_orig[3] = (int)(cfg_rng() % (uint64_t)Lt);
      }

      for (const std::string &st : stypes) {
        for (int isrc = 0; isrc < n_sources; isrc++) {
          int orig[4];
          if (isrc == 0) {
            for (int d = 0; d < 4; d++) orig[d] = base_orig[d];
          } else {
            // Evenly spaced time slices for variance reduction + random spatial coords
            orig[0] = (int)(cfg_rng() % (uint64_t)Lx);
            orig[1] = (int)(cfg_rng() % (uint64_t)Ly);
            orig[2] = (int)(cfg_rng() % (uint64_t)Lz);
            orig[3] = (base_orig[3] + (isrc * Lt) / n_sources) % Lt;
          }
          uint64_t src_seed = cfg_rng();
          CorrelatorResult cres;
          run_meson_source(X, kappa, tol, maxiter, st, orig, src_seed, ip_bicg, ip_cg, cres);

          std::ostringstream os;
          os << std::setprecision(15)
             << "{\"chain_id\":\"" << job.chain_id << "\","
             << "\"trajectory\":" << job.trajectory << ","
             << "\"config_path\":\"" << job.path << "\","
             << "\"plaq\":" << plaq0[0] << ","
             << "\"kappa\":" << kappa << ","
             << "\"t_boundary\":\"" << t_boundary_str << "\","
             << "\"source_type\":\"" << st << "\","
             << "\"source_index\":" << isrc << ","
             << "\"origin\":[" << orig[0] << "," << orig[1] << "," << orig[2] << "," << orig[3] << "],"
             << "\"total_iters\":" << cres.total_iters << ","
             << "\"max_true_res\":" << cres.max_true_res << ","
             << "\"elapsed_s\":" << cres.elapsed_s << ","
             << "\"C_PP\":"; write_double_vec_json(os, cres.C_PP);
          os << ",\"C_AP\":"; write_double_vec_json(os, cres.C_AP);
          os << ",\"C_AA\":"; write_double_vec_json(os, cres.C_AA);
          os << ",\"C_VV\":"; write_double_vec_json(os, cres.C_VV);
          if (st == "point") {
            os << ",\"C_PP_p1\":"; write_double_vec_json(os, cres.C_PP_p1);
          }
          os << "}\n";
          pi_ofs << os.str();
          pi_ofs.flush();

          printf("  PION [%s src=%d t0=%d] iters=%d max_res=%.2e t=%.2fs C_PP(0)=%.4e C_PP(%d)=%.4e C_PP(%d)=%.4e\n",
                 st.c_str(), isrc, orig[3], cres.total_iters, cres.max_true_res, cres.elapsed_s,
                 cres.C_PP[0], Lt / 4, cres.C_PP[Lt / 4], Lt / 2, cres.C_PP[Lt / 2]);
          fflush(stdout);
        }
      }
    }

    // Run Wilson / Symanzik Gradient Flow
    if (run_this_wflow) {
      unsigned int n_steps = (unsigned int)std::llround(wflow_tmax / wflow_eps);
      unsigned int meas_interval = std::max(1U, (unsigned int)std::llround(wflow_meas_dt / wflow_eps));
      // Ensure n_steps is a multiple of meas_interval
      if (n_steps % meas_interval != 0) n_steps = ((n_steps / meas_interval) + 1) * meas_interval;
      unsigned int n_meas = n_steps / meas_interval + 1;

      QudaGaugeSmearParam sp = newQudaGaugeSmearParam();
      sp.n_steps = n_steps;
      sp.epsilon = wflow_eps;
      sp.smear_anisotropy = 1.0;
      sp.rk_order = (unsigned int)wflow_rk;
      sp.meas_interval = meas_interval;
      sp.smear_type = (wflow_type == "symanzik") ? QUDA_GAUGE_SMEAR_SYMANZIK_FLOW : QUDA_GAUGE_SMEAR_WILSON_FLOW;
      sp.restart = QUDA_BOOLEAN_FALSE;
      sp.t0 = 0.0;
      sp.dir_ignore = -1;

      std::vector<QudaGaugeObservableParam> obs(n_meas);
      for (unsigned int m = 0; m < n_meas; m++) {
        obs[m] = newQudaGaugeObservableParam();
        obs[m].su_project = QUDA_BOOLEAN_FALSE;
        obs[m].compute_plaquette = QUDA_BOOLEAN_TRUE;
        obs[m].compute_rectangle = wflow_rect ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
        obs[m].compute_polyakov_loop = QUDA_BOOLEAN_FALSE;
        obs[m].compute_qcharge = QUDA_BOOLEAN_TRUE;
        obs[m].compute_qcharge_density = QUDA_BOOLEAN_FALSE;
        obs[m].compute_gauge_loop_trace = QUDA_BOOLEAN_FALSE;
        obs[m].remove_staggered_phase = QUDA_BOOLEAN_FALSE;
      }

      auto t0 = std::chrono::steady_clock::now();
      performWFlowQuda(&sp, obs.data());
      auto t1 = std::chrono::steady_clock::now();
      double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
      freeGaugeSmearedQuda();

      std::vector<double> t_arr(n_meas), E_clov(n_meas), E_clov_s(n_meas), E_clov_t(n_meas);
      std::vector<double> E_plaq(n_meas), plaq_arr(n_meas), rect_arr(n_meas), q_arr(n_meas);
      for (unsigned int m = 0; m < n_meas; m++) {
        t_arr[m] = (double)(m * meas_interval) * wflow_eps;
        E_clov[m] = obs[m].energy[0];
        E_clov_s[m] = obs[m].energy[1];
        E_clov_t[m] = obs[m].energy[2];
        E_plaq[m] = 36.0 * (1.0 - obs[m].plaquette[0]);
        plaq_arr[m] = obs[m].plaquette[0];
        rect_arr[m] = obs[m].rectangle[0];
        q_arr[m] = obs[m].qcharge;
      }

      // Quick inline diagnostic: find approximate t0 crossing (t^2 E_clov = 0.3)
      double t0_approx = -1.0;
      for (unsigned int m = 1; m < n_meas; m++) {
        double y0 = t_arr[m - 1] * t_arr[m - 1] * E_clov[m - 1];
        double y1 = t_arr[m] * t_arr[m] * E_clov[m];
        if (y0 <= 0.3 && y1 >= 0.3 && y1 > y0) {
          t0_approx = t_arr[m - 1] + (0.3 - y0) / (y1 - y0) * (t_arr[m] - t_arr[m - 1]);
          break;
        }
      }

      std::ostringstream os;
      os << std::setprecision(15)
         << "{\"chain_id\":\"" << job.chain_id << "\","
         << "\"trajectory\":" << job.trajectory << ","
         << "\"config_path\":\"" << job.path << "\","
         << "\"plaq\":" << plaq0[0] << ","
         << "\"wflow_type\":\"" << wflow_type << "\","
         << "\"eps\":" << wflow_eps << ","
         << "\"rk_order\":" << wflow_rk << ","
         << "\"elapsed_s\":" << elapsed_s << ","
         << "\"t\":"; write_double_vec_json(os, t_arr);
      os << ",\"E_clov\":"; write_double_vec_json(os, E_clov);
      os << ",\"E_clov_s\":"; write_double_vec_json(os, E_clov_s);
      os << ",\"E_clov_t\":"; write_double_vec_json(os, E_clov_t);
      os << ",\"E_plaq\":"; write_double_vec_json(os, E_plaq);
      os << ",\"plaq_t\":"; write_double_vec_json(os, plaq_arr);
      os << ",\"rect_t\":"; write_double_vec_json(os, rect_arr);
      os << ",\"qcharge\":"; write_double_vec_json(os, q_arr);
      os << "}\n";
      wf_ofs << os.str();
      wf_ofs.flush();

      printf("  WFLOW [%s eps=%.4f rk=%d] steps=%u t=%.2fs t0_approx=%.4f Q(tmax)=%+.3f t^2*E_clov(tmax)=%.4f\n",
             wflow_type.c_str(), wflow_eps, wflow_rk, n_steps, elapsed_s, t0_approx,
             q_arr.back(), t_arr.back() * t_arr.back() * E_clov.back());
      fflush(stdout);
    }
  }

  freeGaugeSmearedQuda();
  freeGaugeQuda();
  endQuda();
  finalizeComms();
  return 0;
}
