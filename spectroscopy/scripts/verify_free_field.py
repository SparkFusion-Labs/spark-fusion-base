#!/usr/bin/env python3
"""Exact 4D FFT verification of free Wilson fermion correlators (PP, AP, AA, VV, PP_p1)
in QUDA_KAPPA_NORMALIZATION + QUDA_DEGRAND_ROSSI_GAMMA_BASIS."""
import json
import numpy as np

L = 8
kappa = 0.12

# DeGrand-Rossi gamma matrices matching QUDA enum_quda.h
s1 = np.array([[0, 1], [1, 0]], dtype=complex)
s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
s3 = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)
Z2 = np.zeros((2, 2), dtype=complex)

def blk(A, B, C, D):
    return np.block([[A, B], [C, D]])

g1 = blk(Z2, 1j * s1, -1j * s1, Z2)
g2 = blk(Z2, -1j * s2, 1j * s2, Z2)
g3 = blk(Z2, 1j * s3, -1j * s3, Z2)
g4 = blk(Z2, I2, I2, Z2)
g5 = blk(I2, Z2, Z2, -I2)
gammas = [g1, g2, g3, g4]
I4 = np.eye(4, dtype=complex)

# Check QUDA Wilson operator convention:
# In QUDA_KAPPA_NORMALIZATION: M = 1 - kappa * D_slash
# where (D_slash psi)(x) = sum_mu [(1 - gamma_mu) U_mu(x) psi(x+mu) + (1 + gamma_mu) U_mu^dag(x-mu) psi(x-mu)]
# Wait: check sign of gamma_mu in QUDA Wilson dslash (1 - gamma_mu vs 1 + gamma_mu for +mu):
# Under Fourier psi(x) ~ exp(i p.x):
#   (1 - g_mu) e^{i p_mu} + (1 + g_mu) e^{-i p_mu} = 2 cos(p_mu) - 2 i g_mu sin(p_mu)
# So M(p) = (1 - 2*kappa*sum_mu cos(p_mu)) * I4 + 2*i*kappa * sum_mu g_mu sin(p_mu)
# (Or with opposite sign of i*g_mu*sin(p_mu) if QUDA uses (1 + g_mu) forward! We'll check both signs!)

ks = 2.0 * np.pi * np.arange(L) / L
for sign in [+1, -1]:
    S_p = np.zeros((L, L, L, L, 4, 4), dtype=complex)
    for ix, px in enumerate(ks):
        for iy, py in enumerate(ks):
            for iz, pz in enumerate(ks):
                for it, pt in enumerate(ks):
                    diag = 1.0 - 2.0 * kappa * (np.cos(px) + np.cos(py) + np.cos(pz) + np.cos(pt))
                    M = diag * I4 + sign * 2j * kappa * (
                        g1 * np.sin(px) + g2 * np.sin(py) + g3 * np.sin(pz) + g4 * np.sin(pt)
                    )
                    S_p[ix, iy, iz, it] = np.linalg.inv(M)

    # Inverse 4D FFT to position space S(x,y,z,t)
    S_x = np.fft.ifftn(S_p, axes=(0, 1, 2, 3))

    # 3 colors are identical diagonal copies -> multiply spin traces by N_c = 3
    Nc = 3.0
    C_PP = np.zeros(L)
    C_AP = np.zeros(L)
    C_AA = np.zeros(L)
    C_VV = np.zeros(L)
    C_PP_p1 = np.zeros(L)
    cosx = np.cos(2.0 * np.pi * np.arange(L) / L)

    Bk = [1j * g @ g5 for g in [g1, g2, g3]]

    for t in range(L):
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    S = S_x[x, y, z, t]
                    Sd = S.conj().T
                    pp = Nc * np.trace(S @ Sd).real
                    C_PP[t] += pp
                    C_AP[t] += -Nc * np.trace(g4 @ S @ Sd).real
                    C_AA[t] += Nc * np.trace(g4 @ S @ g4 @ Sd).real
                    C_VV[t] += (Nc / 3.0) * sum(np.trace(B @ S @ B @ Sd).real for B in Bk)
                    C_PP_p1[t] += pp * (cosx[x] + cosx[y] + cosx[z]) / 3.0

    with open("/home/vjordan/VibeLQCD/scale_and_pion/results/free_test.jsonl") as f:
        rec = json.loads(f.readline())

    print(f"=== Testing Fourier sign = {sign:+d} ===")
    for name, ref in [("C_PP", C_PP), ("C_AP", C_AP), ("C_AA", C_AA), ("C_VV", C_VV), ("C_PP_p1", C_PP_p1)]:
        got = np.array(rec[name])
        max_abs = np.max(np.abs(got - ref))
        max_rel = max_abs / max(1e-30, np.max(np.abs(ref)))
        print(f"  {name:8s}: max_abs={max_abs:.3e}  max_rel={max_rel:.3e}")
        if sign == +1 and name in ("C_PP", "C_AP"):
            print(f"    got[:5] = {got[:5]}")
            print(f"    ref[:5] = {ref[:5]}")
    # Check PCAC ratio on free field (t=2)
    got_pp = np.array(rec["C_PP"])
    got_ap = np.array(rec["C_AP"])
    dAP = 0.5 * (got_ap[3] - got_ap[1])
    m_pcac = dAP / (2.0 * got_pp[2])
    m0 = 0.5 / kappa - 4.0
    print(f"  Free PCAC check at t=2: d_t C_AP / (2 C_PP) = {m_pcac:+.6f}  (bare m0 = {m0:+.6f})")
