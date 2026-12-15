"""
Verified common reference solvers for Kirchhoff plate bending (SSSS & FFFF, rectangular a x b).
Material/loading scales match the manuscript: E=200e9, nu=0.3, h=0.01, q0=1000.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

E_DEFAULT = 200e9
NU_DEFAULT = 0.3
THICK_DEFAULT = 0.01
Q0_DEFAULT = 1000.0


def plate_rigidity(E=E_DEFAULT, nu=NU_DEFAULT, h=THICK_DEFAULT):
    return E * (h ** 3) / (12.0 * (1.0 - nu ** 2))


def load_pattern(name, X, Y, a=1.0, b=1.0):
    xi = X / a
    eta = Y / b
    if name == "sinusoidal":
        return np.sin(np.pi * xi) * np.sin(np.pi * eta)
    if name == "uniform":
        return np.ones_like(xi)
    if name == "hydrostatic":
        return xi.copy()
    if name == "triangular":
        return 2.0 * np.minimum(xi, 1.0 - xi)
    if name == "patch":
        wx = np.where(
            (xi > 0.3 + 1e-12) & (xi < 0.7 - 1e-12),
            1.0,
            np.where((np.abs(xi - 0.3) <= 1e-12) | (np.abs(xi - 0.7) <= 1e-12), 0.5, 0.0),
        )
        wy = np.where(
            (eta > 0.3 + 1e-12) & (eta < 0.7 - 1e-12),
            1.0,
            np.where((np.abs(eta - 0.3) <= 1e-12) | (np.abs(eta - 0.7) <= 1e-12), 0.5, 0.0),
        )
        return wx * wy
    raise ValueError(f"Unknown load: {name}")


def solve_ssss_navier(load_name, a=1.0, b=1.0, N_terms=300, nx=51, ny=51,
                      E=E_DEFAULT, nu=NU_DEFAULT, h=THICK_DEFAULT, q0=Q0_DEFAULT):
    D = plate_rigidity(E, nu, h)
    m = np.arange(1, N_terms + 1, dtype=np.float64)[:, None]
    n = np.arange(1, N_terms + 1, dtype=np.float64)[None, :]

    Ix_const = np.where(m % 2 == 1, 2.0 / (m * np.pi), 0.0)
    Iy_const = np.where(n % 2 == 1, 2.0 / (n * np.pi), 0.0)

    if load_name == "sinusoidal":
        q_mn = np.zeros((N_terms, N_terms))
        q_mn[0, 0] = 1.0
    elif load_name == "uniform":
        q_mn = 4.0 * Ix_const * Iy_const
    elif load_name == "hydrostatic":
        Ix_hydro = -((-1.0) ** m) / (m * np.pi)
        q_mn = 4.0 * Ix_hydro * Iy_const
    elif load_name == "triangular":
        Ix_tri = np.where(m % 2 == 1, 4.0 * np.sin(0.5 * np.pi * m) / ((m * np.pi) ** 2), 0.0)
        q_mn = 4.0 * Ix_tri * Iy_const
    elif load_name == "patch":
        Ix_p = (np.cos(0.3 * m * np.pi) - np.cos(0.7 * m * np.pi)) / (m * np.pi)
        Iy_p = (np.cos(0.3 * n * np.pi) - np.cos(0.7 * n * np.pi)) / (n * np.pi)
        q_mn = 4.0 * Ix_p * Iy_p
    else:
        raise ValueError(f"Unknown load: {load_name}")

    # Dimensional Navier deflection coefficients
    denom = D * (np.pi ** 4) * (((m / a) ** 2 + (n / b) ** 2) ** 2)
    w_mn = (q0 * q_mn) / denom

    xe = np.linspace(0.0, a, nx)
    ye = np.linspace(0.0, b, ny)
    sx = np.sin(np.outer(np.arange(1, N_terms + 1), np.pi * xe / a))  # (M, nx)
    cx = np.cos(np.outer(np.arange(1, N_terms + 1), np.pi * xe / a))
    sy = np.sin(np.outer(np.arange(1, N_terms + 1), np.pi * ye / b))  # (N, ny)
    cy = np.cos(np.outer(np.arange(1, N_terms + 1), np.pi * ye / b))

    # Row=y, Col=x: W[j, i] = sum_{m,n} w_mn[m,n] sx[m,i] sy[n,j] = sy.T @ w_mn.T @ sx
    W = sy.T @ w_mn.T @ sx
    w_xx = sy.T @ (-((m * np.pi / a) ** 2) * w_mn).T @ sx
    w_yy = sy.T @ (-((n * np.pi / b) ** 2) * w_mn).T @ sx
    w_xy = cy.T @ ((m * np.pi / a) * (n * np.pi / b) * w_mn).T @ cx

    Mx = -D * (w_xx + nu * w_yy)
    My = -D * (w_yy + nu * w_xx)
    Mxy = -D * (1.0 - nu) * w_xy
    return W, Mx, My, Mxy


def _clamped_beam_modes(M):
    betas = []
    for m in range(1, M + 1):
        lo, hi = (4.5, 4.9) if m == 1 else ((m + 0.5) * np.pi - 0.6, (m + 0.5) * np.pi + 0.6)
        betas.append(brentq(lambda x: np.cos(x) * np.cosh(x) - 1.0, lo, hi))
    betas = np.array(betas)
    sigmas = (np.cosh(betas) - np.cos(betas)) / (np.sinh(betas) - np.sin(betas))
    return betas, sigmas


def _eval_clamped_basis_unit(xi, betas, sigmas):
    M = len(betas)
    phi = np.zeros((M, len(xi)))
    dphi = np.zeros((M, len(xi)))
    d2phi = np.zeros((M, len(xi)))
    for m in range(M):
        b, s = betas[m], sigmas[m]
        bx = b * xi
        em_bx = np.exp(-bx)
        em_b1x = np.exp(-b * (1.0 - xi))
        em_b = np.exp(-b)
        denom = 1.0 - em_b ** 2 - 2.0 * em_b * np.sin(b)
        one_minus_s = 2.0 * em_b * (-em_b + np.cos(b) - np.sin(b)) / denom
        one_plus_s = 2.0 - one_minus_s
        c_pos = (-em_b + np.cos(b) - np.sin(b)) / denom
        h_part = 0.5 * one_plus_s * em_bx + c_pos * em_b1x
        dh_part = -0.5 * one_plus_s * em_bx + c_pos * em_b1x
        phi[m] = h_part - np.cos(bx) + s * np.sin(bx)
        dphi[m] = b * (dh_part + np.sin(bx) + s * np.cos(bx))
        d2phi[m] = (b ** 2) * (h_part + np.cos(bx) - s * np.sin(bx))
    return phi, dphi, d2phi


def solve_ffff_ritz(load_name, a=1.0, b=1.0, M=32, nx=51, ny=51,
                    E=E_DEFAULT, nu=NU_DEFAULT, h=THICK_DEFAULT, q0=Q0_DEFAULT):
    D = plate_rigidity(E, nu, h)
    betas, sigmas = _clamped_beam_modes(M)
    splits = [0.0, 0.3, 0.5, 0.7, 1.0]
    pts, wts = np.polynomial.legendre.leggauss(48)
    gp_list, gw_list = [], []
    for k in range(len(splits) - 1):
        a0, b0 = splits[k], splits[k + 1]
        gp_list.append(0.5 * (b0 - a0) * pts + 0.5 * (b0 + a0))
        gw_list.append(0.5 * (b0 - a0) * wts)
    xi_q = np.concatenate(gp_list)
    wq = np.concatenate(gw_list)

    phi_q, dphi_q, d2phi_q = _eval_clamped_basis_unit(xi_q, betas, sigmas)
    I0 = (phi_q * wq) @ phi_q.T
    I1 = (dphi_q * wq) @ dphi_q.T
    I2 = (d2phi_q * wq) @ d2phi_q.T

    # Stiffness on rectangular plate [0,a] x [0,b] with u = xi*a, v = eta*b:
    # Energy = (D/2) * a*b * int [ (1/a^4) w_xixi^2 + (2/(a^2 b^2)) w_xieta^2 + (1/b^4) w_etaeta^2 ] dxi deta
    # Work = q0 * a*b * int q(xi, eta) w dxi deta  (the a*b cancels on both sides!)
    K = (1.0 / a ** 4) * np.kron(I2, I0) + (2.0 / (a ** 2 * b ** 2)) * np.kron(I1, I1) + (1.0 / b ** 4) * np.kron(I0, I2)

    Xiq, Etaq = np.meshgrid(xi_q, xi_q, indexing="ij")
    Wq = np.outer(wq, wq)
    Qq = (q0 / D) * load_pattern(load_name, Xiq * a, Etaq * b, a=a, b=b) * Wq
    F = phi_q @ Qq @ phi_q.T
    c = np.linalg.solve(K, F.ravel()).reshape(M, M)

    xie = np.linspace(0.0, 1.0, nx)
    etae = np.linspace(0.0, 1.0, ny)
    px, d1px, d2px = _eval_clamped_basis_unit(xie, betas, sigmas)
    py, d1py, d2py = _eval_clamped_basis_unit(etae, betas, sigmas)

    W = py.T @ c.T @ px
    w_xx = (1.0 / a ** 2) * (py.T @ c.T @ d2px)
    w_yy = (1.0 / b ** 2) * (d2py.T @ c.T @ px)
    w_xy = (1.0 / (a * b)) * (d1py.T @ c.T @ d1px)

    Mx = -D * (w_xx + nu * w_yy)
    My = -D * (w_yy + nu * w_xx)
    Mxy = -D * (1.0 - nu) * w_xy
    return W, Mx, My, Mxy


def get_reference(bc, load_name, a=1.0, b=1.0, nx=51, ny=51):
    if bc == "SSSS":
        return solve_ssss_navier(load_name, a=a, b=b, N_terms=300, nx=nx, ny=ny)
    if bc == "FFFF":
        return solve_ffff_ritz(load_name, a=a, b=b, M=32, nx=nx, ny=ny)
    raise ValueError(f"Unknown BC: {bc}")
