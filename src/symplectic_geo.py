"""Core numerical routines for Track V (ARR-2026-3QE5CNAMRJ8TCSBT):
Exact Shadow-Energy Geometry, Symmetric Splitting Metrics, Nonlinear Peano-Kernel Defects,
and Conformal Symplectic Dissipation for Hamiltonian Integrators.
"""

from __future__ import annotations

from math import acosh, asin, atan, cos, exp, sin, sqrt
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Linear Hamiltonian systems H(q, p) = 1/2 p^T M^{-1} p + 1/2 q^T K q
# ---------------------------------------------------------------------------

def linear_hamiltonian(q: np.ndarray, p: np.ndarray, M_inv: np.ndarray, K: np.ndarray) -> float:
    return 0.5 * float(p @ M_inv @ p + q @ K @ q)


def eigenfrequencies(M: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Return sorted eigenfrequencies omega_1 <= ... <= omega_d of M^{-1/2} K M^{-1/2}."""
    evals_M, evecs_M = np.linalg.eigh(M)
    M_inv_sqrt = (evecs_M * (1.0 / np.sqrt(evals_M))) @ evecs_M.T
    W = M_inv_sqrt @ K @ M_inv_sqrt
    W = 0.5 * (W + W.T)
    return np.sqrt(np.linalg.eigvalsh(W))


def kdk_verlet_step(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    M_inv: np.ndarray,
    grad_V: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    p_half = p - 0.5 * h * grad_V(q)
    q1 = q + h * (M_inv @ p_half)
    p1 = p_half - 0.5 * h * grad_V(q1)
    return q1, p1


def dkd_verlet_step(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    M_inv: np.ndarray,
    grad_V: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    q_half = q + 0.5 * h * (M_inv @ p)
    p1 = p - h * grad_V(q_half)
    q1 = q_half + 0.5 * h * (M_inv @ p1)
    return q1, p1


def symplectic_euler_step(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    M_inv: np.ndarray,
    grad_V: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    p1 = p - h * grad_V(q)
    q1 = q + h * (M_inv @ p1)
    return q1, p1


def explicit_euler_step(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    M_inv: np.ndarray,
    grad_V: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    q1 = q + h * (M_inv @ p)
    p1 = p - h * grad_V(q)
    return q1, p1


def implicit_midpoint_step(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    M_inv: np.ndarray,
    grad_V: Callable[[np.ndarray], np.ndarray],
    hess_V: Callable[[np.ndarray], np.ndarray] | None = None,
    tol: float = 1e-14,
    max_iter: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve q1 - q = h M^{-1} (p+p1)/2, p1 - p = -h grad_V((q+q1)/2) by Newton/fixed-point."""
    d = q.shape[0]
    # Reduce to midpoint q_m = (q + q1)/2:
    # q_m = q + (h/2) M^{-1} p - (h^2/4) M^{-1} grad_V(q_m)
    rhs = q + 0.5 * h * (M_inv @ p)
    qm = rhs.copy()
    I_d = np.eye(d)
    for _ in range(max_iter):
        g = grad_V(qm)
        res = qm - rhs + 0.25 * (h ** 2) * (M_inv @ g)
        if float(np.linalg.norm(res)) < tol:
            break
        if hess_V is not None:
            J = I_d + 0.25 * (h ** 2) * (M_inv @ hess_V(qm))
            qm = qm - np.linalg.solve(J, res)
        else:
            qm = rhs - 0.25 * (h ** 2) * (M_inv @ g)
    p1 = p - h * grad_V(qm)
    q1 = 2.0 * qm - q
    return q1, p1


def shadow_energy_kdk(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    M_inv: np.ndarray,
    V: Callable[[np.ndarray], float],
    grad_V: Callable[[np.ndarray], np.ndarray],
) -> float:
    g = grad_V(q)
    return 0.5 * float(p @ M_inv @ p) + float(V(q)) - 0.125 * (h ** 2) * float(g @ M_inv @ g)


def shadow_energy_dkd_linear(
    q: np.ndarray, p: np.ndarray, h: float, M_inv: np.ndarray, K: np.ndarray
) -> float:
    v = M_inv @ p
    return linear_hamiltonian(q, p, M_inv, K) - 0.125 * (h ** 2) * float(v @ K @ v)


def shadow_energy_symplectic_euler_linear(
    q: np.ndarray, p: np.ndarray, h: float, M_inv: np.ndarray, K: np.ndarray
) -> float:
    return linear_hamiltonian(q, p, M_inv, K) - 0.5 * h * float(p @ M_inv @ K @ q)


# ---------------------------------------------------------------------------
# Symmetric s-stage palindromic splitting transfer matrices (Theorem 3.1)
# ---------------------------------------------------------------------------

def kdk_mode_matrix(theta: float) -> np.ndarray:
    """2x2 normalized transfer matrix of KDK Verlet on mode theta = omega * h."""
    return np.array(
        [
            [1.0 - 0.5 * theta * theta, theta],
            [-theta * (1.0 - 0.25 * theta * theta), 1.0 - 0.5 * theta * theta],
        ],
        dtype=float,
    )


def composed_mode_matrix(theta: float, alphas: list[float] | tuple[float, ...]) -> np.ndarray:
    """Product M_s(theta) = prod_{k=1}^s S(alpha_k * theta) (applied left-to-right in order)."""
    M = np.eye(2, dtype=float)
    for a in alphas:
        M = kdk_mode_matrix(a * theta) @ M
    return M


def yoshida4_alphas() -> tuple[float, float, float]:
    c = 2.0 ** (1.0 / 3.0)
    a1 = 1.0 / (2.0 - c)
    a2 = -c / (2.0 - c)
    return (a1, a2, a1)


def suzuki4_alphas() -> tuple[float, float, float, float, float]:
    c = 4.0 ** (1.0 / 3.0)
    a1 = 1.0 / (4.0 - c)
    a3 = 1.0 - 4.0 * a1
    return (a1, a1, a3, a1, a1)


def symmetric_splitting_kappa(theta: float, alphas: list[float] | tuple[float, ...]) -> tuple[float, float, np.ndarray]:
    """Return (P_s(theta^2), kappa_s(theta), G_s(theta)) for a palindromic s-stage splitting."""
    M = composed_mode_matrix(theta, alphas)
    a = float(M[0, 0])
    b = float(M[0, 1])
    c = float(M[1, 0])
    if abs(a) >= 1.0:
        return a, float("inf"), np.zeros((2, 2))
    sgn = 1.0 if b >= 0.0 else -1.0
    G = np.diag([-sgn * c, sgn * b])
    ratio = (b * b) / (1.0 - a * a)
    kappa = max(ratio, 1.0 / ratio)
    return a, kappa, G


# ---------------------------------------------------------------------------
# Conformal symplectic splitting (Theorem 5.1)
# ---------------------------------------------------------------------------

def conformal_verlet_step(
    q: np.ndarray,
    p: np.ndarray,
    h: float,
    gamma: float,
    M_inv: np.ndarray,
    grad_V: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    decay = exp(-0.5 * gamma * h)
    p_in = decay * p
    q1, p_mid = kdk_verlet_step(q, p_in, h, M_inv, grad_V)
    p1 = decay * p_mid
    return q1, p1


def conformal_mode_matrix(theta: float, eta: float) -> np.ndarray:
    """2x2 normalized transfer matrix of D_{h/2} o Phi_h^{KDK} o D_{h/2} on mode (theta, eta=gamma*h)."""
    e = exp(-0.5 * eta)
    D = np.diag([1.0, e])
    return D @ kdk_mode_matrix(theta) @ D


def conformal_optimal_damping(theta: float) -> tuple[float, float]:
    """Exact optimal eta_* = gamma_* h and minimum spectral radius rho_* for theta in (0, 2) \\ {sqrt(2)}."""
    c = abs(1.0 - 0.5 * theta * theta)
    eta_star = 2.0 * acosh(1.0 / c)
    rho_star = c / (1.0 + theta * sqrt(1.0 - 0.25 * theta * theta))
    return eta_star, rho_star
