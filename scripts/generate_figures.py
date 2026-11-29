"""Generate 2 compact publication-grade vector PDF figures for Track V (ARR-2026-3QE5CNAMRJ8TCSBT)."""

from __future__ import annotations

import pathlib
import sys
from math import exp, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from symplectic_geo import (
    conformal_mode_matrix,
    conformal_optimal_damping,
    implicit_midpoint_step,
    kdk_verlet_step,
    shadow_energy_kdk,
    suzuki4_alphas,
    symmetric_splitting_kappa,
    yoshida4_alphas,
)

FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Exact all-time energy excursion kappa_s(theta) - 1 vs theta for Verlet, Yoshida-4, Suzuki-4
    th_v = np.linspace(0.05, 1.75, 220)
    th_y = np.linspace(0.05, 1.32, 180)
    th_s = np.linspace(0.05, 1.75, 220)

    kv = [symmetric_splitting_kappa(float(t), (1.0,))[1] - 1.0 for t in th_v]
    ky = [symmetric_splitting_kappa(float(t), yoshida4_alphas())[1] - 1.0 for t in th_y]
    ks = [symmetric_splitting_kappa(float(t), suzuki4_alphas())[1] - 1.0 for t in th_s]
    kse = [(2.0 * t) / (2.0 - t) for t in th_v]

    ax1.semilogy(th_v, kse, color="#9333ea", ls=":", lw=1.7, label=r"Symplectic Euler $2\theta/(2-\theta)$ ($O(\theta)$)")
    ax1.semilogy(th_v, kv, color="#dc2626", ls="--", lw=1.9, label=r"Störmer–Verlet $\theta^2/(4-\theta^2)$ ($O(\theta^2)$)")
    ax1.semilogy(th_y, ky, color="#1d4ed8", ls="-", lw=2.0, label=r"Yoshida 4th-order $\kappa_{\mathrm{Y4}}(\theta)-1$ ($O(\theta^4)$)")
    ax1.semilogy(th_s, ks, color="#059669", ls="-.", lw=1.9, label=r"Suzuki 5-stage 4th-order $\kappa_{\mathrm{S4}}(\theta)-1$ ($O(\theta^4)$)")
    ax1.set_xlabel(r"Dimensionless frequency $\theta = \omega h$")
    ax1.set_ylabel(r"Exact worst-case energy excursion $\kappa_s(\theta) - 1$")
    ax1.set_title(r"(a) Universal Splitting Energy Envelopes (Theorems 2.1 and 3.1)")
    ax1.set_xlim(0.04, 1.78)
    ax1.set_ylim(1e-8, 30.0)
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Exact Phase-Velocity Bracketing (Theorem 2.1(b))
    th_p = np.linspace(0.02, 1.85, 220)
    err_sv = 2.0 * np.arcsin(0.5 * th_p) - th_p
    err_im = th_p - 2.0 * np.arctan(0.5 * th_p)
    sv_hi = (th_p ** 3) / (12.0 * np.sqrt(1.0 - 0.25 * th_p ** 2) * (1.0 + np.sqrt(1.0 - 0.25 * th_p ** 2)))
    sv_lo = (th_p ** 3) / 24.0
    im_hi = (th_p ** 3) / 12.0

    ax2.semilogy(th_p, err_sv, "b-", lw=2.0, label=r"Verlet phase advance $\phi_{\mathrm{SV}}(\theta) - \theta$")
    ax2.semilogy(th_p, sv_hi, "b--", lw=1.3, alpha=0.85, label=r"Sharp upper bound $\frac{\theta^3}{12\sqrt{1-\theta^2/4}(1+\sqrt{1-\theta^2/4})}$")
    ax2.semilogy(th_p, sv_lo, "c:", lw=1.5, label=r"Asymptotic lower bound $\theta^3/24$")
    ax2.semilogy(th_p, err_im, "r-", lw=2.0, label=r"Implicit Midpoint lag $\theta - \phi_{\mathrm{IM}}(\theta)$")
    ax2.semilogy(th_p, im_hi, "r--", lw=1.3, alpha=0.85, label=r"Sharp upper bound $\theta^3/12$")
    ax2.set_xlabel(r"Dimensionless frequency $\theta = \omega h$")
    ax2.set_ylabel(r"Phase error $|\phi(\theta) - \theta|$ (rad)")
    ax2.set_title(r"(b) Exact Symplectic Phase-Velocity Bracketing (Theorem 2.1)")
    ax2.set_xlim(0.02, 1.88)
    ax2.set_ylim(1e-7, 2.0)
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig1_envelopes_and_phase.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Stiff nonlinear anharmonic oscillator (omega^2 = 50, alpha_cubic = 0.6)
    # Compare true energy oscillation |H - H0| vs stiffness-independent shadow energy |E_h - E_0| & Theorem 4.1 Peano bound
    w2 = 50.0
    alpha_c = 0.6
    V_stiff = lambda q: float(0.5 * w2 * q[0] ** 2 + (alpha_c / 3.0) * q[0] ** 3)
    g_stiff = lambda q: np.array([w2 * q[0] + alpha_c * q[0] ** 2])
    H_stiff = lambda q: np.array([[w2 + 2.0 * alpha_c * q[0]]])
    q0 = np.array([0.45])
    p0 = np.array([1.2])
    h = 0.08
    steps = 120

    qk, pk = q0.copy(), p0.copy()
    qm, pm = q0.copy(), p0.copy()
    H0 = 0.5 * p0[0] ** 2 + V_stiff(q0)
    E0 = shadow_energy_kdk(q0, p0, h, np.eye(1), V_stiff, g_stiff)

    dH_kdk, dE_kdk, dH_im, cum_bound = [0.0], [0.0], [0.0], [0.0]
    cum = 0.0
    M3 = 2.0 * alpha_c
    for _ in range(steps):
        q_prev = qk.copy()
        qk, pk = kdk_verlet_step(qk, pk, h, np.eye(1), g_stiff)
        qm, pm = implicit_midpoint_step(qm, pm, h, np.eye(1), g_stiff, H_stiff)
        cum += (M3 / 12.0) * abs(qk[0] - q_prev[0]) ** 3
        Hk = 0.5 * pk[0] ** 2 + V_stiff(qk)
        Ek = shadow_energy_kdk(qk, pk, h, np.eye(1), V_stiff, g_stiff)
        Hm = 0.5 * pm[0] ** 2 + V_stiff(qm)
        dH_kdk.append(abs(Hk - H0))
        dE_kdk.append(abs(Ek - E0))
        dH_im.append(abs(Hm - H0))
        cum_bound.append(cum)

    ks = np.arange(steps + 1)
    ax1.semilogy(ks[1:], dH_kdk[1:], color="#9ca3af", lw=1.3, label=r"True energy $|H(z_k) - H(z_0)|$ (stiffness-sensitive)")
    ax1.semilogy(ks[1:], dE_kdk[1:], "b-", lw=1.9, label=r"KDK shadow energy $|\mathcal{E}_h^{\mathrm{KDK}}(z_k) - \mathcal{E}_h^{\mathrm{KDK}}(z_0)|$")
    ax1.semilogy(ks[1:], dH_im[1:], "g-.", lw=1.7, label=r"Implicit Midpoint $|H(z_k^{\mathrm{IM}}) - H(z_0)|$")
    ax1.semilogy(ks[1:], cum_bound[1:], "r--", lw=1.7, label=r"Thm 4.1 telescoping bound $\frac{M_3}{12}\sum \|\Delta q_j\|^3$")
    ax1.set_xlabel(r"Step index $k$ ($\omega^2 = 50, \alpha = 0.6, h = 0.08$)")
    ax1.set_ylabel(r"Absolute energy defect")
    ax1.set_title(r"(a) Stiffness-Independent Nonlinear Shadow Energy (Theorem 4.1)")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Conformal Symplectic Splitting spectral radius rho(theta, eta) vs eta = gamma*h
    etas = np.linspace(0.02, 4.0, 260)
    thetas_plot = [0.35, 0.70, 1.05]
    colors = ["#1d4ed8", "#059669", "#d97706"]
    for th_val, col in zip(thetas_plot, colors):
        rhos = [float(np.max(np.abs(np.linalg.eigvals(conformal_mode_matrix(th_val, float(e)))))) for e in etas]
        e_st, r_st = conformal_optimal_damping(th_val)
        ax2.plot(etas, rhos, color=col, lw=1.9, label=rf"$\theta = {th_val:.2f}$ ($\eta_* = {e_st:.2f}, \rho_* = {r_st:.3f}$)")
        ax2.scatter([e_st], [r_st], color=col, s=38, zorder=5, edgecolors="k", linewidths=0.7)
    ax2.plot(etas, np.exp(-0.5 * etas), "k--", lw=1.5, label=r"Exact underdamped floor $e^{-\eta/2}$")
    ax2.set_xlabel(r"Dimensionless damping $\eta = \gamma h$")
    ax2.set_ylabel(r"Mode spectral radius $\rho(\Psi_h^{\mathrm{CS}})$")
    ax2.set_title(r"(b) Conformal Splitting Critical-Damping Optimality (Theorem 5.1)")
    ax2.set_xlim(0.0, 4.0)
    ax2.set_ylim(0.15, 1.02)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig2_nonlinear_and_conformal.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated both Track V vector figures in", FIG_DIR)
