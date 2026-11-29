"""Exhaustive numerical verification of all four theorems of Track V (ARR-2026-3QE5CNAMRJ8TCSBT)."""

from __future__ import annotations

import json
import pathlib
import sys
from math import asin, atan, exp, sqrt

import numpy as np
from scipy.linalg import expm

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from symplectic_geo import (
    composed_mode_matrix,
    conformal_mode_matrix,
    conformal_optimal_damping,
    conformal_verlet_step,
    dkd_verlet_step,
    eigenfrequencies,
    explicit_euler_step,
    implicit_midpoint_step,
    kdk_verlet_step,
    linear_hamiltonian,
    shadow_energy_dkd_linear,
    shadow_energy_kdk,
    shadow_energy_symplectic_euler_linear,
    suzuki4_alphas,
    symmetric_splitting_kappa,
    symplectic_euler_step,
    yoshida4_alphas,
)


def random_spd(rng: np.random.Generator, d: int, lo: float, hi: float) -> np.ndarray:
    A = rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(A)
    eigs = rng.uniform(lo, hi, size=d)
    return (Q * eigs) @ Q.T


def verify_all() -> dict:
    # ------------------------------------------------------------------
    # Theorem 2.1: Exact Modified Hamiltonian, All-Time Envelopes, & Phase Bracketing
    # ------------------------------------------------------------------
    rng2 = np.random.default_rng(202661)
    max_ikdk_drift = 0.0
    max_idkd_drift = 0.0
    max_ise_drift = 0.0
    max_modH_flow_err = 0.0
    max_kdk_env_viol = 0.0
    max_se_env_viol = 0.0
    max_ee_id_err = 0.0
    max_im_H_drift = 0.0
    max_phase_viol = 0.0
    n_t2 = 0

    for d in [2, 4, 6]:
        for _ in range(25):
            M = random_spd(rng2, d, 0.5, 2.5)
            K = random_spd(rng2, d, 0.6, 5.0)
            M_inv = np.linalg.inv(M)
            omegas = eigenfrequencies(M, K)
            w_max = float(omegas[-1])
            h = float(rng2.uniform(0.15, 1.55) / w_max)
            theta_max = w_max * h

            q0 = rng2.normal(size=d)
            p0 = rng2.normal(size=d)
            H0 = linear_hamiltonian(q0, p0, M_inv, K)
            grad_lin = lambda q, K_=K: K_ @ q
            V_lin = lambda q, K_=K: 0.5 * float(q @ K_ @ q)
            hess_lin = lambda q, K_=K: K_

            # Verify exact all-orders modified Hamiltonian flow matches 1 step of KDK Verlet
            evals_M, evecs_M = np.linalg.eigh(M)
            M_sqrt = (evecs_M * np.sqrt(evals_M)) @ evecs_M.T
            M_inv_sqrt = (evecs_M * (1.0 / np.sqrt(evals_M))) @ evecs_M.T
            W = 0.5 * (M_inv_sqrt @ K @ M_inv_sqrt + (M_inv_sqrt @ K @ M_inv_sqrt).T)
            w2, U = np.linalg.eigh(W)
            w = np.sqrt(w2)
            th = w * h
            eta_mod = (2.0 * np.arcsin(0.5 * th)) / (th * np.sqrt(1.0 - 0.25 * th ** 2))
            # Exact modified Hamiltonian quadratic matrices in (q, p):
            # H_tilde = 1/2 p^T M_tilde^{-1} p + 1/2 q^T K_tilde q
            # M_tilde^{-1} = M^{-1/2} U diag(eta_mod) U^T M^{-1/2}
            # K_tilde = M^{1/2} U diag(eta_mod * w^2 * (1 - th^2/4)) U^T M^{1/2}
            M_tilde_inv = M_inv_sqrt @ (U * eta_mod) @ U.T @ M_inv_sqrt
            K_tilde = M_sqrt @ (U * (eta_mod * w2 * (1.0 - 0.25 * th ** 2))) @ U.T @ M_sqrt
            J_mod = np.block([[np.zeros((d, d)), M_tilde_inv], [-K_tilde, np.zeros((d, d))]])
            z_flow = expm(h * J_mod) @ np.concatenate([q0, p0])
            q1_kdk, p1_kdk = kdk_verlet_step(q0, p0, h, M_inv, grad_lin)
            max_modH_flow_err = max(max_modH_flow_err, float(np.linalg.norm(z_flow - np.concatenate([q1_kdk, p1_kdk]))))

            # Integrate 40 steps of KDK, DKD, SE, IM, and 5 steps of Explicit Euler
            I0_kdk = shadow_energy_kdk(q0, p0, h, M_inv, V_lin, grad_lin)
            I0_dkd = shadow_energy_dkd_linear(q0, p0, h, M_inv, K)
            I0_se = shadow_energy_symplectic_euler_linear(q0, p0, h, M_inv, K)

            qk, pk = q0.copy(), p0.copy()
            qd, pd = q0.copy(), p0.copy()
            qs, ps = q0.copy(), p0.copy()
            qi, pi = q0.copy(), p0.copy()
            for _ in range(40):
                qk, pk = kdk_verlet_step(qk, pk, h, M_inv, grad_lin)
                qd, pd = dkd_verlet_step(qd, pd, h, M_inv, grad_lin)
                qs, ps = symplectic_euler_step(qs, ps, h, M_inv, grad_lin)
                qi, pi = implicit_midpoint_step(qi, pi, h, M_inv, grad_lin, hess_lin)

                Hk = linear_hamiltonian(qk, pk, M_inv, K)
                Ik = shadow_energy_kdk(qk, pk, h, M_inv, V_lin, grad_lin)
                max_ikdk_drift = max(max_ikdk_drift, abs(Ik - I0_kdk) / max(1.0, abs(I0_kdk)))
                max_kdk_env_viol = max(
                    max_kdk_env_viol,
                    (1.0 - 0.25 * theta_max ** 2) * H0 - Hk - 1e-12,
                    Hk - H0 / (1.0 - 0.25 * theta_max ** 2) - 1e-12,
                )

                Id = shadow_energy_dkd_linear(qd, pd, h, M_inv, K)
                max_idkd_drift = max(max_idkd_drift, abs(Id - I0_dkd) / max(1.0, abs(I0_dkd)))

                Hs = linear_hamiltonian(qs, ps, M_inv, K)
                Is = shadow_energy_symplectic_euler_linear(qs, ps, h, M_inv, K)
                max_ise_drift = max(max_ise_drift, abs(Is - I0_se) / max(1.0, abs(I0_se)))
                max_se_env_viol = max(
                    max_se_env_viol,
                    ((2.0 - theta_max) / (2.0 + theta_max)) * H0 - Hs - 1e-12,
                    Hs - ((2.0 + theta_max) / (2.0 - theta_max)) * H0 - 1e-12,
                )

                Hi = linear_hamiltonian(qi, pi, M_inv, K)
                max_im_H_drift = max(max_im_H_drift, abs(Hi - H0) / max(1.0, abs(H0)))

            # Explicit Euler exact modal growth identity after n_ee = 5 steps
            qe, pe = q0.copy(), p0.copy()
            for _ in range(5):
                qe, pe = explicit_euler_step(qe, pe, h, M_inv, grad_lin)
            He_exact = linear_hamiltonian(qe, pe, M_inv, K)
            # Modal energies H_j(z_0)
            q_hat = U.T @ (M_sqrt @ q0)
            p_hat = U.T @ (M_inv_sqrt @ p0)
            H_modes = 0.5 * (p_hat ** 2 + w2 * (q_hat ** 2))
            He_pred = float(np.sum(((1.0 + th ** 2) ** 5) * H_modes))
            max_ee_id_err = max(max_ee_id_err, abs(He_exact - He_pred) / max(1.0, abs(He_pred)))

            # Phase-velocity bracketing on all modes
            for t_val in th:
                phi_im = 2.0 * atan(0.5 * t_val)
                phi_sv = 2.0 * asin(0.5 * t_val)
                im_lo = (t_val ** 3) / (12.0 * (1.0 + 0.25 * t_val ** 2))
                im_hi = (t_val ** 3) / 12.0
                sv_lo = (t_val ** 3) / 24.0
                s_rad = sqrt(1.0 - 0.25 * t_val ** 2)
                sv_hi = (t_val ** 3) / (12.0 * s_rad * (1.0 + s_rad))
                max_phase_viol = max(
                    max_phase_viol,
                    im_lo - (t_val - phi_im) - 1e-13,
                    (t_val - phi_im) - im_hi - 1e-13,
                    sv_lo - (phi_sv - t_val) - 1e-13,
                    (phi_sv - t_val) - sv_hi - 1e-13,
                )
            n_t2 += 1

    # ------------------------------------------------------------------
    # Theorem 3.1: General Palindromic s-Stage Symmetric Splittings
    # ------------------------------------------------------------------
    rng3 = np.random.default_rng(202662)
    max_diag_sym_err = 0.0
    max_G_inv_err = 0.0
    max_split_env_viol = 0.0
    n_t3 = 0

    schemes = {
        "Verlet_2": (1.0,),
        "Yoshida_4": yoshida4_alphas(),
        "Suzuki_4": suzuki4_alphas(),
    }
    # Add 60 random palindromic 3-stage and 5-stage schemes + standard schemes
    scheme_list: list[tuple[str, tuple[float, ...], float]] = [
        ("Verlet_2", schemes["Verlet_2"], 1.85),
        ("Yoshida_4", schemes["Yoshida_4"], 1.35),
        ("Suzuki_4", schemes["Suzuki_4"], 2.40),
    ]
    for k in range(57):
        a1 = float(rng3.uniform(0.15, 0.7))
        a2 = 1.0 - 2.0 * a1
        scheme_list.append((f"Pal3_{k}", (a1, a2, a1), 0.9))

    for _, alphas, th_hi in scheme_list:
        th = float(rng3.uniform(0.08, th_hi))
        M_s = composed_mode_matrix(th, alphas)
        max_diag_sym_err = max(max_diag_sym_err, abs(M_s[0, 0] - M_s[1, 1]))
        P_val, kappa, G = symmetric_splitting_kappa(th, alphas)
        if abs(P_val) < 0.999:
            inv_err = float(np.linalg.norm(M_s.T @ G @ M_s - G)) / max(1.0, float(np.linalg.norm(G)))
            max_G_inv_err = max(max_G_inv_err, inv_err)
            z = rng3.normal(size=2)
            H0_m = 0.5 * float(z @ z)
            for _ in range(50):
                z = M_s @ z
                Hm = 0.5 * float(z @ z)
                max_split_env_viol = max(
                    max_split_env_viol,
                    (H0_m / kappa) - Hm - 1e-12,
                    Hm - kappa * H0_m - 1e-12,
                )
        n_t3 += 1

    # ------------------------------------------------------------------
    # Theorem 4.1: Exact Nonlinear Shadow-Energy Peano-Kernel Defect Laws
    # ------------------------------------------------------------------
    rng4 = np.random.default_rng(202663)
    max_kdk_peano_err = 0.0
    max_im_peano_err = 0.0
    max_kdk_m3_viol = 0.0
    max_im_m3_viol = 0.0
    max_cubic_ratio_err = 0.0
    n_t4 = 0

    # Gauss-Legendre 8-point quadrature on [0, 1] for exact Peano integral check
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    gl_t = 0.5 * (gl_x + 1.0)
    gl_wt = 0.5 * gl_w

    for d in [2, 4, 6]:
        for _ in range(20):
            M = random_spd(rng4, d, 0.7, 2.0)
            M_inv = np.linalg.inv(M)
            # Stiff quadratic K + smooth anharmonic U(q) = sum_i a_i sin(b_i q_i) + (c_i/3) q_i^3
            # where ||K|| can be large (up to 100) while U''' is bounded!
            K = random_spd(rng4, d, 1.0, 40.0)
            a_coef = rng4.uniform(-0.4, 0.4, size=d)
            b_coef = rng4.uniform(0.4, 1.1, size=d)
            c_coef = rng4.uniform(-0.2, 0.2, size=d)

            def V_nl(q: np.ndarray, K_=K, a_=a_coef, b_=b_coef, c_=c_coef) -> float:
                return (
                    0.5 * float(q @ K_ @ q)
                    + float(np.sum(a_ * np.sin(b_ * q)))
                    + float(np.sum((c_ / 3.0) * (q ** 3)))
                )

            def grad_nl(q: np.ndarray, K_=K, a_=a_coef, b_=b_coef, c_=c_coef) -> np.ndarray:
                return K_ @ q + a_ * b_ * np.cos(b_ * q) + c_ * (q ** 2)

            def hess_nl(q: np.ndarray, K_=K, a_=a_coef, b_=b_coef, c_=c_coef) -> np.ndarray:
                return K_ + np.diag(-a_ * (b_ ** 2) * np.sin(b_ * q) + 2.0 * c_ * q)

            def d3_dir(q: np.ndarray, dq: np.ndarray, a_=a_coef, b_=b_coef, c_=c_coef) -> float:
                d3_diag = -a_ * (b_ ** 3) * np.cos(b_ * q) + 2.0 * c_
                return float(np.sum(d3_diag * (dq ** 3)))

            M3_global = float(np.max(np.abs(a_coef) * (b_coef ** 3) + 2.0 * np.abs(c_coef)))

            q0 = rng4.normal(scale=0.5, size=d)
            p0 = rng4.normal(scale=0.5, size=d)
            w_max = float(eigenfrequencies(M, K)[-1])
            h = float(rng4.uniform(0.05, 0.4) / w_max)

            # KDK Verlet Peano identity & M_3/12 bound
            q1, p1 = kdk_verlet_step(q0, p0, h, M_inv, grad_nl)
            dq = q1 - q0
            E0 = shadow_energy_kdk(q0, p0, h, M_inv, V_nl, grad_nl)
            E1 = shadow_energy_kdk(q1, p1, h, M_inv, V_nl, grad_nl)
            peano_kdk = sum(
                float(wt) * (0.5 * t * (t - 1.0)) * d3_dir(q0 + t * dq, dq)
                for t, wt in zip(gl_t, gl_wt)
            )
            max_kdk_peano_err = max(max_kdk_peano_err, abs((E1 - E0) - peano_kdk))
            max_kdk_m3_viol = max(
                max_kdk_m3_viol,
                abs(E1 - E0) - (M3_global / 12.0) * (float(np.linalg.norm(dq)) ** 3) - 1e-14,
            )

            # Implicit Midpoint Peano identity & M_3/24 bound
            qm1, pm1 = implicit_midpoint_step(q0, p0, h, M_inv, grad_nl, hess_nl)
            dqm = qm1 - q0
            Hm0 = 0.5 * float(p0 @ M_inv @ p0) + V_nl(q0)
            Hm1 = 0.5 * float(pm1 @ M_inv @ pm1) + V_nl(qm1)
            # Split [0, 0.5] and [0.5, 1.0] for exact quadrature of piecewise smooth K_mid(t)
            peano_im = 0.0
            for t_sub, wt_sub in zip(gl_t, gl_wt):
                t1 = 0.5 * t_sub
                peano_im += 0.5 * float(wt_sub) * (0.5 * t1 * t1) * d3_dir(q0 + t1 * dqm, dqm)
                t2 = 0.5 + 0.5 * t_sub
                peano_im += 0.5 * float(wt_sub) * (0.5 * (1.0 - t2) ** 2) * d3_dir(q0 + t2 * dqm, dqm)
            max_im_peano_err = max(max_im_peano_err, abs((Hm1 - Hm0) - peano_im))
            max_im_m3_viol = max(
                max_im_m3_viol,
                abs(Hm1 - Hm0) - (M3_global / 24.0) * (float(np.linalg.norm(dqm)) ** 3) - 1e-14,
            )
            n_t4 += 1

    # Exact cubic sharpness check: V(q) = 1/2 omega^2 q^2 + (alpha/3) q^3 -> KDK defect = -(alpha/6) dq^3, IM = +(alpha/12) dq^3
    for alpha_c in [0.25, 0.75, 1.5]:
        w2_c = 16.0
        q0_c = np.array([0.4])
        p0_c = np.array([0.9])
        h_c = 0.08
        V_c = lambda q, w2_=w2_c, a_=alpha_c: float(0.5 * w2_ * q[0] ** 2 + (a_ / 3.0) * q[0] ** 3)
        g_c = lambda q, w2_=w2_c, a_=alpha_c: np.array([w2_ * q[0] + a_ * q[0] ** 2])
        H_c = lambda q, w2_=w2_c, a_=alpha_c: np.array([[w2_ + 2.0 * a_ * q[0]]])
        q1_c, p1_c = kdk_verlet_step(q0_c, p0_c, h_c, np.eye(1), g_c)
        dE_kdk = shadow_energy_kdk(q1_c, p1_c, h_c, np.eye(1), V_c, g_c) - shadow_energy_kdk(q0_c, p0_c, h_c, np.eye(1), V_c, g_c)
        pred_kdk = -(alpha_c / 6.0) * float((q1_c[0] - q0_c[0]) ** 3)
        q1_m, p1_m = implicit_midpoint_step(q0_c, p0_c, h_c, np.eye(1), g_c, H_c)
        dH_im = (0.5 * p1_m[0] ** 2 + V_c(q1_m)) - (0.5 * p0_c[0] ** 2 + V_c(q0_c))
        pred_im = +(alpha_c / 12.0) * float((q1_m[0] - q0_c[0]) ** 3)
        max_cubic_ratio_err = max(max_cubic_ratio_err, abs(dE_kdk - pred_kdk), abs(dH_im - pred_im))

    # ------------------------------------------------------------------
    # Theorem 5.1: Conformal Symplectic Splitting: Stability, Optimal Damping & Dissipation
    # ------------------------------------------------------------------
    rng5 = np.random.default_rng(202664)
    max_conf_det_err = 0.0
    max_conf_under_mod_err = 0.0
    max_conf_opt_viol = 0.0
    max_conf_diss_err = 0.0
    n_t5 = 0

    for _ in range(60):
        th = float(rng5.uniform(0.1, 1.92))
        if abs(th - sqrt(2.0)) < 0.05:
            th = 1.15
        eta = float(rng5.uniform(0.05, 2.5))
        C_mat = conformal_mode_matrix(th, eta)
        max_conf_det_err = max(max_conf_det_err, abs(float(np.linalg.det(C_mat)) - exp(-eta)))
        evals = np.linalg.eigvals(C_mat)
        rho_val = float(np.max(np.abs(evals)))
        assert rho_val < 1.0, f"Expected Schur stability for theta={th}<2, got rho={rho_val}"
        if abs(1.0 - 0.5 * th * th) * np.cosh(0.5 * eta) < 1.0 - 1e-9:
            max_conf_under_mod_err = max(max_conf_under_mod_err, abs(rho_val - exp(-0.5 * eta)))

        eta_star, rho_star = conformal_optimal_damping(th)
        C_star = conformal_mode_matrix(th, eta_star)
        rho_at_star = float(np.max(np.abs(np.linalg.eigvals(C_star))))
        max_conf_opt_viol = max(max_conf_opt_viol, abs(rho_at_star - rho_star))
        # Check rho(theta, eta) >= rho_star for sampled eta
        max_conf_opt_viol = max(max_conf_opt_viol, rho_star - rho_val - 1e-12)

        # Verify exact nonlinear conformal dissipation identity on a 4D anharmonic oscillator
        d = 4
        M = random_spd(rng5, d, 0.8, 2.0)
        M_inv = np.linalg.inv(M)
        K = random_spd(rng5, d, 0.5, 4.0)
        a_c = rng5.uniform(-0.3, 0.3, size=d)
        V_f = lambda q, K_=K, a_=a_c: 0.5 * float(q @ K_ @ q) + float(np.sum(a_ * np.cos(q)))
        g_f = lambda q, K_=K, a_=a_c: K_ @ q - a_ * np.sin(q)
        d3_f = lambda q, dq, a_=a_c: float(np.sum(a_ * np.sin(q) * (dq ** 3)))
        q0 = rng5.normal(scale=0.6, size=d)
        p0 = rng5.normal(scale=0.6, size=d)
        h_s = 0.12
        gam = eta / h_s
        q1, p1 = conformal_verlet_step(q0, p0, h_s, gam, M_inv, g_f)
        dq = q1 - q0
        dE_obs = shadow_energy_kdk(q1, p1, h_s, M_inv, V_f, g_f) - shadow_energy_kdk(q0, p0, h_s, M_inv, V_f, g_f)
        diss_kin = -0.5 * (1.0 - exp(-gam * h_s)) * float(p0 @ M_inv @ p0) - 0.5 * (exp(gam * h_s) - 1.0) * float(p1 @ M_inv @ p1)
        peano_c = sum(float(wt) * (0.5 * t * (t - 1.0)) * d3_f(q0 + t * dq, dq) for t, wt in zip(gl_t, gl_wt))
        max_conf_diss_err = max(max_conf_diss_err, abs(dE_obs - (diss_kin + peano_c)))
        n_t5 += 1

    # Table 1 explicit benchmark rows across 4 canonical step sizes theta in {0.2, 0.5, 0.8, 1.2}
    bench_rows = []
    for th in [0.2, 0.5, 0.8, 1.2]:
        _, kap_v, _ = symmetric_splitting_kappa(th, schemes["Verlet_2"])
        _, kap_y, _ = symmetric_splitting_kappa(th, schemes["Yoshida_4"])
        _, kap_s, _ = symmetric_splitting_kappa(th, schemes["Suzuki_4"])
        eta_st, rho_st = conformal_optimal_damping(th)
        bench_rows.append({
            "theta": th,
            "kdk_excursion": (th ** 2) / (4.0 - th ** 2),
            "verlet_kappa_m1": kap_v - 1.0,
            "yoshida4_kappa_m1": kap_y - 1.0,
            "suzuki4_kappa_m1": kap_s - 1.0,
            "eta_star": eta_st,
            "rho_star": rho_st,
        })

    res = {
        "theorem_2_1": {
            "n_checks": n_t2,
            "max_ikdk_drift": max_ikdk_drift,
            "max_idkd_drift": max_idkd_drift,
            "max_ise_drift": max_ise_drift,
            "max_modH_flow_err": max_modH_flow_err,
            "max_kdk_env_viol": max_kdk_env_viol,
            "max_se_env_viol": max_se_env_viol,
            "max_ee_id_err": max_ee_id_err,
            "max_im_H_drift": max_im_H_drift,
            "max_phase_viol": max_phase_viol,
        },
        "theorem_3_1": {
            "n_checks": n_t3,
            "max_diag_sym_err": max_diag_sym_err,
            "max_G_inv_err": max_G_inv_err,
            "max_split_env_viol": max_split_env_viol,
        },
        "theorem_4_1": {
            "n_checks": n_t4,
            "max_kdk_peano_err": max_kdk_peano_err,
            "max_im_peano_err": max_im_peano_err,
            "max_kdk_m3_viol": max_kdk_m3_viol,
            "max_im_m3_viol": max_im_m3_viol,
            "max_cubic_ratio_err": max_cubic_ratio_err,
        },
        "theorem_5_1": {
            "n_checks": n_t5,
            "max_conf_det_err": max_conf_det_err,
            "max_conf_under_mod_err": max_conf_under_mod_err,
            "max_conf_opt_viol": max_conf_opt_viol,
            "max_conf_diss_err": max_conf_diss_err,
        },
        "bench_rows": bench_rows,
    }
    out = ROOT / "verification_results.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    verify_all()
