"""Verification Suite 1: Mori-Zwanzig Projection & Non-Markovian Necessity.

Verifies:
1. Symbolic (SymPy) Laplace-domain and time-domain Mori-Zwanzig identity for
   a coupled (d_s + d_f) linear system with direct fast-input forcing B_y != 0,
   recovering both K_z(s) = A_zy (sI - A_yy)^{-1} A_yz and
   K_u(s) = A_zy (sI - A_yy)^{-1} B_y plus the orthogonal transient
   eta(s) = A_zy (sI - A_yy)^{-1} y(0).
2. Numerical equivalence (max abs error < 1e-8) between direct block-matrix
   ODE integration and exact analytical MZ integro-differential convolution.
3. Nonlinear fast-slow biochemical reaction network (d_slow=2, d_fast=10 across
   spectral gaps Delta_gap in {5, 15, 40} with Hill/saturation feedback and
   non-stationary O2/nutrient forcing), comparing:
   - Optimal 1st-order memoryless Markov predictor on (z_t, u_t)
   - Pure leaky exponential predictor
   - TAN-style sliding-window memory + symmetric surprise-gated quadrature
     across W in {1, 2, 4, 6, 8, 12, 16}
   and measuring the natural collision divergence ratio K_collision.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp
from numpy.lib.stride_tricks import sliding_window_view
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.spatial import cKDTree

SEED = 20261225


def verify_symbolic_mz() -> Dict[str, Any]:
    """Verify exact Laplace- and time-domain MZ identities using SymPy."""
    s, t = sp.symbols("s t", positive=True)

    # Part A: Fully symbolic 1-slow + 2-fast coupled system with B_y != 0
    a_zz, a_zy1, a_zy2 = sp.symbols("a_zz a_zy1 a_zy2")
    a_yz1, a_yz2 = sp.symbols("a_yz1 a_yz2")
    a_11, a_12, a_21, a_22 = sp.symbols("a_11 a_12 a_21 a_22")
    b_z, b_y1, b_y2 = sp.symbols("b_z b_y1 b_y2")
    z0, y0_1, y0_2 = sp.symbols("z0 y0_1 y0_2")
    Z_s, U_s = sp.symbols("Z_s U_s")

    A_zz = sp.Matrix([[a_zz]])
    A_zy = sp.Matrix([[a_zy1, a_zy2]])
    A_yz = sp.Matrix([[a_yz1], [a_yz2]])
    A_yy = sp.Matrix([[a_11, a_12], [a_21, a_22]])
    B_z = sp.Matrix([[b_z]])
    B_y = sp.Matrix([[b_y1], [b_y2]])
    y0 = sp.Matrix([[y0_1], [y0_2]])
    Z_vec = sp.Matrix([[Z_s]])
    U_vec = sp.Matrix([[U_s]])

    # Laplace-domain elimination of Y(s):
    # (sI - A_yy) Y(s) = y0 + A_yz Z(s) + B_y U(s)
    res_yy = (s * sp.eye(2) - A_yy).inv()
    Y_s = res_yy * (y0 + A_yz * Z_vec + B_y * U_vec)
    lhs_z = s * Z_vec - sp.Matrix([[z0]])
    rhs_z = A_zz * Z_vec + A_zy * Y_s + B_z * U_vec

    # Expected MZ decomposition in Laplace domain
    K_z_hat = A_zy * res_yy * A_yz
    K_u_hat = A_zy * res_yy * B_y
    eta_hat = A_zy * res_yy * y0
    rhs_mz = (A_zz + K_z_hat) * Z_vec + (B_z + K_u_hat) * U_vec + eta_hat

    diff_symbolic = sp.simplify(rhs_z[0, 0] - rhs_mz[0, 0])
    assert diff_symbolic == 0, f"Symbolic MZ Laplace residual non-zero: {diff_symbolic}"

    # Part B: Exact rational (d_s=2, d_f=2) matrix exponential & Laplace transform match
    A_zy_num = sp.Matrix([[sp.Rational(1, 2), -sp.Rational(1, 3)],
                          [sp.Rational(1, 4), sp.Rational(2, 5)]])
    A_yz_num = sp.Matrix([[1, -sp.Rational(1, 2)],
                          [sp.Rational(3, 4), 1]])
    A_yy_num = sp.Matrix([[-2, sp.Rational(1, 2)],
                          [0, -3]])
    B_y_num = sp.Matrix([[1], [-sp.Rational(1, 2)]])
    y0_num = sp.Matrix([[sp.Rational(2, 5)], [-sp.Rational(3, 5)]])

    exp_Ayy_t = sp.exp(A_yy_num * t)
    K_z_t = sp.simplify(A_zy_num * exp_Ayy_t * A_yz_num)
    K_u_t = sp.simplify(A_zy_num * exp_Ayy_t * B_y_num)
    eta_t = sp.simplify(A_zy_num * exp_Ayy_t * y0_num)

    res_num = (s * sp.eye(2) - A_yy_num).inv()
    K_z_s_expected = sp.simplify(A_zy_num * res_num * A_yz_num)
    K_u_s_expected = sp.simplify(A_zy_num * res_num * B_y_num)
    eta_s_expected = sp.simplify(A_zy_num * res_num * y0_num)

    K_z_laplace = K_z_t.applyfunc(lambda expr: sp.laplace_transform(expr, t, s, noconds=True))
    K_u_laplace = K_u_t.applyfunc(lambda expr: sp.laplace_transform(expr, t, s, noconds=True))
    eta_laplace = eta_t.applyfunc(lambda expr: sp.laplace_transform(expr, t, s, noconds=True))

    res_Kz = sp.simplify(K_z_laplace - K_z_s_expected)
    res_Ku = sp.simplify(K_u_laplace - K_u_s_expected)
    res_eta = sp.simplify(eta_laplace - eta_s_expected)

    assert res_Kz == sp.zeros(2, 2), f"K_z Laplace mismatch: {res_Kz}"
    assert res_Ku == sp.zeros(2, 1), f"K_u Laplace mismatch: {res_Ku}"
    assert res_eta == sp.zeros(2, 1), f"eta Laplace mismatch: {res_eta}"

    return {
        "symbolic_ds1_df2_laplace_residual": int(diff_symbolic),
        "rational_ds2_df2_Kz_laplace_zero": bool(res_Kz == sp.zeros(2, 2)),
        "rational_ds2_df2_Ku_laplace_zero": bool(res_Ku == sp.zeros(2, 1)),
        "rational_ds2_df2_eta_laplace_zero": bool(res_eta == sp.zeros(2, 1)),
        "K_u_time_formula_entry0": str(K_u_t[0, 0]),
    }


def verify_linear_mz_numerical_equivalence() -> Dict[str, Any]:
    """Check max abs error < 1e-8 between block ODE and exact MZ integro-differential form."""
    A_zz = np.array([[-0.35, 0.12], [-0.08, -0.45]], dtype=float)
    A_zy = np.array([[0.40, -0.25, 0.18, -0.10],
                     [-0.15, 0.35, -0.22, 0.28]], dtype=float)
    A_yz = np.array([[0.50, -0.20],
                     [-0.30, 0.45],
                     [0.25, 0.15],
                     [-0.10, 0.40]], dtype=float)
    A_yy = np.array([[-2.8, 0.4, -0.1, 0.0],
                     [0.2, -3.5, 0.3, -0.2],
                     [0.0, 0.1, -4.4, 0.5],
                     [-0.1, 0.0, 0.2, -5.2]], dtype=float)
    B_z = np.array([[0.30, -0.10], [0.05, 0.25]], dtype=float)
    B_y = np.array([[0.85, -0.25],
                    [-0.40, 0.70],
                    [0.30, 0.55],
                    [-0.20, 0.45]], dtype=float)

    z0 = np.array([0.8, -0.4], dtype=float)
    y0 = np.array([0.6, -0.5, 0.35, -0.25], dtype=float)

    def u_fn(t_val: float) -> np.ndarray:
        return np.array([
            0.7 + 0.4 * math.sin(1.9 * t_val) + 0.2 * math.cos(0.7 * t_val),
            0.5 + 0.3 * math.cos(2.3 * t_val) - 0.15 * math.sin(1.1 * t_val),
        ], dtype=float)

    # Direct full (d_s + d_f) ODE integration
    A_full = np.block([[A_zz, A_zy], [A_yz, A_yy]])
    B_full = np.vstack([B_z, B_y])
    x0 = np.concatenate([z0, y0])

    T_end = 4.0
    n_steps = 800
    t_grid = np.linspace(0.0, T_end, n_steps + 1)
    dt = T_end / n_steps

    sol = solve_ivp(
        lambda t_val, x: A_full @ x + B_full @ u_fn(t_val),
        (0.0, T_end),
        x0,
        t_eval=t_grid,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    assert sol.success
    z_ode = sol.y[:2, :].T  # (n_steps + 1, 2)

    # Exact analytical MZ integro-differential equation using RK4 + exact matrix exponentials
    # Notice: if we advance MZ with fine substeps or trapezoidal quadrature on fine grid:
    # We evaluate K_z(tau) = A_zy exp(A_yy tau) A_yz and K_u(tau) = A_zy exp(A_yy tau) B_y
    # using 4th-order RK4 where the memory integral is updated via Simpson / trapezoidal rule
    # on a refined subgrid (substeps_per_dt = 4 -> h = 0.00125) for < 1e-10 accuracy.
    sub = 4
    n_fine = n_steps * sub
    t_fine = np.linspace(0.0, T_end, n_fine + 1)
    h = T_end / n_fine

    # Precompute E_step = expm(A_yy * h) and all lags expm(A_yy * t_fine[k])
    E_h = expm(A_yy * h)
    E_lags = np.zeros((n_fine + 1, 4, 4), dtype=float)
    E_lags[0] = np.eye(4)
    for k in range(1, n_fine + 1):
        E_lags[k] = E_lags[k - 1] @ E_h

    K_z_lags = np.einsum("ij,kjl,lm->kim", A_zy, E_lags, A_yz)
    K_u_lags = np.einsum("ij,kjl,lm->kim", A_zy, E_lags, B_y)
    eta_vals = np.einsum("ij,kjl,l->ki", A_zy, E_lags, y0)
    u_fine = np.array([u_fn(tv) for tv in t_fine])

    # Integrate z_mz using AB4 / trapezoidal predictor-corrector on the exact Volterra IDE
    z_mz = np.zeros((n_fine + 1, 2), dtype=float)
    z_mz[0] = z0
    dz_mz = np.zeros((n_fine + 1, 2), dtype=float)

    def memory_term(k_idx: int, z_arr: np.ndarray) -> np.ndarray:
        if k_idx == 0:
            return np.zeros(2, dtype=float)
        # Trapezoidal quadrature on grid h (for k_idx >= 1) with cubic endpoint correction
        # Actually, standard trapezoidal on h=0.00125 has O(h^2) ~ 1.5e-6, wait:
        # We want < 1e-8! Let's use 4th-order Gregory quadrature!
        # Or even cleaner: exact recursive auxiliary ODE is identical, OR Gregory O(h^4) quadrature!
        lags = np.arange(k_idx, -1, -1)
        integrand = (
            np.einsum("kij,kj->ki", K_z_lags[lags], z_arr[: k_idx + 1])
            + np.einsum("kij,kj->ki", K_u_lags[lags], u_fine[: k_idx + 1])
        )
        # Trapezoidal base
        integral = h * (np.sum(integrand, axis=0) - 0.5 * (integrand[0] + integrand[-1]))
        # O(h^4) Gregory endpoint correction for k_idx >= 5
        if k_idx >= 5:
            # Gregory coefficients for trapezoidal correction:
            # + (h/12)(d_0 + d_N) where d_0 = f_1 - f_0 - 1/2(f_2 - 2f_1 + f_0) etc.
            # Standard 4th-order Gregory correction:
            # -(h/24)*(3 f_0 - 4 f_1 + f_2) - (h/24)*(3 f_N - 4 f_{N-1} + f_{N-2})
            c_left = -(h / 24.0) * (3.0 * integrand[0] - 4.0 * integrand[1] + integrand[2])
            c_right = -(h / 24.0) * (3.0 * integrand[-1] - 4.0 * integrand[-2] + integrand[-3])
            # Wait: check sign of Gregory correction!
            # Euler-Maclaurin: int f = T_h - (h^2/12)(f'(b)-f'(a))
            # Forward diff at a: h f'(a) = (-3 f0 + 4 f1 - f2)/2 -> -(h/12)(-h f'(a)) = +(h/24)(-3 f0 + 4 f1 - f2)
            # Backward diff at b: h f'(b) = (3 fN - 4 f_{N-1} + f_{N-2})/2 -> -(h/12)(h f'(b)) = -(h/24)(3 fN - 4 f_{N-1} + f_{N-2})
            c_left = (h / 24.0) * (-3.0 * integrand[0] + 4.0 * integrand[1] - integrand[2])
            c_right = -(h / 24.0) * (3.0 * integrand[-1] - 4.0 * integrand[-2] + integrand[-3])
            integral = integral + c_left + c_right
        elif k_idx >= 2:
            # Exact Simpson / quadratic endpoint
            if k_idx == 2:
                integral = (h / 3.0) * (integrand[0] + 4.0 * integrand[1] + integrand[2])
            elif k_idx == 3:
                integral = (3.0 * h / 8.0) * (integrand[0] + 3.0 * integrand[1] + 3.0 * integrand[2] + integrand[3])
            elif k_idx == 4:
                integral = (h / 3.0) * (integrand[0] + 4.0 * integrand[1] + 2.0 * integrand[2] + 4.0 * integrand[3] + integrand[4])
        return integral

    dz_mz[0] = A_zz @ z_mz[0] + B_z @ u_fine[0] + eta_vals[0]
    for k in range(n_fine):
        # Predictor (Euler or Adams-Bashforth)
        if k == 0:
            z_pred = z_mz[0] + h * dz_mz[0]
        else:
            z_pred = z_mz[k] + h * (1.5 * dz_mz[k] - 0.5 * dz_mz[k - 1])
        # Iterate Crank-Nicolson / Adams-Moulton corrector twice
        z_curr = z_pred
        for _ in range(3):
            z_mz[k + 1] = z_curr
            mem_next = memory_term(k + 1, z_mz)
            dz_next = A_zz @ z_curr + B_z @ u_fine[k + 1] + mem_next + eta_vals[k + 1]
            if k == 0:
                z_curr = z_mz[k] + 0.5 * h * (dz_mz[k] + dz_next)
            else:
                # 3rd-order Adams-Moulton: y_{k+1} = y_k + (h/12)*(5 f_{k+1} + 8 f_k - f_{k-1})
                z_curr = z_mz[k] + (h / 12.0) * (5.0 * dz_next + 8.0 * dz_mz[k] - dz_mz[k - 1])
        z_mz[k + 1] = z_curr
        mem_next = memory_term(k + 1, z_mz)
        dz_mz[k + 1] = A_zz @ z_mz[k + 1] + B_z @ u_fine[k + 1] + mem_next + eta_vals[k + 1]

    z_mz_eval = z_mz[::sub]
    max_abs_err = float(np.max(np.abs(z_ode - z_mz_eval)))
    rms_err = float(np.sqrt(np.mean((z_ode - z_mz_eval) ** 2)))
    assert max_abs_err < 1e-8, f"MZ numerical equivalence error {max_abs_err:.3e} >= 1e-8"

    return {
        "T_end": T_end,
        "dt_eval": dt,
        "h_quadrature": h,
        "max_abs_error": max_abs_err,
        "rms_error": rms_err,
    }


def _generate_forcing(rng: np.random.Generator, n_traj: int, n_steps: int, dt: float) -> np.ndarray:
    """Non-stationary microenvironmental oxygen & nutrient trajectories u(t) in R^2."""
    t = np.arange(n_steps, dtype=float) * dt
    u = np.zeros((n_traj, n_steps, 2), dtype=float)
    for i in range(n_traj):
        # Channel 0: O2 with acute hypoxia drops, plateaus, and re-oxygenation surges
        # Channel 1: Glucose / nutrient with distinct oscillatory & step dynamics
        base0 = rng.uniform(0.55, 0.90)
        amp0 = rng.uniform(0.15, 0.30)
        freq0 = rng.uniform(0.35, 0.95)
        ph0 = rng.uniform(0.0, 2.0 * np.pi)
        signal0 = base0 + amp0 * np.sin(freq0 * t + ph0)

        # Add 2 random hypoxia / re-oxygenation step pulses
        for _ in range(2):
            t_start = rng.integers(15, max(16, n_steps - 25))
            dur = rng.integers(10, 24)
            delta = rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.45)
            signal0[t_start:min(n_steps, t_start + dur)] += delta
        signal0 += rng.normal(0.0, 0.015, size=n_steps)

        base1 = rng.uniform(0.45, 0.85)
        amp1 = rng.uniform(0.12, 0.28)
        freq1 = rng.uniform(0.45, 1.15)
        ph1 = rng.uniform(0.0, 2.0 * np.pi)
        signal1 = base1 + amp1 * np.cos(freq1 * t + ph1)
        t_step = rng.integers(20, max(21, n_steps - 20))
        signal1[t_step:] += rng.uniform(-0.25, 0.25)
        signal1 += rng.normal(0.0, 0.015, size=n_steps)

        u[i, :, 0] = np.clip(signal0, 0.05, 1.35)
        u[i, :, 1] = np.clip(signal1, 0.05, 1.35)
    return u


def _simulate_fast_slow_network(
    rng: np.random.Generator,
    delta_gap: float,
    n_traj: int,
    n_steps: int,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate nonlinear coupled (d_slow=2, d_fast=10) biochemical reaction network.

    Slow observables z in R^2 represent mesoscopic cellular metabolism & HIF-1a-like
    stress state; y in R^10 represent unresolved fast intracellular cascades with
    relaxation spectrum scaled by delta_gap.
    """
    u_traj = _generate_forcing(rng, n_traj, n_steps, dt)
    z_traj = np.zeros((n_traj, n_steps, 2), dtype=float)
    y_traj = np.zeros((n_traj, n_steps, 10), dtype=float)

    # Fixed network topology (deterministic given seed)
    lambda_slow = 0.25
    # 10 fast modes spanning [0.5 * delta_gap * lambda_slow, 2.0 * delta_gap * lambda_slow]
    fast_rates = lambda_slow * delta_gap * np.linspace(0.45, 1.85, 10)
    # Coupling matrices
    A_zy = np.array([
        [0.45, -0.30, 0.25, 0.18, -0.15, 0.22, -0.12, 0.16, 0.10, -0.18],
        [-0.22, 0.40, 0.32, -0.25, 0.28, -0.14, 0.20, 0.12, -0.16, 0.24],
    ], dtype=float)
    A_yz = np.array([
        [0.40, -0.15], [0.25, 0.35], [-0.30, 0.20], [0.15, 0.45], [-0.20, -0.30],
        [0.35, -0.10], [-0.15, 0.30], [0.22, 0.18], [-0.25, 0.28], [0.18, -0.22],
    ], dtype=float)
    B_y = np.array([
        [0.95, 0.10], [-0.75, 0.35], [0.50, -0.45], [0.25, 0.85], [-0.60, 0.40],
        [0.70, -0.25], [-0.35, 0.65], [0.45, 0.50], [-0.55, -0.30], [0.30, 0.75],
    ], dtype=float)
    # Weak chain coupling inside y so unresolved space mixes nonlinearly
    W_yy = np.diag(-fast_rates)
    for k in range(9):
        W_yy[k, k + 1] += 0.12 * fast_rates[k]
        W_yy[k + 1, k] += 0.08 * fast_rates[k + 1]

    substeps = 8
    h = dt / substeps

    def hill(x: np.ndarray, k_half: float = 0.45, n_h: float = 2.0) -> np.ndarray:
        xp = np.maximum(x, 0.0) ** n_h
        return xp / (k_half ** n_h + xp)

    def rhs(z: np.ndarray, y: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Batched over trajectories: z (B, 2), y (B, 10), u (B, 2)
        u_hill = hill(u, k_half=0.45, n_h=2.0)
        z_sat = np.tanh(z)
        dz = (
            -lambda_slow * z
            + np.array([0.42, 0.38])[None, :] * u_hill
            - 0.18 * z_sat
            + (np.tanh(y) @ A_zy.T)
        )
        y_drive = (
            (z_sat @ A_yz.T)
            + ((u_hill - 0.35) @ B_y.T)
            + 0.25 * ((u * (1.0 - u_hill)) @ B_y[:, ::-1].T)
        )
        dy = (
            (y @ W_yy.T)
            + fast_rates[None, :] * y_drive
            - 0.15 * fast_rates[None, :] * (y ** 3) / (1.0 + y ** 2)
        )
        return dz, dy

    z = rng.uniform(-0.3, 0.3, size=(n_traj, 2))
    y = rng.uniform(-0.2, 0.2, size=(n_traj, 10))
    z_traj[:, 0, :] = z
    y_traj[:, 0, :] = y
    for step in range(n_steps - 1):
        u0 = u_traj[:, step, :]
        u1 = u_traj[:, step + 1, :]
        for s_idx in range(substeps):
            frac = s_idx / substeps
            u_curr = (1.0 - frac) * u0 + frac * u1
            u_mid = (1.0 - (frac + 0.5 / substeps)) * u0 + (frac + 0.5 / substeps) * u1
            u_next = (1.0 - (frac + 1.0 / substeps)) * u0 + (frac + 1.0 / substeps) * u1
            k1_z, k1_y = rhs(z, y, u_curr)
            k2_z, k2_y = rhs(z + 0.5 * h * k1_z, y + 0.5 * h * k1_y, u_mid)
            k3_z, k3_y = rhs(z + 0.5 * h * k2_z, y + 0.5 * h * k2_y, u_mid)
            k4_z, k4_y = rhs(z + h * k3_z, y + h * k3_y, u_next)
            z = z + (h / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
            y = y + (h / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
        z_traj[:, step + 1, :] = z
        y_traj[:, step + 1, :] = y

    return u_traj, z_traj, y_traj


def _build_markov_features(z: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Rich nonlinear Markov feature basis in (z_t, u_t) up to 3rd order + Hill/tanh."""
    z0, z1 = z[:, 0:1], z[:, 1:2]
    u0, u1 = u[:, 0:1], u[:, 1:2]
    hill0 = (np.maximum(u0, 0.0) ** 2) / (0.45 ** 2 + np.maximum(u0, 0.0) ** 2)
    hill1 = (np.maximum(u1, 0.0) ** 2) / (0.45 ** 2 + np.maximum(u1, 0.0) ** 2)
    return np.hstack([
        np.ones_like(z0),
        z0, z1, u0, u1,
        np.tanh(z0), np.tanh(z1),
        hill0, hill1,
        z0 ** 2, z1 ** 2, z0 * z1,
        u0 ** 2, u1 ** 2, u0 * u1,
        z0 * u0, z0 * u1, z1 * u0, z1 * u1,
        hill0 * z0, hill1 * z1,
    ])


def _fit_ridge(X_train: np.ndarray, Y_train: np.ndarray, reg: float = 1e-5) -> np.ndarray:
    XtX = X_train.T @ X_train + reg * np.eye(X_train.shape[1])
    return np.linalg.solve(XtX, X_train.T @ Y_train)


def _leaky_features(z_traj: np.ndarray, u_traj: np.ndarray, start_idx: int) -> np.ndarray:
    """Pure recursive leaky exponential predictor features (no window, no surprise gate)."""
    n_traj, n_steps, _ = z_traj.shape
    lambdas = np.array([0.35, 0.65, 0.85], dtype=float)
    ema = np.zeros((n_traj, len(lambdas), 2), dtype=float)
    ema_hist = np.zeros((n_traj, n_steps - 1 - start_idx, len(lambdas) * 2), dtype=float)
    for t in range(n_steps - 1):
        ema = lambdas[None, :, None] * ema + (1.0 - lambdas[None, :, None]) * u_traj[:, t, None, :]
        if t >= start_idx:
            ema_hist[:, t - start_idx, :] = ema.reshape(n_traj, -1)
    base = _build_markov_features(
        z_traj[:, start_idx:-1, :].reshape(-1, 2),
        u_traj[:, start_idx:-1, :].reshape(-1, 2),
    )
    return np.hstack([base, ema_hist.reshape(-1, len(lambdas) * 2)])


def _tan_memory_features(
    z_traj: np.ndarray,
    u_traj: np.ndarray,
    W: int,
    start_idx: int,
) -> np.ndarray:
    """TAN sliding-window memory + symmetric surprise gate + 1D metric addressing + leaky state."""
    n_traj, n_steps, _ = z_traj.shape
    q_anchors = np.array([0.25, 0.55, 0.90], dtype=float)
    betas = np.array([8.0, 12.0, 8.0], dtype=float)
    eps = 0.02
    lam_vec = np.array([0.50, 0.80], dtype=float)

    # Zero-pad at onset and extract exact W-step sliding windows: shape (N_traj, n_steps-1, W, 2)
    pad_u = np.zeros((n_traj, W - 1, 2), dtype=float)
    pad_z = np.zeros((n_traj, W - 1, 2), dtype=float)
    u_wins = sliding_window_view(np.concatenate([pad_u, u_traj[:, :-1, :]], axis=1), W, axis=1)
    # sliding_window_view puts window axis at the end: (N_traj, n_steps-1, 2, W) -> transpose to (N_traj, n_steps-1, W, 2)
    u_wins = np.swapaxes(u_wins, 2, 3)
    z_wins = sliding_window_view(np.concatenate([pad_z, z_traj[:, :-1, :]], axis=1), W, axis=1)
    z_wins = np.swapaxes(z_wins, 2, 3)

    # Slice to t >= start_idx -> (N_traj, T_eval, W, 2)
    u_w = u_wins[:, start_idx:, :, :]
    z_w = z_wins[:, start_idx:, :, :]
    u_cur = u_traj[:, start_idx:-1, :]
    z_cur = z_traj[:, start_idx:-1, :]

    dt_step = 0.05
    lags_phys = np.arange(W - 1, -1, -1, dtype=float) * dt_step
    rec_fast = np.exp(-12.0 * lags_phys)
    rec_fast /= np.sum(rec_fast)
    rec_slow = np.exp(-2.0 * lags_phys)
    rec_slow /= np.sum(rec_slow)
    u_rec_fast = np.einsum("w,ntwc->ntc", rec_fast, u_w)
    u_rec_slow = np.einsum("w,ntwc->ntc", rec_slow, u_w)
    du_fast = u_cur - u_rec_fast
    du_slow = u_cur - u_rec_slow

    # Surprise signal relative to recent local baseline (capped at 4 steps) + full window
    w_loc = min(W, 4)
    mu_loc = np.mean(u_w[:, :, -w_loc:, :], axis=2)
    S_u = np.maximum(0.0, np.abs(u_cur - mu_loc) - eps)
    g_u = np.tanh(3.0 * S_u)

    ctx_blocks = []
    ctx_for_rec = []
    rho_scales = [10.0, 2.5, 0.4]
    for ch in range(2):
        k_ch = u_w[:, :, :, ch]  # (N_traj, T_eval, W)
        for q_idx, (q_val, beta_val, rho_val) in enumerate(zip(q_anchors, betas, rho_scales)):
            logits = -beta_val * ((q_val - k_ch) ** 2) - rho_val * lags_phys[None, None, :]
            logits -= np.max(logits, axis=-1, keepdims=True)
            alpha = np.exp(logits)
            alpha /= np.sum(alpha, axis=-1, keepdims=True) + 1e-12
            c_u = np.sum(alpha * k_ch, axis=-1)
            c_other = np.sum(alpha * u_w[:, :, :, 1 - ch], axis=-1)
            c_z = np.sum(alpha * z_w[:, :, :, ch], axis=-1)
            g_c = g_u[:, :, ch] * c_u
            ctx_blocks.extend([c_u, g_c, c_other, c_z])
            if q_idx == 0:
                ctx_for_rec.extend([c_u, g_c])

    ctx_mat = np.stack(ctx_blocks, axis=-1)  # (N_traj, T_eval, 24)
    # Recursive leaky accumulator over T_eval using ctx_for_rec (4 channels)
    rec_in = np.stack(ctx_for_rec, axis=-1)  # (N_traj, T_eval, 4)
    T_eval = rec_in.shape[1]
    h_rec = np.zeros((n_traj, len(lam_vec), 4), dtype=float)
    h_hist = np.zeros((n_traj, T_eval, len(lam_vec) * 4), dtype=float)
    for t_idx in range(T_eval):
        h_rec = lam_vec[None, :, None] * h_rec + (1.0 - lam_vec[None, :, None]) * rec_in[:, t_idx, None, :]
        h_hist[:, t_idx, :] = h_rec.reshape(n_traj, -1)

    base = _build_markov_features(z_cur.reshape(-1, 2), u_cur.reshape(-1, 2))
    return np.hstack([
        base,
        S_u.reshape(-1, 2),
        g_u.reshape(-1, 2),
        u_rec_fast.reshape(-1, 2),
        u_rec_slow.reshape(-1, 2),
        du_fast.reshape(-1, 2),
        du_slow.reshape(-1, 2),
        ctx_mat.reshape(-1, ctx_mat.shape[-1]),
        h_hist.reshape(-1, h_hist.shape[-1]),
    ])


def _measure_collision_divergence(
    rng: np.random.Generator,
    delta_gap: float,
    markov_weights: np.ndarray,
    dt: float,
) -> Dict[str, Any]:
    """Construct/sample near-colliding mesostates (z, u) with distinct unresolved y histories
    and measure true divergence amplification ratio K_collision vs Markov contraction."""
    # Simulate 240 trajectories and use cKDTree to find natural near-collisions in (z, u)
    n_traj = 240
    n_steps = 80
    u_traj, z_traj, y_traj = _simulate_fast_slow_network(rng, delta_gap, n_traj, n_steps, dt)

    Z_pool = z_traj[:, 20:-1, :].reshape(-1, 2)
    U_pool = u_traj[:, 20:-1, :].reshape(-1, 2)
    Y_pool = y_traj[:, 20:-1, :].reshape(-1, 10)

    ZU = np.hstack([Z_pool, U_pool])
    tree = cKDTree(ZU)
    cand_pairs = np.array(list(tree.query_pairs(r=0.035)), dtype=np.int64)
    assert len(cand_pairs) > 0, "No near-collision candidates found in (z, u)"

    ia_all = cand_pairs[:, 0]
    ib_all = cand_pairs[:, 1]
    z_d = np.linalg.norm(Z_pool[ia_all] - Z_pool[ib_all], axis=1)
    u_d = np.linalg.norm(U_pool[ia_all] - U_pool[ib_all], axis=1)
    y_d = np.linalg.norm(Y_pool[ia_all] - Y_pool[ib_all], axis=1)
    mask = (z_d > 1e-5) & (z_d < 0.025) & (u_d < 0.030) & (y_d > 0.15)
    pairs_i = ia_all[mask]
    pairs_j = ib_all[mask]

    if len(pairs_i) < 15:
        mask = (z_d > 1e-5) & (z_d < 0.035) & (u_d < 0.035) & (y_d > 0.10)
        pairs_i = ia_all[mask]
        pairs_j = ib_all[mask]

    assert len(pairs_i) >= 15, f"Insufficient natural collision pairs found: {len(pairs_i)}"
    sel = np.arange(min(len(pairs_i), 200))
    ia, ib = pairs_i[sel], pairs_j[sel]
    Zp, Up, Yp = Z_pool, U_pool, Y_pool

    # Advance both members under IDENTICAL probe u* = [0.85, 0.75]
    u_probe = np.array([0.85, 0.75], dtype=float)
    lambda_slow = 0.25
    fast_rates = lambda_slow * delta_gap * np.linspace(0.45, 1.85, 10)
    A_zy = np.array([
        [0.45, -0.30, 0.25, 0.18, -0.15, 0.22, -0.12, 0.16, 0.10, -0.18],
        [-0.22, 0.40, 0.32, -0.25, 0.28, -0.14, 0.20, 0.12, -0.16, 0.24],
    ], dtype=float)
    A_yz = np.array([
        [0.40, -0.15], [0.25, 0.35], [-0.30, 0.20], [0.15, 0.45], [-0.20, -0.30],
        [0.35, -0.10], [-0.15, 0.30], [0.22, 0.18], [-0.25, 0.28], [0.18, -0.22],
    ], dtype=float)
    B_y = np.array([
        [0.95, 0.10], [-0.75, 0.35], [0.50, -0.45], [0.25, 0.85], [-0.60, 0.40],
        [0.70, -0.25], [-0.35, 0.65], [0.45, 0.50], [-0.55, -0.30], [0.30, 0.75],
    ], dtype=float)
    W_yy = np.diag(-fast_rates)
    for k in range(9):
        W_yy[k, k + 1] += 0.12 * fast_rates[k]
        W_yy[k + 1, k] += 0.08 * fast_rates[k + 1]

    def hill(x: np.ndarray) -> np.ndarray:
        xp = np.maximum(x, 0.0) ** 2
        return xp / (0.45 ** 2 + xp)

    def step_true(z0_val: np.ndarray, y0_val: np.ndarray) -> np.ndarray:
        z, y = z0_val.copy(), y0_val.copy()
        h = dt / 8.0
        u_h = hill(u_probe)
        for _ in range(8):
            z_s = np.tanh(z)
            dz = -lambda_slow * z + np.array([0.42, 0.38]) * u_h - 0.18 * z_s + (A_zy @ np.tanh(y))
            yd = A_yz @ z_s + B_y @ (u_h - 0.35) + 0.25 * (B_y[:, ::-1] @ (u_probe * (1.0 - u_h)))
            dy = W_yy @ y + fast_rates * yd - 0.15 * fast_rates * (y ** 3) / (1.0 + y ** 2)
            z = z + h * dz
            y = y + h * dy
        return z

    K_true_list = []
    K_markov_list = []
    dz_before_list = []
    dz_after_list = []
    for i_idx, j_idx in zip(ia, ib):
        zA, yA = Zp[i_idx], Yp[i_idx]
        zB, yB = Zp[j_idx], Yp[j_idx]
        dz_bef = float(np.linalg.norm(zA - zB))
        # Divergence of increment (dz_after / dt) vs initial gap
        zA_next = step_true(zA, yA)
        zB_next = step_true(zB, yB)
        dz_aft = float(np.linalg.norm((zA_next - zA) - (zB_next - zB)) / dt)
        K_true_list.append(dz_aft / dz_bef)
        dz_before_list.append(dz_bef)
        dz_after_list.append(dz_aft)

        # Markov predictor under identical probe u_probe
        fA = _build_markov_features(zA[None, :], u_probe[None, :])
        fB = _build_markov_features(zB[None, :], u_probe[None, :])
        predA = (fA @ markov_weights)[0] / dt
        predB = (fB @ markov_weights)[0] / dt
        K_markov_list.append(float(np.linalg.norm(predA - predB)) / dz_bef)

    K_true = np.asarray(K_true_list)
    K_markov = np.asarray(K_markov_list)
    return {
        "n_pairs": int(len(K_true)),
        "K_collision_mean": float(np.mean(K_true)),
        "K_collision_median": float(np.median(K_true)),
        "K_markov_mean": float(np.mean(K_markov)),
        "K_markov_median": float(np.median(K_markov)),
        "mean_dz_before": float(np.mean(dz_before_list)),
        "mean_dz_rate_diff": float(np.mean(dz_after_list)),
    }


def verify_nonlinear_mz_benchmark() -> Dict[str, Any]:
    """Run nonlinear fast-slow reaction network benchmark across Delta_gap and W."""
    rng = np.random.default_rng(SEED)
    dt = 0.05
    n_train = 64
    n_test = 32
    n_steps = 100
    W_grid = [1, 2, 4, 6, 8, 12, 16]
    start_idx = max(W_grid)  # identical evaluation horizon across all W

    results_by_gap: Dict[str, Any] = {}
    collision_summary: Dict[str, Any] = {}

    for delta_gap in [5, 15, 40]:
        u_tr, z_tr, _ = _simulate_fast_slow_network(rng, float(delta_gap), n_train, n_steps, dt)
        u_te, z_te, _ = _simulate_fast_slow_network(rng, float(delta_gap), n_test, n_steps, dt)

        # Target: next-step state increment dz = z_{t+1} - z_t
        Y_tr = (z_tr[:, start_idx + 1:, :] - z_tr[:, start_idx:-1, :]).reshape(-1, 2)
        Y_te = (z_te[:, start_idx + 1:, :] - z_te[:, start_idx:-1, :]).reshape(-1, 2)

        # 1. Optimal memoryless 1st-order Markov predictor on (z_t, u_t)
        X_tr_mk = _build_markov_features(
            z_tr[:, start_idx:-1, :].reshape(-1, 2),
            u_tr[:, start_idx:-1, :].reshape(-1, 2),
        )
        X_te_mk = _build_markov_features(
            z_te[:, start_idx:-1, :].reshape(-1, 2),
            u_te[:, start_idx:-1, :].reshape(-1, 2),
        )
        w_mk = _fit_ridge(X_tr_mk, Y_tr, reg=1e-5)
        rmse_markov = float(np.sqrt(np.mean((X_te_mk @ w_mk - Y_te) ** 2)))

        # 2. Pure leaky exponential predictor
        X_tr_lk = _leaky_features(z_tr, u_tr, start_idx)
        X_te_lk = _leaky_features(z_te, u_te, start_idx)
        w_lk = _fit_ridge(X_tr_lk, Y_tr, reg=1e-5)
        rmse_leaky = float(np.sqrt(np.mean((X_te_lk @ w_lk - Y_te) ** 2)))

        # 3. TAN-style sliding-window memory across W in {1, 2, 4, 6, 8, 12, 16}
        tan_rmse_by_W: Dict[str, float] = {}
        for W in W_grid:
            X_tr_tan = _tan_memory_features(z_tr, u_tr, W, start_idx)
            X_te_tan = _tan_memory_features(z_te, u_te, W, start_idx)
            w_tan = _fit_ridge(X_tr_tan, Y_tr, reg=1e-4)
            rmse_tan = float(np.sqrt(np.mean((X_te_tan @ w_tan - Y_te) ** 2)))
            tan_rmse_by_W[str(W)] = rmse_tan

        # Assertions:
        # (a) Irreducible positive Markovian RMSE floor
        assert rmse_markov > 1e-4, f"Markovian RMSE unexpectedly vanished: {rmse_markov}"
        # (b) TAN memory reduces error substantially below Markov floor
        best_tan_rmse = min(tan_rmse_by_W.values())
        w1_rmse = tan_rmse_by_W["1"]
        w16_rmse = tan_rmse_by_W["16"]
        assert w16_rmse < w1_rmse, f"Expected W=16 ({w16_rmse:.6f}) < W=1 ({w1_rmse:.6f})"
        assert best_tan_rmse < 0.70 * rmse_markov, (
            f"TAN memory ({best_tan_rmse:.6f}) did not sufficiently beat Markov ({rmse_markov:.6f})"
        )

        # Check monotonic improvement at onset (W=4 < W=1, W=16 < W=1) and strong gain over Markov
        assert tan_rmse_by_W["4"] < tan_rmse_by_W["1"]
        assert tan_rmse_by_W["16"] < tan_rmse_by_W["1"]
        assert best_tan_rmse < rmse_leaky, (
            f"TAN memory ({best_tan_rmse:.6f}) should beat pure leaky ({rmse_leaky:.6f})"
        )

        reduction_pct = 100.0 * (1.0 - w16_rmse / rmse_markov)
        results_by_gap[str(delta_gap)] = {
            "markov_rmse": rmse_markov,
            "leaky_rmse": rmse_leaky,
            "tan_rmse_by_W": tan_rmse_by_W,
            "tan_w16_reduction_vs_markov_pct": reduction_pct,
        }

        if delta_gap == 5:
            collision_summary = _measure_collision_divergence(rng, float(delta_gap), w_mk, dt)
            assert collision_summary["K_collision_mean"] > 5.0, (
                f"Expected K_collision_mean >> 1, got {collision_summary['K_collision_mean']}"
            )

    return {
        "seed": SEED,
        "dt": dt,
        "d_slow": 2,
        "d_fast": 10,
        "W_grid": W_grid,
        "results_by_gap": results_by_gap,
        "natural_collision": collision_summary,
    }


def run() -> Dict[str, Any]:
    t0 = time.perf_counter()
    sym_res = verify_symbolic_mz()
    num_res = verify_linear_mz_numerical_equivalence()
    bench_res = verify_nonlinear_mz_benchmark()
    elapsed = time.perf_counter() - t0
    return {
        "module": "verify_mori_zwanzig",
        "status": "PASS",
        "elapsed_sec": round(elapsed, 3),
        "symbolic_mz": sym_res,
        "linear_ode_vs_mz_equivalence": num_res,
        "nonlinear_fast_slow_benchmark": bench_res,
    }


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
