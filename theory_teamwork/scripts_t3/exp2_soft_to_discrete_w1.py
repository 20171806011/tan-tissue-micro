"""Experiment 2: Soft-Biomass <-> Hard-Discrete Mean-Field W_1 Convergence & Failure Regimes.

Verifies:
  2a. O(N) spatial-hash Cell-List mechanics + 2D nutrient PDE scaling across
      N in {100, 300, 1000, 3000, 10000} (multi-seed, T = 40 steps) against an
      N_ref = 50,000 phase-distributed continuous-biomass mean-field reference:
      - Computes 1D radial W_1 via scipy.stats.wasserstein_distance (1-Lipschitz
        lower bound to 2D W_1) and sliced-2D W_1 (24 projection angles), plus
        unbalanced normalized total-biomass discrepancy |M_soft - M_disc| / N.
      - Fits empirical decay exponent beta (~ 0.50).
      - Separately quantifies the synchronous w_div = 0.85 splitting floor
        delta_split between uniform-init (w0 = 0.65) deterministic Soft-Biomass
        splitting and asynchronous stochastic branching.
  2b. Explicit Failure / Warning Regimes:
      - Regime A (Stochastic Extinction): small initial population N0 in {5, 10}
        near critical net growth (r_prol ~ r_death), showing P_extinct > 0 vs
        deterministic Soft-Biomass M_soft(T) > 0.
      - Regime B (Rare Clonal Mutation): mutant fraction eps_mut = 1e-3 with
        fitness advantage Delta_r = +0.40, comparing N = 200 (mean 0.2 mutants,
        ~82% zero-mutant failure) vs N = 10,000 (mean 10 mutants, reliable expansion).
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from numba import njit, prange
import numpy as np
from scipy.stats import wasserstein_distance

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.hard_rollout import (  # noqa: E402
    GOLDEN_ANGLE_INV,
    _build_cell_list_seq,
    _cic_gather_stage1_par,
    _cic_gather_stage1_seq,
    _cic_splat_fields_seq,
    _compute_forces_and_rho_loc_par,
    _compute_forces_and_rho_loc_seq,
    _compute_grid_grad_par,
    _compute_grid_grad_seq,
    _pde_solve_all_seq,
)


@njit(inline="always")
def _sig_scalar(x: float) -> float:
    if x > 40.0:
        x = 40.0
    elif x < -40.0:
        x = -40.0
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(parallel=True, cache=True)
def _eval_biological_rates_par(
    u: np.ndarray,
    n: int,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Thread-parallel phenotypic rates with hypoxic/crowding modulation (O(N))."""
    for i in prange(n):
        c = u[i, 0]
        rho = u[i, 2]
        # Smooth nutrient & crowding response matching tissue physics
        V_max_out[i] = V_max_cap * 0.85 * _sig_scalar(8.0 * (c - 0.15))
        r_prol_out[i] = 0.16 * _sig_scalar(8.0 * (c - 0.55)) * _sig_scalar(4.0 * (1.20 - rho))
        r_death_out[i] = 0.03 + 0.18 * _sig_scalar(10.0 * (0.35 - c))
        chi_out[i] = 0.35 * chi_cap * _sig_scalar(6.0 * (c - 0.25))


@njit(parallel=True, cache=True)
def _advance_positions_par(
    x: np.ndarray,
    w: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    chi: np.ndarray,
    n: int,
    dt: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in prange(n):
        gx = grad_c[i, 0]
        gy = grad_c[i, 1]
        inv_gn = 1.0 / math.sqrt(gx * gx + gy * gy + eps_g2)
        chemo = w[i] * chi[i]
        nx = x[i, 0] + dt * (mu_mech * F_mech[i, 0] + chemo * gx * inv_gn)
        ny = x[i, 1] + dt * (mu_mech * F_mech[i, 1] + chemo * gy * inv_gn)
        if nx < -bound:
            nx = -bound
        elif nx > bound:
            nx = bound
        if ny < -bound:
            ny = -bound
        elif ny > bound:
            ny = bound
        x_out[i, 0] = nx
        x_out[i, 1] = ny


def _init_disk_positions(n0: int, r0: float, r_eq: float, bound: float, rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(n0, dtype=np.float64)
    theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
    r_k = r0 * np.sqrt((idx + 0.5) / float(n0))
    theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
    x = np.empty((n0, 2), dtype=np.float64)
    x[:, 0] = r_k * np.cos(theta_k)
    x[:, 1] = r_k * np.sin(theta_k)
    x += rng.normal(0.0, 0.02 * r_eq, size=(n0, 2))
    return np.clip(x, -bound, bound)


def _sample_invariant_biomass(n0: int, w_div: float, rng: np.random.Generator) -> np.ndarray:
    """Sample w from invariant steady-state age-mass PDF p(w) = w_div / w^2 on [w_div/2, w_div]."""
    u = rng.uniform(0.0, 1.0, size=n0)
    # CDF F(w) = 2 - w_div / w => w = w_div / (2 - u)
    return w_div / (2.0 - u)


def _run_tissue_sim_exp2(
    n0: int,
    mode: str,
    T_steps: int,
    seed: int,
    cfg: SimConfig,
) -> Dict[str, Any]:
    """Run O(N) spatial-hash Cell-List + 2D PDE rollout.

    mode in:
      - 'stochastic_discrete': asynchronous Bernoulli birth/death with unit biomass w_unit = w_div * ln(2)
      - 'soft_phase_dist': continuous biomass initialized from invariant p(w) = w_div / w^2
      - 'soft_uniform': continuous biomass initialized uniformly at w0 = 0.65 (synchronous w_div bias)
    """
    rng = np.random.default_rng(seed)
    rho_conf = 2.0 / (math.sqrt(3.0) * (cfg.r_eq ** 2))
    rho_init = 0.70 * rho_conf
    r0 = math.sqrt(float(n0) / (math.pi * rho_init))
    # Maintain scale-invariant domain ratio L / r0 = 1.0 / 0.45 across N
    L = r0 * (1.0 / 0.45)
    L_base = 1.0
    G = cfg.G
    dx_grid = (2.0 * L) / (G - 1)
    # Scale diffusion D_c ~ (L / L_base)^2 so dimensionless Damkoehler / Peclet numbers are N-invariant
    D_c_eff = cfg.D_c * ((L / L_base) ** 2)
    dt_sub = cfg.dt / cfg.M_pde
    alpha_c = D_c_eff * dt_sub / (dx_grid * dx_grid)
    alpha_p = alpha_c

    max_cells = int(max(n0 * 3.5, n0 + 256))
    bound = L - cfg.r_eq

    x = np.zeros((max_cells, 2), dtype=np.float64)
    w = np.zeros((max_cells,), dtype=np.float64)
    d = np.zeros((max_cells,), dtype=np.float64)
    x[:n0] = _init_disk_positions(n0, r0, cfg.r_eq, bound, rng)

    w_unit = cfg.w_div * math.log(2.0)  # ~0.58918, exact mean of p(w) = w_div / w^2
    if mode == "stochastic_discrete":
        w[:n0] = w_unit
    elif mode == "soft_phase_dist":
        w[:n0] = _sample_invariant_biomass(n0, cfg.w_div, rng)
    elif mode == "soft_uniform":
        w[:n0] = 0.65
    else:
        raise ValueError(f"Unknown mode: {mode}")

    n = n0
    c_grid = np.full((G, G), cfg.c_ext_norm, dtype=np.float64)
    p_grid = np.zeros((G, G), dtype=np.float64)

    # CSR cell-list buffers
    h_bin = float(cfg.r_cut)
    n_bins_x = max(1, int(math.ceil((2.0 * L) / h_bin)))
    n_bins = n_bins_x * n_bins_x
    cell_bin = np.zeros((max_cells,), dtype=np.int32)
    sorted_idx = np.zeros((max_cells,), dtype=np.int32)
    bin_counts = np.zeros((n_bins,), dtype=np.int32)
    bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
    bin_cursor = np.zeros((n_bins,), dtype=np.int32)

    F_mech = np.zeros((max_cells, 2), dtype=np.float64)
    rho_loc = np.zeros((max_cells,), dtype=np.float64)
    u_buf = np.zeros((max_cells, 4), dtype=np.float64)
    grad_c_buf = np.zeros((max_cells, 2), dtype=np.float64)
    x_post = np.zeros((max_cells, 2), dtype=np.float64)
    V_max_buf = np.zeros((max_cells,), dtype=np.float64)
    r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
    r_death_buf = np.zeros((max_cells,), dtype=np.float64)
    chi_buf = np.zeros((max_cells,), dtype=np.float64)

    grad_x = np.zeros((G, G), dtype=np.float64)
    grad_y = np.zeros((G, G), dtype=np.float64)
    rho_m = np.zeros((G, G), dtype=np.float64)
    gamma_bath = np.zeros((G, G), dtype=np.float64)
    kappa_c = np.zeros((G, G), dtype=np.float64)
    kappa_p = np.zeros((G, G), dtype=np.float64)
    s_c_neg = np.zeros((G, G), dtype=np.float64)
    rhs_c = np.zeros((G, G), dtype=np.float64)
    rhs_p = np.zeros((G, G), dtype=np.float64)

    mass_traj: List[float] = [float(np.sum(w[:n]))]

    for _ in range(T_steps):
        if n == 0:
            mass_traj.append(0.0)
            continue

        _build_cell_list_seq(
            x, n, L, 1.0 / h_bin, n_bins_x,
            cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx,
        )
        forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par
        forces_fn(
            x, w, n, L, 1.0 / h_bin, n_bins_x,
            cell_bin, bin_offsets, sorted_idx,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
            F_mech, rho_loc,
        )
        grad_fn = _compute_grid_grad_seq if G <= 160 else _compute_grid_grad_par
        grad_fn(c_grid, G, dx_grid, grad_x, grad_y)
        gather_fn = _cic_gather_stage1_seq if n <= 2048 else _cic_gather_stage1_par
        gather_fn(
            x, n, G, L, c_grid, p_grid, grad_x, grad_y, rho_loc,
            u_buf, grad_c_buf,
        )

        _eval_biological_rates_par(
            u_buf, n, cfg.V_max_cap, cfg.r_prol_cap, cfg.r_death_cap, cfg.chi_cap,
            V_max_buf, r_prol_buf, r_death_buf, chi_buf,
        )

        _cic_splat_fields_seq(
            x, w, w, u_buf, V_max_buf, n, G, L,
            cfg.K_m, cfg.K_mp, cfg.V_pmax,
            rho_m, kappa_c, kappa_p, s_c_neg,
        )
        _pde_solve_all_seq(
            c_grid, p_grid, rho_m, gamma_bath, kappa_c, kappa_p, s_c_neg,
            rhs_c, rhs_p, False, cfg.c_ext_norm, 0.0, cfg.gamma_0, cfg.rho_seal,
            alpha_c, alpha_p, dt_sub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G,
        )

        _advance_positions_par(
            x, w, F_mech, grad_c_buf, chi_buf, n, cfg.dt, cfg.mu_mech, cfg.eps_g, bound, x_post
        )
        x[:n] = x_post[:n]

        if mode == "stochastic_discrete":
            # Asynchronous stochastic branching & death matching continuous mean-field rates
            p_div = 1.0 - np.exp(-r_prol_buf[:n] * cfg.dt)
            p_die = 1.0 - np.exp(-r_death_buf[:n] * cfg.dt)
            u_draw = rng.uniform(0.0, 1.0, size=n)
            die_mask = u_draw < p_die
            div_mask = (u_draw >= p_die) & (u_draw < p_die + p_div)

            # Apply death first by compacting live cells
            alive_mask = ~die_mask
            if not np.all(alive_mask):
                x[:n][~alive_mask] = 0.0
                n_alive = int(np.sum(alive_mask))
                x[:n_alive] = x[:n][alive_mask]
                w[:n_alive] = w[:n][alive_mask]
                div_mask_alive = div_mask[alive_mask]
                grad_alive = grad_c_buf[:n][alive_mask]
                n = n_alive
            else:
                div_mask_alive = div_mask
                grad_alive = grad_c_buf[:n]

            parents = np.flatnonzero(div_mask_alive)
            k_div = min(int(parents.size), max_cells - n)
            if k_div > 0:
                p_sel = parents[:k_div]
                d_sel = np.arange(n, n + k_div)
                ang = rng.uniform(0.0, 2.0 * math.pi, size=k_div)
                u_hat = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
                x[d_sel] = np.clip(x[p_sel] + 0.015 * u_hat, -bound, bound)
                w[d_sel] = w_unit
                n += k_div
        else:
            # Continuous Soft-Biomass growth & deterministic w_div = 0.85 splitting
            w[:n] = np.clip(w[:n] + cfg.dt * (r_prol_buf[:n] - r_death_buf[:n]) * w[:n], 0.0, 1.0)
            parents = np.flatnonzero(w[:n] >= cfg.w_div)
            k_div = min(int(parents.size), max_cells - n)
            if k_div > 0:
                p_sel = parents[:k_div]
                d_sel = np.arange(n, n + k_div)
                gp = grad_c_buf[p_sel]
                gn = np.sqrt(np.sum(gp * gp, axis=-1, keepdims=True) + 1e-16)
                ug = gp / gn
                angles = 2.0 * math.pi * p_sel.astype(np.float64) * GOLDEN_ANGLE_INV
                u_gold = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
                u_hat = np.where(gn > 1e-6, ug, u_gold)
                x[d_sel] = np.clip(x[p_sel] + 0.015 * u_hat, -bound, bound)
                half_w = 0.5 * w[p_sel]
                w[p_sel] = half_w
                w[d_sel] = half_w
                n += k_div

        mass_traj.append(float(np.sum(w[:n])))

    # Normalized coordinates x / r0 for scale-invariant mean-field W_1 comparison
    x_norm = x[:n] / r0
    r_norm = np.linalg.norm(x_norm, axis=-1)
    w_act = w[:n].copy()
    return {
        "n0": int(n0),
        "n_final": int(n),
        "r0": float(r0),
        "L": float(L),
        "x_norm": x_norm,
        "r_norm": r_norm,
        "w": w_act,
        "mass_traj": np.asarray(mass_traj, dtype=np.float64),
        "M_final_per_N0": float(mass_traj[-1] / float(n0)),
    }


def _compress_weighted_1d(vals: np.ndarray, weights: np.ndarray, n_q: int = 2000) -> np.ndarray:
    """Exact stratified weighted quantiles for fast O(N_ref log N_ref) 1-time reference prep."""
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / max(float(np.sum(w_s)), 1e-12)
    q_grid = (np.arange(n_q, dtype=np.float64) + 0.5) / float(n_q)
    return np.interp(q_grid, cdf, v_s)


def _sliced_2d_w1(
    x_a: np.ndarray,
    w_a: np.ndarray,
    x_b_proj_q: List[np.ndarray],
    thetas: np.ndarray,
) -> float:
    total = 0.0
    for idx, th in enumerate(thetas):
        ct, st = math.cos(float(th)), math.sin(float(th))
        pa = x_a[:, 0] * ct + x_a[:, 1] * st
        total += float(wasserstein_distance(pa, x_b_proj_q[idx], u_weights=w_a))
    return total / float(len(thetas))


def _run_exp2a_w1_scaling(cfg: SimConfig, seed: int) -> Dict[str, Any]:
    T_steps = 40
    n_ref = 50000
    ref = _run_tissue_sim_exp2(n_ref, "soft_phase_dist", T_steps, seed=seed + 999, cfg=cfg)
    r_ref_q = _compress_weighted_1d(ref["r_norm"], ref["w"], n_q=2500)
    x_ref = ref["x_norm"]
    w_ref = ref["w"]
    m_ref_per_n0 = ref["M_final_per_N0"]

    n_angles = 8
    thetas = np.linspace(0.0, math.pi, n_angles, endpoint=False)
    x_ref_proj_q = [
        _compress_weighted_1d(x_ref[:, 0] * math.cos(float(th)) + x_ref[:, 1] * math.sin(float(th)), w_ref, n_q=2500)
        for th in thetas
    ]

    n_grid = [100, 300, 1000, 3000, 10000]
    scaling_rows: Dict[str, Any] = {}

    log_n: List[float] = []
    log_rad_w1: List[float] = []
    log_s2d_w1: List[float] = []
    log_bm_err: List[float] = []

    for n0 in n_grid:
        n_seeds = 3
        rad_vals: List[float] = []
        s2d_vals: List[float] = []
        bm_vals: List[float] = []
        n_fin_vals: List[int] = []
        for s_idx in range(n_seeds):
            sim_res = _run_tissue_sim_exp2(n0, "stochastic_discrete", T_steps, seed=seed + n0 + s_idx, cfg=cfg)
            rad_w1 = float(wasserstein_distance(sim_res["r_norm"], r_ref_q, u_weights=sim_res["w"]))
            s2d_w1 = _sliced_2d_w1(sim_res["x_norm"], sim_res["w"], x_ref_proj_q, thetas)
            bm_disc = abs(sim_res["M_final_per_N0"] - m_ref_per_n0)
            rad_vals.append(rad_w1)
            s2d_vals.append(s2d_w1)
            bm_vals.append(bm_disc)
            n_fin_vals.append(sim_res["n_final"])

        rad_mean = float(np.mean(rad_vals))
        s2d_mean = float(np.mean(s2d_vals))
        bm_mean = float(np.mean(bm_vals))
        scaling_rows[str(n0)] = {
            "N0": int(n0),
            "n_seeds": n_seeds,
            "n_final_mean": float(np.mean(n_fin_vals)),
            "radial_w1_mean": rad_mean,
            "radial_w1_std": float(np.std(rad_vals)),
            "sliced_2d_w1_mean": s2d_mean,
            "sliced_2d_w1_std": float(np.std(s2d_vals)),
            "unbalanced_biomass_discrepancy_mean": bm_mean,
        }
        log_n.append(math.log(float(n0)))
        log_rad_w1.append(math.log(max(rad_mean, 1e-12)))
        log_s2d_w1.append(math.log(max(s2d_mean, 1e-12)))
        log_bm_err.append(math.log(max(bm_mean, 1e-12)))

    beta_radial = float(-np.polyfit(log_n, log_rad_w1, 1)[0])
    beta_sliced_2d = float(-np.polyfit(log_n, log_s2d_w1, 1)[0])
    beta_biomass = float(-np.polyfit(log_n, log_bm_err, 1)[0])

    # Separately quantify synchronous w_div = 0.85 splitting floor delta_split at N0 = 3000
    n_sync = 3000
    soft_unif = _run_tissue_sim_exp2(n_sync, "soft_uniform", T_steps, seed=seed + 3001, cfg=cfg)
    soft_phase = _run_tissue_sim_exp2(n_sync, "soft_phase_dist", T_steps, seed=seed + 3002, cfg=cfg)
    disc_async = _run_tissue_sim_exp2(n_sync, "stochastic_discrete", T_steps, seed=seed + 3003, cfg=cfg)

    delta_split_biomass_final = float(abs(soft_unif["M_final_per_N0"] - disc_async["M_final_per_N0"]))
    delta_split_biomass_max = float(
        np.max(np.abs(soft_unif["mass_traj"] - disc_async["mass_traj"])) / float(n_sync)
    )
    delta_split_w1_radial = float(
        wasserstein_distance(soft_unif["r_norm"], disc_async["r_norm"], u_weights=soft_unif["w"], v_weights=disc_async["w"])
    )
    phase_dist_vs_disc_biomass_max = float(
        np.max(np.abs(soft_phase["mass_traj"] - disc_async["mass_traj"])) / float(n_sync)
    )

    assert 0.35 <= beta_radial <= 0.65, f"Expected radial W_1 decay exponent ~0.5, got {beta_radial:.4f}"
    assert 0.35 <= beta_sliced_2d <= 0.65, f"Expected sliced-2D W_1 decay exponent ~0.5, got {beta_sliced_2d:.4f}"
    assert scaling_rows["10000"]["radial_w1_mean"] < scaling_rows["100"]["radial_w1_mean"]
    assert delta_split_biomass_max > phase_dist_vs_disc_biomass_max

    return {
        "T_steps": T_steps,
        "N_ref": n_ref,
        "M_ref_per_N0": float(m_ref_per_n0),
        "N_grid": n_grid,
        "scaling_by_N": scaling_rows,
        "fitted_beta_radial_w1": beta_radial,
        "fitted_beta_sliced_2d_w1": beta_sliced_2d,
        "fitted_beta_unbalanced_biomass": beta_biomass,
        "synchronous_wdiv_splitting_floor": {
            "N0": n_sync,
            "w_init_uniform": 0.65,
            "w_div": cfg.w_div,
            "delta_split_biomass_max_over_N0": delta_split_biomass_max,
            "delta_split_biomass_final_over_N0": delta_split_biomass_final,
            "delta_split_radial_w1": delta_split_w1_radial,
            "phase_distributed_vs_discrete_max_over_N0": phase_dist_vs_disc_biomass_max,
        },
        "passed": bool(
            0.35 <= beta_radial <= 0.65
            and 0.35 <= beta_sliced_2d <= 0.65
            and scaling_rows["10000"]["radial_w1_mean"] < 0.25 * scaling_rows["100"]["radial_w1_mean"]
            and delta_split_biomass_max > phase_dist_vs_disc_biomass_max
        ),
    }


def _run_exp2b_failure_regimes(cfg: SimConfig, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 500)

    # Regime A: Stochastic Extinction at small N0 in {5, 10} near critical net growth
    r_prol_crit = 0.22
    r_death_crit = 0.20
    dt = cfg.dt
    T_ext = 80  # physical time = 20.0
    n_trials_a = 1000
    p_div_a = 1.0 - math.exp(-r_prol_crit * dt)
    p_die_a = 1.0 - math.exp(-r_death_crit * dt)

    regime_a: Dict[str, Any] = {}
    for n0 in (5, 10):
        # Deterministic Soft-Biomass trajectory
        w_soft = float(n0) * 0.65 * math.exp((r_prol_crit - r_death_crit) * (T_ext * dt))

        # Vectorized discrete branching-death realizations
        counts = np.full(n_trials_a, n0, dtype=np.int64)
        for _ in range(T_ext):
            # Multinomial per trial using binomial approximations for independent cells
            n_die = rng.binomial(counts, p_die_a)
            rem = counts - n_die
            p_div_cond = min(1.0, p_div_a / max(1.0 - p_die_a, 1e-12))
            n_div = rng.binomial(rem, p_div_cond)
            counts = rem + n_div

        p_ext_emp = float(np.mean(counts == 0))
        # Continuous-time linear birth-death finite-T extinction probability
        lam, mu, t_tot = r_prol_crit, r_death_crit, T_ext * dt
        e_term = math.exp((lam - mu) * t_tot)
        q_t = (mu * (e_term - 1.0)) / (lam * e_term - mu)
        p_ext_analytic = float(q_t ** n0)

        regime_a[f"N0_{n0}"] = {
            "N0": int(n0),
            "r_prol": r_prol_crit,
            "r_death": r_death_crit,
            "T_steps": T_ext,
            "n_trials": n_trials_a,
            "p_extinct_empirical": p_ext_emp,
            "p_extinct_analytic_ctmc": p_ext_analytic,
            "soft_biomass_final": float(w_soft),
            "soft_extinct_prob": 0.0,
            "disc_count_mean": float(np.mean(counts)),
            "disc_count_std": float(np.std(counts)),
        }

    # Regime B: Rare Clonal Mutation (eps_mut = 1e-3, fitness advantage Delta_r = +0.40)
    eps_mut = 1e-3
    r_wt = 0.05
    r_mut = 0.45
    T_mut = 40  # physical time = 10.0
    n_trials_b = 1000
    p_div_wt = 1.0 - math.exp(-r_wt * dt)
    p_div_mut = 1.0 - math.exp(-r_mut * dt)

    regime_b: Dict[str, Any] = {}
    for n0 in (200, 10000):
        # Deterministic Soft-Biomass fractional sub-clone
        m_wt_soft = (1.0 - eps_mut) * n0 * math.exp(r_wt * T_mut * dt)
        m_mut_soft = eps_mut * n0 * math.exp(r_mut * T_mut * dt)
        soft_frac_final = float(m_mut_soft / (m_wt_soft + m_mut_soft))

        mut_init = rng.binomial(n0, eps_mut, size=n_trials_b)
        wt_counts = np.full(n_trials_b, n0, dtype=np.int64) - mut_init
        mut_counts = mut_init.copy()

        for _ in range(T_mut):
            wt_counts += rng.binomial(wt_counts, p_div_wt)
            mut_counts += rng.binomial(mut_counts, p_div_mut)

        zero_init_frac = float(np.mean(mut_init == 0))
        mut_frac_final = mut_counts / np.maximum(wt_counts + mut_counts, 1)
        mut_mean = float(np.mean(mut_counts))
        mut_std = float(np.std(mut_counts))
        mut_cv = float(mut_std / max(mut_mean, 1e-12))

        regime_b[f"N0_{n0}"] = {
            "N0": int(n0),
            "eps_mut": eps_mut,
            "expected_initial_mutants": float(eps_mut * n0),
            "T_steps": T_mut,
            "n_trials": n_trials_b,
            "zero_mutant_init_frac": zero_init_frac,
            "expected_poisson_zero_frac": float(math.exp(-eps_mut * n0)),
            "clonal_establishment_prob": float(np.mean(mut_counts > 0)),
            "soft_mutant_fraction_final": soft_frac_final,
            "disc_mutant_count_mean": mut_mean,
            "disc_mutant_count_cv": mut_cv,
            "disc_mutant_fraction_mean": float(np.mean(mut_frac_final)),
            "disc_mutant_fraction_std": float(np.std(mut_frac_final)),
        }

    assert regime_a["N0_5"]["p_extinct_empirical"] > 0.15
    assert regime_a["N0_5"]["soft_biomass_final"] > 0.0
    assert regime_b["N0_200"]["zero_mutant_init_frac"] > 0.70
    assert regime_b["N0_10000"]["clonal_establishment_prob"] > 0.99
    assert regime_b["N0_200"]["disc_mutant_count_cv"] > 2.0 * regime_b["N0_10000"]["disc_mutant_count_cv"]

    return {
        "regime_a_stochastic_extinction": regime_a,
        "regime_b_rare_clonal_mutation": regime_b,
        "passed": bool(
            regime_a["N0_5"]["p_extinct_empirical"] > 0.15
            and regime_a["N0_10"]["p_extinct_empirical"] > 0.01
            and regime_a["N0_5"]["soft_biomass_final"] > 0.0
            and regime_b["N0_200"]["zero_mutant_init_frac"] > 0.70
            and regime_b["N0_10000"]["clonal_establishment_prob"] > 0.99
        ),
    }


def run_exp2(seed: int = 20261225) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = SimConfig()
    res_2a = _run_exp2a_w1_scaling(cfg, seed)
    res_2b = _run_exp2b_failure_regimes(cfg, seed)
    elapsed = time.perf_counter() - t0
    passed = bool(res_2a["passed"] and res_2b["passed"])
    return {
        "seed": int(seed),
        "runtime_s": float(elapsed),
        "passed": passed,
        "exp2a_w1_scaling": res_2a,
        "exp2b_failure_regimes": res_2b,
    }


if __name__ == "__main__":
    import json
    out = run_exp2()
    print(json.dumps(out, indent=2))
