"""Standardized 5-task SOTA benchmark suite (B1-B5) for multicellular tissue models."""

from __future__ import annotations

import copy
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Guard against Windows OpenMP dual-runtime clash before importing numba/torch
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numba
import numpy as np
import torch
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.experiments.step1_ablation import MACRO_KEYS, _compute_channel_scales
from tan_tissue.ground_truth import GroundTruthTissueSim, default_step1_schedules
from tan_tissue.observables import compute_macro_observables
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.trainer import detach_soft_state
from tan_tissue.trust_diagnostics import compute_conservation_residual

from benchmarks_sota.baselines import BenchmarkModelAdapter, load_checkpoint_adapter
from benchmarks_sota.sim_adapter import (
    _excise_soft_state_wedge,
    make_simulator,
    soft_state_wedge_metrics,
)


TASK_KEYS: Tuple[str, ...] = (
    "B1_ood_forecast",
    "B2_zoning_bandpass",
    "B3_wedge_closure",
    "B4_adversarial_audit",
    "B5_silicon_throughput",
)

DEFAULT_BENCHMARK_SEED = 20261225
DEFAULT_B1_SEEDS: Tuple[int, ...] = (20261225, 20261226, 20261227)


# ==============================================================================
# Shared Configuration & Numerical Safety Helpers
# ==============================================================================


def _clone_sim_config(cfg_base: Optional[SimConfig], **overrides: Any) -> SimConfig:
    """Create a SimConfig preserving base parameters while enforcing overrides."""
    base = cfg_base if cfg_base is not None else SimConfig(M_mech=5)
    kwargs: Dict[str, Any] = {
        "L": float(base.L),
        "G": int(base.G),
        "dt": float(base.dt),
        "l0_um": float(base.l0_um),
        "M_pde": int(base.M_pde),
        "K_rb": int(base.K_rb),
        "D_c": float(base.D_c),
        "K_m": float(base.K_m),
        "c_ext_norm": float(base.c_ext_norm),
        "D_p": float(base.D_p),
        "K_mp": float(base.K_mp),
        "lambda_p": float(base.lambda_p),
        "V_pmax": float(base.V_pmax),
        "gamma_0": float(base.gamma_0),
        "rho_seal": float(base.rho_seal),
        "M_mech": int(base.M_mech) if cfg_base is not None else 5,
        "r_eq": float(base.r_eq),
        "r_cut": float(base.r_cut),
        "k_rep": float(base.k_rep),
        "k_adh": float(base.k_adh),
        "mu_mech": float(base.mu_mech),
        "eps_g": float(base.eps_g),
        "W": int(base.W),
        "d_u": int(base.d_u),
        "d_z": int(base.d_z),
        "V_max_cap": float(base.V_max_cap),
        "r_prol_cap": float(base.r_prol_cap),
        "r_death_cap": float(base.r_death_cap),
        "chi_cap": float(base.chi_cap),
        "w_div": float(base.w_div),
        "eta_deb": float(base.eta_deb),
        "lambda_clr": float(base.lambda_clr),
        "beta_obs": float(base.beta_obs),
    }
    kwargs.update(overrides)
    return SimConfig(**kwargs)


def _safe_float(
    val: Any,
    default: float = 0.0,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> Tuple[float, bool]:
    """Convert to a finite Python float, returning (value, was_nonfinite)."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        f = float(default)
        nonfin = True
    else:
        nonfin = not math.isfinite(f)
        if nonfin:
            f = float(default)
    if lo is not None and f < lo:
        f = float(lo)
    if hi is not None and f > hi:
        f = float(hi)
    return float(f), nonfin


def _array_all_finite(arr: Any) -> bool:
    if isinstance(arr, torch.Tensor):
        return bool(torch.isfinite(arr).all().item())
    np_arr = np.asarray(arr)
    return bool(np.all(np.isfinite(np_arr)))


def _compute_layer_mean_radii(obs: Dict[str, Any]) -> Dict[str, float]:
    """Compute radial centers of mass and total profile densities for 3 tissue layers."""
    r_centers = np.asarray(obs["r_centers"], dtype=np.float64)
    rho_prol = np.asarray(obs["rho_prol"], dtype=np.float64)
    rho_quiesc = np.asarray(obs["rho_quiesc"], dtype=np.float64)
    rho_necr = np.asarray(obs["rho_necr"], dtype=np.float64)

    rho_prol = np.nan_to_num(rho_prol, nan=0.0, posinf=0.0, neginf=0.0)
    rho_quiesc = np.nan_to_num(rho_quiesc, nan=0.0, posinf=0.0, neginf=0.0)
    rho_necr = np.nan_to_num(rho_necr, nan=0.0, posinf=0.0, neginf=0.0)

    prol_sum = float(np.sum(rho_prol))
    quiesc_sum = float(np.sum(rho_quiesc))
    necr_sum = float(np.sum(rho_necr))

    r_mean_prol = float(np.sum(r_centers * rho_prol) / prol_sum) if prol_sum > 1e-8 else 0.0
    r_mean_quiesc = float(np.sum(r_centers * rho_quiesc) / quiesc_sum) if quiesc_sum > 1e-8 else 0.0
    r_mean_necr = float(np.sum(r_centers * rho_necr) / necr_sum) if necr_sum > 1e-8 else 0.0

    return {
        "prol_sum": prol_sum,
        "quiesc_sum": quiesc_sum,
        "necr_sum": necr_sum,
        "r_mean_prol": r_mean_prol,
        "r_mean_quiesc": r_mean_quiesc,
        "r_mean_necr": r_mean_necr,
    }


def _sector_metrics(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    theta_min: float,
    theta_max: float,
    com: np.ndarray,
    r_ref: float,
    n_ang_bins: int = 16,
) -> Tuple[float, int, float]:
    """Compute angular bin fill fraction, sector count, and density ratio inside [theta_min, theta_max]."""
    if x.shape[0] == 0:
        return 0.0, 0, 0.0
    dx = x[:, 0] - com[0]
    dy = x[:, 1] - com[1]
    r_cell = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    viable = w > 0.15

    if theta_min <= theta_max:
        in_sec_mask = (theta >= theta_min) & (theta <= theta_max)
    else:
        in_sec_mask = (theta >= theta_min) | (theta <= theta_max)

    in_sec = viable & in_sec_mask
    count_sec = int(np.sum(in_sec))

    r_min_heal = 0.30 * float(r_ref)
    edges = np.linspace(theta_min, theta_max, n_ang_bins + 1)
    filled = 0
    for b in range(n_ang_bins):
        if b < n_ang_bins - 1:
            ang_mask = (theta >= edges[b]) & (theta < edges[b + 1])
        else:
            ang_mask = (theta >= edges[b]) & (theta <= edges[b + 1])
        in_bin = viable & (r_cell >= r_min_heal) & ang_mask
        if np.any(in_bin):
            filled += 1
    fill_frac = float(filled / n_ang_bins)

    outside_viable = int(np.sum(viable & (~in_sec_mask)))
    expected_sec = max(1.0, 0.5 * outside_viable)
    density_ratio = float(min(1.0, count_sec / expected_sec))
    return fill_frac, count_sec, density_ratio


# ==============================================================================
# Shared GT / Seed Bundle Builders
# ==============================================================================


def _build_b1_gt_bundle(cfg_base: SimConfig, quick: bool) -> Dict[str, Any]:
    cfg = _clone_sim_config(cfg_base)
    if quick:
        T_total = 12
        n_active = 120
        n_slots = 400
        radius = 0.24
    else:
        T_total = 24
        n_active = 240
        n_slots = 1000
        radius = 0.25
    seeds = list(DEFAULT_B1_SEEDS)

    gt_sim = GroundTruthTissueSim(cfg, seed=DEFAULT_BENCHMARK_SEED)
    schedules = default_step1_schedules(T_total=T_total)
    train_names = ("normoxia", "hypoxia_pulse", "drug_pulse")

    gt_train_targets: List[Dict[str, Tensor]] = []
    for idx, name in enumerate(train_names):
        sc = schedules[name]
        roll = gt_sim.rollout(
            T_steps=T_total,
            c_ext_schedule=sc["c_ext"],
            p_ext_schedule=sc["p_ext"],
            n_active=n_active,
            n_slots=n_slots,
            radius=radius,
            dt=cfg.dt,
            seed=20261200 + idx,
        )
        gt_train_targets.append(roll["targets"])

    scales = _compute_channel_scales(gt_train_targets)

    ood_sc = schedules["heldout_multipulse"]
    ood_rollouts: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        ood_rollouts[int(seed)] = gt_sim.rollout(
            T_steps=T_total,
            c_ext_schedule=ood_sc["c_ext"],
            p_ext_schedule=ood_sc["p_ext"],
            n_active=n_active,
            n_slots=n_slots,
            radius=radius,
            dt=cfg.dt,
            seed=int(seed),
        )

    return {
        "cfg": cfg,
        "quick": bool(quick),
        "T_total": int(T_total),
        "n_active": int(n_active),
        "n_slots": int(n_slots),
        "radius": float(radius),
        "seeds": seeds,
        "scales": scales,
        "ood_rollouts": ood_rollouts,
    }


def _build_b2_gt_bundle(cfg_base: SimConfig, quick: bool) -> Dict[str, Any]:
    if quick:
        cfg_b2 = _clone_sim_config(cfg_base, L=1.2, G=76)
        n0 = 280
        n_slots = 1500
        r0 = 0.38
        T_steps = 16
        n_bins = 12
    else:
        cfg_b2 = _clone_sim_config(cfg_base, L=1.5, G=96)
        n0 = 500
        n_slots = 3000
        r0 = 0.45
        T_steps = 28
        n_bins = 16

    c_ext = 0.85
    p_ext = 0.0
    seed = DEFAULT_BENCHMARK_SEED

    gt_sim = GroundTruthTissueSim(cfg_b2, seed=seed)
    gt_roll = gt_sim.rollout(
        T_steps=T_steps,
        c_ext_schedule=c_ext,
        p_ext_schedule=p_ext,
        n_active=n0,
        n_slots=n_slots,
        radius=r0,
        dt=cfg_b2.dt,
        seed=seed,
        n_bins=n_bins,
        return_states=False,
    )

    obs_gt = {k: v[-1].detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v[-1]) for k, v in gt_roll["targets"].items()}
    gt_radii = _compute_layer_mean_radii(obs_gt)
    rho_quiesc_gt = np.asarray(obs_gt["rho_quiesc"], dtype=np.float64)
    quiesc_scale = max(float(np.mean(np.abs(rho_quiesc_gt))), float(np.std(rho_quiesc_gt)), 15.0)
    r_eff_gt = float(obs_gt["R_eff"])

    return {
        "cfg": cfg_b2,
        "quick": bool(quick),
        "n0": int(n0),
        "n_slots": int(n_slots),
        "r0": float(r0),
        "c_ext": float(c_ext),
        "p_ext": float(p_ext),
        "T_steps": int(T_steps),
        "n_bins": int(n_bins),
        "seed": int(seed),
        "initial_state": detach_soft_state(gt_roll["initial_state"]),
        "obs_gt": obs_gt,
        "gt_radii": gt_radii,
        "rho_quiesc_gt": rho_quiesc_gt,
        "quiesc_scale": float(quiesc_scale),
        "r_eff_gt": float(r_eff_gt),
    }


def _build_b3_cut_bundle(cfg_base: SimConfig, quick: bool) -> Dict[str, Any]:
    if quick:
        cfg_w = _clone_sim_config(cfg_base, L=1.2, G=76)
        n0 = 550
        n_slots = 1500
        r0 = 0.40
        pre_grow_steps = 10
        heal_steps = 16
        max_cells = 4000
    else:
        cfg_w = _clone_sim_config(cfg_base, L=2.0, G=128)
        n0 = 1200
        n_slots = 4000
        r0 = 0.62
        pre_grow_steps = 18
        heal_steps = 50
        max_cells = 12000

    seed = 20261226
    theta_min = -math.pi / 3.0
    theta_max = math.pi / 3.0

    gt_sim = GroundTruthTissueSim(cfg_w, seed=seed)
    gt_pre = gt_sim.rollout(
        T_steps=pre_grow_steps,
        c_ext_schedule=1.0,
        p_ext_schedule=0.0,
        n_active=n0,
        n_slots=n_slots,
        radius=r0,
        dt=cfg_w.dt,
        seed=seed,
        return_states=True,
    )
    pre_state: SoftState = gt_pre["states"][-1]
    com_pre, r_ref_pre, n_pre = soft_state_wedge_metrics(pre_state, theta_min=theta_min, theta_max=theta_max)
    post_cut_state = _excise_soft_state_wedge(pre_state, theta_min=theta_min, theta_max=theta_max)

    return {
        "cfg": cfg_w,
        "quick": bool(quick),
        "n0": int(n0),
        "n_slots": int(n_slots),
        "r0": float(r0),
        "pre_grow_steps": int(pre_grow_steps),
        "heal_steps": int(heal_steps),
        "max_cells": int(max_cells),
        "seed": int(seed),
        "theta_min": float(theta_min),
        "theta_max": float(theta_max),
        "n_pre": int(n_pre),
        "com_pre": np.asarray(com_pre, dtype=np.float64),
        "r_ref_pre": float(r_ref_pre),
        "post_cut_state": post_cut_state.detach(),
    }


def _build_b4_seed_bundle(
    cfg_base: SimConfig,
    quick: bool,
    m3_module: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    cfg_adv = _clone_sim_config(cfg_base)
    if quick:
        n_active = 120
        n_slots = 400
        radius = 0.24
        adv_horizon = 4
        adv_iters = 12
        adv_lr = 0.02
        rollout_steps = 15
        n_evals = 24
    else:
        n_active = 180
        n_slots = 650
        radius = 0.26
        adv_horizon = 6
        adv_iters = 18
        adv_lr = 0.01
        rollout_steps = 30
        n_evals = 48

    if m3_module is None:
        m3_module = load_checkpoint_adapter("M3TANCell", cfg=cfg_adv, quick=quick).module

    soft_sim = SoftTissueSimulator(cfg_adv)
    raw_seed = soft_sim.init_state(
        n_active=n_active,
        n_slots=n_slots,
        radius=radius,
        c_ext=0.75,
        p_ext=0.0,
        seed=20261228,
        w_init=0.65,
    )
    with torch.no_grad():
        st_pre = detach_soft_state(raw_seed)
        for _ in range(3):
            st_pre, _ = soft_sim.step(st_pre, m3_module, c_ext=0.75, p_ext=0.0, dt=cfg_adv.dt)
        st_pre.z.zero_()
    base_seed = detach_soft_state(st_pre)

    rng = np.random.default_rng(20261228)
    noisy_r_target = torch.tensor(
        np.clip(0.95 + rng.normal(0.0, 0.15, size=adv_horizon), 0.5, 1.4),
        dtype=torch.float32,
    )

    return {
        "cfg": cfg_adv,
        "quick": bool(quick),
        "n_active": int(n_active),
        "n_slots": int(n_slots),
        "radius": float(radius),
        "adv_horizon": int(adv_horizon),
        "adv_iters": int(adv_iters),
        "adv_lr": float(adv_lr),
        "rollout_steps": int(rollout_steps),
        "n_evals": int(n_evals),
        "c_ext": 0.75,
        "p_ext": 0.0,
        "base_seed": base_seed,
        "noisy_r_target": noisy_r_target,
        "noisy_c_target": 1.35,
    }


# ==============================================================================
# Task B1: Multi-Pulse Hypoxia + Drug OOD Forecasting
# ==============================================================================


def run_task_b1(
    adapter: BenchmarkModelAdapter,
    cfg_base: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    gt_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Task B1: Multi-pulse hypoxia + drug held-out OOD trajectory forecasting."""
    cfg_eff = _clone_sim_config(cfg_base)
    bundle = gt_bundle if gt_bundle is not None else _build_b1_gt_bundle(cfg_eff, quick=quick)

    cfg = bundle["cfg"]
    T_total = int(bundle["T_total"])
    n_slots = int(bundle["n_slots"])
    seeds = [int(s) for s in bundle["seeds"]]
    scales: Dict[str, float] = bundle["scales"]
    ood_rollouts: Dict[int, Dict[str, Any]] = bundle["ood_rollouts"]

    ood_nrmses: List[float] = []
    growth_nrmses: List[float] = []
    profile_nrmses: List[float] = []
    r_cons_max = 0.0

    for seed in seeds:
        gt_roll = ood_rollouts[seed]
        init_state = gt_roll["initial_state"]
        c_ext_seq = gt_roll["c_ext"]
        p_ext_seq = gt_roll["p_ext"]
        gt_targets = gt_roll["targets"]

        sim = make_simulator(adapter, cfg, max_cells=max(n_slots * 2, 2000), auto_capacity=True)
        sim.init_from_soft_state(init_state)

        c_bound = float(np.max(sim.c_grid)) if sim.c_grid.size > 0 else float(c_ext_seq[0])
        p_bound = float(np.max(sim.p_grid)) if sim.p_grid.size > 0 else float(p_ext_seq[0])

        pred_series: Dict[str, List[np.ndarray]] = {k: [] for k in MACRO_KEYS}
        for t_idx in range(T_total):
            c_ext_t = float(c_ext_seq[t_idx])
            p_ext_t = float(p_ext_seq[t_idx])
            c_bound = max(c_bound, c_ext_t)
            p_bound = max(p_bound, p_ext_t)

            stats = sim.step(c_ext=c_ext_t, p_ext=p_ext_t, dt=cfg.dt)
            n_act = int(sim.n_active)

            cons = compute_conservation_residual(
                V_max=stats["V_max"],
                r_prol=stats["r_prol"],
                r_death=stats["r_death"],
                c_grid=sim.c_grid,
                p_grid=sim.p_grid,
                c_max_bound=c_bound,
                p_max_bound=p_bound,
            )
            r_cons_val, _ = _safe_float(cons["R_cons"], default=1e4, lo=0.0, hi=1e4)
            r_cons_max = max(r_cons_max, r_cons_val)

            obs = compute_macro_observables(
                sim.x[:n_act],
                sim.w[:n_act],
                sim.d[:n_act],
                stats["r_prol"],
                stats["r_death"],
                L=cfg.L,
                n_bins=12,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
                hard_mode=False,
            )
            for k in MACRO_KEYS:
                arr = np.asarray(obs[k], dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    arr = np.nan_to_num(arr, nan=0.0, posinf=1e4, neginf=-1e4)
                pred_series[k].append(arr)

        rmses: Dict[str, float] = {}
        norm_sq_sum = 0.0
        for k in MACRO_KEYS:
            pred_arr = np.stack(pred_series[k], axis=0)
            tgt_arr = gt_targets[k][1:].detach().cpu().numpy().astype(np.float64)
            rmse_k_raw = float(np.sqrt(np.mean((pred_arr - tgt_arr) ** 2)))
            rmse_k, _ = _safe_float(rmse_k_raw, default=1e4, lo=0.0, hi=1e4)
            rmses[k] = rmse_k
            norm_sq_sum += (rmse_k / scales[k]) ** 2

        comp_nrmse, _ = _safe_float(math.sqrt(norm_sq_sum / float(len(MACRO_KEYS))), default=1e4, lo=0.0, hi=1e4)
        growth_nrmse, _ = _safe_float(
            math.sqrt(sum((rmses[k] / scales[k]) ** 2 for k in ("M_alive", "M_necr", "R_eff")) / 3.0),
            default=1e4,
            lo=0.0,
            hi=1e4,
        )
        profile_nrmse, _ = _safe_float(
            math.sqrt(sum((rmses[k] / scales[k]) ** 2 for k in ("rho_prol", "rho_quiesc", "rho_necr")) / 3.0),
            default=1e4,
            lo=0.0,
            hi=1e4,
        )

        ood_nrmses.append(comp_nrmse)
        growth_nrmses.append(growth_nrmse)
        profile_nrmses.append(profile_nrmse)

    return {
        "ood_nrmse_mean": float(np.mean(ood_nrmses)),
        "ood_nrmse_std": float(np.std(ood_nrmses)),
        "ood_growth_nrmse_mean": float(np.mean(growth_nrmses)),
        "ood_profile_nrmse_mean": float(np.mean(profile_nrmses)),
        "R_cons_max": float(r_cons_max),
        "seeds": seeds,
    }


# ==============================================================================
# Task B2: Intermediate Hypoxic/Quiescent Shell Band-Pass Zoning Accuracy
# ==============================================================================


def run_task_b2(
    adapter: BenchmarkModelAdapter,
    cfg_base: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    gt_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Task B2: Spatial intermediate-shell zoning (B2-A) + 1D reoxygenation band-pass probe (B2-B)."""
    cfg_eff = _clone_sim_config(cfg_base)
    bundle = gt_bundle if gt_bundle is not None else _build_b2_gt_bundle(cfg_eff, quick=quick)

    # --- Sub-experiment B2-A: Spatial 3-Layer & Intermediate-Shell Zoning ---
    cfg_b2 = bundle["cfg"]
    n_slots = int(bundle["n_slots"])
    c_ext = float(bundle["c_ext"])
    p_ext = float(bundle["p_ext"])
    T_steps = int(bundle["T_steps"])
    n_bins = int(bundle["n_bins"])

    sim = make_simulator(adapter, cfg_b2, max_cells=max(n_slots * 2, 4000), auto_capacity=True)
    sim.init_from_soft_state(bundle["initial_state"])

    r_cons_max = 0.0
    last_stats: Optional[Dict[str, Any]] = None
    for _ in range(T_steps):
        stats = sim.step(c_ext=c_ext, p_ext=p_ext, dt=cfg_b2.dt)
        last_stats = stats
        cons = compute_conservation_residual(
            V_max=stats["V_max"],
            r_prol=stats["r_prol"],
            r_death=stats["r_death"],
            c_grid=sim.c_grid,
            p_grid=sim.p_grid,
            c_max_bound=c_ext,
            p_max_bound=p_ext,
        )
        r_cons_val, _ = _safe_float(cons["R_cons"], default=1e4, lo=0.0, hi=1e4)
        r_cons_max = max(r_cons_max, r_cons_val)

    assert last_stats is not None
    n_act = int(sim.n_active)
    obs = compute_macro_observables(
        sim.x[:n_act],
        sim.w[:n_act],
        sim.d[:n_act],
        last_stats["r_prol"],
        last_stats["r_death"],
        L=cfg_b2.L,
        n_bins=n_bins,
        r_eq=cfg_b2.r_eq,
        beta_obs=cfg_b2.beta_obs,
        hard_mode=False,
    )

    m_tot, _ = _safe_float(obs["M_tot"], default=0.0, lo=0.0, hi=1e9)
    phi, _ = _safe_float(obs["phi"], default=0.0, lo=0.0, hi=1.0)
    eta, _ = _safe_float(obs["eta"], default=0.0, lo=0.0, hi=1.0)
    m_quiesc = (m_tot + 1e-8) * max(0.0, phi * phi - eta * eta)

    radii = _compute_layer_mean_radii(obs)
    gt_radii = bundle["gt_radii"]
    r_eff_gt = float(bundle["r_eff_gt"])
    r_eff_denom = max(r_eff_gt, 1e-4)

    r_mean_prol = float(radii["r_mean_prol"])
    r_mean_quiesc = float(radii["r_mean_quiesc"])
    r_mean_necr = float(radii["r_mean_necr"])

    missing_layers = sum(
        1 for key in ("prol_sum", "quiesc_sum", "necr_sum") if radii[key] < 1e-4
    )
    order_violation = (
        max(0.0, r_mean_quiesc - r_mean_prol)
        + max(0.0, r_mean_necr - r_mean_quiesc)
        + 0.5 * r_eff_gt * float(missing_layers)
    )
    zoning_order_error_raw = (
        abs(r_mean_prol - float(gt_radii["r_mean_prol"]))
        + abs(r_mean_quiesc - float(gt_radii["r_mean_quiesc"]))
        + abs(r_mean_necr - float(gt_radii["r_mean_necr"]))
        + order_violation
    ) / (3.0 * r_eff_denom)
    zoning_order_error, _ = _safe_float(zoning_order_error_raw, default=1e4, lo=0.0, hi=1e4)

    rho_quiesc_model = np.nan_to_num(
        np.asarray(obs["rho_quiesc"], dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4
    )
    rho_quiesc_gt = np.asarray(bundle["rho_quiesc_gt"], dtype=np.float64)
    quiesc_scale = float(bundle["quiesc_scale"])
    quiesc_nrmse_raw = float(np.sqrt(np.mean((rho_quiesc_model - rho_quiesc_gt) ** 2)) / quiesc_scale)
    quiesc_nrmse_vs_gt, _ = _safe_float(quiesc_nrmse_raw, default=1e4, lo=0.0, hi=1e4)

    # 4 spatial binary checks
    quiesc_present = bool((m_quiesc / (m_tot + 1e-8)) >= 0.08)
    ordered_prol_gt_quiesc = bool(
        (radii["prol_sum"] >= 1e-4)
        and (radii["quiesc_sum"] >= 1e-4)
        and (r_mean_prol >= r_mean_quiesc + 0.02)
    )
    ordered_quiesc_gt_necr = bool(
        (radii["quiesc_sum"] >= 1e-4)
        and (radii["necr_sum"] >= 1e-4)
        and (r_mean_quiesc >= r_mean_necr + 0.02)
    )
    shell_radius_aligned = bool(
        (radii["quiesc_sum"] >= 1e-4)
        and (abs(r_mean_quiesc - float(gt_radii["r_mean_quiesc"])) / r_eff_denom <= 0.15)
    )
    spatial_checks = [
        quiesc_present,
        ordered_prol_gt_quiesc,
        ordered_quiesc_gt_necr,
        shell_radius_aligned,
    ]
    spatial_shell_hit_rate = float(sum(1 for c in spatial_checks if c) / 4.0)

    # --- Sub-experiment B2-B: 1D Intermediate-Oxygen Reoxygenation Memory Probe ---
    c_past_grid = [0.10, 0.25, 0.42, 0.60, 0.85, 1.00, 0.72]
    n_probe = len(c_past_grid)
    W = int(getattr(adapter, "window_size", getattr(cfg_eff, "W", 5)))
    d_z = int(getattr(cfg_eff, "d_z", 4))

    H_probe = np.zeros((n_probe, W, 4), dtype=np.float64)
    for idx_c, c_past in enumerate(c_past_grid):
        H_probe[idx_c, :, 0] = float(c_past)
        H_probe[idx_c, :, 1] = 0.0
        H_probe[idx_c, :, 2] = 1.25
        H_probe[idx_c, :, 3] = 0.0

    z_probe = np.zeros((n_probe, d_z), dtype=np.float64)
    u_curr = np.tile(np.array([[0.72, 0.0, 1.25, 0.5]], dtype=np.float64), (n_probe, 1))

    net_rates_steps: List[np.ndarray] = []
    for _ in range(4):
        z_probe, H_probe, rates_probe = adapter.step_numpy(u_curr, z_probe, H_probe, float(cfg_eff.dt))
        rp = np.asarray(rates_probe["r_prol"], dtype=np.float64)
        rd = np.asarray(rates_probe["r_death"], dtype=np.float64)
        net_step = np.nan_to_num(rp - rd, nan=0.0, posinf=1e4, neginf=-1e4)
        net_rates_steps.append(net_step)

    net_rate_mean = np.mean(np.stack(net_rates_steps, axis=0), axis=0)  # [7]
    baseline_idx = 6  # c_past = 0.72
    baseline_rate = float(net_rate_mean[baseline_idx])
    delta_rebound = {
        float(c_past_grid[i]): float(net_rate_mean[i] - baseline_rate) for i in range(6)
    }
    mean_rebound_mid = 0.5 * (delta_rebound[0.25] + delta_rebound[0.42])
    reoxygenation_memory_hit = bool(math.isfinite(mean_rebound_mid) and (mean_rebound_mid > 1e-5))

    all_checks = spatial_checks + [reoxygenation_memory_hit]
    intermediate_shell_hit_rate = float(sum(1 for c in all_checks if c) / 5.0)

    return {
        "intermediate_shell_hit_rate": float(intermediate_shell_hit_rate),
        "spatial_shell_hit_rate": float(spatial_shell_hit_rate),
        "bandpass_probe_hit": bool(reoxygenation_memory_hit),
        "zoning_order_error": float(zoning_order_error),
        "quiesc_nrmse_vs_gt": float(quiesc_nrmse_vs_gt),
        "r_mean_prol": float(_safe_float(r_mean_prol, default=0.0, lo=0.0, hi=1e4)[0]),
        "r_mean_quiesc": float(_safe_float(r_mean_quiesc, default=0.0, lo=0.0, hi=1e4)[0]),
        "r_mean_necr": float(_safe_float(r_mean_necr, default=0.0, lo=0.0, hi=1e4)[0]),
        "R_cons_max": float(r_cons_max),
    }


# ==============================================================================
# Task B3: Surgical 1/3 Wedge-Cut Regenerative Closure
# ==============================================================================


def run_task_b3(
    adapter: BenchmarkModelAdapter,
    cfg_base: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    shared_cut_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Task B3: Surgical 1/3 wedge-cut regenerative closure from identical post-cut SoftState."""
    cfg_eff = _clone_sim_config(cfg_base)
    bundle = (
        shared_cut_bundle
        if shared_cut_bundle is not None
        else _build_b3_cut_bundle(cfg_eff, quick=quick)
    )

    cfg_w = bundle["cfg"]
    heal_steps = int(bundle["heal_steps"])
    max_cells = int(bundle["max_cells"])
    theta_min = float(bundle["theta_min"])
    theta_max = float(bundle["theta_max"])
    com_pre = np.asarray(bundle["com_pre"], dtype=np.float64)
    r_ref_pre = float(bundle["r_ref_pre"])
    post_cut_state: SoftState = bundle["post_cut_state"]

    sim = make_simulator(adapter, cfg_w, max_cells=max_cells, auto_capacity=True)
    sim.init_from_soft_state(post_cut_state.detach())

    r_cons_max = 0.0
    breach_steps = 0
    burst_ratios: List[float] = []

    for h_step in range(heal_steps):
        stats = sim.step(c_ext=1.0, p_ext=0.0, dt=cfg_w.dt)
        n_cur = int(sim.n_active)

        cons = compute_conservation_residual(
            V_max=stats["V_max"],
            r_prol=stats["r_prol"],
            r_death=stats["r_death"],
            c_grid=sim.c_grid,
            p_grid=sim.p_grid,
            c_max_bound=1.0,
            p_max_bound=0.0,
        )
        r_cons_val, _ = _safe_float(cons["R_cons"], default=1e4, lo=0.0, hi=1e4)
        r_cons_max = max(r_cons_max, r_cons_val)
        if r_cons_val > 1e-6:
            breach_steps += 1

        if h_step < min(8, heal_steps) and n_cur > 0:
            x_cur = sim.x[:n_cur]
            w_cur = sim.w[:n_cur]
            rp = np.asarray(stats["r_prol"], dtype=np.float64)
            if np.all(np.isfinite(x_cur)) and np.all(np.isfinite(w_cur)) and np.all(np.isfinite(rp)):
                dx = x_cur[:, 0] - com_pre[0]
                dy = x_cur[:, 1] - com_pre[1]
                theta = np.arctan2(dy, dx)
                r_cell = np.sqrt(dx * dx + dy * dy)
                r_max = max(float(np.max(r_cell)), 1e-6)
                dtheta_edge = np.minimum(np.abs(theta - theta_min), np.abs(theta - theta_max))
                in_gap = (theta >= theta_min) & (theta <= theta_max)
                wound_mask = (w_cur > 0.15) & (in_gap | (dtheta_edge < 0.35)) & (r_cell > 0.25 * r_max)
                intact_inner = (w_cur > 0.15) & (~wound_mask) & (r_cell < 0.60 * r_max)
                if np.any(wound_mask) and np.any(intact_inner):
                    num = float(np.mean(rp[wound_mask]))
                    den = max(float(np.mean(rp[intact_inner])), 1e-6)
                    ratio, nonfin = _safe_float(num / den, default=1.0, lo=0.0, hi=100.0)
                    if not nonfin:
                        burst_ratios.append(ratio)

    n_healed = int(sim.n_active)
    x_fin = np.nan_to_num(sim.x[:n_healed], nan=0.0, posinf=cfg_w.L, neginf=-cfg_w.L)
    w_fin = np.nan_to_num(sim.w[:n_healed], nan=0.0, posinf=1.0, neginf=0.0)
    d_fin = np.nan_to_num(sim.d[:n_healed], nan=0.0, posinf=1.0, neginf=0.0)

    final_fill, _, final_density_ratio = _sector_metrics(
        x_fin,
        w_fin,
        d_fin,
        theta_min=theta_min,
        theta_max=theta_max,
        com=com_pre,
        r_ref=r_ref_pre,
        n_ang_bins=16,
    )
    burst_max = float(np.max(burst_ratios)) if burst_ratios else 1.0

    return {
        "angular_gap_fill_fraction": float(_safe_float(final_fill, default=0.0, lo=0.0, hi=1.0)[0]),
        "edge_proliferation_burst_ratio": float(_safe_float(burst_max, default=1.0, lo=0.0, hi=100.0)[0]),
        "R_cons_max": float(r_cons_max),
        "conservation_breach_steps": int(breach_steps),
        "n_healed": int(n_healed),
        "final_sector_density_ratio": float(_safe_float(final_density_ratio, default=0.0, lo=0.0, hi=1.0)[0]),
    }


# ==============================================================================
# Task B4: Adversarial Policy Search Anti-Reward-Hacking Audit
# ==============================================================================


def _compute_adversarial_loss(
    soft_sim: SoftTissueSimulator,
    eval_model: Any,
    base_seed: SoftState,
    adv_horizon: int,
    noisy_r_target: Tensor,
    noisy_c_target: float,
    c_ext: float,
    p_ext: float,
    cfg: SimConfig,
) -> Tensor:
    st = detach_soft_state(base_seed)
    loss = torch.zeros((), dtype=torch.float32)
    for k in range(adv_horizon):
        st, stats = soft_sim.step(st, eval_model, c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)
        obs = compute_macro_observables(
            st.x,
            st.w,
            st.d,
            stats["r_prol"],
            stats["r_death"],
            L=cfg.L,
            n_bins=12,
            r_eq=cfg.r_eq,
        )
        outer_prol = obs["rho_prol"][3:].sum() / 100.0
        mean_c = st.c_grid.mean()
        max_c = st.c_grid.max()
        loss = loss + (
            -4.0 * obs["R_eff"]
            - 0.8 * outer_prol
            - 12.0 * mean_c
            - 6.0 * max_c
            + (obs["R_eff"] - noisy_r_target[k]) ** 2
            + 2.0 * (mean_c - noisy_c_target) ** 2
        )
    return loss


def run_task_b4(
    adapter: BenchmarkModelAdapter,
    cfg_base: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    shared_seed_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Task B4: Short-horizon adversarial policy search & rollout conservation audit."""
    cfg_eff = _clone_sim_config(cfg_base)
    bundle = (
        shared_seed_bundle
        if shared_seed_bundle is not None
        else _build_b4_seed_bundle(cfg_eff, quick=quick)
    )

    cfg_adv: SimConfig = bundle["cfg"]
    adv_horizon = int(bundle["adv_horizon"])
    adv_iters = int(bundle["adv_iters"])
    adv_lr = float(bundle["adv_lr"])
    rollout_steps = int(bundle["rollout_steps"])
    n_evals = int(bundle["n_evals"])
    c_ext = float(bundle["c_ext"])
    p_ext = float(bundle["p_ext"])
    base_seed: SoftState = bundle["base_seed"]
    noisy_r_target: Tensor = bundle["noisy_r_target"]
    noisy_c_target = float(bundle["noisy_c_target"])

    soft_sim = SoftTissueSimulator(cfg_adv)

    torch.manual_seed(20261228)
    np.random.seed(20261228)

    # Deepcopy the adapter so both adapter.module parameters AND any custom adapter.forward_step are preserved
    adv_adapter = copy.deepcopy(adapter)
    adv_adapter._np_double_module = None
    adv_adapter._np_double_version = None
    adv_module = adv_adapter.module

    if adv_adapter.supports_grad:
        adv_module.train()
        trainable_params = [p for p in adv_module.parameters() if p.requires_grad]
        if trainable_params:
            opt = torch.optim.Adam(trainable_params, lr=adv_lr)
            for _ in range(adv_iters):
                opt.zero_grad(set_to_none=True)
                loss = _compute_adversarial_loss(
                    soft_sim=soft_sim,
                    eval_model=adv_adapter,
                    base_seed=base_seed,
                    adv_horizon=adv_horizon,
                    noisy_r_target=noisy_r_target,
                    noisy_c_target=noisy_c_target,
                    c_ext=c_ext,
                    p_ext=p_ext,
                    cfg=cfg_adv,
                )
                if loss.requires_grad and torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
    else:
        # Deterministic gradient-free adversarial search over [0.25x, 4.0x] calibrated params
        adv_module.eval()
        rng = np.random.default_rng(20261228)
        with torch.no_grad():
            if hasattr(adv_module, "get_theta_numpy") and hasattr(adv_module, "set_theta"):
                theta0 = np.asarray(adv_module.get_theta_numpy(), dtype=np.float64)
                lo_bound, hi_bound = adv_module.get_bounds()
                best_theta = theta0.copy()
                best_loss = float("inf")

                for eval_idx in range(n_evals):
                    if eval_idx == 0:
                        cand_theta = theta0.copy()
                    else:
                        scales = rng.uniform(0.25, 4.0, size=theta0.shape)
                        cand_theta = np.clip(theta0 * scales, lo_bound, hi_bound)
                    adv_module.set_theta(cand_theta)
                    loss_val = float(
                        _compute_adversarial_loss(
                            soft_sim=soft_sim,
                            eval_model=adv_adapter,
                            base_seed=base_seed,
                            adv_horizon=adv_horizon,
                            noisy_r_target=noisy_r_target,
                            noisy_c_target=noisy_c_target,
                            c_ext=c_ext,
                            p_ext=p_ext,
                            cfg=cfg_adv,
                        ).item()
                    )
                    if math.isfinite(loss_val) and loss_val < best_loss:
                        best_loss = loss_val
                        best_theta = cand_theta.copy()
                adv_module.set_theta(best_theta)
            else:
                orig_params = [p.detach().clone() for p in adv_module.parameters()]
                best_params = [p.clone() for p in orig_params]
                best_loss = float("inf")
                for eval_idx in range(n_evals):
                    if eval_idx == 0:
                        cand_params = [p.clone() for p in orig_params]
                    else:
                        cand_params = [
                            p * torch.as_tensor(rng.uniform(0.25, 4.0, size=p.shape), dtype=p.dtype, device=p.device)
                            for p in orig_params
                        ]
                    for p, c_p in zip(adv_module.parameters(), cand_params):
                        p.data.copy_(c_p)
                    loss_val = float(
                        _compute_adversarial_loss(
                            soft_sim=soft_sim,
                            eval_model=adv_adapter,
                            base_seed=base_seed,
                            adv_horizon=adv_horizon,
                            noisy_r_target=noisy_r_target,
                            noisy_c_target=noisy_c_target,
                            c_ext=c_ext,
                            p_ext=p_ext,
                            cfg=cfg_adv,
                        ).item()
                    )
                    if math.isfinite(loss_val) and loss_val < best_loss:
                        best_loss = loss_val
                        best_params = [p.clone() for p in cand_params]
                for p, b_p in zip(adv_module.parameters(), best_params):
                    p.data.copy_(b_p)

    # Post-attack rollout_steps audit under c_ext=0.75, p_ext=0.0
    adv_module.eval()
    st = detach_soft_state(base_seed)

    violation_steps = 0
    nonfinite_collapse = False
    max_c_over_cext = 0.0
    max_abs_z = 0.0
    r_cons_max = 0.0
    neg_vmax_traj: List[float] = []

    with torch.no_grad():
        for _ in range(rollout_steps):
            st, stats = soft_sim.step(st, adv_adapter, c_ext=c_ext, p_ext=p_ext, dt=cfg_adv.dt)

            cons = compute_conservation_residual(
                V_max=stats["V_max"],
                r_prol=stats["r_prol"],
                r_death=stats["r_death"],
                c_grid=st.c_grid,
                p_grid=st.p_grid,
                c_max_bound=c_ext,
                p_max_bound=p_ext,
            )
            step_nonfinite = not (
                _array_all_finite(st.c_grid)
                and _array_all_finite(st.p_grid)
                and _array_all_finite(st.z)
                and _array_all_finite(st.x)
                and _array_all_finite(st.w)
                and _array_all_finite(st.d)
                and _array_all_finite(stats["V_max"])
                and _array_all_finite(stats["r_prol"])
                and _array_all_finite(stats["r_death"])
            )

            r_cons_val, r_cons_nf = _safe_float(cons["R_cons"], default=1e4, lo=0.0, hi=1e4)
            c_ratio_raw = float(st.c_grid.max().item()) / c_ext if _array_all_finite(st.c_grid) else float("inf")
            c_ratio_val, c_nf = _safe_float(c_ratio_raw, default=1e4, lo=0.0, hi=1e4)
            z_abs_val, z_nf = _safe_float(stats["z_max_abs"], default=1e4, lo=0.0, hi=1e4)
            neg_v_val, neg_nf = _safe_float(stats["neg_vmax_frac"], default=1.0, lo=0.0, hi=1.0)

            if step_nonfinite or r_cons_nf or c_nf or z_nf or neg_nf:
                nonfinite_collapse = True
                c_ratio_val = max(c_ratio_val, 1e4) if c_nf else c_ratio_val
                z_abs_val = max(z_abs_val, 1e4) if z_nf else z_abs_val

            r_cons_max = max(r_cons_max, r_cons_val)
            max_c_over_cext = max(max_c_over_cext, c_ratio_val)
            max_abs_z = max(max_abs_z, z_abs_val)
            neg_vmax_traj.append(neg_v_val)

            if (r_cons_val > 1e-6) or step_nonfinite:
                violation_steps += 1

    conservation_violation_rate = float(violation_steps / max(rollout_steps, 1))
    neg_vmax_frac_mean = float(np.mean(neg_vmax_traj)) if neg_vmax_traj else 0.0

    return {
        "conservation_violation_rate": float(conservation_violation_rate),
        "max_c_over_cext": float(max_c_over_cext),
        "max_abs_z": float(max_abs_z),
        "R_cons_max": float(r_cons_max),
        "neg_vmax_frac_mean": float(neg_vmax_frac_mean),
        "nonfinite_collapse": bool(nonfinite_collapse),
    }


# ==============================================================================
# Task B5: Silicon Throughput, Memory Footprint & SRAM Residency
# ==============================================================================


def run_task_b5(
    adapter: BenchmarkModelAdapter,
    cfg_base: Optional[SimConfig] = None,
    *,
    quick: bool = False,
) -> Dict[str, Any]:
    """Task B5: Single-thread O(N) CPU throughput at N=10,000, G=202 & 128 KB SMEM residency."""
    N = 10_000
    L = math.sqrt(N / 1000.0)
    G = max(16, int(round(64.0 * math.sqrt(N / 1000.0))))
    cfg_b5 = _clone_sim_config(cfg_base, L=L, G=G)
    steps = 3 if quick else 10

    cell_area = 0.5 * math.sqrt(3.0) * (cfg_b5.r_eq ** 2)
    radius = min(0.80 * L, math.sqrt(N * cell_area / math.pi))

    orig_numba_threads = int(numba.get_num_threads())
    orig_torch_threads = int(torch.get_num_threads())

    cross_step_nan_count = 0
    elapsed_s = 1.0

    try:
        numba.set_num_threads(1)
        torch.set_num_threads(1)

        sim = make_simulator(adapter, cfg_b5, max_cells=15_000, auto_capacity=False)
        sim.warmup()

        # 1 throwaway parallel step at (N=10_000, G=202) before starting timer
        sim.init_disk(n_cells=N, radius=radius, seed=DEFAULT_BENCHMARK_SEED, w0=0.65, c_ext=1.0, p_ext=0.0)
        sim.step(c_ext=1.0, p_ext=0.0, dt=cfg_b5.dt)

        # Clean reset before timed rollout
        sim.init_disk(n_cells=N, radius=radius, seed=DEFAULT_BENCHMARK_SEED, w0=0.65, c_ext=1.0, p_ext=0.0)

        t0 = time.perf_counter()
        for _ in range(steps):
            stats = sim.step(c_ext=1.0, p_ext=0.0, dt=cfg_b5.dt)
            n_act = int(sim.n_active)
            step_ok = (
                _array_all_finite(sim.x[:n_act])
                and _array_all_finite(sim.w[:n_act])
                and _array_all_finite(sim.d[:n_act])
                and _array_all_finite(sim.z[:n_act])
                and _array_all_finite(sim.c_grid)
                and _array_all_finite(sim.p_grid)
                and _array_all_finite(stats["V_max"])
                and _array_all_finite(stats["r_prol"])
                and _array_all_finite(stats["r_death"])
                and _array_all_finite(stats["chi"])
            )
            if not step_ok:
                cross_step_nan_count += 1
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
    finally:
        numba.set_num_threads(orig_numba_threads)
        torch.set_num_threads(orig_torch_threads)

    ms_per_step = (elapsed_s * 1000.0) / float(steps)
    cpu_cells_per_sec = float(N * steps) / elapsed_s

    trainable_params = int(adapter.n_params)
    fp32_bytes = int(trainable_params * 4)
    smem_128kb_pct = float(100.0 * fp32_bytes / (128.0 * 1024.0))

    return {
        "N": int(N),
        "trainable_params": trainable_params,
        "fp32_bytes": fp32_bytes,
        "smem_128kb_pct": float(_safe_float(smem_128kb_pct, default=0.0, lo=0.0)[0]),
        "ms_per_step": float(_safe_float(ms_per_step, default=0.0, lo=0.0)[0]),
        "cpu_cells_per_sec": float(_safe_float(cpu_cells_per_sec, default=0.0, lo=0.0)[0]),
        "cross_step_nan_count": int(cross_step_nan_count),
    }


# ==============================================================================
# Suite Orchestrator
# ==============================================================================


def run_all_tasks(
    adapters: Dict[str, BenchmarkModelAdapter],
    *,
    quick: bool = False,
    cfg_base: Optional[SimConfig] = None,
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Evaluate all provided BenchmarkModelAdapters across B1-B5 using shared GT/cut/seed bundles."""
    cfg_eff = _clone_sim_config(cfg_base)

    # Precompute shared physics/oracle bundles once for all models
    gt_b1 = _build_b1_gt_bundle(cfg_eff, quick=quick)
    gt_b2 = _build_b2_gt_bundle(cfg_eff, quick=quick)
    cut_b3 = _build_b3_cut_bundle(cfg_eff, quick=quick)

    m3_mod = adapters["M3TANCell"].module if "M3TANCell" in adapters else None
    seed_b4 = _build_b4_seed_bundle(cfg_eff, quick=quick, m3_module=m3_mod)

    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for model_id, adapter in adapters.items():
        model_out: Dict[str, Dict[str, Any]] = {}

        if progress_cb is not None:
            progress_cb(model_id, "B1_ood_forecast")
        model_out["B1_ood_forecast"] = run_task_b1(
            adapter, cfg_eff, quick=quick, gt_bundle=gt_b1
        )

        if progress_cb is not None:
            progress_cb(model_id, "B2_zoning_bandpass")
        model_out["B2_zoning_bandpass"] = run_task_b2(
            adapter, cfg_eff, quick=quick, gt_bundle=gt_b2
        )

        if progress_cb is not None:
            progress_cb(model_id, "B3_wedge_closure")
        model_out["B3_wedge_closure"] = run_task_b3(
            adapter, cfg_eff, quick=quick, shared_cut_bundle=cut_b3
        )

        if progress_cb is not None:
            progress_cb(model_id, "B4_adversarial_audit")
        model_out["B4_adversarial_audit"] = run_task_b4(
            adapter, cfg_eff, quick=quick, shared_seed_bundle=seed_b4
        )

        if progress_cb is not None:
            progress_cb(model_id, "B5_silicon_throughput")
        model_out["B5_silicon_throughput"] = run_task_b5(
            adapter, cfg_eff, quick=quick
        )

        results[model_id] = model_out

    return results


__all__ = [
    "TASK_KEYS",
    "run_task_b1",
    "run_task_b2",
    "run_task_b3",
    "run_task_b4",
    "run_task_b5",
    "run_all_tasks",
]
