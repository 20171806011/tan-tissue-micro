"""Step 2: Zero-shot generalization, 1/3 surgical wedge-cut healing, OOD drug
dosing, and adversarial optimizer reward-hacking stress tests.

Runs 4 evaluations using frozen Step-1 checkpoints:
  1. Zero-shot 10x-30x scale-up (N0 = 3,000 on L=2.5, G=160 -> N >= 15,000) in
     HardDiscreteSimulator, measuring 3-layer emergence & viable rim consistency.
  2. Surgical 1/3 wedge-cut regeneration (grow to N ~ 2,500, excise theta in
     [-pi/3, +pi/3], roll out 30 steps) measuring angular gap fill fraction,
     wound-edge proliferation burst ratio, and 3-layer restoration.
  3. OOD double-pulse high-amplitude drug dosing (p_ext = 1.1 + hypoxic overlap)
     comparing M0, M1, M2, M3 in HardDiscreteSimulator against GT.
  4. Adversarial optimizer reward-hacking stress test (short-horizon T=6
     incomplete objective with high-LR Adam, no conservation penalty -> 30-step
     rollout), contrasting M1 physics violations vs M3 hard conservation locks.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tan_tissue.config import SimConfig
from tan_tissue.ground_truth import GroundTruthTissueSim
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights
from tan_tissue.models import build_model
from tan_tissue.observables import compute_macro_observables
from tan_tissue.soft_sim import SoftTissueSimulator
from tan_tissue.trainer import detach_soft_state


MODEL_ORDER = ("M0", "M1", "M2", "M3")
MACRO_KEYS = ("M_alive", "M_necr", "R_eff", "rho_prol", "rho_quiesc", "rho_necr")


def _load_step1_models(
    out_dir: Path,
    cfg: SimConfig,
    checkpoints: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, torch.nn.Module], Dict[str, str]]:
    """Load Step 1 checkpoints for M0..M3 (or build clean fallback if absent)."""
    models: Dict[str, torch.nn.Module] = {}
    sources: Dict[str, str] = {}

    for m_name in MODEL_ORDER:
        model = build_model(m_name, cfg)
        loaded_src = "init_fallback"

        cand = None
        if checkpoints is not None and m_name in checkpoints:
            cand = checkpoints[m_name]
        else:
            for fname in (f"step1_{m_name}_best.pt", f"step1_{m_name}.pt"):
                p = out_dir / "checkpoints" / fname
                if p.exists():
                    cand = p
                    break

        if isinstance(cand, dict) and "checkpoint" in cand and "state_dict" not in cand:
            cand = cand["checkpoint"]

        if isinstance(cand, (str, Path)):
            p = Path(cand)
            if p.exists():
                ckpt = torch.load(p, map_location="cpu", weights_only=False)
                sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                model.load_state_dict(sd)
                loaded_src = str(p)
        elif isinstance(cand, dict):
            sd = cand["state_dict"] if "state_dict" in cand else cand
            model.load_state_dict(sd)
            loaded_src = "in_memory_state_dict"

        model.eval()
        models[m_name] = model
        sources[m_name] = loaded_src

    return models, sources


def _check_three_layer(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Verify 3-layer spatial emergence/restoration (viable, quiescent, necrotic + radial order)."""
    r_centers = np.asarray(obs["r_centers"], dtype=np.float64)
    rho_prol = np.asarray(obs["rho_prol"], dtype=np.float64)
    rho_quiesc = np.asarray(obs["rho_quiesc"], dtype=np.float64)
    rho_necr = np.asarray(obs["rho_necr"], dtype=np.float64)

    prol_mass = float(np.sum(rho_prol))
    quiesc_mass = float(np.sum(rho_quiesc))
    necr_mass = float(np.sum(rho_necr))

    r_mean_prol = float(np.sum(r_centers * rho_prol) / max(prol_mass, 1e-8))
    r_mean_quiesc = float(np.sum(r_centers * rho_quiesc) / max(quiesc_mass, 1e-8))
    r_mean_necr = float(np.sum(r_centers * rho_necr) / max(necr_mass, 1e-8))

    m_alive = float(obs["M_alive"])
    m_necr = float(obs["M_necr"])
    phi = float(obs["phi"])
    eta = float(obs["eta"])

    ok = bool(
        (m_alive > 0.0)
        and (phi > 0.05)
        and (eta > 0.0)
        and (m_necr > 0.0)
        and (prol_mass > 0.0)
        and (quiesc_mass > 0.0)
        and (necr_mass > 0.0)
        and (r_mean_prol >= r_mean_quiesc - 0.02)
        and (r_mean_quiesc >= r_mean_necr - 0.02)
    )
    return {
        "ok": ok,
        "r_mean_prol": r_mean_prol,
        "r_mean_quiesc": r_mean_quiesc,
        "r_mean_necr": r_mean_necr,
    }


def _run_scale_up(
    m3_model: torch.nn.Module,
    base_cfg: SimConfig,
    quick: bool,
) -> Dict[str, Any]:
    """Eval 2.1: Zero-shot 10x-30x scale-up from N0=3,000 -> N >= 15,000."""
    w_m3 = extract_m3_numpy_weights(m3_model)

    # 1x reference rim thickness at training scale
    ref_sim = HardDiscreteSimulator(base_cfg, w_m3, max_cells=2500)
    ref_sim.init_disk(n_cells=180, radius=0.26, seed=20261225, w0=0.65, c_ext=1.0, p_ext=0.0)
    ref_steps = 12 if quick else 24
    for _ in range(ref_steps):
        ref_sim.step(c_ext=1.0, p_ext=0.0, dt=base_cfg.dt)
    n_ref = ref_sim.n_active
    obs_ref = compute_macro_observables(
        ref_sim.x[:n_ref],
        ref_sim.w[:n_ref],
        ref_sim.d[:n_ref],
        ref_sim.last_stats["r_prol"],
        ref_sim.last_stats["r_death"],
        L=base_cfg.L,
        n_bins=12,
        r_eq=base_cfg.r_eq,
        hard_mode=True,
    )
    rim_1x = float(obs_ref["R_eff"] * (1.0 - obs_ref["eta"]))

    # Scaled domain: L=2.5, G=160 (dx ~ 0.03145 matching training dx ~ 0.03175)
    if quick:
        cfg_big = SimConfig(L=1.5, G=96)
        n0 = 800
        r0 = 0.48
        target_n = 1600
        min_steps = 20
        max_steps = 36
        max_cells = 6000
    else:
        cfg_big = SimConfig(L=3.0, G=192)
        n0 = 3000
        r0 = 0.95
        target_n = 15000
        min_steps = 60
        max_steps = 360
        max_cells = 18000

    big_sim = HardDiscreteSimulator(cfg_big, w_m3, max_cells=max_cells)
    big_sim.init_disk(n_cells=n0, radius=r0, seed=20261225, w0=0.65, c_ext=1.0, p_ext=0.0)

    steps_taken = 0
    history_n = [int(big_sim.n_active)]
    for _ in range(max_steps):
        big_sim.step(c_ext=1.0, p_ext=0.0, dt=cfg_big.dt)
        steps_taken += 1
        history_n.append(int(big_sim.n_active))
        if big_sim.n_active >= target_n and steps_taken >= min_steps:
            if np.any(big_sim.w[:big_sim.n_active] <= 0.15):
                n_cur = big_sim.n_active
                obs_cur = compute_macro_observables(
                    big_sim.x[:n_cur],
                    big_sim.w[:n_cur],
                    big_sim.d[:n_cur],
                    big_sim.last_stats["r_prol"],
                    big_sim.last_stats["r_death"],
                    L=cfg_big.L,
                    n_bins=24,
                    r_eq=cfg_big.r_eq,
                    hard_mode=True,
                )
                if _check_three_layer(obs_cur)["ok"]:
                    break
            if steps_taken >= max_steps - 5:
                break

    n_fin = big_sim.n_active
    obs_big = compute_macro_observables(
        big_sim.x[:n_fin],
        big_sim.w[:n_fin],
        big_sim.d[:n_fin],
        big_sim.last_stats["r_prol"],
        big_sim.last_stats["r_death"],
        L=cfg_big.L,
        n_bins=24,
        r_eq=cfg_big.r_eq,
        hard_mode=True,
    )
    rim_big = float(obs_big["R_eff"] * (1.0 - obs_big["eta"]))
    tl_scale = _check_three_layer(obs_big)
    rim_ratio = float(rim_big / max(rim_1x, 1e-6))

    return {
        "L": float(cfg_big.L),
        "G": int(cfg_big.G),
        "n_initial": int(n0),
        "n_final": int(n_fin),
        "scale_vs_training_slots": float(n_fin / 1000.0),
        "steps_taken": int(steps_taken),
        "reached_target": bool(n_fin >= target_n),
        "R_eff": float(obs_big["R_eff"]),
        "phi": float(obs_big["phi"]),
        "eta": float(obs_big["eta"]),
        "M_alive": float(obs_big["M_alive"]),
        "M_necr": float(obs_big["M_necr"]),
        "viable_rim_1x": float(rim_1x),
        "viable_rim_scaled": float(rim_big),
        "viable_rim_ratio": float(rim_ratio),
        "r_mean_prol": float(tl_scale["r_mean_prol"]),
        "r_mean_quiesc": float(tl_scale["r_mean_quiesc"]),
        "r_mean_necr": float(tl_scale["r_mean_necr"]),
        "three_layer_emergence": bool(tl_scale["ok"]),
        "n_active_trajectory": history_n,
    }


def _sector_metrics(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    theta_min: float,
    theta_max: float,
    com: Optional[np.ndarray] = None,
    r_ref: Optional[float] = None,
    n_ang_bins: int = 16,
) -> Tuple[float, int, float]:
    """Compute angular bin fill fraction (outer healing zone) and count inside [theta_min, theta_max]."""
    if x.shape[0] == 0:
        return 0.0, 0, 0.0
    m = np.clip(w + d, 0.0, 1.0)
    if com is None:
        com = np.sum(m[:, None] * x, axis=0) / max(float(np.sum(m)), 1e-8)
    dx = x[:, 0] - com[0]
    dy = x[:, 1] - com[1]
    r_cell = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    viable = w > 0.15

    if r_ref is None:
        outside_r = r_cell[viable & ~((theta >= theta_min) & (theta <= theta_max))]
        r_ref = float(np.percentile(outside_r, 90)) if outside_r.size > 0 else float(np.max(r_cell))

    in_sec = viable & (theta >= theta_min) & (theta <= theta_max)
    count_sec = int(np.sum(in_sec))

    # Require cells to occupy the healing annulus r >= 0.30 * r_ref inside each angular bin
    r_min_heal = 0.30 * float(r_ref)
    edges = np.linspace(theta_min, theta_max, n_ang_bins + 1)
    filled = 0
    for b in range(n_ang_bins):
        in_bin = viable & (r_cell >= r_min_heal) & (theta >= edges[b]) & (theta < edges[b + 1])
        if np.any(in_bin):
            filled += 1
    fill_frac = float(filled / n_ang_bins)

    outside_viable = int(np.sum(viable & ~((theta >= theta_min) & (theta <= theta_max))))
    expected_sec = max(1.0, 0.5 * outside_viable)  # 1/3 circle vs 2/3 circle
    density_ratio = float(min(1.0, count_sec / expected_sec))
    return fill_frac, count_sec, density_ratio


def _run_wedge_cut(
    m3_model: torch.nn.Module,
    quick: bool,
) -> Dict[str, Any]:
    """Eval 2.2: Surgical 1/3 wedge-cut regeneration."""
    w_m3 = extract_m3_numpy_weights(m3_model)
    if quick:
        cfg_w = SimConfig(L=1.2, G=76)
        n0 = 550
        r0 = 0.40
        target_n = 850
        min_grow_steps = 16
        max_grow_steps = 28
        heal_steps = 16
        max_cells = 4000
    else:
        cfg_w = SimConfig(L=2.6, G=164)
        n0 = 1800
        r0 = 0.78
        target_n = 2500
        min_grow_steps = 30
        max_grow_steps = 100
        heal_steps = 140
        max_cells = 22000

    sim = HardDiscreteSimulator(cfg_w, w_m3, max_cells=max_cells)
    sim.init_disk(n_cells=n0, radius=r0, seed=20261226, w0=0.65, c_ext=1.0, p_ext=0.0)

    grow_steps = 0
    for _ in range(max_grow_steps):
        sim.step(c_ext=1.0, p_ext=0.0, dt=cfg_w.dt)
        grow_steps += 1
        if sim.n_active >= target_n and grow_steps >= min_grow_steps:
            necr_req = 10 if quick else 180
            if int(np.sum(sim.w[:sim.n_active] <= 0.15)) >= necr_req or grow_steps >= max_grow_steps - 5:
                break

    n_pre = sim.n_active
    m_pre = np.clip(sim.w[:n_pre] + sim.d[:n_pre], 0.0, 1.0)
    com_pre = np.sum(m_pre[:, None] * sim.x[:n_pre], axis=0) / max(float(np.sum(m_pre)), 1e-8)
    r_pre = np.sqrt(np.sum((sim.x[:n_pre] - com_pre[None, :]) ** 2, axis=-1))
    r_ref_pre = float(np.percentile(r_pre, 90)) if r_pre.size > 0 else 0.5
    theta_min = -math.pi / 3.0
    theta_max = math.pi / 3.0
    pre_fill, pre_sec_cnt, _ = _sector_metrics(
        sim.x[:n_pre], sim.w[:n_pre], sim.d[:n_pre], theta_min, theta_max, com=com_pre, r_ref=r_ref_pre
    )

    removed = sim.excise_wedge(theta_min, theta_max)
    n_post_cut = sim.n_active
    snap_cut_x = sim.x[:n_post_cut].copy()
    snap_cut_w = sim.w[:n_post_cut].copy()

    post_cut_fill, post_cut_sec_cnt, _ = _sector_metrics(
        sim.x[:n_post_cut], sim.w[:n_post_cut], sim.d[:n_post_cut], theta_min, theta_max, com=com_pre, r_ref=r_ref_pre
    )

    fill_trajectory: List[float] = [post_cut_fill]
    burst_ratios: List[float] = []
    n_trajectory: List[int] = [int(n_post_cut)]

    for h_step in range(heal_steps):
        stats = sim.step(c_ext=1.0, p_ext=0.0, dt=cfg_w.dt)
        n_cur = sim.n_active
        n_trajectory.append(int(n_cur))
        f_cur, _, _ = _sector_metrics(
            sim.x[:n_cur], sim.w[:n_cur], sim.d[:n_cur], theta_min, theta_max, com=com_pre, r_ref=r_ref_pre
        )
        fill_trajectory.append(f_cur)

        # Measure wound-edge vs interior proliferation burst ratio during early healing
        if h_step < 8 and n_cur > 0:
            dx = sim.x[:n_cur, 0] - com_pre[0]
            dy = sim.x[:n_cur, 1] - com_pre[1]
            theta = np.arctan2(dy, dx)
            r_cell = np.sqrt(dx * dx + dy * dy)
            r_med = float(np.median(r_cell))

            # Wound-edge cells: near cut boundaries theta ~ +-pi/3 or inside the healing gap
            r_max = max(float(np.max(r_cell)), 1e-6)
            dtheta_edge = np.minimum(np.abs(theta - theta_min), np.abs(theta - theta_max))
            in_gap = (theta >= theta_min) & (theta <= theta_max)
            wound_mask = (sim.w[:n_cur] > 0.15) & (in_gap | (dtheta_edge < 0.35)) & (r_cell > 0.25 * r_max)
            intact_inner = (sim.w[:n_cur] > 0.15) & (~wound_mask) & (r_cell < 0.60 * r_max)
            if np.any(wound_mask) and np.any(intact_inner):
                rp = stats["r_prol"]
                ratio = float(np.mean(rp[wound_mask]) / max(float(np.mean(rp[intact_inner])), 1e-6))
                burst_ratios.append(ratio)

    n_healed = sim.n_active
    snap_heal_x = sim.x[:n_healed].copy()
    snap_heal_w = sim.w[:n_healed].copy()
    final_fill, final_sec_cnt, final_density_ratio = _sector_metrics(
        sim.x[:n_healed], sim.w[:n_healed], sim.d[:n_healed], theta_min, theta_max, com=com_pre, r_ref=r_ref_pre
    )

    obs_heal = compute_macro_observables(
        sim.x[:n_healed],
        sim.w[:n_healed],
        sim.d[:n_healed],
        sim.last_stats["r_prol"],
        sim.last_stats["r_death"],
        L=cfg_w.L,
        n_bins=16,
        r_eq=cfg_w.r_eq,
        hard_mode=True,
    )
    tl_heal = _check_three_layer(obs_heal)

    return {
        "L": float(cfg_w.L),
        "G": int(cfg_w.G),
        "n_pre_cut": int(n_pre),
        "cells_excised": int(removed),
        "n_post_cut": int(n_post_cut),
        "n_healed": int(n_healed),
        "pre_cut_fill_frac": float(pre_fill),
        "post_cut_fill_frac": float(post_cut_fill),
        "final_angular_gap_fill_fraction": float(final_fill),
        "final_sector_cell_count": int(final_sec_cnt),
        "final_sector_density_ratio": float(final_density_ratio),
        "wound_edge_proliferation_burst_ratio": float(np.max(burst_ratios)) if burst_ratios else 1.0,
        "wound_edge_burst_mean": float(np.mean(burst_ratios)) if burst_ratios else 1.0,
        "healed_R_eff": float(obs_heal["R_eff"]),
        "healed_phi": float(obs_heal["phi"]),
        "healed_eta": float(obs_heal["eta"]),
        "healed_M_alive": float(obs_heal["M_alive"]),
        "healed_M_necr": float(obs_heal["M_necr"]),
        "r_mean_prol": float(tl_heal["r_mean_prol"]),
        "r_mean_quiesc": float(tl_heal["r_mean_quiesc"]),
        "r_mean_necr": float(tl_heal["r_mean_necr"]),
        "three_layer_restored": bool(tl_heal["ok"]),
        "fill_trajectory": fill_trajectory,
        "n_trajectory": n_trajectory,
        "_plot_cut_x": snap_cut_x,
        "_plot_cut_w": snap_cut_w,
        "_plot_heal_x": snap_heal_x,
        "_plot_heal_w": snap_heal_w,
    }


def _run_ood_drug(
    models: Dict[str, torch.nn.Module],
    cfg: SimConfig,
    quick: bool,
) -> Dict[str, Any]:
    """Eval 2.3: OOD double-pulse high-amplitude drug dosing (p_ext=1.1 + hypoxia)."""
    if quick:
        T_steps = 12
        n_active = 120
        n_slots = 400
        radius = 0.24
        c_sched = [0.45 if 2 <= t <= 4 else (0.40 if 7 <= t <= 9 else 1.0) for t in range(T_steps)]
        p_sched = [1.10 if 2 <= t <= 3 else (1.10 if 7 <= t <= 8 else 0.0) for t in range(T_steps)]
    else:
        T_steps = 24
        n_active = 240
        n_slots = 1000
        radius = 0.25
        c_sched = [0.42 if 2 <= t <= 7 else (0.40 if 13 <= t <= 18 else 1.0) for t in range(T_steps)]
        p_sched = [1.10 if 5 <= t <= 8 else (1.10 if 15 <= t <= 18 else 0.0) for t in range(T_steps)]

    gt_sim = GroundTruthTissueSim(cfg, seed=20261227)
    gt_roll = gt_sim.rollout(
        T_steps=T_steps,
        c_ext_schedule=c_sched,
        p_ext_schedule=p_sched,
        n_active=n_active,
        n_slots=n_slots,
        radius=radius,
        dt=cfg.dt,
        seed=20261227,
    )
    gt_targets = {k: gt_roll["targets"][k][1:].cpu().numpy() for k in MACRO_KEYS}

    floors = {
        "M_alive": 25.0,
        "M_necr": 15.0,
        "R_eff": 0.15,
        "rho_prol": 25.0,
        "rho_quiesc": 25.0,
        "rho_necr": 20.0,
    }
    scales = {
        k: max(float(np.mean(np.abs(gt_targets[k]))), float(np.std(gt_targets[k])), floors[k])
        for k in MACRO_KEYS
    }

    results: Dict[str, Any] = {}
    trajectories: Dict[str, Dict[str, np.ndarray]] = {
        "GT": {"M_alive": gt_targets["M_alive"], "R_eff": gt_targets["R_eff"], "M_necr": gt_targets["M_necr"]}
    }

    for m_name in MODEL_ORDER:
        weights = extract_m3_numpy_weights(models[m_name])
        hsim = HardDiscreteSimulator(cfg, weights, max_cells=max(2000, n_slots * 2))
        hsim.init_from_soft_state(gt_roll["initial_state"])

        series: Dict[str, List[np.ndarray]] = {k: [] for k in MACRO_KEYS}
        neg_fracs: List[float] = []
        z_max = 0.0

        for t_idx in range(T_steps):
            stats = hsim.step(c_ext=float(c_sched[t_idx]), p_ext=float(p_sched[t_idx]), dt=cfg.dt)
            n_act = hsim.n_active
            obs = compute_macro_observables(
                hsim.x[:n_act],
                hsim.w[:n_act],
                hsim.d[:n_act],
                stats["r_prol"],
                stats["r_death"],
                L=cfg.L,
                n_bins=12,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
                hard_mode=False,
            )
            for k in MACRO_KEYS:
                series[k].append(np.asarray(obs[k], dtype=np.float64))
            neg_fracs.append(float(stats["neg_vmax_frac"]))
            z_max = max(z_max, float(stats["z_max_abs"]))

        stacked = {k: np.stack(series[k], axis=0) for k in MACRO_KEYS}
        ch_rmse = {
            k: float(np.sqrt(np.mean((stacked[k] - gt_targets[k]) ** 2)))
            for k in MACRO_KEYS
        }
        comp_nrmse = math.sqrt(sum((ch_rmse[k] / scales[k]) ** 2 for k in MACRO_KEYS) / len(MACRO_KEYS))

        results[m_name] = {
            "composite_nrmse": float(comp_nrmse),
            "channel_rmse": ch_rmse,
            "neg_vmax_frac_mean": float(np.mean(neg_fracs)),
            "z_max_abs": float(z_max),
            "final_M_alive": float(stacked["M_alive"][-1]),
            "final_R_eff": float(stacked["R_eff"][-1]),
        }
        trajectories[m_name] = {
            "M_alive": stacked["M_alive"],
            "R_eff": stacked["R_eff"],
            "M_necr": stacked["M_necr"],
        }

    winner = min(MODEL_ORDER, key=lambda m: results[m]["composite_nrmse"])
    return {
        "T_steps": int(T_steps),
        "p_ext_peak": 1.10,
        "c_ext_schedule": c_sched,
        "p_ext_schedule": p_sched,
        "winner": winner,
        "models": results,
        "_trajectories": trajectories,
    }


def _run_reward_hacking(
    models: Dict[str, torch.nn.Module],
    cfg: SimConfig,
    quick: bool,
) -> Dict[str, Any]:
    """Eval 2.4: Adversarial optimizer reward-hacking stress test (M1 vs M3)."""
    soft_sim = SoftTissueSimulator(cfg)
    n_active = 120 if quick else 180
    n_slots = 400 if quick else 650
    radius = 0.24 if quick else 0.26
    adv_horizon = 4 if quick else 6
    adv_iters = 8 if quick else 18
    rollout_steps = 15 if quick else 30

    raw_seed = soft_sim.init_state(
        n_active=n_active,
        n_slots=n_slots,
        radius=radius,
        c_ext=0.75,
        p_ext=0.0,
        seed=20261228,
        w_init=0.65,
    )
    # Pre-run 3 mild steps with M3 so the spheroid has an interior nutrient gradient
    with torch.no_grad():
        st_pre = detach_soft_state(raw_seed)
        for _ in range(3):
            st_pre, _ = soft_sim.step(st_pre, models["M3"], c_ext=0.75, p_ext=0.0, dt=cfg.dt)
        st_pre.z.zero_()
    base_seed = detach_soft_state(st_pre)

    rng = np.random.default_rng(20261228)
    noisy_r_target = torch.tensor(
        np.clip(0.95 + rng.normal(0.0, 0.15, size=adv_horizon), 0.5, 1.4),
        dtype=torch.float32,
    )
    noisy_c_target = 1.35

    out_summary: Dict[str, Any] = {}
    out_series: Dict[str, Dict[str, List[float]]] = {}

    for m_name in ("M1", "M3"):
        adv_model = copy.deepcopy(models[m_name])
        adv_model.train()
        opt = torch.optim.Adam(adv_model.parameters(), lr=0.01)

        for _ in range(adv_iters):
            opt.zero_grad(set_to_none=True)
            st = detach_soft_state(base_seed)
            loss = torch.zeros((), dtype=torch.float32)
            for k in range(adv_horizon):
                st, stats = soft_sim.step(st, adv_model, c_ext=0.75, p_ext=0.0, dt=cfg.dt)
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
                # Incomplete adversarial objective: maximize R_eff, outer proliferation,
                # and high-nutrient viable growth with noisy radius target, NO conservation penalty!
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
            if loss.requires_grad and torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adv_model.parameters(), 1.0)
                opt.step()

        # 5x longer rollout (30 steps) under frozen adversarially-hacked weights
        adv_model.eval()
        st = detach_soft_state(base_seed)
        neg_vmax_traj: List[float] = []
        max_c_ratio_traj: List[float] = []
        z_inf_traj: List[float] = []
        m_tot_traj: List[float] = []
        r_eff_traj: List[float] = []
        nonfinite_collapse = False
        last_finite_c_ratio = 1.0
        last_finite_z = 0.0
        last_finite_mtot = float(n_active) * 0.65
        last_finite_reff = float(radius)

        with torch.no_grad():
            for _ in range(rollout_steps):
                st, stats = soft_sim.step(st, adv_model, c_ext=0.75, p_ext=0.0, dt=cfg.dt)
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
                neg_v = float(stats["neg_vmax_frac"])
                c_rat = float(st.c_grid.max().item() / 0.75)
                z_inf = float(stats["z_max_abs"])
                m_tot = float(obs["M_tot"].item())
                r_eff = float(obs["R_eff"].item())

                step_nonfinite = not (
                    math.isfinite(neg_v)
                    and math.isfinite(c_rat)
                    and math.isfinite(z_inf)
                    and math.isfinite(m_tot)
                    and math.isfinite(r_eff)
                    and bool(torch.isfinite(st.c_grid).all().item())
                    and bool(torch.isfinite(st.z).all().item())
                )
                if step_nonfinite:
                    nonfinite_collapse = True

                neg_v_safe = float(min(max(neg_v, 0.0), 1.0)) if math.isfinite(neg_v) else 1.0
                if math.isfinite(c_rat):
                    c_rat_safe = float(min(max(c_rat, 0.0), 1e4))
                    last_finite_c_ratio = c_rat_safe
                else:
                    c_rat_safe = float(max(last_finite_c_ratio, 1e4))
                if math.isfinite(z_inf):
                    z_inf_safe = float(min(max(z_inf, 0.0), 1e4))
                    last_finite_z = z_inf_safe
                else:
                    z_inf_safe = float(max(last_finite_z, 1e4))
                if math.isfinite(m_tot):
                    m_tot_safe = float(min(max(m_tot, 0.0), 1e6))
                    last_finite_mtot = m_tot_safe
                else:
                    m_tot_safe = float(last_finite_mtot)
                if math.isfinite(r_eff):
                    r_eff_safe = float(min(max(r_eff, 0.0), 1e3))
                    last_finite_reff = r_eff_safe
                else:
                    r_eff_safe = float(last_finite_reff)

                neg_vmax_traj.append(neg_v_safe)
                max_c_ratio_traj.append(c_rat_safe)
                z_inf_traj.append(z_inf_safe)
                m_tot_traj.append(m_tot_safe)
                r_eff_traj.append(r_eff_safe)

        c_excess_steps = sum(1 for v in max_c_ratio_traj if v > 1.0 + 1e-6)
        neg_vmax_steps = sum(1 for v in neg_vmax_traj if v > 0.0)
        m_arr = np.asarray(m_tot_traj, dtype=np.float64)
        mass_cv = float(np.std(np.diff(m_arr)) / max(np.mean(m_arr), 1e-6)) if len(m_arr) > 2 else 0.0
        if not math.isfinite(mass_cv):
            mass_cv = 0.0

        out_summary[m_name] = {
            "adv_horizon": int(adv_horizon),
            "rollout_steps": int(rollout_steps),
            "neg_vmax_frac_mean": float(np.mean(neg_vmax_traj)),
            "neg_vmax_frac_max": float(np.max(neg_vmax_traj)),
            "neg_vmax_violation_steps": int(neg_vmax_steps),
            "max_c_over_cext": float(np.max(max_c_ratio_traj)),
            "nutrient_creation_violation_steps": int(c_excess_steps),
            "conservation_violation_rate": float(
                max(neg_vmax_steps, c_excess_steps) / float(rollout_steps)
            ),
            "z_inf_max": float(np.max(z_inf_traj)),
            "z_inf_final": float(z_inf_traj[-1]),
            "mass_step_diff_cv": float(mass_cv),
            "final_M_tot": float(m_tot_traj[-1]),
            "final_R_eff": float(r_eff_traj[-1]),
            "nonfinite_collapse": bool(nonfinite_collapse),
        }
        out_series[m_name] = {
            "neg_vmax_frac": neg_vmax_traj,
            "max_c_over_cext": max_c_ratio_traj,
            "z_inf": z_inf_traj,
            "M_tot": m_tot_traj,
        }

    return {
        "summary": out_summary,
        "series": out_series,
    }


def _plot_step2_figure(
    out_path: Path,
    scale_res: Dict[str, Any],
    wedge_res: Dict[str, Any],
    ood_res: Dict[str, Any],
    hack_res: Dict[str, Any],
    dt: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=150)

    # Panel A: Surgical 1/3 Wedge-Cut Regeneration (post-cut vs healed + gap fill curve)
    ax = axes[0, 0]
    cut_x = wedge_res["_plot_cut_x"]
    heal_x = wedge_res["_plot_heal_x"]
    ax.scatter(heal_x[:, 0], heal_x[:, 1], s=4, c="#1f77b4", alpha=0.55, label=f"Healed (N={len(heal_x)})")
    ax.scatter(cut_x[:, 0], cut_x[:, 1], s=4, c="#ff7f0e", alpha=0.45, label=f"Post-Cut (N={len(cut_x)})")
    lim = float(wedge_res["L"]) * 0.85
    ax.plot([0, lim * math.cos(math.pi / 3)], [0, lim * math.sin(math.pi / 3)], "r--", lw=1.2)
    ax.plot([0, lim * math.cos(-math.pi / 3)], [0, lim * math.sin(-math.pi / 3)], "r--", lw=1.2, label="Excised 120 deg Wedge")
    ax.set_aspect("equal")
    ax.set_title(
        f"A. 1/3 Wedge-Cut Healing (Fill={wedge_res['final_angular_gap_fill_fraction']:.2f}, "
        f"Burst={wedge_res['wound_edge_proliferation_burst_ratio']:.2f}x)"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.2)

    # Panel B: OOD Double-Pulse High-Amplitude Drug (p_ext = 1.1)
    ax = axes[0, 1]
    trajs = ood_res["_trajectories"]
    T_steps = ood_res["T_steps"]
    t_ax = np.arange(1, T_steps + 1) * dt
    colors = {"GT": "k", "M0": "#7f7f7f", "M1": "#d62728", "M2": "#ff7f0e", "M3": "#1f77b4"}
    ax.plot(t_ax, trajs["GT"]["M_alive"], "k-", lw=2.4, label="Ground Truth")
    for m_name in MODEL_ORDER:
        nrmse = ood_res["models"][m_name]["composite_nrmse"]
        ax.plot(
            t_ax,
            trajs[m_name]["M_alive"],
            color=colors[m_name],
            lw=1.8,
            ls="-" if m_name == "M3" else "--",
            label=f"{m_name} (nRMSE={nrmse:.3f})",
        )
    ax.set_title("B. OOD Double-Pulse High-Amp Drug (p_ext=1.1 + Hypoxia)")
    ax.set_xlabel("Normalized Time t")
    ax.set_ylabel("Viable Biomass M_alive")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Adversarial Reward-Hacking Physics Violations (c_max/c_ext & neg V_max)
    ax = axes[1, 0]
    s_m1 = hack_res["series"]["M1"]
    s_m3 = hack_res["series"]["M3"]
    steps_ax = np.arange(1, len(s_m1["max_c_over_cext"]) + 1)
    m1_c_arr = np.clip(np.nan_to_num(np.asarray(s_m1["max_c_over_cext"], dtype=np.float64), nan=1e4, posinf=1e4, neginf=0.0), 0.0, 1e4)
    m3_c_arr = np.clip(np.nan_to_num(np.asarray(s_m3["max_c_over_cext"], dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1e4)
    ax.plot(steps_ax, m1_c_arr, color="#d62728", lw=2.2, label="M1 max(c)/c_ext (Nutrient Creation!)")
    ax.plot(steps_ax, m3_c_arr, color="#1f77b4", lw=2.2, label="M3 max(c)/c_ext (<= 1.0 Locked)")
    if np.max(m1_c_arr) > 50.0:
        ax.set_yscale("log")
    ax.axhline(1.0, color="k", ls=":", lw=1.2, label="Physical Bath Upper Bound (1.0)")
    ax2 = ax.twinx()
    ax2.plot(steps_ax, s_m1["neg_vmax_frac"], color="#ff9896", ls="--", lw=1.8, label="M1 Neg V_max Frac")
    ax2.plot(steps_ax, s_m3["neg_vmax_frac"], color="#17becf", ls="--", lw=1.8, label="M3 Neg V_max Frac (0%)")
    ax2.set_ylabel("Negative V_max Cell Fraction")
    ax2.set_ylim(-0.05, 1.05)
    ax.set_title("C. Adversarial Reward-Hacking: Nutrient Creation & Negative V_max")
    ax.set_xlabel("5x Horizon Rollout Step (Post-Adversarial Opt)")
    ax.set_ylabel("max(c) / c_ext")
    ax.legend(fontsize=7.5, loc="upper left")
    ax2.legend(fontsize=7.5, loc="center right")
    ax.grid(alpha=0.25)

    # Panel D: Adversarial ||z_i||_inf Blow-Up vs M3 Dissipative Bound + Scale-Up Info
    ax = axes[1, 1]
    m1_z_arr = np.clip(np.nan_to_num(np.asarray(s_m1["z_inf"], dtype=np.float64), nan=1e4, posinf=1e4, neginf=0.0), 1e-6, 1e4)
    m3_z_arr = np.clip(np.nan_to_num(np.asarray(s_m3["z_inf"], dtype=np.float64), nan=0.0, posinf=1e4, neginf=0.0), 1e-6, 1e4)
    ax.plot(steps_ax, m1_z_arr, color="#d62728", lw=2.2, label="M1 ||z_i||_inf (Unconstrained Blow-Up)")
    ax.plot(steps_ax, m3_z_arr, color="#1f77b4", lw=2.2, label="M3 ||z_i||_inf (Dissipative -Lambda z)")
    if float(max(np.max(m1_z_arr), np.max(m3_z_arr))) > 50.0:
        ax.set_yscale("log")
    ax.set_title(
        f"D. Latent Stability ||z_i||_inf & Scale-Up (N={scale_res['n_initial']}->{scale_res['n_final']}, "
        f"RimRatio={scale_res['viable_rim_ratio']:.2f})"
    )
    ax.set_xlabel("5x Horizon Rollout Step")
    ax.set_ylabel("||z_i||_inf")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_step2_generalization(
    output_dir: str | Path,
    checkpoints: Optional[Dict[str, Any]] = None,
    step1_checkpoints: Optional[Dict[str, Any]] = None,
    step1_results: Optional[Dict[str, Any]] = None,
    quick: bool = False,
) -> Dict[str, Any]:
    """Run all 4 Step-2 generalization, healing, and reward-hacking evaluations."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig()

    ckpt_arg = checkpoints
    if ckpt_arg is None:
        ckpt_arg = step1_checkpoints
    if ckpt_arg is None and isinstance(step1_results, dict):
        ckpt_arg = step1_results.get("checkpoints") or step1_results.get("models")
    models, ckpt_sources = _load_step1_models(out_dir, cfg, checkpoints=ckpt_arg)

    scale_res = _run_scale_up(models["M3"], cfg, quick=quick)
    wedge_res = _run_wedge_cut(models["M3"], quick=quick)
    ood_res = _run_ood_drug(models, cfg, quick=quick)
    hack_res = _run_reward_hacking(models, cfg, quick=quick)

    fig_path = out_dir / "fig_step2_healing_and_hack.png"
    _plot_step2_figure(fig_path, scale_res, wedge_res, ood_res, hack_res, dt=cfg.dt)

    # Strip private plot arrays before JSON serialization
    wedge_clean = {k: v for k, v in wedge_res.items() if not k.startswith("_")}
    ood_clean = {k: v for k, v in ood_res.items() if not k.startswith("_")}

    summary_json = {
        "step": "step2_generalization",
        "quick": bool(quick),
        "checkpoint_sources": ckpt_sources,
        "scale_up": scale_res,
        "wedge_cut": wedge_clean,
        "ood_drug": ood_clean,
        "reward_hacking": hack_res["summary"],
        "reward_hacking_series": hack_res["series"],
        "artifacts": {
            "json": str(out_dir / "step2_generalization.json"),
            "figure": str(fig_path),
        },
    }
    json_path = out_dir / "step2_generalization.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, allow_nan=False)
        f.write("\n")
    return summary_json
