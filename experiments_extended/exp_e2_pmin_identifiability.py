"""Experiment E2: Empirical validation of minimal perturbation protocol P_min (Track 2 Theorem 4.1).

Compares two matched-budget M3TANCell (578-param) inverse-training regimes using
the exact macroscopic ReplayPoolTrainer + SoftTissueSimulator pipeline:
  1. R1_normoxia_only: 4 sub-necrotic steady normoxia trajectories (radius=0.14),
     where Theorem 4.1 predicts a 6D phenotypic gauge nullspace.
  2. R4_P_min: 4-protocol excitation curriculum {P1_normoxia, P2_hypoxia,
     P3_pulsed, P4_wedge_cut}, using a differentiable target_extractor for
     macroscopic sector_occupancy anchored to fixed pre-cut com_pre on P4.

Evaluates frozen R1 and R4 models identically across 3 held-out OOD tasks:
  - OOD-1: ood_multipulse_drug_hypoxia
  - OOD-2: ood_wedge_regeneration (with com_pre drift & final_gap_fill_error)
  - OOD-3: ood_shifted_supply
plus cross-seed phenotypic gauge ambiguity across a 48-point 4D sensory grid.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import argparse
import concurrent.futures
import copy
import json
import math
import multiprocessing
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from tan_tissue.config import SimConfig
from tan_tissue.ground_truth import GroundTruthTissueSim
from tan_tissue.models import build_model, count_parameters
from tan_tissue.observables import compute_macro_observables
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.trainer import PoolSlot, RegimeSpec, ReplayPoolTrainer, detach_soft_state


MACRO_KEYS = ("M_alive", "M_necr", "R_eff", "rho_prol", "rho_quiesc", "rho_necr")
REGIME_ORDER = ("R1_normoxia_only", "R4_P_min")
WEDGE_THETA_MIN = -math.pi / 3.0
WEDGE_THETA_MAX = math.pi / 3.0
COS_THETA_BOUND = math.cos(math.pi / 3.0)


def _init_step1_balanced(model: torch.nn.Module, model_name: str = "M3") -> None:
    """Apply symmetric initial scaling matching step1_ablation.py:236-260."""
    key = model_name.strip().upper()
    with torch.no_grad():
        if key in ("M2", "M3"):
            for proj in (*model.q_projs, *model.k_projs, *model.v_projs):
                proj.weight.div_(1.5)
            for proj in model.k_projs:
                proj.weight[:, 3].mul_(0.25)
            for proj in model.v_projs:
                proj.weight[:, 3].mul_(0.25)
            for proj in model.q_projs:
                proj.weight[:, 7].mul_(0.25)

            model.W_s.weight.div_(1.6)
            model.state_mlp[0].weight.div_(1.6)
            model.state_mlp[0].weight[:, 3].mul_(0.25)
            model.state_mlp[2].weight.div_(1.6)

            model.readout_mlp[0].weight.div_(1.4)
            model.readout_mlp[0].weight[:, 7].mul_(0.25)
            if model.readout_mlp[-1].bias is not None:
                model.readout_mlp[-1].bias.copy_(
                    torch.tensor([0.7, 0.1, -0.4, 0.0], dtype=model.readout_mlp[-1].bias.dtype)
                )


def _compute_sector_occupancy_torch(
    x: torch.Tensor,
    w: torch.Tensor,
    d: torch.Tensor,
    com_pre: torch.Tensor,
) -> torch.Tensor:
    """Differentiable macroscopic sector occupancy around fixed pre-cut com_pre."""
    dx = x[:, 0] - com_pre[0]
    dy = x[:, 1] - com_pre[1]
    r2 = dx * dx + dy * dy
    r = torch.sqrt(r2 + 1e-12)
    cos_theta = dx / r
    ang_gate = torch.sigmoid(12.0 * (cos_theta - COS_THETA_BOUND))
    rad_gate = torch.sigmoid(15.0 * (r - 0.10))
    w_pos = torch.clamp(w, min=0.0)
    num = torch.sum(w_pos * ang_gate * rad_gate)
    denom = torch.clamp(torch.sum(w_pos), min=1e-6)
    return num / denom


def _sector_metrics_np(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    theta_min: float,
    theta_max: float,
    com: np.ndarray,
    r_ref: float,
    n_ang_bins: int = 16,
) -> Tuple[float, int, float]:
    """Angular bin fill fraction (outer healing zone) relative to fixed com_pre & r_ref."""
    if x.shape[0] == 0:
        return 0.0, 0, 0.0
    dx = x[:, 0] - com[0]
    dy = x[:, 1] - com[1]
    r_cell = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    viable = w > 0.15

    in_sec = viable & (theta >= theta_min) & (theta <= theta_max)
    count_sec = int(np.sum(in_sec))

    r_min_heal = 0.30 * float(r_ref)
    edges = np.linspace(theta_min, theta_max, n_ang_bins + 1)
    filled = 0
    for b in range(n_ang_bins):
        in_bin = viable & (r_cell >= r_min_heal) & (theta >= edges[b]) & (theta < edges[b + 1])
        if np.any(in_bin):
            filled += 1
    fill_frac = float(filled / n_ang_bins)

    outside_viable = int(np.sum(viable & ~((theta >= theta_min) & (theta <= theta_max))))
    expected_sec = max(1.0, 0.5 * outside_viable)
    density_ratio = float(min(1.0, count_sec / expected_sec))
    return fill_frac, count_sec, density_ratio


def _compute_com_np(x: np.ndarray, w: np.ndarray, d: np.ndarray) -> np.ndarray:
    m = np.clip(w + d, 0.0, 1.0)
    m_sum = float(np.sum(m))
    if m_sum < 1e-8:
        return np.zeros((2,), dtype=np.float64)
    return (np.sum(m[:, None] * x, axis=0) / m_sum).astype(np.float64)


def _excise_soft_state_wedge(
    state: SoftState,
    com_pre: torch.Tensor,
    theta_min: float = WEDGE_THETA_MIN,
    theta_max: float = WEDGE_THETA_MAX,
) -> SoftState:
    """Excise angular wedge [theta_min, theta_max] around fixed com_pre and zero latent z."""
    st = detach_soft_state(state)
    m = torch.clamp(st.w + st.d, min=0.0, max=1.0)
    active = m >= 1e-3
    dx = st.x[:, 0] - com_pre[0]
    dy = st.x[:, 1] - com_pre[1]
    theta = torch.atan2(dy, dx)
    in_wedge = active & (theta >= theta_min) & (theta <= theta_max)

    if bool(in_wedge.any().item()):
        st.x[in_wedge] = 0.0
        st.w[in_wedge] = 0.0
        st.d[in_wedge] = 0.0
        st.H[in_wedge] = 0.0
    st.z.zero_()
    return st


def _build_wedge_gt_trajectory(
    gt_sim: GroundTruthTissueSim,
    cfg: SimConfig,
    T_steps: int,
    n_slots: int,
    pre_grow_steps: int,
    n_active_init: int,
    radius_init: float,
    seed: int,
) -> Dict[str, Any]:
    """Pre-grow spheroid, record fixed com_pre, excise 1/3 wedge, and roll out GT."""
    init_pre = gt_sim.init_disk(
        n_active=n_active_init,
        n_slots=n_slots,
        radius=radius_init,
        c_ext=1.0,
        p_ext=0.0,
        seed=seed,
    )
    pre_roll = gt_sim.rollout(
        T_steps=pre_grow_steps,
        c_ext_schedule=1.0,
        p_ext_schedule=0.0,
        init_state=init_pre,
        n_slots=n_slots,
        dt=cfg.dt,
        return_states=True,
    )
    pre_state = pre_roll["states"][-1]
    m_pre = torch.clamp(pre_state.w + pre_state.d, min=0.0, max=1.0)
    m_sum_pre = torch.clamp(m_pre.sum(), min=1e-8)
    com_pre_t = torch.sum(m_pre.unsqueeze(-1) * pre_state.x, dim=0) / m_sum_pre

    active_pre = (m_pre >= 1e-3).cpu().numpy()
    x_pre_act = pre_state.x.cpu().numpy()[active_pre]
    r_pre_act = np.sqrt(
        np.sum((x_pre_act - com_pre_t.cpu().numpy()[None, :]) ** 2, axis=-1)
    )
    r_ref_pre = float(np.percentile(r_pre_act, 90)) if r_pre_act.size > 0 else float(radius_init)

    post_cut_state = _excise_soft_state_wedge(pre_state, com_pre_t)

    gt_roll = gt_sim.rollout(
        T_steps=T_steps,
        c_ext_schedule=1.0,
        p_ext_schedule=0.0,
        init_state=post_cut_state,
        n_slots=n_slots,
        dt=cfg.dt,
        return_states=True,
    )

    sec_occ_list: List[torch.Tensor] = []
    fill_list: List[float] = []
    com_pre_np = com_pre_t.detach().cpu().numpy().astype(np.float64)
    for st in gt_roll["states"]:
        sec_occ_list.append(_compute_sector_occupancy_torch(st.x, st.w, st.d, com_pre_t))
        fill_val, _, _ = _sector_metrics_np(
            st.x.cpu().numpy(),
            st.w.cpu().numpy(),
            st.d.cpu().numpy(),
            WEDGE_THETA_MIN,
            WEDGE_THETA_MAX,
            com=com_pre_np,
            r_ref=r_ref_pre,
        )
        fill_list.append(fill_val)

    gt_roll["targets"]["sector_occupancy"] = torch.stack(sec_occ_list, dim=0).detach()
    gt_roll["com_pre"] = com_pre_t.detach().clone()
    gt_roll["r_ref_pre"] = float(r_ref_pre)
    gt_roll["fill_trajectory"] = fill_list
    gt_roll["com_final"] = _compute_com_np(
        gt_roll["states"][-1].x.cpu().numpy(),
        gt_roll["states"][-1].w.cpu().numpy(),
        gt_roll["states"][-1].d.cpu().numpy(),
    )
    return gt_roll


def _compute_channel_scales(
    gt_targets_list: Sequence[Dict[str, torch.Tensor]],
    keys: Sequence[str] = MACRO_KEYS,
) -> Dict[str, float]:
    floors = {
        "M_alive": 25.0,
        "M_necr": 2.0,
        "R_eff": 0.12,
        "rho_prol": 20.0,
        "rho_quiesc": 15.0,
        "rho_necr": 3.0,
        "sector_occupancy": 0.05,
    }
    scales: Dict[str, float] = {}
    for k in keys:
        vals = torch.cat([t[k][1:].reshape(-1) for t in gt_targets_list if k in t], dim=0)
        mag = float(vals.abs().mean().item())
        std = float(vals.std().item()) if vals.numel() > 1 else 0.0
        scales[k] = max(mag, std, floors.get(k, 1e-2))
    return scales


def _build_training_protocols(
    cfg: SimConfig,
    quick: bool,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Build strictly macroscopic training trajectories for R1 and R4, plus held-out OOD tasks."""
    gt_sim = GroundTruthTissueSim(cfg, seed=20261225)
    if quick:
        T_total = 12
        n_slots = 400
        n_norm = 65
        n_hyp = 110
        n_pulse = 105
        n_wedge_pre = 110
        pre_grow_steps = 5
        n_ood_init = 110
        p3_c = [0.35 if (3 <= t <= 5 or 8 <= t <= 9) else 1.0 for t in range(T_total)]
        p3_p = [0.55 if (4 <= t <= 6) else 0.0 for t in range(T_total)]
        ood1_c = [0.42 if 2 <= t <= 4 else (0.48 if 7 <= t <= 9 else 1.0) for t in range(T_total)]
        ood1_p = [0.75 if 4 <= t <= 6 else (0.60 if 9 <= t <= 10 else 0.0) for t in range(T_total)]
        ood3_c = [0.55 if t < 6 else 0.32 for t in range(T_total)]
    else:
        T_total = 24
        n_slots = 560
        n_norm = 85
        n_hyp = 180
        n_pulse = 160
        n_wedge_pre = 200
        pre_grow_steps = 8
        n_ood_init = 180
        p3_c = [0.35 if (6 <= t <= 10 or 16 <= t <= 19) else 1.0 for t in range(T_total)]
        p3_p = [0.55 if (8 <= t <= 12) else 0.0 for t in range(T_total)]
        ood1_c = [0.42 if 4 <= t <= 8 else (0.48 if 15 <= t <= 19 else 1.0) for t in range(T_total)]
        ood1_p = [0.75 if 9 <= t <= 13 else (0.60 if 18 <= t <= 21 else 0.0) for t in range(T_total)]
        ood3_c = [0.55 if t < 12 else 0.32 for t in range(T_total)]

    # Regime 1: 4 sub-necrotic steady normoxia trajectories
    r1_protocols: List[Dict[str, Any]] = []
    for i in range(4):
        roll = gt_sim.rollout(
            T_steps=T_total,
            c_ext_schedule=1.0,
            p_ext_schedule=0.0,
            n_active=n_norm,
            n_slots=n_slots,
            radius=0.14,
            dt=cfg.dt,
            seed=20261300 + i,
        )
        eta_end = float(roll["targets"]["eta"][-1].item())
        if eta_end >= 0.10:
            raise RuntimeError(f"R1 normoxia slot {i} exceeded sub-necrotic bound: eta_end={eta_end:.4f}")
        r1_protocols.append(
            {
                "cond_id": i,
                "name": f"R1_normoxia_{i}",
                "T_total": T_total,
                "dt": cfg.dt,
                "initial_state": detach_soft_state(roll["initial_state"]),
                "c_ext": roll["c_ext"],
                "p_ext": roll["p_ext"],
                "targets": {k: roll["targets"][k].detach().clone() for k in MACRO_KEYS},
                "eta_end": eta_end,
            }
        )

    # Regime 4: Minimal perturbation protocol P_min = {P1_normoxia, P2_hypoxia, P3_pulsed, P4_wedge_cut}
    p1 = gt_sim.rollout(
        T_steps=T_total,
        c_ext_schedule=1.0,
        p_ext_schedule=0.0,
        n_active=n_norm,
        n_slots=n_slots,
        radius=0.14,
        dt=cfg.dt,
        seed=20261310,
    )
    p2 = gt_sim.rollout(
        T_steps=T_total,
        c_ext_schedule=0.42,
        p_ext_schedule=0.0,
        n_active=n_hyp,
        n_slots=n_slots,
        radius=0.25,
        dt=cfg.dt,
        seed=20261311,
    )
    p3 = gt_sim.rollout(
        T_steps=T_total,
        c_ext_schedule=p3_c,
        p_ext_schedule=p3_p,
        n_active=n_pulse,
        n_slots=n_slots,
        radius=0.24,
        dt=cfg.dt,
        seed=20261312,
    )
    p4 = _build_wedge_gt_trajectory(
        gt_sim=gt_sim,
        cfg=cfg,
        T_steps=T_total,
        n_slots=n_slots,
        pre_grow_steps=pre_grow_steps,
        n_active_init=n_wedge_pre,
        radius_init=0.30,
        seed=20261313,
    )

    r4_protocols: List[Dict[str, Any]] = [
        {
            "cond_id": 0,
            "name": "P1_normoxia",
            "T_total": T_total,
            "dt": cfg.dt,
            "initial_state": detach_soft_state(p1["initial_state"]),
            "c_ext": p1["c_ext"],
            "p_ext": p1["p_ext"],
            "targets": {k: p1["targets"][k].detach().clone() for k in MACRO_KEYS},
            "eta_end": float(p1["targets"]["eta"][-1].item()),
        },
        {
            "cond_id": 1,
            "name": "P2_hypoxia",
            "T_total": T_total,
            "dt": cfg.dt,
            "initial_state": detach_soft_state(p2["initial_state"]),
            "c_ext": p2["c_ext"],
            "p_ext": p2["p_ext"],
            "targets": {k: p2["targets"][k].detach().clone() for k in MACRO_KEYS},
            "eta_end": float(p2["targets"]["eta"][-1].item()),
        },
        {
            "cond_id": 2,
            "name": "P3_pulsed",
            "T_total": T_total,
            "dt": cfg.dt,
            "initial_state": detach_soft_state(p3["initial_state"]),
            "c_ext": p3["c_ext"],
            "p_ext": p3["p_ext"],
            "targets": {k: p3["targets"][k].detach().clone() for k in MACRO_KEYS},
            "eta_end": float(p3["targets"]["eta"][-1].item()),
        },
        {
            "cond_id": 3,
            "name": "P4_wedge_cut",
            "T_total": T_total,
            "dt": cfg.dt,
            "initial_state": detach_soft_state(p4["initial_state"]),
            "c_ext": p4["c_ext"],
            "p_ext": p4["p_ext"],
            "targets": {
                **{k: p4["targets"][k].detach().clone() for k in MACRO_KEYS},
                "sector_occupancy": p4["targets"]["sector_occupancy"].detach().clone(),
            },
            "com_pre": p4["com_pre"].detach().clone(),
            "eta_end": float(p4["targets"]["eta"][-1].item()),
        },
    ]

    # Held-out OOD Evaluation Suite
    ood_n_slots = 480 if quick else 720
    ood1 = gt_sim.rollout(
        T_steps=T_total,
        c_ext_schedule=ood1_c,
        p_ext_schedule=ood1_p,
        n_active=n_ood_init,
        n_slots=ood_n_slots,
        radius=0.25,
        dt=cfg.dt,
        seed=20261400,
    )
    ood2 = _build_wedge_gt_trajectory(
        gt_sim=gt_sim,
        cfg=cfg,
        T_steps=T_total,
        n_slots=ood_n_slots,
        pre_grow_steps=pre_grow_steps,
        n_active_init=n_wedge_pre,
        radius_init=0.28,
        seed=20261401,
    )
    ood3 = gt_sim.rollout(
        T_steps=T_total,
        c_ext_schedule=ood3_c,
        p_ext_schedule=[0.0] * T_total,
        n_active=n_ood_init,
        n_slots=ood_n_slots,
        radius=0.25,
        dt=cfg.dt,
        seed=20261402,
    )

    ood_suite = {
        "ood_multipulse_drug_hypoxia": ood1,
        "ood_wedge_regeneration": ood2,
        "ood_shifted_supply": ood3,
    }
    return {"R1_normoxia_only": r1_protocols, "R4_P_min": r4_protocols}, ood_suite


@torch.no_grad()
def _evaluate_model_on_ood_task(
    sim: SoftTissueSimulator,
    model: torch.nn.Module,
    task_name: str,
    gt_data: Dict[str, Any],
    dt: float,
) -> Dict[str, Any]:
    """Roll out frozen model on a held-out OOD trajectory and compute task-specific metrics."""
    model.eval()
    cfg = sim.cfg
    state = detach_soft_state(gt_data["initial_state"])
    c_ext = gt_data["c_ext"]
    p_ext = gt_data["p_ext"]
    gt_targets = gt_data["targets"]
    T_steps = len(c_ext)

    com_pre_t: Optional[torch.Tensor] = gt_data.get("com_pre", None)
    com_pre_np = com_pre_t.cpu().numpy().astype(np.float64) if com_pre_t is not None else None
    r_ref_pre = float(gt_data.get("r_ref_pre", 0.28))

    pred_series: Dict[str, List[torch.Tensor]] = {k: [] for k in MACRO_KEYS}
    sec_occ_pred: List[float] = []
    fill_pred_traj: List[float] = []
    if com_pre_t is not None and com_pre_np is not None:
        init_fill, _, _ = _sector_metrics_np(
            state.x.cpu().numpy(),
            state.w.cpu().numpy(),
            state.d.cpu().numpy(),
            WEDGE_THETA_MIN,
            WEDGE_THETA_MAX,
            com=com_pre_np,
            r_ref=r_ref_pre,
        )
        fill_pred_traj.append(init_fill)

    for t_idx in range(T_steps):
        state, stats = sim.step(state, model, c_ext=float(c_ext[t_idx]), p_ext=float(p_ext[t_idx]), dt=dt)
        obs = compute_macro_observables(
            state.x,
            state.w,
            state.d,
            stats["r_prol"],
            stats["r_death"],
            L=cfg.L,
            n_bins=12,
            r_eq=cfg.r_eq,
            beta_obs=cfg.beta_obs,
        )
        for k in MACRO_KEYS:
            pred_series[k].append(obs[k].detach())
        if com_pre_t is not None and com_pre_np is not None:
            sec_occ_pred.append(float(_compute_sector_occupancy_torch(state.x, state.w, state.d, com_pre_t).item()))
            f_cur, _, _ = _sector_metrics_np(
                state.x.cpu().numpy(),
                state.w.cpu().numpy(),
                state.d.cpu().numpy(),
                WEDGE_THETA_MIN,
                WEDGE_THETA_MAX,
                com=com_pre_np,
                r_ref=r_ref_pre,
            )
            fill_pred_traj.append(f_cur)

    # Fair shared GT normalization scales per OOD task (matching step2_generalization.py:462-473)
    scales = _compute_channel_scales([gt_targets], keys=MACRO_KEYS)
    rmses: Dict[str, float] = {}
    pred_arrays: Dict[str, np.ndarray] = {}
    norm_sq = 0.0
    for k in MACRO_KEYS:
        pred_t = torch.stack(pred_series[k], dim=0)
        tgt_t = gt_targets[k][1:].to(pred_t.dtype)
        err = pred_t - tgt_t
        rmse_k = float(torch.sqrt(torch.mean(err * err)).item())
        rmses[k] = rmse_k
        norm_sq += (rmse_k / scales[k]) ** 2
        pred_arrays[k] = pred_t.cpu().numpy()

    composite_nrmse = math.sqrt(norm_sq / float(len(MACRO_KEYS)))
    growth_nrmse = math.sqrt(sum((rmses[k] / scales[k]) ** 2 for k in ("M_alive", "M_necr", "R_eff")) / 3.0)
    profile_nrmse = math.sqrt(sum((rmses[k] / scales[k]) ** 2 for k in ("rho_prol", "rho_quiesc", "rho_necr")) / 3.0)

    out: Dict[str, Any] = {
        "task_name": task_name,
        "composite_nrmse": float(composite_nrmse),
        "growth_nrmse": float(growth_nrmse),
        "profile_nrmse": float(profile_nrmse),
        "channel_rmse": rmses,
        "pred": pred_arrays,
    }
    if task_name == "ood_wedge_regeneration" and com_pre_np is not None:
        gt_sec = gt_targets["sector_occupancy"][1:].cpu().numpy()
        pred_sec = np.asarray(sec_occ_pred, dtype=np.float64)
        sec_rmse = float(np.sqrt(np.mean((pred_sec - gt_sec) ** 2)))

        fill_gt_final = float(gt_data["fill_trajectory"][-1])
        fill_pred_final = float(fill_pred_traj[-1])
        final_gap_fill_error = abs(fill_pred_final - fill_gt_final)

        com_final_pred = _compute_com_np(
            state.x.cpu().numpy(), state.w.cpu().numpy(), state.d.cpu().numpy()
        )
        com_final_gt = np.asarray(gt_data["com_final"], dtype=np.float64)
        wedge_com_drift = float(np.linalg.norm(com_final_pred - com_final_gt))
        com_drift_from_pre = float(np.linalg.norm(com_final_pred - com_pre_np))

        out.update(
            {
                "sector_occupancy_rmse": sec_rmse,
                "final_gap_fill_error": float(final_gap_fill_error),
                "wedge_com_drift": wedge_com_drift,
                "com_drift_from_pre": com_drift_from_pre,
                "pred_sector_occupancy": pred_sec,
                "pred_fill_trajectory": np.asarray(fill_pred_traj, dtype=np.float64),
            }
        )
    return out


@torch.no_grad()
def _probe_model_gauge_grid(model: torch.nn.Module, cfg: SimConfig) -> np.ndarray:
    """Evaluate normalized phenotypes over 48-point 4D sensory grid (steady + shock windows).

    Returns array of shape [96, 4]: columns = [V_max/V_cap, r_prol/rp_cap, r_death/rd_cap, chi/chi_cap].
    """
    model.eval()
    c_vals = (0.15, 0.35, 0.65, 1.0)
    p_vals = (0.0, 0.4, 0.8)
    rho_vals = (0.4, 1.0)
    grad_vals = (0.1, 1.0)

    grid_pts = [
        [c, p, rho, g]
        for c in c_vals
        for p in p_vals
        for rho in rho_vals
        for g in grad_vals
    ]
    u_probe = torch.tensor(grid_pts, dtype=torch.float32)  # [48, 4]
    n_pts = u_probe.shape[0]
    W = cfg.W

    # 1. Steady W-step window at probe u
    z_s = torch.zeros((n_pts, cfg.d_z), dtype=torch.float32)
    H_s = u_probe.unsqueeze(1).repeat(1, W, 1)
    for _ in range(W):
        z_s, H_s, out_s = model.forward_step(u_probe, z_s, H_s, cfg.dt)

    # 2. Shock-perturbed window: W-1 baseline normoxia steps -> sharp transition to u_probe
    u_base = torch.stack(
        [
            torch.ones(n_pts, dtype=torch.float32),
            torch.zeros(n_pts, dtype=torch.float32),
            u_probe[:, 2],
            u_probe[:, 3],
        ],
        dim=-1,
    )
    z_sh = torch.zeros((n_pts, cfg.d_z), dtype=torch.float32)
    H_sh = u_base.unsqueeze(1).repeat(1, W, 1)
    z_sh, H_sh, out_sh = model.forward_step(u_probe, z_sh, H_sh, cfg.dt)

    def _norm_stack(out: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack(
            [
                out["V_max"] / cfg.V_max_cap,
                out["r_prol"] / cfg.r_prol_cap,
                out["r_death"] / cfg.r_death_cap,
                out["chi"] / cfg.chi_cap,
            ],
            dim=-1,
        )

    pheno = torch.cat([_norm_stack(out_s), _norm_stack(out_sh)], dim=0)  # [96, 4]
    return pheno.cpu().numpy().astype(np.float64)


@torch.no_grad()
def _evaluate_train_score(
    soft_sim: SoftTissueSimulator,
    model: torch.nn.Module,
    protocols: Sequence[Dict[str, Any]],
    scales_by_cond: Dict[int, Dict[str, float]],
    loss_weights: Dict[str, float],
    target_extractor: Optional[Callable[..., Dict[str, torch.Tensor]]],
    dt: float,
) -> float:
    model.eval()
    cfg = soft_sim.cfg
    scores: List[float] = []
    for proto in protocols:
        state = detach_soft_state(proto["initial_state"])
        c_ext = proto["c_ext"]
        p_ext = proto["p_ext"]
        targets = proto["targets"]
        T_total = int(proto["T_total"])
        cond_scales = scales_by_cond[int(proto["cond_id"])]

        keys = [k for k in targets.keys() if k in loss_weights]
        pred_series: Dict[str, List[torch.Tensor]] = {k: [] for k in keys}
        for t_idx in range(T_total):
            state, stats = soft_sim.step(state, model, c_ext=float(c_ext[t_idx]), p_ext=float(p_ext[t_idx]), dt=dt)
            obs = compute_macro_observables(
                state.x,
                state.w,
                state.d,
                stats["r_prol"],
                stats["r_death"],
                L=cfg.L,
                n_bins=12,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
            )
            if target_extractor is not None:
                obs = target_extractor(obs, state, stats)
            for k in keys:
                pred_series[k].append(obs[k].detach())

        w_sum = sum(loss_weights[k] for k in keys)
        sq = 0.0
        for k in keys:
            pred_t = torch.stack(pred_series[k], dim=0)
            tgt_t = targets[k][1:].to(pred_t.dtype)
            rmse_k = float(torch.sqrt(torch.mean((pred_t - tgt_t) ** 2)).item())
            sq += loss_weights[k] * (rmse_k / cond_scales[k]) ** 2
        scores.append(math.sqrt(sq / max(w_sum, 1e-8)))

    model.train()
    return float(np.mean(scores))


class _StabilizedReplayPoolTrainer(ReplayPoolTrainer):
    """ReplayPoolTrainer with WSD LR schedule and phenotypic temporal smoothness.

    Applied identically to both R1_normoxia_only and R4_P_min under matched hyperparameters.
    """

    def __init__(
        self,
        *args: Any,
        rdeath_smooth_weight: float = 1e-2,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.rdeath_smooth_weight = float(rdeath_smooth_weight)

    def _compute_window_loss_with_pheno(
        self,
        reg: RegimeSpec,
        pred_steps: List[Tuple[int, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        scales = self._scales[reg.cond_id]
        total = torch.zeros((), dtype=torch.float32, device=self.device)
        n_obs = 0

        prev_vmax: Optional[torch.Tensor] = None
        prev_rd: Optional[torch.Tensor] = None
        prev_active: Optional[torch.Tensor] = None
        vmax_reg_term = torch.zeros((), dtype=torch.float32, device=self.device)
        rd_reg_term = torch.zeros((), dtype=torch.float32, device=self.device)
        n_reg_steps = 0

        v_cap = float(getattr(self.sim.cfg, "V_max_cap", 0.0040))
        rd_cap = float(getattr(self.sim.cfg, "r_death_cap", 0.80))

        for t_target, obs_dict, vmax, r_death, active_mask in pred_steps:
            if prev_vmax is not None and active_mask.any():
                both = active_mask & prev_active
                if both.any():
                    dv = (vmax[both] - prev_vmax[both]) / v_cap
                    dr = (r_death[both] - prev_rd[both]) / rd_cap
                    vmax_reg_term = vmax_reg_term + (dv * dv).mean()
                    rd_reg_term = rd_reg_term + (dr * dr).mean()
                    n_reg_steps += 1
            prev_vmax = vmax
            prev_rd = r_death
            prev_active = active_mask

            if reg.observed_mask is not None and not bool(reg.observed_mask[t_target].item()):
                continue

            if self.custom_loss_fn is not None:
                step_loss = self.custom_loss_fn(obs_dict, reg.targets, t_target, reg.cond_id, vmax)
                total = total + step_loss
                n_obs += 1
                continue

            step_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            for key, target_seq in reg.targets.items():
                if key not in obs_dict:
                    continue
                weight = self.loss_weights.get(key, 1.0)
                if weight <= 0.0:
                    continue
                s = scales.get(key, 1.0)
                pred_n = obs_dict[key] / s
                tgt_n = target_seq[t_target] / s
                huber = F.smooth_l1_loss(pred_n, tgt_n, beta=1.0)
                mse = F.mse_loss(pred_n, tgt_n)
                step_loss = step_loss + weight * (0.25 * huber + 0.75 * mse)
            total = total + step_loss
            n_obs += 1

        if n_obs > 0:
            total = total / float(n_obs)
        if n_reg_steps > 0:
            if self.vmax_smooth_weight > 0.0:
                total = total + self.vmax_smooth_weight * (vmax_reg_term / float(n_reg_steps))
            if self.rdeath_smooth_weight > 0.0:
                total = total + self.rdeath_smooth_weight * (rd_reg_term / float(n_reg_steps))
        return total

    def pushforward_slot(self, slot_idx: int) -> Tuple[torch.Tensor, int]:
        slot = self.pool[slot_idx]
        reg = self._regime_by_id[slot.cond_id]

        if slot.step_idx >= reg.T_total:
            self._refresh_slot(slot_idx)
            slot = self.pool[slot_idx]

        state = slot.state
        cur_step = slot.step_idx
        horizon = min(self.T_push, reg.T_total - cur_step)
        L = float(getattr(self.sim.cfg, "L", 1.0))
        r_eq = float(getattr(self.sim.cfg, "r_eq", 0.035))

        pred_steps: List[Tuple[int, Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for k in range(horizon):
            t_idx = cur_step + k
            c_ext = reg.get_c_ext(t_idx)
            p_ext = reg.get_p_ext(t_idx)
            next_state, stats = self.sim.step(state, self.model, c_ext=c_ext, p_ext=p_ext, dt=reg.dt)

            obs = compute_macro_observables(
                next_state.x,
                next_state.w,
                next_state.d,
                stats["r_prol"],
                stats["r_death"],
                L=L,
                n_bins=self.n_bins,
                r_eq=r_eq,
            )
            if self.target_extractor is not None:
                obs = self.target_extractor(obs, next_state, stats)

            active_mask = (next_state.w + next_state.d) > 1e-3
            pred_steps.append((t_idx + 1, obs, stats["V_max"], stats["r_death"], active_mask))
            state = next_state

        loss = self._compute_window_loss_with_pheno(reg, pred_steps)
        next_step_idx = cur_step + horizon

        if next_step_idx >= reg.T_total:
            self._refresh_slot(slot_idx)
            self.pool[slot_idx].last_loss = float(loss.detach().item())
        else:
            self.pool[slot_idx] = PoolSlot(
                state=detach_soft_state(state),
                cond_id=slot.cond_id,
                step_idx=next_step_idx,
                age=slot.age + 1,
                last_loss=float(loss.detach().item()),
            )
        return loss, horizon

    def train(
        self,
        n_iters: int = 220,
        lr: float = 4.5e-3,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.25,
        eval_fn: Optional[Callable[[torch.nn.Module, int], float]] = None,
        log_every: int = 11,
        readout_lr_mult: float = 1.5,
        warmup_frac: float = 0.08,
        plateau_frac: float = 0.42,
        eta_min_ratio: float = 0.02,
        pheno_smooth_weight: float = 0.0,
    ) -> Dict[str, Any]:
        self.model.train()
        if readout_lr_mult != 1.0 and hasattr(self.model, "readout_mlp"):
            ro_params = list(self.model.readout_mlp.parameters())
            ro_ids = {id(p) for p in ro_params}
            other_params = [p for p in self.model.parameters() if id(p) not in ro_ids]
            param_groups = [
                {"params": other_params, "lr": lr},
                {"params": ro_params, "lr": lr * float(readout_lr_mult)},
            ]
            optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        warmup_iters = max(1, int(round(warmup_frac * max(1, n_iters))))
        plateau_end = max(warmup_iters + 1, int(round((warmup_frac + plateau_frac) * max(1, n_iters))))

        def _lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_iters:
                return 0.15 + 0.85 * (float(step_idx + 1) / float(warmup_iters))
            if step_idx < plateau_end:
                return 1.0
            denom = max(1, n_iters - plateau_end)
            progress = min(1.0, float(step_idx - plateau_end) / float(denom))
            return eta_min_ratio + 0.5 * (1.0 - eta_min_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        loss_history: List[float] = []
        best_loss = float("inf")
        ema_loss: Optional[float] = None
        best_state_dict = copy.deepcopy(self.model.state_dict())

        for it in range(1, n_iters + 1):
            optimizer.zero_grad(set_to_none=True)

            for s in self.pool:
                s.age += 1

            sampled_indices = self._sample_one_per_regime()
            losses: List[torch.Tensor] = []
            for idx in sampled_indices:
                slot_loss, _ = self.pushforward_slot(idx)
                losses.append(slot_loss)

            batch_loss = torch.stack(losses).mean()
            if pheno_smooth_weight > 0.0 and hasattr(self.model, "readout_mlp"):
                ro_w_l2 = sum(
                    (p * p).mean()
                    for p in self.model.readout_mlp.parameters()
                    if p.ndim >= 2
                )
                batch_loss = batch_loss + float(pheno_smooth_weight) * ro_w_l2

            if batch_loss.requires_grad and torch.isfinite(batch_loss):
                batch_loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
                optimizer.step()
            scheduler.step()

            loss_val = float(batch_loss.detach().item())
            loss_history.append(loss_val)

            if self.refresh_interval > 0 and (it % self.refresh_interval == 0):
                worst_idx = max(
                    range(len(self.pool)),
                    key=lambda i: (self.pool[i].age, self.pool[i].last_loss),
                )
                self._refresh_slot(worst_idx)

            if math.isfinite(loss_val):
                ema_loss = loss_val if ema_loss is None else (0.85 * ema_loss + 0.15 * loss_val)
                if eval_fn is None and it >= max(1, n_iters // 3) and ema_loss < best_loss:
                    best_loss = ema_loss
                    best_state_dict = copy.deepcopy(self.model.state_dict())

            if eval_fn is not None and (it == n_iters or (log_every > 0 and it % log_every == 0)):
                eval_score = float(eval_fn(self.model, it))
                if math.isfinite(eval_score) and eval_score < best_loss:
                    best_loss = eval_score
                    best_state_dict = copy.deepcopy(self.model.state_dict())

        if not math.isfinite(best_loss):
            best_state_dict = copy.deepcopy(self.model.state_dict())
            best_loss = loss_history[-1] if loss_history else float("inf")

        return {
            "loss_history": loss_history,
            "best_loss": float(best_loss),
            "best_state_dict": best_state_dict,
            "final_state_dict": copy.deepcopy(self.model.state_dict()),
        }


def _run_single_regime_seed(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker-safe training + OOD evaluation for a single (regime_name, seed) pair."""
    regime_name: str = task["regime_name"]
    seed: int = int(task["seed"])
    cfg: SimConfig = task["cfg"]
    protocols: List[Dict[str, Any]] = task["protocols"]
    ood_suite: Dict[str, Dict[str, Any]] = task["ood_suite"]
    n_iters: int = int(task["n_iters"])
    pool_size: int = int(task["pool_size"])
    is_quick: bool = bool(task["is_quick"])
    single_thread: bool = bool(task.get("single_thread", False))

    if single_thread or (not is_quick):
        torch.set_num_threads(1)

    torch.manual_seed(seed)
    np.random.seed(seed)

    soft_sim = SoftTissueSimulator(cfg)
    model = build_model("M3", cfg)
    _init_step1_balanced(model, "M3")
    n_params = count_parameters(model)

    # Differentiable target_extractor for R4's P4_wedge_cut sector_occupancy anchored to fixed com_pre
    target_extractor = None
    com_pre_p4: Optional[torch.Tensor] = None
    for proto in protocols:
        if "com_pre" in proto and proto["com_pre"] is not None:
            com_pre_p4 = proto["com_pre"].detach().clone()
            break

    if com_pre_p4 is not None:
        def _extract_sector_occ(
            obs: Dict[str, torch.Tensor],
            next_state: SoftState,
            stats: Dict[str, Any],
            com_ref: torch.Tensor = com_pre_p4,
        ) -> Dict[str, torch.Tensor]:
            out = dict(obs)
            out["sector_occupancy"] = _compute_sector_occupancy_torch(
                next_state.x, next_state.w, next_state.d, com_ref
            )
            return out

        target_extractor = _extract_sector_occ

    regimes: List[RegimeSpec] = []
    for proto in protocols:
        init_seed = detach_soft_state(proto["initial_state"])
        regimes.append(
            RegimeSpec(
                cond_id=int(proto["cond_id"]),
                name=str(proto["name"]),
                T_total=int(proto["T_total"]),
                dt=float(proto["dt"]),
                c_ext=proto["c_ext"],
                p_ext=proto["p_ext"],
                seed_fn=lambda s=init_seed: detach_soft_state(s),
                targets={k: v.detach().clone() for k, v in proto["targets"].items()},
            )
        )

    # Identical loss weights, balanced global/per-condition scaling, & hyperparameters across R1 and R4
    loss_weights = {
        "rho_prol": 1.0,
        "rho_quiesc": 1.0,
        "rho_necr": 2.0,
        "M_alive": 10.0,
        "M_necr": 3.0,
        "R_eff": 5.0,
        "sector_occupancy": 4.0,
    }
    train_scale_keys = list(MACRO_KEYS) + (["sector_occupancy"] if com_pre_p4 is not None else [])
    global_scales = _compute_channel_scales([p["targets"] for p in protocols], keys=train_scale_keys)
    eff_scales_by_cond: Dict[int, Dict[str, float]] = {}
    for proto in protocols:
        cid = int(proto["cond_id"])
        p_keys = [k for k in proto["targets"].keys() if k in train_scale_keys]
        reg_scales = _compute_channel_scales([proto["targets"]], keys=p_keys)
        eff_scales_by_cond[cid] = {
            k: (
                (max(reg_scales[k], 1e-8) ** 0.84) * (max(global_scales[k], 1e-8) ** 0.16)
                if k in ("M_necr", "rho_necr")
                else global_scales[k]
            )
            for k in p_keys
        }

    def _balanced_scaled_loss(
        obs_dict: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        t_target: int,
        cond_id: int,
        vmax: torch.Tensor,
        s_map: Dict[int, Dict[str, float]] = eff_scales_by_cond,
        lw: Dict[str, float] = loss_weights,
    ) -> torch.Tensor:
        step_loss = torch.zeros((), dtype=torch.float32, device=vmax.device)
        c_scales = s_map[int(cond_id)]
        for key, target_seq in targets.items():
            if key not in obs_dict:
                continue
            w = lw.get(key, 1.0)
            if w <= 0.0:
                continue
            s = c_scales.get(key, 1.0)
            pred_n = obs_dict[key] / s
            tgt_n = target_seq[t_target] / s
            huber = F.smooth_l1_loss(pred_n, tgt_n, beta=1.0)
            mse = F.mse_loss(pred_n, tgt_n)
            step_loss = step_loss + w * (0.25 * huber + 0.75 * mse)
        return step_loss

    trainer = _StabilizedReplayPoolTrainer(
        sim=soft_sim,
        model=model,
        regimes=regimes,
        T_push=6,
        pool_size=pool_size,
        refresh_interval=6,
        loss_weights=loss_weights,
        vmax_smooth_weight=2e-2,
        rdeath_smooth_weight=1e-2,
        target_extractor=target_extractor,
        custom_loss_fn=_balanced_scaled_loss,
        seed=seed,
    )

    eval_start = int(round(0.65 * n_iters))

    def _eval_fn(cur_model: torch.nn.Module, it: int) -> float:
        if (not is_quick) and (it < eval_start):
            return float("inf")
        return _evaluate_train_score(
            soft_sim,
            cur_model,
            protocols,
            eff_scales_by_cond,
            loss_weights,
            target_extractor,
            cfg.dt,
        )

    train_res = trainer.train(
        n_iters=n_iters,
        lr=4.5e-3,
        weight_decay=1e-4,
        grad_clip=1.25,
        eval_fn=_eval_fn,
        log_every=9 if not is_quick else max(5, n_iters // 5),
        readout_lr_mult=1.5,
        warmup_frac=0.08,
        plateau_frac=0.42,
        eta_min_ratio=0.02,
        pheno_smooth_weight=0.0,
    )
    model.load_state_dict(train_res["best_state_dict"])
    model.eval()

    ood_evals = {
        task_name: _evaluate_model_on_ood_task(soft_sim, model, task_name, gt_data, cfg.dt)
        for task_name, gt_data in ood_suite.items()
    }
    overall_ood = float(
        np.mean([ood_evals[k]["composite_nrmse"] for k in ood_suite.keys()])
    )
    probe_pheno = _probe_model_gauge_grid(model, cfg)

    ood1 = ood_evals["ood_multipulse_drug_hypoxia"]
    ood2 = ood_evals["ood_wedge_regeneration"]
    ood3 = ood_evals["ood_shifted_supply"]

    per_seed_rec = {
        "seed": int(seed),
        "best_pool_loss": float(train_res["best_loss"]),
        "final_pool_loss": float(train_res["loss_history"][-1]),
        "ood_overall_nrmse": overall_ood,
        "ood_multipulse_nrmse": float(ood1["composite_nrmse"]),
        "ood_multipulse_growth_nrmse": float(ood1["growth_nrmse"]),
        "ood_multipulse_profile_nrmse": float(ood1["profile_nrmse"]),
        "ood_wedge_nrmse": float(ood2["composite_nrmse"]),
        "ood_wedge_sector_rmse": float(ood2["sector_occupancy_rmse"]),
        "ood_wedge_final_gap_fill_error": float(ood2["final_gap_fill_error"]),
        "ood_wedge_com_drift": float(ood2["wedge_com_drift"]),
        "ood_wedge_com_drift_from_pre": float(ood2["com_drift_from_pre"]),
        "ood_shifted_supply_nrmse": float(ood3["composite_nrmse"]),
        "ood_shifted_supply_mnecr_rmse": float(ood3["channel_rmse"]["M_necr"]),
    }

    return {
        "regime_name": regime_name,
        "seed": int(seed),
        "n_params": int(n_params),
        "per_seed_rec": per_seed_rec,
        "probe_pheno": probe_pheno,
        "ood_multipulse_M_alive": ood1["pred"]["M_alive"],
        "ood_wedge_fill": ood2["pred_fill_trajectory"],
        "ood_wedge_sector_occ": ood2["pred_sector_occupancy"],
    }


def run_e2_pmin_identifiability(
    quick: bool = False,
    seeds: Sequence[int] = (20261225, 20261226, 20261227),
) -> Dict[str, Any]:
    """Run Experiment E2: P_min identifiability & gauge nullspace collapse validation."""
    if quick:
        seeds_to_run = (int(seeds[0]),)
        n_iters = 14
        pool_size = 8
    else:
        seeds_to_run = tuple(int(s) for s in seeds)
        n_iters = 220
        pool_size = 20

    cfg = SimConfig()
    protocols_by_regime, ood_suite = _build_training_protocols(cfg, quick=quick)

    tasks = [
        {
            "regime_name": regime_name,
            "seed": seed,
            "cfg": cfg,
            "protocols": protocols_by_regime[regime_name],
            "ood_suite": ood_suite,
            "n_iters": n_iters,
            "pool_size": pool_size,
            "is_quick": bool(quick),
            "single_thread": False,
        }
        for regime_name in REGIME_ORDER
        for seed in seeds_to_run
    ]

    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    can_spawn_pool = (
        len(tasks) > 1
        and multiprocessing.current_process().name == "MainProcess"
        and isinstance(main_file, str)
        and os.path.isfile(main_file)
    )
    if can_spawn_pool:
        for t in tasks:
            t["single_thread"] = True
        max_workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 2))
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
                worker_results = list(pool.map(_run_single_regime_seed, tasks))
        except Exception:
            for t in tasks:
                t["single_thread"] = False
            worker_results = [_run_single_regime_seed(t) for t in tasks]
    else:
        worker_results = [_run_single_regime_seed(t) for t in tasks]

    regimes_out: Dict[str, Any] = {}
    plot_regimes: Dict[str, Any] = {}
    n_params_val = 578

    for regime_name in REGIME_ORDER:
        r_res = [w for w in worker_results if w["regime_name"] == regime_name]
        r_res.sort(key=lambda w: w["seed"])
        n_params_val = int(r_res[0]["n_params"])
        recs = [w["per_seed_rec"] for w in r_res]

        # Cross-seed phenotypic gauge spread over the 48-point (steady + shock) grid
        pheno_stack = np.stack([w["probe_pheno"] for w in r_res], axis=0)  # [K, 96, 4]
        if pheno_stack.shape[0] > 1:
            spread_per_ch = np.mean(np.std(pheno_stack, axis=0), axis=0)  # [4]
        else:
            spread_per_ch = np.zeros((4,), dtype=np.float64)

        g_vmax = float(spread_per_ch[0])
        g_rprol = float(spread_per_ch[1])
        g_rdeath = float(spread_per_ch[2])
        g_chi = float(spread_per_ch[3])
        g_mean = float(np.mean(spread_per_ch))

        regimes_out[regime_name] = {
            "ood_overall_nrmse_mean": float(np.mean([r["ood_overall_nrmse"] for r in recs])),
            "ood_overall_nrmse_std": float(np.std([r["ood_overall_nrmse"] for r in recs])),
            "ood_multipulse_nrmse_mean": float(np.mean([r["ood_multipulse_nrmse"] for r in recs])),
            "ood_wedge_nrmse_mean": float(np.mean([r["ood_wedge_nrmse"] for r in recs])),
            "ood_wedge_sector_rmse_mean": float(np.mean([r["ood_wedge_sector_rmse"] for r in recs])),
            "ood_wedge_final_gap_fill_error_mean": float(
                np.mean([r["ood_wedge_final_gap_fill_error"] for r in recs])
            ),
            "ood_wedge_com_drift_mean": float(np.mean([r["ood_wedge_com_drift"] for r in recs])),
            "ood_shifted_supply_nrmse_mean": float(
                np.mean([r["ood_shifted_supply_nrmse"] for r in recs])
            ),
            "ood_shifted_supply_mnecr_rmse_mean": float(
                np.mean([r["ood_shifted_supply_mnecr_rmse"] for r in recs])
            ),
            "gauge_spread_vmax": g_vmax,
            "gauge_spread_rprol": g_rprol,
            "gauge_spread_rdeath": g_rdeath,
            "gauge_spread_chi": g_chi,
            "gauge_spread_mean": g_mean,
            "per_seed": recs,
        }

        m_alive_stack = np.stack([w["ood_multipulse_M_alive"] for w in r_res], axis=0)
        fill_stack = np.stack([w["ood_wedge_fill"] for w in r_res], axis=0)
        sec_occ_stack = np.stack([w["ood_wedge_sector_occ"] for w in r_res], axis=0)
        plot_regimes[regime_name] = {
            "ood_multipulse_M_alive_mean": m_alive_stack.mean(axis=0).tolist(),
            "ood_multipulse_M_alive_std": m_alive_stack.std(axis=0).tolist(),
            "ood_wedge_fill_mean": fill_stack.mean(axis=0).tolist(),
            "ood_wedge_fill_std": fill_stack.std(axis=0).tolist(),
            "ood_wedge_sector_occ_mean": sec_occ_stack.mean(axis=0).tolist(),
            "ood_wedge_sector_occ_std": sec_occ_stack.std(axis=0).tolist(),
        }

    r1_overall = regimes_out["R1_normoxia_only"]["ood_overall_nrmse_mean"]
    r4_overall = regimes_out["R4_P_min"]["ood_overall_nrmse_mean"]
    rel_err_red = float((r1_overall - r4_overall) / max(r1_overall, 1e-12))

    r1_g = regimes_out["R1_normoxia_only"]["gauge_spread_mean"]
    r4_g = regimes_out["R4_P_min"]["gauge_spread_mean"]
    if r1_g > 1e-12:
        gauge_collapse_ratio = float(r4_g / r1_g)
    else:
        gauge_collapse_ratio = 1.0

    ood1_gt = ood_suite["ood_multipulse_drug_hypoxia"]
    ood2_gt = ood_suite["ood_wedge_regeneration"]
    T_steps = len(ood1_gt["c_ext"])
    t_axis = (np.arange(1, T_steps + 1, dtype=np.float64) * cfg.dt).tolist()
    t_axis_with_0 = (np.arange(0, T_steps + 1, dtype=np.float64) * cfg.dt).tolist()

    return {
        "n_params": n_params_val,
        "seeds": list(seeds_to_run),
        "regimes": regimes_out,
        "relative_ood_error_reduction": rel_err_red,
        "gauge_collapse_ratio": gauge_collapse_ratio,
        "_plot_data": {
            "t_axis": t_axis,
            "t_axis_with_0": t_axis_with_0,
            "ood_multipulse_c_ext": list(ood1_gt["c_ext"]),
            "ood_multipulse_p_ext": list(ood1_gt["p_ext"]),
            "ood_multipulse_gt_M_alive": ood1_gt["targets"]["M_alive"][1:].cpu().numpy().tolist(),
            "ood_wedge_gt_fill": list(ood2_gt["fill_trajectory"]),
            "ood_wedge_gt_sector_occ": ood2_gt["targets"]["sector_occupancy"][1:].cpu().numpy().tolist(),
            "regimes": plot_regimes,
        },
    }


def _strip_plot_data(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_plot_data(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_plot_data(v) for v in obj]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment E2: P_min Identifiability & Gauge Collapse")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke configuration (1 seed, 14 iters)")
    args = parser.parse_args()

    res = run_e2_pmin_identifiability(quick=args.quick)
    clean_res = _strip_plot_data(res)
    print(json.dumps(clean_res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
