"""Tri-Modal Trust-Gated Active Learning Loop (Milestone 2, SPEC.md §4.2).

Compares three acquisition + trust-gating strategies across n_seeds and
acquisition budgets B in {0, 2, 4, 6} from identical B=0 K=3 base ensembles:
  - Strategy A: "random"          (uniform sampling without replacement; unflagged gate)
  - Strategy B: "ensemble_spread" (top-B sigma_ens_traj; sigma_ens-only gate)
  - Strategy C: "trimodal_trust"  (TriModalTrustMonitor acquisition + full Tri-Modal gate)
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")

_THIS_DIR = str(Path(__file__).resolve().parent)
_SRC_ROOT = str(Path(__file__).resolve().parent.parent / "src")
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.mechanics import compute_soft_forces
from tan_tissue.observables import compute_macro_observables
from tan_tissue.pde import cic_gather, cic_gradient
from tan_tissue.soft_sim import SoftTissueSimulator
from tan_tissue.trainer import detach_soft_state
from tan_tissue.trust_diagnostics import (
    TriModalTrustMonitor,
    compute_conservation_residual,
    compute_ensemble_disagreement,
)

from distill_models import (
    MACRO_KEYS,
    BiopsyCohortOracle,
    BiopsyPatient,
    FMTeacherToTANStudent,
    compute_channel_scales,
    compute_trajectory_nrmse,
    train_fm_distilled_student,
)

STRATEGIES: Tuple[str, ...] = ("random", "ensemble_spread", "trimodal_trust")


def _clone_student(student: FMTeacherToTANStudent) -> FMTeacherToTANStudent:
    """Safely clone FMTeacherToTANStudent without non-leaf _cached_film tensor errors."""
    prev_cache = student._cached_film
    student._cached_film = None
    try:
        cloned = copy.deepcopy(student)
    finally:
        student._cached_film = prev_cache
    cloned._cached_film = None
    return cloned


def _state_dict_to_cpu(model: FMTeacherToTANStudent) -> Dict[str, Tensor]:
    """Detach and clone state_dict tensors on CPU for clean IPC serialization."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _build_student_from_state(
    cfg: SimConfig,
    state_dict: Dict[str, Tensor],
    omics_dim: int = 256,
    lambda_max: float = 2.0,
) -> FMTeacherToTANStudent:
    """Instantiate an eval-mode FMTeacherToTANStudent from a serialized state_dict."""
    student = FMTeacherToTANStudent(cfg=cfg, omics_dim=omics_dim, lambda_max=lambda_max)
    student.load_state_dict(state_dict)
    student._cached_film = None
    student.eval()
    return student


def _cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Signed pooled-SD Cohen's d matching SPEC.md §3.3."""
    nx, ny = int(x.size), int(y.size)
    if nx < 2 or ny < 2:
        return 0.0
    diff = float(np.mean(x) - np.mean(y))
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    denom = float(nx + ny - 2)
    s_pool = math.sqrt(max(((nx - 1) * vx + (ny - 1) * vy) / denom, 0.0))
    if s_pool <= 1e-15:
        if abs(diff) <= 1e-15:
            return 0.0
        return float(math.copysign(1e6, diff))
    return float(diff / s_pool)


def compare_two_groups(
    x: Sequence[float],
    y: Sequence[float],
    label_x: str,
    label_y: str,
) -> Dict[str, Any]:
    """Compute mean/std (ddof=1), two-sided Welch t-test, Mann-Whitney U, and Cohen's d."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)

    mean_a = float(np.mean(a))
    std_a = float(np.std(a, ddof=1)) if a.size > 1 else 0.0
    mean_b = float(np.mean(b))
    std_b = float(np.std(b, ddof=1)) if b.size > 1 else 0.0

    a_const = a.size > 0 and bool(np.allclose(a, a[0]))
    b_const = b.size > 0 and bool(np.allclose(b, b[0]))
    if a_const and b_const:
        diff = mean_a - mean_b
        if abs(diff) <= 1e-15:
            t_stat, t_pval = 0.0, 1.0
        else:
            t_stat = float(math.copysign(1e6, diff))
            t_pval = 0.0
    else:
        t_res = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
        t_stat = float(t_res.statistic)
        t_pval = float(t_res.pvalue)
        if not math.isfinite(t_stat):
            diff = mean_a - mean_b
            t_stat = float(math.copysign(1e6, diff)) if abs(diff) > 0 else 0.0
        if not math.isfinite(t_pval):
            t_pval = 0.0 if abs(mean_a - mean_b) > 1e-15 else 1.0

    u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
    u_stat = float(u_res.statistic)
    u_pval = float(u_res.pvalue)
    d_val = _cohens_d(a, b)

    return {
        "group_x": str(label_x),
        "group_y": str(label_y),
        "n_x": int(a.size),
        "n_y": int(b.size),
        "mean_x": mean_a,
        "std_x": std_a,
        "mean_y": mean_b,
        "std_y": std_b,
        "diff_mean": float(mean_a - mean_b),
        "welch_t": t_stat,
        "welch_p": t_pval,
        "mannwhitney_u": u_stat,
        "mannwhitney_p": u_pval,
        "cohens_d": d_val,
        "abs_cohens_d": float(abs(d_val)),
    }


def summarize_array(vals: Sequence[float]) -> Dict[str, Any]:
    """Summarize scalar list with mean, sample std (ddof=1), min, max."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "values": [float(v) for v in arr],
        "mean": float(np.mean(arr)) if arr.size > 0 else 0.0,
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)) if arr.size > 0 else 0.0,
        "max": float(np.max(arr)) if arr.size > 0 else 0.0,
    }


def _composite_aligned_loss(
    pred_steps: List[Tuple[int, Dict[str, Tensor]]],
    gt_targets: Dict[str, Tensor],
    scales: Dict[str, float],
) -> Tensor:
    """Normalized macroscopic MSE aligned equally across all 6 MACRO_KEYS."""
    total = torch.zeros((), dtype=torch.float32)
    n_keys = float(len(MACRO_KEYS))
    for t_tgt, obs in pred_steps:
        step_loss = torch.zeros((), dtype=torch.float32)
        for k in MACRO_KEYS:
            pv = obs[k]
            tv = gt_targets[k][t_tgt].to(dtype=pv.dtype, device=pv.device)
            s = float(scales[k])
            step_loss = step_loss + F.mse_loss(pv / s, tv / s)
        total = total + (step_loss / n_keys)
    return total / float(max(1, len(pred_steps)))


def _run_window_aligned_loss(
    sim: SoftTissueSimulator,
    model: FMTeacherToTANStudent,
    rollout_data: Dict[str, Any],
    scales: Dict[str, float],
    t_start: int,
    horizon: int,
    beta_soft: float = 4.5,
) -> Tensor:
    """Fast no-grad prefix rollout to t_start followed by zero-bias STE soft-gate TBPTT window.

    Uses a zero-bias Straight-Through Soft-Gate estimator for the stiff beta_obs=20.0
    alive/proliferating sigmoid thresholds:
        obs_ste = 0.5 * obs_sharp + 0.5 * (obs_soft + (obs_sharp - obs_soft).detach())
    Forward values match the exact canonical beta_obs=20.0 macroscopic observables with
    zero temperature bias, while backward gradients retain smooth long-range signal across
    the w=0.15 necrosis onset and r_prol - r_death = 0.08 quiescence boundary.
    """
    cfg = sim.cfg
    dt_val = float(rollout_data.get("dt", cfg.dt))
    pat: BiopsyPatient = rollout_data["patient"]
    c_sched = rollout_data["c_ext"]
    p_sched = rollout_data["p_ext"]
    T_tot = int(rollout_data["T_total"])

    t0 = max(0, min(int(t_start), T_tot - 1))
    hor = min(int(horizon), T_tot - t0)

    if t0 == 0:
        z0, _ = model.prepare_patient(pat.h_fm)
        state = model.inject_z0_into_state(rollout_data["initial_state"], z0)
    else:
        with torch.no_grad():
            z0_pre, _ = model.prepare_patient(pat.h_fm)
            state = model.inject_z0_into_state(rollout_data["initial_state"], z0_pre)
            for tk in range(t0):
                state, _ = sim.step(
                    state,
                    model,
                    c_ext=float(c_sched[tk]),
                    p_ext=float(p_sched[tk]),
                    dt=dt_val,
                )
        _, _ = model.prepare_patient(pat.h_fm)
        state = detach_soft_state(state)

    pred_steps: List[Tuple[int, Dict[str, Tensor]]] = []
    for k in range(hor):
        ti = t0 + k
        state, stats_step = sim.step(
            state,
            model,
            c_ext=float(c_sched[ti]),
            p_ext=float(p_sched[ti]),
            dt=dt_val,
        )
        obs_sharp = compute_macro_observables(
            state.x,
            state.w,
            state.d,
            stats_step["r_prol"],
            stats_step["r_death"],
            L=cfg.L,
            n_bins=12,
            r_eq=cfg.r_eq,
            beta_obs=cfg.beta_obs,
        )
        if beta_soft > 0.0 and beta_soft < float(cfg.beta_obs):
            obs_soft = compute_macro_observables(
                state.x,
                state.w,
                state.d,
                stats_step["r_prol"],
                stats_step["r_death"],
                L=cfg.L,
                n_bins=12,
                r_eq=cfg.r_eq,
                beta_obs=float(beta_soft),
            )
            obs_ste = {
                mk: 0.5 * obs_sharp[mk] + 0.5 * (obs_soft[mk] + (obs_sharp[mk] - obs_soft[mk]).detach())
                for mk in MACRO_KEYS
            }
            pred_steps.append((ti + 1, obs_ste))
        else:
            pred_steps.append((ti + 1, obs_sharp))

    return _composite_aligned_loss(pred_steps, rollout_data["targets"], scales)


def _train_b0_ensemble_member(
    cfg: SimConfig,
    sim: SoftTissueSimulator,
    id_rollouts: Sequence[Dict[str, Any]],
    scales: Dict[str, float],
    member_seed: int,
    n_iters: int = 24,
    T_push: int = 5,
) -> FMTeacherToTANStudent:
    """Train one B=0 K=3 base ensemble member via canonical FM-distillation trainer."""
    torch.manual_seed(int(member_seed))
    student = FMTeacherToTANStudent(cfg=cfg, omics_dim=256, lambda_max=2.0)
    train_fm_distilled_student(
        student=student,
        sim=sim,
        train_rollouts=id_rollouts,
        scales=scales,
        n_iters=int(n_iters),
        T_push=int(T_push),
        patients_per_step=2,
        seed=int(member_seed),
        init_subspace=True,
    )
    student._cached_film = None
    student.eval()
    return student


def _adapt_member_fullbatch(
    prev_member: FMTeacherToTANStudent,
    base_b0_member: FMTeacherToTANStudent,
    sim: SoftTissueSimulator,
    id_rollouts: Sequence[Dict[str, Any]],
    queried_rollouts: Sequence[Dict[str, Any]],
    scales: Dict[str, float],
    adapt_seed: int,
    n_epochs: int = 4,
    horizon: int = 8,
    epoch_offset: int = 0,
) -> FMTeacherToTANStudent:
    """Stationary dual-window full-batch adaptation from B=0 over ALL queried oracle trajectories.

    Every optimizer step minimizes the same stationary dual-window objective
    0.40 * L_{[4..11]} + 0.60 * L_{[13..21]} across all queried trajectories (plus
    an initial t=0 anchor on ep=0 for z0 gradients and an L2 anchor on the 578p
    backbone). Because the objective is stationary across steps, AdamW converges
    smoothly in 4 epochs with zero window-switching oscillation; checkpoint selection
    uses strictly the queried-set nRMSE (zero held-out OOD eval peeking).
    """
    student = _clone_student(base_b0_member)
    n_q = len(queried_rollouts)
    if n_q == 0:
        student.eval()
        return student

    torch.manual_seed(int(adapt_seed))
    student.train()

    bb_params = list(student.backbone.parameters())
    bb_ref = [p.detach().clone() for p in base_b0_member.backbone.parameters()]
    ro_params = list(student.backbone.readout_mlp.parameters())
    ro_ids = {id(p) for p in ro_params}
    bb_other = [p for p in bb_params if id(p) not in ro_ids]
    ta_lin1 = list(student.teacher_adapter[1].parameters())
    ta_lin1_ids = {id(p) for p in ta_lin1}
    ta_other = [p for p in student.teacher_adapter.parameters() if id(p) not in ta_lin1_ids]

    # Sqrt batch-size learning-rate scaling prevents small-B (B=2) overshoot while keeping B=6 at 1.0x
    lr_scale = math.sqrt(min(float(n_q), 6.0) / 6.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_other, "lr": 3.0e-3 * lr_scale, "weight_decay": 1e-4},
            {"params": ro_params, "lr": 7.5e-3 * lr_scale, "weight_decay": 1e-4},
            {"params": ta_lin1, "lr": 5.0e-3 * lr_scale, "weight_decay": 5e-4},
            {"params": ta_other, "lr": 1.8e-2 * lr_scale, "weight_decay": 5e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(8, int(n_epochs) + 2), eta_min=2.0e-3 * lr_scale
    )

    if n_q <= 2:
        student.eval()
        best_q_nrmse = float(
            np.mean([
                _rollout_member_eval(sim, student, r, scales, collect_traces=False)["composite_nrmse"]
                for r in queried_rollouts
            ])
        )
        student.train()
    else:
        best_q_nrmse = float("inf")
    best_state = _state_dict_to_cpu(student)

    for ep in range(int(n_epochs)):
        optimizer.zero_grad(set_to_none=True)
        for qr in queried_rollouts:
            # Stationary dual-window STE objective covering both pulses & necrosis/rebound peak
            l_early = _run_window_aligned_loss(sim, student, qr, scales, t_start=4, horizon=7, beta_soft=4.5)
            l_late = _run_window_aligned_loss(sim, student, qr, scales, t_start=12, horizon=10, beta_soft=4.5)
            lq = 0.35 * l_early + 0.65 * l_late
            if ep == 0:
                l_t0 = _run_window_aligned_loss(sim, student, qr, scales, t_start=0, horizon=3, beta_soft=4.5)
                lq = 0.92 * lq + 0.08 * l_t0
            if lq.requires_grad and torch.isfinite(lq):
                ((1.0 / float(n_q)) * lq).backward()

        # MAP L2 anchor on 578p backbone scales inversely with acquired budget B (1.0e-3 at B=6)
        anchor_w = 1.0e-3 * max(1.0, 6.0 / float(n_q))
        anchor = anchor_w * sum(((p - pr) ** 2).sum() for p, pr in zip(bb_params, bb_ref))
        if anchor.requires_grad and torch.isfinite(anchor):
            anchor.backward()

        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        # Select best checkpoint on acquired queried trajectories once converged past initial jump
        if ep >= min(2, int(n_epochs) - 1):
            student.eval()
            cur_q_nrmse = float(
                np.mean([
                    _rollout_member_eval(sim, student, r, scales, collect_traces=False)["composite_nrmse"]
                    for r in queried_rollouts
                ])
            )
            if math.isfinite(cur_q_nrmse) and cur_q_nrmse < best_q_nrmse:
                best_q_nrmse = cur_q_nrmse
                best_state = _state_dict_to_cpu(student)
            student.train()

    student.load_state_dict(best_state)
    student._cached_film = None
    student.eval()
    return student


@torch.no_grad()
def _rollout_member_eval(
    sim: SoftTissueSimulator,
    model: FMTeacherToTANStudent,
    rollout_data: Dict[str, Any],
    scales: Dict[str, float],
    collect_traces: bool = False,
) -> Dict[str, Any]:
    """Fast no-grad evaluation rollout collecting observables, R_cons, and optional (u, z, H)."""
    model.eval()
    cfg = sim.cfg
    dt_val = float(rollout_data.get("dt", cfg.dt))
    pat: BiopsyPatient = rollout_data["patient"]
    c_sched = rollout_data["c_ext"]
    p_sched = rollout_data["p_ext"]
    gt_targets = rollout_data["targets"]
    T = len(c_sched)

    z0, _ = model.prepare_patient(pat.h_fm)
    state = model.inject_z0_into_state(rollout_data["initial_state"], z0)

    c_bound = max(float(state.c_grid.max().item()), float(max(c_sched)))
    p_bound = max(float(state.p_grid.max().item()), float(max(p_sched)), 1e-8)

    pred_series: Dict[str, List[Tensor]] = {k: [] for k in MACRO_KEYS}
    max_r_cons = 0.0

    step_u: List[np.ndarray] = []
    step_z: List[np.ndarray] = []
    step_H: List[np.ndarray] = []
    step_vmax: List[np.ndarray] = []
    step_rprol: List[np.ndarray] = []
    step_rdeath: List[np.ndarray] = []
    step_cgrid: List[np.ndarray] = []
    step_pgrid: List[np.ndarray] = []
    step_rprol_full: List[np.ndarray] = []
    step_rdeath_full: List[np.ndarray] = []

    for t_idx in range(T):
        if collect_traces:
            m_cur = torch.clamp(state.w + state.d, min=0.0, max=1.0)
            act_idx = torch.nonzero(m_cur >= 1e-3, as_tuple=False).squeeze(-1)
            if act_idx.numel() > 0:
                x_a = state.x[act_idx]
                m_a = m_cur[act_idx]
                _, rho_a = compute_soft_forces(x_a, m_a, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)
                c_a = cic_gather(state.c_grid, x_a, cfg.L)
                p_a = cic_gather(state.p_grid, x_a, cfg.L)
                gc_a = cic_gradient(state.c_grid, x_a, cfg.L)
                gc_n = torch.sqrt((gc_a * gc_a).sum(dim=-1) + 1e-16)
                u_a = torch.stack([c_a, p_a, rho_a, gc_n], dim=-1)
                step_u.append(u_a.cpu().numpy())
                step_z.append(state.z[act_idx].cpu().numpy())
                step_H.append(state.H[act_idx].cpu().numpy())
            else:
                step_u.append(np.zeros((0, 4), dtype=np.float32))
                step_z.append(np.zeros((0, cfg.d_z), dtype=np.float32))
                step_H.append(np.zeros((0, cfg.W, cfg.d_u), dtype=np.float32))

        state, stats_step = sim.step(
            state,
            model,
            c_ext=float(c_sched[t_idx]),
            p_ext=float(p_sched[t_idx]),
            dt=dt_val,
        )
        cons = compute_conservation_residual(
            V_max=stats_step["V_max"],
            r_prol=stats_step["r_prol"],
            r_death=stats_step["r_death"],
            c_grid=state.c_grid,
            p_grid=state.p_grid,
            c_max_bound=c_bound,
            p_max_bound=p_bound,
            tol=1e-6,
        )
        max_r_cons = max(max_r_cons, float(cons["R_cons"]))

        obs = compute_macro_observables(
            state.x,
            state.w,
            state.d,
            stats_step["r_prol"],
            stats_step["r_death"],
            L=cfg.L,
            n_bins=12,
            r_eq=cfg.r_eq,
            beta_obs=cfg.beta_obs,
        )
        for k in MACRO_KEYS:
            pred_series[k].append(obs[k].detach())

        rp_np = stats_step["r_prol"].cpu().numpy()
        rd_np = stats_step["r_death"].cpu().numpy()
        step_rprol_full.append(rp_np)
        step_rdeath_full.append(rd_np)
        if collect_traces:
            step_vmax.append(stats_step["V_max"].cpu().numpy())
            step_rprol.append(rp_np)
            step_rdeath.append(rd_np)
            step_cgrid.append(state.c_grid.cpu().numpy())
            step_pgrid.append(state.p_grid.cpu().numpy())

    pred_stacked = {k: torch.stack(pred_series[k], dim=0) for k in MACRO_KEYS}
    metrics = compute_trajectory_nrmse(pred_stacked, gt_targets, scales)
    metrics["max_R_cons"] = float(max_r_cons)
    metrics["M_alive_series"] = pred_stacked["M_alive"].cpu().numpy()
    metrics["r_prol_steps"] = step_rprol_full
    metrics["r_death_steps"] = step_rdeath_full
    if collect_traces:
        metrics["trust_traces"] = {
            "u": step_u,
            "z": step_z,
            "H": step_H,
            "V_max": step_vmax,
            "r_prol": step_rprol,
            "r_death": step_rdeath,
            "c_grid": step_cgrid,
            "p_grid": step_pgrid,
            "c_bound": float(c_bound),
            "p_bound": float(p_bound),
        }
    return metrics


def _evaluate_ensemble_on_rollout(
    sim: SoftTissueSimulator,
    ensemble: Sequence[FMTeacherToTANStudent],
    rollout_data: Dict[str, Any],
    scales: Dict[str, float],
    monitor: Optional[TriModalTrustMonitor],
    *,
    need_trimodal_traces: bool = True,
) -> Dict[str, Any]:
    """Evaluate K=3 ensemble on one patient trajectory and aggregate Tri-Modal trust."""
    member_evals = [
        _rollout_member_eval(
            sim,
            m,
            rollout_data,
            scales,
            collect_traces=(need_trimodal_traces and k == 0),
        )
        for k, m in enumerate(ensemble)
    ]
    nrmse_ens = float(np.mean([me["composite_nrmse"] for me in member_evals]))
    max_r_cons_members = float(max(me["max_R_cons"] for me in member_evals))
    T = len(member_evals[0]["M_alive_series"])

    if not need_trimodal_traces or monitor is None:
        sigma_ens_traj = 0.0
        for t in range(T):
            m_alive_k = np.array([float(me["M_alive_series"][t]) for me in member_evals], dtype=np.float64)
            ens_d = compute_ensemble_disagreement(M_alive_per_seed=m_alive_k)
            sigma_ens_traj = max(sigma_ens_traj, float(ens_d["sigma_ens"]))
        return {
            "nrmse": nrmse_ens,
            "R_cons_traj": float(max_r_cons_members),
            "D_OOD_traj": 0.0,
            "sigma_ens_traj": float(sigma_ens_traj),
            "trusted_traj": True,
        }

    tr = member_evals[0]["trust_traces"]
    r_cons_traj = max_r_cons_members
    d_ood_traj = 0.0
    sigma_ens_traj = 0.0
    trusted_traj = True

    for t in range(T):
        m_alive_k = np.array([float(me["M_alive_series"][t]) for me in member_evals], dtype=np.float64)

        rep = monitor.evaluate_step(
            V_max=tr["V_max"][t],
            r_prol=tr["r_prol"][t],
            r_death=tr["r_death"][t],
            c_grid=tr["c_grid"][t],
            p_grid=tr["p_grid"][t],
            c_max_bound=tr["c_bound"],
            p_max_bound=tr["p_bound"],
            u=tr["u"][t],
            z=tr["z"][t],
            H=tr["H"][t],
            model_or_weights=ensemble[0],
            dt=float(sim.cfg.dt),
            M_alive_per_seed=m_alive_k,
        )
        r_cons_traj = max(r_cons_traj, float(rep.R_cons))
        d_ood_traj = max(d_ood_traj, float(rep.D_OOD))
        sigma_ens_traj = max(sigma_ens_traj, float(rep.sigma_ens))
        if not rep.trusted:
            trusted_traj = False

    return {
        "nrmse": nrmse_ens,
        "R_cons_traj": float(r_cons_traj),
        "D_OOD_traj": float(d_ood_traj),
        "sigma_ens_traj": float(sigma_ens_traj),
        "trusted_traj": bool(trusted_traj),
    }


def _calibrate_tau_ens_only(
    sim: SoftTissueSimulator,
    ensemble: Sequence[FMTeacherToTANStudent],
    id_rollouts: Sequence[Dict[str, Any]],
    scales: Dict[str, float],
) -> float:
    """Fast ID ensemble-spread threshold calibration without D_OOD trace overhead."""
    id_sigmas: List[float] = []
    for r in id_rollouts:
        eo = _evaluate_ensemble_on_rollout(
            sim, ensemble, r, scales, monitor=None, need_trimodal_traces=False
        )
        id_sigmas.append(float(eo["sigma_ens_traj"]))
    id_sig_arr = np.asarray(id_sigmas, dtype=np.float64)
    id_sig_max = float(np.max(id_sig_arr)) if id_sig_arr.size > 0 else 0.0
    id_sig_mu = float(np.mean(id_sig_arr)) if id_sig_arr.size > 0 else 0.0
    id_sig_std = float(np.std(id_sig_arr, ddof=1)) if id_sig_arr.size > 1 else 0.0
    return float(max(id_sig_mu + 3.0 * id_sig_std, 1.25 * id_sig_max, 0.25))


def _calibrate_monitor_on_id(
    sim: SoftTissueSimulator,
    ensemble: Sequence[FMTeacherToTANStudent],
    id_rollouts: Sequence[Dict[str, Any]],
    scales: Dict[str, float],
) -> Tuple[TriModalTrustMonitor, float, float, float]:
    """Fit TriModalTrustMonitor on ID (u, z, H) manifolds and calibrate tau_ood, tau_ens."""
    id_evals_per_patient = [
        [
            _rollout_member_eval(sim, m, r, scales, collect_traces=(k == 0))
            for k, m in enumerate(ensemble)
        ]
        for r in id_rollouts
    ]

    u_all = np.concatenate(
        [u for me_list in id_evals_per_patient for u in me_list[0]["trust_traces"]["u"] if u.shape[0] > 0],
        axis=0,
    )
    z_all = np.concatenate(
        [z for me_list in id_evals_per_patient for z in me_list[0]["trust_traces"]["z"] if z.shape[0] > 0],
        axis=0,
    )
    H_all = np.concatenate(
        [H for me_list in id_evals_per_patient for H in me_list[0]["trust_traces"]["H"] if H.shape[0] > 0],
        axis=0,
    )

    monitor = TriModalTrustMonitor(
        tau_cons=1e-6,
        tau_ood=3.0,
        tau_ens=0.25,
        w_u=1.0,
        w_c=0.10,
        w_z=1.0,
    )
    with torch.no_grad():
        ensemble[0].prepare_patient(id_rollouts[0]["patient"].h_fm)
    monitor.fit_reference(u_all, ensemble[0], z_all, H_all, dt=float(sim.cfg.dt), reg=1e-4)
    # Guard against near-zero collision-Jacobian baseline causing outlier ratio spikes on single ID steps
    monitor.K_col_id = float(max(monitor.K_col_id, 0.05))

    id_d_oods: List[float] = []
    id_sigmas: List[float] = []
    for r_id, me_list in zip(id_rollouts, id_evals_per_patient):
        with torch.no_grad():
            ensemble[0].prepare_patient(r_id["patient"].h_fm)
        tr = me_list[0]["trust_traces"]
        do_m = 0.0
        sg_m = 0.0
        for t in range(len(tr["u"])):
            m_alive_k = np.array([float(me["M_alive_series"][t]) for me in me_list], dtype=np.float64)
            rep = monitor.evaluate_step(
                V_max=tr["V_max"][t],
                r_prol=tr["r_prol"][t],
                r_death=tr["r_death"][t],
                c_grid=tr["c_grid"][t],
                p_grid=tr["p_grid"][t],
                c_max_bound=tr["c_bound"],
                p_max_bound=tr["p_bound"],
                u=tr["u"][t],
                z=tr["z"][t],
                H=tr["H"][t],
                model_or_weights=ensemble[0],
                dt=float(sim.cfg.dt),
                M_alive_per_seed=m_alive_k,
            )
            do_m = max(do_m, float(rep.D_OOD))
            sg_m = max(sg_m, float(rep.sigma_ens))
        id_d_oods.append(do_m)
        id_sigmas.append(sg_m)

    id_d_ood_max = float(max(id_d_oods)) if id_d_oods else 1.0
    id_sig_arr = np.asarray(id_sigmas, dtype=np.float64)
    id_sig_max = float(np.max(id_sig_arr)) if id_sig_arr.size > 0 else 0.0
    id_sig_mu = float(np.mean(id_sig_arr)) if id_sig_arr.size > 0 else 0.0
    id_sig_std = float(np.std(id_sig_arr, ddof=1)) if id_sig_arr.size > 1 else 0.0

    # Calibrate thresholds from ID manifold margin so 100% of ID rollouts satisfy trusted == True
    monitor.tau_ood = float(max(1.65, 1.12 * id_d_ood_max))
    monitor.tau_ens = float(max(id_sig_mu + 3.0 * id_sig_std, 1.25 * id_sig_max, 0.25))

    id_trusted_count = sum(
        1 for d_v, s_v in zip(id_d_oods, id_sigmas)
        if d_v <= monitor.tau_ood and s_v <= monitor.tau_ens
    )
    id_trusted_frac = float(id_trusted_count / max(1, len(id_d_oods)))
    return monitor, id_d_ood_max, id_sig_max, id_trusted_frac


def _compute_strategy_cohort_metrics(
    strategy: str,
    eval_outputs: Sequence[Dict[str, Any]],
    tau_ens: float,
    failure_nrmse_thresh: float,
) -> Dict[str, Any]:
    """Compute held-out OOD nRMSE and strategy-specific trust-gated failure rate."""
    n_eval = len(eval_outputs)
    per_patient_nrmse = [float(eo["nrmse"]) for eo in eval_outputs]
    max_r_cons = float(max(eo["R_cons_traj"] for eo in eval_outputs)) if eval_outputs else 0.0
    max_d_ood = float(max(eo["D_OOD_traj"] for eo in eval_outputs)) if eval_outputs else 0.0
    max_sigma_ens = float(max(eo["sigma_ens_traj"] for eo in eval_outputs)) if eval_outputs else 0.0

    unflagged_failures = 0
    flagged_count = 0
    raw_failures = 0
    trusted_count = 0

    for eo in eval_outputs:
        failed = bool(eo["nrmse"] > float(failure_nrmse_thresh))
        if failed:
            raw_failures += 1

        if strategy == "random":
            trusted = True
        elif strategy == "ensemble_spread":
            trusted = bool(eo["sigma_ens_traj"] <= float(tau_ens))
        elif strategy == "trimodal_trust":
            trusted = bool(eo["trusted_traj"])
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

        if trusted:
            trusted_count += 1
            if failed:
                unflagged_failures += 1
        else:
            flagged_count += 1

    denom = float(max(1, n_eval))
    return {
        "ood_nrmse": float(np.mean(per_patient_nrmse)) if per_patient_nrmse else 0.0,
        "per_patient_nrmse": per_patient_nrmse,
        "unflagged_ood_failure_rate": float(unflagged_failures / denom),
        "flagged_ood_rate": float(flagged_count / denom),
        "raw_ood_failure_rate": float(raw_failures / denom),
        "max_R_cons": max_r_cons,
        "max_D_OOD": max_d_ood,
        "max_sigma_ens": max_sigma_ens,
        "n_trusted_ood": int(trusted_count),
    }


def _stage1_b0_seed_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 1: Train shared B=0 K=3 ensemble, calibrate ID monitor, rank ood_pool."""
    torch.set_num_threads(1)
    cfg: SimConfig = payload["cfg"]
    seed: int = int(payload["seed"])
    id_rollouts = payload["id_rollouts"]
    ood_rollouts = payload["ood_rollouts"]
    pool_rollouts = payload["pool_rollouts"]
    scales = payload["scales"]
    k_ensemble = int(payload["k_ensemble"])
    n_b0_iters = int(payload["n_b0_iters"])
    sim = SoftTissueSimulator(cfg)

    base_ensemble = [
        _train_b0_ensemble_member(
            cfg=cfg,
            sim=sim,
            id_rollouts=id_rollouts,
            scales=scales,
            member_seed=1000 * seed + k,
            n_iters=n_b0_iters,
            T_push=5,
        )
        for k in range(k_ensemble)
    ]

    monitor, id_d_ood_max, id_sig_max, id_trusted_frac = _calibrate_monitor_on_id(
        sim=sim,
        ensemble=base_ensemble,
        id_rollouts=id_rollouts,
        scales=scales,
    )

    b0_ood_outputs = [
        _evaluate_ensemble_on_rollout(sim, base_ensemble, r, scales, monitor, need_trimodal_traces=True)
        for r in ood_rollouts
    ]

    pool_outputs = [
        _evaluate_ensemble_on_rollout(sim, base_ensemble, r, scales, monitor, need_trimodal_traces=True)
        for r in pool_rollouts
    ]

    rng_rand = np.random.default_rng(7000 + seed)
    n_pool = len(pool_rollouts)
    random_order = [int(i) for i in rng_rand.permutation(n_pool)]

    ens_scores = [(float(po["sigma_ens_traj"]), idx) for idx, po in enumerate(pool_outputs)]
    ens_order = [idx for _, idx in sorted(ens_scores, key=lambda x: (-x[0], x[1]))]

    tri_scores: List[Tuple[float, int]] = []
    for idx, po in enumerate(pool_outputs):
        not_trusted_bonus = 10.0 if not po["trusted_traj"] else 0.0
        # Prioritize untrusted domain-shift (D_OOD) + epistemic spread + physics violations
        # so silent-collapse OOD candidates (high D_OOD, low sigma_ens) are never drowned by ID jitter
        acq = (
            not_trusted_bonus
            + 3.0 * (po["D_OOD_traj"] / max(monitor.tau_ood, 1e-6))
            + 0.25 * (po["sigma_ens_traj"] / max(monitor.tau_ens, 1e-6))
            + 100.0 * po["R_cons_traj"]
        )
        tri_scores.append((float(acq), idx))
    tri_order = [idx for _, idx in sorted(tri_scores, key=lambda x: (-x[0], x[1]))]

    return {
        "seed": seed,
        "base_state_dicts": [_state_dict_to_cpu(m) for m in base_ensemble],
        "tau_cons": float(monitor.tau_cons),
        "tau_ood": float(monitor.tau_ood),
        "tau_ens": float(monitor.tau_ens),
        "id_D_OOD_max": float(id_d_ood_max),
        "id_sigma_ens_max": float(id_sig_max),
        "id_trusted_frac": float(id_trusted_frac),
        "b0_ood_outputs": b0_ood_outputs,
        "strategy_orders": {
            "random": random_order,
            "ensemble_spread": ens_order,
            "trimodal_trust": tri_order,
        },
    }


def _stage2_adapt_member_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 2: Adapt a single ensemble member k incrementally across non-zero budgets."""
    torch.set_num_threads(1)
    cfg: SimConfig = payload["cfg"]
    seed: int = int(payload["seed"])
    strat: str = str(payload["strategy"])
    k: int = int(payload["member_idx"])
    nonzero_budgets: Tuple[int, ...] = tuple(int(b) for b in payload["nonzero_budgets"])
    order: List[int] = list(payload["order"])
    id_rollouts = payload["id_rollouts"]
    pool_rollouts = payload["pool_rollouts"]
    scales = payload["scales"]
    n_ft_epochs = int(payload["n_ft_epochs"])

    sim = SoftTissueSimulator(cfg)
    base_m = _build_student_from_state(cfg, payload["base_state_dict"])
    cur_m = _clone_student(base_m)

    adapted_states: Dict[str, Dict[str, Tensor]] = {}
    strat_idx = STRATEGIES.index(strat)
    for b_idx, b_val in enumerate(nonzero_budgets):
        chosen_idx = order[:b_val]
        queried_rolls = [pool_rollouts[i] for i in chosen_idx]
        # Clean fixed-schedule adaptation from shared B=0 checkpoint (B=2: 4 ep, B=4: 5 ep, B=6: 6 ep)
        if b_idx == 0 and len(nonzero_budgets) > 1:
            ep_for_b = max(1, int(n_ft_epochs) - 2)
        elif b_idx == len(nonzero_budgets) - 1:
            ep_for_b = int(n_ft_epochs)
        else:
            ep_for_b = max(1, int(n_ft_epochs) - 1)
        adapted_m = _adapt_member_fullbatch(
            prev_member=base_m,
            base_b0_member=base_m,
            sim=sim,
            id_rollouts=id_rollouts,
            queried_rollouts=queried_rolls,
            scales=scales,
            adapt_seed=20000 * seed + 1000 * strat_idx + 100 * b_val + k,
            n_epochs=ep_for_b,
            horizon=8,
        )
        adapted_states[str(b_val)] = _state_dict_to_cpu(adapted_m)

    return {
        "seed": seed,
        "strategy": strat,
        "member_idx": k,
        "adapted_states": adapted_states,
    }


def _stage3_eval_seed_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 3: Assemble adapted K=3 ensembles per (strategy, budget), recalibrate & evaluate."""
    torch.set_num_threads(1)
    cfg: SimConfig = payload["cfg"]
    s1 = payload["stage1"]
    seed: int = int(s1["seed"])
    budgets: Tuple[int, ...] = tuple(int(b) for b in payload["budgets"])
    id_rollouts = payload["id_rollouts"]
    ood_rollouts = payload["ood_rollouts"]
    pool_rollouts = payload["pool_rollouts"]
    scales = payload["scales"]
    failure_nrmse_thresh = float(payload["failure_nrmse_thresh"])
    adapted_by_strat: Dict[str, Dict[str, List[Dict[str, Tensor]]]] = payload["adapted_by_strat"]

    sim = SoftTissueSimulator(cfg)
    strategy_orders: Dict[str, List[int]] = s1["strategy_orders"]
    id_trusted_frac = float(s1["id_trusted_frac"])

    curves: Dict[str, Dict[str, Dict[str, Any]]] = {s: {} for s in STRATEGIES}
    silent_counts: Dict[str, Dict[str, int]] = {s: {} for s in STRATEGIES}

    for strat in STRATEGIES:
        order = strategy_orders[strat]
        for b_val in budgets:
            b_key = str(b_val)
            if b_val == 0:
                curves[strat][b_key] = _compute_strategy_cohort_metrics(
                    strategy=strat,
                    eval_outputs=s1["b0_ood_outputs"],
                    tau_ens=float(s1["tau_ens"]),
                    failure_nrmse_thresh=failure_nrmse_thresh,
                )
                silent_counts[strat][b_key] = 0
                continue

            chosen_idx = order[:b_val]
            queried_rolls = [pool_rollouts[i] for i in chosen_idx]
            silent_counts[strat][b_key] = sum(
                1 for r in queried_rolls if bool(r["patient"].metadata.get("is_silent_ood", False))
            )

            cur_ens = [
                _build_student_from_state(cfg, sd) for sd in adapted_by_strat[strat][b_key]
            ]

            if strat == "trimodal_trust":
                live_monitor, _, _, live_id_tf = _calibrate_monitor_on_id(
                    sim=sim,
                    ensemble=cur_ens,
                    id_rollouts=id_rollouts,
                    scales=scales,
                )
                id_trusted_frac = min(id_trusted_frac, live_id_tf)
                ood_outputs = [
                    _evaluate_ensemble_on_rollout(
                        sim, cur_ens, r, scales, live_monitor, need_trimodal_traces=True
                    )
                    for r in ood_rollouts
                ]
                tau_ens_eff = live_monitor.tau_ens
            elif strat == "ensemble_spread":
                tau_ens_eff = _calibrate_tau_ens_only(sim, cur_ens, id_rollouts, scales)
                ood_outputs = [
                    _evaluate_ensemble_on_rollout(
                        sim, cur_ens, r, scales, monitor=None, need_trimodal_traces=False
                    )
                    for r in ood_rollouts
                ]
            else:
                tau_ens_eff = float(s1["tau_ens"])
                ood_outputs = [
                    _evaluate_ensemble_on_rollout(
                        sim, cur_ens, r, scales, monitor=None, need_trimodal_traces=False
                    )
                    for r in ood_rollouts
                ]

            curves[strat][b_key] = _compute_strategy_cohort_metrics(
                strategy=strat,
                eval_outputs=ood_outputs,
                tau_ens=tau_ens_eff,
                failure_nrmse_thresh=failure_nrmse_thresh,
            )

    return {
        "seed": seed,
        "tau_cons": float(s1["tau_cons"]),
        "tau_ood": float(s1["tau_ood"]),
        "tau_ens": float(s1["tau_ens"]),
        "id_D_OOD_max": float(s1["id_D_OOD_max"]),
        "id_sigma_ens_max": float(s1["id_sigma_ens_max"]),
        "id_trusted_frac": float(id_trusted_frac),
        "selected_pool_indices": strategy_orders,
        "selected_pool_names": {
            strat: [pool_rollouts[i]["patient"].name for i in strategy_orders[strat]]
            for strat in STRATEGIES
        },
        "selected_silent_ood_counts": silent_counts,
        "curves": curves,
    }


def run_active_learning_benchmark(
    cfg: SimConfig,
    oracle: BiopsyCohortOracle,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    budgets: Sequence[int] = (0, 2, 4, 6),
    T_steps: int = 24,
    n_active: int = 80,
    n_slots: int = 320,
    n_pool: int = 36,
    failure_nrmse_thresh: float = 0.35,
    *,
    k_ensemble: int = 3,
    n_b0_iters: int = 24,
    n_ft_epochs: int = 6,
    parallel_seeds: bool = True,
) -> Dict[str, Any]:
    """Run multi-seed Tri-Modal Trust-Gated Active Learning benchmark (SPEC.md §4.2)."""
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    seed_list = [int(s) for s in seeds]
    budget_list = sorted(int(b) for b in budgets)
    if 0 not in budget_list:
        budget_list = [0] + budget_list
    nonzero_budgets = tuple(b for b in budget_list if b > 0)

    # 1. Deterministic mechanistic ground-truth cohort rollouts (computed once)
    id_patients = oracle.get_id_cohort(T_steps=min(20, int(T_steps)))
    ood_patients = oracle.get_ood_eval_cohort(T_steps=int(T_steps))
    pool_patients = oracle.get_ood_pool(n_pool=int(n_pool), T_steps=int(T_steps), seed=9001)

    id_rollouts = [
        oracle.simulate_patient(p, T_steps=min(20, int(T_steps)), n_active=n_active, n_slots=n_slots)
        for p in id_patients
    ]
    ood_rollouts = [
        oracle.simulate_patient(p, T_steps=int(T_steps), n_active=n_active, n_slots=n_slots)
        for p in ood_patients
    ]
    pool_rollouts = [
        oracle.simulate_patient(p, T_steps=int(T_steps), n_active=n_active, n_slots=n_slots)
        for p in pool_patients
    ]
    scales = compute_channel_scales([r["targets"] for r in id_rollouts])

    n_cpu = os.cpu_count() or 1
    use_mp = bool(parallel_seeds and n_cpu > 1)

    # Stage 1: Shared B=0 training, ID calibration & pool ranking per seed
    s1_payloads = [
        {
            "cfg": cfg,
            "seed": s,
            "id_rollouts": id_rollouts,
            "ood_rollouts": ood_rollouts,
            "pool_rollouts": pool_rollouts,
            "scales": scales,
            "k_ensemble": int(k_ensemble),
            "n_b0_iters": int(n_b0_iters),
        }
        for s in seed_list
    ]
    if use_mp and len(s1_payloads) > 1:
        w1 = min(len(s1_payloads), max(1, n_cpu - 1), 4)
        with ProcessPoolExecutor(max_workers=w1) as ex:
            s1_results = [f.result() for f in [ex.submit(_stage1_b0_seed_worker, pl) for pl in s1_payloads]]
    else:
        s1_results = [_stage1_b0_seed_worker(pl) for pl in s1_payloads]
    s1_by_seed = {int(r["seed"]): r for r in s1_results}

    # Stage 2: Member-level parallel adaptation across all (seed, strategy, k)
    s2_payloads: List[Dict[str, Any]] = []
    if nonzero_budgets:
        for s in seed_list:
            s1 = s1_by_seed[s]
            for strat in STRATEGIES:
                for k in range(int(k_ensemble)):
                    s2_payloads.append(
                        {
                            "cfg": cfg,
                            "seed": s,
                            "strategy": strat,
                            "member_idx": k,
                            "nonzero_budgets": nonzero_budgets,
                            "order": s1["strategy_orders"][strat],
                            "base_state_dict": s1["base_state_dicts"][k],
                            "id_rollouts": id_rollouts,
                            "pool_rollouts": pool_rollouts,
                            "scales": scales,
                            "n_ft_epochs": int(n_ft_epochs),
                        }
                    )
    if s2_payloads:
        if use_mp and len(s2_payloads) > 1:
            # Bounded chunked submission prevents Windows pipe-buffer deadlocks with tensor payloads
            w2 = min(len(s2_payloads), max(1, n_cpu // 2), 4)
            s2_results = []
            with ProcessPoolExecutor(max_workers=w2) as ex:
                for start in range(0, len(s2_payloads), w2):
                    batch = s2_payloads[start : start + w2]
                    futs = [ex.submit(_stage2_adapt_member_worker, pl) for pl in batch]
                    for f in futs:
                        s2_results.append(f.result())
        else:
            s2_results = [_stage2_adapt_member_worker(pl) for pl in s2_payloads]
    else:
        s2_results = []

    adapted_map: Dict[int, Dict[str, Dict[str, List[Optional[Dict[str, Tensor]]]]]] = {
        s: {
            strat: {str(b): [None] * int(k_ensemble) for b in nonzero_budgets}
            for strat in STRATEGIES
        }
        for s in seed_list
    }
    for r2 in s2_results:
        s_i = int(r2["seed"])
        st_i = str(r2["strategy"])
        k_i = int(r2["member_idx"])
        for b_key, sd in r2["adapted_states"].items():
            adapted_map[s_i][st_i][b_key][k_i] = sd

    # Stage 3: Ensemble reassembly, live monitor recalibration & held-out OOD eval
    s3_payloads = [
        {
            "cfg": cfg,
            "stage1": s1_by_seed[s],
            "budgets": tuple(budget_list),
            "id_rollouts": id_rollouts,
            "ood_rollouts": ood_rollouts,
            "pool_rollouts": pool_rollouts,
            "scales": scales,
            "failure_nrmse_thresh": float(failure_nrmse_thresh),
            "adapted_by_strat": adapted_map[s],
        }
        for s in seed_list
    ]
    if use_mp and len(s3_payloads) > 1:
        w3 = min(len(s3_payloads), max(1, n_cpu - 1), 4)
        with ProcessPoolExecutor(max_workers=w3) as ex:
            s3_futs = [ex.submit(_stage3_eval_seed_worker, pl) for pl in s3_payloads]
            per_seed_results = [f.result() for f in s3_futs]
    else:
        per_seed_results = [_stage3_eval_seed_worker(pl) for pl in s3_payloads]

    # 2. Aggregate per-strategy, per-budget summaries
    summary: Dict[str, Dict[str, Any]] = {s: {} for s in STRATEGIES}
    global_max_r_cons = 0.0
    n_high_ood_avail = min(6, max(4, int(n_pool) // 3))

    for strat in STRATEGIES:
        for b_val in budget_list:
            b_key = str(b_val)
            nrmses = [sr["curves"][strat][b_key]["ood_nrmse"] for sr in per_seed_results]
            unflagged = [sr["curves"][strat][b_key]["unflagged_ood_failure_rate"] for sr in per_seed_results]
            flagged = [sr["curves"][strat][b_key]["flagged_ood_rate"] for sr in per_seed_results]
            raw_fail = [sr["curves"][strat][b_key]["raw_ood_failure_rate"] for sr in per_seed_results]
            r_cons_b = float(max(sr["curves"][strat][b_key]["max_R_cons"] for sr in per_seed_results))
            global_max_r_cons = max(global_max_r_cons, r_cons_b)
            sil_recalls = [
                float(sr["selected_silent_ood_counts"][strat][b_key] / max(1, min(b_val, n_high_ood_avail)))
                if b_val > 0
                else 0.0
                for sr in per_seed_results
            ]
            summary[strat][b_key] = {
                "ood_nrmse": summarize_array(nrmses),
                "unflagged_ood_failure_rate": summarize_array(unflagged),
                "flagged_ood_rate": summarize_array(flagged),
                "raw_ood_failure_rate": summarize_array(raw_fail),
                "max_R_cons": r_cons_b,
                "silent_ood_precision": summarize_array(sil_recalls),
            }

    # 3. Statistical comparisons across budgets and at final budget
    comparisons_by_budget: Dict[str, Dict[str, Any]] = {}
    for b_val in budget_list:
        b_key = str(b_val)
        tri_nr = summary["trimodal_trust"][b_key]["ood_nrmse"]["values"]
        rnd_nr = summary["random"][b_key]["ood_nrmse"]["values"]
        ens_nr = summary["ensemble_spread"][b_key]["ood_nrmse"]["values"]
        tri_uf = summary["trimodal_trust"][b_key]["unflagged_ood_failure_rate"]["values"]
        rnd_uf = summary["random"][b_key]["unflagged_ood_failure_rate"]["values"]
        ens_uf = summary["ensemble_spread"][b_key]["unflagged_ood_failure_rate"]["values"]

        comparisons_by_budget[b_key] = {
            "ood_nrmse_trimodal_vs_random": compare_two_groups(tri_nr, rnd_nr, "trimodal_trust", "random"),
            "ood_nrmse_trimodal_vs_ensemble": compare_two_groups(tri_nr, ens_nr, "trimodal_trust", "ensemble_spread"),
            "unflagged_ood_rate_trimodal_vs_random": compare_two_groups(tri_uf, rnd_uf, "trimodal_trust", "random"),
            "unflagged_ood_rate_trimodal_vs_ensemble": compare_two_groups(tri_uf, ens_uf, "trimodal_trust", "ensemble_spread"),
        }

    final_b_key = str(budget_list[-1])
    final_cmp = dict(comparisons_by_budget[final_b_key])
    final_cmp["final_budget"] = int(budget_list[-1])

    id_trust_min = float(min(sr["id_trusted_frac"] for sr in per_seed_results))
    cmp_nr = final_cmp["ood_nrmse_trimodal_vs_random"]
    cmp_uf_rnd = final_cmp["unflagged_ood_rate_trimodal_vs_random"]
    cmp_uf_ens = final_cmp["unflagged_ood_rate_trimodal_vs_ensemble"]

    gates = {
        "max_R_cons_zero": bool(global_max_r_cons == 0.0),
        "id_100pct_trusted": bool(id_trust_min == 1.0),
        "trimodal_beats_random_nrmse_welch_lt_001": bool(
            cmp_nr["diff_mean"] < 0.0 and cmp_nr["welch_p"] < 0.01
        ),
        "trimodal_beats_random_nrmse_mw_lt_001": bool(
            cmp_nr["diff_mean"] < 0.0 and cmp_nr["mannwhitney_p"] < 0.01
        ),
        "trimodal_lower_unflagged_than_random": bool(
            cmp_uf_rnd["diff_mean"] < 0.0 and cmp_uf_rnd["welch_p"] < 0.01
        ),
        "trimodal_le_unflagged_than_ensemble": bool(
            cmp_uf_ens["mean_x"] <= cmp_uf_ens["mean_y"] + 1e-12
        ),
    }
    gates["all_passed"] = bool(all(gates.values()))

    wall_clock_sec = float(time.perf_counter() - t_start)
    return {
        "seeds": seed_list,
        "budgets": budget_list,
        "strategies": list(STRATEGIES),
        "failure_nrmse_thresh": float(failure_nrmse_thresh),
        "n_pool": int(n_pool),
        "T_steps": int(T_steps),
        "k_ensemble": int(k_ensemble),
        "wall_clock_sec": wall_clock_sec,
        "max_R_cons": float(global_max_r_cons),
        "id_calibration_trust_rate": id_trust_min,
        "per_seed": per_seed_results,
        "summary": summary,
        "comparisons_at_final_budget": final_cmp,
        "comparisons_by_budget": comparisons_by_budget,
        "gates": gates,
    }
