"""Step 3: Real wet-lab biological dataset anchoring (Browning et al., eLife 2021).

Anchors M3 (TAN-Cell, 578 trainable params) on WM983b spheroid confocal
trajectories (InitialCondition in {2500, 5000}) using SimConfig(l0_um=550.0,
r_eq=0.038) and N_slots=2000 via truncated pushforward (T_push=6) + NCA-style
replay pool training, then evaluates:
  1. Zero-shot cross-density generalization on WM983b IC=10000 (Confocal R, phi,
     eta + Incucyte R) and IC=1250 (Day 5 init, Incucyte R).
  2. Cross-cell-line generalization on WM793b IC in {2500, 5000, 10000} (Day 4
     init), reporting BOTH zero-shot (c_ext=1.0) and 1-scalar external nutrient
     calibration (all 578 M3 parameters frozen).
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from tan_tissue.config import SimConfig
from tan_tissue.data_browning import load_browning_dataset
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    extract_m3_numpy_weights,
    hard_tan_step,
)
from tan_tissue.models import M3TANCell, count_parameters
from tan_tissue.observables import compute_macro_observables
from tan_tissue.soft_sim import SoftTissueSimulator
from tan_tissue.trainer import PoolSlot, RegimeSpec, ReplayPoolTrainer, detach_soft_state


def _n_active_from_radius(
    radius_norm: float, r_eq: float, n_slots: int
) -> int:
    """Estimate confluent 2D disk cell count matching Vogel packing."""
    cell_area = 0.5 * math.sqrt(3.0) * (r_eq ** 2)
    disk_area = math.pi * (radius_norm ** 2)
    est = int(round(disk_area / max(cell_area, 1e-8)))
    return max(12, min(n_slots // 2, est))


def _pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    if yt.size < 2:
        return float("nan")
    yt_c = yt - yt.mean()
    yp_c = yp - yp.mean()
    denom = math.sqrt(float(np.sum(yt_c ** 2) * np.sum(yp_c ** 2)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(yt_c * yp_c) / denom)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(yt[mask] - yp[mask])))


def _build_regime_from_traj(
    cond_id: int,
    name: str,
    traj: dict[str, np.ndarray],
    sim: SoftTissueSimulator,
    cfg: SimConfig,
    n_slots: int,
    seed: int,
    c_ext: float = 1.0,
) -> tuple[RegimeSpec, np.ndarray, np.ndarray]:
    """Build a RegimeSpec + step index mapping from empirical Browning trajectory."""
    days = np.asarray(traj["days"], dtype=np.float64)
    day0 = float(days[0])
    step_per_day = int(round(1.0 / (2.0 * cfg.dt)))  # dt=0.25 -> 0.5 days/step -> 2 steps/day
    if step_per_day < 1:
        step_per_day = 2
    step_indices = np.round((days - day0) / (2.0 * cfg.dt)).astype(int)
    T_total = int(step_indices.max())

    r0_norm = float(traj["R_mean"][0]) / cfg.l0_um
    n_active0 = _n_active_from_radius(r0_norm, cfg.r_eq, n_slots)

    def seed_fn() -> Any:
        return sim.init_state(
            n_active=n_active0,
            n_slots=n_slots,
            radius=r0_norm,
            c_ext=c_ext,
            p_ext=0.0,
            seed=seed,
            w_init=0.65,
        )

    r_target = np.zeros(T_total + 1, dtype=np.float32)
    phi_target = np.zeros(T_total + 1, dtype=np.float32)
    eta_target = np.zeros(T_total + 1, dtype=np.float32)
    obs_mask = np.zeros(T_total + 1, dtype=bool)

    has_phi = "phi_mean" in traj
    has_eta = "eta_mean" in traj

    for i, s_idx in enumerate(step_indices):
        r_target[s_idx] = float(traj["R_mean"][i] / cfg.l0_um)
        if has_phi:
            phi_target[s_idx] = float(traj["phi_mean"][i])
        if has_eta:
            eta_target[s_idx] = float(traj["eta_mean"][i])
        if s_idx > 0:
            obs_mask[s_idx] = True

    targets: dict[str, torch.Tensor] = {"R_eff": torch.from_numpy(r_target)}
    if has_phi:
        targets["phi"] = torch.from_numpy(phi_target)
    if has_eta:
        targets["eta"] = torch.from_numpy(eta_target)

    reg = RegimeSpec(
        cond_id=cond_id,
        name=name,
        T_total=T_total,
        dt=cfg.dt,
        c_ext=[float(c_ext)] * (T_total + 1),
        p_ext=[0.0] * (T_total + 1),
        seed_fn=seed_fn,
        targets=targets,
        observed_mask=torch.from_numpy(obs_mask),
        meta={
            "day0": day0,
            "days": days.tolist(),
            "step_indices": step_indices.tolist(),
            "n_active0": n_active0,
            "r0_um": float(traj["R_mean"][0]),
        },
    )
    return reg, days, step_indices


def _rollout_trajectory(
    sim: SoftTissueSimulator,
    model: M3TANCell,
    cfg: SimConfig,
    r0_um: float,
    day0: float,
    T_total: int,
    n_slots: int,
    c_ext: float = 1.0,
    seed: int = 20261225,
    weights: Any = None,
) -> dict[str, np.ndarray]:
    """Roll out frozen M3 model across T_total macro-steps via HardDiscreteSimulator."""
    model.eval()
    if weights is None:
        weights = extract_m3_numpy_weights(model)
    r0_norm = float(r0_um) / cfg.l0_um
    n_active0 = _n_active_from_radius(r0_norm, cfg.r_eq, n_slots)

    hsim = HardDiscreteSimulator(cfg, weights, max_cells=n_slots)
    hsim.init_disk(
        n_cells=n_active0,
        radius=r0_norm,
        seed=seed,
        w0=0.65,
        c_ext=c_ext,
        p_ext=0.0,
    )

    days_out = [day0]
    n0 = hsim.n_active
    _, _, rates0 = hard_tan_step(
        hsim._u_buf[:n0], hsim.z[:n0], hsim.H[:n0], weights, 0.0
    )
    obs0 = compute_macro_observables(
        hsim.x[:n0],
        hsim.w[:n0],
        hsim.d[:n0],
        rates0["r_prol"],
        rates0["r_death"],
        L=cfg.L,
        r_eq=cfg.r_eq,
    )
    r_um_out = [float(obs0["R_eff"]) * cfg.l0_um]
    phi_out = [float(obs0["phi"])]
    eta_out = [float(obs0["eta"])]
    m_alive_out = [float(obs0["M_alive"])]
    m_necr_out = [float(obs0["M_necr"])]

    for step_idx in range(1, T_total + 1):
        stats = hsim.step(c_ext=c_ext, p_ext=0.0, dt=cfg.dt)
        n_act = hsim.n_active
        obs = compute_macro_observables(
            hsim.x[:n_act],
            hsim.w[:n_act],
            hsim.d[:n_act],
            stats["r_prol"],
            stats["r_death"],
            L=cfg.L,
            r_eq=cfg.r_eq,
        )
        days_out.append(day0 + step_idx * (2.0 * cfg.dt))
        r_um_out.append(float(obs["R_eff"]) * cfg.l0_um)
        phi_out.append(float(obs["phi"]))
        eta_out.append(float(obs["eta"]))
        m_alive_out.append(float(obs["M_alive"]))
        m_necr_out.append(float(obs["M_necr"]))

    return {
        "days": np.asarray(days_out, dtype=np.float64),
        "R_um": np.asarray(r_um_out, dtype=np.float64),
        "phi": np.asarray(phi_out, dtype=np.float64),
        "eta": np.asarray(eta_out, dtype=np.float64),
        "M_alive": np.asarray(m_alive_out, dtype=np.float64),
        "M_necr": np.asarray(m_necr_out, dtype=np.float64),
        "slot_overflow_total": int(hsim.slot_overflow_count),
    }


def _align_predictions(
    roll: dict[str, np.ndarray],
    emp_traj: dict[str, np.ndarray],
    cfg: SimConfig,
) -> dict[str, np.ndarray]:
    """Align simulation rollout arrays to empirical observation days."""
    emp_days = np.asarray(emp_traj["days"], dtype=np.float64)
    day0 = float(emp_days[0])
    step_indices = np.round((emp_days - day0) / (2.0 * cfg.dt)).astype(int)
    valid = (step_indices >= 0) & (step_indices < len(roll["days"]))
    idx = step_indices[valid]

    out: dict[str, np.ndarray] = {
        "days": emp_days[valid],
        "R_emp": np.asarray(emp_traj["R_mean"], dtype=np.float64)[valid],
        "R_std": np.asarray(emp_traj["R_std"], dtype=np.float64)[valid],
        "R_pred": roll["R_um"][idx],
    }
    if "phi_mean" in emp_traj:
        out["phi_emp"] = np.asarray(emp_traj["phi_mean"], dtype=np.float64)[valid]
        out["phi_std"] = np.asarray(emp_traj["phi_std"], dtype=np.float64)[valid]
        out["phi_pred"] = roll["phi"][idx]
    if "eta_mean" in emp_traj:
        out["eta_emp"] = np.asarray(emp_traj["eta_mean"], dtype=np.float64)[valid]
        out["eta_std"] = np.asarray(emp_traj["eta_std"], dtype=np.float64)[valid]
        out["eta_pred"] = roll["eta"][idx]
    return out


def _summarize_aligned(aligned: dict[str, np.ndarray]) -> dict[str, float]:
    res = {
        "n_points": int(len(aligned["days"])),
        "R_rmse_um": _rmse(aligned["R_emp"], aligned["R_pred"]),
        "R_pearson_r": _pearson_r(aligned["R_emp"], aligned["R_pred"]),
    }
    if "phi_emp" in aligned:
        res["phi_mae"] = _mae(aligned["phi_emp"], aligned["phi_pred"])
        res["phi_pearson_r"] = _pearson_r(aligned["phi_emp"], aligned["phi_pred"])
    if "eta_emp" in aligned:
        res["eta_mae"] = _mae(aligned["eta_emp"], aligned["eta_pred"])
        res["eta_pearson_r"] = _pearson_r(aligned["eta_emp"], aligned["eta_pred"])
    return res


def _calibrate_793b_c_ext(
    sim: SoftTissueSimulator,
    model: M3TANCell,
    cfg: SimConfig,
    traj_2500: dict[str, np.ndarray],
    n_slots: int,
    quick: bool,
) -> tuple[float, list[dict[str, float]]]:
    """Tune 1 scalar external nutrient scale c_ext on WM793b IC=2500 with M3 frozen."""
    grid = (
        [0.85, 1.0, 1.15, 1.35, 1.60]
        if quick
        else [0.70, 0.85, 1.0, 1.15, 1.30, 1.50, 1.75]
    )
    days = np.asarray(traj_2500["days"], dtype=np.float64)
    T_total = int(round((days[-1] - days[0]) / (2.0 * cfg.dt)))
    day0 = float(days[0])
    r0_um = float(traj_2500["R_mean"][0])

    best_c = 1.0
    best_score = float("inf")
    sweep_log: list[dict[str, float]] = []

    for c_cand in grid:
        roll = _rollout_trajectory(
            sim, model, cfg, r0_um, day0, T_total, n_slots, c_ext=c_cand, seed=20261229
        )
        al = _align_predictions(roll, traj_2500, cfg)
        r_rmse = _rmse(al["R_emp"], al["R_pred"])
        phi_mae = _mae(al["phi_emp"], al["phi_pred"])
        eta_mae = _mae(al["eta_emp"], al["eta_pred"])
        # Normalized composite objective (all 578 M3 params remain frozen)
        score = (r_rmse / 100.0) + phi_mae + eta_mae
        sweep_log.append(
            {
                "c_ext": float(c_cand),
                "R_rmse_um": float(r_rmse),
                "phi_mae": float(phi_mae),
                "eta_mae": float(eta_mae),
                "score": float(score),
            }
        )
        if score < best_score:
            best_score = score
            best_c = float(c_cand)

    return best_c, sweep_log


def _plot_step3_figure(
    out_path: Path,
    eval_records: dict[str, dict[str, Any]],
    loss_history: list[float],
    c_ext_793b: float,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), dpi=150)

    # Panel A: WM983b Radius trajectories (Train 2500/5000 + Zero-shot 10000 + Incucyte 1250)
    ax = axes[0, 0]
    styles_983 = [
        ("983b_confocal_2500", "983b 2500 (Train)", "#1f77b4", "-"),
        ("983b_confocal_5000", "983b 5000 (Train)", "#2ca02c", "-"),
        ("983b_confocal_10000", "983b 10000 (Zero-shot)", "#d62728", "--"),
        ("983b_incucyte_1250", "983b 1250 Incucyte (Zero-shot)", "#9467bd", ":"),
    ]
    for key, label, color, ls in styles_983:
        if key not in eval_records:
            continue
        rec = eval_records[key]
        roll = rec["rollout"]
        al = rec["aligned"]
        ax.plot(roll["days"], roll["R_um"], color=color, linestyle=ls, lw=2.0, label=label)
        step = max(1, len(al["days"]) // 12)
        ax.errorbar(
            al["days"][::step],
            al["R_emp"][::step],
            yerr=al["R_std"][::step],
            fmt="o",
            color=color,
            ms=4.5,
            capsize=2.5,
            alpha=0.85,
        )
    ax.set_title("A. WM983b Radius R(t): Train & Zero-Shot Densities")
    ax.set_xlabel("Day")
    ax.set_ylabel("Radius R (um)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: WM983b phi & eta (Train 2500/5000 + Zero-shot 10000)
    ax = axes[0, 1]
    for key, label, color in [
        ("983b_confocal_2500", "2500 (Train)", "#1f77b4"),
        ("983b_confocal_5000", "5000 (Train)", "#2ca02c"),
        ("983b_confocal_10000", "10000 (Zero-shot)", "#d62728"),
    ]:
        if key not in eval_records:
            continue
        rec = eval_records[key]
        roll = rec["rollout"]
        al = rec["aligned"]
        ax.plot(roll["days"], roll["phi"], color=color, lw=2.0, label=f"{label} phi")
        ax.plot(roll["days"], roll["eta"], color=color, lw=1.6, ls="--", label=f"{label} eta")
        ax.scatter(al["days"], al["phi_emp"], color=color, marker="o", s=24, alpha=0.85)
        ax.scatter(al["days"], al["eta_emp"], color=color, marker="^", s=24, alpha=0.85)
    ax.set_title("B. WM983b Inhibited (phi) & Necrotic (eta) Fractions")
    ax.set_xlabel("Day")
    ax.set_ylabel("Radius Fraction (phi, eta)")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Training Loss Convergence
    ax = axes[0, 2]
    ax.plot(np.arange(1, len(loss_history) + 1), loss_history, color="#1f77b4", lw=2.0)
    ax.set_title("C. M3 (578 params) Replay-Pool Training Loss")
    ax.set_xlabel("AdamW Iteration (T_push=6)")
    ax.set_ylabel("Macroscopic Huber+MSE Loss")
    ax.grid(alpha=0.25)

    # Panel D: WM793b Radius Zero-Shot vs 1-Scalar Calibrated
    ax = axes[1, 0]
    for ic, color in [(2500, "#1f77b4"), (5000, "#2ca02c"), (10000, "#d62728")]:
        k_zs = f"793b_zeroshot_{ic}"
        k_cal = f"793b_calibrated_{ic}"
        if k_zs in eval_records:
            r_zs = eval_records[k_zs]["rollout"]
            al = eval_records[k_zs]["aligned"]
            ax.plot(r_zs["days"], r_zs["R_um"], color=color, ls=":", lw=1.5, alpha=0.7, label=f"{ic} Zero-shot")
            ax.scatter(al["days"], al["R_emp"], color=color, s=26, alpha=0.9)
        if k_cal in eval_records:
            r_cal = eval_records[k_cal]["rollout"]
            ax.plot(r_cal["days"], r_cal["R_um"], color=color, ls="-", lw=2.0, label=f"{ic} Cal (c={c_ext_793b:.2f})")
    ax.set_title("D. Cross-Cell-Line WM793b Radius: Zero-Shot vs 1-Scalar Cal")
    ax.set_xlabel("Day")
    ax.set_ylabel("Radius R (um)")
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel E: WM793b phi & eta (1-Scalar Calibrated vs Empirical)
    ax = axes[1, 1]
    for ic, color in [(2500, "#1f77b4"), (5000, "#2ca02c"), (10000, "#d62728")]:
        k_cal = f"793b_calibrated_{ic}"
        if k_cal not in eval_records:
            continue
        r_cal = eval_records[k_cal]["rollout"]
        al = eval_records[k_cal]["aligned"]
        ax.plot(r_cal["days"], r_cal["phi"], color=color, lw=2.0, label=f"{ic} phi")
        ax.plot(r_cal["days"], r_cal["eta"], color=color, lw=1.6, ls="--", label=f"{ic} eta")
        ax.scatter(al["days"], al["phi_emp"], color=color, marker="o", s=24, alpha=0.85)
        ax.scatter(al["days"], al["eta_emp"], color=color, marker="^", s=24, alpha=0.85)
    ax.set_title(f"E. WM793b phi & eta (Frozen M3, c_ext={c_ext_793b:.2f})")
    ax.set_xlabel("Day")
    ax.set_ylabel("Radius Fraction (phi, eta)")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel F: Summary Metrics Bar Chart (RMSE R across splits)
    ax = axes[1, 2]
    bar_keys = [
        ("983b_confocal_2500", "983b 2.5k\n(Train)"),
        ("983b_confocal_5000", "983b 5k\n(Train)"),
        ("983b_confocal_10000", "983b 10k\n(ZS)"),
        ("983b_incucyte_1250", "983b 1.25k\n(ZS Inc)"),
        ("793b_zeroshot_5000", "793b 5k\n(ZS)"),
        ("793b_calibrated_5000", "793b 5k\n(1-Cal)"),
    ]
    labels, vals = [], []
    for bk, lbl in bar_keys:
        if bk in eval_records:
            labels.append(lbl)
            vals.append(eval_records[bk]["metrics"]["R_rmse_um"])
    ax.bar(np.arange(len(vals)), vals, color=["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf"][: len(vals)])
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("R RMSE (um)")
    ax.set_title("F. Radius RMSE Summary Across Conditions")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_step3_wetlab(
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    allow_synthetic_fixture: bool = False,
    quick: bool = False,
) -> dict[str, Any]:
    """Anchor M3 TAN-Cell on Browning et al. (eLife 2021) and evaluate generalization."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(20261225)
    np.random.seed(20261225)

    dataset = load_browning_dataset(
        data_dir=data_dir,
        allow_synthetic_fixture=allow_synthetic_fixture,
    )
    conf_trajs = dataset["trajectories"]["confocal"]
    inc_trajs = dataset["trajectories"]["incucyte"]

    cfg = SimConfig(l0_um=550.0, r_eq=0.038)
    n_slots = 1200 if (quick and allow_synthetic_fixture) else 2000
    if quick and allow_synthetic_fixture:
        n_iters = 4
        pool_size = 4
        lr = 4e-3
        log_every = 2
    elif quick:
        n_iters = 10
        pool_size = 6
        lr = 8e-3
        log_every = 2
    else:
        n_iters = 80
        pool_size = 8
        lr = 1.2e-2
        log_every = 10

    sim = SoftTissueSimulator(cfg)
    model = M3TANCell(cfg)
    n_params = count_parameters(model)
    if n_params >= 1000:
        raise ValueError(f"M3TANCell parameter count {n_params} violates < 1000 constraint.")

    # Build training regimes: WM983b IC in {2500, 5000} initialized at Day 3
    train_ics = [ic for ic in (2500, 5000) if ("983b", ic) in conf_trajs]
    if not train_ics:
        raise KeyError("Dataset missing WM983b training InitialCondition in {2500, 5000}.")

    regimes: list[RegimeSpec] = []
    for idx, ic in enumerate(train_ics):
        reg, _, _ = _build_regime_from_traj(
            cond_id=idx,
            name=f"983b_{ic}",
            traj=conf_trajs[("983b", ic)],
            sim=sim,
            cfg=cfg,
            n_slots=n_slots,
            seed=20261225 + idx,
            c_ext=1.0,
        )
        regimes.append(reg)

    trainer = ReplayPoolTrainer(
        sim=sim,
        model=model,
        regimes=regimes,
        T_push=6,
        pool_size=pool_size,
        refresh_interval=6,
        loss_weights={"R_eff": 2.0, "phi": 3.5, "eta": 4.5},
        vmax_smooth_weight=1e-2,
        seed=20261225,
    )

    # Stagger replay-pool initial timestamps across early/mid/late stages
    # so every training batch covers proliferation, quiescence, and necrosis.
    if not (quick and allow_synthetic_fixture):
        with torch.no_grad():
            per_reg_count: dict[int, int] = {}
            for s_idx, slot in enumerate(trainer.pool):
                occ = per_reg_count.get(slot.cond_id, 0)
                per_reg_count[slot.cond_id] = occ + 1
                reg = trainer._regime_by_id[slot.cond_id]
                target_step = (occ * max(1, reg.T_total // max(1, pool_size // len(regimes)))) % max(1, reg.T_total - 6)
                if target_step > 0:
                    st = detach_soft_state(slot.state)
                    for k_step in range(target_step):
                        st, _ = sim.step(st, model, c_ext=reg.get_c_ext(k_step), p_ext=0.0, dt=reg.dt)
                    trainer.pool[s_idx] = PoolSlot(
                        state=detach_soft_state(st),
                        cond_id=slot.cond_id,
                        step_idx=target_step,
                        age=0,
                        last_loss=0.0,
                    )

    eval_refs = []
    for ic_ref in train_ics:
        tr_ref = conf_trajs[("983b", ic_ref)]
        dy_ref = np.asarray(tr_ref["days"], dtype=np.float64)
        t_ref = int(round((dy_ref[-1] - dy_ref[0]) / (2.0 * cfg.dt)))
        eval_refs.append((ic_ref, tr_ref, dy_ref, t_ref))

    best_eval = {"score": float("inf"), "sd": copy.deepcopy(model.state_dict())}

    def _eval_train_score(cur_model: torch.nn.Module, _it: int) -> float:
        w_cur = extract_m3_numpy_weights(cur_model)
        tot = 0.0
        for ic_ref, tr_ref, dy_ref, t_ref in eval_refs:
            roll = _rollout_trajectory(
                sim,
                cur_model,  # type: ignore[arg-type]
                cfg,
                r0_um=float(tr_ref["R_mean"][0]),
                day0=float(dy_ref[0]),
                T_total=t_ref,
                n_slots=n_slots,
                c_ext=1.0,
                seed=20261225 + ic_ref,
                weights=w_cur,
            )
            al = _align_predictions(roll, tr_ref, cfg)
            r_err = _rmse(al["R_emp"], al["R_pred"]) / 100.0
            p_err = _mae(al["phi_emp"], al["phi_pred"]) if "phi_emp" in al else 0.0
            e_err = _mae(al["eta_emp"], al["eta_pred"]) if "eta_emp" in al else 0.0
            tot += float(r_err + p_err + e_err)
        score = tot / float(len(eval_refs))
        if score < best_eval["score"]:
            best_eval["score"] = score
            best_eval["sd"] = copy.deepcopy(cur_model.state_dict())
        return score

    train_out = trainer.train(
        n_iters=n_iters,
        lr=lr,
        weight_decay=1e-4,
        grad_clip=1.0,
        eval_fn=None if (quick and allow_synthetic_fixture) else _eval_train_score,
        log_every=log_every,
    )
    if best_eval["score"] < float("inf"):
        model.load_state_dict(best_eval["sd"])
    else:
        model.load_state_dict(train_out["best_state_dict"])
    model.eval()

    ckpt_path = ckpt_dir / "step3_M3_browning.pt"
    torch.save(
        {
            "model_name": "M3",
            "n_params": n_params,
            "state_dict": model.state_dict(),
            "cfg": {"l0_um": cfg.l0_um, "r_eq": cfg.r_eq, "N_slots": n_slots},
            "loss_history": train_out["loss_history"],
        },
        ckpt_path,
    )

    eval_records: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    def _evaluate_condition(
        key: str,
        split: str,
        cell_line: str,
        ic: int,
        modality: str,
        traj: dict[str, np.ndarray],
        c_ext: float = 1.0,
        start_day_filter: float | None = None,
    ) -> None:
        sub_traj = dict(traj)
        if start_day_filter is not None:
            mask = np.asarray(sub_traj["days"]) >= float(start_day_filter) - 1e-9
            if np.any(mask):
                for k, arr in list(sub_traj.items()):
                    sub_traj[k] = np.asarray(arr)[mask]
        days = np.asarray(sub_traj["days"], dtype=np.float64)
        day0 = float(days[0])
        T_total = int(round((days[-1] - day0) / (2.0 * cfg.dt)))
        r0_um = float(sub_traj["R_mean"][0])
        roll = _rollout_trajectory(
            sim,
            model,
            cfg,
            r0_um=r0_um,
            day0=day0,
            T_total=T_total,
            n_slots=n_slots,
            c_ext=c_ext,
            seed=20261230 + ic,
        )
        aligned = _align_predictions(roll, sub_traj, cfg)
        metrics = _summarize_aligned(aligned)
        metrics["c_ext"] = float(c_ext)
        metrics["slot_overflow_total"] = int(roll["slot_overflow_total"])

        eval_records[key] = {
            "split": split,
            "cell_line": cell_line,
            "InitialCondition": int(ic),
            "modality": modality,
            "c_ext": float(c_ext),
            "rollout": roll,
            "aligned": aligned,
            "metrics": metrics,
        }

        for j in range(len(aligned["days"])):
            row = {
                "split": split,
                "key": key,
                "CellLine": cell_line,
                "InitialCondition": int(ic),
                "modality": modality,
                "c_ext": float(c_ext),
                "Day": float(aligned["days"][j]),
                "R_emp_um": float(aligned["R_emp"][j]),
                "R_pred_um": float(aligned["R_pred"][j]),
                "phi_emp": float(aligned["phi_emp"][j]) if "phi_emp" in aligned else float("nan"),
                "phi_pred": float(aligned["phi_pred"][j]) if "phi_pred" in aligned else float("nan"),
                "eta_emp": float(aligned["eta_emp"][j]) if "eta_emp" in aligned else float("nan"),
                "eta_pred": float(aligned["eta_pred"][j]) if "eta_pred" in aligned else float("nan"),
            }
            csv_rows.append(row)

    # 1. WM983b Training Conditions (Confocal)
    for ic in train_ics:
        _evaluate_condition(
            f"983b_confocal_{ic}", "train_983b", "983b", ic, "confocal", conf_trajs[("983b", ic)], c_ext=1.0
        )

    # 2. WM983b Zero-Shot Cross-Density (Confocal 10000 + Incucyte 10000 + Incucyte 1250 Day 5 init)
    if ("983b", 10000) in conf_trajs:
        _evaluate_condition(
            "983b_confocal_10000", "zeroshot_983b_density", "983b", 10000, "confocal", conf_trajs[("983b", 10000)], c_ext=1.0
        )
    if ("983b", 10000) in inc_trajs:
        _evaluate_condition(
            "983b_incucyte_10000", "zeroshot_983b_density", "983b", 10000, "incucyte", inc_trajs[("983b", 10000)], c_ext=1.0, start_day_filter=3.0
        )
    if ("983b", 1250) in inc_trajs:
        _evaluate_condition(
            "983b_incucyte_1250", "zeroshot_983b_density", "983b", 1250, "incucyte", inc_trajs[("983b", 1250)], c_ext=1.0, start_day_filter=5.0
        )

    # 3. WM793b Cross-Cell-Line: BOTH Zero-Shot (c_ext=1.0) AND 1-Scalar Calibration
    ics_793 = [ic for ic in (2500, 5000, 10000) if ("793b", ic) in conf_trajs]
    for ic in ics_793:
        _evaluate_condition(
            f"793b_zeroshot_{ic}", "zeroshot_793b_cellline", "793b", ic, "confocal", conf_trajs[("793b", ic)], c_ext=1.0
        )

    if ics_793:
        calib_ic = 2500 if 2500 in ics_793 else ics_793[0]
        c_ext_793b, calib_sweep = _calibrate_793b_c_ext(
            sim, model, cfg, conf_trajs[("793b", calib_ic)], n_slots=n_slots, quick=quick
        )
        for ic in ics_793:
            _evaluate_condition(
                f"793b_calibrated_{ic}", "calibrated_793b_cellline", "793b", ic, "confocal", conf_trajs[("793b", ic)], c_ext=c_ext_793b
            )
    else:
        c_ext_793b, calib_sweep = 1.0, []

    # Aggregate pooled metrics across timepoints & conditions per split
    def _pooled_split_metrics(keys: list[str]) -> dict[str, float]:
        r_e, r_p, phi_e, phi_p, eta_e, eta_p = [], [], [], [], [], []
        for k in keys:
            if k not in eval_records:
                continue
            al = eval_records[k]["aligned"]
            r_e.append(al["R_emp"])
            r_p.append(al["R_pred"])
            if "phi_emp" in al:
                phi_e.append(al["phi_emp"])
                phi_p.append(al["phi_pred"])
            if "eta_emp" in al:
                eta_e.append(al["eta_emp"])
                eta_p.append(al["eta_pred"])
        out: dict[str, float] = {}
        if r_e:
            re_a, rp_a = np.concatenate(r_e), np.concatenate(r_p)
            out["R_rmse_um"] = _rmse(re_a, rp_a)
            out["R_pearson_r"] = _pearson_r(re_a, rp_a)
        if phi_e:
            pe_a, pp_a = np.concatenate(phi_e), np.concatenate(phi_p)
            out["phi_mae"] = _mae(pe_a, pp_a)
            out["phi_pearson_r"] = _pearson_r(pe_a, pp_a)
        if eta_e:
            ee_a, ep_a = np.concatenate(eta_e), np.concatenate(eta_p)
            out["eta_mae"] = _mae(ee_a, ep_a)
            out["eta_pearson_r"] = _pearson_r(ee_a, ep_a)
        return out

    pooled = {
        "train_983b": _pooled_split_metrics([f"983b_confocal_{ic}" for ic in train_ics]),
        "zeroshot_983b_confocal_10000": _pooled_split_metrics(["983b_confocal_10000"]),
        "zeroshot_983b_all": _pooled_split_metrics(
            ["983b_confocal_10000", "983b_incucyte_10000", "983b_incucyte_1250"]
        ),
        "zeroshot_793b_all": _pooled_split_metrics([f"793b_zeroshot_{ic}" for ic in ics_793]),
        "calibrated_793b_all": _pooled_split_metrics([f"793b_calibrated_{ic}" for ic in ics_793]),
    }

    csv_path = out_dir / "step3_wetlab.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    fig_path = out_dir / "fig_step3_browning.png"
    _plot_step3_figure(fig_path, eval_records, train_out["loss_history"], c_ext_793b)

    summary_json = {
        "dataset": "Browning et al. (eLife 2021)",
        "citation": dataset["citation"],
        "sha256": dataset["sha256"],
        "allow_synthetic_fixture": bool(allow_synthetic_fixture),
        "model": {
            "name": "M3TANCell",
            "n_params": n_params,
            "l0_um": cfg.l0_um,
            "r_eq": cfg.r_eq,
            "N_slots": n_slots,
            "T_push": 6,
            "n_iters": n_iters,
            "checkpoint": str(ckpt_path),
        },
        "train_loss_history": [float(v) for v in train_out["loss_history"]],
        "calibration_793b": {
            "c_ext_calibrated": float(c_ext_793b),
            "sweep": calib_sweep,
        },
        "pooled_metrics": pooled,
        "conditions": {
            k: {
                "split": v["split"],
                "cell_line": v["cell_line"],
                "InitialCondition": v["InitialCondition"],
                "modality": v["modality"],
                "c_ext": v["c_ext"],
                "metrics": v["metrics"],
            }
            for k, v in eval_records.items()
        },
        "artifacts": {
            "json": str(out_dir / "step3_wetlab.json"),
            "csv": str(csv_path),
            "figure": str(fig_path),
            "checkpoint": str(ckpt_path),
        },
    }
    json_path = out_dir / "step3_wetlab.json"
    json_path.write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    return summary_json
