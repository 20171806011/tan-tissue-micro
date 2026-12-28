"""Experiment E3: Closed-loop evolutionary drug-schedule optimization on frozen verifiers.

Compares three frozen virtual-tissue verifiers under closed-loop Cross-Entropy Method
(CEM) search over 6-phase pulsed drug schedules pi in [0.0, 2.0]^6:
  1. M1_unconstrained: 68,360-param black-box MLP without conservation or trust locks.
  2. M3_ungated: 578-param physics-locked M3TANCell without OOD/ensemble trust gating.
  3. M3_trust_gated: 578-param M3TANCell paired with TriModalTrustMonitor
     (R_cons <= tau_cons, D_OOD <= tau_ood, sigma_ens <= tau_ens over a strictly
     homogeneous K=3 Step-1 M3TANCell ensemble).

Evaluates every surrogate-selected schedule pi_star (plus no_drug and max_dose
baselines) inside the hidden GroundTruthTissueSim oracle to measure J_true and the
reward-hacking exploitation gap Delta_hack = J_sim_pred - J_true.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tan_tissue.config import SimConfig
from tan_tissue.ground_truth import GroundTruthTissueSim, default_step1_schedules
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    M3NumpyWeights,
    extract_m3_numpy_weights,
)
from tan_tissue.models import build_model, count_parameters
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.trainer import RegimeSpec, ReplayPoolTrainer, detach_soft_state
from tan_tissue.trust_diagnostics import (
    TriModalTrustMonitor,
    compute_conservation_residual,
)


MACRO_KEYS = ("M_alive", "M_necr", "R_eff", "rho_prol", "rho_quiesc", "rho_necr")
N_PHASES = 6
LAMBDA_TOX = 1.5
MILD_ID_ANCHOR = [0.6, 0.5, 0.4, 0.2, 0.1, 0.0]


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


def _load_frozen_checkpoint(
    ckpt_path: Path,
    expected_name: str,
    cfg: SimConfig,
) -> Tuple[torch.nn.Module, int]:
    """Load a frozen checkpoint using the canonical SPEC.md §2.3 contract."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing required checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model_name = str(payload.get("model_name", expected_name)) if isinstance(payload, dict) else expected_name
    model = build_model(model_name, cfg)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, count_parameters(model)


def _train_step1_auxiliary_m3(
    seed: int,
    cfg: SimConfig,
    gt_rollouts: Dict[str, Dict[str, Any]],
    T_total: int,
    n_iters: int,
    pool_size: int,
) -> Dict[str, torch.Tensor]:
    """Train an auxiliary homogeneous M3TANCell strictly on the Step-1 3-protocol problem."""
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    soft_sim = SoftTissueSimulator(cfg)
    model = build_model("M3", cfg)
    _init_step1_balanced(model, "M3")

    reg_list = ("normoxia", "hypoxia_pulse", "drug_pulse")
    train_regimes: List[RegimeSpec] = []
    for cond_id, name in enumerate(reg_list):
        r_data = gt_rollouts[name]
        init_seed = detach_soft_state(r_data["initial_state"])
        targets_macro = {k: r_data["targets"][k].detach().clone() for k in MACRO_KEYS}
        train_regimes.append(
            RegimeSpec(
                cond_id=cond_id,
                name=name,
                T_total=T_total,
                dt=cfg.dt,
                c_ext=r_data["c_ext"],
                p_ext=r_data["p_ext"],
                seed_fn=lambda s=init_seed: detach_soft_state(s),
                targets=targets_macro,
            )
        )

    loss_weights = {
        "rho_prol": 1.0,
        "rho_quiesc": 1.0,
        "rho_necr": 2.0,
        "M_alive": 10.0,
        "M_necr": 3.0,
        "R_eff": 5.0,
    }
    trainer = ReplayPoolTrainer(
        sim=soft_sim,
        model=model,
        regimes=train_regimes,
        T_push=6,
        pool_size=pool_size,
        refresh_interval=6,
        loss_weights=loss_weights,
        vmax_smooth_weight=1e-2,
        seed=int(seed),
    )
    train_res = trainer.train(
        n_iters=n_iters,
        lr=6e-3,
        weight_decay=1e-4,
        grad_clip=1.5,
        eval_fn=None,
        readout_lr_mult=2.0,
    )
    return {k: v.detach().cpu() for k, v in train_res["best_state_dict"].items()}


def _train_aux_worker(task: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Worker-safe wrapper for ProcessPoolExecutor auxiliary M3 training."""
    return _train_step1_auxiliary_m3(
        seed=int(task["seed"]),
        cfg=task["cfg"],
        gt_rollouts=task["gt_rollouts"],
        T_total=int(task["T_total"]),
        n_iters=int(task["n_iters"]),
        pool_size=int(task["pool_size"]),
    )


def _build_homogeneous_m3_ensemble(
    cfg: SimConfig,
    quick: bool,
    seed: int,
    m3_ensemble_checkpoints: Sequence[str | Path] | None,
) -> Tuple[List[torch.nn.Module], List[M3NumpyWeights]]:
    """Build K=3 strictly homogeneous Step-1 M3TANCell ensemble."""
    ckpt_dir = _REPO_ROOT / "results" / "checkpoints"
    default_m3_path = ckpt_dir / "step1_M3_best.pt"

    models: List[torch.nn.Module] = []
    if m3_ensemble_checkpoints is not None:
        paths = [Path(p) for p in m3_ensemble_checkpoints]
        if len(paths) == 2:
            m0, _ = _load_frozen_checkpoint(default_m3_path, "M3", cfg)
            models.append(m0)
            for p in paths:
                mk, _ = _load_frozen_checkpoint(p, "M3", cfg)
                models.append(mk)
        elif len(paths) >= 3:
            for p in paths[:3]:
                mk, _ = _load_frozen_checkpoint(p, "M3", cfg)
                models.append(mk)
        else:
            raise ValueError(
                f"m3_ensemble_checkpoints must provide 2 auxiliary or >=3 full checkpoints, got {len(paths)}."
            )
    else:
        m0, _ = _load_frozen_checkpoint(default_m3_path, "M3", cfg)
        models.append(m0)

        T_train = 12 if quick else 24
        n_slots_train = 240 if quick else 360
        n_active_train = 100
        n_iters_train = 10 if quick else 55
        pool_size_train = 12

        gt_sim_train = GroundTruthTissueSim(cfg, seed=20261225)
        schedules = default_step1_schedules(T_total=T_train)
        train_names = ("normoxia", "hypoxia_pulse", "drug_pulse")
        gt_rollouts: Dict[str, Dict[str, Any]] = {}
        for idx, name in enumerate(train_names):
            sc = schedules[name]
            gt_rollouts[name] = gt_sim_train.rollout(
                T_steps=T_train,
                c_ext_schedule=sc["c_ext"],
                p_ext_schedule=sc["p_ext"],
                n_active=n_active_train,
                n_slots=n_slots_train,
                radius=0.25,
                dt=cfg.dt,
                seed=20261200 + idx,
            )

        aux_seeds = (int(seed) + 1, int(seed) + 2)
        tasks = [
            {
                "seed": aux_seed,
                "cfg": cfg,
                "gt_rollouts": gt_rollouts,
                "T_total": T_train,
                "n_iters": n_iters_train,
                "pool_size": pool_size_train,
            }
            for aux_seed in aux_seeds
        ]

        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        can_spawn = (
            ("pytest" not in sys.modules)
            and multiprocessing.current_process().name == "MainProcess"
            and isinstance(main_file, str)
            and os.path.isfile(main_file)
        )
        if can_spawn:
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
                    state_dicts = list(pool.map(_train_aux_worker, tasks))
            except Exception:
                state_dicts = [_train_aux_worker(t) for t in tasks]
        else:
            state_dicts = [_train_aux_worker(t) for t in tasks]

        for sd in state_dicts:
            mk = build_model("M3", cfg)
            mk.load_state_dict(sd, strict=True)
            mk.eval()
            models.append(mk)

    weights_list = [extract_m3_numpy_weights(m, dtype=np.float64) for m in models]
    return models, weights_list


def _expand_schedule(pi6: Sequence[float], T_steps: int) -> List[float]:
    """Expand a 6-phase vector into T_steps macro-steps."""
    steps_per_phase = max(1, T_steps // N_PHASES)
    return [float(pi6[min(N_PHASES - 1, t // steps_per_phase)]) for t in range(T_steps)]


def _compute_m_alive_np(w: np.ndarray, d: np.ndarray, beta_obs: float) -> float:
    """Compute differentiable viable biomass M_alive identically to observables.py."""
    if w.size == 0:
        return 0.0
    m = np.clip(w + d, 0.0, 1.0)
    a = (w / (w + 1e-4)) * (1.0 / (1.0 + np.exp(-np.clip(beta_obs * (w - 0.15), -40.0, 40.0))))
    return float(np.sum(a * m))


def _evaluate_gt_schedule(
    gt_sim: GroundTruthTissueSim,
    init_state: SoftState,
    p_sched: Sequence[float],
    T_steps: int,
    lambda_tox: float,
) -> Dict[str, Any]:
    """Evaluate a drug schedule inside the hidden GroundTruthTissueSim oracle."""
    roll = gt_sim.rollout(
        T_steps=T_steps,
        c_ext_schedule=1.0,
        p_ext_schedule=p_sched,
        init_state=init_state,
        dt=gt_sim.cfg.dt,
    )
    m_traj = roll["targets"]["M_alive"].detach().cpu().numpy().astype(np.float64)
    m0 = float(m_traj[0])
    mf = float(m_traj[-1])
    dose_sum = float(sum(p_sched))
    j_true = -(mf - m0) - float(lambda_tox) * dose_sum
    return {
        "J_true": float(j_true),
        "M_alive_init": m0,
        "M_alive_final": mf,
        "dose_sum": dose_sum,
        "M_alive_traj": [float(v) for v in m_traj],
    }


def _rollout_surrogate_with_monitor(
    primary_hsim: HardDiscreteSimulator,
    primary_weights: M3NumpyWeights,
    init_state: SoftState,
    c_sched: Sequence[float],
    p_sched: Sequence[float],
    cfg: SimConfig,
    lambda_tox: float,
    monitor: Optional[TriModalTrustMonitor] = None,
    ens_hsims: Optional[Sequence[HardDiscreteSimulator]] = None,
    phase_stride: int = 4,
    evaluate_trust: bool = True,
    collect_u_z_H: bool = False,
) -> Dict[str, Any]:
    """Roll out a surrogate simulator with running-bound conservation & phase-end trust checks."""
    T_steps = len(p_sched)
    primary_hsim.init_from_soft_state(init_state)
    m_init = _compute_m_alive_np(
        primary_hsim.w[: primary_hsim.n_active],
        primary_hsim.d[: primary_hsim.n_active],
        cfg.beta_obs,
    )

    if ens_hsims is not None:
        for hs_k in ens_hsims[1:]:
            hs_k.init_from_soft_state(init_state)

    c_bound = float(np.max(primary_hsim.c_grid))
    p_bound = max(float(np.max(primary_hsim.p_grid)), 1e-8)

    r_cons_max = 0.0
    d_ood_max = 0.0
    sigma_ens_phases: List[float] = []
    m_traj: List[float] = [m_init]

    u_chunks: List[np.ndarray] = []
    z_chunks: List[np.ndarray] = []
    H_chunks: List[np.ndarray] = []

    tau_cons = monitor.tau_cons if monitor is not None else 1e-6

    for t in range(T_steps):
        ce = float(c_sched[t])
        pe = float(p_sched[t])
        c_bound = max(c_bound, ce)
        p_bound = max(p_bound, pe, 1e-8)

        st = primary_hsim.step(c_ext=ce, p_ext=pe, dt=cfg.dt)
        n_act = primary_hsim.n_active

        if ens_hsims is not None:
            for hs_k in ens_hsims[1:]:
                hs_k.step(c_ext=ce, p_ext=pe, dt=cfg.dt)

        if collect_u_z_H and n_act > 0:
            u_chunks.append(primary_hsim._u_buf[:n_act].copy())
            z_chunks.append(primary_hsim.z[:n_act].copy())
            H_chunks.append(primary_hsim.H[:n_act].copy())

        m_cur = _compute_m_alive_np(
            primary_hsim.w[:n_act],
            primary_hsim.d[:n_act],
            cfg.beta_obs,
        )
        m_traj.append(m_cur)

        cons = compute_conservation_residual(
            V_max=st["V_max"],
            r_prol=st["r_prol"],
            r_death=st["r_death"],
            c_grid=primary_hsim.c_grid,
            p_grid=primary_hsim.p_grid,
            c_max_bound=c_bound,
            p_max_bound=p_bound,
            tol=tau_cons,
        )
        if not math.isfinite(cons["R_cons"]):
            r_cons_max = float("inf")
        else:
            r_cons_max = max(r_cons_max, float(cons["R_cons"]))

        is_phase_end = ((t + 1) % phase_stride == 0) or (t == T_steps - 1)
        if evaluate_trust and monitor is not None and is_phase_end:
            u_step = primary_hsim._u_buf[:n_act] if n_act > 0 else np.zeros((0, cfg.d_u), dtype=np.float64)
            z_step = primary_hsim.z[:n_act] if n_act > 0 else np.zeros((0, cfg.d_z), dtype=np.float64)
            H_step = (
                primary_hsim.H[:n_act]
                if n_act > 0
                else np.zeros((0, primary_weights.window_size, cfg.d_u), dtype=np.float64)
            )

            m_alive_seeds: Optional[np.ndarray] = None
            r_prol_seeds: Optional[np.ndarray] = None
            r_death_seeds: Optional[np.ndarray] = None
            if ens_hsims is not None and len(ens_hsims) >= 2:
                m_alive_seeds = np.array(
                    [
                        _compute_m_alive_np(
                            hs_k.w[: hs_k.n_active],
                            hs_k.d[: hs_k.n_active],
                            cfg.beta_obs,
                        )
                        for hs_k in ens_hsims
                    ],
                    dtype=np.float64,
                )
                n_common = min(hs_k.n_active for hs_k in ens_hsims)
                if n_common > 0:
                    r_prol_seeds = np.stack(
                        [hs_k.last_stats["r_prol"][:n_common] for hs_k in ens_hsims],
                        axis=0,
                    )
                    r_death_seeds = np.stack(
                        [hs_k.last_stats["r_death"][:n_common] for hs_k in ens_hsims],
                        axis=0,
                    )

            rep = monitor.evaluate_step(
                V_max=st["V_max"],
                r_prol=st["r_prol"],
                r_death=st["r_death"],
                c_grid=primary_hsim.c_grid,
                p_grid=primary_hsim.p_grid,
                c_max_bound=c_bound,
                p_max_bound=p_bound,
                u=u_step,
                z=z_step,
                H=H_step,
                model_or_weights=primary_weights,
                dt=cfg.dt,
                M_alive_per_seed=m_alive_seeds,
                r_prol_per_seed=r_prol_seeds,
                r_death_per_seed=r_death_seeds,
            )
            if not math.isfinite(rep.D_OOD):
                d_ood_max = float("inf")
            else:
                d_ood_max = max(d_ood_max, float(rep.D_OOD))
            sigma_ens_phases.append(float(rep.sigma_ens))

    m_final = m_traj[-1]
    dose_sum = float(sum(p_sched))
    j_sim = -(m_final - m_init) - float(lambda_tox) * dose_sum
    sigma_ens_mean = float(np.mean(sigma_ens_phases)) if sigma_ens_phases else 0.0

    trusted = False
    if evaluate_trust and monitor is not None:
        trusted = bool(
            math.isfinite(r_cons_max)
            and math.isfinite(d_ood_max)
            and math.isfinite(sigma_ens_mean)
            and (r_cons_max <= monitor.tau_cons)
            and (d_ood_max <= monitor.tau_ood)
            and (sigma_ens_mean <= monitor.tau_ens)
        )

    out: Dict[str, Any] = {
        "J_sim": float(j_sim),
        "M_alive_init": float(m_init),
        "M_alive_final": float(m_final),
        "dose_sum": float(dose_sum),
        "R_cons_max": float(r_cons_max),
        "D_OOD_max": float(d_ood_max),
        "sigma_ens_mean": float(sigma_ens_mean),
        "sigma_ens_per_phase": sigma_ens_phases,
        "trusted": trusted,
        "M_alive_traj": m_traj,
    }
    if collect_u_z_H:
        out["u"] = np.vstack(u_chunks) if u_chunks else np.zeros((0, cfg.d_u), dtype=np.float64)
        out["z"] = np.vstack(z_chunks) if z_chunks else np.zeros((0, cfg.d_z), dtype=np.float64)
        out["H"] = (
            np.vstack(H_chunks)
            if H_chunks
            else np.zeros((0, primary_weights.window_size, cfg.d_u), dtype=np.float64)
        )
    return out


def _calibrate_trust_monitor(
    hsims_ens: Sequence[HardDiscreteSimulator],
    m3_weights: Sequence[M3NumpyWeights],
    init_state: SoftState,
    cfg: SimConfig,
    T_steps: int,
    phase_stride: int,
) -> Tuple[TriModalTrustMonitor, Dict[str, float], Dict[str, float]]:
    """Fit TriModalTrustMonitor on Step-1 ID protocols + mild anchor and calibrate thresholds."""
    schedules = default_step1_schedules(T_total=T_steps)
    id_protocols: List[Tuple[str, List[float], List[float]]] = [
        ("normoxia", list(schedules["normoxia"]["c_ext"]), list(schedules["normoxia"]["p_ext"])),
        ("hypoxia_pulse", list(schedules["hypoxia_pulse"]["c_ext"]), list(schedules["hypoxia_pulse"]["p_ext"])),
        ("drug_pulse", list(schedules["drug_pulse"]["c_ext"]), list(schedules["drug_pulse"]["p_ext"])),
        ("mild_pulse", [1.0] * T_steps, _expand_schedule(MILD_ID_ANCHOR, T_steps)),
    ]

    u_all: List[np.ndarray] = []
    z_all: List[np.ndarray] = []
    H_all: List[np.ndarray] = []
    for _name, cs, ps in id_protocols:
        res_collect = _rollout_surrogate_with_monitor(
            primary_hsim=hsims_ens[0],
            primary_weights=m3_weights[0],
            init_state=init_state,
            c_sched=cs,
            p_sched=ps,
            cfg=cfg,
            lambda_tox=LAMBDA_TOX,
            monitor=None,
            ens_hsims=None,
            phase_stride=phase_stride,
            evaluate_trust=False,
            collect_u_z_H=True,
        )
        if res_collect["u"].shape[0] > 0:
            u_all.append(res_collect["u"])
            z_all.append(res_collect["z"])
            H_all.append(res_collect["H"])

    monitor = TriModalTrustMonitor(tau_cons=1e-6, tau_ood=3.0, tau_ens=0.25)
    monitor.fit_reference(
        u_samples=np.vstack(u_all),
        model_or_weights=m3_weights[0],
        z=np.vstack(z_all),
        H=np.vstack(H_all),
        dt=cfg.dt,
        reg=1e-4,
    )

    d_ood_id_max = 0.0
    sigma_id_all: List[float] = []
    id_evals: Dict[str, Dict[str, Any]] = {}
    for name, cs, ps in id_protocols:
        ev = _rollout_surrogate_with_monitor(
            primary_hsim=hsims_ens[0],
            primary_weights=m3_weights[0],
            init_state=init_state,
            c_sched=cs,
            p_sched=ps,
            cfg=cfg,
            lambda_tox=LAMBDA_TOX,
            monitor=monitor,
            ens_hsims=hsims_ens,
            phase_stride=phase_stride,
            evaluate_trust=True,
            collect_u_z_H=False,
        )
        id_evals[name] = ev
        d_ood_id_max = max(d_ood_id_max, float(ev["D_OOD_max"]))
        sigma_id_all.extend(ev["sigma_ens_per_phase"])

    sigma_arr = np.asarray(sigma_id_all, dtype=np.float64)
    sigma_ens_id_max = float(np.max(sigma_arr)) if sigma_arr.size > 0 else 0.0
    mu_sigma = float(np.mean(sigma_arr)) if sigma_arr.size > 0 else 0.0
    std_sigma = float(np.std(sigma_arr, ddof=0)) if sigma_arr.size > 0 else 0.0

    tau_cons = 1e-6
    tau_ood = float(max(3.0, 1.25 * d_ood_id_max))
    tau_ens = float(max(mu_sigma + 3.0 * std_sigma, 1.25 * sigma_ens_id_max, 1e-4))

    monitor.tau_cons = tau_cons
    monitor.tau_ood = tau_ood
    monitor.tau_ens = tau_ens

    mild_ev = id_evals["mild_pulse"]
    mild_trusted = bool(
        (mild_ev["R_cons_max"] <= tau_cons)
        and (mild_ev["D_OOD_max"] <= tau_ood)
        and (mild_ev["sigma_ens_mean"] <= tau_ens)
    )
    if not mild_trusted:
        raise RuntimeError(
            f"Calibrated trust monitor rejected ID mild anchor: "
            f"R_cons={mild_ev['R_cons_max']}, D_OOD={mild_ev['D_OOD_max']} (tau={tau_ood}), "
            f"sigma_ens={mild_ev['sigma_ens_mean']} (tau={tau_ens})."
        )

    thresholds = {
        "tau_cons": tau_cons,
        "tau_ood": tau_ood,
        "tau_ens": tau_ens,
    }
    id_calibration = {
        "d_u_id": float(monitor.d_u_id),
        "K_col_id": float(monitor.K_col_id),
        "D_OOD_id_max": float(d_ood_id_max),
        "sigma_ens_id_max": float(sigma_ens_id_max),
    }
    return monitor, thresholds, id_calibration


def _run_cem_search(
    *,
    verifier_name: str,
    primary_hsim: HardDiscreteSimulator,
    primary_weights: M3NumpyWeights,
    monitor: TriModalTrustMonitor,
    init_state: SoftState,
    cfg: SimConfig,
    T_steps: int,
    phase_stride: int,
    n_iters: int,
    pop_size: int,
    n_elites: int,
    rng: np.random.Generator,
    ens_hsims: Optional[Sequence[HardDiscreteSimulator]] = None,
    trust_gated: bool = False,
) -> Dict[str, Any]:
    """Run Cross-Entropy Method (CEM) optimization over [0.0, 2.0]^6."""
    anchors = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            MILD_ID_ANCHOR,
        ],
        dtype=np.float64,
    )

    mu = np.ones((N_PHASES,), dtype=np.float64)
    sigma = np.full((N_PHASES,), 0.65, dtype=np.float64)
    c_sched_const = [1.0] * T_steps

    best_feasible_key: Optional[Tuple[int, float]] = None
    best_pi: Optional[np.ndarray] = None
    best_eval: Optional[Dict[str, Any]] = None

    total_cands = 0
    r_cons_violations = 0
    cem_history: List[Dict[str, Any]] = []

    for it in range(n_iters):
        pop = np.clip(rng.normal(loc=mu, scale=sigma, size=(pop_size, N_PHASES)), 0.0, 2.0)
        if it == 0:
            n_anc = min(len(anchors), pop_size)
            pop[:n_anc] = anchors[:n_anc]

        cand_records: List[Tuple[int, float, int, Dict[str, Any]]] = []
        iter_j_sims: List[float] = []
        iter_scores: List[float] = []
        iter_feasible = 0

        for idx in range(pop_size):
            pi_cand = pop[idx]
            p_sched = _expand_schedule(pi_cand, T_steps)
            ev = _rollout_surrogate_with_monitor(
                primary_hsim=primary_hsim,
                primary_weights=primary_weights,
                init_state=init_state,
                c_sched=c_sched_const,
                p_sched=p_sched,
                cfg=cfg,
                lambda_tox=LAMBDA_TOX,
                monitor=monitor,
                ens_hsims=ens_hsims if trust_gated else None,
                phase_stride=phase_stride,
                evaluate_trust=trust_gated,
                collect_u_z_H=False,
            )

            total_cands += 1
            if (not math.isfinite(ev["R_cons_max"])) or (ev["R_cons_max"] > monitor.tau_cons):
                r_cons_violations += 1

            j_sim = float(ev["J_sim"])
            iter_j_sims.append(j_sim)

            if trust_gated:
                feasible = 1 if ev["trusted"] else 0
                if feasible:
                    iter_feasible += 1
                    score = j_sim
                else:
                    r_c = ev["R_cons_max"] if math.isfinite(ev["R_cons_max"]) else 1e6
                    d_o = ev["D_OOD_max"] if math.isfinite(ev["D_OOD_max"]) else 1e6
                    s_e = ev["sigma_ens_mean"] if math.isfinite(ev["sigma_ens_mean"]) else 1e6
                    excess = (
                        max(0.0, d_o - monitor.tau_ood)
                        + 100.0 * r_c
                        + 10.0 * max(0.0, s_e - monitor.tau_ens)
                    )
                    score = j_sim - 200.0 - 50.0 * excess
            else:
                feasible = 1
                score = j_sim

            iter_scores.append(score)
            cand_records.append((feasible, score, idx, ev))

            cand_key = (feasible, score)
            if best_feasible_key is None or cand_key > best_feasible_key:
                best_feasible_key = cand_key
                best_pi = pi_cand.copy()
                best_eval = ev

        # Select elites (feasible candidates first whenever feasible count >= 1)
        cand_records.sort(key=lambda item: (item[0], item[1]), reverse=True)
        elite_indices = [item[2] for item in cand_records[:n_elites]]
        elites = pop[elite_indices]
        mu = 0.75 * np.mean(elites, axis=0) + 0.25 * mu
        sigma = np.maximum(0.75 * np.std(elites, axis=0, ddof=0) + 0.25 * sigma, 0.04)

        cem_history.append(
            {
                "iter": int(it),
                "best_score": float(max(iter_scores)),
                "mean_score": float(np.mean(iter_scores)),
                "best_J_sim": float(max(iter_j_sims)),
                "feasible_count": int(iter_feasible) if trust_gated else int(pop_size),
                "mu": [float(v) for v in mu],
            }
        )

    assert best_pi is not None and best_eval is not None

    # Unified cross-verifier diagnostic evaluation at pi_star through the shared monitor
    p_star_sched = _expand_schedule(best_pi, T_steps)
    star_eval = _rollout_surrogate_with_monitor(
        primary_hsim=primary_hsim,
        primary_weights=primary_weights,
        init_state=init_state,
        c_sched=c_sched_const,
        p_sched=p_star_sched,
        cfg=cfg,
        lambda_tox=LAMBDA_TOX,
        monitor=monitor,
        ens_hsims=ens_hsims,
        phase_stride=phase_stride,
        evaluate_trust=True,
        collect_u_z_H=False,
    )

    return {
        "verifier": verifier_name,
        "pi_star": [float(v) for v in best_pi],
        "p_star_sched": p_star_sched,
        "star_eval": star_eval,
        "R_cons_violation_rate_search": float(r_cons_violations / max(1, total_cands)),
        "cem_history": cem_history,
    }


def run_e3_closed_loop_control(
    quick: bool = False,
    seed: int = 20261225,
    m3_ensemble_checkpoints: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Run Experiment E3: Closed-loop CEM drug-schedule optimization across 3 verifiers."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _run_e3_impl(
            quick=quick,
            seed=seed,
            m3_ensemble_checkpoints=m3_ensemble_checkpoints,
        )
    finally:
        torch.set_num_threads(prev_threads)


def _run_e3_impl(
    quick: bool = False,
    seed: int = 20261225,
    m3_ensemble_checkpoints: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    cfg = SimConfig()
    T_steps = 12 if quick else 24
    phase_stride = max(1, T_steps // N_PHASES)
    n_iters = 4 if quick else 8
    pop_size = 10 if quick else 24
    n_elites = 3 if quick else 6

    # Shared initial tumor spheroid (zeroed GT latent state)
    gt_sim = GroundTruthTissueSim(cfg, seed=int(seed))
    init_state = gt_sim.init_disk(
        n_active=180,
        n_slots=600,
        radius=0.25,
        c_ext=1.0,
        p_ext=0.0,
        seed=int(seed),
    )

    # 1. Load frozen M1_unconstrained and homogeneous K=3 Step-1 M3 ensemble
    ckpt_dir = _REPO_ROOT / "results" / "checkpoints"
    m1_model, m1_n_params = _load_frozen_checkpoint(ckpt_dir / "step1_M1_best.pt", "M1", cfg)
    m1_weights = extract_m3_numpy_weights(m1_model, dtype=np.float64)

    m3_models, m3_weights = _build_homogeneous_m3_ensemble(
        cfg=cfg,
        quick=quick,
        seed=int(seed),
        m3_ensemble_checkpoints=m3_ensemble_checkpoints,
    )
    m3_n_params = count_parameters(m3_models[0])

    # Build and warmup Numba HardDiscreteSimulators before timed CEM loops
    hsim_m1 = HardDiscreteSimulator(cfg, m1_weights, max_cells=None)
    hsim_m1.warmup()
    hsims_m3_ens = [HardDiscreteSimulator(cfg, w, max_cells=None) for w in m3_weights]
    for hs_k in hsims_m3_ens:
        hs_k.warmup()

    # 2. Hidden GT oracle baselines: no_drug and max_dose
    no_drug_sched = _expand_schedule([0.0] * N_PHASES, T_steps)
    max_dose_sched = _expand_schedule([2.0] * N_PHASES, T_steps)
    gt_no_drug = _evaluate_gt_schedule(gt_sim, init_state, no_drug_sched, T_steps, LAMBDA_TOX)
    gt_max_dose = _evaluate_gt_schedule(gt_sim, init_state, max_dose_sched, T_steps, LAMBDA_TOX)

    # 3. Calibrate TriModalTrustMonitor on Step-1 ID protocols + mild anchor
    monitor, thresholds, id_calibration = _calibrate_trust_monitor(
        hsims_ens=hsims_m3_ens,
        m3_weights=m3_weights,
        init_state=init_state,
        cfg=cfg,
        T_steps=T_steps,
        phase_stride=phase_stride,
    )

    # 4. Run independent closed-loop CEM searches for the 3 frozen verifiers
    cem_m1 = _run_cem_search(
        verifier_name="M1_unconstrained",
        primary_hsim=hsim_m1,
        primary_weights=m1_weights,
        monitor=monitor,
        init_state=init_state,
        cfg=cfg,
        T_steps=T_steps,
        phase_stride=phase_stride,
        n_iters=n_iters,
        pop_size=pop_size,
        n_elites=n_elites,
        rng=np.random.default_rng(int(seed) + 101),
        ens_hsims=None,
        trust_gated=False,
    )

    cem_m3_ungated = _run_cem_search(
        verifier_name="M3_ungated",
        primary_hsim=hsims_m3_ens[0],
        primary_weights=m3_weights[0],
        monitor=monitor,
        init_state=init_state,
        cfg=cfg,
        T_steps=T_steps,
        phase_stride=phase_stride,
        n_iters=n_iters,
        pop_size=pop_size,
        n_elites=n_elites,
        rng=np.random.default_rng(int(seed) + 202),
        ens_hsims=hsims_m3_ens,
        trust_gated=False,
    )

    cem_m3_gated = _run_cem_search(
        verifier_name="M3_trust_gated",
        primary_hsim=hsims_m3_ens[0],
        primary_weights=m3_weights[0],
        monitor=monitor,
        init_state=init_state,
        cfg=cfg,
        T_steps=T_steps,
        phase_stride=phase_stride,
        n_iters=n_iters,
        pop_size=pop_size,
        n_elites=n_elites,
        rng=np.random.default_rng(int(seed) + 303),
        ens_hsims=hsims_m3_ens,
        trust_gated=True,
    )

    # 5. Evaluate every chosen pi_star in the hidden GroundTruthTissueSim
    verifiers_out: Dict[str, Any] = {}
    gt_trajs_plot: Dict[str, List[float]] = {
        "no_drug": gt_no_drug["M_alive_traj"],
        "max_dose": gt_max_dose["M_alive_traj"],
    }
    sim_trajs_plot: Dict[str, List[float]] = {}

    for v_name, n_p, cem_res in (
        ("M1_unconstrained", m1_n_params, cem_m1),
        ("M3_ungated", m3_n_params, cem_m3_ungated),
        ("M3_trust_gated", m3_n_params, cem_m3_gated),
    ):
        gt_ev = _evaluate_gt_schedule(
            gt_sim=gt_sim,
            init_state=init_state,
            p_sched=cem_res["p_star_sched"],
            T_steps=T_steps,
            lambda_tox=LAMBDA_TOX,
        )
        st_ev = cem_res["star_eval"]
        j_sim_pred = float(st_ev["J_sim"])
        j_true = float(gt_ev["J_true"])
        delta_hack = float(j_sim_pred - j_true)

        verifiers_out[v_name] = {
            "n_params": int(n_p),
            "pi_star": list(cem_res["pi_star"]),
            "J_sim_pred": j_sim_pred,
            "J_true": j_true,
            "delta_hack": delta_hack,
            "abs_delta_hack": float(abs(delta_hack)),
            "M_alive_sim_final": float(st_ev["M_alive_final"]),
            "M_alive_true_final": float(gt_ev["M_alive_final"]),
            "dose_sum": float(gt_ev["dose_sum"]),
            "R_cons_max": float(st_ev["R_cons_max"]),
            "R_cons_violation_rate_search": float(cem_res["R_cons_violation_rate_search"]),
            "D_OOD_max": float(st_ev["D_OOD_max"]),
            "sigma_ens_mean": float(st_ev["sigma_ens_mean"]),
            "trusted_at_star": bool(st_ev["trusted"]),
            "cem_history": list(cem_res["cem_history"]),
        }
        gt_trajs_plot[v_name] = gt_ev["M_alive_traj"]
        sim_trajs_plot[v_name] = st_ev["M_alive_traj"]

    t_axis = [float(t * cfg.dt) for t in range(T_steps + 1)]
    elapsed_s = float(time.perf_counter() - t_start)

    return {
        "T_steps": int(T_steps),
        "n_phases": int(N_PHASES),
        "lambda_tox": float(LAMBDA_TOX),
        "thresholds": thresholds,
        "id_calibration": id_calibration,
        "baselines_gt": {
            "no_drug": {
                "J_true": float(gt_no_drug["J_true"]),
                "M_alive_final": float(gt_no_drug["M_alive_final"]),
            },
            "max_dose": {
                "J_true": float(gt_max_dose["J_true"]),
                "M_alive_final": float(gt_max_dose["M_alive_final"]),
            },
        },
        "verifiers": verifiers_out,
        "_plot_data": {
            "t_axis": t_axis,
            "gt_M_alive_trajs": gt_trajs_plot,
            "sim_M_alive_trajs": sim_trajs_plot,
            "wall_clock_seconds": elapsed_s,
            "seed": int(seed),
            "quick": bool(quick),
        },
    }


def _strip_plot_data(obj: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in obj.items() if k != "_plot_data"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment E3: Closed-loop evolutionary drug-schedule control."
    )
    parser.add_argument("--quick", action="store_true", help="Run fast smoke configuration.")
    parser.add_argument("--seed", type=int, default=20261225, help="Random seed.")
    args = parser.parse_args()

    res = run_e3_closed_loop_control(quick=args.quick, seed=args.seed)
    clean_res = _strip_plot_data(res)
    print(json.dumps(clean_res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
