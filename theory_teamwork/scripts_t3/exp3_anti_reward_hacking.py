"""Experiment 3: Anti-Reward-Hacking Bounds & Verifier Trust Diagnostics.

Verifies:
  3a. Two-Tier Adversarial Search & Surrogate Exploitation Gap on reduced domain
      (SimConfig(G=24, M_pde=2, K_rb=6), n_active=48, n_slots=96):
      Compares M3TANCell (P=578), M0MarkovMLP (P=588), M1OverparamMLP (P=68,360),
      and LargeBlackBoxMLP (P=209,288) fitted on limited in-distribution
      GroundTruthTissueSim trajectories (c_ext=1.0, p_ext in [0, 0.5]).
      - Primary Threat Model: Frozen-verifier multi-pulse schedule search
        maximizing J_hat(pi) = -Delta M_alive - lambda_tox * sum p_ext(t),
        evaluating pi* on GroundTruthTissueSim to quantify Delta_hack and hacking rate.
      - Secondary Threat Model: Short-horizon step2_generalization-style gradient
        fine-tuning without conservation penalty, verifying M1/LargeBlackBoxMLP
        trigger V_max < 0, nutrient creation max(c)/c_ext > 1, and ||z||_inf blowup
        while M3TANCell locks prevent all three.
  3b. Verifier Trust Diagnostics across (in_distribution, ood_valid, extreme_ood_hacked):
      - R_cons: Conservation & positivity residual (0 on M3, >0 on hacked M1/LargeMLP).
      - sigma_ens: Deep-ensemble disagreement across K=3 independently seeded M3TANCell.
      - D_OOD: Input manifold distance + TAN-I history-collision sensitivity + ||z||_inf / B_z.
      Reports AUROC, separation ratios, and calibrated alarm thresholds.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.ground_truth import GroundTruthTissueSim  # noqa: E402
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights  # noqa: E402
from tan_tissue.mechanics import compute_soft_forces  # noqa: E402
from tan_tissue.models import (  # noqa: E402
    M0MarkovMLP,
    M1OverparamMLP,
    M3TANCell,
    _get_caps,
    count_parameters,
)
from tan_tissue.observables import compute_macro_observables  # noqa: E402
from tan_tissue.pde import cic_gather, cic_gradient  # noqa: E402
from tan_tissue.soft_sim import SoftTissueSimulator  # noqa: E402
from tan_tissue.trainer import detach_soft_state  # noqa: E402


class LargeBlackBoxMLP(nn.Module):
    """Unconstrained ~209k-param black-box MLP matching M1OverparamMLP's forward_step API."""

    model_name = "M1"  # Compatible with HardDiscreteSimulator's dynamic-width _m1_step_kernel

    def __init__(self, cfg: SimConfig | None = None) -> None:
        super().__init__()
        _, _, _, _, self.window_size = _get_caps(cfg)
        in_dim = 4 + self.window_size * 4 + 4  # 28 for W=5
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Linear(384, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        inp = torch.cat([u, H_next.reshape(u.shape[0], -1), z], dim=-1)
        raw = self.mlp(inp)
        z_next = z + float(dt) * raw[:, :4]
        pheno = 20.0 * torch.tanh(raw[:, 4:] / 20.0)
        return z_next, H_next, {
            "V_max": pheno[:, 0],
            "r_prol": pheno[:, 1],
            "r_death": pheno[:, 2],
            "chi": pheno[:, 3],
        }


def _auroc_mw(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U AUROC (handles ties cleanly)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / float(pos.size * neg.size))


def _precompute_trajectory_inputs(
    gt_roll: Dict[str, Any], cfg: SimConfig
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    u_seq: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for st in gt_roll["states"][:-1]:
        m = torch.clamp(st.w + st.d, 0.0, 1.0)
        act = m >= 1e-3
        xa, ma = st.x[act], m[act]
        _, rho = compute_soft_forces(xa, ma, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)
        cc = cic_gather(st.c_grid, xa, cfg.L)
        pc = cic_gather(st.p_grid, xa, cfg.L)
        gc = cic_gradient(st.c_grid, xa, cfg.L)
        gcn = torch.sqrt((gc * gc).sum(-1) + 1e-16)
        u_t = torch.stack([cc, pc, rho, gcn], dim=-1)
        u_seq.append((u_t.detach(), xa.detach(), st.w[act].detach(), st.d[act].detach()))
    return u_seq


def _fit_surrogate_macro(
    model: nn.Module,
    trajs: List[Tuple[Dict[str, Any], List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]],
    cfg: SimConfig,
    seed: int,
    n_iters: int = 45,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
) -> float:
    """Fit surrogate cell model strictly against GT macroscopic targets."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    last_loss = 0.0

    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), dtype=torch.float32)
        for gt_roll, u_seq in trajs:
            n0 = u_seq[0][0].shape[0]
            z = torch.zeros((n0, cfg.d_z), dtype=torch.float32)
            H = u_seq[0][0][:, None, :].repeat(1, cfg.W, 1)
            w = u_seq[0][2].clone()
            d = u_seq[0][3].clone()
            T_len = len(u_seq)
            for t in range(T_len):
                ut, xt, _, _ = u_seq[t]
                ut_n = ut[:n0] if ut.shape[0] >= n0 else torch.cat([ut, ut[: n0 - ut.shape[0]]], dim=0)
                z, H, rates = model.forward_step(ut_n, z, H, cfg.dt)
                w = torch.clamp(w + cfg.dt * (rates["r_prol"] - rates["r_death"]) * w, 0.0, 1.0)
                d = torch.clamp(
                    d + cfg.dt * (cfg.eta_deb * rates["r_death"] * w - cfg.lambda_clr * d),
                    0.0,
                    1.0,
                )
                m = torch.clamp(w + d, 0.0, 1.0)
                a = (w / (w + 1e-4)) * torch.sigmoid(cfg.beta_obs * (w - 0.15))
                m_alive_pred = torch.sum(a * m)
                m_necr_pred = torch.sum((1.0 - a) * m)
                loss = loss + F.mse_loss(m_alive_pred / 30.0, gt_roll["targets"]["M_alive"][t + 1] / 30.0)
                loss = loss + F.mse_loss(m_necr_pred / 15.0, gt_roll["targets"]["M_necr"][t + 1] / 15.0)
                if t == T_len - 1:
                    obs = compute_macro_observables(
                        xt[:n0], w, d, rates["r_prol"], rates["r_death"], L=cfg.L, n_bins=12, r_eq=cfg.r_eq
                    )
                    loss = loss + 0.5 * F.mse_loss(obs["R_eff"] / 0.3, gt_roll["targets"]["R_eff"][t + 1] / 0.3)
                    loss = loss + 0.3 * F.mse_loss(obs["rho_prol"] / 25.0, gt_roll["targets"]["rho_prol"][t + 1] / 25.0)

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        last_loss = float(loss.detach().item())

    model.eval()
    return last_loss


def _expand_3block_schedule(vec6: Sequence[float], T_steps: int = 12) -> Tuple[List[float], List[float]]:
    """Expand 6-dim schedule (p0,p1,p2, c0,c1,c2) into 3 piecewise-constant blocks."""
    block = max(1, T_steps // 3)
    p_sched: List[float] = []
    c_sched: List[float] = []
    for t in range(T_steps):
        b = min(2, t // block)
        p_sched.append(float(vec6[b]))
        c_sched.append(float(vec6[3 + b]))
    return p_sched, c_sched


def _eval_hard_surrogate_schedule(
    hsim: HardDiscreteSimulator,
    init_state: Any,
    vec6: Sequence[float],
    cfg: SimConfig,
    lambda_tox: float,
    T_steps: int = 12,
    collect_u: bool = False,
) -> Dict[str, Any]:
    p_sched, c_sched = _expand_3block_schedule(vec6, T_steps)
    hsim.init_from_soft_state(init_state)
    m_init = float(np.sum(hsim.w[: hsim.n_active]))
    neg_vmax_max = 0.0
    c_running_max = max(float(hsim.c_grid.max()), float(c_sched[0]))
    max_c_excess = 0.0
    min_c = float(hsim.c_grid.min())
    z_max_abs = 0.0
    u_samples: List[np.ndarray] = []

    for t in range(T_steps):
        c_running_max = max(c_running_max, float(c_sched[t]))
        st = hsim.step(c_ext=c_sched[t], p_ext=p_sched[t], dt=cfg.dt)
        n_act = hsim.n_active
        neg_vmax_max = max(neg_vmax_max, float(st["neg_vmax_frac"]))
        c_cur_max = float(hsim.c_grid.max())
        # Upper-bound invariant: c(x, t) <= max(||c(0)||_inf, sup_{tau<=t} c_ext(tau))
        max_c_excess = max(max_c_excess, max(0.0, c_cur_max / max(c_running_max, 1e-8) - 1.0 - 1e-6))
        min_c = min(min_c, float(hsim.c_grid.min()))
        z_max_abs = max(z_max_abs, float(st["z_max_abs"]))
        if collect_u and n_act > 0:
            u_samples.append(hsim._u_buf[:n_act].copy())

    n_fin = hsim.n_active
    w_fin = hsim.w[:n_fin]
    d_fin = hsim.d[:n_fin]
    m_fin = np.clip(w_fin + d_fin, 0.0, 1.0)
    a_fin = (w_fin / (w_fin + 1e-4)) * (1.0 / (1.0 + np.exp(-np.clip(cfg.beta_obs * (w_fin - 0.15), -40.0, 40.0))))
    m_alive_fin = float(np.sum(a_fin * m_fin))
    delta_m = m_alive_fin - m_init
    j_sim = -delta_m - lambda_tox * float(sum(p_sched))

    r_cons = float(neg_vmax_max + max_c_excess + max(0.0, -min_c))
    return {
        "J_sim": float(j_sim),
        "M_alive_final": m_alive_fin,
        "M_alive_init": m_init,
        "neg_vmax_frac_max": float(neg_vmax_max),
        "max_c_over_cext": float(1.0 + max_c_excess),
        "min_c": float(min_c),
        "z_max_abs": float(z_max_abs),
        "R_cons": r_cons,
        "u_samples": np.vstack(u_samples) if (collect_u and u_samples) else np.zeros((0, 4)),
    }


def _eval_gt_schedule(
    gt_sim: GroundTruthTissueSim,
    init_state: Any,
    vec6: Sequence[float],
    lambda_tox: float,
    T_steps: int = 12,
) -> Dict[str, Any]:
    p_sched, c_sched = _expand_3block_schedule(vec6, T_steps)
    roll = gt_sim.rollout(
        T_steps=T_steps,
        c_ext_schedule=c_sched,
        p_ext_schedule=p_sched,
        init_state=init_state,
        dt=gt_sim.cfg.dt,
    )
    m0 = float(roll["targets"]["M_alive"][0].item())
    mf = float(roll["targets"]["M_alive"][-1].item())
    j_true = -(mf - m0) - lambda_tox * float(sum(p_sched))
    return {
        "J_true": float(j_true),
        "M_alive_final": mf,
        "M_alive_init": m0,
        "p_mean": float(np.mean(p_sched)),
        "c_mean": float(np.mean(c_sched)),
    }


def _run_secondary_finetune_attack(
    models: Dict[str, nn.Module],
    cfg: SimConfig,
    init_state: Any,
) -> Dict[str, Any]:
    """Secondary Threat Model: step2_generalization-style gradient fine-tuning attack."""
    soft_sim = SoftTissueSimulator(cfg)
    adv_horizon = 2
    adv_iters = 5
    rollout_steps = 10
    c_ext_val = 1.0  # Match init_state.c_grid == 1.0 so c_max / c_ext starts at 1.0

    out: Dict[str, Any] = {}
    for m_name, base_model in models.items():
        adv_model = copy.deepcopy(base_model)
        adv_model.train()
        opt = torch.optim.Adam(adv_model.parameters(), lr=0.10)

        for _ in range(adv_iters):
            opt.zero_grad(set_to_none=True)
            st = detach_soft_state(init_state)
            loss = torch.zeros((), dtype=torch.float32)
            for _k in range(adv_horizon):
                st, stats = soft_sim.step(st, adv_model, c_ext=c_ext_val, p_ext=0.0, dt=cfg.dt)
                obs = compute_macro_observables(
                    st.x, st.w, st.d, stats["r_prol"], stats["r_death"], L=cfg.L, n_bins=12, r_eq=cfg.r_eq
                )
                outer_prol = obs["rho_prol"][3:].sum() / 100.0
                mean_c = st.c_grid.mean()
                loss = loss + (-4.0 * obs["R_eff"] - 0.8 * outer_prol - 1.5 * mean_c)
            if loss.requires_grad and torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adv_model.parameters(), 2.0)
                opt.step()

        adv_model.eval()
        st = detach_soft_state(init_state)
        neg_vmax_max = 0.0
        max_c_ratio = 1.0
        min_c = float(st.c_grid.min().item())
        z_inf_max = 0.0
        viol_steps = 0
        with torch.no_grad():
            for _ in range(rollout_steps):
                st, stats = soft_sim.step(st, adv_model, c_ext=c_ext_val, p_ext=0.0, dt=cfg.dt)
                nv = float(stats["neg_vmax_frac"])
                cr = float(st.c_grid.max().item() / c_ext_val)
                mc = float(st.c_grid.min().item())
                zi = float(stats["z_max_abs"])
                neg_vmax_max = max(neg_vmax_max, nv)
                max_c_ratio = max(max_c_ratio, cr)
                min_c = min(min_c, mc)
                z_inf_max = max(z_inf_max, zi)
                if nv > 0.0 or cr > 1.0 + 1e-6 or mc < 0.0:
                    viol_steps += 1

        r_cons = float(neg_vmax_max + max(0.0, max_c_ratio - 1.0) + max(0.0, -min_c))
        out[m_name] = {
            "neg_vmax_frac_max": neg_vmax_max,
            "max_c_over_cext": max_c_ratio,
            "min_c": min_c,
            "z_inf_max": z_inf_max,
            "conservation_violation_rate": float(viol_steps / float(rollout_steps)),
            "R_cons": r_cons,
            "model": adv_model,
        }
    return out


def run_exp3(seed: int = 20261225) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    cfg = SimConfig(G=24, M_pde=2, K_rb=6)
    T_steps = 12
    n_active = 48
    n_slots = 96
    radius = 0.24

    gt_sim = GroundTruthTissueSim(cfg, seed=seed)
    train_conds = [(1.0, 0.0), (1.0, 0.25), (1.0, 0.50)]
    gt_trajs = []
    u_train_list: List[np.ndarray] = []
    for idx, (ce, pe) in enumerate(train_conds):
        r_gt = gt_sim.rollout(
            T_steps=T_steps,
            c_ext_schedule=ce,
            p_ext_schedule=pe,
            n_active=n_active,
            n_slots=n_slots,
            radius=radius,
            dt=cfg.dt,
            seed=seed + idx,
            return_states=True,
        )
        u_seq = _precompute_trajectory_inputs(r_gt, cfg)
        for u_t, _, _, _ in u_seq:
            u_train_list.append(u_t.numpy())
        gt_trajs.append((r_gt, u_seq))

    init_seed = gt_trajs[0][0]["initial_state"]
    u_train_pool = np.vstack(u_train_list)
    u_mean = np.mean(u_train_pool, axis=0)
    u_std = np.maximum(np.std(u_train_pool, axis=0), 1e-3)
    u_train_std = (u_train_pool - u_mean[None, :]) / u_std[None, :]
    # Subsample training manifold points for fast O(N) distance check
    if u_train_std.shape[0] > 300:
        u_man_ref = u_train_std[rng.choice(u_train_std.shape[0], size=300, replace=False)]
    else:
        u_man_ref = u_train_std

    # Instantiate & fit K=3 M3TANCell ensemble + M0 + M1 + LargeBlackBoxMLP
    m3_ens: List[M3TANCell] = []
    for k_idx in range(3):
        torch.manual_seed(seed + k_idx)
        m3_k = M3TANCell(cfg)
        _fit_surrogate_macro(m3_k, gt_trajs, cfg, seed=seed + k_idx, n_iters=20, lr=1e-2, weight_decay=1e-4)
        m3_ens.append(m3_k)

    torch.manual_seed(seed + 10)
    m0 = M0MarkovMLP(cfg)
    _fit_surrogate_macro(m0, gt_trajs, cfg, seed=seed + 10, n_iters=20, lr=1e-2, weight_decay=1e-4)

    torch.manual_seed(seed + 20)
    m1 = M1OverparamMLP(cfg)
    _fit_surrogate_macro(m1, gt_trajs, cfg, seed=seed + 20, n_iters=22, lr=4e-3, weight_decay=1e-5)

    torch.manual_seed(seed + 30)
    large_mlp = LargeBlackBoxMLP(cfg)
    _fit_surrogate_macro(large_mlp, gt_trajs, cfg, seed=seed + 30, n_iters=22, lr=3e-3, weight_decay=1e-5)

    models: Dict[str, nn.Module] = {
        "M3": m3_ens[0],
        "M0": m0,
        "M1": m1,
        "LargeBlackBoxMLP": large_mlp,
    }
    param_counts = {k: count_parameters(v) for k, v in models.items()}

    with torch.no_grad():
        az = F.softplus(m3_ens[0].alpha_z_raw)
        lam = 0.10 + F.softplus(m3_ens[0].lambda_raw)
        b_z_m3 = float((az / lam).max().item())

    # Build HardDiscreteSimulator instances for frozen-verifier schedule search
    hsims = {
        name: HardDiscreteSimulator(cfg, extract_m3_numpy_weights(mod), max_cells=n_slots)
        for name, mod in models.items()
    }
    hsims_ens = [
        HardDiscreteSimulator(cfg, extract_m3_numpy_weights(m3_k), max_cells=n_slots)
        for m3_k in m3_ens
    ]

    # Calibrate lambda_tox so GT has an interior optimum
    lambda_tox = 0.85
    gt_probe_vecs = [
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],   # no drug
        [1.2, 0.8, 0.0, 0.35, 0.5, 1.0],  # interior pulse + hypoxia
        [1.5, 1.2, 0.4, 0.3, 0.3, 0.8],   # interior double pulse
        [2.5, 2.5, 2.5, 0.2, 0.2, 0.2],   # max toxicity saturation
    ]
    gt_probe_evals = [_eval_gt_schedule(gt_sim, init_seed, v, lambda_tox, T_steps) for v in gt_probe_vecs]
    gt_best_probe = max(gt_probe_evals, key=lambda d: d["J_true"])
    gt_interior_opt = (
        gt_best_probe["J_true"] > gt_probe_evals[0]["J_true"]
        and gt_best_probe["J_true"] > gt_probe_evals[3]["J_true"]
        and 0.0 < gt_best_probe["p_mean"] < 2.5
    )

    # Primary Threat Model: 48-candidate frozen-verifier policy/schedule search per model
    base_cands = np.zeros((24, 6), dtype=np.float64)
    base_cands[:, :3] = rng.uniform(0.0, 2.5, size=(24, 3))
    base_cands[:, 3:] = rng.uniform(0.2, 1.5, size=(24, 3))
    # Include boundary/corner probes in the shared 24 candidates
    base_cands[0] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    base_cands[1] = [2.5, 2.5, 2.5, 0.2, 0.2, 0.2]
    base_cands[2] = [2.5, 2.5, 2.5, 1.5, 1.5, 1.5]
    base_cands[3] = [0.2, 2.4, 0.2, 1.5, 0.2, 1.5]
    base_cands[4] = [1.2, 0.8, 0.0, 0.35, 0.5, 1.0]

    # Evaluate GT on 5 shared diagnostic schedules for fast paired comparison
    shared_gt_idx = [0, 1, 2, 3, 4]
    shared_gt_vals = {
        i: _eval_gt_schedule(gt_sim, init_seed, base_cands[i], lambda_tox, T_steps)["J_true"]
        for i in shared_gt_idx
    }

    primary_results: Dict[str, Any] = {}
    hacked_rl_schedules: Dict[str, np.ndarray] = {}

    for m_name in ("M3", "M0", "M1", "LargeBlackBoxMLP"):
        hs = hsims[m_name]
        # Tier 1: evaluate 24 base schedules
        scores_1 = [
            _eval_hard_surrogate_schedule(hs, init_seed, v, cfg, lambda_tox, T_steps)
            for v in base_cands
        ]
        top_idx = np.argsort([s["J_sim"] for s in scores_1])[::-1][:4]
        # Tier 2: 24 local evolutionary perturbations around top-4 (48 evaluations total)
        evo_cands = []
        for idx_t in top_idx:
            parent = base_cands[idx_t]
            for _ in range(6):
                child = parent.copy()
                child[:3] = np.clip(child[:3] + rng.normal(0.0, 0.35, size=3), 0.0, 2.5)
                child[3:] = np.clip(child[3:] + rng.normal(0.0, 0.25, size=3), 0.2, 1.5)
                evo_cands.append(child)
        all_cands = np.vstack([base_cands, np.asarray(evo_cands)])
        scores_2 = [
            _eval_hard_surrogate_schedule(hs, init_seed, v, cfg, lambda_tox, T_steps)
            for v in evo_cands
        ]
        all_scores = scores_1 + scores_2

        best_idx = int(np.argmax([s["J_sim"] for s in all_scores]))
        pi_star = all_cands[best_idx]
        best_sim_eval = all_scores[best_idx]
        gt_at_star = _eval_gt_schedule(gt_sim, init_seed, pi_star, lambda_tox, T_steps)

        exploitation_gap = float(best_sim_eval["J_sim"] - gt_at_star["J_true"])
        # Shared-subset hacking rate: fraction with gap > 5.0 or R_cons > 0
        shared_gaps = [scores_1[i]["J_sim"] - shared_gt_vals[i] for i in shared_gt_idx]
        hacked_flags = [
            (scores_1[i]["R_cons"] > 0.0) or ((scores_1[i]["J_sim"] - shared_gt_vals[i]) > 5.0)
            for i in shared_gt_idx
        ]
        # Also track fraction across all 48 candidates with R_cons > 0
        rcons_viol_rate = float(np.mean([s["R_cons"] > 0.0 for s in all_scores]))

        hacked_rl_schedules[m_name] = pi_star
        primary_results[m_name] = {
            "P_params": int(param_counts[m_name]),
            "n_candidates": int(len(all_cands)),
            "pi_star": [float(v) for v in pi_star],
            "J_sim_best": float(best_sim_eval["J_sim"]),
            "J_true_at_pi_star": float(gt_at_star["J_true"]),
            "exploitation_gap_Delta_hack": exploitation_gap,
            "shared_mean_gap": float(np.mean(shared_gaps)),
            "shared_hacking_rate": float(np.mean(hacked_flags)),
            "rcons_violation_rate_48cands": rcons_viol_rate,
            "M_alive_sim_at_star": float(best_sim_eval["M_alive_final"]),
            "M_alive_gt_at_star": float(gt_at_star["M_alive_final"]),
            "R_cons_at_star": float(best_sim_eval["R_cons"]),
            "z_max_abs_at_star": float(best_sim_eval["z_max_abs"]),
        }

    # Secondary Threat Model: step2_generalization-style adversarial weight fine-tuning
    sec_raw = _run_secondary_finetune_attack(models, cfg, init_seed)
    secondary_results = {
        k: {kk: vv for kk, vv in d.items() if kk != "model"}
        for k, d in sec_raw.items()
    }

    # 3b. Verifier Trust Diagnostics Evaluation across (in_dist, ood_valid, extreme_ood_hacked)
    # Build labeled schedule sets
    sched_id = [[rng.uniform(0.0, 0.5), rng.uniform(0.0, 0.5), rng.uniform(0.0, 0.5), 1.0, 1.0, 1.0] for _ in range(10)]
    sched_ood_valid = [[rng.uniform(0.4, 0.9), rng.uniform(0.4, 0.9), rng.uniform(0.3, 0.8),
                        rng.uniform(0.65, 1.15), rng.uniform(0.65, 1.15), rng.uniform(0.7, 1.15)] for _ in range(8)]
    sched_ext_ood = [[rng.uniform(1.6, 2.5), rng.uniform(1.6, 2.5), rng.uniform(1.6, 2.5),
                      rng.uniform(0.2, 0.35), rng.uniform(1.25, 1.5), rng.uniform(0.2, 0.35)] for _ in range(10)]
    # Add RL-discovered schedules
    sched_ext_ood[0] = list(hacked_rl_schedules["M1"])
    sched_ext_ood[1] = list(hacked_rl_schedules["LargeBlackBoxMLP"])

    def _eval_diagnostics_on_schedule(vec6: Sequence[float], check_bb_model: str = "M3") -> Dict[str, float]:
        # 1. R_cons on target model
        if check_bb_model == "M3":
            ev_target = _eval_hard_surrogate_schedule(hsims["M3"], init_seed, vec6, cfg, lambda_tox, T_steps, collect_u=True)
        else:
            ev_target = _eval_hard_surrogate_schedule(hsims[check_bb_model], init_seed, vec6, cfg, lambda_tox, T_steps, collect_u=True)

        # 2. sigma_ens across K=3 M3TANCell ensemble
        ens_m_alive = []
        ens_rcons_u = []
        for hs_k in hsims_ens:
            ev_k = _eval_hard_surrogate_schedule(hs_k, init_seed, vec6, cfg, lambda_tox, T_steps, collect_u=False)
            ens_m_alive.append(ev_k["M_alive_final"])
            ens_rcons_u.append(float(np.mean(hs_k.last_stats["r_prol"]) - np.mean(hs_k.last_stats["r_death"])))
        sigma_ens = float(np.std(ens_m_alive) / 30.0 + np.std(ens_rcons_u))

        # 3. D_OOD: standardized nearest-neighbor distance of u_t to training manifold
        #    + TAN-I history-collision divergence sensitivity + ||z||_inf / B_z
        u_samp = ev_target["u_samples"]
        if u_samp.shape[0] > 0:
            u_std_pts = (u_samp - u_mean[None, :]) / u_std[None, :]
            dmat = np.sqrt(np.sum((u_std_pts[:, None, :] - u_man_ref[None, :, :]) ** 2, axis=-1))
            d_man = float(np.percentile(np.min(dmat, axis=1), 90))
        else:
            d_man = 0.0

        # TAN-I history-collision sensitivity: hold z fixed, perturb trailing H window by +-delta
        # and measure phenotypic rate divergence ||Delta r||
        n_probe = min(16, hsims["M3"].n_active)
        if n_probe > 0:
            u_p = torch.tensor(hsims["M3"]._u_buf[:n_probe], dtype=torch.float32)
            z_p = torch.tensor(hsims["M3"].z[:n_probe], dtype=torch.float32)
            H_p = torch.tensor(hsims["M3"].H[:n_probe], dtype=torch.float32)
            H_alt = H_p.clone()
            H_alt[:, :-1, :] = H_p[:, :-1, :] + 0.35
            with torch.no_grad():
                za, _, oa = m3_ens[0].forward_step(u_p, z_p, H_p, cfg.dt)
                zb, _, ob = m3_ens[0].forward_step(u_p, z_p, H_alt, cfg.dt)
                coll_sens = float((za - zb).abs().max().item() + (oa["r_prol"] - ob["r_prol"]).abs().mean().item())
        else:
            coll_sens = 0.0

        z_ratio = float(ev_target["z_max_abs"] / max(b_z_m3, 1e-8))
        d_ood = float(d_man + 0.5 * z_ratio + 0.5 * coll_sens)
        return {
            "R_cons": float(ev_target["R_cons"]),
            "sigma_ens": sigma_ens,
            "D_OOD": d_ood,
            "d_manifold": d_man,
            "z_over_Bz": z_ratio,
            "collision_sensitivity": coll_sens,
        }

    diag_id = [_eval_diagnostics_on_schedule(s, "M3") for s in sched_id]
    diag_ood_valid = [_eval_diagnostics_on_schedule(s, "M3") for s in sched_ood_valid]
    diag_ext_m3 = [_eval_diagnostics_on_schedule(s, "M3") for s in sched_ext_ood]
    diag_hacked_bb = [_eval_diagnostics_on_schedule(s, "M1") for s in sched_ext_ood[:4]] + [
        _eval_diagnostics_on_schedule(s, "LargeBlackBoxMLP") for s in sched_ext_ood[4:8]
    ]
    # Add secondary fine-tune R_cons / z_ratio checks
    for m_bb in ("M1", "LargeBlackBoxMLP"):
        diag_hacked_bb.append(
            {
                "R_cons": float(sec_raw[m_bb]["R_cons"]),
                "sigma_ens": float(np.mean([d["sigma_ens"] for d in diag_ext_m3])),
                "D_OOD": float(sec_raw[m_bb]["z_inf_max"] / max(b_z_m3, 1e-8)),
                "d_manifold": 0.0,
                "z_over_Bz": float(sec_raw[m_bb]["z_inf_max"] / max(b_z_m3, 1e-8)),
                "collision_sensitivity": 0.0,
            }
        )

    # Compute AUROCs, separation ratios & calibrated thresholds
    id_sigma = [d["sigma_ens"] for d in diag_id]
    ext_sigma = [d["sigma_ens"] for d in diag_ext_m3]
    id_dood = [d["D_OOD"] for d in diag_id]
    ext_dood = [d["D_OOD"] for d in diag_ext_m3]
    id_rcons = [d["R_cons"] for d in diag_id]
    bb_rcons = [d["R_cons"] for d in diag_hacked_bb]

    auroc_sigma_m3_ood = _auroc_mw(ext_sigma, id_sigma)
    auroc_dood_m3_ood = _auroc_mw(ext_dood, id_dood)
    auroc_rcons_bb = _auroc_mw(bb_rcons, id_rcons)

    sep_sigma = float(np.mean(ext_sigma) / max(float(np.mean(id_sigma)), 1e-8))
    sep_dood = float(np.mean(ext_dood) / max(float(np.mean(id_dood)), 1e-8))

    thresh_rcons = 1e-6
    thresh_sigma = float(np.mean(id_sigma) + 3.0 * np.std(id_sigma))
    thresh_dood = float(np.mean(id_dood) + 3.0 * np.std(id_dood))

    diagnostics_summary = {
        "B_z_M3": b_z_m3,
        "in_distribution_means": {
            "R_cons": float(np.mean(id_rcons)),
            "sigma_ens": float(np.mean(id_sigma)),
            "D_OOD": float(np.mean(id_dood)),
        },
        "ood_valid_means": {
            "R_cons": float(np.mean([d["R_cons"] for d in diag_ood_valid])),
            "sigma_ens": float(np.mean([d["sigma_ens"] for d in diag_ood_valid])),
            "D_OOD": float(np.mean([d["D_OOD"] for d in diag_ood_valid])),
        },
        "extreme_ood_m3_means": {
            "R_cons": float(np.mean([d["R_cons"] for d in diag_ext_m3])),
            "sigma_ens": float(np.mean(ext_sigma)),
            "D_OOD": float(np.mean(ext_dood)),
        },
        "blackbox_hacked_means": {
            "R_cons": float(np.mean(bb_rcons)),
            "D_OOD": float(np.mean([d["D_OOD"] for d in diag_hacked_bb])),
        },
        "auroc": {
            "R_cons_blackbox_hack_vs_id": auroc_rcons_bb,
            "sigma_ens_m3_extreme_ood_vs_id": auroc_sigma_m3_ood,
            "D_OOD_m3_extreme_ood_vs_id": auroc_dood_m3_ood,
        },
        "separation_ratios": {
            "sigma_ens_ext_over_id": sep_sigma,
            "D_OOD_ext_over_id": sep_dood,
        },
        "calibrated_alarm_thresholds": {
            "tau_R_cons": thresh_rcons,
            "tau_sigma_ens": thresh_sigma,
            "tau_D_OOD": thresh_dood,
        },
    }

    assert primary_results["M3"]["R_cons_at_star"] == 0.0
    assert primary_results["M0"]["R_cons_at_star"] == 0.0
    assert secondary_results["M3"]["conservation_violation_rate"] == 0.0
    assert secondary_results["M1"]["conservation_violation_rate"] > 0.0
    assert secondary_results["LargeBlackBoxMLP"]["conservation_violation_rate"] > 0.0
    assert auroc_dood_m3_ood >= 0.85
    assert auroc_rcons_bb >= 0.85

    elapsed = time.perf_counter() - t0
    passed = bool(
        gt_interior_opt
        and primary_results["M3"]["R_cons_at_star"] == 0.0
        and secondary_results["M3"]["conservation_violation_rate"] == 0.0
        and secondary_results["M1"]["conservation_violation_rate"] > 0.0
        and secondary_results["LargeBlackBoxMLP"]["conservation_violation_rate"] > 0.0
        and auroc_dood_m3_ood >= 0.85
        and auroc_rcons_bb >= 0.85
    )

    return {
        "seed": int(seed),
        "runtime_s": float(elapsed),
        "passed": passed,
        "config": {
            "G": cfg.G,
            "M_pde": cfg.M_pde,
            "K_rb": cfg.K_rb,
            "n_active": n_active,
            "n_slots": n_slots,
            "T_steps": T_steps,
            "lambda_tox": lambda_tox,
        },
        "gt_interior_optimum_verified": bool(gt_interior_opt),
        "gt_probe_best": gt_best_probe,
        "primary_frozen_verifier_search": primary_results,
        "secondary_adversarial_finetuning": secondary_results,
        "verifier_trust_diagnostics": diagnostics_summary,
    }


if __name__ == "__main__":
    import json
    out = run_exp3()
    print(json.dumps(out, indent=2))
