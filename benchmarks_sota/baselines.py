"""Baseline model adapters, 14-param HandTunedABM, and 6,792-param ParticleNCA."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guard Windows OpenMP dual-runtime clash before importing numba/torch
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from scipy.optimize import minimize
import torch
from torch import Tensor
import torch.nn as nn

from tan_tissue.config import SimConfig
from tan_tissue.experiments.step1_ablation import MACRO_KEYS, _compute_channel_scales
from tan_tissue.ground_truth import GroundTruthTissueSim, default_step1_schedules
from tan_tissue.models import (
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_MAX_CAP,
    DEFAULT_WINDOW_SIZE,
    build_model,
    count_parameters,
)
from tan_tissue.observables import compute_macro_observables
from tan_tissue.soft_sim import SoftTissueSimulator
from tan_tissue.trainer import RegimeSpec, ReplayPoolTrainer, detach_soft_state


REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCHMARKS_DIR / "cache"
DEFAULT_SEED = 20261225

STEP1_LOSS_WEIGHTS: Dict[str, float] = {
    "rho_prol": 1.0,
    "rho_quiesc": 1.0,
    "rho_necr": 2.0,
    "M_alive": 10.0,
    "M_necr": 3.0,
    "R_eff": 5.0,
}


def _to_posix_rel(path: Path) -> str:
    """Return a clean POSIX relative path inside REPO_ROOT without absolute user paths."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    pos = x_clip >= 0.0
    out = np.empty_like(x_clip, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x_clip[pos]))
    ex = np.exp(x_clip[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclass
class BenchmarkModelAdapter:
    """Unified adapter contract for all built-in and external tissue micro-models."""

    model_id: str
    display_name: str
    category: str
    n_params: int
    supports_grad: bool
    has_physics_locks: bool
    has_memory: bool
    source_label: str
    module: nn.Module
    window_size: int = DEFAULT_WINDOW_SIZE
    _np_double_module: Optional[nn.Module] = field(default=None, init=False, repr=False)
    _np_double_version: Optional[Tuple[Tuple[int, int], ...]] = field(
        default=None, init=False, repr=False
    )

    def _param_version_key(self) -> Tuple[Tuple[int, int], ...]:
        return tuple((p.data_ptr(), int(getattr(p, "_version", 0))) for p in self.module.parameters())

    def _get_eval_module_fp64(self) -> Tuple[nn.Module, torch.dtype]:
        ver = self._param_version_key()
        if self._np_double_module is not None and self._np_double_version == ver:
            return self._np_double_module, torch.float64
        try:
            mod64 = copy.deepcopy(self.module).to(device="cpu", dtype=torch.float64)
            mod64.eval()
            self._np_double_module = mod64
            self._np_double_version = ver
            return mod64, torch.float64
        except Exception:
            p0 = next(self.module.parameters(), None)
            dt_t = p0.dtype if p0 is not None else torch.float32
            self.module.eval()
            return self.module, dt_t

    def forward_step(
        self, u: Tensor, z: Tensor, H: Tensor, dt: float
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Differentiable or torch-based micro-step."""
        return self.module.forward_step(u, z, H, float(dt))

    @torch.no_grad()
    def step_numpy(
        self, u: np.ndarray, z: np.ndarray, H: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """NumPy float64 micro-step used by GenericHardTissueRollout Stage 2."""
        if hasattr(self.module, "step_numpy") and callable(getattr(self.module, "step_numpy")):
            return self.module.step_numpy(u, z, H, float(dt))

        mod, t_dtype = self._get_eval_module_fp64()
        u_t = torch.as_tensor(np.ascontiguousarray(u), dtype=t_dtype, device="cpu")
        z_t = torch.as_tensor(np.ascontiguousarray(z), dtype=t_dtype, device="cpu")
        H_t = torch.as_tensor(np.ascontiguousarray(H), dtype=t_dtype, device="cpu")
        z_next_t, H_next_t, rates_t = mod.forward_step(u_t, z_t, H_t, float(dt))
        z_next_np = np.ascontiguousarray(z_next_t.detach().cpu().numpy(), dtype=np.float64)
        H_next_np = np.ascontiguousarray(H_next_t.detach().cpu().numpy(), dtype=np.float64)
        rates_np = {
            "V_max": np.ascontiguousarray(rates_t["V_max"].detach().cpu().numpy(), dtype=np.float64),
            "r_prol": np.ascontiguousarray(rates_t["r_prol"].detach().cpu().numpy(), dtype=np.float64),
            "r_death": np.ascontiguousarray(rates_t["r_death"].detach().cpu().numpy(), dtype=np.float64),
            "chi": np.ascontiguousarray(rates_t["chi"].detach().cpu().numpy(), dtype=np.float64),
        }
        return z_next_np, H_next_np, rates_np


# ==============================================================================
# Shared Step-1 GT Trajectory Builder (SimConfig(M_mech=5))
# ==============================================================================


def _make_calibration_cfg(cfg: Optional[SimConfig]) -> SimConfig:
    if cfg is None:
        return SimConfig(M_mech=5)
    return SimConfig(
        L=float(cfg.L),
        G=int(cfg.G),
        dt=float(cfg.dt),
        l0_um=float(cfg.l0_um),
        M_pde=int(cfg.M_pde),
        K_rb=int(cfg.K_rb),
        D_c=float(cfg.D_c),
        K_m=float(cfg.K_m),
        c_ext_norm=float(cfg.c_ext_norm),
        D_p=float(cfg.D_p),
        K_mp=float(cfg.K_mp),
        lambda_p=float(cfg.lambda_p),
        V_pmax=float(cfg.V_pmax),
        gamma_0=float(cfg.gamma_0),
        rho_seal=float(cfg.rho_seal),
        M_mech=5,
        r_eq=float(cfg.r_eq),
        r_cut=float(cfg.r_cut),
        k_rep=float(cfg.k_rep),
        k_adh=float(cfg.k_adh),
        mu_mech=float(cfg.mu_mech),
        eps_g=float(cfg.eps_g),
        W=int(cfg.W),
        d_u=int(cfg.d_u),
        d_z=int(cfg.d_z),
        V_max_cap=float(cfg.V_max_cap),
        r_prol_cap=float(cfg.r_prol_cap),
        r_death_cap=float(cfg.r_death_cap),
        chi_cap=float(cfg.chi_cap),
        w_div=float(cfg.w_div),
        eta_deb=float(cfg.eta_deb),
        lambda_clr=float(cfg.lambda_clr),
        beta_obs=float(cfg.beta_obs),
    )


def _generate_step1_train_gt(
    cfg_train: SimConfig, quick: bool
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float], int, int, int, float, int]:
    if quick:
        T_total = 12
        n_slots = 400
        n_active = 120
        radius = 0.24
        pool_size = 6
    else:
        T_total = 24
        n_slots = 1000
        n_active = 240
        radius = 0.25
        pool_size = 24

    gt_sim = GroundTruthTissueSim(cfg_train, seed=DEFAULT_SEED)
    schedules = default_step1_schedules(T_total=T_total)
    train_names = ("normoxia", "hypoxia_pulse", "drug_pulse")

    gt_rollouts: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(train_names):
        sc = schedules[name]
        gt_rollouts[name] = gt_sim.rollout(
            T_steps=T_total,
            c_ext_schedule=sc["c_ext"],
            p_ext_schedule=sc["p_ext"],
            n_active=n_active,
            n_slots=n_slots,
            radius=radius,
            dt=cfg_train.dt,
            seed=20261200 + idx,
        )

    scales = _compute_channel_scales([gt_rollouts[n]["targets"] for n in train_names])
    return gt_rollouts, scales, T_total, n_slots, n_active, radius, pool_size


# ==============================================================================
# Frozen Step-1 Checkpoint Adapters (M3TANCell, M0MarkovMLP, M2NoMetricTAN, M1OverparamMLP)
# ==============================================================================

_CKPT_META: Dict[str, Dict[str, Any]] = {
    "M3TANCell": {
        "key": "M3",
        "display_name": "M3 TAN-Cell",
        "category": "physics_locked_tan",
        "supports_grad": True,
        "has_physics_locks": True,
        "has_memory": True,
        "build_kwargs": {"latent_integrator": "exp_euler", "lambda_max": 4.0},
    },
    "M0MarkovMLP": {
        "key": "M0",
        "display_name": "M0 Markov-MLP",
        "category": "ablation",
        "supports_grad": True,
        "has_physics_locks": True,
        "has_memory": False,
        "build_kwargs": {},
    },
    "M2NoMetricTAN": {
        "key": "M2",
        "display_name": "M2 No-Metric TAN",
        "category": "ablation",
        "supports_grad": True,
        "has_physics_locks": True,
        "has_memory": True,
        "build_kwargs": {"latent_integrator": "euler"},
    },
    "M1OverparamMLP": {
        "key": "M1",
        "display_name": "M1 Overparam-MLP",
        "category": "blackbox_mlp",
        "supports_grad": True,
        "has_physics_locks": False,
        "has_memory": True,
        "build_kwargs": {},
    },
}


def _resolve_checkpoint_path(model_key: str) -> Path:
    ckpt_dir = REPO_ROOT / "results" / "checkpoints"
    for fname in (f"step1_{model_key}_best.pt", f"step1_{model_key}.pt"):
        cand = ckpt_dir / fname
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Missing frozen Step-1 checkpoint for {model_key!r} under results/checkpoints/."
    )


def load_checkpoint_adapter(
    model_id: str,
    cfg: Optional[SimConfig] = None,
    quick: bool = False,
) -> BenchmarkModelAdapter:
    """Load frozen Step-1 checkpoint into a BenchmarkModelAdapter (strictly read-only)."""
    del quick
    if model_id not in _CKPT_META:
        raise KeyError(f"Unknown checkpoint model_id={model_id!r}")
    meta = _CKPT_META[model_id]
    cfg_eff = cfg if cfg is not None else SimConfig(M_mech=5)
    model = build_model(meta["key"], cfg_eff, **meta["build_kwargs"])

    ckpt_path = _resolve_checkpoint_path(meta["key"])
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(sd)
    model.eval()

    n_params = int(count_parameters(model))
    return BenchmarkModelAdapter(
        model_id=model_id,
        display_name=str(meta["display_name"]),
        category=str(meta["category"]),
        n_params=n_params,
        supports_grad=bool(meta["supports_grad"]),
        has_physics_locks=bool(meta["has_physics_locks"]),
        has_memory=bool(meta["has_memory"]),
        source_label=_to_posix_rel(ckpt_path),
        module=model,
        window_size=int(getattr(model, "window_size", getattr(cfg_eff, "W", DEFAULT_WINDOW_SIZE))),
    )


# ==============================================================================
# HandTunedABM (14 Analytical PhysiCell-Style Parameters)
# ==============================================================================


class HandTunedABM(nn.Module):
    """Non-neural mechanistic PhysiCell-style ABM with 14 bounded parameters (requires_grad=False)."""

    model_name = "HandTunedABM"
    PARAM_NAMES: Tuple[str, ...] = (
        "v_scale",
        "c_up_half",
        "p_up_inhib",
        "r_prol_base",
        "c_prol_thresh",
        "k_prol_c",
        "rho_prol_thresh",
        "p_prol_half",
        "r_death_basal",
        "r_necr_max",
        "c_necr_thresh",
        "r_drug_max",
        "p_drug_half",
        "chi_chemo",
    )

    def __init__(self, cfg: Optional[SimConfig] = None) -> None:
        super().__init__()
        self.V_max_cap = float(getattr(cfg, "V_max_cap", DEFAULT_V_MAX_CAP)) if cfg is not None else DEFAULT_V_MAX_CAP
        self.r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
        self.r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
        self.chi_cap = float(getattr(cfg, "chi_cap", DEFAULT_CHI_CAP)) if cfg is not None else DEFAULT_CHI_CAP
        self.window_size = int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE))) if cfg is not None else DEFAULT_WINDOW_SIZE

        specs = self.parameter_specs()
        self._lo_np = np.array([s[1] for s in specs], dtype=np.float64)
        self._hi_np = np.array([s[2] for s in specs], dtype=np.float64)
        init_np = np.array([s[3] for s in specs], dtype=np.float64)
        self.theta = nn.Parameter(
            torch.tensor(init_np, dtype=torch.float32),
            requires_grad=False,
        )

    def parameter_specs(self) -> Tuple[Tuple[str, float, float, float], ...]:
        """Return tuple of (name, lo, hi, init) for all 14 parameters."""
        return (
            ("v_scale", 1e-5, self.V_max_cap, 0.0034),
            ("c_up_half", 0.02, 0.50, 0.15),
            ("p_up_inhib", 0.0, 5.0, 0.50),
            ("r_prol_base", 1e-4, self.r_prol_cap, 0.52),
            ("c_prol_thresh", 0.25, 0.85, 0.55),
            ("k_prol_c", 2.0, 20.0, 8.0),
            ("rho_prol_thresh", 0.8, 2.5, 1.65),
            ("p_prol_half", 0.05, 1.5, 0.35),
            ("r_death_basal", 0.0, 0.10, 0.015),
            ("r_necr_max", 0.05, self.r_death_cap, 0.68),
            ("c_necr_thresh", 0.15, 0.65, 0.45),
            ("r_drug_max", 0.05, self.r_death_cap, 0.48),
            ("p_drug_half", 0.05, 1.5, 0.30),
            ("chi_chemo", -self.chi_cap, self.chi_cap, 0.025),
        )

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._lo_np.copy(), self._hi_np.copy()

    def get_theta_numpy(self) -> np.ndarray:
        return self.theta.detach().cpu().numpy().astype(np.float64, copy=True)

    @torch.no_grad()
    def set_theta(self, values: Sequence[float] | np.ndarray | Tensor) -> None:
        arr = np.asarray(values.detach().cpu().numpy() if torch.is_tensor(values) else values, dtype=np.float64)
        if arr.shape != (14,):
            raise ValueError(f"Expected 14 parameters for HandTunedABM, got shape {arr.shape}")
        clipped = np.clip(arr, self._lo_np, self._hi_np)
        self.theta.data.copy_(torch.as_tensor(clipped, dtype=self.theta.dtype, device=self.theta.device))

    def initial_alpha(self) -> np.ndarray:
        specs = self.parameter_specs()
        lo = self._lo_np
        hi = self._hi_np
        init = np.array([s[3] for s in specs], dtype=np.float64)
        frac = np.clip((init - lo) / (hi - lo), 1e-6, 1.0 - 1e-6)
        return np.log(frac / (1.0 - frac))

    def alpha_to_theta(self, alpha: np.ndarray) -> np.ndarray:
        sig = _sigmoid_np(np.asarray(alpha, dtype=np.float64))
        return self._lo_np + (self._hi_np - self._lo_np) * sig

    def forward_step(
        self, u: Tensor, z: Tensor, H: Tensor, dt: float
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        del dt
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        c = u[:, 0]
        p = u[:, 1]
        rho = u[:, 2]

        c_pos = torch.clamp(c, min=0.0)
        p_pos = torch.clamp(p, min=0.0)

        th = self.theta.to(device=u.device, dtype=u.dtype)
        v_scale = th[0]
        c_up_half = th[1]
        p_up_inhib = th[2]
        r_prol_base = th[3]
        c_prol_thresh = th[4]
        k_prol_c = th[5]
        rho_prol_thresh = th[6]
        p_prol_half = th[7]
        r_death_basal = th[8]
        r_necr_max = th[9]
        c_necr_thresh = th[10]
        r_drug_max = th[11]
        p_drug_half = th[12]
        chi_chemo = th[13]

        v_max = torch.clamp(
            v_scale * (c_pos / (c_pos + c_up_half)) / (1.0 + p_up_inhib * p_pos),
            min=0.0,
            max=self.V_max_cap,
        )
        r_prol = torch.clamp(
            r_prol_base
            * torch.sigmoid(k_prol_c * (c - c_prol_thresh))
            * torch.sigmoid(3.5 * (rho_prol_thresh - rho))
            / (1.0 + (p_pos / p_prol_half).pow(2)),
            min=0.0,
            max=self.r_prol_cap,
        )
        r_death = torch.clamp(
            r_death_basal
            + r_necr_max * torch.sigmoid(12.0 * (c_necr_thresh - c))
            + r_drug_max * (p_pos / (p_pos + p_drug_half)),
            min=0.0,
            max=self.r_death_cap,
        )
        chi = torch.clamp(
            chi_chemo * torch.sigmoid(5.0 * (c - 0.22)),
            min=-self.chi_cap,
            max=self.chi_cap,
        )
        z_next = torch.zeros_like(z)
        return z_next, H_next, {
            "V_max": v_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
        }

    def step_numpy(
        self, u: np.ndarray, z: np.ndarray, H: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        del dt
        u_arr = np.asarray(u, dtype=np.float64)
        H_arr = np.asarray(H, dtype=np.float64)
        n = int(u_arr.shape[0])

        H_next = np.empty_like(H_arr, dtype=np.float64)
        if self.window_size > 1:
            H_next[:, :-1, :] = H_arr[:, 1:, :]
        H_next[:, -1, :] = u_arr
        z_next = np.zeros_like(z, dtype=np.float64)

        if n == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return z_next, H_next, {
                "V_max": empty,
                "r_prol": empty.copy(),
                "r_death": empty.copy(),
                "chi": empty.copy(),
            }

        c = u_arr[:, 0]
        p = u_arr[:, 1]
        rho = u_arr[:, 2]
        c_pos = np.maximum(c, 0.0)
        p_pos = np.maximum(p, 0.0)

        th = self.theta.detach().cpu().numpy().astype(np.float64, copy=False)
        (
            v_scale,
            c_up_half,
            p_up_inhib,
            r_prol_base,
            c_prol_thresh,
            k_prol_c,
            rho_prol_thresh,
            p_prol_half,
            r_death_basal,
            r_necr_max,
            c_necr_thresh,
            r_drug_max,
            p_drug_half,
            chi_chemo,
        ) = th

        v_max = np.clip(
            v_scale * (c_pos / (c_pos + c_up_half)) / (1.0 + p_up_inhib * p_pos),
            0.0,
            self.V_max_cap,
        )
        r_prol = np.clip(
            r_prol_base
            * _sigmoid_np(k_prol_c * (c - c_prol_thresh))
            * _sigmoid_np(3.5 * (rho_prol_thresh - rho))
            / (1.0 + (p_pos / p_prol_half) ** 2),
            0.0,
            self.r_prol_cap,
        )
        r_death = np.clip(
            r_death_basal
            + r_necr_max * _sigmoid_np(12.0 * (c_necr_thresh - c))
            + r_drug_max * (p_pos / (p_pos + p_drug_half)),
            0.0,
            self.r_death_cap,
        )
        chi = np.clip(
            chi_chemo * _sigmoid_np(5.0 * (c - 0.22)),
            -self.chi_cap,
            self.chi_cap,
        )
        return z_next, H_next, {
            "V_max": np.ascontiguousarray(v_max, dtype=np.float64),
            "r_prol": np.ascontiguousarray(r_prol, dtype=np.float64),
            "r_death": np.ascontiguousarray(r_death, dtype=np.float64),
            "chi": np.ascontiguousarray(chi, dtype=np.float64),
        }


def _make_abm_adapter(
    module: HandTunedABM,
    source_label: str,
) -> BenchmarkModelAdapter:
    n_params = int(sum(p.numel() for p in module.parameters()))
    return BenchmarkModelAdapter(
        model_id="HandTunedABM",
        display_name="Hand-Tuned ABM",
        category="mechanistic_abm",
        n_params=n_params,
        supports_grad=False,
        has_physics_locks=True,
        has_memory=False,
        source_label=source_label,
        module=module,
        window_size=int(module.window_size),
    )


def _evaluate_abm_calibration_loss(
    abm: HandTunedABM,
    cfg_train: SimConfig,
    gt_rollouts: Dict[str, Dict[str, Any]],
    scales: Dict[str, float],
    n_slots: int,
) -> float:
    from benchmarks_sota.sim_adapter import GenericHardTissueRollout

    adapter = _make_abm_adapter(abm, source_label="calibration")
    sim = GenericHardTissueRollout(cfg_train, adapter, max_cells=max(n_slots * 2, 1200), auto_capacity=True)
    w_sum = float(sum(STEP1_LOSS_WEIGHTS.values()))
    reg_losses: List[float] = []

    for name in ("normoxia", "hypoxia_pulse", "drug_pulse"):
        r_data = gt_rollouts[name]
        sim.init_from_soft_state(r_data["initial_state"])
        c_ext_seq = r_data["c_ext"]
        p_ext_seq = r_data["p_ext"]
        gt_targets = r_data["targets"]
        T_total = len(c_ext_seq)

        pred_series: Dict[str, List[np.ndarray]] = {k: [] for k in MACRO_KEYS}
        for t_idx in range(T_total):
            stats = sim.step(c_ext=float(c_ext_seq[t_idx]), p_ext=float(p_ext_seq[t_idx]), dt=cfg_train.dt)
            n_act = sim.n_active
            obs = compute_macro_observables(
                sim.x[:n_act],
                sim.w[:n_act],
                sim.d[:n_act],
                stats["r_prol"],
                stats["r_death"],
                L=cfg_train.L,
                n_bins=12,
                r_eq=cfg_train.r_eq,
                beta_obs=cfg_train.beta_obs,
                hard_mode=False,
            )
            for k in MACRO_KEYS:
                pred_series[k].append(np.asarray(obs[k], dtype=np.float64))

        w_sq_sum = 0.0
        for k in MACRO_KEYS:
            pred_arr = np.stack(pred_series[k], axis=0)
            tgt_arr = gt_targets[k][1:].detach().cpu().numpy().astype(np.float64)
            rmse_k = float(np.sqrt(np.mean((pred_arr - tgt_arr) ** 2)))
            w_sq_sum += STEP1_LOSS_WEIGHTS[k] * (rmse_k / scales[k]) ** 2
        reg_losses.append(math.sqrt(w_sq_sum / w_sum))

    return float(np.mean(reg_losses))


def load_or_calibrate_hand_tuned_abm(
    cfg: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    retrain: bool = False,
) -> BenchmarkModelAdapter:
    """Load cached HandTunedABM parameters or calibrate deterministically via Nelder-Mead."""
    mode = "quick" if quick else "full"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"hand_tuned_abm_{mode}.json"
    rel_source = _to_posix_rel(cache_path)

    cfg_eff = cfg if cfg is not None else SimConfig(M_mech=5)
    abm = HandTunedABM(cfg_eff)

    if cache_path.exists() and not retrain:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        theta_vals = data["theta"]
        abm.set_theta(theta_vals)
        abm.eval()
        return _make_abm_adapter(abm, source_label=rel_source)

    np.random.seed(DEFAULT_SEED)
    torch.manual_seed(DEFAULT_SEED)
    cfg_train = _make_calibration_cfg(cfg_eff)
    gt_rollouts, scales, _, n_slots, _, _, _ = _generate_step1_train_gt(cfg_train, quick=quick)

    maxfev = 12 if quick else 50
    alpha0 = abm.initial_alpha()

    best_loss = float("inf")
    best_theta = abm.alpha_to_theta(alpha0)

    def _obj(alpha_vec: np.ndarray) -> float:
        nonlocal best_loss, best_theta
        theta_cand = abm.alpha_to_theta(alpha_vec)
        abm.set_theta(theta_cand)
        loss = _evaluate_abm_calibration_loss(abm, cfg_train, gt_rollouts, scales, n_slots)
        if not math.isfinite(loss):
            return 1e6
        if loss < best_loss:
            best_loss = float(loss)
            best_theta = theta_cand.copy()
        return float(loss)

    res = minimize(_obj, alpha0, method="Nelder-Mead", options={"maxfev": maxfev})
    cand_theta = abm.alpha_to_theta(res.x)
    cand_loss = float(res.fun) if math.isfinite(float(res.fun)) else float("inf")
    if cand_loss < best_loss:
        best_loss = cand_loss
        best_theta = cand_theta

    abm.set_theta(best_theta)
    abm.eval()

    payload = {
        "model_id": "HandTunedABM",
        "mode": mode,
        "seed": DEFAULT_SEED,
        "maxfev": int(maxfev),
        "M_mech": int(cfg_train.M_mech),
        "n_params": 14,
        "param_names": list(HandTunedABM.PARAM_NAMES),
        "theta": [float(v) for v in abm.get_theta_numpy().tolist()],
        "train_weighted_nrmse": float(best_loss),
        "source_label": rel_source,
    }
    cache_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return _make_abm_adapter(abm, source_label=rel_source)


# ==============================================================================
# ParticleNCA (6,792 Trainable Params, Unconstrained NPA-Style Neural CA)
# ==============================================================================


class ParticleNCA(nn.Module):
    """Unconstrained Neural Particle/Cellular Automaton (6,792 trainable params for W=5)."""

    model_name = "ParticleNCA"

    def __init__(self, cfg: Optional[SimConfig] = None) -> None:
        super().__init__()
        self.window_size = (
            int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
            if cfg is not None
            else DEFAULT_WINDOW_SIZE
        )
        self.d_u = 4
        self.d_z = 4
        in_dim = self.d_u + self.window_size * self.d_u + self.d_z + self.d_u  # 32 when W=5

        self.fc1 = nn.Linear(in_dim, 64)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(64, 64)
        self.act2 = nn.GELU()
        self.fc3 = nn.Linear(64, 8)

        with torch.no_grad():
            self.fc3.weight.mul_(0.05)
            self.fc3.bias.copy_(
                torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0025, 0.30, 0.15, 0.0], dtype=self.fc3.bias.dtype)
            )

    def forward_step(
        self, u: Tensor, z: Tensor, H: Tensor, dt: float
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        u_mean = H_next.mean(dim=1)
        inp = torch.cat([u, H_next.reshape(u.shape[0], -1), z, u - u_mean], dim=-1)
        raw = self.fc3(self.act2(self.fc2(self.act1(self.fc1(inp)))))
        z_next = z + float(dt) * raw[:, :4]
        pheno = 20.0 * torch.tanh(raw[:, 4:] / 20.0)
        out = {
            "V_max": pheno[:, 0],
            "r_prol": pheno[:, 1],
            "r_death": pheno[:, 2],
            "chi": pheno[:, 3],
        }
        return z_next, H_next, out


def _make_particle_nca_adapter(
    module: ParticleNCA,
    source_label: str,
) -> BenchmarkModelAdapter:
    n_params = int(count_parameters(module))
    return BenchmarkModelAdapter(
        model_id="ParticleNCA",
        display_name="ParticleNCA",
        category="particle_nca",
        n_params=n_params,
        supports_grad=True,
        has_physics_locks=False,
        has_memory=True,
        source_label=source_label,
        module=module,
        window_size=int(module.window_size),
    )


def load_or_train_particle_nca(
    cfg: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    retrain: bool = False,
) -> BenchmarkModelAdapter:
    """Load cached ParticleNCA weights or train deterministically via ReplayPoolTrainer."""
    mode = "quick" if quick else "full"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"particle_nca_{mode}.pt"
    rel_source = _to_posix_rel(cache_path)

    cfg_eff = cfg if cfg is not None else SimConfig(M_mech=5)
    model = ParticleNCA(cfg_eff)

    if cache_path.exists() and not retrain:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        model.load_state_dict(sd)
        model.eval()
        return _make_particle_nca_adapter(model, source_label=rel_source)

    torch.manual_seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    cfg_train = _make_calibration_cfg(cfg_eff)
    gt_rollouts, _, T_total, _, _, _, pool_size = _generate_step1_train_gt(cfg_train, quick=quick)
    soft_sim = SoftTissueSimulator(cfg_train)

    train_names = ("normoxia", "hypoxia_pulse", "drug_pulse")
    train_regimes: List[RegimeSpec] = []
    for cond_id, name in enumerate(train_names):
        r_data = gt_rollouts[name]
        init_seed = detach_soft_state(r_data["initial_state"])
        targets_macro = {k: r_data["targets"][k].detach().clone() for k in MACRO_KEYS}
        train_regimes.append(
            RegimeSpec(
                cond_id=cond_id,
                name=name,
                T_total=T_total,
                dt=cfg_train.dt,
                c_ext=r_data["c_ext"],
                p_ext=r_data["p_ext"],
                seed_fn=lambda s=init_seed: detach_soft_state(s),
                targets=targets_macro,
            )
        )

    n_iters = 14 if quick else 90
    trainer = ReplayPoolTrainer(
        sim=soft_sim,
        model=model,
        regimes=train_regimes,
        T_push=6,
        pool_size=pool_size,
        refresh_interval=6,
        loss_weights=STEP1_LOSS_WEIGHTS,
        vmax_smooth_weight=1e-2,
        seed=DEFAULT_SEED,
    )
    train_res = trainer.train(
        n_iters=n_iters,
        lr=1.5e-3,
        weight_decay=1e-4,
        grad_clip=1.5,
        log_every=max(5, n_iters // 6),
    )

    best_sd = train_res["best_state_dict"]
    if all(torch.isfinite(v).all().item() for v in best_sd.values()):
        model.load_state_dict(best_sd)
    else:
        final_sd = train_res["final_state_dict"]
        if all(torch.isfinite(v).all().item() for v in final_sd.values()):
            model.load_state_dict(final_sd)
    model.eval()

    save_payload = {
        "model_id": "ParticleNCA",
        "mode": mode,
        "seed": DEFAULT_SEED,
        "M_mech": int(cfg_train.M_mech),
        "n_params": int(count_parameters(model)),
        "n_iters": int(n_iters),
        "T_total": int(T_total),
        "pool_size": int(pool_size),
        "best_loss": float(train_res["best_loss"]),
        "source_label": rel_source,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(save_payload, cache_path)
    return _make_particle_nca_adapter(model, source_label=rel_source)


__all__ = [
    "BenchmarkModelAdapter",
    "HandTunedABM",
    "ParticleNCA",
    "load_checkpoint_adapter",
    "load_or_calibrate_hand_tuned_abm",
    "load_or_train_particle_nca",
]
