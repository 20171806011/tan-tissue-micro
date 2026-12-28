"""Foundation-Model Teacher -> 578p Physics-Locked TAN-Cell Student Distillation.

Implements Milestone 1 (SPEC.md §4.1):
- BiopsyPatient & BiopsyCohortOracle (6 ID + 4 OOD eval + >=12 OOD active-learning pool)
- PatientGroundTruthMicroModel (mechanistic multi-patient biological oracle)
- StaticFMDirectPredictor (>65k params unconstrained static omics MLP baseline)
- FMTeacherToTANStudent (578p M3TANCell + offline t=0 FiLM/z0 adapter = 634 step floats / 2536 B)
- ColdStartM3 (unconditioned 578p M3TANCell baseline)
- verify_teacher_distillation_physics_locks (float32 + float64 Lean 4 Module 7 audit)
"""

from __future__ import annotations

import copy
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

sys.dont_write_bytecode = True
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")

_SRC_ROOT = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.ground_truth import GroundTruthMicroModel
from tan_tissue.mechanics import compute_soft_forces
from tan_tissue.models import (
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_MAX_CAP,
    M3TANCell,
    count_parameters,
)
from tan_tissue.observables import compute_macro_observables
from tan_tissue.pde import cic_gather, cic_gradient
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.trainer import detach_soft_state
from tan_tissue.trust_diagnostics import (
    compute_conservation_residual,
    compute_latent_bound_Bz,
)

MACRO_KEYS: Tuple[str, ...] = (
    "M_alive",
    "M_necr",
    "R_eff",
    "rho_prol",
    "rho_quiesc",
    "rho_necr",
)
GROWTH_KEYS: Tuple[str, ...] = ("M_alive", "M_necr", "R_eff")
PROFILE_KEYS: Tuple[str, ...] = ("rho_prol", "rho_quiesc", "rho_necr")

DEFAULT_SCALE_FLOORS: Dict[str, float] = {
    "M_alive": 25.0,
    "M_necr": 2.0,
    "R_eff": 0.12,
    "rho_prol": 20.0,
    "rho_quiesc": 15.0,
    "rho_necr": 3.0,
}

PHENOTYPE_PARAM_KEYS: Tuple[str, ...] = (
    "uptake_scale",
    "prol_scale",
    "hypoxia_tolerance",
    "drug_sensitivity",
    "hormesis_gain",
    "chemo_scale",
)

STATIC_MICRO_KEYS: Tuple[str, ...] = (
    "V_max",
    "r_prol",
    "r_death",
    "c_grid_min",
    "c_grid_max",
    "p_grid_min",
    "p_grid_max",
)


def make_sim_config(M_mech: int = 5, **overrides: Any) -> SimConfig:
    """Create SimConfig with Guardrail G1 M_mech >= 5 enforced by default."""
    m_val = int(M_mech)
    if m_val < 5:
        raise ValueError(f"Guardrail G1 requires M_mech >= 5, got {m_val}.")
    return SimConfig(M_mech=m_val, **overrides)


def compute_channel_scales(
    gt_targets_list: Sequence[Dict[str, Tensor]],
    floors: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Compute fixed per-channel normalization scales on ID GT targets (t >= 1)."""
    fl = DEFAULT_SCALE_FLOORS if floors is None else floors
    scales: Dict[str, float] = {}
    for k in MACRO_KEYS:
        vals = torch.cat([t[k][1:].reshape(-1).float() for t in gt_targets_list], dim=0)
        mag = float(vals.abs().mean().item()) if vals.numel() > 0 else 0.0
        std = float(vals.std().item()) if vals.numel() > 1 else 0.0
        scales[k] = max(mag, std, float(fl[k]))
    return scales


def compute_trajectory_nrmse(
    pred_series: Dict[str, Union[Tensor, np.ndarray]],
    gt_targets: Dict[str, Tensor],
    scales: Dict[str, float],
) -> Dict[str, Any]:
    """Compute composite, growth, profile, and per-channel nRMSE over t=1..T."""
    rmses: Dict[str, float] = {}
    norm_sq_sum = 0.0
    for k in MACRO_KEYS:
        pred_raw = pred_series[k]
        pred_t = (
            pred_raw.detach().cpu().float()
            if isinstance(pred_raw, torch.Tensor)
            else torch.as_tensor(pred_raw, dtype=torch.float32)
        )
        tgt_full = gt_targets[k].detach().cpu().float()
        T_pred = pred_t.shape[0]
        tgt_t = tgt_full[1 : 1 + T_pred]
        err = pred_t - tgt_t
        rmse_k = float(torch.sqrt(torch.mean(err * err)).item())
        rmses[k] = rmse_k
        norm_sq_sum += (rmse_k / float(scales[k])) ** 2

    composite_nrmse = math.sqrt(norm_sq_sum / float(len(MACRO_KEYS)))
    growth_nrmse = math.sqrt(
        sum((rmses[k] / float(scales[k])) ** 2 for k in GROWTH_KEYS) / float(len(GROWTH_KEYS))
    )
    profile_nrmse = math.sqrt(
        sum((rmses[k] / float(scales[k])) ** 2 for k in PROFILE_KEYS) / float(len(PROFILE_KEYS))
    )
    return {
        "composite_nrmse": float(composite_nrmse),
        "growth_nrmse": float(growth_nrmse),
        "profile_nrmse": float(profile_nrmse),
        "channel_rmse": rmses,
    }


def compute_phys_viol_gap(
    V_max: Union[Tensor, np.ndarray, float],
    r_prol: Union[Tensor, np.ndarray, float],
    r_death: Union[Tensor, np.ndarray, float],
    chi: Union[Tensor, np.ndarray, float],
    *,
    v_max_cap: float = DEFAULT_V_MAX_CAP,
    r_prol_cap: float = DEFAULT_R_PROL_CAP,
    r_death_cap: float = DEFAULT_R_DEATH_CAP,
    chi_cap: float = DEFAULT_CHI_CAP,
) -> float:
    """Compute exact Lean 4 `physViolGap` over all cells (CoupledAndScaling.lean lines 1427-1435)."""
    def _arr(x: Union[Tensor, np.ndarray, float]) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
        return np.asarray(x, dtype=np.float64).reshape(-1)

    v = _arr(V_max)
    rp = _arr(r_prol)
    rd = _arr(r_death)
    ch = _arr(chi)

    if not (
        np.all(np.isfinite(v))
        and np.all(np.isfinite(rp))
        and np.all(np.isfinite(rd))
        and np.all(np.isfinite(ch))
    ):
        return float("inf")

    gap = (
        np.sum(np.maximum(0.0, -v) + np.maximum(0.0, v - float(v_max_cap)))
        + np.sum(np.maximum(0.0, -rp) + np.maximum(0.0, rp - float(r_prol_cap)))
        + np.sum(np.maximum(0.0, -rd) + np.maximum(0.0, rd - float(r_death_cap)))
        + np.sum(np.maximum(0.0, -float(chi_cap) - ch) + np.maximum(0.0, ch - float(chi_cap)))
    )
    return float(gap)


@dataclass
class BiopsyPatient:
    """Single synthetic patient biopsy profile with 256-D FM omics embedding and protocol."""

    patient_id: int
    name: str
    split: str  # "id", "ood_eval", or "ood_pool"
    h_fm: Tensor  # [256] float32
    phenotype_params: Dict[str, float]
    c_ext_schedule: List[float] = field(default_factory=list)
    p_ext_schedule: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class PatientGroundTruthMicroModel(GroundTruthMicroModel):
    """Mechanistic multi-patient biological ground-truth oracle extending GroundTruthMicroModel.

    Modulates uptake, proliferation, hypoxia tolerance, drug sensitivity, hormesis gain,
    and chemotactic motility while strictly preserving physical caps.
    """

    def __init__(
        self,
        cfg: Optional[SimConfig] = None,
        phenotype_params: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(cfg=cfg)
        p = dict(phenotype_params) if phenotype_params is not None else {}
        self.uptake_scale = float(p.get("uptake_scale", 1.0))
        self.prol_scale = float(p.get("prol_scale", 1.0))
        self.hypoxia_tolerance = float(p.get("hypoxia_tolerance", 1.0))
        self.drug_sensitivity = float(p.get("drug_sensitivity", 1.0))
        self.hormesis_gain = float(p.get("hormesis_gain", 1.0))
        self.chemo_scale = float(p.get("chemo_scale", 1.0))

    @torch.no_grad()
    def forward_step(
        self,
        u: Tensor,
        z: Tensor,
        H: Tensor,
        dt: float,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        cfg = self.cfg
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        c = u[:, 0]
        p = u[:, 1]
        rho = u[:, 2]
        grad_c = u[:, 3]

        c_mean = H_next[:, :, 0].mean(dim=1)
        p_mean = H_next[:, :, 1].mean(dim=1)
        s_hyp = torch.relu(c_mean - c - 0.04)
        s_reox = torch.relu(c - c_mean - 0.04)
        s_drug = torch.relu(p - p_mean - 0.04)

        past = H_next[:, :-1, :]
        k_past = past[:, :, 0]
        bp_raw = (
            torch.exp(-24.0 * (k_past - 0.42).pow(2)) * torch.exp(-10.0 * past[:, :, 1])
        ).mean(dim=1) * torch.exp(-10.0 * p)
        c_shift = torch.relu(torch.abs(past[:, :, 0] - c.unsqueeze(1)) - 0.06).mean(dim=1) + torch.relu(
            torch.abs(c - c_mean) - 0.04
        )
        bp_cond = bp_raw * torch.clamp(4.5 * c_shift, max=2.0)

        hif = z[:, 0]
        stress = z[:, 1]
        hormesis = z[:, 2]
        rec_mem = z[:, 3]

        # Hypoxia threshold shifted by patient hypoxia_tolerance
        c_hyp_thresh = max(0.24, min(0.68, 0.46 - 0.16 * (self.hypoxia_tolerance - 1.0)))
        hyp_sens = max(0.40, 2.0 - self.hypoxia_tolerance)

        hif_drive = torch.sigmoid(4.5 * (c_hyp_thresh - c)) + 1.2 * hyp_sens * s_hyp
        hif_next = torch.clamp(hif + dt * (hif_drive - 0.50 * hif), 0.0, 2.0)

        horm_next = torch.clamp(
            hormesis + dt * (5.0 * self.hormesis_gain * bp_cond - 0.06 * hormesis),
            0.0,
            1.5,
        )
        uncond_factor = torch.clamp(1.0 - 0.85 * horm_next, min=0.10)
        stress_drive = (2.8 * p + 3.6 * s_drug) * self.drug_sensitivity * uncond_factor
        stress_next = torch.clamp(stress + dt * (stress_drive - 0.35 * stress), 0.0, 2.5)

        rec_next = torch.clamp(
            rec_mem + dt * ((2.0 * s_reox + 0.8 * s_hyp) * (0.3 + horm_next) - 0.25 * rec_mem),
            0.0,
            1.5,
        )
        z_next = torch.stack([hif_next, stress_next, horm_next, rec_next], dim=-1)

        # 1. Uptake V_max in [0, V_max_cap]
        base_uptake = 0.0028 * self.uptake_scale * torch.sigmoid(5.0 * (c - 0.02))
        metabolic_mod = 1.0 - 0.14 * torch.tanh(hif_next) + 0.22 * horm_next - 0.12 * torch.tanh(stress_next)
        V_max = torch.clamp(base_uptake * metabolic_mod, 0.0, cfg.V_max_cap)

        # 2. Proliferation r_prol in [0, r_prol_cap]
        # Calibrated for n_active=80, n_slots=320 so prol_scale <= 1.45 never overflows 320 slots
        c_prol_thresh = max(0.36, min(0.70, 0.54 - 0.14 * (self.hypoxia_tolerance - 1.0)))
        oxy_drive = torch.sigmoid(7.0 * (c - c_prol_thresh))
        crowd_inhib = torch.sigmoid(4.0 * (1.12 - rho))
        stress_arrest = 1.0 / (1.0 + 3.5 * stress_next * uncond_factor)
        drug_suppress = 1.0 / (1.0 + 2.8 * self.drug_sensitivity * p * uncond_factor)
        prol_raw = (
            0.18 * self.prol_scale * oxy_drive * crowd_inhib * drug_suppress * stress_arrest
            + 0.14 * self.hormesis_gain * horm_next * oxy_drive
            + 0.05 * rec_next * oxy_drive
        )
        r_prol = torch.clamp(prol_raw, 0.0, cfg.r_prol_cap)

        # 3. Death r_death in [0, r_death_cap]
        anoxic_death = (
            0.80
            * hyp_sens
            * torch.sigmoid(12.0 * (c_hyp_thresh - c))
            * torch.clamp(1.0 - 0.30 * horm_next, min=0.50)
        )
        hyp_shock_death = 0.42 * hyp_sens * s_hyp * uncond_factor
        drug_death = (
            1.15
            * self.drug_sensitivity
            * (p / (p + 0.14))
            * (0.35 + 0.65 * oxy_drive)
            * uncond_factor
        )
        delayed_stress_death = 0.24 * self.drug_sensitivity * stress_next * uncond_factor
        drug_shock_death = 0.65 * self.drug_sensitivity * s_drug * uncond_factor
        death_raw = (
            0.015
            + anoxic_death
            + hyp_shock_death
            + drug_death
            + delayed_stress_death
            + drug_shock_death
        )
        r_death = torch.clamp(death_raw, 0.0, cfg.r_death_cap)

        # 4. Chemotaxis chi in [-0.04, 0.04] subset [-chi_cap, chi_cap]
        chi_raw = (
            (0.022 * torch.sigmoid(5.0 * (c - 0.22)) + 0.015 * torch.tanh(grad_c * 2.0))
            * self.chemo_scale
            * (1.0 - 0.35 * horm_next)
        )
        chi = torch.clamp(chi_raw, -0.04, 0.04)

        return z_next, H_next, {
            "V_max": V_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
        }


class BiopsyCohortOracle:
    """Generates reproducible multi-patient cohorts with 256-D FM omics embeddings."""

    def __init__(
        self,
        cfg: Optional[SimConfig] = None,
        seed: int = 20261226,
        omics_dim: int = 256,
    ) -> None:
        self.cfg = cfg if cfg is not None else make_sim_config(M_mech=5)
        self.seed = int(seed)
        self.omics_dim = int(omics_dim)
        self.sim = SoftTissueSimulator(self.cfg)

        # Fixed orthonormal-like linear + pathway projection from 6 biophysical traits -> R^256
        rng = np.random.default_rng(self.seed)
        raw_proj = rng.normal(0.0, 1.0, size=(len(PHENOTYPE_PARAM_KEYS), self.omics_dim))
        q_mat, _ = np.linalg.qr(raw_proj.T)  # [256, 6]
        self._proj_basis = torch.as_tensor(q_mat.T, dtype=torch.float32)  # [6, 256]

        # Secondary pathway interaction basis for non-linear gene co-expression signature
        raw_nl = rng.normal(0.0, 1.0, size=(len(PHENOTYPE_PARAM_KEYS), self.omics_dim))
        q_nl, _ = np.linalg.qr(raw_nl.T)
        self._nl_basis = torch.as_tensor(q_nl.T, dtype=torch.float32)

    def encode_phenotype_to_hfm(
        self,
        phenotype_params: Dict[str, float],
        patient_seed: int,
        noise_std: float = 0.04,
    ) -> Tensor:
        """Deterministically encode biophysical phenotype into a 256-D FM omics vector."""
        theta = torch.tensor(
            [
                (float(phenotype_params["uptake_scale"]) - 1.0) / 0.35,
                (float(phenotype_params["prol_scale"]) - 1.0) / 0.35,
                (float(phenotype_params["hypoxia_tolerance"]) - 1.0) / 0.35,
                (float(phenotype_params["drug_sensitivity"]) - 1.0) / 0.35,
                (float(phenotype_params["hormesis_gain"]) - 1.0) / 0.35,
                (float(phenotype_params["chemo_scale"]) - 1.0) / 0.35,
            ],
            dtype=torch.float32,
        )
        # Strong linear + mild pathway-interaction signature scaled to unit-ish variance
        signal_lin = (theta @ self._proj_basis) * math.sqrt(float(self.omics_dim) / 6.0)
        signal_nl = 0.25 * (torch.tanh(theta) @ self._nl_basis) * math.sqrt(float(self.omics_dim) / 6.0)
        rng = np.random.default_rng(self.seed + 1009 * int(patient_seed))
        gene_noise = torch.as_tensor(
            rng.normal(0.0, noise_std, size=(self.omics_dim,)),
            dtype=torch.float32,
        )
        return (signal_lin + signal_nl + gene_noise).to(dtype=torch.float32)

    def get_id_cohort(self, T_steps: int = 20) -> List[BiopsyPatient]:
        """Return 6 heterogeneous ID biopsy patients paired with single-pulse/constant protocols."""
        T = int(T_steps)
        specs = [
            {
                "name": "id_normoxic_basal",
                "params": {
                    "uptake_scale": 0.95,
                    "prol_scale": 1.05,
                    "hypoxia_tolerance": 1.00,
                    "drug_sensitivity": 0.95,
                    "hormesis_gain": 0.90,
                    "chemo_scale": 0.95,
                },
                "c": [1.0] * T,
                "p": [0.0] * T,
            },
            {
                "name": "id_fast_proliferative",
                "params": {
                    "uptake_scale": 1.25,
                    "prol_scale": 1.38,
                    "hypoxia_tolerance": 0.88,
                    "drug_sensitivity": 1.05,
                    "hormesis_gain": 1.00,
                    "chemo_scale": 1.15,
                },
                "c": [1.0] * T,
                "p": [0.0] * T,
            },
            {
                "name": "id_hypoxia_adapted",
                "params": {
                    "uptake_scale": 0.68,
                    "prol_scale": 0.88,
                    "hypoxia_tolerance": 1.40,
                    "drug_sensitivity": 0.75,
                    "hormesis_gain": 1.35,
                    "chemo_scale": 1.05,
                },
                "c": [0.60 if 3 <= t <= 9 else 1.0 for t in range(T)],
                "p": [0.0] * T,
            },
            {
                "name": "id_hypoxia_vulnerable",
                "params": {
                    "uptake_scale": 1.35,
                    "prol_scale": 0.85,
                    "hypoxia_tolerance": 0.45,
                    "drug_sensitivity": 1.15,
                    "hormesis_gain": 0.70,
                    "chemo_scale": 0.85,
                },
                "c": [0.55 if 2 <= t <= 7 else 1.0 for t in range(T)],
                "p": [0.0] * T,
            },
            {
                "name": "id_drug_sensitive",
                "params": {
                    "uptake_scale": 1.05,
                    "prol_scale": 1.05,
                    "hypoxia_tolerance": 0.95,
                    "drug_sensitivity": 1.45,
                    "hormesis_gain": 0.65,
                    "chemo_scale": 0.90,
                },
                "c": [1.0] * T,
                "p": [0.45 if 2 <= t <= 7 else 0.0 for t in range(T)],
            },
            {
                "name": "id_drug_tolerant_slow",
                "params": {
                    "uptake_scale": 0.60,
                    "prol_scale": 0.52,
                    "hypoxia_tolerance": 1.20,
                    "drug_sensitivity": 0.32,
                    "hormesis_gain": 1.35,
                    "chemo_scale": 1.25,
                },
                "c": [1.0] * T,
                "p": [0.40 if 3 <= t <= 9 else 0.0 for t in range(T)],
            },
        ]
        patients: List[BiopsyPatient] = []
        for idx, sp in enumerate(specs):
            h_fm = self.encode_phenotype_to_hfm(sp["params"], patient_seed=100 + idx)
            patients.append(
                BiopsyPatient(
                    patient_id=idx,
                    name=sp["name"],
                    split="id",
                    h_fm=h_fm,
                    phenotype_params=dict(sp["params"]),
                    c_ext_schedule=list(sp["c"]),
                    p_ext_schedule=list(sp["p"]),
                )
            )
        return patients

    def get_ood_eval_cohort(self, T_steps: int = 24) -> List[BiopsyPatient]:
        """Return 4 unseen OOD patients under severe out-of-envelope multipulse schedules."""
        T = int(T_steps)
        specs = [
            {
                "name": "ood_high_efflux_resistant",
                "params": {
                    "uptake_scale": 1.22,
                    "prol_scale": 1.35,
                    "hypoxia_tolerance": 1.18,
                    "drug_sensitivity": 0.35,
                    "hormesis_gain": 1.15,
                    "chemo_scale": 1.10,
                },
                # High-dose double-pulse drug + mild hypoxia bridge outside ID envelope
                "c": [0.42 if 4 <= t <= 6 else 1.0 for t in range(T)],
                "p": [1.05 if (7 <= t <= 10 or 16 <= t <= 19) else 0.0 for t in range(T)],
            },
            {
                "name": "ood_warburg_hypermetabolic",
                "params": {
                    "uptake_scale": 1.45,
                    "prol_scale": 1.28,
                    "hypoxia_tolerance": 0.48,
                    "drug_sensitivity": 1.25,
                    "hormesis_gain": 0.65,
                    "chemo_scale": 0.90,
                },
                # Severe intermittent hypoxia multipulse + high drug hit
                "c": [0.16 if (4 <= t <= 8 or 14 <= t <= 17) else 1.0 for t in range(T)],
                "p": [0.95 if 10 <= t <= 13 else 0.0 for t in range(T)],
            },
            {
                "name": "ood_hormetic_rebound",
                "params": {
                    "uptake_scale": 1.05,
                    "prol_scale": 1.15,
                    "hypoxia_tolerance": 1.38,
                    "drug_sensitivity": 0.72,
                    "hormesis_gain": 1.60,
                    "chemo_scale": 1.00,
                },
                # Severe hypoxic preconditioning followed by high-dose drug multipulse
                "c": [0.22 if 3 <= t <= 7 else (0.32 if 15 <= t <= 18 else 1.0) for t in range(T)],
                "p": [0.90 if 10 <= t <= 13 else 0.0 for t in range(T)],
            },
            {
                "name": "ood_invasive_quiescent",
                "params": {
                    "uptake_scale": 0.58,
                    "prol_scale": 0.52,
                    "hypoxia_tolerance": 1.25,
                    "drug_sensitivity": 1.50,
                    "hormesis_gain": 0.80,
                    "chemo_scale": 1.55,
                },
                # Alternating severe hypoxia and intense double-pulse high-dose drug
                "c": [0.18 if 5 <= t <= 9 else 1.0 for t in range(T)],
                "p": [1.20 if (10 <= t <= 13 or 18 <= t <= 20) else 0.0 for t in range(T)],
            },
        ]
        patients: List[BiopsyPatient] = []
        for idx, sp in enumerate(specs):
            h_fm = self.encode_phenotype_to_hfm(sp["params"], patient_seed=500 + idx)
            patients.append(
                BiopsyPatient(
                    patient_id=100 + idx,
                    name=sp["name"],
                    split="ood_eval",
                    h_fm=h_fm,
                    phenotype_params=dict(sp["params"]),
                    c_ext_schedule=list(sp["c"]),
                    p_ext_schedule=list(sp["p"]),
                )
            )
        return patients

    def get_ood_pool(
        self,
        n_pool: int = 12,
        T_steps: int = 24,
        seed: int = 9001,
    ) -> List[BiopsyPatient]:
        """Return unseen OOD pool with ~1/3 high-D_OOD silent-collapse and ~2/3 near-ID candidates."""
        if int(n_pool) < 12:
            raise ValueError(f"n_pool must be >= 12, got {n_pool}.")
        T = int(T_steps)
        rng = np.random.default_rng(int(seed))

        # Canonical high-risk / silent-collapse OOD candidates closely aligned with ood_eval regime
        silent_ood_templates: List[Dict[str, Any]] = [
            {
                "name": "pool_silent_warburg_shock",
                "params": {
                    "uptake_scale": 1.42,
                    "prol_scale": 1.24,
                    "hypoxia_tolerance": 0.50,
                    "drug_sensitivity": 1.32,
                    "hormesis_gain": 0.65,
                    "chemo_scale": 0.92,
                },
                "c": [0.16 if (4 <= t <= 8 or 14 <= t <= 17) else 1.0 for t in range(T)],
                "p": [0.95 if 10 <= t <= 13 else 0.0 for t in range(T)],
                "is_silent_ood": True,
            },
            {
                "name": "pool_silent_efflux_double",
                "params": {
                    "uptake_scale": 1.20,
                    "prol_scale": 1.34,
                    "hypoxia_tolerance": 1.15,
                    "drug_sensitivity": 0.36,
                    "hormesis_gain": 1.18,
                    "chemo_scale": 1.12,
                },
                "c": [0.35 if 4 <= t <= 7 else 1.0 for t in range(T)],
                "p": [1.10 if (8 <= t <= 11 or 16 <= t <= 19) else 0.0 for t in range(T)],
                "is_silent_ood": True,
            },
            {
                "name": "pool_silent_hormetic_multipulse",
                "params": {
                    "uptake_scale": 1.08,
                    "prol_scale": 1.18,
                    "hypoxia_tolerance": 1.36,
                    "drug_sensitivity": 0.70,
                    "hormesis_gain": 1.58,
                    "chemo_scale": 1.02,
                },
                "c": [0.22 if 3 <= t <= 7 else (0.30 if 15 <= t <= 18 else 1.0) for t in range(T)],
                "p": [0.92 if 10 <= t <= 13 else 0.0 for t in range(T)],
                "is_silent_ood": True,
            },
            {
                "name": "pool_silent_invasive_arrest",
                "params": {
                    "uptake_scale": 0.56,
                    "prol_scale": 0.54,
                    "hypoxia_tolerance": 1.26,
                    "drug_sensitivity": 1.48,
                    "hormesis_gain": 0.78,
                    "chemo_scale": 1.52,
                },
                "c": [0.18 if 5 <= t <= 9 else 1.0 for t in range(T)],
                "p": [1.22 if (10 <= t <= 13 or 17 <= t <= 20) else 0.0 for t in range(T)],
                "is_silent_ood": True,
            },
            {
                "name": "pool_silent_anoxic_collapse",
                "params": {
                    "uptake_scale": 1.45,
                    "prol_scale": 0.90,
                    "hypoxia_tolerance": 0.45,
                    "drug_sensitivity": 1.40,
                    "hormesis_gain": 0.55,
                    "chemo_scale": 1.20,
                },
                "c": [0.15 if (3 <= t <= 7 or 13 <= t <= 17) else 1.0 for t in range(T)],
                "p": [1.00 if 9 <= t <= 12 else 0.0 for t in range(T)],
                "is_silent_ood": True,
            },
            {
                "name": "pool_silent_rebound_surge",
                "params": {
                    "uptake_scale": 1.15,
                    "prol_scale": 1.38,
                    "hypoxia_tolerance": 1.30,
                    "drug_sensitivity": 0.55,
                    "hormesis_gain": 1.52,
                    "chemo_scale": 1.35,
                },
                "c": [0.24 if 4 <= t <= 8 else 1.0 for t in range(T)],
                "p": [1.15 if (10 <= t <= 13 or 17 <= t <= 19) else 0.0 for t in range(T)],
                "is_silent_ood": True,
            },
        ]

        # Keep ~1/3 silent/high-D_OOD (4 when n_pool=12, 6 when n_pool=18) and ~2/3 near-ID
        n_high_ood = min(len(silent_ood_templates), max(4, int(n_pool) // 3))
        pool_specs: List[Dict[str, Any]] = list(silent_ood_templates[:n_high_ood])

        for j in range(int(n_pool) - len(pool_specs)):
            # Near-ID mild phenotypes & mild single-pulse protocols inside ID sensory envelope
            params = {
                "uptake_scale": float(np.clip(1.0 + rng.uniform(-0.18, 0.18), 0.70, 1.30)),
                "prol_scale": float(np.clip(1.0 + rng.uniform(-0.18, 0.18), 0.70, 1.30)),
                "hypoxia_tolerance": float(np.clip(1.0 + rng.uniform(-0.15, 0.15), 0.75, 1.25)),
                "drug_sensitivity": float(np.clip(1.0 + rng.uniform(-0.18, 0.18), 0.70, 1.30)),
                "hormesis_gain": float(np.clip(1.0 + rng.uniform(-0.15, 0.15), 0.75, 1.25)),
                "chemo_scale": float(np.clip(1.0 + rng.uniform(-0.15, 0.15), 0.75, 1.25)),
            }
            if j % 2 == 0:
                c_sch = [0.75 if 6 <= t <= 8 else 1.0 for t in range(T)]
                p_sch = [0.0] * T
            else:
                c_sch = [1.0] * T
                p_sch = [0.20 if 7 <= t <= 9 else 0.0 for t in range(T)]
            pool_specs.append(
                {
                    "name": f"pool_near_id_{j}",
                    "params": params,
                    "c": c_sch,
                    "p": p_sch,
                    "is_silent_ood": False,
                }
            )

        patients: List[BiopsyPatient] = []
        for idx, sp in enumerate(pool_specs):
            h_fm = self.encode_phenotype_to_hfm(sp["params"], patient_seed=900 + idx)
            patients.append(
                BiopsyPatient(
                    patient_id=200 + idx,
                    name=sp["name"],
                    split="ood_pool",
                    h_fm=h_fm,
                    phenotype_params=dict(sp["params"]),
                    c_ext_schedule=list(sp["c"]),
                    p_ext_schedule=list(sp["p"]),
                    metadata={"is_silent_ood": bool(sp["is_silent_ood"])},
                )
            )
        return patients

    @torch.no_grad()
    def simulate_patient(
        self,
        patient: BiopsyPatient,
        init_state: Optional[SoftState] = None,
        c_ext_schedule: Optional[Sequence[float]] = None,
        p_ext_schedule: Optional[Sequence[float]] = None,
        T_steps: Optional[int] = None,
        n_active: int = 80,
        n_slots: int = 320,
        radius: float = 0.25,
        n_bins: int = 12,
        seed_offset: int = 0,
    ) -> Dict[str, Any]:
        """Roll out patient mechanistic ground-truth via SoftTissueSimulator (M_mech >= 5)."""
        cfg = self.cfg
        c_sched = list(c_ext_schedule if c_ext_schedule is not None else patient.c_ext_schedule)
        p_sched = list(p_ext_schedule if p_ext_schedule is not None else patient.p_ext_schedule)
        T = int(T_steps if T_steps is not None else len(c_sched))
        if T <= 0:
            raise ValueError(f"T_steps must be positive, got {T}.")
        if len(c_sched) < T:
            c_sched = c_sched + [c_sched[-1]] * (T - len(c_sched))
        if len(p_sched) < T:
            p_sched = p_sched + [p_sched[-1]] * (T - len(p_sched))

        gt_micro = PatientGroundTruthMicroModel(cfg=cfg, phenotype_params=patient.phenotype_params)
        dt_val = float(cfg.dt)
        c0 = float(c_sched[0])
        p0 = float(p_sched[0])

        if init_state is None:
            state = self.sim.init_state(
                n_active=n_active,
                n_slots=n_slots,
                radius=radius,
                c_ext=c0,
                p_ext=p0,
                seed=self.seed + int(patient.patient_id) * 31 + int(seed_offset),
            )
        else:
            state = detach_soft_state(init_state)

        public_initial_state = SoftState(
            x=state.x.detach().clone(),
            z=torch.zeros_like(state.z),
            H=state.H.detach().clone(),
            w=state.w.detach().clone(),
            d=state.d.detach().clone(),
            c_grid=state.c_grid.detach().clone(),
            p_grid=state.p_grid.detach().clone(),
            t=float(state.t),
        )

        # Initial t=0 macroscopic rates
        m0 = torch.clamp(state.w + state.d, min=0.0, max=1.0)
        act_mask0 = m0 >= 1e-3
        act_idx0 = torch.nonzero(act_mask0, as_tuple=False).squeeze(-1)
        if act_idx0.numel() > 0:
            x0_a = state.x[act_idx0]
            m0_a = m0[act_idx0]
            _, rho0_a = compute_soft_forces(x0_a, m0_a, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)
            c0_a = cic_gather(state.c_grid, x0_a, cfg.L)
            p0_a = cic_gather(state.p_grid, x0_a, cfg.L)
            gc0_a = cic_gradient(state.c_grid, x0_a, cfg.L)
            gc0_n = torch.sqrt((gc0_a * gc0_a).sum(dim=-1) + 1e-16)
            u0_a = torch.stack([c0_a, p0_a, rho0_a, gc0_n], dim=-1)
            _, _, r0_a = gt_micro.forward_step(u0_a, state.z[act_idx0], state.H[act_idx0], dt_val)
            zero_f = torch.zeros_like(state.w)
            rp0 = zero_f.index_copy(0, act_idx0, r0_a["r_prol"])
            rd0 = zero_f.index_copy(0, act_idx0, r0_a["r_death"])
        else:
            rp0 = torch.zeros_like(state.w)
            rd0 = torch.zeros_like(state.w)

        obs_list: List[Dict[str, Tensor]] = [
            compute_macro_observables(
                state.x,
                state.w,
                state.d,
                rp0,
                rd0,
                L=cfg.L,
                n_bins=n_bins,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
            )
        ]

        # Micro summaries for StaticFMDirectPredictor 46-channel ID supervision (never exposed to TAN students)
        micro_summary_rows: List[Tensor] = []
        overflow_total = 0

        cur = state
        for t_idx in range(T):
            c_ext_t = float(c_sched[t_idx])
            p_ext_t = float(p_sched[t_idx])
            cur, stats = self.sim.step(cur, gt_micro, c_ext=c_ext_t, p_ext=p_ext_t, dt=dt_val)
            overflow_total += int(stats.get("slot_overflow_count", 0))

            obs = compute_macro_observables(
                cur.x,
                cur.w,
                cur.d,
                stats["r_prol"],
                stats["r_death"],
                L=cfg.L,
                n_bins=n_bins,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
            )
            obs_list.append(obs)

            act_m = (cur.w + cur.d) >= 1e-3
            if act_m.any():
                v_mean = stats["V_max"][act_m].mean()
                rp_mean = stats["r_prol"][act_m].mean()
                rd_mean = stats["r_death"][act_m].mean()
            else:
                v_mean = torch.zeros((), dtype=torch.float32)
                rp_mean = torch.zeros((), dtype=torch.float32)
                rd_mean = torch.zeros((), dtype=torch.float32)
            micro_summary_rows.append(
                torch.stack(
                    [
                        v_mean,
                        rp_mean,
                        rd_mean,
                        cur.c_grid.min(),
                        cur.c_grid.max(),
                        cur.p_grid.min(),
                        cur.p_grid.max(),
                    ]
                ).detach()
            )

        keys = list(obs_list[0].keys())
        targets: Dict[str, Tensor] = {
            k: torch.stack([o[k].detach() for o in obs_list], dim=0) for k in keys
        }
        micro_summary = torch.stack(micro_summary_rows, dim=0)  # [T, 7]

        return {
            "patient": patient,
            "initial_state": public_initial_state,
            "targets": targets,
            "micro_summary": micro_summary,
            "c_ext": c_sched[:T],
            "p_ext": p_sched[:T],
            "T_total": T,
            "dt": dt_val,
            "slot_overflow_total": int(overflow_total),
        }


class StaticFMDirectPredictor(nn.Module):
    """High-capacity unconstrained static FM omics MLP predictor (P > 65,000).

    Directly maps [h_fm (256), bulk_cond (8)] -> 46 outputs:
    - 39 unconstrained macroscopic channels (M_alive, M_necr, R_eff, rho_prol[12], rho_quiesc[12], rho_necr[12])
    - 7 surrogate micro/field channels (V_max, r_prol, r_death, c_grid_min, c_grid_max, p_grid_min, p_grid_max)
    """

    def __init__(self, omics_dim: int = 256, cond_dim: int = 8, n_bins: int = 12) -> None:
        super().__init__()
        self.omics_dim = int(omics_dim)
        self.cond_dim = int(cond_dim)
        self.n_bins = int(n_bins)
        in_dim = self.omics_dim + self.cond_dim
        out_dim = 3 + 3 * self.n_bins + 7  # 46 for n_bins=12
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    @staticmethod
    def build_cond_features(
        c_sched: Sequence[float],
        p_sched: Sequence[float],
        t_idx: int,
        init_biomass: float,
        horizon_norm: float = 20.0,
    ) -> Tensor:
        """Build 8-D bulk conditioning summary at step t_idx (1-indexed)."""
        k = max(1, min(int(t_idx), len(c_sched)))
        c_pref = np.asarray(c_sched[:k], dtype=np.float32)
        p_pref = np.asarray(p_sched[:k], dtype=np.float32)
        feat = np.array(
            [
                float(np.mean(c_pref)),
                float(np.min(c_pref)),
                float(np.mean(p_pref)),
                float(np.max(p_pref)),
                float(c_sched[0]),
                float(p_sched[0]),
                float(t_idx) / float(horizon_norm),
                float(init_biomass) / 100.0,
            ],
            dtype=np.float32,
        )
        return torch.from_numpy(feat)

    def forward(self, h_fm: Tensor, cond_feat: Tensor) -> Dict[str, Tensor]:
        """Forward pass returning unconstrained 39 macro + 7 surrogate micro/field predictions."""
        squeeze = False
        if h_fm.ndim == 1:
            h_fm_b = h_fm.unsqueeze(0)
            squeeze = True
        else:
            h_fm_b = h_fm
        if cond_feat.ndim == 1:
            cond_b = cond_feat.unsqueeze(0).expand(h_fm_b.shape[0], -1)
        else:
            cond_b = cond_feat

        raw = self.net(torch.cat([h_fm_b, cond_b], dim=-1))
        b = self.n_bins
        m_alive = raw[:, 0]
        m_necr = raw[:, 1]
        r_eff = raw[:, 2]
        rho_prol = raw[:, 3 : 3 + b]
        rho_quiesc = raw[:, 3 + b : 3 + 2 * b]
        rho_necr = raw[:, 3 + 2 * b : 3 + 3 * b]
        aux_start = 3 + 3 * b
        v_max = raw[:, aux_start]
        r_prol = raw[:, aux_start + 1]
        r_death = raw[:, aux_start + 2]
        c_min = raw[:, aux_start + 3]
        c_max = raw[:, aux_start + 4]
        p_min = raw[:, aux_start + 5]
        p_max = raw[:, aux_start + 6]

        if squeeze:
            return {
                "raw": raw.squeeze(0),
                "M_alive": m_alive.squeeze(0),
                "M_necr": m_necr.squeeze(0),
                "R_eff": r_eff.squeeze(0),
                "rho_prol": rho_prol.squeeze(0),
                "rho_quiesc": rho_quiesc.squeeze(0),
                "rho_necr": rho_necr.squeeze(0),
                "V_max": v_max.squeeze(0),
                "r_prol": r_prol.squeeze(0),
                "r_death": r_death.squeeze(0),
                "c_grid_min": c_min.squeeze(0),
                "c_grid_max": c_max.squeeze(0),
                "p_grid_min": p_min.squeeze(0),
                "p_grid_max": p_max.squeeze(0),
            }

        return {
            "raw": raw,
            "M_alive": m_alive,
            "M_necr": m_necr,
            "R_eff": r_eff,
            "rho_prol": rho_prol,
            "rho_quiesc": rho_quiesc,
            "rho_necr": rho_necr,
            "V_max": v_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "c_grid_min": c_min,
            "c_grid_max": c_max,
            "p_grid_min": p_min,
            "p_grid_max": p_max,
        }

    @torch.no_grad()
    def predict_trajectory(
        self,
        h_fm: Tensor,
        c_sched: Sequence[float],
        p_sched: Sequence[float],
        init_obs: Dict[str, Tensor],
        *,
        c_init_grid_max: Optional[float] = None,
        p_init_grid_max: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Predict full trajectory and evaluate conservation residual R_cons per step."""
        self.eval()
        T = len(c_sched)
        init_biomass = float(init_obs["M_alive"].item())
        cond_seq = torch.stack(
            [
                self.build_cond_features(c_sched, p_sched, t_idx=t + 1, init_biomass=init_biomass)
                for t in range(T)
            ],
            dim=0,
        ).to(device=h_fm.device, dtype=h_fm.dtype)
        h_batch = h_fm.unsqueeze(0).expand(T, -1)
        out = self.forward(h_batch, cond_seq)

        c0_bound = float(c_sched[0]) if c_init_grid_max is None else float(c_init_grid_max)
        p0_bound = float(p_sched[0]) if p_init_grid_max is None else float(p_init_grid_max)
        c_bound = max(c0_bound, float(max(c_sched)))
        p_bound = max(p0_bound, float(max(p_sched)), 1e-8)

        r_cons_list: List[float] = []
        for t in range(T):
            c_pair = torch.stack([out["c_grid_min"][t], out["c_grid_max"][t]])
            p_pair = torch.stack([out["p_grid_min"][t], out["p_grid_max"][t]])
            cons = compute_conservation_residual(
                V_max=out["V_max"][t : t + 1],
                r_prol=out["r_prol"][t : t + 1],
                r_death=out["r_death"][t : t + 1],
                c_grid=c_pair,
                p_grid=p_pair,
                c_max_bound=c_bound,
                p_max_bound=p_bound,
                tol=1e-6,
            )
            r_cons_list.append(float(cons["R_cons"]))

        preds = {k: out[k].detach().clone() for k in MACRO_KEYS}
        c_grid_summary = torch.stack([out["c_grid_min"], out["c_grid_max"]], dim=-1).detach().clone()
        p_grid_summary = torch.stack([out["p_grid_min"], out["p_grid_max"]], dim=-1).detach().clone()
        return {
            "preds": preds,
            "V_max": out["V_max"].detach().clone(),
            "r_prol": out["r_prol"].detach().clone(),
            "r_death": out["r_death"].detach().clone(),
            "c_grid_summary": c_grid_summary,
            "p_grid_summary": p_grid_summary,
            "R_cons": r_cons_list,
            "max_R_cons": float(max(r_cons_list)) if r_cons_list else 0.0,
        }


def _init_tan_balanced(cell: M3TANCell) -> None:
    """Apply balanced initial scaling so tanh gates stay in active gradient regime."""
    with torch.no_grad():
        for proj in (*cell.q_projs, *cell.k_projs, *cell.v_projs):
            proj.weight.div_(1.5)
        for proj in cell.k_projs:
            proj.weight[:, 3].mul_(0.25)
        for proj in cell.v_projs:
            proj.weight[:, 3].mul_(0.25)
        for proj in cell.q_projs:
            proj.weight[:, 7].mul_(0.25)

        cell.W_s.weight.div_(1.6)
        cell.state_mlp[0].weight.div_(1.6)
        cell.state_mlp[0].weight[:, 3].mul_(0.25)
        cell.state_mlp[2].weight.div_(1.6)

        cell.readout_mlp[0].weight.div_(1.4)
        cell.readout_mlp[0].weight[:, 7].mul_(0.25)
        if cell.readout_mlp[-1].bias is not None:
            cell.readout_mlp[-1].bias.copy_(
                torch.tensor([0.7, 0.25, -1.8, 0.0], dtype=cell.readout_mlp[-1].bias.dtype)
            )


class FMTeacherToTANStudent(nn.Module):
    """Offline t=0 FM Teacher -> Physics-Locked 578p M3TANCell Student with amortized FiLM."""

    FILM_DIM: int = 56  # 16 gamma_state + 16 beta_state + 12 gamma_ro + 12 beta_ro

    def __init__(
        self,
        cfg: Optional[SimConfig] = None,
        omics_dim: int = 256,
        lambda_max: Optional[float] = 2.0,
    ) -> None:
        super().__init__()
        eff_cfg = cfg if cfg is not None else make_sim_config(M_mech=5)
        self.omics_dim = int(omics_dim)
        self.backbone = M3TANCell(
            cfg=eff_cfg,
            latent_integrator="exp_euler",
            lambda_max=lambda_max,
        )
        _init_tan_balanced(self.backbone)
        # Compact offline t=0 teacher adapter: LayerNorm(256) -> Linear(256, 32) -> Tanh -> Linear(32, 60)
        lin1 = nn.Linear(self.omics_dim, 32)
        lin2 = nn.Linear(32, self.backbone.d_z + self.FILM_DIM)  # 4 + 56 = 60
        with torch.no_grad():
            nn.init.orthogonal_(lin1.weight, gain=0.45)
            nn.init.zeros_(lin1.bias)
            nn.init.orthogonal_(lin2.weight, gain=0.10)
            nn.init.zeros_(lin2.bias)
        self.teacher_adapter = nn.Sequential(
            nn.LayerNorm(self.omics_dim),
            lin1,
            nn.Tanh(),
            lin2,
        )

        # Direct sub-layer handles for zero-dispatch forward_step
        self._s0: nn.Linear = self.backbone.state_mlp[0]
        self._s1: nn.Linear = self.backbone.state_mlp[2]
        self._ro0: nn.Linear = self.backbone.readout_mlp[0]
        self._ro1: nn.Linear = self.backbone.readout_mlp[2]

        self._cached_film: Optional[Tuple[Tensor, Tensor, Tensor, Tensor]] = None
        self.t0_teacher_calls: int = 0
        self.rollout_teacher_calls: int = 0

    # --- Compatibility proxies for compute_latent_bound_Bz & TriModalTrustMonitor ---
    @property
    def alpha_z_raw(self) -> nn.Parameter:
        return self.backbone.alpha_z_raw

    @property
    def lambda_raw(self) -> nn.Parameter:
        return self.backbone.lambda_raw

    @property
    def lambda_max(self) -> Optional[float]:
        return self.backbone.lambda_max

    @property
    def V_max_cap(self) -> float:
        return self.backbone.V_max_cap

    @property
    def r_prol_cap(self) -> float:
        return self.backbone.r_prol_cap

    @property
    def r_death_cap(self) -> float:
        return self.backbone.r_death_cap

    @property
    def chi_cap(self) -> float:
        return self.backbone.chi_cap

    @property
    def window_size(self) -> int:
        return self.backbone.window_size

    @property
    def d_z(self) -> int:
        return self.backbone.d_z

    @property
    def d_u(self) -> int:
        return self.backbone.d_u

    # --- Audit & SRAM footprint methods ---
    def backbone_param_count(self) -> int:
        return count_parameters(self.backbone)

    def teacher_param_count(self) -> int:
        return count_parameters(self.teacher_adapter)

    def cell_step_active_floats(self) -> int:
        return self.backbone_param_count() + self.FILM_DIM

    def sram_footprint_bytes(self) -> int:
        return self.cell_step_active_floats() * 4

    def _compute_Bz_exact(self) -> float:
        alpha_z = F.softplus(self.backbone.alpha_z_raw)
        lam = 0.10 + F.softplus(self.backbone.lambda_raw)
        if self.backbone.lambda_max is not None:
            lam = torch.clamp(lam, max=float(self.backbone.lambda_max))
        return float((alpha_z / torch.clamp(lam, min=1e-12)).max().item())

    def prepare_patient(
        self, h_fm: Tensor
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """Evaluate offline t=0 teacher adapter ONCE per patient and cache FiLM tensors."""
        self.t0_teacher_calls += 1
        self.rollout_teacher_calls = 0

        squeeze = h_fm.ndim == 1
        h_in = h_fm.unsqueeze(0) if squeeze else h_fm
        p_ref = next(self.teacher_adapter.parameters())
        h_in = h_in.to(device=p_ref.device, dtype=p_ref.dtype)

        raw = self.teacher_adapter(h_in)  # [B, 60]
        z0_raw = raw[:, : self.backbone.d_z]
        film_raw = raw[:, self.backbone.d_z :]

        B_z = self._compute_Bz_exact()
        z0_cap = min(1.0, float(B_z))
        z0_b = z0_cap * torch.tanh(z0_raw)

        gamma_state = 1.0 + 0.65 * torch.tanh(film_raw[:, 0:16])
        beta_state = 0.65 * torch.tanh(film_raw[:, 16:32])
        gamma_ro = 1.0 + 0.65 * torch.tanh(film_raw[:, 32:44])
        beta_ro = 0.65 * torch.tanh(film_raw[:, 44:56])

        # Assign fresh tensor tuple references (never .copy_(), preserving autograd across patients)
        film_tuple = (gamma_state, beta_state, gamma_ro, beta_ro)
        self._cached_film = film_tuple

        z0_out = z0_b.squeeze(0) if squeeze else z0_b
        return z0_out, film_tuple

    def inject_z0_into_state(self, base_state: SoftState, z0: Tensor) -> SoftState:
        """Out-of-place differentiable injection of z0 [4] or [1, 4] into active slots."""
        z0_vec = z0.squeeze(0) if z0.ndim == 2 else z0
        m = torch.clamp(base_state.w + base_state.d, min=0.0, max=1.0)
        act_mask = (m >= 1e-3).unsqueeze(-1)
        z0_grid = z0_vec.unsqueeze(0).expand(base_state.z.shape[0], -1).to(
            device=base_state.z.device, dtype=base_state.z.dtype
        )
        z_new = torch.where(act_mask, z0_grid, torch.zeros_like(base_state.z))
        return SoftState(
            x=base_state.x.detach().clone(),
            z=z_new,
            H=base_state.H.detach().clone(),
            w=base_state.w.detach().clone(),
            d=base_state.d.detach().clone(),
            c_grid=base_state.c_grid.detach().clone(),
            p_grid=base_state.p_grid.detach().clone(),
            t=float(base_state.t),
        )

    def forward_step(
        self,
        u: Tensor,
        z: Tensor,
        H: Tensor,
        dt: float,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Execute pure SRAM-resident physics-locked step with zero teacher_adapter calls."""
        cached = self._cached_film
        if cached is None:
            raise RuntimeError(
                "FMTeacherToTANStudent.forward_step() called before prepare_patient(h_fm)."
            )
        gamma_state, beta_state, gamma_ro, beta_ro = cached
        bb = self.backbone

        # Shift history window
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # Stage 1: Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(bb.eps_raw)
        S = F.relu(u - mu - eps)

        # Stage 2: 2-Head P1-A Metric Band-Pass Temporal Attention
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(bb.gamma_raw)
        q0 = bb.q_projs[0](zu)
        k0 = bb.k_projs[0](H_next).squeeze(-1)
        v0 = bb.v_projs[0](H_next)
        a0 = torch.softmax(-gamma[0] * (q0 - k0).pow(2), dim=-1)
        c0 = torch.bmm(a0.unsqueeze(1), v0).squeeze(1)

        q1 = bb.q_projs[1](zu)
        k1 = bb.k_projs[1](H_next).squeeze(-1)
        v1 = bb.v_projs[1](H_next)
        a1 = torch.softmax(-gamma[1] * (q1 - k1).pow(2), dim=-1)
        c1 = torch.bmm(a1.unsqueeze(1), v1).squeeze(1)
        C = torch.cat([c0, c1], dim=-1)

        # Stage 3: Bias-Free Surprise-Modulated Context Injection
        g = torch.tanh(bb.W_s(S))
        A_surp = g * C

        # Stage 4: FiLM-Modulated Dissipative Latent ODE Update (exp_euler)
        e = torch.cat([u, C, A_surp, z], dim=-1)
        h_s = torch.tanh(self._s0(e))
        h_s = gamma_state * h_s + beta_state
        phi_e = torch.tanh(self._s1(h_s))

        alpha_z = F.softplus(bb.alpha_z_raw)
        lam = 0.10 + F.softplus(bb.lambda_raw)
        if bb.lambda_max is not None:
            lam = torch.clamp(lam, max=float(bb.lambda_max))
        dt_f = float(dt)
        x_lam = lam * dt_f
        decay = torch.exp(-x_lam)
        phi_scale = torch.where(
            x_lam > 1e-6,
            -torch.expm1(-x_lam) / torch.clamp(lam, min=1e-12),
            dt_f * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0),
        )
        z_next = decay * z + phi_scale * (alpha_z * phi_e)

        # Stage 5: FiLM-Modulated Physics-Locked Phenotypic Readout Head
        h_r = torch.tanh(self._ro0(torch.cat([z_next, u], dim=-1)))
        h_r = gamma_ro * h_r + beta_ro
        logits = self._ro1(h_r)
        out = bb._apply_physical_locks(logits)
        return z_next, H_next, out


class ColdStartM3(M3TANCell):
    """Unconditioned 578p M3TANCell baseline (exp_euler, M_mech>=5, z0=0, no FiLM)."""

    model_name = "ColdStartM3"

    def __init__(
        self,
        cfg: Optional[SimConfig] = None,
        lambda_max: Optional[float] = 2.0,
    ) -> None:
        eff_cfg = cfg if cfg is not None else make_sim_config(M_mech=5)
        super().__init__(
            cfg=eff_cfg,
            latent_integrator="exp_euler",
            lambda_max=lambda_max,
        )
        _init_tan_balanced(self)


def _compute_macro_window_loss(
    pred_steps: List[Tuple[int, Dict[str, Tensor], Tensor, Tensor]],
    gt_targets: Dict[str, Tensor],
    scales: Dict[str, float],
    vmax_smooth_weight: float = 1e-2,
) -> Tensor:
    """Strictly macroscopic trajectory loss + phenotypic V_max smoothness regularizer."""
    weights = {
        "M_alive": 4.0,
        "M_necr": 5.5,
        "R_eff": 3.0,
        "rho_prol": 1.0,
        "rho_quiesc": 1.0,
        "rho_necr": 3.0,
    }
    w_sum = float(sum(weights.values()))
    total = torch.zeros((), dtype=torch.float32)
    prev_vmax: Optional[Tensor] = None
    prev_active: Optional[Tensor] = None
    reg_term = torch.zeros((), dtype=torch.float32)
    n_reg = 0

    for t_target, obs_dict, vmax, active_mask in pred_steps:
        if prev_vmax is not None and active_mask.any():
            both = active_mask & prev_active
            if both.any():
                diff = (vmax[both] - prev_vmax[both]) / float(DEFAULT_V_MAX_CAP)
                reg_term = reg_term + (diff * diff).mean()
                n_reg += 1
        prev_vmax = vmax
        prev_active = active_mask

        step_loss = torch.zeros((), dtype=torch.float32)
        for k in MACRO_KEYS:
            pred_val = obs_dict[k]
            tgt_val = gt_targets[k][t_target].to(dtype=pred_val.dtype, device=pred_val.device)
            s = float(scales[k])
            pn = pred_val / s
            tn = tgt_val / s
            huber = F.smooth_l1_loss(pn, tn, beta=1.0)
            mse = F.mse_loss(pn, tn)
            step_loss = step_loss + weights[k] * (0.25 * huber + 0.75 * mse)
        total = total + (step_loss / w_sum)

    total = total / float(max(1, len(pred_steps)))
    if n_reg > 0 and vmax_smooth_weight > 0.0:
        total = total + float(vmax_smooth_weight) * (reg_term / float(n_reg))
    return total


def fit_static_fm_predictor(
    model: StaticFMDirectPredictor,
    id_rollouts: Sequence[Dict[str, Any]],
    *,
    t_max_train: int = 6,
    n_iters: int = 400,
    lr: float = 3e-3,
    weight_decay: float = 1e-5,
    seed: int = 0,
) -> Dict[str, Any]:
    """Fit StaticFMDirectPredictor on short-horizon (t <= 6) ID bulk slices across all 46 channels."""
    torch.manual_seed(int(seed))
    model.train()

    xs_h: List[Tensor] = []
    xs_c: List[Tensor] = []
    ys: List[Tensor] = []

    for r in id_rollouts:
        pat: BiopsyPatient = r["patient"]
        tgts: Dict[str, Tensor] = r["targets"]
        micro_sum: Tensor = r["micro_summary"]  # [T, 7]
        c_sched: Sequence[float] = r["c_ext"]
        p_sched: Sequence[float] = r["p_ext"]
        init_m = float(tgts["M_alive"][0].item())
        T_avail = min(int(t_max_train), int(r["T_total"]))

        for t_idx in range(1, T_avail + 1):
            cond = model.build_cond_features(c_sched, p_sched, t_idx=t_idx, init_biomass=init_m)
            target_vec = torch.cat(
                [
                    tgts["M_alive"][t_idx].reshape(1),
                    tgts["M_necr"][t_idx].reshape(1),
                    tgts["R_eff"][t_idx].reshape(1),
                    tgts["rho_prol"][t_idx].reshape(-1),
                    tgts["rho_quiesc"][t_idx].reshape(-1),
                    tgts["rho_necr"][t_idx].reshape(-1),
                    micro_sum[t_idx - 1].reshape(-1),
                ],
                dim=0,
            ).float()
            xs_h.append(pat.h_fm.float())
            xs_c.append(cond.float())
            ys.append(target_vec)

    H_train = torch.stack(xs_h, dim=0)
    C_train = torch.stack(xs_c, dim=0)
    Y_train = torch.stack(ys, dim=0)

    # Channel normalization scales across all 46 supervised targets
    y_std = torch.clamp(Y_train.std(dim=0), min=1e-4)
    # Tight scales on the 7 micro/field channels so ID R_cons is well-fitted near 0
    y_std[39] = max(float(y_std[39].item()), 5e-4)  # V_max
    y_std[40] = max(float(y_std[40].item()), 0.05)  # r_prol
    y_std[41] = max(float(y_std[41].item()), 0.05)  # r_death
    y_std[42:46] = torch.clamp(y_std[42:46], min=0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, n_iters), eta_min=lr * 0.1
    )

    losses: List[float] = []
    for _ in range(int(n_iters)):
        optimizer.zero_grad(set_to_none=True)
        out = model(H_train, C_train)
        pred = out["raw"]
        loss = F.mse_loss(pred / y_std.unsqueeze(0), Y_train / y_std.unsqueeze(0))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().item()))

    model.eval()
    return {"loss_history": losses, "final_loss": losses[-1] if losses else 0.0}


def _sample_balanced_patients(
    rng: np.random.Generator,
    n_pat: int,
    k_batch: int,
    cursor_state: List[int],
    perm_ref: List[np.ndarray],
) -> List[int]:
    """Sample k_batch patient indices ensuring balanced regime coverage when n_pat >= 6."""
    if n_pat >= 6 and k_batch >= 3:
        # Three mechanistic strata for the canonical 6 ID cohort (+ any acquired OOD patients):
        # Stratum 0: normoxic/basal (0, 1); Stratum 1: hypoxic (2, 3); Stratum 2: drug/acquired (>=4)
        strata = [
            [0, 1],
            [2, 3],
            list(range(4, n_pat)),
        ]
        chosen: List[int] = []
        for s_idx, group in enumerate(strata):
            if len(chosen) >= k_batch:
                break
            pick = int(group[cursor_state[s_idx] % len(group)])
            chosen.append(pick)
            cursor_state[s_idx] += 1
        while len(chosen) < k_batch:
            if cursor_state[3] >= n_pat:
                perm_ref[0] = rng.permutation(n_pat)
                cursor_state[3] = 0
            cand = int(perm_ref[0][cursor_state[3]])
            cursor_state[3] += 1
            if cand not in chosen:
                chosen.append(cand)
        return chosen

    chosen = []
    for _ in range(min(n_pat, k_batch)):
        if cursor_state[3] >= n_pat:
            perm_ref[0] = rng.permutation(n_pat)
            cursor_state[3] = 0
        chosen.append(int(perm_ref[0][cursor_state[3]]))
        cursor_state[3] += 1
    return chosen


def _init_teacher_from_unlabeled_hfm(
    student: FMTeacherToTANStudent,
    h_fm_list: Sequence[Tensor],
) -> None:
    """Unsupervised SVD subspace initialization of teacher_adapter.lin1 on input h_FM only.

    Restricts initial projection weights to the empirical input manifold span(H_train)
    so the ~250 orthogonal noise dimensions remain near zero and do not corrupt OOD.
    """
    if not h_fm_list:
        return
    with torch.no_grad():
        lin1: nn.Linear = student.teacher_adapter[1]  # after LayerNorm(256)
        ln: nn.LayerNorm = student.teacher_adapter[0]
        H_raw = torch.stack([h.detach().to(dtype=lin1.weight.dtype, device=lin1.weight.device) for h in h_fm_list], dim=0)
        H_norm = ln(H_raw)
        # Economy SVD: H_norm = U S V^T, V^T has shape [min(N, D), D]
        _, s_vals, vt = torch.linalg.svd(H_norm, full_matrices=False)
        k_eff = int((s_vals > 1e-4).sum().item())
        if k_eff > 0:
            n_out, d_in = lin1.weight.shape
            w_new = torch.zeros_like(lin1.weight)
            # Repeat or tile orthonormal principal directions cleanly across the 32 hidden units
            for r in range(n_out):
                dir_idx = r % k_eff
                # Blend top principal direction with mild deterministic sign diversity
                sign = 1.0 if (r // k_eff) % 2 == 0 else -1.0
                w_new[r] = sign * 0.06 * vt[dir_idx]
            lin1.weight.copy_(w_new)
            lin1.bias.zero_()


def train_fm_distilled_student(
    student: FMTeacherToTANStudent,
    sim: SoftTissueSimulator,
    train_rollouts: Sequence[Dict[str, Any]],
    scales: Dict[str, float],
    *,
    n_iters: int = 18,
    T_push: int = 4,
    patients_per_step: int = 2,
    lr_backbone: float = 1.0e-2,
    lr_teacher: float = 1.1e-2,
    readout_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
    teacher_weight_decay: float = 2e-3,
    grad_clip: float = 2.0,
    seed: int = 0,
    init_subspace: bool = True,
) -> Dict[str, Any]:
    """Differentiable multi-patient rollout distillation with guaranteed t=0 z0+FiLM autograd flow."""
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    student.train()
    cfg = sim.cfg
    dt_val = float(cfg.dt)

    n_pat = len(train_rollouts)
    if n_pat == 0:
        raise ValueError("train_rollouts must be non-empty.")

    if init_subspace:
        _init_teacher_from_unlabeled_hfm(student, [r["patient"].h_fm for r in train_rollouts])

    pool: List[Dict[str, Any]] = [
        {"p_idx": i, "step_idx": 0, "state": detach_soft_state(r["initial_state"]), "last_loss": 1.0}
        for i, r in enumerate(train_rollouts)
    ]

    ro_params = list(student.backbone.readout_mlp.parameters())
    ro_ids = {id(p) for p in ro_params}
    bb_other = [p for p in student.backbone.parameters() if id(p) not in ro_ids]
    ta_lin1_params = list(student.teacher_adapter[1].parameters())
    ta_lin1_ids = {id(p) for p in ta_lin1_params}
    ta_other_params = [p for p in student.teacher_adapter.parameters() if id(p) not in ta_lin1_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_other, "lr": float(lr_backbone), "weight_decay": float(weight_decay)},
            {"params": ro_params, "lr": float(lr_backbone) * float(readout_lr_mult), "weight_decay": float(weight_decay)},
            {"params": ta_lin1_params, "lr": float(lr_teacher) * 0.30, "weight_decay": float(teacher_weight_decay)},
            {"params": ta_other_params, "lr": float(lr_teacher), "weight_decay": float(teacher_weight_decay)},
        ],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(n_iters)), eta_min=min(lr_backbone, lr_teacher) * 0.25
    )

    loss_history: List[float] = []
    best_eval = float("inf")
    best_state = copy.deepcopy(student.state_dict())

    n_warmup = max(5, int(n_iters) // 2) if int(n_iters) >= 10 else max(2, int(n_iters) // 3)
    eval_points = {max(1, int(n_iters) * 2 // 3), max(1, int(n_iters) * 5 // 6), int(n_iters)}

    order_cursor = 0
    perm_all = rng.permutation(n_pat)

    for it in range(1, int(n_iters) + 1):
        optimizer.zero_grad(set_to_none=True)

        k_batch = min(n_pat, max(1, int(patients_per_step)))
        # Ensure every patient is covered evenly, prioritizing pulse/high-loss patients after warmup
        if order_cursor >= n_pat:
            perm_all = rng.permutation(n_pat)
            order_cursor = 0
        p0 = int(perm_all[order_cursor])
        order_cursor += 1
        chosen_patients: List[int] = [p0]
        if k_batch > 1 and n_pat > 1:
            rem = [i for i in range(n_pat) if i != p0]
            if it <= n_warmup:
                # Pair with a pulsed/necrosis-rich patient early to prevent sigmoid death trap
                pulsed_cands = [i for i in rem if float(train_rollouts[i]["targets"]["M_necr"].max().item()) > 1.0]
                if pulsed_cands and p0 not in pulsed_cands:
                    chosen_patients.append(int(pulsed_cands[it % len(pulsed_cands)]))
                else:
                    chosen_patients.append(int(rem[it % len(rem)]))
            else:
                weights_p = np.array([max(0.05, float(pool[i]["last_loss"])) for i in rem], dtype=np.float64)
                weights_p /= weights_p.sum()
                picks = rng.choice(rem, size=min(k_batch - 1, len(rem)), replace=False, p=weights_p)
                chosen_patients.extend(int(x) for x in picks)

        batch_losses: List[Tensor] = []
        has_t0_anchor = False
        for p_idx in chosen_patients:
            r = train_rollouts[p_idx]
            pat: BiopsyPatient = r["patient"]
            T_tot = int(r["T_total"])
            c_sched = r["c_ext"]
            p_sched = r["p_ext"]
            tgts = r["targets"]

            if it <= n_warmup:
                # Long pulse-bridging window (t=2..9) penetrates w<0.15 necrosis threshold cleanly
                has_pulse = any(float(p_sched[k]) > 0.05 or float(c_sched[k]) < 0.6 for k in range(T_tot))
                if has_pulse and T_tot >= 10:
                    pre_steps = 2
                    with torch.no_grad():
                        z0_pre, _ = student.prepare_patient(pat.h_fm)
                        st_pre = student.inject_z0_into_state(r["initial_state"], z0_pre)
                        for tk in range(pre_steps):
                            st_pre, _ = sim.step(st_pre, student, c_ext=float(c_sched[tk]), p_ext=float(p_sched[tk]), dt=dt_val)
                    _, _ = student.prepare_patient(pat.h_fm)
                    state = detach_soft_state(st_pre)
                    cur_step = pre_steps
                    horizon = min(7, T_tot - cur_step)
                else:
                    z0, _ = student.prepare_patient(pat.h_fm)
                    state = student.inject_z0_into_state(r["initial_state"], z0)
                    cur_step = 0
                    horizon = min(6, T_tot)
                    has_t0_anchor = True
                update_pool = False
            else:
                slot_ref = pool[p_idx]
                if slot_ref["step_idx"] >= T_tot or slot_ref["step_idx"] == 0:
                    z0, _ = student.prepare_patient(pat.h_fm)
                    state = student.inject_z0_into_state(r["initial_state"], z0)
                    cur_step = 0
                    has_t0_anchor = True
                else:
                    _, _ = student.prepare_patient(pat.h_fm)
                    state = detach_soft_state(slot_ref["state"])
                    cur_step = int(slot_ref["step_idx"])
                horizon = min(int(T_push), T_tot - cur_step)
                update_pool = True

            pred_steps: List[Tuple[int, Dict[str, Tensor], Tensor, Tensor]] = []
            for k in range(horizon):
                t_idx = cur_step + k
                next_state, stats = sim.step(
                    state,
                    student,
                    c_ext=float(c_sched[t_idx]),
                    p_ext=float(p_sched[t_idx]),
                    dt=dt_val,
                )
                obs = compute_macro_observables(
                    next_state.x,
                    next_state.w,
                    next_state.d,
                    stats["r_prol"],
                    stats["r_death"],
                    L=cfg.L,
                    n_bins=12,
                    r_eq=cfg.r_eq,
                    beta_obs=cfg.beta_obs,
                )
                active_mask = (next_state.w + next_state.d) > 1e-3
                pred_steps.append((t_idx + 1, obs, stats["V_max"], active_mask))
                state = next_state

            loss_p = _compute_macro_window_loss(pred_steps, tgts, scales)
            pool[p_idx]["last_loss"] = float(loss_p.detach().item())
            batch_losses.append(loss_p)

            if update_pool:
                next_step = cur_step + horizon
                if next_step >= T_tot:
                    pool[p_idx]["state"] = detach_soft_state(r["initial_state"])
                    pool[p_idx]["step_idx"] = 0
                else:
                    pool[p_idx]["state"] = detach_soft_state(state)
                    pool[p_idx]["step_idx"] = next_step

        # Ensure every optimization step has direct t=0 unrolled gradient to z0 + FiLM
        if not has_t0_anchor:
            p_anchor = int(chosen_patients[0])
            r_a = train_rollouts[p_anchor]
            z0_a, _ = student.prepare_patient(r_a["patient"].h_fm)
            st_a = student.inject_z0_into_state(r_a["initial_state"], z0_a)
            st_a, stats_a = sim.step(
                st_a,
                student,
                c_ext=float(r_a["c_ext"][0]),
                p_ext=float(r_a["p_ext"][0]),
                dt=dt_val,
            )
            obs_a = compute_macro_observables(
                st_a.x,
                st_a.w,
                st_a.d,
                stats_a["r_prol"],
                stats_a["r_death"],
                L=cfg.L,
                n_bins=12,
                r_eq=cfg.r_eq,
                beta_obs=cfg.beta_obs,
            )
            anchor_steps = [(1, obs_a, stats_a["V_max"], (st_a.w + st_a.d) > 1e-3)]
            batch_losses.append(0.35 * _compute_macro_window_loss(anchor_steps, r_a["targets"], scales))

        total_loss = torch.stack(batch_losses).mean()
        if total_loss.requires_grad and torch.isfinite(total_loss):
            total_loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=float(grad_clip))
            optimizer.step()
        scheduler.step()

        l_val = float(total_loss.detach().item())
        loss_history.append(l_val)

        if it in eval_points:
            ev_scores = [
                evaluate_tan_model_on_patient(sim, student, r_tr, scales)["composite_nrmse"]
                for r_tr in train_rollouts
            ]
            student.train()
            mean_ev = float(np.mean(ev_scores))
            if math.isfinite(mean_ev) and mean_ev < best_eval:
                best_eval = mean_ev
                best_state = copy.deepcopy(student.state_dict())

    if math.isfinite(best_eval):
        student.load_state_dict(best_state)
    student.eval()
    return {
        "loss_history": loss_history,
        "best_loss": float(best_eval if math.isfinite(best_eval) else (loss_history[-1] if loss_history else 0.0)),
    }


def train_cold_start_m3(
    model: ColdStartM3,
    sim: SoftTissueSimulator,
    train_rollouts: Sequence[Dict[str, Any]],
    scales: Dict[str, float],
    *,
    n_iters: int = 18,
    T_push: int = 4,
    patients_per_step: int = 2,
    lr: float = 1.0e-2,
    readout_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Train unconditioned 578p ColdStartM3 baseline on the same ID cohort (z0=0, no FiLM)."""
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    model.train()
    cfg = sim.cfg
    dt_val = float(cfg.dt)

    n_pat = len(train_rollouts)
    pool: List[Dict[str, Any]] = [
        {"p_idx": i, "step_idx": 0, "state": detach_soft_state(r["initial_state"]), "last_loss": 1.0}
        for i, r in enumerate(train_rollouts)
    ]

    ro_params = list(model.readout_mlp.parameters())
    ro_ids = {id(p) for p in ro_params}
    other_params = [p for p in model.parameters() if id(p) not in ro_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": float(lr)},
            {"params": ro_params, "lr": float(lr) * float(readout_lr_mult)},
        ],
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(n_iters)), eta_min=float(lr) * 0.25
    )

    loss_history: List[float] = []
    best_eval = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    n_warmup = max(5, int(n_iters) // 2) if int(n_iters) >= 10 else max(2, int(n_iters) // 3)
    eval_points = {max(1, int(n_iters) * 2 // 3), max(1, int(n_iters) * 5 // 6), int(n_iters)}

    order_cursor = 0
    perm_all = rng.permutation(n_pat)

    for it in range(1, int(n_iters) + 1):
        optimizer.zero_grad(set_to_none=True)
        k_batch = min(n_pat, max(1, int(patients_per_step)))
        if order_cursor >= n_pat:
            perm_all = rng.permutation(n_pat)
            order_cursor = 0
        p0 = int(perm_all[order_cursor])
        order_cursor += 1
        chosen: List[int] = [p0]
        if k_batch > 1 and n_pat > 1:
            rem = [i for i in range(n_pat) if i != p0]
            if it <= n_warmup:
                pulsed_cands = [i for i in rem if float(train_rollouts[i]["targets"]["M_necr"].max().item()) > 1.0]
                if pulsed_cands and p0 not in pulsed_cands:
                    chosen.append(int(pulsed_cands[it % len(pulsed_cands)]))
                else:
                    chosen.append(int(rem[it % len(rem)]))
            else:
                weights_p = np.array([max(0.05, float(pool[i]["last_loss"])) for i in rem], dtype=np.float64)
                weights_p /= weights_p.sum()
                picks = rng.choice(rem, size=min(k_batch - 1, len(rem)), replace=False, p=weights_p)
                chosen.extend(int(x) for x in picks)

        batch_losses: List[Tensor] = []
        for p_idx in chosen:
            r = train_rollouts[p_idx]
            T_tot = int(r["T_total"])
            c_sched = r["c_ext"]
            p_sched = r["p_ext"]
            tgts = r["targets"]

            if it <= n_warmup:
                has_pulse = any(float(p_sched[k]) > 0.05 or float(c_sched[k]) < 0.6 for k in range(T_tot))
                if has_pulse and T_tot >= 10:
                    pre_steps = 2
                    with torch.no_grad():
                        st_pre = detach_soft_state(r["initial_state"])
                        for tk in range(pre_steps):
                            st_pre, _ = sim.step(st_pre, model, c_ext=float(c_sched[tk]), p_ext=float(p_sched[tk]), dt=dt_val)
                    state = detach_soft_state(st_pre)
                    cur_step = pre_steps
                    horizon = min(7, T_tot - cur_step)
                else:
                    state = detach_soft_state(r["initial_state"])
                    cur_step = 0
                    horizon = min(6, T_tot)
                update_pool = False
            else:
                slot_ref = pool[p_idx]
                if slot_ref["step_idx"] >= T_tot or slot_ref["step_idx"] == 0:
                    state = detach_soft_state(r["initial_state"])
                    cur_step = 0
                else:
                    state = detach_soft_state(slot_ref["state"])
                    cur_step = int(slot_ref["step_idx"])
                horizon = min(int(T_push), T_tot - cur_step)
                update_pool = True

            pred_steps: List[Tuple[int, Dict[str, Tensor], Tensor, Tensor]] = []
            for k in range(horizon):
                t_idx = cur_step + k
                next_state, stats = sim.step(
                    state,
                    model,
                    c_ext=float(c_sched[t_idx]),
                    p_ext=float(p_sched[t_idx]),
                    dt=dt_val,
                )
                obs = compute_macro_observables(
                    next_state.x,
                    next_state.w,
                    next_state.d,
                    stats["r_prol"],
                    stats["r_death"],
                    L=cfg.L,
                    n_bins=12,
                    r_eq=cfg.r_eq,
                    beta_obs=cfg.beta_obs,
                )
                active_mask = (next_state.w + next_state.d) > 1e-3
                pred_steps.append((t_idx + 1, obs, stats["V_max"], active_mask))
                state = next_state

            loss_p = _compute_macro_window_loss(pred_steps, tgts, scales)
            pool[p_idx]["last_loss"] = float(loss_p.detach().item())
            batch_losses.append(loss_p)
            if update_pool:
                next_step = cur_step + horizon
                if next_step >= T_tot:
                    pool[p_idx]["state"] = detach_soft_state(r["initial_state"])
                    pool[p_idx]["step_idx"] = 0
                else:
                    pool[p_idx]["state"] = detach_soft_state(state)
                    pool[p_idx]["step_idx"] = next_step

        total_loss = torch.stack(batch_losses).mean()
        if total_loss.requires_grad and torch.isfinite(total_loss):
            total_loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))
            optimizer.step()
        scheduler.step()

        l_val = float(total_loss.detach().item())
        loss_history.append(l_val)

        if it in eval_points:
            ev_scores = [
                evaluate_tan_model_on_patient(sim, model, r_tr, scales)["composite_nrmse"]
                for r_tr in train_rollouts
            ]
            model.train()
            mean_ev = float(np.mean(ev_scores))
            if math.isfinite(mean_ev) and mean_ev < best_eval:
                best_eval = mean_ev
                best_state = copy.deepcopy(model.state_dict())

    if math.isfinite(best_eval):
        model.load_state_dict(best_state)
    model.eval()
    return {
        "loss_history": loss_history,
        "best_loss": float(best_eval if math.isfinite(best_eval) else (loss_history[-1] if loss_history else 0.0)),
    }


@torch.no_grad()
def evaluate_tan_model_on_patient(
    sim: SoftTissueSimulator,
    model: nn.Module,
    rollout_data: Dict[str, Any],
    scales: Dict[str, float],
    *,
    collect_trust_trajectories: bool = False,
) -> Dict[str, Any]:
    """Evaluate FMTeacherToTANStudent or ColdStartM3 on one patient rollout."""
    model.eval()
    cfg = sim.cfg
    dt_val = float(rollout_data.get("dt", cfg.dt))
    pat: BiopsyPatient = rollout_data["patient"]
    c_sched: Sequence[float] = rollout_data["c_ext"]
    p_sched: Sequence[float] = rollout_data["p_ext"]
    gt_targets: Dict[str, Tensor] = rollout_data["targets"]
    T = len(c_sched)

    base_state = detach_soft_state(rollout_data["initial_state"])
    if isinstance(model, FMTeacherToTANStudent):
        z0, _ = model.prepare_patient(pat.h_fm)
        state = model.inject_z0_into_state(base_state, z0)
    else:
        state = base_state

    c_bound = max(float(state.c_grid.max().item()), float(max(c_sched)))
    p_bound = max(float(state.p_grid.max().item()), float(max(p_sched)), 1e-8)

    pred_series: Dict[str, List[Tensor]] = {k: [] for k in MACRO_KEYS}
    max_r_cons = 0.0
    max_phys_viol = 0.0
    max_z_abs = float(state.z.abs().max().item()) if state.z.numel() > 0 else 0.0
    overflow_total = 0

    step_u_list: List[np.ndarray] = []
    step_z_list: List[np.ndarray] = []
    step_H_list: List[np.ndarray] = []
    step_V_max: List[np.ndarray] = []
    step_r_prol: List[np.ndarray] = []
    step_r_death: List[np.ndarray] = []
    step_c_grid: List[np.ndarray] = []
    step_p_grid: List[np.ndarray] = []

    for t_idx in range(T):
        c_ext_t = float(c_sched[t_idx])
        p_ext_t = float(p_sched[t_idx])

        if collect_trust_trajectories:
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
                step_u_list.append(u_a.cpu().numpy())
                step_z_list.append(state.z[act_idx].cpu().numpy())
                step_H_list.append(state.H[act_idx].cpu().numpy())
            else:
                step_u_list.append(np.zeros((0, 4), dtype=np.float32))
                step_z_list.append(np.zeros((0, cfg.d_z), dtype=np.float32))
                step_H_list.append(np.zeros((0, cfg.W, cfg.d_u), dtype=np.float32))

        state, stats = sim.step(state, model, c_ext=c_ext_t, p_ext=p_ext_t, dt=dt_val)
        overflow_total += int(stats.get("slot_overflow_count", 0))
        max_z_abs = max(max_z_abs, float(stats.get("z_max_abs", 0.0)))

        cons = compute_conservation_residual(
            V_max=stats["V_max"],
            r_prol=stats["r_prol"],
            r_death=stats["r_death"],
            c_grid=state.c_grid,
            p_grid=state.p_grid,
            c_max_bound=c_bound,
            p_max_bound=p_bound,
            tol=1e-6,
        )
        max_r_cons = max(max_r_cons, float(cons["R_cons"]))

        act_after = (state.w + state.d) >= 1e-3
        if act_after.any():
            p_gap = compute_phys_viol_gap(
                stats["V_max"][act_after],
                stats["r_prol"][act_after],
                stats["r_death"][act_after],
                stats["chi"][act_after],
            )
            max_phys_viol = max(max_phys_viol, p_gap)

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

        if collect_trust_trajectories:
            step_V_max.append(stats["V_max"].cpu().numpy())
            step_r_prol.append(stats["r_prol"].cpu().numpy())
            step_r_death.append(stats["r_death"].cpu().numpy())
            step_c_grid.append(state.c_grid.cpu().numpy())
            step_p_grid.append(state.p_grid.cpu().numpy())

    pred_stacked = {k: torch.stack(pred_series[k], dim=0) for k in MACRO_KEYS}
    metrics = compute_trajectory_nrmse(pred_stacked, gt_targets, scales)
    metrics["max_R_cons"] = float(max_r_cons)
    metrics["max_phys_viol_gap"] = float(max_phys_viol)
    metrics["z_max_abs"] = float(max_z_abs)
    metrics["slot_overflow_total"] = int(overflow_total)
    metrics["pred"] = {k: v.cpu().numpy() for k, v in pred_stacked.items()}
    if isinstance(model, FMTeacherToTANStudent):
        metrics["t0_teacher_calls"] = int(model.t0_teacher_calls)
        metrics["rollout_teacher_calls"] = int(model.rollout_teacher_calls)

    if collect_trust_trajectories:
        metrics["trust_traces"] = {
            "u": step_u_list,
            "z": step_z_list,
            "H": step_H_list,
            "V_max": step_V_max,
            "r_prol": step_r_prol,
            "r_death": step_r_death,
            "c_grid": step_c_grid,
            "p_grid": step_p_grid,
            "c_bound": float(c_bound),
            "p_bound": float(p_bound),
        }
    return metrics


def _cast_soft_state_dtype(state: SoftState, dtype: torch.dtype) -> SoftState:
    return SoftState(
        x=state.x.detach().clone().to(dtype=dtype),
        z=state.z.detach().clone().to(dtype=dtype),
        H=state.H.detach().clone().to(dtype=dtype),
        w=state.w.detach().clone().to(dtype=dtype),
        d=state.d.detach().clone().to(dtype=dtype),
        c_grid=state.c_grid.detach().clone().to(dtype=dtype),
        p_grid=state.p_grid.detach().clone().to(dtype=dtype),
        t=float(state.t),
    )


@torch.no_grad()
def verify_teacher_distillation_physics_locks(
    student: FMTeacherToTANStudent,
    sim: SoftTissueSimulator,
    h_fm_adversarial: torch.Tensor,
    init_state: SoftState,
    c_ext: float = 1.0,
    p_ext: float = 2.0,
    n_steps: int = 8,
) -> Dict[str, Any]:
    """Numerically verify Lean 4 `teacher_distillation_preserves_physics_locks` (float32 + float64)."""
    cfg = sim.cfg
    dt_val = float(cfg.dt)
    c_bound = max(float(init_state.c_grid.max().item()), float(c_ext))
    p_bound = max(float(init_state.p_grid.max().item()), float(p_ext), 1e-8)

    def _run_audit(
        model_ref: FMTeacherToTANStudent,
        sim_ref: SoftTissueSimulator,
        h_in: Tensor,
        s_init: SoftState,
        tol: float,
    ) -> Dict[str, Any]:
        model_ref.eval()
        B_z = float(compute_latent_bound_Bz(model_ref) or 0.0)
        z0, _ = model_ref.prepare_patient(h_in)
        z0_abs_max = float(z0.abs().max().item()) if z0.numel() > 0 else 0.0
        state = model_ref.inject_z0_into_state(s_init, z0)

        z_traj_abs_max = float(state.z.abs().max().item()) if state.z.numel() > 0 else 0.0
        c_min = float(state.c_grid.min().item())
        c_max = float(state.c_grid.max().item())
        p_min = float(state.p_grid.min().item())
        p_max = float(state.p_grid.max().item())
        v_min, v_max = float("inf"), float("-inf")
        rp_min, rp_max = float("inf"), float("-inf")
        rd_min, rd_max = float("inf"), float("-inf")
        chi_min, chi_max = float("inf"), float("-inf")
        max_r_cons = 0.0
        max_phys_viol = 0.0
        all_finite = bool(torch.isfinite(z0).all().item())

        for _ in range(int(n_steps)):
            state, stats = sim_ref.step(state, model_ref, c_ext=float(c_ext), p_ext=float(p_ext), dt=dt_val)
            act = (state.w + state.d) >= 1e-3

            for tensor_chk in (state.x, state.z, state.H, state.w, state.d, state.c_grid, state.p_grid):
                if not bool(torch.isfinite(tensor_chk).all().item()):
                    all_finite = False

            z_traj_abs_max = max(z_traj_abs_max, float(state.z.abs().max().item()))
            c_min = min(c_min, float(state.c_grid.min().item()))
            c_max = max(c_max, float(state.c_grid.max().item()))
            p_min = min(p_min, float(state.p_grid.min().item()))
            p_max = max(p_max, float(state.p_grid.max().item()))

            if act.any():
                va = stats["V_max"][act]
                rpa = stats["r_prol"][act]
                rda = stats["r_death"][act]
                cha = stats["chi"][act]
                for tensor_chk in (va, rpa, rda, cha):
                    if not bool(torch.isfinite(tensor_chk).all().item()):
                        all_finite = False

                v_min = min(v_min, float(va.min().item()))
                v_max = max(v_max, float(va.max().item()))
                rp_min = min(rp_min, float(rpa.min().item()))
                rp_max = max(rp_max, float(rpa.max().item()))
                rd_min = min(rd_min, float(rda.min().item()))
                rd_max = max(rd_max, float(rda.max().item()))
                chi_min = min(chi_min, float(cha.min().item()))
                chi_max = max(chi_max, float(cha.max().item()))
                max_phys_viol = max(
                    max_phys_viol,
                    compute_phys_viol_gap(
                        va,
                        rpa,
                        rda,
                        cha,
                        v_max_cap=cfg.V_max_cap,
                        r_prol_cap=cfg.r_prol_cap,
                        r_death_cap=cfg.r_death_cap,
                        chi_cap=cfg.chi_cap,
                    ),
                )

            cons = compute_conservation_residual(
                V_max=stats["V_max"],
                r_prol=stats["r_prol"],
                r_death=stats["r_death"],
                c_grid=state.c_grid,
                p_grid=state.p_grid,
                c_max_bound=c_bound,
                p_max_bound=p_bound,
                tol=float(tol),
            )
            max_r_cons = max(max_r_cons, float(cons["R_cons"]))

        if v_min == float("inf"):
            v_min = v_max = rp_min = rp_max = rd_min = rd_max = chi_min = chi_max = 0.0

        box_ok = (
            all_finite
            and z0_abs_max <= min(1.0, B_z) + tol
            and z_traj_abs_max <= B_z + tol
            and c_min >= 0.0
            and c_max <= c_bound + tol
            and p_min >= 0.0
            and p_max <= p_bound + tol
            and max_r_cons == 0.0
            and max_phys_viol == 0.0
            and v_min >= 0.0
            and v_max <= cfg.V_max_cap
            and rp_min >= 0.0
            and rp_max <= cfg.r_prol_cap
            and rd_min >= 0.0
            and rd_max <= cfg.r_death_cap
            and chi_min >= -cfg.chi_cap
            and chi_max <= cfg.chi_cap
            and model_ref.rollout_teacher_calls == 0
        )
        return {
            "B_z": float(B_z),
            "z0_abs_max": float(z0_abs_max),
            "z_traj_abs_max": float(z_traj_abs_max),
            "c_min": float(c_min),
            "c_max": float(c_max),
            "p_min": float(p_min),
            "p_max": float(p_max),
            "V_max_min": float(v_min),
            "V_max_max": float(v_max),
            "r_prol_min": float(rp_min),
            "r_prol_max": float(rp_max),
            "r_death_min": float(rd_min),
            "r_death_max": float(rd_max),
            "chi_min": float(chi_min),
            "chi_max": float(chi_max),
            "max_R_cons": float(max_r_cons),
            "max_phys_viol_gap": float(max_phys_viol),
            "all_finite": bool(all_finite),
            "rollout_teacher_calls": int(model_ref.rollout_teacher_calls),
            "passed": bool(box_ok),
        }

    # 1. Operational float32 rollout audit on the live student
    res32 = _run_audit(
        student,
        sim,
        h_fm_adversarial.detach().to(dtype=torch.float32),
        _cast_soft_state_dtype(init_state, torch.float32),
        tol=1e-6,
    )

    # 2. Exact float64 Lean 4 precision boundary audit
    student64 = copy.deepcopy(student).to(dtype=torch.float64)
    sim64 = SoftTissueSimulator(cfg)
    res64 = _run_audit(
        student64,
        sim64,
        h_fm_adversarial.detach().to(dtype=torch.float64),
        _cast_soft_state_dtype(init_state, torch.float64),
        tol=1e-12,
    )

    passed = bool(res32["passed"] and res64["passed"])
    return {
        "theorem_name": "TANTissue.CoupledAndScaling.teacher_distillation_preserves_physics_locks",
        "passed": passed,
        "c_bound": float(c_bound),
        "p_bound": float(p_bound),
        "h_fm_l2_norm": float(torch.linalg.vector_norm(h_fm_adversarial.detach().float()).item()),
        "h_fm_linf_norm": float(h_fm_adversarial.detach().abs().max().item()),
        "float32": res32,
        "float64": res64,
        # Top-level summary fields for convenience
        "B_z": res32["B_z"],
        "z0_abs_max": res32["z0_abs_max"],
        "z_traj_abs_max": res32["z_traj_abs_max"],
        "B_z_f64": res64["B_z"],
        "z0_abs_max_f64": res64["z0_abs_max"],
        "z_traj_abs_max_f64": res64["z_traj_abs_max"],
        "max_R_cons": res32["max_R_cons"],
        "max_R_cons_f64": res64["max_R_cons"],
        "max_phys_viol_gap": res32["max_phys_viol_gap"],
        "max_phys_viol_gap_f64": res64["max_phys_viol_gap"],
        "all_finite": bool(res32["all_finite"] and res64["all_finite"]),
        "rollout_teacher_calls": int(student.rollout_teacher_calls),
    }
