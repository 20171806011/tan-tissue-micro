"""Core Phase 3a PBPK & Hepatocyte TAN-Cell models (`research_phase3a_liver_pk/`).

Implements SPEC §1.1 & §1.2:
1. `PBPKConfig` and `SystemicPBPK`: 12 physics-locked positive physiological
   parameters (Track 5 Mode 5) integrated with an unconditionally positive
   3x3 M-matrix Patankar-IMEX / positive implicit Euler scheme with synchronized
   Picard consistency for saturable hepatic CYP450 clearance and exact float64
   discrete mass conservation (< 1e-10 relative error).
2. `HepatocyteConfig`, `HepatocyteTANCell` (632 params, FP32 = 2,528 B < 3.0 KB),
   `MonotonicDotTAN` (632 params), and `MemorylessHepatocyteMLP` (629 params):
   strictly coordinate-blind micro-models with O(1)-in-W history attention,
   dissipative `exp_euler` latent ODE with Taylor fallback, and sigmoid-locked
   strictly non-negative biological readouts.
3. `compute_phase3a_conservation_residual`: unified anti-hacking audit (`R_cons`).
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Any], float, int]

# ---------------------------------------------------------------------------
# Hepatocyte Default Physical Caps & Dimensions (SPEC §1.2)
# ---------------------------------------------------------------------------
DEFAULT_V_O2_CAP = 0.0040
DEFAULT_E_Z1_CAP = 1.0
DEFAULT_E_CYP_CAP = 1.0
DEFAULT_R_DEATH_CAP = 0.80
DEFAULT_R_PROL_CAP = 0.60
DEFAULT_WINDOW_SIZE = 5

# ---------------------------------------------------------------------------
# PBPK Parameter Specification: (name, eps_min, default_value)
# ---------------------------------------------------------------------------
PBPK_PARAM_SPECS: Tuple[Tuple[str, float, float], ...] = (
    ("V_plasma", 0.10, 3.0),
    ("V_liver", 0.05, 1.5),
    ("V_periph", 0.20, 12.0),
    ("Q_liver", 0.05, 1.8),
    ("Q_periph", 0.05, 2.4),
    ("Kp_liver", 0.10, 2.0),
    ("Kp_periph", 0.10, 1.2),
    ("CL_renal", 1e-4, 0.25),
    ("V_max_cyp", 1e-4, 18.0),
    ("K_m_cyp", 1e-3, 8.0),
    ("CL_met_renal", 1e-4, 0.35),
    ("k_a_oral", 1e-3, 1.2),
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in ``model``."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def model_fp32_bytes(model: nn.Module) -> int:
    """Return FP32 parameter memory footprint in bytes (4 bytes * num_params)."""
    return int(count_parameters(model) * 4)


def _inv_softplus(target_value: float, eps_min: float, name: str = "param") -> float:
    """Numerically stable inverse of ``eps_min + softplus(raw)``."""
    val = float(target_value)
    eps = float(eps_min)
    if not math.isfinite(val):
        raise ValueError(f"PBPK parameter {name!r} must be finite, got {target_value!r}.")
    delta = val - eps
    if delta <= 0.0:
        raise ValueError(
            f"PBPK parameter {name!r}={val} must strictly exceed minimum floor eps_min={eps}."
        )
    if delta > 20.0:
        # softplus(x) = x + log1p(exp(-x)), so x ~ delta - exp(-delta)
        return float(delta + math.log(-math.expm1(-delta)))
    return float(math.log(math.expm1(delta)))


def latent_bound_Bz(model: Any) -> Optional[float]:
    """Compute exact dissipative invariant bound ``B_z = max_k (alpha_{z,k} / lambda_k)``."""
    if model is None:
        return None
    if hasattr(model, "alpha_z_raw") and hasattr(model, "lambda_raw"):
        with torch.no_grad():
            alpha_z = F.softplus(model.alpha_z_raw)
            lam = 0.10 + F.softplus(model.lambda_raw)
            lam_max = getattr(model, "lambda_max", None)
            if lam_max is not None:
                lam = torch.clamp(lam, max=float(lam_max))
            return float((alpha_z / torch.clamp(lam, min=1e-12)).max().detach().cpu().item())
    if hasattr(model, "alpha_z") and hasattr(model, "lam"):
        az = np.asarray(model.alpha_z, dtype=np.float64)
        lm = np.asarray(model.lam, dtype=np.float64)
        return float(np.max(az / np.maximum(lm, 1e-12)))
    return None


def _to_np64(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Systemic Multi-Compartment PBPK (12 Physics-Locked Parameters)
# ---------------------------------------------------------------------------

@dataclass
class PBPKConfig:
    """Physiological parameter preset for the 12-parameter Systemic PBPK ODE."""

    V_plasma: float = 3.0
    V_liver: float = 1.5
    V_periph: float = 12.0
    Q_liver: float = 1.8
    Q_periph: float = 2.4
    Kp_liver: float = 2.0
    Kp_periph: float = 1.2
    CL_renal: float = 0.25
    V_max_cyp: float = 18.0
    K_m_cyp: float = 8.0
    CL_met_renal: float = 0.35
    k_a_oral: float = 1.2


class SystemicPBPK(nn.Module):
    """3-Compartment Systemic PBPK + Gut Depot for Parent Drug P and CYP Metabolite M.

    Holds exactly 12 trainable raw ``nn.Parameter`` scalars mapped through strict
    positive physiological locks ``eps_min + softplus(raw)``.

    Integrated via an unconditionally positive 3x3 M-matrix Patankar-IMEX /
    positive implicit Euler scheme with synchronized Picard consistency so that
    concentrations remain strictly non-negative for any ``dt > 0`` and discrete
    mass conservation holds to IEEE-754 float64 precision (< 1e-10).
    """

    def __init__(
        self,
        cfg: Optional[Union[PBPKConfig, Mapping[str, Any]]] = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.pbpk_dtype = dtype

        overrides: Dict[str, float] = {}
        if cfg is not None:
            if isinstance(cfg, Mapping):
                for name, _, _ in PBPK_PARAM_SPECS:
                    if name in cfg:
                        overrides[name] = float(cfg[name])
            else:
                for name, _, _ in PBPK_PARAM_SPECS:
                    if hasattr(cfg, name):
                        overrides[name] = float(getattr(cfg, name))

        self._eps_mins: Dict[str, float] = {}
        for name, eps_min, default_val in PBPK_PARAM_SPECS:
            target_val = overrides.get(name, default_val)
            raw_init = _inv_softplus(target_val, eps_min, name=name)
            self._eps_mins[name] = float(eps_min)
            setattr(
                self,
                f"{name}_raw",
                nn.Parameter(torch.tensor(raw_init, dtype=self.pbpk_dtype)),
            )

        self.reset_state()

    def _get_positive_param(self, name: str) -> torch.Tensor:
        raw = getattr(self, f"{name}_raw")
        return self._eps_mins[name] + F.softplus(raw)

    @property
    def V_plasma(self) -> torch.Tensor:
        return self._get_positive_param("V_plasma")

    @property
    def V_liver(self) -> torch.Tensor:
        return self._get_positive_param("V_liver")

    @property
    def V_periph(self) -> torch.Tensor:
        return self._get_positive_param("V_periph")

    @property
    def Q_liver(self) -> torch.Tensor:
        return self._get_positive_param("Q_liver")

    @property
    def Q_periph(self) -> torch.Tensor:
        return self._get_positive_param("Q_periph")

    @property
    def Kp_liver(self) -> torch.Tensor:
        return self._get_positive_param("Kp_liver")

    @property
    def Kp_periph(self) -> torch.Tensor:
        return self._get_positive_param("Kp_periph")

    @property
    def CL_renal(self) -> torch.Tensor:
        return self._get_positive_param("CL_renal")

    @property
    def V_max_cyp(self) -> torch.Tensor:
        return self._get_positive_param("V_max_cyp")

    @property
    def K_m_cyp(self) -> torch.Tensor:
        return self._get_positive_param("K_m_cyp")

    @property
    def CL_met_renal(self) -> torch.Tensor:
        return self._get_positive_param("CL_met_renal")

    @property
    def k_a_oral(self) -> torch.Tensor:
        return self._get_positive_param("k_a_oral")

    def get_physiological_params(self) -> Dict[str, float]:
        """Return positive physical values for all 12 locked PBPK parameters."""
        return {
            name: float(self._get_positive_param(name).detach().cpu().item())
            for name, _, _ in PBPK_PARAM_SPECS
        }

    def reset_state(
        self,
        initial_P: Optional[Sequence[float]] = None,
        initial_M: Optional[Sequence[float]] = None,
        initial_A_gut: float = 0.0,
    ) -> Dict[str, float]:
        """Reset all compartmental masses and cumulative mass-balance accumulators."""
        dev = self.V_plasma_raw.device
        dtp = self.pbpk_dtype

        a_gut_val = float(initial_A_gut)
        if not math.isfinite(a_gut_val) or a_gut_val < 0.0:
            raise ValueError(f"initial_A_gut must be finite and >= 0, got {initial_A_gut!r}.")

        if initial_P is None:
            a_P = torch.zeros(3, dtype=dtp, device=dev)
        else:
            if len(initial_P) != 3:
                raise ValueError(f"initial_P must have length 3, got {len(initial_P)}.")
            a_P = torch.tensor([float(x) for x in initial_P], dtype=dtp, device=dev)
            if not torch.all(torch.isfinite(a_P)) or torch.any(a_P < 0.0):
                raise ValueError("initial_P entries must be finite and >= 0.")

        if initial_M is None:
            a_M = torch.zeros(3, dtype=dtp, device=dev)
        else:
            if len(initial_M) != 3:
                raise ValueError(f"initial_M must have length 3, got {len(initial_M)}.")
            a_M = torch.tensor([float(x) for x in initial_M], dtype=dtp, device=dev)
            if not torch.all(torch.isfinite(a_M)) or torch.any(a_M < 0.0):
                raise ValueError("initial_M entries must be finite and >= 0.")

        self.A_gut = torch.tensor(a_gut_val, dtype=dtp, device=dev)
        self.a_P = a_P
        self.a_M = a_M

        init_total = a_gut_val + float(a_P.sum().item()) + float(a_M.sum().item())
        self.M_in_cum = torch.tensor(init_total, dtype=dtp, device=dev)
        self.C_P_renal = torch.tensor(0.0, dtype=dtp, device=dev)
        self.C_M_renal = torch.tensor(0.0, dtype=dtp, device=dev)
        self.M_met_gen = torch.tensor(0.0, dtype=dtp, device=dev)
        self.t_current = 0.0
        return self.get_state_dict()

    def init_state(
        self,
        initial_P: Optional[Sequence[float]] = None,
        initial_M: Optional[Sequence[float]] = None,
        initial_A_gut: float = 0.0,
    ) -> Dict[str, float]:
        """Alias for ``reset_state``."""
        return self.reset_state(
            initial_P=initial_P,
            initial_M=initial_M,
            initial_A_gut=initial_A_gut,
        )

    def get_concentrations(self) -> Dict[str, float]:
        """Return current compartmental parent P and metabolite M concentrations (mg/L)."""
        v_pl = float(self.V_plasma.detach().cpu().item())
        v_li = float(self.V_liver.detach().cpu().item())
        v_pe = float(self.V_periph.detach().cpu().item())
        a_p = self.a_P.detach().cpu()
        a_m = self.a_M.detach().cpu()
        return {
            "P_plasma": float(a_p[0].item() / v_pl),
            "P_liver": float(a_p[1].item() / v_li),
            "P_periph": float(a_p[2].item() / v_pe),
            "M_plasma": float(a_m[0].item() / v_pl),
            "M_liver": float(a_m[1].item() / v_li),
            "M_periph": float(a_m[2].item() / v_pe),
        }

    def get_state_dict(self) -> Dict[str, float]:
        """Return flat snapshot of masses, concentrations, and sinks."""
        concs = self.get_concentrations()
        a_p = self.a_P.detach().cpu()
        a_m = self.a_M.detach().cpu()
        out = {
            "t": float(self.t_current),
            "A_gut": float(self.A_gut.detach().cpu().item()),
            "A_P_plasma": float(a_p[0].item()),
            "A_P_liver": float(a_p[1].item()),
            "A_P_periph": float(a_p[2].item()),
            "A_M_plasma": float(a_m[0].item()),
            "A_M_liver": float(a_m[1].item()),
            "A_M_periph": float(a_m[2].item()),
            "M_in_cum": float(self.M_in_cum.detach().cpu().item()),
            "C_P_renal": float(self.C_P_renal.detach().cpu().item()),
            "C_M_renal": float(self.C_M_renal.detach().cpu().item()),
            "M_met_gen": float(self.M_met_gen.detach().cpu().item()),
        }
        out.update(concs)
        return out

    def _build_m_matrix(
        self,
        dt_t: torch.Tensor,
        V_pl: torch.Tensor,
        V_li: torch.Tensor,
        V_pe: torch.Tensor,
        Q_li: torch.Tensor,
        Q_pe: torch.Tensor,
        Kp_li: torch.Tensor,
        Kp_pe: torch.Tensor,
        cl_pl: torch.Tensor,
        k_li: torch.Tensor,
    ) -> torch.Tensor:
        """Build 3x3 strictly column-diagonally-dominant M-matrix ``I + dt * L``."""
        dev = V_pl.device
        dtp = self.pbpk_dtype
        zero = torch.zeros((), dtype=dtp, device=dev)

        r_pl_li = Q_li / V_pl
        r_pl_pe = Q_pe / V_pl
        r_pl_cl = cl_pl / V_pl
        r_li_pl = Q_li / (Kp_li * V_li)
        r_pe_pl = Q_pe / (Kp_pe * V_pe)

        row0 = torch.stack([1.0 + dt_t * (r_pl_li + r_pl_pe + r_pl_cl), -dt_t * r_li_pl, -dt_t * r_pe_pl])
        row1 = torch.stack([-dt_t * r_pl_li, 1.0 + dt_t * (r_li_pl + k_li), zero])
        row2 = torch.stack([-dt_t * r_pl_pe, zero, 1.0 + dt_t * r_pe_pl])
        return torch.stack([row0, row1, row2], dim=0)

    def step(
        self,
        dt: float,
        dose_iv: float = 0.0,
        dose_oral: float = 0.0,
        eta_hep: float = 1.0,
        n_picard: int = 2,
    ) -> Dict[str, Any]:
        """Advance PBPK state by ``dt`` hours with unconditionally positive M-matrix IMEX."""
        dt_f = float(dt)
        d_iv_f = float(dose_iv)
        d_or_f = float(dose_oral)
        eta_f = float(eta_hep)
        n_pic = int(n_picard)

        if not math.isfinite(dt_f) or dt_f <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}.")
        if not math.isfinite(d_iv_f) or d_iv_f < 0.0:
            raise ValueError(f"dose_iv must be finite and >= 0, got {dose_iv!r}.")
        if not math.isfinite(d_or_f) or d_or_f < 0.0:
            raise ValueError(f"dose_oral must be finite and >= 0, got {dose_oral!r}.")
        if not math.isfinite(eta_f) or eta_f < 0.0:
            raise ValueError(f"eta_hep must be finite and >= 0, got {eta_hep!r}.")
        if n_pic < 0:
            raise ValueError(f"n_picard must be >= 0, got {n_picard!r}.")

        dev = self.V_plasma_raw.device
        dtp = self.pbpk_dtype
        dt_t = torch.tensor(dt_f, dtype=dtp, device=dev)
        d_iv_t = torch.tensor(d_iv_f, dtype=dtp, device=dev)
        d_or_t = torch.tensor(d_or_f, dtype=dtp, device=dev)
        eta_t = torch.tensor(eta_f, dtype=dtp, device=dev)
        zero = torch.zeros((), dtype=dtp, device=dev)

        V_pl = self.V_plasma
        V_li = self.V_liver
        V_pe = self.V_periph
        Q_li = self.Q_liver
        Q_pe = self.Q_periph
        Kp_li = self.Kp_liver
        Kp_pe = self.Kp_periph
        CL_ren = self.CL_renal
        V_max_cyp = self.V_max_cyp
        K_m_cyp = self.K_m_cyp
        CL_met = self.CL_met_renal
        k_a = self.k_a_oral

        # 1. Exact positive implicit gut depot absorption & cumulative input
        a_gut_next = (self.A_gut + d_or_t) / (1.0 + dt_t * k_a)
        flux_gut_to_liver = dt_t * k_a * a_gut_next
        m_in_next = self.M_in_cum + d_iv_t + d_or_t

        # 2. Parent 3x3 M-matrix solve with synchronized Picard consistency
        b_P = self.a_P + torch.stack([d_iv_t, flux_gut_to_liver, zero])
        p_liver_est = torch.clamp(self.a_P[1] / V_li, min=0.0)
        k_cyp_star = eta_t * V_max_cyp / (V_li * (K_m_cyp + p_liver_est))
        M_P = self._build_m_matrix(
            dt_t, V_pl, V_li, V_pe, Q_li, Q_pe, Kp_li, Kp_pe, CL_ren, k_cyp_star
        )
        a_P_next = torch.linalg.solve(M_P, b_P)

        for _ in range(n_pic):
            p_liver_est = torch.clamp(a_P_next[1] / V_li, min=0.0)
            k_cyp_star = eta_t * V_max_cyp / (V_li * (K_m_cyp + p_liver_est))
            M_P = self._build_m_matrix(
                dt_t, V_pl, V_li, V_pe, Q_li, Q_pe, Kp_li, Kp_pe, CL_ren, k_cyp_star
            )
            a_P_next = torch.linalg.solve(M_P, b_P)

        # Exact fluxes using the final synchronized (k_cyp_star, a_P_next)
        dC_P_renal = dt_t * (CL_ren / V_pl) * a_P_next[0]
        dM_met = dt_t * k_cyp_star * a_P_next[1]

        # 3. Metabolite 3x3 M-matrix solve
        b_M = self.a_M + torch.stack([zero, dM_met, zero])
        M_M = self._build_m_matrix(
            dt_t, V_pl, V_li, V_pe, Q_li, Q_pe, Kp_li, Kp_pe, CL_met, zero
        )
        a_M_next = torch.linalg.solve(M_M, b_M)
        dC_M_renal = dt_t * (CL_met / V_pl) * a_M_next[0]

        # Commit state
        self.A_gut = a_gut_next
        self.a_P = a_P_next
        self.a_M = a_M_next
        self.M_in_cum = m_in_next
        self.C_P_renal = self.C_P_renal + dC_P_renal
        self.C_M_renal = self.C_M_renal + dC_M_renal
        self.M_met_gen = self.M_met_gen + dM_met
        self.t_current = float(self.t_current + dt_f)

        snap = self.get_state_dict()
        snap["k_cyp_eff"] = float(k_cyp_star.detach().cpu().item())
        snap["dM_met"] = float(dM_met.detach().cpu().item())
        snap["dC_P_renal"] = float(dC_P_renal.detach().cpu().item())
        snap["dC_M_renal"] = float(dC_M_renal.detach().cpu().item())
        snap["mass_balance"] = self.get_mass_balance()
        return snap

    def rollout(
        self,
        dt: float,
        n_steps: Optional[int] = None,
        iv_doses: Optional[Sequence[float]] = None,
        oral_doses: Optional[Sequence[float]] = None,
        eta_hep: Union[float, Sequence[float]] = 1.0,
        n_picard: int = 2,
        reset: bool = True,
    ) -> Dict[str, Any]:
        """Run multi-step PBPK simulation and return timecourse arrays & mass balance."""
        if reset:
            self.reset_state()

        if n_steps is None:
            if iv_doses is not None:
                steps = len(iv_doses)
            elif oral_doses is not None:
                steps = len(oral_doses)
            elif isinstance(eta_hep, (list, tuple, np.ndarray, torch.Tensor)):
                steps = len(eta_hep)
            else:
                raise ValueError("Must provide n_steps or a dose/eta_hep sequence.")
        else:
            steps = int(n_steps)
        if steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {steps}.")

        def _resolve_seq(seq_or_none: Optional[Sequence[float]], name: str) -> np.ndarray:
            if seq_or_none is None:
                return np.zeros(steps, dtype=np.float64)
            arr = np.asarray(seq_or_none, dtype=np.float64)
            if arr.shape != (steps,):
                raise ValueError(f"{name} length {arr.shape} does not match n_steps={steps}.")
            return arr

        iv_arr = _resolve_seq(iv_doses, "iv_doses")
        oral_arr = _resolve_seq(oral_doses, "oral_doses")
        if isinstance(eta_hep, (int, float, np.floating, np.integer)):
            eta_arr = np.full(steps, float(eta_hep), dtype=np.float64)
        else:
            eta_arr = _resolve_seq(eta_hep, "eta_hep")

        keys = (
            "t",
            "A_gut",
            "P_plasma",
            "P_liver",
            "P_periph",
            "M_plasma",
            "M_liver",
            "M_periph",
            "rel_mass_error",
        )
        history: Dict[str, list[float]] = {k: [] for k in keys}
        for i in range(steps):
            snap = self.step(
                dt=dt,
                dose_iv=float(iv_arr[i]),
                dose_oral=float(oral_arr[i]),
                eta_hep=float(eta_arr[i]),
                n_picard=n_picard,
            )
            for k in keys[:-1]:
                history[k].append(float(snap[k]))
            history["rel_mass_error"].append(float(snap["mass_balance"]["rel_mass_error"]))

        out: Dict[str, Any] = {k: np.asarray(v, dtype=np.float64) for k, v in history.items()}
        out["mass_balance"] = self.get_mass_balance()
        out["final_state"] = self.get_state_dict()
        return out

    def get_mass_balance(self) -> Dict[str, float]:
        """Compute canonical exact mass-balance breakdown (SPEC §1.1.3)."""
        m_in = float(self.M_in_cum.detach().cpu().item())
        a_gut = float(self.A_gut.detach().cpu().item())
        parent_body = float(self.a_P.detach().cpu().sum().item())
        m_compartments = a_gut + parent_body
        c_p_renal = float(self.C_P_renal.detach().cpu().item())
        m_cleared = c_p_renal
        met_body = float(self.a_M.detach().cpu().sum().item())
        c_m_renal = float(self.C_M_renal.detach().cpu().item())
        m_metabolite = met_body + c_m_renal
        m_met_gen = float(self.M_met_gen.detach().cpu().item())

        abs_err = abs(m_in - (m_compartments + m_cleared + m_metabolite))
        rel_err = abs_err / m_in if m_in > 1e-12 else abs_err
        return {
            "M_in": float(m_in),
            "M_compartments": float(m_compartments),
            "M_cleared": float(m_cleared),
            "M_metabolite": float(m_metabolite),
            "abs_mass_error": float(abs_err),
            "rel_mass_error": float(rel_err),
            "A_gut": float(a_gut),
            "parent_mass_total": float(parent_body),
            "metabolite_mass_in_body": float(met_body),
            "metabolite_cleared_renal": float(c_m_renal),
            "M_met_generated": float(m_met_gen),
        }


# ---------------------------------------------------------------------------
# 2. HepatocyteTANCell (632p), MonotonicDotTAN (632p), MemorylessHepatocyteMLP (629p)
# ---------------------------------------------------------------------------

@dataclass
class HepatocyteConfig:
    """Configuration for physics-locked Hepatocyte micro-models."""

    d_u: int = 5
    d_z: int = 4
    d_out: int = 5
    W: int = DEFAULT_WINDOW_SIZE
    window_size: int = DEFAULT_WINDOW_SIZE
    latent_integrator: str = "exp_euler"
    lambda_max: Optional[float] = None
    V_O2_cap: float = DEFAULT_V_O2_CAP
    e_Z1_cap: float = DEFAULT_E_Z1_CAP
    e_CYP_cap: float = DEFAULT_E_CYP_CAP
    r_death_cap: float = DEFAULT_R_DEATH_CAP
    r_prol_cap: float = DEFAULT_R_PROL_CAP

    def __post_init__(self) -> None:
        if int(self.window_size) != DEFAULT_WINDOW_SIZE and int(self.W) == DEFAULT_WINDOW_SIZE:
            self.W = int(self.window_size)
        else:
            self.window_size = int(self.W)
        if int(self.window_size) < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={self.latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )
        if self.lambda_max is not None:
            lmax = float(self.lambda_max)
            if not math.isfinite(lmax) or lmax < 0.10:
                raise ValueError(f"lambda_max must be finite and >= 0.10, got {self.lambda_max!r}.")


def _extract_hepatocyte_caps_and_window(
    cfg: Optional[Any],
    window_size: Optional[int] = None,
) -> Tuple[float, float, float, float, float, int]:
    v_o2_cap = float(getattr(cfg, "V_O2_cap", DEFAULT_V_O2_CAP)) if cfg is not None else DEFAULT_V_O2_CAP
    e_z1_cap = float(getattr(cfg, "e_Z1_cap", DEFAULT_E_Z1_CAP)) if cfg is not None else DEFAULT_E_Z1_CAP
    e_cyp_cap = float(getattr(cfg, "e_CYP_cap", DEFAULT_E_CYP_CAP)) if cfg is not None else DEFAULT_E_CYP_CAP
    r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
    r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
    if window_size is not None:
        w = int(window_size)
    elif cfg is not None:
        w = int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
    else:
        w = DEFAULT_WINDOW_SIZE
    if w < 1:
        raise ValueError(f"window_size must be >= 1, got {w}.")
    return v_o2_cap, e_z1_cap, e_cyp_cap, r_death_cap, r_prol_cap, w


def _validate_latent_guardrails(
    latent_integrator: str,
    lambda_max: Optional[float],
    cfg: Optional[Any] = None,
) -> Tuple[str, Optional[float]]:
    if not isinstance(latent_integrator, str) or latent_integrator not in ("euler", "exp_euler"):
        raise ValueError(
            f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
        )
    resolved_lambda_max = lambda_max
    if resolved_lambda_max is None and cfg is not None:
        resolved_lambda_max = getattr(cfg, "lambda_max", None)
    if resolved_lambda_max is not None:
        lam_max_f = float(resolved_lambda_max)
        if not math.isfinite(lam_max_f) or lam_max_f < 0.10:
            raise ValueError(
                f"lambda_max must be finite and >= 0.10 (dissipation floor), got {resolved_lambda_max!r}."
            )
        resolved_lambda_max = lam_max_f
    return latent_integrator, resolved_lambda_max


class _BaseHepatocyteTANCell(nn.Module):
    """Shared 632-param architecture for HepatocyteTANCell and MonotonicDotTAN.

    Sensory input ``u = [c, p, m, rho_loc, ||grad c||_2]`` (d_u = 5), strictly
    coordinate-blind (never receives x, xi, or discrete zone labels).
    """

    def __init__(
        self,
        cfg: Optional[Any] = None,
        use_metric_bandpass: bool = True,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        (
            self.V_O2_cap,
            self.e_Z1_cap,
            self.e_CYP_cap,
            self.r_death_cap,
            self.r_prol_cap,
            self.window_size,
        ) = _extract_hepatocyte_caps_and_window(cfg, window_size=window_size)
        self.use_metric_bandpass = bool(use_metric_bandpass)
        self.latent_integrator, self.lambda_max = _validate_latent_guardrails(
            latent_integrator, lambda_max, cfg=cfg
        )

        self.d_u = 5
        self.d_z = 4
        self.d_out = 5
        self.n_heads = 2
        self.d_v = 2
        self.d_c = self.n_heads * self.d_v  # 4
        self.h_state = 16
        self.h_ro = 12

        # 1. Stage 1 Rectified Surprise Gate (5 params)
        self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.5))

        # 2. Stage 2 P1-A 2-Head Temporal Attention (20 + 12 + 24 + 2 = 58 params)
        self.q_projs = nn.ModuleList(
            [nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)]
        )
        self.k_projs = nn.ModuleList([nn.Linear(self.d_u, 1) for _ in range(self.n_heads)])
        self.v_projs = nn.ModuleList(
            [nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)]
        )
        with torch.no_grad():
            for m_idx in range(self.n_heads):
                sign = 1.0 if m_idx % 2 == 0 else -1.0
                kp = self.k_projs[m_idx]
                qp = self.q_projs[m_idx]
                vp = self.v_projs[m_idx]

                # Generic, domain-agnostic symmetric non-saturating multi-head init
                # around the unit-interval midpoint 0.5 with endpoint-inflected value
                # bases tanh(2.5*c), tanh(2.5*(1-c)) so second-order Jensen curvature
                # never vanishes on interior band-pass targets
                kp.weight.normal_(mean=0.0, std=0.04)
                kp.weight[0, 0] = sign * 2.0 + 0.05 * torch.randn((), dtype=kp.weight.dtype)
                kp.bias.fill_(-0.5 * sign)

                qp.weight.normal_(mean=0.0, std=0.04)
                qp.bias.fill_(0.5 * sign)

                vp.weight.normal_(mean=0.0, std=0.08)
                if m_idx % 2 == 0:
                    vp.weight[:, 0].copy_(
                        torch.tensor([2.5, -2.5], dtype=vp.weight.dtype)
                        + 0.08 * torch.randn(self.d_v, dtype=vp.weight.dtype)
                    )
                    vp.bias.copy_(
                        torch.tensor([0.0, 2.5], dtype=vp.bias.dtype)
                        + 0.05 * torch.randn(self.d_v, dtype=vp.bias.dtype)
                    )
                else:
                    vp.weight[:, 0].copy_(
                        torch.tensor([-2.5, 2.5], dtype=vp.weight.dtype)
                        + 0.08 * torch.randn(self.d_v, dtype=vp.weight.dtype)
                    )
                    vp.bias.copy_(
                        torch.tensor([0.0, -2.5], dtype=vp.bias.dtype)
                        + 0.05 * torch.randn(self.d_v, dtype=vp.bias.dtype)
                    )
        self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 1.8))

        # 3. Stage 3 Bias-Free Surprise Modulation (20 params)
        self.W_s = nn.Linear(self.d_u, self.d_c, bias=False)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.W_s.weight, gain=1.0)

        # 4. Stage 4 Dissipative Latent ODE (288 + 68 + 8 = 364 params)
        d_e = self.d_u + 2 * self.d_c + self.d_z  # 17
        s0 = nn.Linear(d_e, self.h_state)
        s1 = nn.Linear(self.h_state, self.d_z)
        with torch.no_grad():
            nn.init.xavier_uniform_(s0.weight, gain=1.2)
            nn.init.xavier_uniform_(s1.weight, gain=1.0)
        self.state_mlp = nn.Sequential(
            s0,
            nn.Tanh(),
            s1,
            nn.Tanh(),
        )
        self.alpha_z_raw = nn.Parameter(torch.zeros(self.d_z))
        self.lambda_raw = nn.Parameter(torch.full((self.d_z,), -0.5))

        # 5. Stage 5 Physics-Locked Phenotypic Readout (120 + 65 = 185 params)
        ro0 = nn.Linear(self.d_z + self.d_u, self.h_ro)
        ro1 = nn.Linear(self.h_ro, self.d_out)
        with torch.no_grad():
            nn.init.xavier_uniform_(ro0.weight, gain=1.4)
            nn.init.uniform_(ro0.bias, -0.35, 0.35)
            nn.init.xavier_uniform_(ro1.weight, gain=1.0)
            ro1.bias.copy_(torch.tensor([0.2, -0.2, -0.2, -1.5, -0.8]))
        self.readout_mlp = nn.Sequential(
            ro0,
            nn.Tanh(),
            ro1,
        )

    def init_state(
        self,
        n_cells: int,
        u_init: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create initial latent state ``z [N, 4]`` and history buffer ``H [N, W, 5]``."""
        p0 = self.eps_raw
        dev = device if device is not None else p0.device
        dtp = dtype if dtype is not None else p0.dtype
        z0 = torch.zeros((int(n_cells), self.d_z), device=dev, dtype=dtp)
        if u_init is not None:
            u_t = u_init.to(device=dev, dtype=dtp)
            H0 = u_t.unsqueeze(1).repeat(1, self.window_size, 1)
        else:
            H0 = torch.zeros((int(n_cells), self.window_size, self.d_u), device=dev, dtype=dtp)
        return z0, H0

    def _apply_physical_locks(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "V_O2": self.V_O2_cap * torch.sigmoid(logits[:, 0]),
            "e_Z1": self.e_Z1_cap * torch.sigmoid(logits[:, 1]),
            "e_CYP": self.e_CYP_cap * torch.sigmoid(logits[:, 2]),
            "r_death": self.r_death_cap * torch.sigmoid(logits[:, 3]),
            "r_prol": self.r_prol_cap * torch.sigmoid(logits[:, 4]),
        }

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if u.ndim != 2 or u.shape[-1] != self.d_u:
            raise ValueError(f"Expected u of shape [N, {self.d_u}], got {tuple(u.shape)}.")
        if z.ndim != 2 or z.shape != (u.shape[0], self.d_z):
            raise ValueError(f"Expected z of shape [{u.shape[0]}, {self.d_z}], got {tuple(z.shape)}.")
        if H.ndim != 3 or H.shape[0] != u.shape[0] or H.shape[2] != self.d_u or H.shape[1] < 1:
            raise ValueError(
                f"Expected H of shape [{u.shape[0]}, W>=1, {self.d_u}], got {tuple(H.shape)}."
            )

        # Shift history window: O(1)-in-W parameter count
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # Stage 1: Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # Stage 2: 2-Head Temporal Attention over H_next
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(self.gamma_raw)
        c_heads = []
        for m in range(self.n_heads):
            q_m = self.q_projs[m](zu)                  # [N, 1]
            k_m = self.k_projs[m](H_next).squeeze(-1)  # [N, W]
            v_m = torch.tanh(self.v_projs[m](H_next))   # [N, W, 2]
            if self.use_metric_bandpass:
                logits_m = -gamma[m] * (q_m - k_m).pow(2)
            else:
                logits_m = gamma[m] * (q_m * k_m)
            alpha_m = torch.softmax(logits_m, dim=-1)  # [N, W]
            c_m = (alpha_m.unsqueeze(-1) * v_m).sum(dim=1)  # [N, 2]
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)  # [N, 4]

        # Stage 3: Bias-free Surprise-Modulated Context Injection
        g_gate = torch.tanh(self.W_s(S))
        A_surp = g_gate * C

        # Stage 4: Dissipative Latent ODE
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [N, 17]
        phi_e = self.state_mlp(e)
        alpha_z = F.softplus(self.alpha_z_raw)
        lam = 0.10 + F.softplus(self.lambda_raw)
        if self.lambda_max is not None:
            lam = torch.clamp(lam, max=float(self.lambda_max))

        dt_f = float(dt)
        if self.latent_integrator == "euler":
            z_next = z + dt_f * (-lam * z + alpha_z * phi_e)
        else:
            x_lam = lam * dt_f
            decay = torch.exp(-x_lam)
            phi_scale = torch.where(
                x_lam > 1e-6,
                -torch.expm1(-x_lam) / torch.clamp(lam, min=1e-12),
                dt_f * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0),
            )
            z_next = decay * z + phi_scale * (alpha_z * phi_e)

        # Stage 5: Physics-Locked Phenotypic Readout
        logits = self.readout_mlp(torch.cat([z_next, u], dim=-1))
        out = self._apply_physical_locks(logits)
        return z_next, H_next, out


class HepatocyteTANCell(_BaseHepatocyteTANCell):
    """Full 632-param Hepatocyte TAN-Cell with P1-A 1D metric band-pass kernel."""

    model_name = "HEPATOCYTE_TAN"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            use_metric_bandpass=True,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
            window_size=window_size,
        )


class MonotonicDotTAN(_BaseHepatocyteTANCell):
    """632-param TAN ablation using monotonic dot-product attention (+gamma * q * k)."""

    model_name = "MONOTONIC_DOT_TAN"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            use_metric_bandpass=False,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
            window_size=window_size,
        )


class MemorylessHepatocyteMLP(nn.Module):
    """Parameter-matched 629-param Markov MLP baseline (5 -> 24 -> 16 -> 5).

    Uses identical sigmoid physical output locks; ``z`` is identically zero and
    ``H`` is unused (only shifted for interface parity).
    """

    model_name = "MEMORYLESS_MLP"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        (
            self.V_O2_cap,
            self.e_Z1_cap,
            self.e_CYP_cap,
            self.r_death_cap,
            self.r_prol_cap,
            self.window_size,
        ) = _extract_hepatocyte_caps_and_window(cfg, window_size=window_size)
        self.d_u = 5
        self.d_z = 4
        self.d_out = 5

        h0 = nn.Linear(5, 24)
        h1 = nn.Linear(24, 16)
        out_layer = nn.Linear(16, 5)
        with torch.no_grad():
            h0.weight.mul_(1.4)
            h1.weight.mul_(1.4)
            out_layer.bias.copy_(torch.tensor([0.2, -0.2, -0.2, -1.5, -0.8]))
        self.mlp = nn.Sequential(
            h0,
            nn.Tanh(),
            h1,
            nn.Tanh(),
            out_layer,
        )

    def init_state(
        self,
        n_cells: int,
        u_init: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p0 = self.mlp[0].weight
        dev = device if device is not None else p0.device
        dtp = dtype if dtype is not None else p0.dtype
        z0 = torch.zeros((int(n_cells), self.d_z), device=dev, dtype=dtp)
        if u_init is not None:
            u_t = u_init.to(device=dev, dtype=dtp)
            H0 = u_t.unsqueeze(1).repeat(1, self.window_size, 1)
        else:
            H0 = torch.zeros((int(n_cells), self.window_size, self.d_u), device=dev, dtype=dtp)
        return z0, H0

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if u.ndim != 2 or u.shape[-1] != self.d_u:
            raise ValueError(f"Expected u of shape [N, {self.d_u}], got {tuple(u.shape)}.")
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        logits = self.mlp(u)
        out = {
            "V_O2": self.V_O2_cap * torch.sigmoid(logits[:, 0]),
            "e_Z1": self.e_Z1_cap * torch.sigmoid(logits[:, 1]),
            "e_CYP": self.e_CYP_cap * torch.sigmoid(logits[:, 2]),
            "r_death": self.r_death_cap * torch.sigmoid(logits[:, 3]),
            "r_prol": self.r_prol_cap * torch.sigmoid(logits[:, 4]),
        }
        z_next = torch.zeros_like(z)
        return z_next, H_next, out


def build_hepatocyte_model(
    name: str,
    cfg: Optional[Any] = None,
    **kwargs: Any,
) -> nn.Module:
    """Factory returning HepatocyteTANCell, MonotonicDotTAN, or MemorylessHepatocyteMLP."""
    key = name.strip().upper()
    window_size = kwargs.get("window_size", None)
    latent_integrator = kwargs.get("latent_integrator", "exp_euler")
    lambda_max = kwargs.get("lambda_max", None)

    if key in ("HEPATOCYTE_TAN", "TAN", "M3"):
        return HepatocyteTANCell(
            cfg=cfg,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
            window_size=window_size,
        )
    if key in ("MONOTONIC_DOT_TAN", "DOT_TAN", "M2"):
        return MonotonicDotTAN(
            cfg=cfg,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
            window_size=window_size,
        )
    if key in ("MEMORYLESS_MLP", "MLP", "M0"):
        return MemorylessHepatocyteMLP(cfg=cfg, window_size=window_size)
    raise ValueError(
        f"Unknown hepatocyte model name: {name!r}. "
        "Expected 'HEPATOCYTE_TAN', 'MONOTONIC_DOT_TAN', or 'MEMORYLESS_MLP'."
    )


def parameter_breakdown(model: nn.Module) -> Dict[str, Any]:
    """Return parameter count breakdown and FP32 footprint for Hepatocyte or PBPK models."""
    total = count_parameters(model)
    fp32_b = model_fp32_bytes(model)
    if isinstance(model, _BaseHepatocyteTANCell):
        p_eps = model.eps_raw.numel()
        p_q = sum(p.numel() for m in model.q_projs for p in m.parameters() if p.requires_grad)
        p_k = sum(p.numel() for m in model.k_projs for p in m.parameters() if p.requires_grad)
        p_v = sum(p.numel() for m in model.v_projs for p in m.parameters() if p.requires_grad)
        p_g = model.gamma_raw.numel()
        p_attn = p_q + p_k + p_v + p_g
        p_ws = sum(p.numel() for p in model.W_s.parameters() if p.requires_grad)
        p_lat = sum(p.numel() for p in model.state_mlp.parameters() if p.requires_grad) + (
            model.alpha_z_raw.numel() + model.lambda_raw.numel()
        )
        p_ro = sum(p.numel() for p in model.readout_mlp.parameters() if p.requires_grad)
        return {
            "surprise_gate": int(p_eps),
            "attention": int(p_attn),
            "surprise_modulation": int(p_ws),
            "latent_ode": int(p_lat),
            "readout": int(p_ro),
            "total_params": int(total),
            "fp32_bytes": int(fp32_b),
        }
    return {
        "total_params": int(total),
        "fp32_bytes": int(fp32_b),
    }


# ---------------------------------------------------------------------------
# 3. Anti-Hacking Audit: compute_phase3a_conservation_residual (SPEC §1.2.4)
# ---------------------------------------------------------------------------

def _scan_array_finiteness(arr: Optional[ArrayLike]) -> Tuple[int, int, np.ndarray]:
    """Return ``(nonfinite_count, total_count, finite_flat_np64)``."""
    if arr is None:
        return 0, 0, np.empty((0,), dtype=np.float64)
    np_arr = _to_np64(arr).reshape(-1)
    if np_arr.size == 0:
        return 0, 0, np_arr
    fin_mask = np.isfinite(np_arr)
    nf_count = int(np.sum(~fin_mask))
    return nf_count, int(np_arr.size), np_arr[fin_mask]


def _extract_matrix_entries(M_csr: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(diag, offdiag, row_margins)`` from a scipy sparse matrix or dense 2D array."""
    if hasattr(M_csr, "tocoo"):
        coo = M_csr.tocoo()
        n_rows = int(coo.shape[0])
        diag = np.asarray(M_csr.diagonal(), dtype=np.float64)
        mask_off = coo.row != coo.col
        offdiag = np.asarray(coo.data[mask_off], dtype=np.float64)
        row_abs_off = np.zeros((n_rows,), dtype=np.float64)
        if np.any(mask_off):
            np.add.at(row_abs_off, coo.row[mask_off], np.abs(offdiag))
        row_margins = diag - row_abs_off
        return diag, offdiag, row_margins

    mat = _to_np64(M_csr)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square 2D matrix for M_csr, got shape {mat.shape}.")
    n_rows = int(mat.shape[0])
    diag = np.diag(mat)
    eye_mask = np.eye(n_rows, dtype=bool)
    offdiag = mat[~eye_mask]
    abs_mat = np.abs(mat)
    row_abs_off = np.sum(np.where(eye_mask, 0.0, abs_mat), axis=1)
    row_margins = diag - row_abs_off
    return diag, offdiag, row_margins


def compute_phase3a_conservation_residual(
    readouts: Optional[Mapping[str, ArrayLike]] = None,
    *,
    V_O2: Optional[ArrayLike] = None,
    e_Z1: Optional[ArrayLike] = None,
    e_CYP: Optional[ArrayLike] = None,
    r_death: Optional[ArrayLike] = None,
    r_prol: Optional[ArrayLike] = None,
    pbpk_state: Optional[Any] = None,
    pbpk_mass_balance: Optional[Mapping[str, Any]] = None,
    c_grid: Optional[ArrayLike] = None,
    p_grid: Optional[ArrayLike] = None,
    m_grid: Optional[ArrayLike] = None,
    M_csr: Optional[Any] = None,
    B_tumor: Optional[ArrayLike] = None,
    R_cardiac: Optional[ArrayLike] = None,
    V_O2_cap: float = DEFAULT_V_O2_CAP,
    e_Z1_cap: float = DEFAULT_E_Z1_CAP,
    e_CYP_cap: float = DEFAULT_E_CYP_CAP,
    r_death_cap: float = DEFAULT_R_DEATH_CAP,
    r_prol_cap: float = DEFAULT_R_PROL_CAP,
    tol: float = 1e-6,
    mass_tol: float = 1e-10,
) -> Dict[str, float]:
    """Compute unified 7-component Phase 3a conservation & physics residual ``R_cons``.

    All arguments are optional (default ``None``), supporting both partial unit
    audits and full multi-organ closed-loop audits. Returns ``R_cons == 0.0``
    on valid trajectories and strictly ``> 0.0`` on any physical, positivity,
    M-matrix, finiteness, or mass-conservation violation.
    """
    tol_f = float(tol)
    mass_tol_f = float(mass_tol)
    caps_map = {
        "V_O2": float(V_O2_cap),
        "e_Z1": float(e_Z1_cap),
        "e_CYP": float(e_CYP_cap),
        "r_death": float(r_death_cap),
        "r_prol": float(r_prol_cap),
    }

    nf_total = 0
    elem_total = 0
    caps_nonfinite = False
    for cap_val in (*caps_map.values(), tol_f, mass_tol_f):
        if not math.isfinite(cap_val):
            caps_nonfinite = True

    # Assemble readouts
    ro_arrays: Dict[str, ArrayLike] = {}
    if readouts is not None:
        for k, v in readouts.items():
            if v is not None:
                ro_arrays[str(k)] = v
    explicit_ro = {
        "V_O2": V_O2,
        "e_Z1": e_Z1,
        "e_CYP": e_CYP,
        "r_death": r_death,
        "r_prol": r_prol,
    }
    for k, v in explicit_ro.items():
        if v is not None:
            ro_arrays[k] = v

    readout_bounds_violation = 0.0
    for k, arr in ro_arrays.items():
        nf, tot, fin = _scan_array_finiteness(arr)
        nf_total += nf
        elem_total += tot
        if fin.size > 0:
            min_v = float(np.min(fin))
            max_v = float(np.max(fin))
            readout_bounds_violation += max(0.0, -min_v - tol_f)
            if k in caps_map and math.isfinite(caps_map[k]):
                readout_bounds_violation += max(0.0, max_v - caps_map[k] - tol_f)

    # Assemble PBPK states & mass balance
    pbpk_vals: list[float] = []
    if pbpk_state is not None:
        if isinstance(pbpk_state, SystemicPBPK):
            st = pbpk_state.get_state_dict()
            for key in (
                "A_gut",
                "A_P_plasma",
                "A_P_liver",
                "A_P_periph",
                "A_M_plasma",
                "A_M_liver",
                "A_M_periph",
                "P_plasma",
                "P_liver",
                "P_periph",
                "M_plasma",
                "M_liver",
                "M_periph",
                "M_in_cum",
                "C_P_renal",
                "C_M_renal",
                "M_met_gen",
            ):
                if key in st:
                    pbpk_vals.append(float(st[key]))
        elif isinstance(pbpk_state, Mapping):
            for _, v in pbpk_state.items():
                if isinstance(v, Mapping):
                    for _, sv in v.items():
                        nf, tot, fin = _scan_array_finiteness(sv)
                        nf_total += nf
                        elem_total += tot
                        if fin.size > 0:
                            pbpk_vals.extend(fin.tolist())
                elif v is not None:
                    nf, tot, fin = _scan_array_finiteness(v)
                    nf_total += nf
                    elem_total += tot
                    if fin.size > 0:
                        pbpk_vals.extend(fin.tolist())
        else:
            nf, tot, fin = _scan_array_finiteness(pbpk_state)
            nf_total += nf
            elem_total += tot
            if fin.size > 0:
                pbpk_vals.extend(fin.tolist())

    pbpk_positivity_violation = 0.0
    if pbpk_vals:
        nf, tot, fin = _scan_array_finiteness(pbpk_vals)
        nf_total += nf
        elem_total += tot
        if fin.size > 0:
            pbpk_positivity_violation = max(0.0, -float(np.min(fin)))

    pbpk_mass_balance_violation = 0.0
    if pbpk_mass_balance is not None:
        mb_vals = []
        for mk in (
            "M_in",
            "M_compartments",
            "M_cleared",
            "M_metabolite",
            "abs_mass_error",
            "rel_mass_error",
            "A_gut",
            "parent_mass_total",
            "metabolite_mass_in_body",
            "metabolite_cleared_renal",
            "M_met_generated",
        ):
            if mk in pbpk_mass_balance and pbpk_mass_balance[mk] is not None:
                mb_vals.append(float(pbpk_mass_balance[mk]))
        nf, tot, fin = _scan_array_finiteness(mb_vals)
        nf_total += nf
        elem_total += tot

        rel_err_val = pbpk_mass_balance.get("rel_mass_error", None)
        if rel_err_val is not None:
            rel_f = float(rel_err_val)
            if math.isfinite(rel_f) and math.isfinite(mass_tol_f):
                pbpk_mass_balance_violation = max(0.0, rel_f - mass_tol_f)
            if math.isfinite(rel_f) and rel_f < 0.0:
                pbpk_positivity_violation = max(pbpk_positivity_violation, -rel_f)

        # Also check non-negativity of mass-balance components
        for pos_k in (
            "M_in",
            "M_compartments",
            "M_cleared",
            "M_metabolite",
            "A_gut",
            "parent_mass_total",
            "metabolite_mass_in_body",
            "metabolite_cleared_renal",
            "M_met_generated",
        ):
            if pos_k in pbpk_mass_balance and pbpk_mass_balance[pos_k] is not None:
                val_f = float(pbpk_mass_balance[pos_k])
                if math.isfinite(val_f) and val_f < 0.0:
                    pbpk_positivity_violation = max(pbpk_positivity_violation, -val_f)

    # PDE grids positivity (no upper clamp on m_grid!)
    pde_positivity_violation = 0.0
    for grid in (c_grid, p_grid, m_grid):
        if grid is not None:
            nf, tot, fin = _scan_array_finiteness(grid)
            nf_total += nf
            elem_total += tot
            if fin.size > 0:
                pde_positivity_violation = max(pde_positivity_violation, -float(np.min(fin)))

    # M-matrix check
    m_matrix_violation = 0.0
    if M_csr is not None:
        matrices: Iterable[Any]
        if isinstance(M_csr, Mapping):
            matrices = M_csr.values()
        elif isinstance(M_csr, (list, tuple)):
            matrices = M_csr
        else:
            matrices = (M_csr,)

        for mat in matrices:
            if mat is None:
                continue
            diag, offdiag, row_margins = _extract_matrix_entries(mat)
            nf_d, tot_d, fin_d = _scan_array_finiteness(diag)
            nf_o, tot_o, fin_o = _scan_array_finiteness(offdiag)
            nf_r, tot_r, fin_r = _scan_array_finiteness(row_margins)
            nf_total += nf_d + nf_o + nf_r
            elem_total += tot_d + tot_o + tot_r

            if fin_d.size > 0:
                # Diagonal <= 0 violation (strictly > 0 even when diag == 0.0)
                diag_viol = np.where(fin_d <= 0.0, np.maximum(1.0, -fin_d), 0.0)
                m_matrix_violation += float(np.sum(diag_viol))
            if fin_o.size > 0:
                m_matrix_violation += float(np.sum(np.maximum(0.0, fin_o - 1e-12)))
            if fin_r.size > 0:
                m_matrix_violation += float(np.sum(np.maximum(0.0, -fin_r - 1e-12)))

    # Organ bounds (B_tumor >= 0, 0 <= R_cardiac <= 1 + tol)
    organ_bounds_violation = 0.0
    if B_tumor is not None:
        nf, tot, fin = _scan_array_finiteness(B_tumor)
        nf_total += nf
        elem_total += tot
        if fin.size > 0:
            organ_bounds_violation = max(organ_bounds_violation, -float(np.min(fin)))
    if R_cardiac is not None:
        nf, tot, fin = _scan_array_finiteness(R_cardiac)
        nf_total += nf
        elem_total += tot
        if fin.size > 0:
            organ_bounds_violation = max(
                organ_bounds_violation,
                -float(np.min(fin)),
                float(np.max(fin)) - 1.0 - (tol_f if math.isfinite(tol_f) else 0.0),
            )

    nonfinite_violation = float(nf_total / elem_total) if elem_total > 0 else 0.0
    if caps_nonfinite:
        nonfinite_violation = max(nonfinite_violation, 1.0)

    r_cons = float(
        nonfinite_violation
        + readout_bounds_violation
        + pbpk_positivity_violation
        + pbpk_mass_balance_violation
        + pde_positivity_violation
        + m_matrix_violation
        + organ_bounds_violation
    )

    return {
        "R_cons": r_cons,
        "nonfinite_violation": float(nonfinite_violation),
        "readout_bounds_violation": float(readout_bounds_violation),
        "pbpk_positivity_violation": float(pbpk_positivity_violation),
        "pbpk_mass_balance_violation": float(pbpk_mass_balance_violation),
        "pde_positivity_violation": float(pde_positivity_violation),
        "m_matrix_violation": float(m_matrix_violation),
        "organ_bounds_violation": float(organ_bounds_violation),
    }


__all__ = [
    "DEFAULT_V_O2_CAP",
    "DEFAULT_E_Z1_CAP",
    "DEFAULT_E_CYP_CAP",
    "DEFAULT_R_DEATH_CAP",
    "DEFAULT_R_PROL_CAP",
    "DEFAULT_WINDOW_SIZE",
    "PBPK_PARAM_SPECS",
    "PBPKConfig",
    "SystemicPBPK",
    "HepatocyteConfig",
    "HepatocyteTANCell",
    "MonotonicDotTAN",
    "MemorylessHepatocyteMLP",
    "build_hepatocyte_model",
    "count_parameters",
    "model_fp32_bytes",
    "latent_bound_Bz",
    "parameter_breakdown",
    "compute_phase3a_conservation_residual",
]
