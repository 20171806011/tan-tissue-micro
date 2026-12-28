"""Metabolic + Cell-Autonomous PK TAN-Cell (699 trainable params), M8 zero-parameter
thermodynamic/stoichiometric locks, 68k unconstrained baseline MLP, and NumPy parity.

Implements SPEC §2 for Phase 1b (Warburg acidosis, 4-field Patankar-IMEX tissue
simulation, Henderson-Hasselbalch weak-base ion trapping, and buffer reversal).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Physical & Architectural Defaults (SPEC §§2.1-2.5, §3.1)
# ---------------------------------------------------------------------------
DEFAULT_V_O2_CAP = 0.0040
DEFAULT_V_GLC_CAP = 0.0040
DEFAULT_R_PROL_CAP = 0.60
DEFAULT_R_DEATH_CAP = 0.80
DEFAULT_CHI_CAP = 0.15
DEFAULT_K_IN_CAP = 0.80
DEFAULT_K_EFF_CAP = 0.60
DEFAULT_WINDOW_SIZE = 5

DEFAULT_PSI_BASE = 0.25
DEFAULT_K_PAST = 0.20
DEFAULT_K_M_GLC = 0.15

DEFAULT_PH_I = 7.20
DEFAULT_PKA_WEAK_BASE = 8.40
DEFAULT_PKA_WEAK_ACID = 6.50

DEFAULT_PH_BATH = 7.40
DEFAULT_BETA_PH = 1.0
DEFAULT_H_SCALE = 0.10
DEFAULT_PH_FLOOR = 5.60

VALID_DRUG_TYPES = ("weak_base", "neutral", "weak_acid")


@dataclass
class MetabolicSimConfig:
    """Phase 1b 4-field PDE + metabolic/PK TAN-Cell simulation configuration."""

    # Spatial domain & time discretization
    L: float = 1.0
    G: int = 64
    dt: float = 0.25
    l0_um: float = 550.0
    M_pde: int = 4
    K_rb: int = 12
    M_mech: int = 5

    # Mechanics & mitosis
    r_eq: float = 0.035
    r_cut: float = 0.055
    k_rep: float = 0.80
    k_adh: float = 0.04
    mu_mech: float = 0.25
    eps_g: float = 0.05
    w_div: float = 0.85
    eta_deb: float = 0.85
    lambda_clr: float = 0.02

    # Bath & tissue sealing
    gamma_0: float = 20.0
    rho_seal: float = 120.0

    # Field 1: O2 (c)
    D_c: float = 0.025
    K_m_c: float = 0.15
    c_ext: float = 1.0

    # Field 2: Glucose (g)
    D_g: float = 0.018
    K_m_g: float = DEFAULT_K_M_GLC
    g_ext: float = 1.0

    # Field 3: Acid / Lactate (h -> pH_e)
    D_h: float = 0.025
    h_ext: float = 0.0
    psi_base: float = DEFAULT_PSI_BASE
    K_Past: float = DEFAULT_K_PAST
    lambda_h_clear: float = 0.08
    gamma_buf: float = 1.0
    pH_bath: float = DEFAULT_PH_BATH
    beta_pH: float = DEFAULT_BETA_PH
    h_scale: float = DEFAULT_H_SCALE
    pH_floor: float = DEFAULT_PH_FLOOR

    # Field 4: Extracellular Drug (p) & Intracellular PK (p_int)
    D_p: float = 0.025
    lambda_p: float = 0.05
    p_ext: float = 0.0
    alpha_pk: float = 0.004
    k_met: float = 0.08
    pH_i: float = DEFAULT_PH_I
    pka_weak_base: float = DEFAULT_PKA_WEAK_BASE
    pka_weak_acid: float = DEFAULT_PKA_WEAK_ACID
    drug_type: str = "weak_base"

    # Micro-model dimensions & hard physical caps
    W: int = DEFAULT_WINDOW_SIZE
    window_size: int = DEFAULT_WINDOW_SIZE
    d_u: int = 6
    d_z: int = 4
    d_out: int = 7
    lambda_max: Optional[float] = None
    V_O2_cap: float = DEFAULT_V_O2_CAP
    V_Glc_cap: float = DEFAULT_V_GLC_CAP
    r_prol_cap: float = DEFAULT_R_PROL_CAP
    r_death_cap: float = DEFAULT_R_DEATH_CAP
    chi_cap: float = DEFAULT_CHI_CAP
    k_in_cap: float = DEFAULT_K_IN_CAP
    k_eff_cap: float = DEFAULT_K_EFF_CAP

    def __post_init__(self) -> None:
        if int(self.M_mech) < 1:
            raise ValueError(f"M_mech must be >= 1, got {self.M_mech}")
        if int(self.M_pde) < 1:
            raise ValueError(f"M_pde must be >= 1, got {self.M_pde}")
        if int(self.window_size) != DEFAULT_WINDOW_SIZE and int(self.W) == DEFAULT_WINDOW_SIZE:
            self.W = int(self.window_size)
        else:
            self.window_size = int(self.W)
        if int(self.window_size) < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.drug_type not in VALID_DRUG_TYPES:
            raise ValueError(
                f"Unsupported drug_type={self.drug_type!r}; expected one of {VALID_DRUG_TYPES}."
            )

    @property
    def dx(self) -> float:
        return 2.0 * self.L / (self.G - 1)

    @property
    def dt_sub(self) -> float:
        return self.dt / self.M_pde

    @property
    def dt_mech(self) -> float:
        return self.dt / self.M_mech


# ---------------------------------------------------------------------------
# Helpers: parameter counts, breakdown, latent bound, config extraction
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: nn.Module) -> Dict[str, Any]:
    """Return per-block parameter breakdown, FP32 footprint, and 128 KB SMEM fraction."""
    if isinstance(model, MetabolicPKTANCell):
        p_eps = model.eps_raw.numel()
        p_q = sum(p.numel() for m in model.q_projs for p in m.parameters() if p.requires_grad)
        p_k = sum(p.numel() for m in model.k_projs for p in m.parameters() if p.requires_grad)
        p_v = sum(p.numel() for m in model.v_projs for p in m.parameters() if p.requires_grad)
        p_gamma = model.gamma_raw.numel()
        p_attn = p_q + p_k + p_v + p_gamma
        p_ws = sum(p.numel() for p in model.W_s.parameters() if p.requires_grad)
        p_state_mlp = sum(p.numel() for p in model.state_mlp.parameters() if p.requires_grad)
        p_rates = model.alpha_z_raw.numel() + model.lambda_raw.numel()
        p_latent = p_state_mlp + p_rates
        p_ro0 = sum(p.numel() for p in model.readout_mlp[0].parameters() if p.requires_grad)
        p_ro1 = sum(p.numel() for p in model.readout_mlp[2].parameters() if p.requires_grad)
        p_readout = p_ro0 + p_ro1
        total = p_eps + p_attn + p_ws + p_latent + p_readout
        fp32_bytes = total * 4
        return {
            "surprise_gate": int(p_eps),
            "attention": int(p_attn),
            "attention_q": int(p_q),
            "attention_k": int(p_k),
            "attention_v": int(p_v),
            "attention_gamma": int(p_gamma),
            "surprise_modulation": int(p_ws),
            "latent_ode": int(p_latent),
            "latent_state_mlp": int(p_state_mlp),
            "latent_rates": int(p_rates),
            "readout": int(p_readout),
            "readout_hidden": int(p_ro0),
            "readout_out": int(p_ro1),
            "total_params": int(total),
            "fp32_bytes": int(fp32_bytes),
            "smem_128kb_frac": float(fp32_bytes / (128 * 1024)),
        }

    total = count_parameters(model)
    fp32_bytes = total * 4
    return {
        "mlp": int(total),
        "total_params": int(total),
        "fp32_bytes": int(fp32_bytes),
        "smem_128kb_frac": float(fp32_bytes / (128 * 1024)),
    }


def _extract_caps_and_window(
    cfg: Optional[Any],
    window_size: Optional[int] = None,
) -> Tuple[float, float, float, float, float, float, float, int]:
    v_o2_cap = float(getattr(cfg, "V_O2_cap", DEFAULT_V_O2_CAP)) if cfg is not None else DEFAULT_V_O2_CAP
    v_glc_cap = float(getattr(cfg, "V_Glc_cap", DEFAULT_V_GLC_CAP)) if cfg is not None else DEFAULT_V_GLC_CAP
    r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
    r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
    chi_cap = float(getattr(cfg, "chi_cap", DEFAULT_CHI_CAP)) if cfg is not None else DEFAULT_CHI_CAP
    k_in_cap = float(getattr(cfg, "k_in_cap", DEFAULT_K_IN_CAP)) if cfg is not None else DEFAULT_K_IN_CAP
    k_eff_cap = float(getattr(cfg, "k_eff_cap", DEFAULT_K_EFF_CAP)) if cfg is not None else DEFAULT_K_EFF_CAP
    if window_size is not None:
        w = int(window_size)
    elif cfg is not None:
        w = int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
    else:
        w = DEFAULT_WINDOW_SIZE
    if w < 1:
        raise ValueError(f"window_size must be >= 1, got {w}")
    return v_o2_cap, v_glc_cap, r_prol_cap, r_death_cap, chi_cap, k_in_cap, k_eff_cap, w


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


def latent_bound_Bz(model: Any) -> float:
    """Compute exact dissipative invariant bound B_z = max_k (alpha_{z,k} / lambda_k)."""
    if hasattr(model, "alpha_z_raw") and hasattr(model, "lambda_raw"):
        with torch.no_grad():
            alpha_z = F.softplus(model.alpha_z_raw)
            lam = 0.10 + F.softplus(model.lambda_raw)
            lam_max = getattr(model, "lambda_max", None)
            if lam_max is not None:
                lam = torch.clamp(lam, max=float(lam_max))
            return float(torch.max(alpha_z / lam).detach().cpu().item())
    if hasattr(model, "alpha_z") and hasattr(model, "lam") and model.alpha_z is not None and model.lam is not None:
        return float(np.max(model.alpha_z / model.lam))
    raise TypeError(f"Cannot compute latent_bound_Bz for model type {type(model)!r}")


# ---------------------------------------------------------------------------
# M8 Zero-Free-Parameter Stoichiometric & Thermodynamic Locks
# ---------------------------------------------------------------------------


def _resolve_pka(drug_type: str, pKa: Optional[float]) -> float:
    if drug_type not in VALID_DRUG_TYPES:
        raise ValueError(f"Unsupported drug_type={drug_type!r}; expected one of {VALID_DRUG_TYPES}.")
    if pKa is not None:
        return float(pKa)
    if drug_type == "weak_base":
        return DEFAULT_PKA_WEAK_BASE
    if drug_type == "weak_acid":
        return DEFAULT_PKA_WEAK_ACID
    return 7.0


def warburg_factor_torch(
    c: torch.Tensor,
    psi_base: float = DEFAULT_PSI_BASE,
    K_Past: float = DEFAULT_K_PAST,
) -> torch.Tensor:
    """Pasteur/Warburg factor psi_Warburg(c) = psi_base + (1 - psi_base) * K_Past / (K_Past + max(c, 0))."""
    c_pos = torch.clamp(c, min=0.0)
    return float(psi_base) + (1.0 - float(psi_base)) * (float(K_Past) / (float(K_Past) + c_pos))


def warburg_factor_np(
    c: Union[np.ndarray, float],
    psi_base: float = DEFAULT_PSI_BASE,
    K_Past: float = DEFAULT_K_PAST,
) -> Union[np.ndarray, float]:
    """NumPy/scalar Pasteur/Warburg factor psi_Warburg(c)."""
    c_arr = np.asarray(c, dtype=np.float64)
    c_pos = np.maximum(c_arr, 0.0)
    res = float(psi_base) + (1.0 - float(psi_base)) * (float(K_Past) / (float(K_Past) + c_pos))
    return float(res) if np.ndim(c) == 0 else res


def compute_acid_flux_torch(
    c: torch.Tensor,
    g: torch.Tensor,
    V_Glc: torch.Tensor,
    psi_base: float = DEFAULT_PSI_BASE,
    K_Past: float = DEFAULT_K_PAST,
    K_m_g: float = DEFAULT_K_M_GLC,
) -> torch.Tensor:
    """Stoichiometric glycolytic proton flux J_acid = 2 * psi_Warburg(c) * V_Glc * g^+ / (K_m_g + g^+)."""
    psi = warburg_factor_torch(c, psi_base=psi_base, K_Past=K_Past)
    g_pos = torch.clamp(g, min=0.0)
    return 2.0 * psi * V_Glc * (g_pos / (float(K_m_g) + g_pos))


def compute_acid_flux_np(
    c: Union[np.ndarray, float],
    g: Union[np.ndarray, float],
    V_Glc: Union[np.ndarray, float],
    psi_base: float = DEFAULT_PSI_BASE,
    K_Past: float = DEFAULT_K_PAST,
    K_m_g: float = DEFAULT_K_M_GLC,
) -> Union[np.ndarray, float]:
    """NumPy/scalar stoichiometric glycolytic proton flux J_acid."""
    psi = warburg_factor_np(c, psi_base=psi_base, K_Past=K_Past)
    g_pos = np.maximum(np.asarray(g, dtype=np.float64), 0.0)
    v_arr = np.asarray(V_Glc, dtype=np.float64)
    res = 2.0 * psi * v_arr * (g_pos / (float(K_m_g) + g_pos))
    if np.ndim(c) == 0 and np.ndim(g) == 0 and np.ndim(V_Glc) == 0:
        return float(res)
    return res


def ion_trapping_factor_torch(
    pH_e: torch.Tensor,
    drug_type: str = "weak_base",
    pH_i: float = DEFAULT_PH_I,
    pKa: Optional[float] = None,
) -> torch.Tensor:
    """Henderson-Hasselbalch weak-base / neutral / weak-acid partition factor phi_trap(pH_e)."""
    pka_val = _resolve_pka(drug_type, pKa)
    if drug_type == "neutral":
        return torch.ones_like(pH_e)
    ten = torch.tensor(10.0, dtype=pH_e.dtype, device=pH_e.device)
    if drug_type == "weak_base":
        num = 1.0 + torch.pow(ten, float(pka_val) - float(pH_i))
        den = 1.0 + torch.pow(ten, float(pka_val) - pH_e)
        return num / den
    # weak_acid
    num = 1.0 + torch.pow(ten, float(pH_i) - float(pka_val))
    den = 1.0 + torch.pow(ten, pH_e - float(pka_val))
    return num / den


def ion_trapping_factor_np(
    pH_e: Union[np.ndarray, float],
    drug_type: str = "weak_base",
    pH_i: float = DEFAULT_PH_I,
    pKa: Optional[float] = None,
) -> Union[np.ndarray, float]:
    """NumPy/scalar Henderson-Hasselbalch partition factor phi_trap(pH_e)."""
    pka_val = _resolve_pka(drug_type, pKa)
    ph_arr = np.asarray(pH_e, dtype=np.float64)
    if drug_type == "neutral":
        res = np.ones_like(ph_arr, dtype=np.float64)
    elif drug_type == "weak_base":
        num = 1.0 + math.pow(10.0, pka_val - float(pH_i))
        den = 1.0 + np.power(10.0, pka_val - ph_arr)
        res = num / den
    else:
        num = 1.0 + math.pow(10.0, float(pH_i) - pka_val)
        den = 1.0 + np.power(10.0, ph_arr - pka_val)
        res = num / den
    return float(res) if np.ndim(pH_e) == 0 else res


def acid_to_pH(
    h: Union[np.ndarray, float],
    pH_bath: float = DEFAULT_PH_BATH,
    beta_pH: float = DEFAULT_BETA_PH,
    h_scale: float = DEFAULT_H_SCALE,
    pH_floor: float = DEFAULT_PH_FLOOR,
) -> Union[np.ndarray, float]:
    """Safe non-NaN mapping h -> pH_e = clip(pH_bath - beta_pH * log10(1 + max(h, 0)/h_scale))."""
    h_pos = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    ph = float(pH_bath) - float(beta_pH) * np.log10(1.0 + h_pos / float(h_scale))
    res = np.clip(ph, float(pH_floor), float(pH_bath))
    return float(res) if np.ndim(h) == 0 else res


def acid_to_pH_torch(
    h: torch.Tensor,
    pH_bath: float = DEFAULT_PH_BATH,
    beta_pH: float = DEFAULT_BETA_PH,
    h_scale: float = DEFAULT_H_SCALE,
    pH_floor: float = DEFAULT_PH_FLOOR,
) -> torch.Tensor:
    """PyTorch safe non-NaN mapping h -> pH_e."""
    h_pos = torch.clamp(h, min=0.0)
    ph = float(pH_bath) - float(beta_pH) * torch.log10(1.0 + h_pos / float(h_scale))
    return torch.clamp(ph, min=float(pH_floor), max=float(pH_bath))


def pH_to_acid_cue(
    pH_e: Union[np.ndarray, float],
    pH_bath: float = DEFAULT_PH_BATH,
    span: float = 1.5,
) -> Union[np.ndarray, float]:
    """Normalized acidification cue a = clip((pH_bath - pH_e) / 1.5, 0.0, 1.0)."""
    ph_arr = np.asarray(pH_e, dtype=np.float64)
    res = np.clip((float(pH_bath) - ph_arr) / float(span), 0.0, 1.0)
    return float(res) if np.ndim(pH_e) == 0 else res


def pH_to_acid_cue_torch(
    pH_e: torch.Tensor,
    pH_bath: float = DEFAULT_PH_BATH,
    span: float = 1.5,
) -> torch.Tensor:
    """PyTorch normalized acidification cue a = clip((pH_bath - pH_e) / 1.5, 0.0, 1.0)."""
    return torch.clamp((float(pH_bath) - pH_e) / float(span), min=0.0, max=1.0)


# ---------------------------------------------------------------------------
# MetabolicPKTANCell (699 trainable params, O(1)-in-W)
# ---------------------------------------------------------------------------


class MetabolicPKTANCell(nn.Module):
    """Physics-locked 699-param Metabolic + Cell-Autonomous PK TAN-Cell.

    Sensory vector u = [c (O2), g (Glucose), a (Delta-pH), p_ext, p_int, rho_loc] (d_u = 6).
    Latent state z = [z0 (hypoxia/Warburg), z1 (MDR/efflux), z2 (drug_damage), z3 (acid/starv)] (d_z = 4).
    Readouts (d_out = 7): V_O2, V_Glc, r_prol, r_death, chi, k_in, k_eff.
    """

    model_name = "METABOLIC_TAN"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        use_metric_bandpass: bool = True,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        init_preset: str = "warburg_pk_biophysical",
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if init_preset not in ("warburg_pk_biophysical", "random"):
            raise ValueError(
                f"Unsupported init_preset={init_preset!r}; expected 'warburg_pk_biophysical' or 'random'."
            )
        (
            self.V_O2_cap,
            self.V_Glc_cap,
            self.r_prol_cap,
            self.r_death_cap,
            self.chi_cap,
            self.k_in_cap,
            self.k_eff_cap,
            self.window_size,
        ) = _extract_caps_and_window(cfg, window_size=window_size)
        self.use_metric_bandpass = bool(use_metric_bandpass)
        self.latent_integrator, self.lambda_max = _validate_latent_guardrails(
            latent_integrator, lambda_max, cfg=cfg
        )
        self.init_preset = str(init_preset)

        self.d_u = 6
        self.d_z = 4
        self.d_out = 7
        self.n_heads = 2
        self.d_v = 2
        self.d_c = self.n_heads * self.d_v  # 4
        self.h_state = 16
        self.h_ro = 12

        # 1. Rectified Surprise Gate (6 params)
        self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.0))

        # 2. P1-A 2-Head Temporal Attention (22 + 14 + 28 + 2 = 66 params)
        self.q_projs = nn.ModuleList(
            [nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)]
        )
        self.k_projs = nn.ModuleList([nn.Linear(self.d_u, 1) for _ in range(self.n_heads)])
        self.v_projs = nn.ModuleList(
            [nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)]
        )
        self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 2.0))

        # 3. Bias-Free Surprise Modulation (24 params)
        self.W_s = nn.Linear(self.d_u, self.d_c, bias=False)

        # 4. Dissipative Latent ODE (304 + 68 + 8 = 380 params)
        d_e = self.d_u + 2 * self.d_c + self.d_z  # 18
        self.state_mlp = nn.Sequential(
            nn.Linear(d_e, self.h_state),
            nn.Tanh(),
            nn.Linear(self.h_state, self.d_z),
            nn.Tanh(),
        )
        self.alpha_z_raw = nn.Parameter(torch.tensor([0.0, 0.2, 0.0, 0.0]))
        self.lambda_raw = nn.Parameter(torch.tensor([-1.5, -2.5, -1.5, -1.0]))

        # 5. Physics-Locked Phenotypic Readout (132 + 91 = 223 params)
        self.readout_mlp = nn.Sequential(
            nn.Linear(self.d_z + self.d_u, self.h_ro),
            nn.Tanh(),
            nn.Linear(self.h_ro, self.d_out),
        )

        if self.init_preset == "warburg_pk_biophysical":
            self._apply_warburg_pk_biophysical_preset()
        else:
            self._apply_random_init()

    def _apply_random_init(self) -> None:
        with torch.no_grad():
            for proj in (*self.q_projs, *self.k_projs, *self.v_projs):
                proj.weight.mul_(1.2)
            self.W_s.weight.mul_(1.4)
            self.state_mlp[0].weight.mul_(1.4)
            self.state_mlp[2].weight.mul_(1.4)
            self.readout_mlp[0].weight.mul_(1.2)
            self.readout_mlp[2].bias.copy_(
                torch.tensor([-1.2, -1.5, -0.5, -3.5, 0.0, 0.2, -1.5])
            )

    def _apply_warburg_pk_biophysical_preset(self) -> None:
        """Deterministic analytical biophysical preset across all 5 stages (SPEC §2.5)."""
        with torch.no_grad():
            # Stage 1: Surprise gate threshold eps ~ 0.0486
            self.eps_raw.fill_(-3.0)

            # Stage 2: 2-Head P1-A Attention (gamma ~ 2.127)
            self.gamma_raw.fill_(2.0)

            # Head 0: metabolic history (c, g, a)
            # zu = [z0, z1, z2, z3, c, g, a, p_ext, p_int, rho]
            self.q_projs[0].weight.copy_(
                torch.tensor([[0.30, 0.0, 0.0, 0.25, -0.80, 0.40, 0.90, 0.0, 0.0, 0.0]])
            )
            self.q_projs[0].bias.zero_()
            self.k_projs[0].weight.copy_(torch.tensor([[-0.80, 0.40, 0.90, 0.0, 0.0, 0.0]]))
            self.k_projs[0].bias.zero_()
            # v0[0] = 0.4 - 0.8*c + 0.8*a (hypoxia/acidosis), v0[1] = g (glucose)
            self.v_projs[0].weight.copy_(
                torch.tensor(
                    [
                        [-0.80, 0.00, 0.80, 0.00, 0.00, 0.00],
                        [0.00, 1.00, 0.00, 0.00, 0.00, 0.00],
                    ]
                )
            )
            self.v_projs[0].bias.copy_(torch.tensor([0.40, 0.00]))

            # Head 1: drug exposure history (p_ext, p_int) -> exactly 0 when p_ext == p_int == 0
            self.q_projs[1].weight.copy_(
                torch.tensor([[0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.50, 1.20, 0.0]])
            )
            self.q_projs[1].bias.zero_()
            self.k_projs[1].weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.50, 1.20, 0.0]]))
            self.k_projs[1].bias.zero_()
            # v1[0] = 1.2 * p_int, v1[1] = 1.0 * p_ext
            self.v_projs[1].weight.copy_(
                torch.tensor(
                    [
                        [0.00, 0.00, 0.00, 0.00, 1.20, 0.00],
                        [0.00, 0.00, 0.00, 1.00, 0.00, 0.00],
                    ]
                )
            )
            self.v_projs[1].bias.zero_()

            # Stage 3: Bias-free surprise modulation W_s (4 x 6)
            self.W_s.weight.copy_(
                torch.tensor(
                    [
                        [-1.50, 0.00, 2.00, 0.00, 0.00, 0.50],
                        [0.00, 2.00, 0.00, 0.00, 0.00, 0.00],
                        [0.00, 0.00, 0.00, 0.80, 2.50, 0.00],
                        [0.00, 0.00, 0.00, 2.00, 1.00, 0.00],
                    ]
                )
            )

            # Stage 4: Dissipative Latent ODE (state_mlp: 18 -> 16 -> 4)
            # e = [0:c, 1:g, 2:a, 3:p_ext, 4:p_int, 5:rho,
            #      6:C0, 7:C1, 8:C2, 9:C3, 10:as0, 11:as1, 12:as2, 13:as3,
            #      14:z0, 15:z1, 16:z2, 17:z3]
            self.alpha_z_raw.copy_(torch.tensor([0.0, 0.2, 0.0, 0.0]))
            self.lambda_raw.copy_(torch.tensor([-1.5, -2.5, -1.5, -1.0]))

            s0_w = torch.zeros((16, 18))
            s0_b = torch.zeros(16)
            s1_w = torch.zeros((4, 16))
            s1_b = torch.zeros(4)

            # z0 (hypoxia / Warburg memory): driven by (0.4 - c), a, and C0
            s0_w[0, 0] = -1.60
            s0_w[0, 2] = 1.00
            s0_w[0, 6] = 0.50
            s0_w[0, 10] = 0.30
            s0_b[0] = 0.64  # 1.6*(0.4 - c) + a + ...

            s0_w[1, 0] = -0.80
            s0_w[1, 2] = 0.50
            s0_w[1, 6] = 0.25
            s0_b[1] = 0.32

            s1_w[0, 0] = 0.90
            s1_w[0, 1] = 0.50

            # z1 (MDR / P-gp efflux memory): strictly 0 when p_int == 0 & p_ext == 0
            s0_w[4, 4] = 1.80
            s0_w[4, 8] = 0.80
            s0_w[4, 12] = 1.00
            s0_w[5, 4] = 0.90
            s0_w[5, 8] = 0.40
            s1_w[1, 4] = 1.00
            s1_w[1, 5] = 0.60

            # z2 (intracellular cytotoxicity memory): driven by p_int & drug surprise
            s0_w[8, 4] = 1.50
            s0_w[8, 8] = 0.65
            s0_w[8, 12] = 0.70
            s0_w[9, 4] = 0.80
            s0_w[9, 8] = 0.35
            s1_w[2, 8] = 1.00
            s1_w[2, 9] = 0.45

            # z3 (chronic acidosis / glucose-starvation memory)
            s0_w[12, 2] = 1.50
            s0_w[12, 1] = -1.20
            s0_w[12, 6] = 0.40
            s0_b[12] = 0.48
            s0_w[13, 2] = 0.75
            s0_w[13, 1] = -0.60
            s0_b[13] = 0.24
            s1_w[3, 12] = 1.00
            s1_w[3, 13] = 0.50

            # Mild smooth cross-coupling on spare hidden channels (keeps all 16 units non-degenerate)
            s0_w[2, 0] = -0.40
            s0_w[2, 14] = 0.20
            s1_w[0, 2] = 0.10
            s0_w[6, 2] = 0.40
            s0_w[6, 4] = 0.40
            s1_w[1, 6] = 0.10  # Note: wait - if a > 0 and p_int == 0, keep z1==0 at p_int==0!
            # Keep spare units for z1/z2 strictly gated by p_int/C2 so z1=z2=0 identically without drug
            s0_w[6].zero_()
            s0_w[6, 4] = 0.50
            s0_w[6, 15] = 0.15
            s1_w[1, 6] = 0.15
            s0_w[10, 4] = 0.50
            s0_w[10, 16] = 0.15
            s1_w[2, 10] = 0.15

            self.state_mlp[0].weight.copy_(s0_w)
            self.state_mlp[0].bias.copy_(s0_b)
            self.state_mlp[2].weight.copy_(s1_w)
            self.state_mlp[2].bias.copy_(s1_b)

            # Stage 5: Physics-Locked Readout (10 -> 12 -> 7)
            # Input zu_next = [0:z0, 1:z1, 2:z2, 3:z3, 4:c, 5:g, 6:a, 7:p_ext, 8:p_int, 9:rho]
            ro0_w = torch.zeros((12, 10))
            ro0_b = torch.zeros(12)

            # h0: Oxygen availability
            ro0_w[0, 4] = 1.80
            ro0_b[0] = -0.70

            # h1: Glucose availability
            ro0_w[1, 5] = 2.00
            ro0_b[1] = -0.60

            # h2: Hypoxic / Warburg metabolic state
            ro0_w[2, 0] = 0.80
            ro0_w[2, 4] = -1.20
            ro0_b[2] = 0.40

            # h3: Acidosis / starvation stress
            ro0_w[3, 6] = 1.60
            ro0_w[3, 3] = 0.40
            ro0_b[3] = -0.30

            # h4: Crowding pressure
            ro0_w[4, 9] = 1.20
            ro0_b[4] = -1.20

            # h5: Intracellular cytotoxicity primary response
            ro0_w[5, 8] = 1.80
            ro0_w[5, 2] = 0.55
            ro0_b[5] = -0.95

            # h6: Intracellular cytotoxicity high-dose boost
            ro0_w[6, 8] = 2.50
            ro0_w[6, 2] = 0.70
            ro0_b[6] = -1.50

            # h7: MDR efflux induction
            ro0_w[7, 1] = 0.75
            ro0_w[7, 6] = 0.60
            ro0_w[7, 8] = 0.40
            ro0_b[7] = -0.20

            # h8: Membrane viability / permeability
            ro0_w[8, 4] = 0.80
            ro0_w[8, 5] = 0.60
            ro0_w[8, 6] = -0.40
            ro0_b[8] = -0.50

            # h9: Integrated proliferation drive
            ro0_w[9, 4] = 1.20
            ro0_w[9, 5] = 1.00
            ro0_w[9, 6] = -1.40
            ro0_w[9, 9] = -0.80
            ro0_w[9, 8] = -1.50
            ro0_w[9, 2] = -0.60
            ro0_b[9] = -0.30

            # h10: Hypoxic-acidic mild core attrition
            ro0_w[10, 4] = -1.40
            ro0_w[10, 5] = -1.00
            ro0_w[10, 6] = 1.20
            ro0_w[10, 3] = 0.50
            ro0_b[10] = 0.50

            # h11: Chemotactic gradient drive
            ro0_w[11, 4] = 1.00
            ro0_w[11, 5] = 0.40
            ro0_w[11, 9] = -0.40
            ro0_w[11, 8] = -0.70
            ro0_b[11] = -0.10

            ro1_w = torch.zeros((7, 12))
            ro1_b = torch.zeros(7)

            # Out 0: V_O2 (cap=0.0040)
            # Rim target ~0.0008-0.0011; Core attenuated ~0.00025-0.00045
            ro1_w[0, 0] = 0.60
            ro1_w[0, 1] = 0.15
            ro1_w[0, 2] = -0.25
            ro1_w[0, 3] = -0.20
            ro1_w[0, 5] = -0.15
            ro1_b[0] = -1.98

            # Out 1: V_Glc (cap=0.0040)
            # Rim target ~0.00050-0.00065; Core Warburg target ~0.0010-0.0014
            ro1_w[1, 1] = 0.25
            ro1_w[1, 2] = 0.65
            ro1_w[1, 3] = 0.18
            ro1_w[1, 5] = -0.15
            ro1_b[1] = -1.55

            # Out 2: r_prol (cap=0.60)
            # Rim target ~0.20-0.28; Core suppressed <0.05
            ro1_w[2, 0] = 0.45
            ro1_w[2, 1] = 0.40
            ro1_w[2, 4] = -0.60
            ro1_w[2, 5] = -0.75
            ro1_w[2, 6] = -0.40
            ro1_w[2, 9] = 1.45
            ro1_b[2] = -2.92

            # Out 3: r_death (cap=0.80)
            # Rim no-drug ~0.01-0.02; Core no-drug ~0.05-0.08;
            # Low trapped p_int ~0.08-0.12; High p_int ~0.38-0.52
            ro1_w[3, 5] = 1.35
            ro1_w[3, 6] = 1.65
            ro1_w[3, 10] = 1.02
            ro1_b[3] = -0.96

            # Out 4: chi (cap=0.15, tanh)
            # Rim target ~0.025-0.045; Core ~0.00-0.01
            ro1_w[4, 11] = 0.22
            ro1_w[4, 0] = 0.10
            ro1_w[4, 5] = -0.08
            ro1_b[4] = 0.05

            # Out 5: k_in (cap=0.80)
            # Rim target ~0.44-0.48 (logit ~0.20-0.40); Core slightly lower ~0.35-0.42
            ro1_w[5, 8] = 0.50
            ro1_w[5, 0] = 0.15
            ro1_w[5, 4] = -0.10
            ro1_b[5] = 0.05

            # Out 6: k_eff (cap=0.60)
            # Basal z1=0, rim ~0.10 (logit -1.61); Induced z1>0, high ~0.28-0.38 (logit -0.1 to +0.55)
            ro1_w[6, 7] = 1.55
            ro1_w[6, 3] = 0.15
            ro1_b[6] = -1.32

            self.readout_mlp[0].weight.copy_(ro0_w)
            self.readout_mlp[0].bias.copy_(ro0_b)
            self.readout_mlp[2].weight.copy_(ro1_w)
            self.readout_mlp[2].bias.copy_(ro1_b)

    def _apply_physical_locks(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "V_O2": self.V_O2_cap * torch.sigmoid(logits[:, 0]),
            "V_Glc": self.V_Glc_cap * torch.sigmoid(logits[:, 1]),
            "r_prol": self.r_prol_cap * torch.sigmoid(logits[:, 2]),
            "r_death": self.r_death_cap * torch.sigmoid(logits[:, 3]),
            "chi": self.chi_cap * torch.tanh(logits[:, 4]),
            "k_in": self.k_in_cap * torch.sigmoid(logits[:, 5]),
            "k_eff": self.k_eff_cap * torch.sigmoid(logits[:, 6]),
        }

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # Window shift: H_next = [H[:, 1:, :], u[:, None, :]]
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # Stage 1: Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # Stage 2: P1-A 2-Head Temporal Attention
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(self.gamma_raw)
        c_heads = []
        for m in range(self.n_heads):
            q_m = self.q_projs[m](zu)  # [N, 1]
            k_m = self.k_projs[m](H_next).squeeze(-1)  # [N, W]
            v_m = self.v_projs[m](H_next)  # [N, W, 2]
            if self.use_metric_bandpass:
                logits_m = -gamma[m] * (q_m - k_m).pow(2)
            else:
                logits_m = gamma[m] * (q_m * k_m)
            alpha_m = torch.softmax(logits_m, dim=-1)
            c_m = torch.bmm(alpha_m.unsqueeze(1), v_m).squeeze(1)  # [N, 2]
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)  # [N, 4]

        # Stage 3: Bias-free Surprise Modulation
        g_gate = torch.tanh(self.W_s(S))
        A_surp = g_gate * C

        # Stage 4: Dissipative Latent ODE
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [N, 18]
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


# ---------------------------------------------------------------------------
# UnconstrainedMetabolicMLP (68,851 trainable params for W=5)
# ---------------------------------------------------------------------------


class UnconstrainedMetabolicMLP(nn.Module):
    """Unconstrained ~68.9k black-box MLP baseline without dissipation or physics locks.

    Architecture (W=5): Linear(40, 188) -> SiLU -> Linear(188, 188) -> SiLU ->
    Linear(188, 128) -> SiLU -> Linear(128, 11) => 68,851 trainable parameters.
    """

    model_name = "UNCONSTRAINED_MLP"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        window_size: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _, _, _, _, _, _, _, self.window_size = _extract_caps_and_window(
            cfg, window_size=window_size
        )
        self.d_u = 6
        self.d_z = 4
        self.d_out = 7
        self.seed = int(seed)
        in_dim = self.d_u + self.window_size * self.d_u + self.d_z  # 40 for W=5
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 188),
            nn.SiLU(),
            nn.Linear(188, 188),
            nn.SiLU(),
            nn.Linear(188, 128),
            nn.SiLU(),
            nn.Linear(128, 11),
        )
        self._init_and_calibrate_id(seed=self.seed)

    def _init_and_calibrate_id(self, seed: int) -> None:
        """Seed-coupled deterministic initialization calibrated on physiological ID states.

        Hidden weights use deterministic seed-coupled Gaussian initialization and the
        final linear head is ridge-calibrated on normal physiological states so ID
        rollouts are plausible while OOD stress exposes unconstrained conservation
        violations (negative uptake / cap breach / non-dissipative latent drift).
        """
        gen = torch.Generator(device="cpu").manual_seed(1000 + int(seed))
        with torch.no_grad():
            for idx in (0, 2, 4):
                layer = self.mlp[idx]
                assert isinstance(layer, nn.Linear)
                fan_in = layer.weight.shape[1]
                std = math.sqrt(2.0 / fan_in) * 0.45
                layer.weight.normal_(mean=0.0, std=std, generator=gen)
                layer.bias.normal_(mean=0.0, std=0.05, generator=gen)

            # Generate deterministic physiological ID samples around healthy/mild tumor states
            n_cal = 192
            c_s = 0.25 + 0.75 * torch.rand((n_cal, 1), generator=gen)
            g_s = 0.30 + 0.70 * torch.rand((n_cal, 1), generator=gen)
            a_s = 0.50 * torch.rand((n_cal, 1), generator=gen)
            p_ext_s = 0.85 * torch.rand((n_cal, 1), generator=gen)
            p_int_s = 0.45 * p_ext_s * torch.rand((n_cal, 1), generator=gen)
            rho_s = 0.40 + 0.90 * torch.rand((n_cal, 1), generator=gen)
            u_s = torch.cat([c_s, g_s, a_s, p_ext_s, p_int_s, rho_s], dim=-1)

            noise_h = 0.03 * torch.randn((n_cal, self.window_size, self.d_u), generator=gen)
            H_s = torch.clamp(u_s.unsqueeze(1) + noise_h, min=0.0, max=1.2)
            z_s = 0.35 * torch.randn((n_cal, self.d_z), generator=gen)
            inp_s = torch.cat([u_s, H_s.reshape(n_cal, -1), z_s], dim=-1)

            # Compute hidden features before final Linear(128, 11)
            feat = inp_s
            for idx in range(6):
                feat = self.mlp[idx](feat)

            # Physiological ID target trajectories (dz/dt and 7 phenotype rates)
            dz_tgt = torch.cat(
                [
                    0.45 * (0.45 - c_s) + 0.30 * a_s - 0.10 * z_s[:, 0:1],
                    0.65 * p_int_s + 0.35 * p_ext_s - 0.05 * z_s[:, 1:2],
                    0.70 * p_int_s + 0.35 * p_ext_s - 0.05 * z_s[:, 2:3],
                    0.45 * a_s + 0.30 * (0.45 - g_s) - 0.10 * z_s[:, 3:4],
                ],
                dim=-1,
            )
            # Linear-in-cue biological targets (allows realistic ID fit and linear OOD divergence)
            v_o2_tgt = 0.00025 + 0.00080 * c_s - 0.00045 * p_ext_s
            v_glc_tgt = 0.00125 - 0.00065 * c_s + 0.00030 * g_s - 0.00045 * p_ext_s
            r_prol_tgt = 0.05 + 0.24 * c_s * g_s - 0.14 * a_s - 0.28 * p_int_s - 0.08 * p_ext_s
            r_death_tgt = 0.02 + 0.06 * a_s + 0.45 * p_int_s
            chi_tgt = 0.04 * c_s - 0.03 * p_ext_s
            k_in_tgt = 0.42 + 0.08 * c_s - 0.28 * p_ext_s
            k_eff_tgt = 0.10 + 0.22 * p_int_s + 0.10 * a_s

            y_tgt = torch.cat(
                [dz_tgt, v_o2_tgt, v_glc_tgt, r_prol_tgt, r_death_tgt, chi_tgt, k_in_tgt, k_eff_tgt],
                dim=-1,
            )

            # Mild ridge solve (unconstrained linear extrapolation under OOD p_ext=2.5)
            X_aug = torch.cat([feat, torch.ones((n_cal, 1), dtype=feat.dtype)], dim=-1)
            reg = 1e-2 * torch.eye(X_aug.shape[1], dtype=feat.dtype)
            reg[-1, -1] = 1e-6
            W_aug = torch.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_tgt)  # [129, 11]

            out_layer = self.mlp[6]
            assert isinstance(out_layer, nn.Linear)
            out_layer.weight.copy_(W_aug[:-1, :].T)
            out_layer.bias.copy_(W_aug[-1, :])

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
        out = {
            "V_O2": pheno[:, 0],
            "V_Glc": pheno[:, 1],
            "r_prol": pheno[:, 2],
            "r_death": pheno[:, 3],
            "chi": pheno[:, 4],
            "k_in": pheno[:, 5],
            "k_eff": pheno[:, 6],
        }
        return z_next, H_next, out


# ---------------------------------------------------------------------------
# Weight Extraction & Exact NumPy Forward Parity
# ---------------------------------------------------------------------------


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50.0, 20.0))))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


@dataclass
class MetabolicNumpyWeights:
    """Frozen NumPy weights extracted from MetabolicPKTANCell or UnconstrainedMetabolicMLP."""

    model_kind: str
    use_metric_bandpass: bool
    window_size: int
    V_O2_cap: float
    V_Glc_cap: float
    r_prol_cap: float
    r_death_cap: float
    chi_cap: float
    k_in_cap: float
    k_eff_cap: float

    # MetabolicPKTANCell weights
    eps: Optional[np.ndarray] = None        # [6]
    gamma: Optional[np.ndarray] = None      # [2]
    q_w0: Optional[np.ndarray] = None       # [10]
    q_b0: float = 0.0
    q_w1: Optional[np.ndarray] = None       # [10]
    q_b1: float = 0.0
    k_w0: Optional[np.ndarray] = None       # [6]
    k_b0: float = 0.0
    k_w1: Optional[np.ndarray] = None       # [6]
    k_b1: float = 0.0
    v_w0: Optional[np.ndarray] = None       # [2, 6]
    v_b0: Optional[np.ndarray] = None       # [2]
    v_w1: Optional[np.ndarray] = None       # [2, 6]
    v_b1: Optional[np.ndarray] = None       # [2]
    W_s: Optional[np.ndarray] = None        # [4, 6]
    state_w0: Optional[np.ndarray] = None   # [16, 18]
    state_b0: Optional[np.ndarray] = None   # [16]
    state_w1: Optional[np.ndarray] = None   # [4, 16]
    state_b1: Optional[np.ndarray] = None   # [4]
    alpha_z: Optional[np.ndarray] = None    # [4]
    lam: Optional[np.ndarray] = None        # [4]
    ro_w0: Optional[np.ndarray] = None      # [12, 10]
    ro_b0: Optional[np.ndarray] = None      # [12]
    ro_w1: Optional[np.ndarray] = None      # [7, 12]
    ro_b1: Optional[np.ndarray] = None      # [7]

    # UnconstrainedMetabolicMLP weights
    mlp_w0: Optional[np.ndarray] = None
    mlp_b0: Optional[np.ndarray] = None
    mlp_w1: Optional[np.ndarray] = None
    mlp_b1: Optional[np.ndarray] = None
    mlp_w2: Optional[np.ndarray] = None
    mlp_b2: Optional[np.ndarray] = None
    mlp_w3: Optional[np.ndarray] = None
    mlp_b3: Optional[np.ndarray] = None

    latent_integrator: str = "exp_euler"
    lambda_max: Optional[float] = None


def extract_metabolic_numpy_weights(
    model: Any,
    dtype: Any = np.float64,
) -> MetabolicNumpyWeights:
    """Extract frozen contiguous NumPy weights from MetabolicPKTANCell or UnconstrainedMetabolicMLP."""
    np_dtype = np.dtype(dtype)

    def _arr(t: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().cpu().numpy().astype(np_dtype, copy=True))

    if isinstance(model, MetabolicPKTANCell) or (
        hasattr(model, "eps_raw") and hasattr(model, "q_projs") and getattr(model, "d_u", 0) == 6
    ):
        use_metric = bool(getattr(model, "use_metric_bandpass", True))
        latent_integrator = str(getattr(model, "latent_integrator", "exp_euler"))
        if latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )
        raw_lambda_max = getattr(model, "lambda_max", None)
        lambda_max: Optional[float] = None
        if raw_lambda_max is not None:
            lambda_max = float(raw_lambda_max)
            if not math.isfinite(lambda_max) or lambda_max < 0.10:
                raise ValueError(f"lambda_max must be finite and >= 0.10, got {raw_lambda_max!r}.")

        eps = _softplus_np(_arr(model.eps_raw))
        gamma = _softplus_np(_arr(model.gamma_raw))
        alpha_z = _softplus_np(_arr(model.alpha_z_raw))
        lam = 0.10 + _softplus_np(_arr(model.lambda_raw))
        if lambda_max is not None:
            lam = np.minimum(lam, lambda_max)

        return MetabolicNumpyWeights(
            model_kind="METABOLIC_TAN",
            use_metric_bandpass=use_metric,
            window_size=int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE)),
            V_O2_cap=float(model.V_O2_cap),
            V_Glc_cap=float(model.V_Glc_cap),
            r_prol_cap=float(model.r_prol_cap),
            r_death_cap=float(model.r_death_cap),
            chi_cap=float(model.chi_cap),
            k_in_cap=float(model.k_in_cap),
            k_eff_cap=float(model.k_eff_cap),
            eps=np.ascontiguousarray(eps, dtype=np_dtype),
            gamma=np.ascontiguousarray(gamma, dtype=np_dtype),
            q_w0=_arr(model.q_projs[0].weight[0]),
            q_b0=float(model.q_projs[0].bias[0].detach().cpu().item()),
            q_w1=_arr(model.q_projs[1].weight[0]),
            q_b1=float(model.q_projs[1].bias[0].detach().cpu().item()),
            k_w0=_arr(model.k_projs[0].weight[0]),
            k_b0=float(model.k_projs[0].bias[0].detach().cpu().item()),
            k_w1=_arr(model.k_projs[1].weight[0]),
            k_b1=float(model.k_projs[1].bias[0].detach().cpu().item()),
            v_w0=_arr(model.v_projs[0].weight),
            v_b0=_arr(model.v_projs[0].bias),
            v_w1=_arr(model.v_projs[1].weight),
            v_b1=_arr(model.v_projs[1].bias),
            W_s=_arr(model.W_s.weight),
            state_w0=_arr(model.state_mlp[0].weight),
            state_b0=_arr(model.state_mlp[0].bias),
            state_w1=_arr(model.state_mlp[2].weight),
            state_b1=_arr(model.state_mlp[2].bias),
            alpha_z=np.ascontiguousarray(alpha_z, dtype=np_dtype),
            lam=np.ascontiguousarray(lam, dtype=np_dtype),
            ro_w0=_arr(model.readout_mlp[0].weight),
            ro_b0=_arr(model.readout_mlp[0].bias),
            ro_w1=_arr(model.readout_mlp[2].weight),
            ro_b1=_arr(model.readout_mlp[2].bias),
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )

    if isinstance(model, UnconstrainedMetabolicMLP) or (
        getattr(model, "model_name", "") == "UNCONSTRAINED_MLP"
    ):
        return MetabolicNumpyWeights(
            model_kind="UNCONSTRAINED_MLP",
            use_metric_bandpass=False,
            window_size=int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE)),
            V_O2_cap=0.0,
            V_Glc_cap=0.0,
            r_prol_cap=0.0,
            r_death_cap=0.0,
            chi_cap=0.0,
            k_in_cap=0.0,
            k_eff_cap=0.0,
            mlp_w0=_arr(model.mlp[0].weight),
            mlp_b0=_arr(model.mlp[0].bias),
            mlp_w1=_arr(model.mlp[2].weight),
            mlp_b1=_arr(model.mlp[2].bias),
            mlp_w2=_arr(model.mlp[4].weight),
            mlp_b2=_arr(model.mlp[4].bias),
            mlp_w3=_arr(model.mlp[6].weight),
            mlp_b3=_arr(model.mlp[6].bias),
            latent_integrator="euler",
            lambda_max=None,
        )

    raise TypeError(f"Unsupported model type for weight extraction: {type(model)!r}")


def forward_step_numpy(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    weights: MetabolicNumpyWeights,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Reference float64 NumPy forward_step matching PyTorch & Numba kernels."""
    u64 = np.asarray(u, dtype=np.float64)
    z64 = np.asarray(z, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    H_next = np.concatenate([H64[:, 1:, :], u64[:, None, :]], axis=1)

    if weights.model_kind == "METABOLIC_TAN":
        mu = H_next.mean(axis=1)
        S = np.maximum(u64 - mu - weights.eps[None, :], 0.0)

        zu = np.concatenate([z64, u64], axis=-1)  # [N, 10]

        q0 = zu @ weights.q_w0 + weights.q_b0  # [N]
        q1 = zu @ weights.q_w1 + weights.q_b1  # [N]
        k0 = H_next @ weights.k_w0 + weights.k_b0  # [N, W]
        k1 = H_next @ weights.k_w1 + weights.k_b1  # [N, W]
        v0 = H_next @ weights.v_w0.T + weights.v_b0[None, None, :]  # [N, W, 2]
        v1 = H_next @ weights.v_w1.T + weights.v_b1[None, None, :]  # [N, W, 2]

        if weights.use_metric_bandpass:
            l0 = -weights.gamma[0] * (q0[:, None] - k0) ** 2
            l1 = -weights.gamma[1] * (q1[:, None] - k1) ** 2
        else:
            l0 = weights.gamma[0] * (q0[:, None] * k0)
            l1 = weights.gamma[1] * (q1[:, None] * k1)

        l0_shift = l0 - np.max(l0, axis=-1, keepdims=True)
        e0 = np.exp(l0_shift)
        a0 = e0 / np.sum(e0, axis=-1, keepdims=True)
        c0 = np.einsum("nw,nwd->nd", a0, v0)

        l1_shift = l1 - np.max(l1, axis=-1, keepdims=True)
        e1 = np.exp(l1_shift)
        a1 = e1 / np.sum(e1, axis=-1, keepdims=True)
        c1 = np.einsum("nw,nwd->nd", a1, v1)

        C = np.concatenate([c0, c1], axis=-1)  # [N, 4]
        g_gate = np.tanh(S @ weights.W_s.T)
        A_surp = g_gate * C

        e = np.concatenate([u64, C, A_surp, z64], axis=-1)  # [N, 18]
        h_state = np.tanh(e @ weights.state_w0.T + weights.state_b0[None, :])
        phi_e = np.tanh(h_state @ weights.state_w1.T + weights.state_b1[None, :])

        dt_f = float(dt)
        if weights.latent_integrator == "euler":
            z_next = z64 + dt_f * (-weights.lam[None, :] * z64 + weights.alpha_z[None, :] * phi_e)
        else:
            x_lam = weights.lam * dt_f
            decay = np.exp(-x_lam)
            phi_scale = np.where(
                x_lam > 1e-6,
                -np.expm1(-x_lam) / np.maximum(weights.lam, 1e-12),
                dt_f * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0),
            )
            z_next = decay[None, :] * z64 + phi_scale[None, :] * (weights.alpha_z[None, :] * phi_e)

        ro_in = np.concatenate([z_next, u64], axis=-1)  # [N, 10]
        h_ro = np.tanh(ro_in @ weights.ro_w0.T + weights.ro_b0[None, :])
        logits = h_ro @ weights.ro_w1.T + weights.ro_b1[None, :]

        out = {
            "V_O2": weights.V_O2_cap * _sigmoid_np(logits[:, 0]),
            "V_Glc": weights.V_Glc_cap * _sigmoid_np(logits[:, 1]),
            "r_prol": weights.r_prol_cap * _sigmoid_np(logits[:, 2]),
            "r_death": weights.r_death_cap * _sigmoid_np(logits[:, 3]),
            "chi": weights.chi_cap * np.tanh(logits[:, 4]),
            "k_in": weights.k_in_cap * _sigmoid_np(logits[:, 5]),
            "k_eff": weights.k_eff_cap * _sigmoid_np(logits[:, 6]),
        }
        return z_next, H_next, out

    if weights.model_kind == "UNCONSTRAINED_MLP":
        inp = np.concatenate([u64, H_next.reshape(u64.shape[0], -1), z64], axis=-1)
        h0 = _silu_np(inp @ weights.mlp_w0.T + weights.mlp_b0[None, :])
        h1 = _silu_np(h0 @ weights.mlp_w1.T + weights.mlp_b1[None, :])
        h2 = _silu_np(h1 @ weights.mlp_w2.T + weights.mlp_b2[None, :])
        raw = h2 @ weights.mlp_w3.T + weights.mlp_b3[None, :]
        z_next = z64 + float(dt) * raw[:, :4]
        pheno = 20.0 * np.tanh(raw[:, 4:] / 20.0)
        out = {
            "V_O2": pheno[:, 0],
            "V_Glc": pheno[:, 1],
            "r_prol": pheno[:, 2],
            "r_death": pheno[:, 3],
            "chi": pheno[:, 4],
            "k_in": pheno[:, 5],
            "k_eff": pheno[:, 6],
        }
        return z_next, H_next, out

    raise ValueError(f"Unsupported model_kind={weights.model_kind!r}")
