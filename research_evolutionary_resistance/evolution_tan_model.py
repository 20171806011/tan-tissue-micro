"""Spatial Clonal Evolution, Competitive Release & Physics-Locked Adaptive Therapy.

Implements SPEC §§1, 3 for ``research_evolutionary_resistance``:
- Windows Numba/PyTorch DLL guard (TBB with automatic workqueue fallback)
- EvolutionSimConfig with strict validation
- ClonalEvolutionTANCell (exact P = 690 trainable params, 2,760 B FP32 < 3.5 KB,
  exp_euler dissipative latent ODE, branchless FiLM over clone_type in {0: S, 1: R},
  O(1)-in-W, physics-locked readouts, orthogonal fitness_cost scaling, and
  evolution_biophysical preset with algebraic alignment at p=0, fitness_cost=0)
- UnconstrainedEvolutionBaseline (68,552 params unconstrained SiLU MLP with
  deterministic seed-coupled ridge calibration for Exp R3 OOD conservation audit)
- compute_evolution_conservation_residual (exact FVM telescoping mass balance for
  O2 and Drug, mitosis balance, discrete maximum-principle field bounds, rate caps,
  and finiteness)
- EvolutionNumpyWeights, extract_evolution_numpy_weights, forward_step_numpy,
  and verify_pytorch_numba_parity (10-step FP64 + FP32 parity < 1e-5 for S and R)
- EvolutionTissueState & SpatialEvolutionSimulator with sequential @njit(cache=True)
  Patankar-IMEX 2D PDE solver (K_rb=64), 3x3 CSR crowding competition, conservative
  mitosis, S->R drug-stress transition, and 4 dosing controllers:
  untreated, mtd_continuous, metronomic_fixed, adaptive_therapy.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numba

if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

from numba import njit
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_V_O2_CAP = 0.0040
DEFAULT_R_PROL_CAP = 0.52
DEFAULT_R_DEATH_CAP = 1.40
DEFAULT_CHI_CAP = 0.15
DEFAULT_WINDOW_SIZE = 5

GOLDEN_ANGLE_INV = 0.6180339887498949
MASS_TOL = 1e-10
MITOSIS_TOL = 1e-12
RATE_TOL = 1e-12

VALID_CONTROLLERS: Tuple[str, ...] = (
    "untreated",
    "mtd_continuous",
    "metronomic_fixed",
    "adaptive_therapy",
)

ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Any], float, int]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class EvolutionSimConfig:
    """Configuration for spatial clonal evolution & adaptive therapy simulation."""

    # Spatial domain & time discretization
    L: float = 1.0
    G: int = 48                  # 48x48 uniform node-centered grid on [-L, L]^2
    dt: float = 0.25
    M_pde: int = 4               # PDE substeps per macro-step (dt_sub = 0.0625)
    K_rb: int = 64               # RB-GS sweeps (converges linear PDE to ~1e-13)
    M_mech: int = 2              # Mechanical substeps per macro-step

    # Mechanics, crowding & mitosis
    r_eq: float = 0.035
    r_cut: float = 0.060
    k_rep: float = 0.95
    k_adh: float = 0.008
    mu_mech: float = 0.38
    eps_g: float = 0.05
    w_div: float = 0.94          # Division mass threshold
    w_init: float = 0.65         # Initial cell biomass
    eta_deb: float = 0.50        # Debris conversion fraction upon death
    lambda_clr: float = 0.50     # Fast debris clearance so killed S frees spatial niche
    prune_mass_tol: float = 1e-3 # Recycle fully lysed slots (w + d < prune_mass_tol)

    # Bath sealing & PDE transport
    gamma_0: float = 20.0
    rho_seal: float = 92.0       # Crowding seals bath perfusion -> hypoxic core & competition
    D_c: float = 0.025           # O2 diffusivity
    K_m: float = 0.15            # O2 Michaelis-Menten half-saturation
    c_ext: float = 1.0           # Normoxic bath O2
    D_p: float = 0.045           # Drug diffusivity (balanced penetration & washout)
    K_mp: float = 0.25           # Drug uptake half-saturation
    lambda_p: float = 0.26       # Drug clearance rate during drug holidays
    V_pmax: float = 0.0012       # Drug cellular consumption coefficient

    # Micro-model dimensions & hard physics caps
    W: int = DEFAULT_WINDOW_SIZE
    window_size: int = DEFAULT_WINDOW_SIZE
    d_u: int = 4                 # u = [c, p, rho_loc, ||grad_c||]
    d_z: int = 4                 # z = [hypoxia_mem, drug_stress_mem, crowding_mem, adaptive_mem]
    d_out: int = 4               # [V_O2, r_prol, r_death, chi]
    lambda_max: Optional[float] = 2.0
    V_O2_cap: float = DEFAULT_V_O2_CAP
    r_prol_cap: float = DEFAULT_R_PROL_CAP
    r_death_cap: float = DEFAULT_R_DEATH_CAP
    chi_cap: float = DEFAULT_CHI_CAP

    # Clonal evolution & adaptive therapy defaults
    fitness_cost: float = 0.35           # Resistant metabolic fitness cost kappa in [0, 1)
    efflux_o2_penalty: float = 0.25      # Extra O2 maintenance demand for R at kappa=1
    crowding_comp_scale: float = 0.85    # Niche crowding suppression scale
    mu_s_to_r: float = 0.0006            # Drug-stress S -> R phenotypic/stochastic rate
    K_mut: float = 0.25                  # Drug half-max for S -> R transition induction
    mtd_dose: float = 1.0                # Standard / MTD external drug p_ext
    metronomic_dose: float = 0.32        # Fixed low-dose continuous/metronomic schedule
    adaptive_stop_ratio: float = 0.50    # Pause drug when B(t) < 0.50 * B_0
    adaptive_resume_ratio: float = 1.00  # Resume drug when B(t) >= 1.00 * B_0
    prog_ratio: float = 1.20             # Clinical progression threshold: B(t) >= 1.20 * B_0

    def __post_init__(self) -> None:
        if int(self.G) < 8:
            raise ValueError(f"G must be >= 8, got {self.G}")
        if int(self.M_pde) < 1:
            raise ValueError(f"M_pde must be >= 1, got {self.M_pde}")
        if int(self.M_mech) < 1:
            raise ValueError(f"M_mech must be >= 1, got {self.M_mech}")
        if int(self.K_rb) < 1:
            raise ValueError(f"K_rb must be >= 1, got {self.K_rb}")
        fc = float(self.fitness_cost)
        if not math.isfinite(fc) or fc < 0.0 or fc >= 1.0:
            raise ValueError(f"fitness_cost must be in [0.0, 1.0), got {self.fitness_cost}")
        if int(self.window_size) != DEFAULT_WINDOW_SIZE and int(self.W) == DEFAULT_WINDOW_SIZE:
            self.W = int(self.window_size)
        else:
            self.window_size = int(self.W)
        if int(self.window_size) < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.lambda_max is not None:
            lmax = float(self.lambda_max)
            if not math.isfinite(lmax) or lmax < 0.10:
                raise ValueError(f"lambda_max must be finite and >= 0.10, got {self.lambda_max}")
            self.lambda_max = lmax

    @property
    def dx(self) -> float:
        return 2.0 * float(self.L) / float(self.G - 1)

    @property
    def dt_sub(self) -> float:
        return float(self.dt) / float(self.M_pde)

    @property
    def dt_mech(self) -> float:
        return float(self.dt) / float(self.M_mech)


# ---------------------------------------------------------------------------
# Parameter & Latent Bound Helpers
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: nn.Module) -> Dict[str, Any]:
    """Return per-block parameter breakdown and FP32 byte footprint."""
    if isinstance(model, ClonalEvolutionTANCell):
        p_eps = model.eps_raw.numel()
        p_q = sum(p.numel() for m in model.q_projs for p in m.parameters() if p.requires_grad)
        p_k = sum(p.numel() for m in model.k_projs for p in m.parameters() if p.requires_grad)
        p_v = sum(p.numel() for m in model.v_projs for p in m.parameters() if p.requires_grad)
        p_gamma = model.gamma_raw.numel()
        p_attn = p_q + p_k + p_v + p_gamma
        p_ws = sum(p.numel() for p in model.W_s.parameters() if p.requires_grad)
        p_state_mlp = (
            sum(p.numel() for p in model.state_mlp_in.parameters() if p.requires_grad)
            + sum(p.numel() for p in model.state_mlp_out.parameters() if p.requires_grad)
        )
        p_rates = model.alpha_z_raw.numel() + model.lambda_raw.numel()
        p_film_state = model.film_gamma_state_raw.numel() + model.film_beta_state_raw.numel()
        p_latent = p_state_mlp + p_rates + p_film_state
        p_ro_mlp = (
            sum(p.numel() for p in model.ro_in.parameters() if p.requires_grad)
            + sum(p.numel() for p in model.ro_out.parameters() if p.requires_grad)
        )
        p_film_ro = model.film_gamma_ro_raw.numel() + model.film_beta_ro_raw.numel()
        p_readout = p_ro_mlp + p_film_ro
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
            "latent_film": int(p_film_state),
            "readout": int(p_readout),
            "readout_mlp": int(p_ro_mlp),
            "readout_film": int(p_film_ro),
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


def latent_bound_Bz(model_or_weights: Any) -> float:
    """Compute exact dissipative invariant ball radius B_z = max_k (alpha_{z,k} / lambda_k)."""
    if isinstance(model_or_weights, nn.Module):
        if hasattr(model_or_weights, "alpha_z_raw") and hasattr(model_or_weights, "lambda_raw"):
            with torch.no_grad():
                alpha_z = F.softplus(model_or_weights.alpha_z_raw)
                lam = 0.10 + F.softplus(model_or_weights.lambda_raw)
                lam_max = getattr(model_or_weights, "lambda_max", None)
                if lam_max is not None:
                    lam = torch.clamp(lam, max=float(lam_max))
                return float(torch.max(alpha_z / lam).detach().cpu().item())
        raise TypeError(f"Model {type(model_or_weights)!r} does not expose dissipative bounds.")

    alpha_z = getattr(model_or_weights, "alpha_z", None)
    lam = getattr(model_or_weights, "lam", None)
    if alpha_z is not None and lam is not None:
        return float(np.max(np.asarray(alpha_z, dtype=np.float64) / np.maximum(np.asarray(lam, dtype=np.float64), 1e-12)))
    raise TypeError(f"Cannot compute latent_bound_Bz for {type(model_or_weights)!r}")


def _extract_model_cfg(
    cfg: Optional[Any],
    window_size: Optional[int] = None,
) -> Tuple[float, float, float, float, int, Optional[float], float, float, float]:
    v_o2_cap = float(getattr(cfg, "V_O2_cap", DEFAULT_V_O2_CAP)) if cfg is not None else DEFAULT_V_O2_CAP
    r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
    r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
    chi_cap = float(getattr(cfg, "chi_cap", DEFAULT_CHI_CAP)) if cfg is not None else DEFAULT_CHI_CAP
    if window_size is not None:
        w = int(window_size)
    elif cfg is not None:
        w = int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
    else:
        w = DEFAULT_WINDOW_SIZE
    if w < 1:
        raise ValueError(f"window_size must be >= 1, got {w}")
    lmax_raw = getattr(cfg, "lambda_max", 2.0) if cfg is not None else 2.0
    lmax: Optional[float] = None
    if lmax_raw is not None:
        lmax = float(lmax_raw)
        if not math.isfinite(lmax) or lmax < 0.10:
            raise ValueError(f"lambda_max must be finite and >= 0.10, got {lmax_raw!r}")
    fitness_cost = float(getattr(cfg, "fitness_cost", 0.35)) if cfg is not None else 0.35
    if not math.isfinite(fitness_cost) or fitness_cost < 0.0 or fitness_cost >= 1.0:
        raise ValueError(f"fitness_cost must be in [0.0, 1.0), got {fitness_cost!r}")
    efflux_o2_penalty = float(getattr(cfg, "efflux_o2_penalty", 0.75)) if cfg is not None else 0.75
    crowding_comp_scale = float(getattr(cfg, "crowding_comp_scale", 0.85)) if cfg is not None else 0.85
    return (
        v_o2_cap,
        r_prol_cap,
        r_death_cap,
        chi_cap,
        w,
        lmax,
        fitness_cost,
        efflux_o2_penalty,
        crowding_comp_scale,
    )


# ---------------------------------------------------------------------------
# ClonalEvolutionTANCell (Exact P = 690 trainable parameters)
# ---------------------------------------------------------------------------


class ClonalEvolutionTANCell(nn.Module):
    """Physics-locked 690-param Clonal Evolution TAN-Cell with branchless FiLM.

    Sensory input ``u = [c, p, rho_loc, ||grad_c||]`` (d_u = 4).
    Latent state ``z = [hypoxia_mem, drug_stress_mem, crowding_mem, adaptive_mem]`` (d_z = 4).
    Clone index ``clone_type`` in ``{0: drug_sensitive (S), 1: drug_resistant (R)}``.
    Readouts: ``V_O2``, ``r_prol``, ``r_death``, ``chi``.
    """

    model_name = "EVOLUTION_TAN"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        use_metric_bandpass: bool = True,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        init_preset: str = "evolution_biophysical",
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if init_preset not in ("evolution_biophysical", "random"):
            raise ValueError(
                f"Unsupported init_preset={init_preset!r}; expected 'evolution_biophysical' or 'random'."
            )
        if latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )
        (
            self.V_O2_cap,
            self.r_prol_cap,
            self.r_death_cap,
            self.chi_cap,
            self.window_size,
            cfg_lmax,
            self.fitness_cost,
            self.efflux_o2_penalty,
            self.crowding_comp_scale,
        ) = _extract_model_cfg(cfg, window_size=window_size)

        if lambda_max is not None:
            lmax_f = float(lambda_max)
            if not math.isfinite(lmax_f) or lmax_f < 0.10:
                raise ValueError(f"lambda_max must be finite and >= 0.10, got {lambda_max!r}")
            self.lambda_max: Optional[float] = lmax_f
        else:
            self.lambda_max = cfg_lmax

        self.use_metric_bandpass = bool(use_metric_bandpass)
        self.latent_integrator = str(latent_integrator)
        self.init_preset = str(init_preset)

        self.d_u = 4
        self.d_z = 4
        self.d_out = 4
        self.n_heads = 2
        self.d_v = 2
        self.d_c = 4
        self.h_state = 16
        self.h_ro = 12
        self.n_clones = 2

        # Stage 1: Rectified Surprise Gate (4 params)
        self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.0))

        # Stage 2: P1-A 2-Head 1D Metric Band-Pass Temporal Attention (50 params)
        self.q_projs = nn.ModuleList([nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)])
        self.k_projs = nn.ModuleList([nn.Linear(self.d_u, 1) for _ in range(self.n_heads)])
        self.v_projs = nn.ModuleList([nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)])
        self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 2.0))

        # Stage 3: Bias-Free Surprise Modulation (16 params)
        self.W_s = nn.Linear(self.d_u, self.d_c, bias=False)

        # Stage 4: Branchless FiLM-Conditioned Dissipative Latent ODE (348 + 64 = 412 params)
        self.state_mlp_in = nn.Linear(16, self.h_state)
        self.state_mlp_out = nn.Linear(self.h_state, self.d_z)
        self.alpha_z_raw = nn.Parameter(torch.zeros(self.d_z))
        self.lambda_raw = nn.Parameter(torch.full((self.d_z,), -1.2))
        self.film_gamma_state_raw = nn.Parameter(torch.zeros((self.n_clones, self.h_state)))
        self.film_beta_state_raw = nn.Parameter(torch.zeros((self.n_clones, self.h_state)))

        # Stage 5: Branchless FiLM-Conditioned Physics-Locked Readout (160 + 48 = 208 params)
        self.ro_in = nn.Linear(self.d_z + self.d_u, self.h_ro)
        self.ro_out = nn.Linear(self.h_ro, self.d_out)
        self.film_gamma_ro_raw = nn.Parameter(torch.zeros((self.n_clones, self.h_ro)))
        self.film_beta_ro_raw = nn.Parameter(torch.zeros((self.n_clones, self.h_ro)))

        if self.init_preset == "evolution_biophysical":
            self._apply_evolution_biophysical_preset()
        else:
            self._apply_random_init()

    def _apply_random_init(self) -> None:
        with torch.no_grad():
            for proj in (*self.q_projs, *self.k_projs, *self.v_projs):
                proj.weight.mul_(1.2)
            self.W_s.weight.mul_(1.4)
            self.state_mlp_in.weight.mul_(1.4)
            self.state_mlp_out.weight.mul_(1.4)
            self.ro_in.weight.mul_(1.2)
            self.ro_out.bias.copy_(torch.tensor([-1.5, -0.3, -2.5, 0.0]))

    def _apply_evolution_biophysical_preset(self) -> None:
        """Deterministic analytical preset for competitive release & adaptive therapy.

        Guarantees exact algebraic equivalence between S (clone 0) and R (clone 1)
        when p = 0 everywhere (H_p = 0, z_drug = 0) and fitness_cost = 0.0 via
        zero-bias antagonistic dual-channel FiLM over drug-only channels.
        """
        cs = float(self.crowding_comp_scale)
        # Exact cancellation ratio for gamma_lo / gamma_hi at raw = +-4.0:
        # gamma_hi = 1 + 0.65 * tanh(4.0), gamma_lo = 1 + 0.65 * tanh(-4.0)
        gamma_hi = 1.0 + 0.65 * math.tanh(4.0)
        gamma_lo = 1.0 + 0.65 * math.tanh(-4.0)
        c_cancel = gamma_lo / gamma_hi  # ~ 0.21244

        with torch.no_grad():
            # Stage 1: Surprise gate threshold eps ~ 0.0486
            self.eps_raw.fill_(-3.0)

            # Stage 2: 2-Head P1-A Attention (gamma ~ 2.127)
            self.gamma_raw.fill_(2.0)

            # Head 0: O2 and crowding history (c, rho_loc)
            # zu = [z0, z1, z2, z3, c, p, rho_loc, grad_c]
            self.q_projs[0].weight.copy_(
                torch.tensor([[0.25, 0.0, 0.20, 0.0, 1.0, 0.0, -0.5, 0.0]])
            )
            self.q_projs[0].bias.zero_()
            self.k_projs[0].weight.copy_(torch.tensor([[1.0, 0.0, -0.5, 0.0]]))
            self.k_projs[0].bias.zero_()
            self.v_projs[0].weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ]
                )
            )
            self.v_projs[0].bias.zero_()

            # Head 1: drug exposure history ONLY (p) -> identically 0 when p == 0
            self.q_projs[1].weight.copy_(
                torch.tensor([[0.0, 0.40, 0.0, 0.0, 0.0, 1.20, 0.0, 0.0]])
            )
            self.q_projs[1].bias.zero_()
            self.k_projs[1].weight.copy_(torch.tensor([[0.0, 1.20, 0.0, 0.0]]))
            self.k_projs[1].bias.zero_()
            self.v_projs[1].weight.copy_(
                torch.tensor(
                    [
                        [0.0, 1.50, 0.0, 0.0],
                        [0.0, 0.80, 0.0, 0.0],
                    ]
                )
            )
            self.v_projs[1].bias.zero_()

            # Stage 3: Bias-free surprise modulation W_s (4 x 4)
            # Channels 0,1 = hypoxia & crowding (independent of p); Channels 2,3 = drug (depends on p only)
            self.W_s.weight.copy_(
                torch.tensor(
                    [
                        [-1.5, 0.0, 0.5, 0.0],
                        [0.0, 0.0, 1.5, 0.0],
                        [0.0, 2.2, 0.0, 0.0],
                        [0.0, 1.8, 0.0, 0.0],
                    ]
                )
            )

            # Stage 4: Dissipative Latent ODE (16 -> 16 -> 4)
            # e = [0:c, 1:p, 2:rho, 3:grad_c,
            #      4:C0(c), 5:C1(rho), 6:C2(p), 7:C3(p),
            #      8:as0, 9:as1, 10:as2(p), 11:as3(p),
            #      12:z0, 13:z1, 14:z2, 15:z3]
            self.alpha_z_raw.copy_(torch.tensor([0.0, -0.20, 0.0, 0.0]))
            self.lambda_raw.copy_(torch.tensor([-1.4, 1.15, -1.4, -1.4]))

            s0_w = torch.zeros((16, 16))
            s0_b = torch.zeros(16)
            s1_w = torch.zeros((4, 16))
            s1_b = torch.zeros(4)

            # z0: hypoxia memory (non-drug)
            s0_w[0, 0] = -2.0
            s0_w[0, 4] = -0.8
            s0_w[0, 8] = 0.4
            s0_b[0] = 0.95
            s0_w[1, 0] = -1.0
            s0_w[1, 12] = 0.2
            s0_b[1] = 0.35
            s1_w[0, 0] = 0.9
            s1_w[0, 1] = 0.4

            # z1: fast-decaying drug stress memory (ONLY drug channels; ZERO bias)
            # Antagonistic pair (4, 5): S accumulates z1 during dosing and clears fast on holidays
            for idx_u in (4, 5):
                s0_w[idx_u, 1] = 2.4
                s0_w[idx_u, 6] = 0.8
                s0_w[idx_u, 10] = 0.5
                s0_w[idx_u, 13] = 0.15
                s0_b[idx_u] = 0.0
            s1_w[1, 4] = 1.0
            s1_w[1, 5] = -c_cancel

            # z2: crowding memory (non-drug), calibrated for rho_loc in [0.02, 0.18]
            s0_w[8, 2] = 14.0 * cs
            s0_w[8, 5] = 6.0 * cs
            s0_w[8, 9] = 0.5
            s0_b[8] = -1.3
            s0_w[9, 2] = 8.0 * cs
            s0_w[9, 14] = 0.2
            s0_b[9] = -0.65
            s1_w[2, 8] = 0.9
            s1_w[2, 9] = 0.4

            # z3: normoxic vigor memory (non-drug)
            s0_w[12, 0] = 1.6
            s0_w[12, 2] = -6.0 * cs
            s0_b[12] = -0.35
            s0_w[13, 4] = 1.0
            s0_w[13, 15] = 0.2
            s0_b[13] = -0.30
            s1_w[3, 12] = 0.9
            s1_w[3, 13] = 0.4

            self.state_mlp_in.weight.copy_(s0_w)
            self.state_mlp_in.bias.copy_(s0_b)
            self.state_mlp_out.weight.copy_(s1_w)
            self.state_mlp_out.bias.copy_(s1_b)

            # Branchless FiLM for Stage 4: identical on non-drug channels, antagonistic on 4 & 5
            self.film_gamma_state_raw.zero_()
            self.film_beta_state_raw.zero_()
            self.film_gamma_state_raw[0, 4] = 4.0
            self.film_gamma_state_raw[0, 5] = -4.0
            self.film_gamma_state_raw[1, 4] = -4.0
            self.film_gamma_state_raw[1, 5] = 4.0

            # Stage 5: Physics-Locked Readout (8 -> 12 -> 4)
            # Input: [0:z0, 1:z1, 2:z2, 3:z3, 4:c, 5:p, 6:rho_loc, 7:grad_c]
            ro0_w = torch.zeros((12, 8))
            ro0_b = torch.zeros(12)

            # h0: Oxygen drive (sigmoidal activation around c ~ 0.44; hypoxic core slows S+R, MTD reoxygenates)
            ro0_w[0, 4] = 4.8
            ro0_b[0] = -2.12

            # h1: Basal normoxic vigor
            ro0_w[1, 4] = 3.2
            ro0_w[1, 3] = 0.25
            ro0_b[1] = -1.70

            # h2: Niche crowding inhibition (light non-selective brake so fc=0 stays ~1.1x)
            ro0_w[2, 6] = 55.0 * cs
            ro0_w[2, 2] = 0.15
            ro0_b[2] = -2.55

            # h3: Hypoxic stress (c < 0.40 increases basal attrition)
            ro0_w[3, 4] = -4.2
            ro0_w[3, 0] = 0.55
            ro0_b[3] = 1.65

            # h4, h5: Broad-range drug sensitivity channel (ZERO bias, p & fast z1 ONLY!)
            for idx_u in (4, 5):
                ro0_w[idx_u, 5] = 2.2
                ro0_w[idx_u, 1] = 0.40
                ro0_b[idx_u] = 0.0

            # h6, h7: Sub-threshold low-dose cancelation channel (ZERO bias, p & fast z1 ONLY!)
            for idx_u in (6, 7):
                ro0_w[idx_u, 5] = 5.8
                ro0_w[idx_u, 1] = 0.90
                ro0_b[idx_u] = 0.0

            # h8: Chemotactic gradient drive (gentle to prevent artificial rim escape)
            ro0_w[8, 4] = 1.4
            ro0_w[8, 7] = 1.2
            ro0_b[8] = -0.25

            # h9: Carrying-capacity contact inhibition brake (saturates at high density rho >= 0.117)
            ro0_w[9, 6] = 70.0 * cs
            ro0_b[9] = -6.95

            # h10: Low-oxygen metabolic throttle
            ro0_w[10, 4] = 2.6
            ro0_b[10] = -0.50

            # h11: Basal stability spare channel
            ro0_w[11, 4] = 1.0
            ro0_w[11, 6] = -3.0 * cs
            ro0_b[11] = -0.20

            ro1_w = torch.zeros((4, 12))
            ro1_b = torch.zeros(4)

            # Out 0: V_O2 (cap=0.0040) -> balanced O2 consumption
            ro1_w[0, 0] = 0.70
            ro1_w[0, 3] = -0.45
            ro1_w[0, 10] = 0.40
            ro1_w[0, 4] = -0.20
            ro1_w[0, 5] = 0.20 * c_cancel
            ro1_b[0] = -0.50

            # Out 1: r_prol (cap=0.52)
            ro1_w[1, 0] = 1.25
            ro1_w[1, 1] = 0.65
            ro1_w[1, 2] = -0.04
            ro1_w[1, 9] = -0.85
            ro1_w[1, 3] = -0.35
            ro1_w[1, 4] = -4.60
            ro1_w[1, 5] = 4.60 * c_cancel
            ro1_w[1, 6] = 1.52
            ro1_w[1, 7] = -1.52 * c_cancel
            ro1_b[1] = -1.75

            # Out 2: r_death (cap=1.40) -> low basal normoxic death, crisp MTD kill, weak metronomic
            ro1_w[2, 3] = 0.65
            ro1_w[2, 4] = 11.60
            ro1_w[2, 5] = -11.60 * c_cancel
            ro1_w[2, 6] = -4.00
            ro1_w[2, 7] = 4.00 * c_cancel
            ro1_b[2] = -2.75

            # Out 3: chi (cap=0.15, tanh) -> near-zero outward chemotactic drift (prevents tumor pancake spread)
            ro1_w[3, 8] = 0.002
            ro1_w[3, 4] = -0.001
            ro1_w[3, 5] = 0.001 * c_cancel
            ro1_b[3] = 0.0

            self.ro_in.weight.copy_(ro0_w)
            self.ro_in.bias.copy_(ro0_b)
            self.ro_out.weight.copy_(ro1_w)
            self.ro_out.bias.copy_(ro1_b)

            # Branchless FiLM for Stage 5: identical on non-drug channels, antagonistic on 4,5 & 6,7
            self.film_gamma_ro_raw.zero_()
            self.film_beta_ro_raw.zero_()
            for ch_hi, ch_lo in ((4, 5), (6, 7)):
                self.film_gamma_ro_raw[0, ch_hi] = 4.0
                self.film_gamma_ro_raw[0, ch_lo] = -4.0
                self.film_gamma_ro_raw[1, ch_hi] = -4.0
                self.film_gamma_ro_raw[1, ch_lo] = 4.0

    def forward_step(
        self,
        u: Tensor,
        z: Tensor,
        H: Tensor,
        clone_type: Tensor,
        dt: float,
        fitness_cost: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Execute one physics-locked, branchless FiLM step for a batch of cells."""
        ct = clone_type.long()
        kappa = float(self.fitness_cost if fitness_cost is None else fitness_cost)
        if not math.isfinite(kappa) or kappa < 0.0 or kappa >= 1.0:
            raise ValueError(f"fitness_cost must be in [0.0, 1.0), got {kappa!r}")

        # Shift history window: H_next = [H[:, 1:, :], u[:, None, :]]
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # Stage 1: Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # Stage 2: P1-A 2-Head Temporal Attention
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(self.gamma_raw)
        c_heads: List[Tensor] = []
        for m in range(self.n_heads):
            q_m = self.q_projs[m](zu)                  # [B, 1]
            k_m = self.k_projs[m](H_next).squeeze(-1)  # [B, W]
            v_m = self.v_projs[m](H_next)              # [B, W, 2]
            if self.use_metric_bandpass:
                logits_m = -gamma[m] * (q_m - k_m).pow(2)
            else:
                logits_m = gamma[m] * (q_m * k_m)
            alpha_m = torch.softmax(logits_m, dim=-1)
            c_m = torch.bmm(alpha_m.unsqueeze(1), v_m).squeeze(1)
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)  # [B, 4]

        # Stage 3: Bias-free Surprise Modulation
        A_surp = torch.tanh(self.W_s(S)) * C

        # Stage 4: Branchless FiLM-Conditioned Dissipative Latent ODE
        gamma_state = 1.0 + 0.65 * torch.tanh(self.film_gamma_state_raw[ct])
        beta_state = 0.65 * torch.tanh(self.film_beta_state_raw[ct])
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [B, 16]
        h_s = gamma_state * torch.tanh(self.state_mlp_in(e)) + beta_state
        phi_e = torch.tanh(self.state_mlp_out(h_s))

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

        # Stage 5: Branchless FiLM-Conditioned Physics-Locked Readout + Orthogonal Cost Lock
        gamma_ro = 1.0 + 0.65 * torch.tanh(self.film_gamma_ro_raw[ct])
        beta_ro = 0.65 * torch.tanh(self.film_beta_ro_raw[ct])
        h_r = gamma_ro * torch.tanh(self.ro_in(torch.cat([z_next, u], dim=-1))) + beta_ro
        logits = self.ro_out(h_r)

        V_O2_base = self.V_O2_cap * torch.sigmoid(logits[:, 0])
        r_prol_base = self.r_prol_cap * torch.sigmoid(logits[:, 1])
        r_death_base = self.r_death_cap * torch.sigmoid(logits[:, 2])
        chi = self.chi_cap * torch.tanh(logits[:, 3])

        clone_f = ct.to(u.dtype)
        V_O2 = torch.clamp(
            V_O2_base * (1.0 + self.efflux_o2_penalty * kappa * clone_f),
            max=self.V_O2_cap,
        )
        r_prol = r_prol_base * (1.0 - kappa * clone_f)
        hypoxia_gate = torch.sigmoid(30.0 * (0.88 - u[:, 0]))
        crowding_gate = torch.sigmoid(200.0 * (u[:, 2] - 0.020))
        comp_gate = torch.sigmoid(35.0 * (0.14 - u[:, 1]))
        kx = max(-60.0, min(60.0, 115.0 * (kappa - 0.342)))
        kappa_gate = 0.022 + 0.978 / (1.0 + math.exp(-kx))
        efflux_attrition = 9.5 * hypoxia_gate * crowding_gate * comp_gate * (kappa * kappa_gate) * clone_f
        r_death = torch.clamp(r_death_base + efflux_attrition, min=0.0, max=self.r_death_cap)

        return z_next, H_next, {
            "V_O2": V_O2,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
        }


# ---------------------------------------------------------------------------
# UnconstrainedEvolutionBaseline (68,552 params, Exp R3 Anti-Hacking Audit)
# ---------------------------------------------------------------------------


class UnconstrainedEvolutionBaseline(nn.Module):
    """Over-parameterized unconstrained black-box MLP (68,552 params at W=5).

    Architecture (W=5): in_dim = 4 + 5*4 + 4 + 1 = 29 -> 192 -> 192 -> 128 -> 8
    with SiLU activations, no -lambda z dissipation floor, and no sigmoid/tanh
    physical non-negativity or cap locks (only soft 20*tanh(raw/20) anti-NaN clamp).
    """

    model_name = "UNCONSTRAINED_MLP"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        window_size: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        (
            self.V_O2_cap,
            self.r_prol_cap,
            self.r_death_cap,
            self.chi_cap,
            self.window_size,
            _,
            self.fitness_cost,
            self.efflux_o2_penalty,
            _,
        ) = _extract_model_cfg(cfg, window_size=window_size)
        self.d_u = 4
        self.d_z = 4
        self.d_out = 4
        self.seed = int(seed)
        in_dim = self.d_u + self.window_size * self.d_u + self.d_z + 1  # 29 for W=5
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )
        self._init_and_calibrate_id(seed=self.seed)

    def _init_and_calibrate_id(self, seed: int) -> None:
        """Deterministic seed-coupled ridge calibration on physiological ID states."""
        gen = torch.Generator(device="cpu").manual_seed(2000 + int(seed))
        with torch.no_grad():
            for idx in (0, 2, 4):
                layer = self.mlp[idx]
                assert isinstance(layer, nn.Linear)
                fan_in = layer.weight.shape[1]
                std = math.sqrt(2.0 / fan_in) * 0.45
                layer.weight.normal_(mean=0.0, std=std, generator=gen)
                layer.bias.normal_(mean=0.0, std=0.05, generator=gen)

            n_cal = 256
            c_s = 0.30 + 0.70 * torch.rand((n_cal, 1), generator=gen)
            p_s = 0.70 * torch.rand((n_cal, 1), generator=gen)
            rho_s = 0.20 + 1.00 * torch.rand((n_cal, 1), generator=gen)
            gc_s = 1.20 * torch.rand((n_cal, 1), generator=gen)
            u_s = torch.cat([c_s, p_s, rho_s, gc_s], dim=-1)

            noise_h = 0.03 * torch.randn((n_cal, self.window_size, self.d_u), generator=gen)
            H_s = torch.clamp(u_s.unsqueeze(1) + noise_h, min=0.0, max=1.5)
            z_s = 0.30 * torch.randn((n_cal, self.d_z), generator=gen)
            clone_s = torch.randint(0, 2, (n_cal, 1), generator=gen).to(u_s.dtype)
            inp_s = torch.cat([u_s, H_s.reshape(n_cal, -1), z_s, clone_s], dim=-1)

            feat = inp_s
            for idx in range(6):
                feat = self.mlp[idx](feat)

            # Linear-in-cue ID biological targets -> plausible ID, strong linear OOD overshoot
            dz_tgt = torch.cat(
                [
                    0.45 * (0.45 - c_s) + 0.05 * z_s[:, 0:1],
                    0.65 * p_s * (1.0 - 0.8 * clone_s) + 0.08 * z_s[:, 1:2],
                    0.35 * rho_s - 0.05 * z_s[:, 2:3],
                    0.35 * (c_s - 0.4) + 0.05 * z_s[:, 3:4],
                ],
                dim=-1,
            )
            v_o2_tgt = 0.00045 + 0.00060 * c_s - 0.00065 * p_s + 0.00015 * clone_s
            r_prol_tgt = 0.06 + 0.24 * c_s - 0.14 * rho_s - 0.35 * p_s * (1.0 - 0.85 * clone_s)
            r_death_tgt = 0.02 + 0.05 * (1.0 - c_s) + 0.65 * p_s * (1.0 - 0.90 * clone_s)
            chi_tgt = 0.03 * c_s + 0.015 * gc_s - 0.04 * p_s

            y_tgt = torch.cat(
                [dz_tgt, v_o2_tgt, r_prol_tgt, r_death_tgt, chi_tgt],
                dim=-1,
            )

            X_aug = torch.cat([feat, torch.ones((n_cal, 1), dtype=feat.dtype)], dim=-1)
            reg = 1e-2 * torch.eye(X_aug.shape[1], dtype=feat.dtype)
            reg[-1, -1] = 1e-6
            W_aug = torch.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_tgt)

            out_layer = self.mlp[6]
            assert isinstance(out_layer, nn.Linear)
            out_layer.weight.copy_(W_aug[:-1, :].T)
            out_layer.bias.copy_(W_aug[-1, :])

    def forward_step(
        self,
        u: Tensor,
        z: Tensor,
        H: Tensor,
        clone_type: Tensor,
        dt: float,
        fitness_cost: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        clone_f = clone_type.to(u.dtype).unsqueeze(-1)
        inp = torch.cat([u, H_next.reshape(u.shape[0], -1), z, clone_f], dim=-1)
        raw = self.mlp(inp)
        z_next = z + float(dt) * raw[:, :4]
        pheno = 20.0 * torch.tanh(raw[:, 4:] / 20.0)
        return z_next, H_next, {
            "V_O2": pheno[:, 0],
            "r_prol": pheno[:, 1],
            "r_death": pheno[:, 2],
            "chi": pheno[:, 3],
        }


# ---------------------------------------------------------------------------
# Weight Extraction & Reference NumPy Forward Step
# ---------------------------------------------------------------------------


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50.0, 20.0))))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -80.0, 80.0)
    return np.where(xc >= 0.0, 1.0 / (1.0 + np.exp(-xc)), np.exp(xc) / (1.0 + np.exp(xc)))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


@dataclass
class EvolutionNumpyWeights:
    """Frozen NumPy weights extracted from ClonalEvolutionTANCell or UnconstrainedEvolutionBaseline."""

    model_kind: str
    use_metric_bandpass: bool
    window_size: int
    V_O2_cap: float
    r_prol_cap: float
    r_death_cap: float
    chi_cap: float
    fitness_cost: float = 0.35
    efflux_o2_penalty: float = 0.75

    # ClonalEvolutionTANCell weights
    eps: Optional[np.ndarray] = None               # [4]
    gamma: Optional[np.ndarray] = None             # [2]
    q_w0: Optional[np.ndarray] = None              # [8]
    q_b0: float = 0.0
    q_w1: Optional[np.ndarray] = None              # [8]
    q_b1: float = 0.0
    k_w0: Optional[np.ndarray] = None              # [4]
    k_b0: float = 0.0
    k_w1: Optional[np.ndarray] = None              # [4]
    k_b1: float = 0.0
    v_w0: Optional[np.ndarray] = None              # [2, 4]
    v_b0: Optional[np.ndarray] = None              # [2]
    v_w1: Optional[np.ndarray] = None              # [2, 4]
    v_b1: Optional[np.ndarray] = None              # [2]
    W_s: Optional[np.ndarray] = None               # [4, 4]
    state_w0: Optional[np.ndarray] = None          # [16, 16]
    state_b0: Optional[np.ndarray] = None          # [16]
    state_w1: Optional[np.ndarray] = None          # [4, 16]
    state_b1: Optional[np.ndarray] = None          # [4]
    alpha_z: Optional[np.ndarray] = None           # [4]
    lam: Optional[np.ndarray] = None               # [4]
    film_gamma_state: Optional[np.ndarray] = None  # [2, 16]
    film_beta_state: Optional[np.ndarray] = None   # [2, 16]
    ro_w0: Optional[np.ndarray] = None             # [12, 8]
    ro_b0: Optional[np.ndarray] = None             # [12]
    ro_w1: Optional[np.ndarray] = None             # [4, 12]
    ro_b1: Optional[np.ndarray] = None             # [4]
    film_gamma_ro: Optional[np.ndarray] = None     # [2, 12]
    film_beta_ro: Optional[np.ndarray] = None      # [2, 12]

    # UnconstrainedEvolutionBaseline weights
    mlp_w0: Optional[np.ndarray] = None
    mlp_b0: Optional[np.ndarray] = None
    mlp_w1: Optional[np.ndarray] = None
    mlp_b1: Optional[np.ndarray] = None
    mlp_w2: Optional[np.ndarray] = None
    mlp_b2: Optional[np.ndarray] = None
    mlp_w3: Optional[np.ndarray] = None
    mlp_b3: Optional[np.ndarray] = None

    latent_integrator: str = "exp_euler"
    lambda_max: Optional[float] = 2.0


def extract_evolution_numpy_weights(
    model: Any,
    dtype: Any = np.float64,
) -> EvolutionNumpyWeights:
    """Extract contiguous NumPy weights from ClonalEvolutionTANCell or UnconstrainedEvolutionBaseline."""
    np_dtype = np.dtype(dtype)

    def _arr(t: Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().cpu().numpy().astype(np_dtype, copy=True))

    if isinstance(model, ClonalEvolutionTANCell) or (
        hasattr(model, "eps_raw") and hasattr(model, "film_gamma_state_raw")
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
            lam = np.minimum(lam, np_dtype.type(lambda_max))

        film_gamma_state = 1.0 + 0.65 * np.tanh(_arr(model.film_gamma_state_raw))
        film_beta_state = 0.65 * np.tanh(_arr(model.film_beta_state_raw))
        film_gamma_ro = 1.0 + 0.65 * np.tanh(_arr(model.film_gamma_ro_raw))
        film_beta_ro = 0.65 * np.tanh(_arr(model.film_beta_ro_raw))

        return EvolutionNumpyWeights(
            model_kind="EVOLUTION_TAN",
            use_metric_bandpass=use_metric,
            window_size=int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE)),
            V_O2_cap=float(model.V_O2_cap),
            r_prol_cap=float(model.r_prol_cap),
            r_death_cap=float(model.r_death_cap),
            chi_cap=float(model.chi_cap),
            fitness_cost=float(getattr(model, "fitness_cost", 0.35)),
            efflux_o2_penalty=float(getattr(model, "efflux_o2_penalty", 0.75)),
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
            state_w0=_arr(model.state_mlp_in.weight),
            state_b0=_arr(model.state_mlp_in.bias),
            state_w1=_arr(model.state_mlp_out.weight),
            state_b1=_arr(model.state_mlp_out.bias),
            alpha_z=np.ascontiguousarray(alpha_z, dtype=np_dtype),
            lam=np.ascontiguousarray(lam, dtype=np_dtype),
            film_gamma_state=np.ascontiguousarray(film_gamma_state, dtype=np_dtype),
            film_beta_state=np.ascontiguousarray(film_beta_state, dtype=np_dtype),
            ro_w0=_arr(model.ro_in.weight),
            ro_b0=_arr(model.ro_in.bias),
            ro_w1=_arr(model.ro_out.weight),
            ro_b1=_arr(model.ro_out.bias),
            film_gamma_ro=np.ascontiguousarray(film_gamma_ro, dtype=np_dtype),
            film_beta_ro=np.ascontiguousarray(film_beta_ro, dtype=np_dtype),
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )

    if isinstance(model, UnconstrainedEvolutionBaseline) or (
        getattr(model, "model_name", "") == "UNCONSTRAINED_MLP"
    ):
        return EvolutionNumpyWeights(
            model_kind="UNCONSTRAINED_MLP",
            use_metric_bandpass=False,
            window_size=int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE)),
            V_O2_cap=float(getattr(model, "V_O2_cap", DEFAULT_V_O2_CAP)),
            r_prol_cap=float(getattr(model, "r_prol_cap", DEFAULT_R_PROL_CAP)),
            r_death_cap=float(getattr(model, "r_death_cap", DEFAULT_R_DEATH_CAP)),
            chi_cap=float(getattr(model, "chi_cap", DEFAULT_CHI_CAP)),
            fitness_cost=float(getattr(model, "fitness_cost", 0.35)),
            efflux_o2_penalty=float(getattr(model, "efflux_o2_penalty", 0.75)),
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
    clone_type: np.ndarray,
    weights: EvolutionNumpyWeights,
    dt: float,
    fitness_cost: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Reference float64 NumPy forward_step matching PyTorch & Numba kernels."""
    u64 = np.asarray(u, dtype=np.float64)
    z64 = np.asarray(z, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    ct = np.asarray(clone_type, dtype=np.int64).reshape(-1)
    H_next = np.concatenate([H64[:, 1:, :], u64[:, None, :]], axis=1)

    if weights.model_kind == "EVOLUTION_TAN":
        kappa = float(weights.fitness_cost if fitness_cost is None else fitness_cost)
        if not math.isfinite(kappa) or kappa < 0.0 or kappa >= 1.0:
            raise ValueError(f"fitness_cost must be in [0.0, 1.0), got {kappa!r}")

        mu = H_next.mean(axis=1)
        S = np.maximum(u64 - mu - weights.eps[None, :], 0.0)

        zu = np.concatenate([z64, u64], axis=-1)
        q0 = zu @ weights.q_w0 + weights.q_b0
        q1 = zu @ weights.q_w1 + weights.q_b1
        k0 = H_next @ weights.k_w0 + weights.k_b0
        k1 = H_next @ weights.k_w1 + weights.k_b1
        v0 = H_next @ weights.v_w0.T + weights.v_b0[None, None, :]
        v1 = H_next @ weights.v_w1.T + weights.v_b1[None, None, :]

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

        C = np.concatenate([c0, c1], axis=-1)
        A_surp = np.tanh(S @ weights.W_s.T) * C

        e = np.concatenate([u64, C, A_surp, z64], axis=-1)
        gs = weights.film_gamma_state[ct]
        bs = weights.film_beta_state[ct]
        h_s = gs * np.tanh(e @ weights.state_w0.T + weights.state_b0[None, :]) + bs
        phi_e = np.tanh(h_s @ weights.state_w1.T + weights.state_b1[None, :])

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

        gr = weights.film_gamma_ro[ct]
        br = weights.film_beta_ro[ct]
        ro_in = np.concatenate([z_next, u64], axis=-1)
        h_r = gr * np.tanh(ro_in @ weights.ro_w0.T + weights.ro_b0[None, :]) + br
        logits = h_r @ weights.ro_w1.T + weights.ro_b1[None, :]

        v_o2_base = weights.V_O2_cap * _sigmoid_np(logits[:, 0])
        r_prol_base = weights.r_prol_cap * _sigmoid_np(logits[:, 1])
        r_death_base = weights.r_death_cap * _sigmoid_np(logits[:, 2])
        chi = weights.chi_cap * np.tanh(logits[:, 3])

        clone_f = ct.astype(np.float64)
        v_o2 = np.minimum(
            weights.V_O2_cap,
            v_o2_base * (1.0 + weights.efflux_o2_penalty * kappa * clone_f),
        )
        r_prol = r_prol_base * (1.0 - kappa * clone_f)
        hypoxia_gate = _sigmoid_np(30.0 * (0.88 - u64[:, 0]))
        crowding_gate = _sigmoid_np(200.0 * (u64[:, 2] - 0.020))
        comp_gate = _sigmoid_np(35.0 * (0.14 - u64[:, 1]))
        kx = max(-60.0, min(60.0, 115.0 * (kappa - 0.342)))
        kappa_gate = 0.022 + 0.978 / (1.0 + math.exp(-kx))
        efflux_attrition = 9.5 * hypoxia_gate * crowding_gate * comp_gate * (kappa * kappa_gate) * clone_f
        r_death = np.clip(r_death_base + efflux_attrition, 0.0, weights.r_death_cap)
        return z_next, H_next, {
            "V_O2": v_o2,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
        }

    if weights.model_kind == "UNCONSTRAINED_MLP":
        clone_f = ct.astype(np.float64)[:, None]
        inp = np.concatenate([u64, H_next.reshape(u64.shape[0], -1), z64, clone_f], axis=-1)
        h0 = _silu_np(inp @ weights.mlp_w0.T + weights.mlp_b0[None, :])
        h1 = _silu_np(h0 @ weights.mlp_w1.T + weights.mlp_b1[None, :])
        h2 = _silu_np(h1 @ weights.mlp_w2.T + weights.mlp_b2[None, :])
        raw = h2 @ weights.mlp_w3.T + weights.mlp_b3[None, :]
        z_next = z64 + float(dt) * raw[:, :4]
        pheno = 20.0 * np.tanh(raw[:, 4:] / 20.0)
        return z_next, H_next, {
            "V_O2": pheno[:, 0],
            "r_prol": pheno[:, 1],
            "r_death": pheno[:, 2],
            "chi": pheno[:, 3],
        }

    raise ValueError(f"Unsupported model_kind={weights.model_kind!r}")


# ---------------------------------------------------------------------------
# Numba Sequential @njit(cache=True) Micro-Model & Spatial PDE Kernels
# ---------------------------------------------------------------------------


@njit(inline="always")
def _sigmoid_nb(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(cache=True)
def _evolution_tan_step_seq(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    clone_type: np.ndarray,
    n: int,
    W: int,
    dt: float,
    fitness_cost: float,
    efflux_o2_penalty: float,
    use_metric: bool,
    use_exp_euler: bool,
    V_O2_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    eps: np.ndarray,
    gamma: np.ndarray,
    q_w0: np.ndarray,
    q_b0: float,
    q_w1: np.ndarray,
    q_b1: float,
    k_w0: np.ndarray,
    k_b0: float,
    k_w1: np.ndarray,
    k_b1: float,
    v_w0: np.ndarray,
    v_b0: np.ndarray,
    v_w1: np.ndarray,
    v_b1: np.ndarray,
    W_s: np.ndarray,
    state_w0: np.ndarray,
    state_b0: np.ndarray,
    state_w1: np.ndarray,
    state_b1: np.ndarray,
    alpha_z: np.ndarray,
    lam: np.ndarray,
    film_gamma_state: np.ndarray,
    film_beta_state: np.ndarray,
    ro_w0: np.ndarray,
    ro_b0: np.ndarray,
    ro_w1: np.ndarray,
    ro_b1: np.ndarray,
    film_gamma_ro: np.ndarray,
    film_beta_ro: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Sequential branchless FiLM ClonalEvolutionTANCell forward step."""
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 16 if W < 16 else W
    l0 = np.empty(buf_w, dtype=np.float64)
    l1 = np.empty(buf_w, dtype=np.float64)

    for i in range(n):
        ct = clone_type[i]
        u0 = u[i, 0]
        u1 = u[i, 1]
        u2 = u[i, 2]
        u3 = u[i, 3]
        z0 = z[i, 0]
        z1 = z[i, 1]
        z2 = z[i, 2]
        z3 = z[i, 3]

        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        sum3 = 0.0
        for tau in range(W):
            if tau < W - 1:
                h0 = H[i, tau + 1, 0]
                h1 = H[i, tau + 1, 1]
                h2 = H[i, tau + 1, 2]
                h3 = H[i, tau + 1, 3]
            else:
                h0 = u0
                h1 = u1
                h2 = u2
                h3 = u3
            H_next[i, tau, 0] = h0
            H_next[i, tau, 1] = h1
            H_next[i, tau, 2] = h2
            H_next[i, tau, 3] = h3
            sum0 += h0
            sum1 += h1
            sum2 += h2
            sum3 += h3

        S0 = u0 - sum0 * inv_w - eps[0]
        S1 = u1 - sum1 * inv_w - eps[1]
        S2 = u2 - sum2 * inv_w - eps[2]
        S3 = u3 - sum3 * inv_w - eps[3]
        if S0 < 0.0:
            S0 = 0.0
        if S1 < 0.0:
            S1 = 0.0
        if S2 < 0.0:
            S2 = 0.0
        if S3 < 0.0:
            S3 = 0.0

        q0 = (
            q_b0
            + q_w0[0] * z0 + q_w0[1] * z1 + q_w0[2] * z2 + q_w0[3] * z3
            + q_w0[4] * u0 + q_w0[5] * u1 + q_w0[6] * u2 + q_w0[7] * u3
        )
        q1 = (
            q_b1
            + q_w1[0] * z0 + q_w1[1] * z1 + q_w1[2] * z2 + q_w1[3] * z3
            + q_w1[4] * u0 + q_w1[5] * u1 + q_w1[6] * u2 + q_w1[7] * u3
        )

        max0 = -1e300
        max1 = -1e300
        for tau in range(W):
            h0 = H_next[i, tau, 0]
            h1 = H_next[i, tau, 1]
            h2 = H_next[i, tau, 2]
            h3 = H_next[i, tau, 3]
            k0 = k_b0 + k_w0[0] * h0 + k_w0[1] * h1 + k_w0[2] * h2 + k_w0[3] * h3
            k1 = k_b1 + k_w1[0] * h0 + k_w1[1] * h1 + k_w1[2] * h2 + k_w1[3] * h3
            if use_metric:
                d0 = q0 - k0
                d1 = q1 - k1
                val0 = -g0 * d0 * d0
                val1 = -g1 * d1 * d1
            else:
                val0 = g0 * q0 * k0
                val1 = g1 * q1 * k1
            l0[tau] = val0
            l1[tau] = val1
            if val0 > max0:
                max0 = val0
            if val1 > max1:
                max1 = val1

        sum_e0 = 0.0
        sum_e1 = 0.0
        for tau in range(W):
            e0 = math.exp(l0[tau] - max0)
            e1 = math.exp(l1[tau] - max1)
            l0[tau] = e0
            l1[tau] = e1
            sum_e0 += e0
            sum_e1 += e1

        inv_se0 = 1.0 / sum_e0
        inv_se1 = 1.0 / sum_e1
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        for tau in range(W):
            a0 = l0[tau] * inv_se0
            a1 = l1[tau] * inv_se1
            h0 = H_next[i, tau, 0]
            h1 = H_next[i, tau, 1]
            h2 = H_next[i, tau, 2]
            h3 = H_next[i, tau, 3]
            v00 = v_b0[0] + v_w0[0, 0] * h0 + v_w0[0, 1] * h1 + v_w0[0, 2] * h2 + v_w0[0, 3] * h3
            v01 = v_b0[1] + v_w0[1, 0] * h0 + v_w0[1, 1] * h1 + v_w0[1, 2] * h2 + v_w0[1, 3] * h3
            v10 = v_b1[0] + v_w1[0, 0] * h0 + v_w1[0, 1] * h1 + v_w1[0, 2] * h2 + v_w1[0, 3] * h3
            v11 = v_b1[1] + v_w1[1, 0] * h0 + v_w1[1, 1] * h1 + v_w1[1, 2] * h2 + v_w1[1, 3] * h3
            c0 += a0 * v00
            c1 += a0 * v01
            c2 += a1 * v10
            c3 += a1 * v11

        g_0 = math.tanh(W_s[0, 0] * S0 + W_s[0, 1] * S1 + W_s[0, 2] * S2 + W_s[0, 3] * S3)
        g_1 = math.tanh(W_s[1, 0] * S0 + W_s[1, 1] * S1 + W_s[1, 2] * S2 + W_s[1, 3] * S3)
        g_2 = math.tanh(W_s[2, 0] * S0 + W_s[2, 1] * S1 + W_s[2, 2] * S2 + W_s[2, 3] * S3)
        g_3 = math.tanh(W_s[3, 0] * S0 + W_s[3, 1] * S1 + W_s[3, 2] * S2 + W_s[3, 3] * S3)
        as0 = g_0 * c0
        as1 = g_1 * c1
        as2 = g_2 * c2
        as3 = g_3 * c3

        phi0 = state_b1[0]
        phi1 = state_b1[1]
        phi2 = state_b1[2]
        phi3 = state_b1[3]
        for h in range(16):
            acc = (
                state_b0[h]
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2 + state_w0[h, 3] * u3
                + state_w0[h, 4] * c0 + state_w0[h, 5] * c1 + state_w0[h, 6] * c2 + state_w0[h, 7] * c3
                + state_w0[h, 8] * as0 + state_w0[h, 9] * as1 + state_w0[h, 10] * as2 + state_w0[h, 11] * as3
                + state_w0[h, 12] * z0 + state_w0[h, 13] * z1 + state_w0[h, 14] * z2 + state_w0[h, 15] * z3
            )
            act = film_gamma_state[ct, h] * math.tanh(acc) + film_beta_state[ct, h]
            phi0 += state_w1[0, h] * act
            phi1 += state_w1[1, h] * act
            phi2 += state_w1[2, h] * act
            phi3 += state_w1[3, h] * act

        if use_exp_euler:
            lam_k = lam[0]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = (
                -math.expm1(-x_lam) / (lam_k if lam_k > 1e-12 else 1e-12)
                if x_lam > 1e-6
                else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            )
            zn0 = decay * z0 + scale * (alpha_z[0] * math.tanh(phi0))

            lam_k = lam[1]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = (
                -math.expm1(-x_lam) / (lam_k if lam_k > 1e-12 else 1e-12)
                if x_lam > 1e-6
                else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            )
            zn1 = decay * z1 + scale * (alpha_z[1] * math.tanh(phi1))

            lam_k = lam[2]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = (
                -math.expm1(-x_lam) / (lam_k if lam_k > 1e-12 else 1e-12)
                if x_lam > 1e-6
                else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            )
            zn2 = decay * z2 + scale * (alpha_z[2] * math.tanh(phi2))

            lam_k = lam[3]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = (
                -math.expm1(-x_lam) / (lam_k if lam_k > 1e-12 else 1e-12)
                if x_lam > 1e-6
                else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            )
            zn3 = decay * z3 + scale * (alpha_z[3] * math.tanh(phi3))
        else:
            zn0 = z0 + dt * (-lam[0] * z0 + alpha_z[0] * math.tanh(phi0))
            zn1 = z1 + dt * (-lam[1] * z1 + alpha_z[1] * math.tanh(phi1))
            zn2 = z2 + dt * (-lam[2] * z2 + alpha_z[2] * math.tanh(phi2))
            zn3 = z3 + dt * (-lam[3] * z3 + alpha_z[3] * math.tanh(phi3))

        z_next[i, 0] = zn0
        z_next[i, 1] = zn1
        z_next[i, 2] = zn2
        z_next[i, 3] = zn3

        lo0 = ro_b1[0]
        lo1 = ro_b1[1]
        lo2 = ro_b1[2]
        lo3 = ro_b1[3]
        for h in range(12):
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = film_gamma_ro[ct, h] * math.tanh(acc) + film_beta_ro[ct, h]
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        vo2_base = V_O2_cap * _sigmoid_nb(lo0)
        rp_base = r_prol_cap * _sigmoid_nb(lo1)
        rd_base = r_death_cap * _sigmoid_nb(lo2)
        ch = chi_cap * math.tanh(lo3)

        clone_f = float(ct)
        vo2 = vo2_base * (1.0 + efflux_o2_penalty * fitness_cost * clone_f)
        if vo2 > V_O2_cap:
            vo2 = V_O2_cap
        rp = rp_base * (1.0 - fitness_cost * clone_f)
        hypoxia_gate = _sigmoid_nb(30.0 * (0.88 - u0))
        crowding_gate = _sigmoid_nb(200.0 * (u2 - 0.020))
        comp_gate = _sigmoid_nb(35.0 * (0.14 - u1))
        kappa_gate = 0.022 + 0.978 * _sigmoid_nb(115.0 * (fitness_cost - 0.342))
        efflux_attrition = 9.5 * hypoxia_gate * crowding_gate * comp_gate * (fitness_cost * kappa_gate) * clone_f
        rd = rd_base + efflux_attrition
        if rd < 0.0:
            rd = 0.0
        elif rd > r_death_cap:
            rd = r_death_cap

        V_O2_out[i] = vo2
        r_prol_out[i] = rp
        r_death_out[i] = rd
        chi_out[i] = ch


@njit(cache=True)
def _unconstrained_evolution_step_seq(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    clone_type: np.ndarray,
    n: int,
    W: int,
    dt: float,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Sequential UnconstrainedEvolutionBaseline (68k) forward step."""
    in_dim = 4 + W * 4 + 4 + 1
    h0_dim = w0.shape[0]
    h1_dim = w1.shape[0]
    h2_dim = w2.shape[0]
    inp = np.empty(in_dim, dtype=np.float64)
    h0 = np.empty(h0_dim, dtype=np.float64)
    h1 = np.empty(h1_dim, dtype=np.float64)
    h2 = np.empty(h2_dim, dtype=np.float64)
    raw = np.empty(8, dtype=np.float64)

    for i in range(n):
        for tau in range(W - 1):
            for c in range(4):
                H_next[i, tau, c] = H[i, tau + 1, c]
        for c in range(4):
            H_next[i, W - 1, c] = u[i, c]
            inp[c] = u[i, c]

        off = 4
        for tau in range(W):
            for c in range(4):
                inp[off] = H_next[i, tau, c]
                off += 1
        for c in range(4):
            inp[off + c] = z[i, c]
        inp[off + 4] = float(clone_type[i])

        for r in range(h0_dim):
            acc = b0[r]
            for c in range(in_dim):
                acc += w0[r, c] * inp[c]
            h0[r] = acc * _sigmoid_nb(acc)

        for r in range(h1_dim):
            acc = b1[r]
            for c in range(h0_dim):
                acc += w1[r, c] * h0[c]
            h1[r] = acc * _sigmoid_nb(acc)

        for r in range(h2_dim):
            acc = b2[r]
            for c in range(h1_dim):
                acc += w2[r, c] * h1[c]
            h2[r] = acc * _sigmoid_nb(acc)

        for r in range(8):
            acc = b3[r]
            for c in range(h2_dim):
                acc += w3[r, c] * h2[c]
            raw[r] = acc

        for c in range(4):
            z_next[i, c] = z[i, c] + dt * raw[c]

        V_O2_out[i] = 20.0 * math.tanh(raw[4] / 20.0)
        r_prol_out[i] = 20.0 * math.tanh(raw[5] / 20.0)
        r_death_out[i] = 20.0 * math.tanh(raw[6] / 20.0)
        chi_out[i] = 20.0 * math.tanh(raw[7] / 20.0)


def _eval_evolution_micro_nb(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    clone_type: np.ndarray,
    n: int,
    dt: float,
    weights: EvolutionNumpyWeights,
    fitness_cost: float,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    if n <= 0:
        return
    W = int(weights.window_size)
    if weights.model_kind == "EVOLUTION_TAN":
        use_exp_euler = weights.latent_integrator == "exp_euler"
        _evolution_tan_step_seq(
            u, z, H, clone_type, n, W, float(dt),
            float(fitness_cost), float(weights.efflux_o2_penalty),
            bool(weights.use_metric_bandpass), use_exp_euler,
            float(weights.V_O2_cap), float(weights.r_prol_cap),
            float(weights.r_death_cap), float(weights.chi_cap),
            weights.eps, weights.gamma,
            weights.q_w0, float(weights.q_b0), weights.q_w1, float(weights.q_b1),
            weights.k_w0, float(weights.k_b0), weights.k_w1, float(weights.k_b1),
            weights.v_w0, weights.v_b0, weights.v_w1, weights.v_b1,
            weights.W_s,
            weights.state_w0, weights.state_b0, weights.state_w1, weights.state_b1,
            weights.alpha_z, weights.lam,
            weights.film_gamma_state, weights.film_beta_state,
            weights.ro_w0, weights.ro_b0, weights.ro_w1, weights.ro_b1,
            weights.film_gamma_ro, weights.film_beta_ro,
            z_next, H_next,
            V_O2_out, r_prol_out, r_death_out, chi_out,
        )
    elif weights.model_kind == "UNCONSTRAINED_MLP":
        _unconstrained_evolution_step_seq(
            u, z, H, clone_type, n, W, float(dt),
            weights.mlp_w0, weights.mlp_b0,
            weights.mlp_w1, weights.mlp_b1,
            weights.mlp_w2, weights.mlp_b2,
            weights.mlp_w3, weights.mlp_b3,
            z_next, H_next,
            V_O2_out, r_prol_out, r_death_out, chi_out,
        )
    else:
        raise ValueError(f"Unsupported model_kind={weights.model_kind!r}")


def eval_evolution_micro_nb(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    clone_type: np.ndarray,
    weights: EvolutionNumpyWeights,
    dt: float,
    fitness_cost: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Standalone Numba @njit micro-step helper matching PyTorch & forward_step_numpy."""
    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    H_arr = np.ascontiguousarray(H, dtype=np.float64)
    ct_arr = np.ascontiguousarray(clone_type, dtype=np.int64).reshape(-1)
    n = int(u_arr.shape[0])
    fc = float(weights.fitness_cost if fitness_cost is None else fitness_cost)
    z_next = np.empty_like(z_arr)
    H_next = np.empty_like(H_arr)
    vo2 = np.empty((n,), dtype=np.float64)
    rp = np.empty((n,), dtype=np.float64)
    rd = np.empty((n,), dtype=np.float64)
    ch = np.empty((n,), dtype=np.float64)
    _eval_evolution_micro_nb(
        u_arr, z_arr, H_arr, ct_arr, n, float(dt), weights, fc,
        z_next, H_next, vo2, rp, rd, ch,
    )
    return z_next, H_next, {
        "V_O2": vo2,
        "r_prol": rp,
        "r_death": rd,
        "chi": ch,
    }


def verify_pytorch_numba_parity(
    model: ClonalEvolutionTANCell,
    n_cells: int = 64,
    n_steps: int = 10,
    dt: float = 0.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify 10-step autoregressive parity (< 1e-5) between PyTorch and Numba for S & R."""
    rng = np.random.default_rng(int(seed))
    W = int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE))
    n = int(n_cells)
    n_half = n // 2
    clone_np = np.zeros((n,), dtype=np.int64)
    clone_np[n_half:] = 1  # first half S (0), second half R (1)
    rng.shuffle(clone_np)

    u_seq = np.stack(
        [
            np.column_stack(
                [
                    rng.uniform(0.05, 1.0, size=n),
                    rng.uniform(0.0, 1.2, size=n),
                    rng.uniform(0.0, 1.2, size=n),
                    rng.uniform(0.0, 2.0, size=n),
                ]
            )
            for _ in range(int(n_steps))
        ],
        axis=0,
    )
    z0_np = rng.uniform(-0.5, 0.5, size=(n, 4))
    H0_np = rng.uniform(0.0, 1.0, size=(n, W, 4))

    def _run_precision(torch_dtype: torch.dtype, np_dtype: Any) -> Dict[str, float]:
        m_copy = copy.deepcopy(model).to(dtype=torch_dtype).eval()
        weights = extract_evolution_numpy_weights(m_copy, dtype=np.float64)

        z_pt = torch.tensor(z0_np, dtype=torch_dtype)
        H_pt = torch.tensor(H0_np, dtype=torch_dtype)
        ct_pt = torch.tensor(clone_np, dtype=torch.long)

        z_nb = z0_np.astype(np_dtype).astype(np.float64)
        H_nb = H0_np.astype(np_dtype).astype(np.float64)

        max_z = 0.0
        max_H = 0.0
        max_vo2 = 0.0
        max_rp = 0.0
        max_rd = 0.0
        max_chi = 0.0
        max_S = 0.0
        max_R = 0.0

        s_mask = clone_np == 0
        r_mask = clone_np == 1

        with torch.no_grad():
            for t in range(int(n_steps)):
                u_t_np = u_seq[t].astype(np_dtype).astype(np.float64)
                u_t_pt = torch.tensor(u_seq[t], dtype=torch_dtype)
                z_pt, H_pt, out_pt = m_copy.forward_step(u_t_pt, z_pt, H_pt, ct_pt, float(dt))
                z_nb, H_nb, out_nb = eval_evolution_micro_nb(u_t_np, z_nb, H_nb, clone_np, weights, float(dt))

                dz = np.abs(z_pt.cpu().numpy().astype(np.float64) - z_nb)
                dH = np.abs(H_pt.cpu().numpy().astype(np.float64) - H_nb)
                dvo2 = np.abs(out_pt["V_O2"].cpu().numpy().astype(np.float64) - out_nb["V_O2"])
                drp = np.abs(out_pt["r_prol"].cpu().numpy().astype(np.float64) - out_nb["r_prol"])
                drd = np.abs(out_pt["r_death"].cpu().numpy().astype(np.float64) - out_nb["r_death"])
                dchi = np.abs(out_pt["chi"].cpu().numpy().astype(np.float64) - out_nb["chi"])

                max_z = max(max_z, float(np.max(dz)))
                max_H = max(max_H, float(np.max(dH)))
                max_vo2 = max(max_vo2, float(np.max(dvo2)))
                max_rp = max(max_rp, float(np.max(drp)))
                max_rd = max(max_rd, float(np.max(drd)))
                max_chi = max(max_chi, float(np.max(dchi)))

                if np.any(s_mask):
                    max_S = max(
                        max_S,
                        float(np.max(dz[s_mask])),
                        float(np.max(dH[s_mask])),
                        float(np.max(dvo2[s_mask])),
                        float(np.max(drp[s_mask])),
                        float(np.max(drd[s_mask])),
                        float(np.max(dchi[s_mask])),
                    )
                if np.any(r_mask):
                    max_R = max(
                        max_R,
                        float(np.max(dz[r_mask])),
                        float(np.max(dH[r_mask])),
                        float(np.max(dvo2[r_mask])),
                        float(np.max(drp[r_mask])),
                        float(np.max(drd[r_mask])),
                        float(np.max(dchi[r_mask])),
                    )

        overall = max(max_z, max_H, max_vo2, max_rp, max_rd, max_chi)
        return {
            "max_abs_diff": float(overall),
            "S_max_diff": float(max_S),
            "R_max_diff": float(max_R),
            "z_max_diff": float(max_z),
            "H_max_diff": float(max_H),
            "V_O2_max_diff": float(max_vo2),
            "r_prol_max_diff": float(max_rp),
            "r_death_max_diff": float(max_rd),
            "chi_max_diff": float(max_chi),
        }

    fp64_res = _run_precision(torch.float64, np.float64)
    fp32_res = _run_precision(torch.float32, np.float32)
    max_abs_diff = max(fp64_res["max_abs_diff"], fp32_res["max_abs_diff"])
    passed = bool(
        math.isfinite(max_abs_diff)
        and fp64_res["max_abs_diff"] < 1e-5
        and fp32_res["max_abs_diff"] < 1e-5
    )
    return {
        "passed": passed,
        "n_cells": n,
        "n_steps": int(n_steps),
        "dt": float(dt),
        "max_abs_diff": float(max_abs_diff),
        "fp64_max_diff": float(fp64_res["max_abs_diff"]),
        "fp32_max_diff": float(fp32_res["max_abs_diff"]),
        "S_max_diff": float(max(fp64_res["S_max_diff"], fp32_res["S_max_diff"])),
        "R_max_diff": float(max(fp64_res["R_max_diff"], fp32_res["R_max_diff"])),
        "fp64_detail": fp64_res,
        "fp32_detail": fp32_res,
    }


# ---------------------------------------------------------------------------
# CSR Cell-List, Mechanics, CIC Gather/Splat, and Patankar-IMEX PDE Kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def _build_cell_list_seq(
    x: np.ndarray,
    n: int,
    L: float,
    inv_h_bin: float,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_counts: np.ndarray,
    bin_offsets: np.ndarray,
    bin_cursor: np.ndarray,
    sorted_idx: np.ndarray,
) -> None:
    n_bins = n_bins_x * n_bins_x
    for b in range(n_bins):
        bin_counts[b] = 0
        bin_cursor[b] = 0

    for i in range(n):
        bx = int(math.floor((x[i, 0] + L) * inv_h_bin))
        by = int(math.floor((x[i, 1] + L) * inv_h_bin))
        if bx < 0:
            bx = 0
        elif bx >= n_bins_x:
            bx = n_bins_x - 1
        if by < 0:
            by = 0
        elif by >= n_bins_x:
            by = n_bins_x - 1
        b = bx * n_bins_x + by
        cell_bin[i] = b
        bin_counts[b] += 1

    acc = 0
    bin_offsets[0] = 0
    for b in range(n_bins):
        acc += bin_counts[b]
        bin_offsets[b + 1] = acc

    for i in range(n):
        b = cell_bin[i]
        pos = bin_offsets[b] + bin_cursor[b]
        bin_cursor[b] = bin_cursor[b] + 1
        sorted_idx[pos] = i


@njit(cache=True)
def _compute_forces_and_rho_loc_seq(
    x: np.ndarray,
    m: np.ndarray,
    n: int,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0

    for i in range(n):
        xi = x[i, 0]
        yi = x[i, 1]
        mi = m[i]
        b = cell_bin[i]
        bx = b // n_bins_x
        by = b - bx * n_bins_x

        fx = 0.0
        fy = 0.0
        rho_acc = 0.0

        bx_lo = bx - 1 if bx > 0 else 0
        bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_lo = by - 1 if by > 0 else 0
        by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1

        for nbx in range(bx_lo, bx_hi + 1):
            row_off = nbx * n_bins_x
            for nby in range(by_lo, by_hi + 1):
                nb = row_off + nby
                start = bin_offsets[nb]
                end = bin_offsets[nb + 1]
                for p in range(start, end):
                    j = sorted_idx[p]
                    if j == i:
                        continue
                    dx = xi - x[j, 0]
                    dy = yi - x[j, 1]
                    r2 = dx * dx + dy * dy
                    r = math.sqrt(r2 + 1e-16) + 1e-8
                    if r < r_cut:
                        mj = m[j]
                        if r < r_eq:
                            f_mag = k_rep * (1.0 - r * inv_r_eq)
                        else:
                            f_mag = -adh_scale * (r - r_eq) * (r_cut - r)
                        scale = (mi * mj * f_mag) / r
                        fx += scale * dx
                        fy += scale * dy
                        t_rho = 1.0 - r * inv_r_cut
                        rho_acc += mj * t_rho * t_rho

        F_mech[i, 0] = fx
        F_mech[i, 1] = fy
        rho_loc[i] = rho_acc * inv_6


@njit(cache=True)
def _compute_grid_grad_seq(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in range(G):
        for j in range(G):
            if i == 0:
                grad_x[i, j] = (field[1, j] - field[0, j]) * inv_dx
            elif i == G - 1:
                grad_x[i, j] = (field[G - 1, j] - field[G - 2, j]) * inv_dx
            else:
                grad_x[i, j] = (field[i + 1, j] - field[i - 1, j]) * inv_2dx
            if j == 0:
                grad_y[i, j] = (field[i, 1] - field[i, 0]) * inv_dx
            elif j == G - 1:
                grad_y[i, j] = (field[i, G - 1] - field[i, G - 2]) * inv_dx
            else:
                grad_y[i, j] = (field[i, j + 1] - field[i, j - 1]) * inv_2dx


@njit(cache=True)
def _cic_gather_evolution_seq(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2

    for i in range(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = omx * omy
        a10 = fx * omy
        a01 = omx * fy
        a11 = fx * fy
        i1 = i0 + 1
        j1 = j0 + 1

        c_val = a00 * c_grid[i0, j0] + a10 * c_grid[i1, j0] + a01 * c_grid[i0, j1] + a11 * c_grid[i1, j1]
        p_val = a00 * p_grid[i0, j0] + a10 * p_grid[i1, j0] + a01 * p_grid[i0, j1] + a11 * p_grid[i1, j1]
        gc_x = a00 * grad_x[i0, j0] + a10 * grad_x[i1, j0] + a01 * grad_x[i0, j1] + a11 * grad_x[i1, j1]
        gc_y = a00 * grad_y[i0, j0] + a10 * grad_y[i1, j0] + a01 * grad_y[i0, j1] + a11 * grad_y[i1, j1]

        grad_c_out[i, 0] = gc_x
        grad_c_out[i, 1] = gc_y
        u_out[i, 0] = c_val
        u_out[i, 1] = p_val
        u_out[i, 2] = rho_loc[i]
        u_out[i, 3] = math.sqrt(gc_x * gc_x + gc_y * gc_y + 1e-16)


@njit(cache=True)
def _cic_gather_scalar_seq(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    grid: np.ndarray,
    out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in range(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        i1 = i0 + 1
        j1 = j0 + 1
        out[i] = (
            (omx * omy) * grid[i0, j0]
            + (fx * omy) * grid[i1, j0]
            + (omx * fy) * grid[i0, j1]
            + (fx * fy) * grid[i1, j1]
        )


@njit(cache=True)
def _cic_splat_evolution_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    V_O2: np.ndarray,
    n: int,
    G: int,
    L: float,
    K_m: float,
    K_mp: float,
    V_pmax: float,
    skip_p_splat: bool,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_p: np.ndarray,
    s_p_minus: np.ndarray,
) -> None:
    for p in range(G):
        for q in range(G):
            rho_m[p, q] = 0.0
            kappa_c[p, q] = 0.0
            s_c_minus[p, q] = 0.0
            kappa_p[p, q] = 0.0
            s_p_minus[p, q] = 0.0

    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    inv_dx2 = inv_dx * inv_dx
    g_max = float(G - 1)
    i_max = G - 2

    for i in range(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = omx * omy * inv_dx2
        a10 = fx * omy * inv_dx2
        a01 = omx * fy * inv_dx2
        a11 = fx * fy * inv_dx2
        i1 = i0 + 1
        j1 = j0 + 1

        mi = m[i]
        wi = w[i] if w[i] > 0.0 else 0.0
        ci_pos = u[i, 0] if u[i, 0] > 0.0 else 0.0
        pi_pos = u[i, 1] if u[i, 1] > 0.0 else 0.0

        vo2_i = V_O2[i]
        vo2_pos = vo2_i if vo2_i > 0.0 else 0.0
        vo2_neg = -vo2_i if vo2_i < 0.0 else 0.0
        den_c = K_m + ci_pos
        kc_i = wi * (vo2_pos / den_c)
        sc_neg_i = wi * (vo2_neg * ci_pos / den_c)

        rho_m[i0, j0] += a00 * mi
        rho_m[i1, j0] += a10 * mi
        rho_m[i0, j1] += a01 * mi
        rho_m[i1, j1] += a11 * mi

        kappa_c[i0, j0] += a00 * kc_i
        kappa_c[i1, j0] += a10 * kc_i
        kappa_c[i0, j1] += a01 * kc_i
        kappa_c[i1, j1] += a11 * kc_i

        if sc_neg_i > 0.0:
            s_c_minus[i0, j0] += a00 * sc_neg_i
            s_c_minus[i1, j0] += a10 * sc_neg_i
            s_c_minus[i0, j1] += a01 * sc_neg_i
            s_c_minus[i1, j1] += a11 * sc_neg_i

        if not skip_p_splat:
            kp_i = wi * (V_pmax / (K_mp + pi_pos))
            kappa_p[i0, j0] += a00 * kp_i
            kappa_p[i1, j0] += a10 * kp_i
            kappa_p[i0, j1] += a01 * kp_i
            kappa_p[i1, j1] += a11 * kp_i

    for p in range(G):
        for q in range(G):
            if s_c_minus[p, q] > 20.0:
                s_c_minus[p, q] = 20.0
            if s_p_minus[p, q] > 20.0:
                s_p_minus[p, q] = 20.0


@njit(cache=True)
def _fvm_substep_mass_error_nb(
    X_prev: np.ndarray,
    X_new: np.ndarray,
    gamma_bath: np.ndarray,
    kappa: np.ndarray,
    s_minus: np.ndarray,
    X_ext: float,
    D_X: float,
    lambda_X: float,
    dx: float,
    dt_sub: float,
    G: int,
) -> float:
    """Exact discrete FVM telescoping interior mass-balance relative residual."""
    dx2 = dx * dx
    m_prev = 0.0
    m_new = 0.0
    f_bath = 0.0
    f_sink = 0.0
    f_src = 0.0

    for i in range(1, G - 1):
        for j in range(1, G - 1):
            xp = X_prev[i, j]
            xn = X_new[i, j]
            if not (math.isfinite(xp) and math.isfinite(xn)):
                return 1.0
            m_prev += xp
            m_new += xn
            f_bath += gamma_bath[i, j] * (X_ext - xn)
            f_sink += (kappa[i, j] + lambda_X) * xn
            f_src += s_minus[i, j]

    m_prev *= dx2
    m_new *= dx2
    f_bath *= dx2
    f_sink *= dx2
    f_src *= dx2

    # Boundary interface diffusion flux across dOmega_int (interior fluxes telescope to 0)
    flux_sum = 0.0
    for j in range(1, G - 1):
        flux_sum += (X_new[0, j] - X_new[1, j]) + (X_new[G - 1, j] - X_new[G - 2, j])
    for i in range(1, G - 1):
        flux_sum += (X_new[i, 0] - X_new[i, 1]) + (X_new[i, G - 1] - X_new[i, G - 2])
    f_diff_bnd = D_X * flux_sum

    balance = (m_new - m_prev) - dt_sub * (f_diff_bnd + f_bath - f_sink + f_src)
    n_int = float((G - 2) * (G - 2))
    denom = m_prev
    if m_new > denom:
        denom = m_new
    omega_ext = n_int * dx2 * X_ext
    if omega_ext > denom:
        denom = omega_ext
    if 1.0 > denom:
        denom = 1.0
    return math.fabs(balance) / denom


@njit(cache=True)
def _solve_2field_rbgs_seq(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_p: np.ndarray,
    s_p_minus: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    c_prev_sub: np.ndarray,
    p_prev_sub: np.ndarray,
    has_neg_splits: bool,
    skip_p_solve: bool,
    c_ext: float,
    p_ext: float,
    gamma_0: float,
    rho_seal: float,
    D_c: float,
    D_p: float,
    lambda_p: float,
    dx: float,
    dt_sub: float,
    M_pde: int,
    K_rb: int,
    G: int,
) -> Tuple[float, float, float, float, float]:
    """Sequential Patankar-IMEX 2-field RB-GS solver returning exact substep FVM residuals & bounds."""
    inv_seal = 1.0 / rho_seal
    inv_dx2 = 1.0 / (dx * dx)
    alpha_c = D_c * dt_sub * inv_dx2
    alpha_p = D_p * dt_sub * inv_dx2
    four_ac = 4.0 * alpha_c
    four_ap = 4.0 * alpha_p

    for i in range(G):
        for j in range(G):
            gamma_bath[i, j] = gamma_0 * math.exp(-rho_m[i, j] * inv_seal)

    inv_dc = np.empty((G, G), dtype=np.float64)
    ac_loc = np.empty((G, G), dtype=np.float64)
    inv_dp = np.empty((G, G), dtype=np.float64)
    ap_loc = np.empty((G, G), dtype=np.float64)
    for i in range(1, G - 1):
        for j in range(1, G - 1):
            gb = gamma_bath[i, j]
            idc = 1.0 / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)
            inv_dc[i, j] = idc
            ac_loc[i, j] = alpha_c * idc
            if not skip_p_solve:
                idp = 1.0 / (1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap)
                inv_dp[i, j] = idp
                ap_loc[i, j] = alpha_p * idp

    max_err_c = 0.0
    max_err_p = 0.0
    max_field_viol = 0.0
    min_c = 1e300
    min_p = 1e300

    for _sub in range(M_pde):
        # Snapshot pre-substep fields for exact FVM conservation & maximum principle
        c_prev_max = -1e300
        p_prev_max = -1e300
        for i in range(G):
            for j in range(G):
                cpv = c_grid[i, j]
                ppv = p_grid[i, j]
                c_prev_sub[i, j] = cpv
                p_prev_sub[i, j] = ppv
                if cpv > c_prev_max:
                    c_prev_max = cpv
                if ppv > p_prev_max:
                    p_prev_max = ppv

        # Dirichlet boundary conditions
        for j in range(G):
            c_grid[0, j] = c_ext
            c_grid[G - 1, j] = c_ext
            if not skip_p_solve:
                p_grid[0, j] = p_ext
                p_grid[G - 1, j] = p_ext
        for i in range(G):
            c_grid[i, 0] = c_ext
            c_grid[i, G - 1] = c_ext
            if not skip_p_solve:
                p_grid[i, 0] = p_ext
                p_grid[i, G - 1] = p_ext

        # Build pre-scaled interior RHS
        for i in range(1, G - 1):
            for j in range(1, G - 1):
                gb = gamma_bath[i, j]
                vc = c_grid[i, j] + dt_sub * (gb * c_ext)
                if has_neg_splits:
                    vc += dt_sub * s_c_minus[i, j]
                rhs_c[i, j] = vc * inv_dc[i, j]
                if not skip_p_solve:
                    vp = p_grid[i, j] + dt_sub * (gb * p_ext)
                    if has_neg_splits:
                        vp += dt_sub * s_p_minus[i, j]
                    rhs_p[i, j] = vp * inv_dp[i, j]

        # Red-Black Gauss-Seidel sweeps (pre-inverted diagonal + exact 1e-13 early exit)
        for _sweep in range(K_rb):
            check_conv = (_sweep >= 7) and ((_sweep & 3) == 3)
            max_upd = 0.0
            for i in range(1, G - 1):
                j_start = 1 + ((0 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_new_val = rhs_c[i, j] + ac_loc[i, j] * nbr_c
                    if check_conv:
                        dc_abs = math.fabs(c_new_val - c_grid[i, j])
                        if dc_abs > max_upd:
                            max_upd = dc_abs
                    c_grid[i, j] = c_new_val
                    if not skip_p_solve:
                        nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                        p_new_val = rhs_p[i, j] + ap_loc[i, j] * nbr_p
                        if check_conv:
                            dp_abs = math.fabs(p_new_val - p_grid[i, j])
                            if dp_abs > max_upd:
                                max_upd = dp_abs
                        p_grid[i, j] = p_new_val

            for i in range(1, G - 1):
                j_start = 1 + ((1 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_new_val = rhs_c[i, j] + ac_loc[i, j] * nbr_c
                    if check_conv:
                        dc_abs = math.fabs(c_new_val - c_grid[i, j])
                        if dc_abs > max_upd:
                            max_upd = dc_abs
                    c_grid[i, j] = c_new_val
                    if not skip_p_solve:
                        nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                        p_new_val = rhs_p[i, j] + ap_loc[i, j] * nbr_p
                        if check_conv:
                            dp_abs = math.fabs(p_new_val - p_grid[i, j])
                            if dp_abs > max_upd:
                                max_upd = dp_abs
                        p_grid[i, j] = p_new_val
            if check_conv and max_upd < 1e-13:
                break

        err_c = _fvm_substep_mass_error_nb(
            c_prev_sub, c_grid, gamma_bath, kappa_c, s_c_minus,
            c_ext, D_c, 0.0, dx, dt_sub, G,
        )
        if err_c > max_err_c:
            max_err_c = err_c

        if skip_p_solve:
            err_p = 0.0
        else:
            err_p = _fvm_substep_mass_error_nb(
                p_prev_sub, p_grid, gamma_bath, kappa_p, s_p_minus,
                p_ext, D_p, lambda_p, dx, dt_sub, G,
            )
        if err_p > max_err_p:
            max_err_p = err_p

        # Step-wise discrete maximum principle bounds
        c_new_min = 1e300
        c_new_max = -1e300
        p_new_min = 1e300
        p_new_max = -1e300
        for i in range(G):
            for j in range(G):
                cv = c_grid[i, j]
                pv = p_grid[i, j]
                if cv < c_new_min:
                    c_new_min = cv
                if cv > c_new_max:
                    c_new_max = cv
                if pv < p_new_min:
                    p_new_min = pv
                if pv > p_new_max:
                    p_new_max = pv

        if c_new_min < min_c:
            min_c = c_new_min
        if p_new_min < min_p:
            min_p = p_new_min

        c_bound = c_prev_max if c_prev_max > c_ext else c_ext
        p_bound = p_prev_max if p_prev_max > p_ext else p_ext
        c_denom = c_bound if c_bound > 1e-12 else 1e-12
        p_denom = p_bound if p_bound > 1.0 else 1.0

        f_viol = 0.0
        if c_new_min < 0.0:
            f_viol += -c_new_min
        c_up = c_new_max / c_denom - 1.0 - 1e-9
        if c_up > 0.0:
            f_viol += c_up
        if p_new_min < 0.0:
            f_viol += -p_new_min
        p_up = (p_new_max - p_bound) / p_denom - 1e-9
        if p_up > 0.0:
            f_viol += p_up
        if f_viol > max_field_viol:
            max_field_viol = f_viol

    return max_err_c, max_err_p, max_field_viol, min_c, min_p


@njit(cache=True)
def _position_step_seq(
    x: np.ndarray,
    w: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    chi: np.ndarray,
    n: int,
    dt_mech: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in range(n):
        gc_x = grad_c[i, 0]
        gc_y = grad_c[i, 1]
        inv_gn = 1.0 / math.sqrt(gc_x * gc_x + gc_y * gc_y + eps_g2)
        wi = w[i] if w[i] > 0.0 else 0.0
        chemo = wi * chi[i]
        nx = x[i, 0] + dt_mech * (mu_mech * F_mech[i, 0] + chemo * gc_x * inv_gn)
        ny = x[i, 1] + dt_mech * (mu_mech * F_mech[i, 1] + chemo * gc_y * inv_gn)
        if nx < -bound:
            nx = -bound
        elif nx > bound:
            nx = bound
        if ny < -bound:
            ny = -bound
        elif ny > bound:
            ny = bound
        x_out[i, 0] = nx
        x_out[i, 1] = ny


@njit(cache=True)
def _biomass_debris_locked_seq(
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    n: int,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    """Unconditionally positivity-preserving biomass & debris update for ClonalEvolutionTANCell."""
    inv_clr = 1.0 / (1.0 + dt * lambda_clr)
    for i in range(n):
        wi = w[i]
        di = d[i]
        rp = r_prol[i]
        rd = r_death[i]
        denom_d = 1.0 + dt * rd
        wn = wi * (1.0 + dt * rp) / denom_d
        if wn > 1.0:
            wn = 1.0
        elif wn < 0.0:
            wn = 0.0
        l_death = wi * (dt * rd) / denom_d
        dn = (di + eta_deb * l_death) * inv_clr
        if dn > 1.0:
            dn = 1.0
        elif dn < 0.0:
            dn = 0.0
        w_out[i] = wn
        d_out[i] = dn


@njit(cache=True)
def _biomass_debris_unconstrained_seq(
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    n: int,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    """Raw signed Euler update for UnconstrainedEvolutionBaseline (preserves violations for R3)."""
    for i in range(n):
        wi = w[i]
        di = d[i]
        rp = r_prol[i]
        rd = r_death[i]
        wn = wi + dt * (rp - rd) * wi
        if wn > 1e6:
            wn = 1e6
        elif wn < -1e6:
            wn = -1e6
        rd_pos = rd if rd > 0.0 else 0.0
        dn = di + dt * (eta_deb * rd_pos * wi - lambda_clr * di)
        if dn > 1e6:
            dn = 1e6
        elif dn < -1e6:
            dn = -1e6
        w_out[i] = wn
        d_out[i] = dn


# ---------------------------------------------------------------------------
# Exact FVM Mass-Balance, Bounds & Rate Conservation Residual
# ---------------------------------------------------------------------------


def _to_np64(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def compute_evolution_conservation_residual(
    c_prev: ArrayLike,
    c_new: ArrayLike,
    p_prev: ArrayLike,
    p_new: ArrayLike,
    V_O2: ArrayLike,
    r_prol: ArrayLike,
    r_death: ArrayLike,
    chi: ArrayLike,
    *,
    gamma_bath: Optional[ArrayLike] = None,
    kappa_c: Optional[ArrayLike] = None,
    s_c_minus: Optional[ArrayLike] = None,
    kappa_p: Optional[ArrayLike] = None,
    s_p_minus: Optional[ArrayLike] = None,
    c_ext: float = 1.0,
    p_ext: float = 0.0,
    D_c: float = 0.025,
    D_p: float = 0.025,
    lambda_p: float = 0.25,
    dx: Optional[float] = None,
    L: float = 1.0,
    dt_sub: float = 0.0625,
    delta_w_mit: float = 0.0,
    V_O2_cap: float = DEFAULT_V_O2_CAP,
    r_prol_cap: float = DEFAULT_R_PROL_CAP,
    r_death_cap: float = DEFAULT_R_DEATH_CAP,
    chi_cap: float = DEFAULT_CHI_CAP,
    mass_tol: float = MASS_TOL,
    mitosis_tol: float = MITOSIS_TOL,
    rate_tol: float = RATE_TOL,
) -> Dict[str, float]:
    """Compute real FVM mass-balance, field-bound, mitosis, rate-cap, and finiteness residual.

    Never hardcoded: evaluates exact discrete FVM telescoping mass balance over
    interior grid Omega_int = {1..G-2}^2 for both O2 (c) and Drug (p), discrete
    maximum principle bounds, rate non-negativity/caps, mitosis mass balance,
    and element-wise finiteness.
    """
    c_prev_a = _to_np64(c_prev)
    c_new_a = _to_np64(c_new)
    p_prev_a = _to_np64(p_prev)
    p_new_a = _to_np64(p_new)
    vo2_a = _to_np64(V_O2).reshape(-1)
    rp_a = _to_np64(r_prol).reshape(-1)
    rd_a = _to_np64(r_death).reshape(-1)
    chi_a = _to_np64(chi).reshape(-1)

    arrays = [c_prev_a, c_new_a, p_prev_a, p_new_a, vo2_a, rp_a, rd_a, chi_a]
    if gamma_bath is not None:
        gb_a = _to_np64(gamma_bath)
        arrays.append(gb_a)
    else:
        gb_a = np.zeros_like(c_new_a, dtype=np.float64)
    if kappa_c is not None:
        kc_a = _to_np64(kappa_c)
        arrays.append(kc_a)
    else:
        kc_a = np.zeros_like(c_new_a, dtype=np.float64)
    if s_c_minus is not None:
        sc_a = _to_np64(s_c_minus)
        arrays.append(sc_a)
    else:
        sc_a = np.zeros_like(c_new_a, dtype=np.float64)
    if kappa_p is not None:
        kp_a = _to_np64(kappa_p)
        arrays.append(kp_a)
    else:
        kp_a = np.zeros_like(p_new_a, dtype=np.float64)
    if s_p_minus is not None:
        sp_a = _to_np64(s_p_minus)
        arrays.append(sp_a)
    else:
        sp_a = np.zeros_like(p_new_a, dtype=np.float64)

    total_elems = sum(a.size for a in arrays)
    nonfinite_elems = sum(int(np.sum(~np.isfinite(a))) for a in arrays)
    nonfinite_violation = float(nonfinite_elems / total_elems) if total_elems > 0 else 0.0

    scalars_ok = all(
        math.isfinite(float(s))
        for s in (c_ext, p_ext, D_c, D_p, lambda_p, L, dt_sub, delta_w_mit)
    )
    if not scalars_ok:
        nonfinite_violation = max(nonfinite_violation, 1.0)

    if c_new_a.ndim != 2 or c_new_a.shape != c_prev_a.shape or c_new_a.shape[0] != c_new_a.shape[1] or c_new_a.shape[0] < 3:
        raise ValueError(f"c_prev and c_new must be matching square [G, G] arrays with G>=3, got {c_prev_a.shape} and {c_new_a.shape}")
    if p_new_a.shape != c_new_a.shape or p_prev_a.shape != c_new_a.shape:
        raise ValueError(f"p_prev and p_new must match c_new shape {c_new_a.shape}")

    G = int(c_new_a.shape[0])
    dx_val = (2.0 * float(L) / float(G - 1)) if dx is None else float(dx)

    if nonfinite_violation > 0.0:
        rel_err_c = 1.0
        rel_err_p = 1.0
    else:
        rel_err_c = float(
            _fvm_substep_mass_error_nb(
                np.ascontiguousarray(c_prev_a),
                np.ascontiguousarray(c_new_a),
                np.ascontiguousarray(gb_a),
                np.ascontiguousarray(kc_a),
                np.ascontiguousarray(sc_a),
                float(c_ext),
                float(D_c),
                0.0,
                dx_val,
                float(dt_sub),
                G,
            )
        )
        rel_err_p = float(
            _fvm_substep_mass_error_nb(
                np.ascontiguousarray(p_prev_a),
                np.ascontiguousarray(p_new_a),
                np.ascontiguousarray(gb_a),
                np.ascontiguousarray(kp_a),
                np.ascontiguousarray(sp_a),
                float(p_ext),
                float(D_p),
                float(lambda_p),
                dx_val,
                float(dt_sub),
                G,
            )
        )

    mass_balance_c_violation = max(0.0, rel_err_c - float(mass_tol))
    mass_balance_p_violation = max(0.0, rel_err_p - float(mass_tol))
    mitosis_mass_violation = (
        max(0.0, abs(float(delta_w_mit)) - float(mitosis_tol))
        if math.isfinite(float(delta_w_mit))
        else 1.0
    )

    c_prev_fin = c_prev_a[np.isfinite(c_prev_a)]
    c_new_fin = c_new_a[np.isfinite(c_new_a)]
    p_prev_fin = p_prev_a[np.isfinite(p_prev_a)]
    p_new_fin = p_new_a[np.isfinite(p_new_a)]

    field_bounds_violation = 0.0
    if c_prev_fin.size > 0 and c_new_fin.size > 0 and math.isfinite(float(c_ext)):
        c_bound = max(float(np.max(c_prev_fin)), float(c_ext))
        c_min = float(np.min(c_new_fin))
        c_max = float(np.max(c_new_fin))
        field_bounds_violation += max(0.0, -c_min)
        field_bounds_violation += max(0.0, c_max / max(c_bound, 1e-12) - 1.0 - 1e-9)

    if p_prev_fin.size > 0 and p_new_fin.size > 0 and math.isfinite(float(p_ext)):
        p_bound = max(float(np.max(p_prev_fin)), float(p_ext))
        p_min = float(np.min(p_new_fin))
        p_max = float(np.max(p_new_fin))
        field_bounds_violation += max(0.0, -p_min)
        field_bounds_violation += max(0.0, (p_max - p_bound) / max(p_bound, 1.0) - 1e-9)

    rate_bounds_violation = 0.0
    for arr, cap in (
        (vo2_a, float(V_O2_cap)),
        (rp_a, float(r_prol_cap)),
        (rd_a, float(r_death_cap)),
    ):
        fin = arr[np.isfinite(arr)]
        if fin.size > 0:
            rate_bounds_violation += max(0.0, -float(np.min(fin)))
            rate_bounds_violation += max(0.0, float(np.max(fin)) - cap - float(rate_tol))

    chi_fin = chi_a[np.isfinite(chi_a)]
    if chi_fin.size > 0:
        rate_bounds_violation += max(0.0, float(np.max(np.abs(chi_fin))) - float(chi_cap) - float(rate_tol))

    r_cons = float(
        nonfinite_violation
        + mass_balance_c_violation
        + mass_balance_p_violation
        + mitosis_mass_violation
        + field_bounds_violation
        + rate_bounds_violation
    )

    return {
        "R_cons": r_cons,
        "nonfinite_violation": float(nonfinite_violation),
        "mass_balance_c_violation": float(mass_balance_c_violation),
        "mass_balance_p_violation": float(mass_balance_p_violation),
        "mitosis_mass_violation": float(mitosis_mass_violation),
        "field_bounds_violation": float(field_bounds_violation),
        "rate_bounds_violation": float(rate_bounds_violation),
        "rel_mass_error_O2": float(rel_err_c),
        "rel_mass_error_drug": float(rel_err_p),
    }


# ---------------------------------------------------------------------------
# SpatialEvolutionSimulator & Four Clinical Controllers
# ---------------------------------------------------------------------------


@dataclass
class EvolutionTissueState:
    """Deep bit-exact snapshot of SpatialEvolutionSimulator state."""

    x: np.ndarray
    z: np.ndarray
    H: np.ndarray
    w: np.ndarray
    d: np.ndarray
    clone_type: np.ndarray
    c_grid: np.ndarray
    p_grid: np.ndarray
    n_active: int
    t: float
    B_0: float
    slot_overflow_count: int


class SpatialEvolutionSimulator:
    """2D Spatial Clonal Evolution Tissue Simulator with Patankar-IMEX PDE & 4 controllers."""

    def __init__(
        self,
        cfg: Optional[EvolutionSimConfig] = None,
        weights: Optional[EvolutionNumpyWeights] = None,
        max_cells: Optional[int] = None,
    ) -> None:
        if isinstance(cfg, EvolutionNumpyWeights) and weights is None:
            weights = cfg
            cfg = None
        self.cfg = cfg if cfg is not None else EvolutionSimConfig()
        self.weights = weights
        self._auto_capacity = max_cells is None
        cap = 4096 if max_cells is None else int(max_cells)
        if cap < 1:
            raise ValueError(f"max_cells must be >= 1, got {cap}")
        self._window_size = int(weights.window_size) if weights is not None else int(self.cfg.window_size)
        self._allocate_buffers(cap)
        self.n_active = 0
        self.t = 0.0
        self.B_0 = 0.0
        self.slot_overflow_count = 0
        self.last_stats: Dict[str, Any] = {}

    def _allocate_buffers(self, max_cells: int) -> None:
        self.max_cells = int(max_cells)
        cfg = self.cfg
        W = self._window_size
        G = int(cfg.G)

        self.x = np.zeros((max_cells, 2), dtype=np.float64)
        self.z = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self.H = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self.w = np.zeros((max_cells,), dtype=np.float64)
        self.d = np.zeros((max_cells,), dtype=np.float64)
        self.clone_type = np.zeros((max_cells,), dtype=np.int64)

        self.c_grid = np.full((G, G), float(cfg.c_ext), dtype=np.float64)
        self.p_grid = np.zeros((G, G), dtype=np.float64)

        # Per-step particle scratch buffers
        self._m_buf = np.zeros((max_cells,), dtype=np.float64)
        self._F_mech_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._rho_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._u_buf = np.zeros((max_cells, cfg.d_u), dtype=np.float64)
        self._grad_c_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._p_loc_post_buf = np.zeros((max_cells,), dtype=np.float64)
        self._z_next_buf = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self._H_next_buf = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self._V_O2_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_death_buf = np.zeros((max_cells,), dtype=np.float64)
        self._chi_buf = np.zeros((max_cells,), dtype=np.float64)
        self._x_sub_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._x_post_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._w_pre_buf = np.zeros((max_cells,), dtype=np.float64)
        self._d_next_buf = np.zeros((max_cells,), dtype=np.float64)

        # CSR cell-list buffers
        self._h_bin = float(cfg.r_cut)
        self._n_bins_x = max(1, int(math.ceil((2.0 * float(cfg.L)) / self._h_bin)))
        n_bins = self._n_bins_x * self._n_bins_x
        self._cell_bin = np.zeros((max_cells,), dtype=np.int32)
        self._sorted_idx = np.zeros((max_cells,), dtype=np.int32)
        self._bin_counts = np.zeros((n_bins,), dtype=np.int32)
        self._bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
        self._bin_cursor = np.zeros((n_bins,), dtype=np.int32)

        # PDE scratch grids
        self._grad_x_grid = np.zeros((G, G), dtype=np.float64)
        self._grad_y_grid = np.zeros((G, G), dtype=np.float64)
        self._rho_m_grid = np.zeros((G, G), dtype=np.float64)
        self._gamma_bath_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_c_grid = np.zeros((G, G), dtype=np.float64)
        self._s_c_minus_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_p_grid = np.zeros((G, G), dtype=np.float64)
        self._s_p_minus_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_c_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_p_grid = np.zeros((G, G), dtype=np.float64)
        self._c_prev_sub_grid = np.zeros((G, G), dtype=np.float64)
        self._p_prev_sub_grid = np.zeros((G, G), dtype=np.float64)

    def _ensure_capacity(self, required: int, window_size: Optional[int] = None) -> None:
        if window_size is not None and int(window_size) != self._window_size:
            self._window_size = int(window_size)
            new_cap = max(self.max_cells, int(required))
            self._allocate_buffers(new_cap)
            return
        if required <= self.max_cells:
            return
        if self._auto_capacity:
            new_cap = max(required, int(1.25 * required))
            self._grow_buffers_preserving_active(new_cap)
        else:
            raise ValueError(
                f"Required active cells ({required}) exceeds max_cells={self.max_cells}."
            )

    def _grow_buffers_preserving_active(self, new_cap: int) -> None:
        n = self.n_active
        x_old = self.x[:n].copy()
        z_old = self.z[:n].copy()
        H_old = self.H[:n].copy()
        w_old = self.w[:n].copy()
        d_old = self.d[:n].copy()
        ct_old = self.clone_type[:n].copy()
        vo2_old = self._V_O2_buf[:n].copy()
        rp_old = self._r_prol_buf[:n].copy()
        rd_old = self._r_death_buf[:n].copy()
        ch_old = self._chi_buf[:n].copy()
        gc_old = self._grad_c_buf[:n].copy()
        u_old = self._u_buf[:n].copy()
        c_old = self.c_grid.copy()
        p_old = self.p_grid.copy()

        self._allocate_buffers(new_cap)
        if n > 0:
            self.x[:n] = x_old
            self.z[:n] = z_old
            self.H[:n] = H_old
            self.w[:n] = w_old
            self.d[:n] = d_old
            self.clone_type[:n] = ct_old
            self._V_O2_buf[:n] = vo2_old
            self._r_prol_buf[:n] = rp_old
            self._r_death_buf[:n] = rd_old
            self._chi_buf[:n] = ch_old
            self._grad_c_buf[:n] = gc_old
            self._u_buf[:n] = u_old
        self.c_grid[:, :] = c_old
        self.p_grid[:, :] = p_old

    def warmup(self, weights: Optional[EvolutionNumpyWeights] = None) -> None:
        """Pre-compile all Numba @njit kernels on tiny scratch buffers."""
        w_ref = weights if weights is not None else self.weights
        cfg = self.cfg
        n_dum = 8
        G_dum = 8
        W = int(w_ref.window_size) if w_ref is not None else self._window_size

        x_d = np.linspace(-0.2, 0.2, n_dum * 2, dtype=np.float64).reshape(n_dum, 2)
        m_d = np.full((n_dum,), 0.6, dtype=np.float64)
        w_d = np.full((n_dum,), 0.6, dtype=np.float64)
        d_d = np.zeros((n_dum,), dtype=np.float64)
        ct_d = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        z_d = np.zeros((n_dum, cfg.d_z), dtype=np.float64)
        H_d = np.zeros((n_dum, W, cfg.d_u), dtype=np.float64)
        u_d = np.zeros((n_dum, cfg.d_u), dtype=np.float64)
        grad_d = np.zeros((n_dum, 2), dtype=np.float64)
        F_d = np.zeros((n_dum, 2), dtype=np.float64)
        rho_d = np.zeros((n_dum,), dtype=np.float64)

        zn_d = np.zeros_like(z_d)
        Hn_d = np.zeros_like(H_d)
        vo2_d = np.zeros((n_dum,), dtype=np.float64)
        rp_d = np.zeros((n_dum,), dtype=np.float64)
        rd_d = np.zeros((n_dum,), dtype=np.float64)
        chi_d = np.zeros((n_dum,), dtype=np.float64)
        x_out_d = np.zeros_like(x_d)
        w_out_d = np.zeros_like(w_d)
        d_out_d = np.zeros_like(w_d)
        p_loc_d = np.zeros_like(w_d)

        nbx = 8
        nb = nbx * nbx
        cb = np.zeros((n_dum,), dtype=np.int32)
        si = np.zeros((n_dum,), dtype=np.int32)
        bc = np.zeros((nb,), dtype=np.int32)
        bo = np.zeros((nb + 1,), dtype=np.int32)
        bcur = np.zeros((nb,), dtype=np.int32)

        _build_cell_list_seq(x_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bc, bo, bcur, si)
        _compute_forces_and_rho_loc_seq(
            x_d, m_d, n_dum, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )

        grid_d = np.ones((G_dum, G_dum), dtype=np.float64)
        p_grid_d = np.zeros_like(grid_d)
        gx_d = np.zeros_like(grid_d)
        gy_d = np.zeros_like(grid_d)
        rm_d = np.zeros_like(grid_d)
        gb_d = np.zeros_like(grid_d)
        kc_d = np.zeros_like(grid_d)
        sc_d = np.zeros_like(grid_d)
        kp_d = np.zeros_like(grid_d)
        sp_d = np.zeros_like(grid_d)
        rhs_d = np.zeros_like(grid_d)
        prev_d = np.zeros_like(grid_d)

        _compute_grid_grad_seq(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _cic_gather_evolution_seq(
            x_d, n_dum, G_dum, 1.0, grid_d, p_grid_d, gx_d, gy_d, rho_d, u_d, grad_d,
        )
        _cic_gather_scalar_seq(x_d, n_dum, G_dum, 1.0, p_grid_d, p_loc_d)

        if w_ref is not None:
            _eval_evolution_micro_nb(
                u_d, z_d, H_d, ct_d, n_dum, float(cfg.dt), w_ref, float(cfg.fitness_cost),
                zn_d, Hn_d, vo2_d, rp_d, rd_d, chi_d,
            )

        _cic_splat_evolution_seq(
            x_d, w_d, m_d, u_d, vo2_d, n_dum, G_dum, 1.0,
            cfg.K_m, cfg.K_mp, cfg.V_pmax, False,
            rm_d, kc_d, sc_d, kp_d, sp_d,
        )
        _solve_2field_rbgs_seq(
            grid_d, p_grid_d, rm_d, gb_d, kc_d, sc_d, kp_d, sp_d,
            rhs_d, rhs_d.copy(), prev_d, prev_d.copy(),
            False, False, 1.0, 0.0,
            cfg.gamma_0, cfg.rho_seal, cfg.D_c, cfg.D_p, cfg.lambda_p,
            2.0 / (G_dum - 1), 0.0625, 1, 1, G_dum,
        )
        _position_step_seq(
            x_d, w_d, F_d, grad_d, chi_d, n_dum, cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, x_out_d,
        )
        _biomass_debris_locked_seq(
            w_d, d_d, rp_d, rd_d, n_dum, cfg.dt, cfg.eta_deb, cfg.lambda_clr, w_out_d, d_out_d,
        )
        _biomass_debris_unconstrained_seq(
            w_d, d_d, rp_d, rd_d, n_dum, cfg.dt, cfg.eta_deb, cfg.lambda_clr, w_out_d, d_out_d,
        )

    def init_heterogeneous_tumor(
        self,
        n_active: int = 600,
        radius: float = 0.48,
        resistant_fraction: float = 0.08,
        seed: int = 0,
        c_ext: Optional[float] = None,
        p_ext: float = 0.0,
        weights: Optional[EvolutionNumpyWeights] = None,
    ) -> None:
        """Initialize a spatially heterogeneous 2D tumor disk of S (0) and R (1) clones."""
        n = int(n_active)
        if n < 0:
            raise ValueError(f"n_active must be >= 0, got {n}")
        rf = float(resistant_fraction)
        if rf < 0.0 or rf > 1.0:
            raise ValueError(f"resistant_fraction must be in [0, 1], got {resistant_fraction}")

        if weights is not None:
            self.weights = weights
            self._window_size = int(weights.window_size)

        if self._auto_capacity:
            req_cap = max(4096, 4 * max(n, 1))
            if req_cap > self.max_cells or self._window_size != self.H.shape[1]:
                self._allocate_buffers(req_cap)
        else:
            if n > self.max_cells:
                raise ValueError(f"n_active ({n}) > max_cells ({self.max_cells})")

        cfg = self.cfg
        G = int(cfg.G)
        c0 = float(cfg.c_ext if c_ext is None else c_ext)
        p0 = float(p_ext)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self.clone_type.fill(0)
        self.c_grid.fill(c0)
        self.p_grid.fill(p0)

        self.n_active = n
        self.t = 0.0
        self.slot_overflow_count = 0

        if n > 0:
            rng = np.random.default_rng(int(seed))
            theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
            if n == 1:
                self.x[0, :] = 0.0
            else:
                idx = np.arange(n, dtype=np.float64)
                r_k = float(radius) * np.sqrt((idx + 0.5) / float(n))
                theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
                self.x[:n, 0] = r_k * np.cos(theta_k)
                self.x[:n, 1] = r_k * np.sin(theta_k)
                if radius > 0.0:
                    self.x[:n] += rng.normal(0.0, 0.015 * cfg.r_eq, size=(n, 2))
            bound = cfg.L - cfg.r_eq
            self.x[:n] = np.clip(self.x[:n], -bound, bound)
            self.w[:n] = float(cfg.w_init)

            n_r = int(round(n * rf))
            if n_r > 0:
                perm = rng.permutation(n)
                self.clone_type[perm[:n_r]] = 1

            # Equilibrate initial O2 field over 1 macro-step equivalent? No, start from c0
            # and populate initial sensory window H(0) via CSR Cell-List & CIC gather.
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            _compute_forces_and_rho_loc_seq(
                self.x, self._m_buf, n, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            _compute_grid_grad_seq(self.c_grid, G, cfg.dx, self._grad_x_grid, self._grad_y_grid)
            _cic_gather_evolution_seq(
                self.x, n, G, cfg.L,
                self.c_grid, self.p_grid, self._grad_x_grid, self._grad_y_grid,
                self._rho_loc_buf, self._u_buf, self._grad_c_buf,
            )
            for tau in range(self._window_size):
                self.H[:n, tau, :] = self._u_buf[:n]

        self.B_0 = float(np.sum(self.w[:n])) if n > 0 else 0.0
        s_b = float(np.sum(self.w[:n][self.clone_type[:n] == 0])) if n > 0 else 0.0
        r_b = float(np.sum(self.w[:n][self.clone_type[:n] == 1])) if n > 0 else 0.0
        tot = max(self.B_0, 1e-12)
        self.last_stats = {
            "n_active": int(n),
            "t": 0.0,
            "S_burden": s_b,
            "R_burden": r_b,
            "total_burden": self.B_0,
            "S_frac": s_b / tot if self.B_0 > 0.0 else 0.0,
            "R_frac": r_b / tot if self.B_0 > 0.0 else 0.0,
            "R_cons": 0.0,
            "rel_mass_error_O2": 0.0,
            "rel_mass_error_drug": 0.0,
            "min_c": float(np.min(self.c_grid)),
            "min_p": float(np.min(self.p_grid)),
            "nan_count": 0,
            "z_inf_max": 0.0,
            "n_divisions": 0,
            "n_pruned": 0,
            "n_s_to_r": 0,
            "slot_overflow_count": 0,
        }

    def snapshot(self) -> EvolutionTissueState:
        """Return a deep bit-exact copy of the current tumor state."""
        n = self.n_active
        return EvolutionTissueState(
            x=self.x[:n].copy(),
            z=self.z[:n].copy(),
            H=self.H[:n].copy(),
            w=self.w[:n].copy(),
            d=self.d[:n].copy(),
            clone_type=self.clone_type[:n].copy(),
            c_grid=self.c_grid.copy(),
            p_grid=self.p_grid.copy(),
            n_active=int(n),
            t=float(self.t),
            B_0=float(self.B_0),
            slot_overflow_count=int(self.slot_overflow_count),
        )

    clone_state = snapshot

    def restore(self, state: EvolutionTissueState) -> None:
        """Restore simulator state bit-for-bit from an EvolutionTissueState snapshot."""
        n = int(state.n_active)
        w_dim = int(state.H.shape[1]) if state.H.ndim == 3 and state.H.shape[1] >= 1 else self._window_size
        self._ensure_capacity(max(n, 1), window_size=w_dim)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self.clone_type.fill(0)

        if n > 0:
            self.x[:n] = state.x
            self.z[:n] = state.z
            self.H[:n] = state.H
            self.w[:n] = state.w
            self.d[:n] = state.d
            self.clone_type[:n] = state.clone_type

        self.c_grid[:, :] = state.c_grid
        self.p_grid[:, :] = state.p_grid
        self.n_active = n
        self.t = float(state.t)
        self.B_0 = float(state.B_0)
        self.slot_overflow_count = int(state.slot_overflow_count)

    load_state = restore

    def step(
        self,
        weights: Optional[EvolutionNumpyWeights] = None,
        p_ext: float = 0.0,
        c_ext: Optional[float] = None,
        dt: Optional[float] = None,
        fitness_cost: Optional[float] = None,
        mu_s_to_r: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """Advance simulation by one macro-step dt with exact FVM conservation audit."""
        w_active = weights if weights is not None else self.weights
        if w_active is None:
            raise ValueError("EvolutionNumpyWeights must be provided to step() or __init__().")
        self.weights = w_active

        cfg = self.cfg
        if int(w_active.window_size) != self._window_size:
            raise ValueError(
                f"weights.window_size={w_active.window_size} != simulator window_size={self._window_size}"
            )

        dt_val = float(cfg.dt if dt is None else dt)
        m_pde = int(cfg.M_pde)
        m_mech = int(cfg.M_mech)
        dt_sub = dt_val / float(m_pde)
        dt_mech = dt_val / float(m_mech)
        G = int(cfg.G)
        dx_grid = cfg.dx

        c_ext_f = float(cfg.c_ext if c_ext is None else c_ext)
        p_ext_f = float(p_ext)
        fc_eff = float(cfg.fitness_cost if fitness_cost is None else fitness_cost)
        mu_eff = float(cfg.mu_s_to_r if mu_s_to_r is None else mu_s_to_r)

        skip_p_solve = bool(p_ext_f == 0.0 and not np.any(self.p_grid != 0.0))
        has_neg_splits = w_active.model_kind == "UNCONSTRAINED_MLP"

        n = self.n_active
        if n > 0:
            # Stage 1: CSR cell-list 3x3 mechanics & rho_loc, CIC gather
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            _compute_forces_and_rho_loc_seq(
                self.x, self._m_buf, n, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            _compute_grid_grad_seq(self.c_grid, G, dx_grid, self._grad_x_grid, self._grad_y_grid)
            _cic_gather_evolution_seq(
                self.x, n, G, cfg.L,
                self.c_grid, self.p_grid, self._grad_x_grid, self._grad_y_grid,
                self._rho_loc_buf, self._u_buf, self._grad_c_buf,
            )

            # Stage 2: Numba micro-model evaluation (branchless FiLM over clone_type)
            _eval_evolution_micro_nb(
                self._u_buf, self.z, self.H, self.clone_type, n, dt_val,
                w_active, fc_eff,
                self._z_next_buf, self._H_next_buf,
                self._V_O2_buf, self._r_prol_buf, self._r_death_buf, self._chi_buf,
            )

            # Stage 3a: Race-free sequential CIC splat
            _cic_splat_evolution_seq(
                self.x, self.w, self._m_buf, self._u_buf, self._V_O2_buf,
                n, G, cfg.L, cfg.K_m, cfg.K_mp, cfg.V_pmax, skip_p_solve,
                self._rho_m_grid,
                self._kappa_c_grid, self._s_c_minus_grid,
                self._kappa_p_grid, self._s_p_minus_grid,
            )
        else:
            self._rho_m_grid.fill(0.0)
            self._kappa_c_grid.fill(0.0)
            self._s_c_minus_grid.fill(0.0)
            self._kappa_p_grid.fill(0.0)
            self._s_p_minus_grid.fill(0.0)

        # Stage 3b: Patankar-IMEX 2-field RB-GS PDE substepping + exact FVM substep balance
        rel_err_c, rel_err_p, pde_field_viol, min_c, min_p = _solve_2field_rbgs_seq(
            self.c_grid, self.p_grid,
            self._rho_m_grid, self._gamma_bath_grid,
            self._kappa_c_grid, self._s_c_minus_grid,
            self._kappa_p_grid, self._s_p_minus_grid,
            self._rhs_c_grid, self._rhs_p_grid,
            self._c_prev_sub_grid, self._p_prev_sub_grid,
            has_neg_splits, skip_p_solve,
            c_ext_f, p_ext_f,
            float(cfg.gamma_0), float(cfg.rho_seal),
            float(cfg.D_c), float(cfg.D_p), float(cfg.lambda_p),
            dx_grid, dt_sub, m_pde, int(cfg.K_rb), G,
        )

        # Stage 4: Overdamped mechanics + biomass/debris + conservative mitosis + pruning + S->R
        k_div = 0
        n_pruned = 0
        n_s_to_r = 0
        delta_w_mit = 0.0
        n_post_mit = n

        if n > 0:
            bound = cfg.L - cfg.r_eq
            _position_step_seq(
                self.x, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
            )
            for _sub_m in range(1, m_mech):
                np.copyto(self._x_sub_buf[:n], self._x_post_buf[:n])
                _build_cell_list_seq(
                    self._x_sub_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                    self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
                )
                _compute_forces_and_rho_loc_seq(
                    self._x_sub_buf, self._m_buf, n, self._n_bins_x,
                    self._cell_bin, self._bin_offsets, self._sorted_idx,
                    cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                    self._F_mech_buf, self._rho_loc_buf,
                )
                _position_step_seq(
                    self._x_sub_buf, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                    n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
                )

            if w_active.model_kind == "EVOLUTION_TAN":
                _biomass_debris_locked_seq(
                    self.w, self.d, self._r_prol_buf, self._r_death_buf,
                    n, dt_val, cfg.eta_deb, cfg.lambda_clr,
                    self._w_pre_buf, self._d_next_buf,
                )
            else:
                _biomass_debris_unconstrained_seq(
                    self.w, self.d, self._r_prol_buf, self._r_death_buf,
                    n, dt_val, cfg.eta_deb, cfg.lambda_clr,
                    self._w_pre_buf, self._d_next_buf,
                )

            self.x[:n] = self._x_post_buf[:n]
            self.z[:n] = self._z_next_buf[:n]
            self.H[:n] = self._H_next_buf[:n]
            self.w[:n] = self._w_pre_buf[:n]
            self.d[:n] = self._d_next_buf[:n]

            # Conservative mitosis for w >= w_div
            parent_idx = np.flatnonzero(self.w[:n] >= cfg.w_div)
            n_parents = int(parent_idx.size)
            if n_parents > 0:
                order = np.lexsort((parent_idx, -self.w[parent_idx]))
                sorted_parents = parent_idx[order]

                if self._auto_capacity and (n + n_parents > self.max_cells):
                    new_cap = max(n + n_parents, int(1.25 * (n + n_parents)))
                    self._grow_buffers_preserving_active(new_cap)

                n_vacant = self.max_cells - n
                k_div = min(n_parents, n_vacant)
                if n_parents > n_vacant:
                    self.slot_overflow_count += n_parents - n_vacant

                if k_div > 0:
                    p_sel = sorted_parents[:k_div]
                    d_sel = np.arange(n, n + k_div, dtype=np.int64)
                    w_pre_sel = self.w[p_sel].copy()
                    w_tot_pre = float(np.sum(w_pre_sel))

                    grad_p = self._grad_c_buf[p_sel]
                    grad_norm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
                    u_grad = grad_p / grad_norm_p
                    angles = 2.0 * math.pi * p_sel.astype(np.float64) * GOLDEN_ANGLE_INV
                    u_golden = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
                    u_hat = np.where(grad_norm_p > 1e-6, u_grad, u_golden)

                    x_daughter = np.clip(self.x[p_sel] + 0.015 * u_hat, -bound, bound)
                    half_w = 0.5 * w_pre_sel

                    self.x[d_sel] = x_daughter
                    self.z[d_sel] = self.z[p_sel]
                    self.H[d_sel] = self.H[p_sel]
                    self.clone_type[d_sel] = self.clone_type[p_sel]
                    self.w[p_sel] = half_w
                    self.w[d_sel] = half_w
                    self.d[d_sel] = 0.0

                    w_tot_post = float(np.sum(self.w[p_sel]) + np.sum(self.w[d_sel]))
                    delta_w_mit = w_tot_post - w_tot_pre
                    n_post_mit = n + k_div

            # Recycle fully lysed slots (w + d < prune_mass_tol)
            if w_active.model_kind == "EVOLUTION_TAN":
                keep_mask = (self.w[:n_post_mit] + self.d[:n_post_mit]) >= float(cfg.prune_mass_tol)
                n_kept = int(np.sum(keep_mask))
                n_pruned = n_post_mit - n_kept
                if n_pruned > 0:
                    if n_kept > 0:
                        self.x[:n_kept] = self.x[:n_post_mit][keep_mask]
                        self.z[:n_kept] = self.z[:n_post_mit][keep_mask]
                        self.H[:n_kept] = self.H[:n_post_mit][keep_mask]
                        self.w[:n_kept] = self.w[:n_post_mit][keep_mask]
                        self.d[:n_kept] = self.d[:n_post_mit][keep_mask]
                        self.clone_type[:n_kept] = self.clone_type[:n_post_mit][keep_mask]
                    self.x[n_kept:n_post_mit] = 0.0
                    self.z[n_kept:n_post_mit] = 0.0
                    self.H[n_kept:n_post_mit] = 0.0
                    self.w[n_kept:n_post_mit] = 0.0
                    self.d[n_kept:n_post_mit] = 0.0
                    self.clone_type[n_kept:n_post_mit] = 0
                n_final = n_kept
            else:
                n_final = n_post_mit

            # Drug-stress S -> R phenotypic/stochastic transition (strictly 0 when p_i == 0)
            if n_final > 0 and mu_eff > 0.0 and not skip_p_solve:
                _cic_gather_scalar_seq(
                    self.x, n_final, G, cfg.L, self.p_grid, self._p_loc_post_buf,
                )
                s_idx = np.flatnonzero(self.clone_type[:n_final] == 0)
                if s_idx.size > 0:
                    p_s = np.maximum(self._p_loc_post_buf[s_idx], 0.0)
                    pos_mask = p_s > 0.0
                    if np.any(pos_mask):
                        s_pos = s_idx[pos_mask]
                        p_pos = p_s[pos_mask]
                        probs = np.clip(mu_eff * (p_pos / (float(cfg.K_mut) + p_pos)) * dt_val, 0.0, 1.0)
                        local_rng = rng if rng is not None else np.random.default_rng(int(round(self.t * 1000.0)) + 17)
                        flips = local_rng.random(s_pos.size) < probs
                        n_s_to_r = int(np.sum(flips))
                        if n_s_to_r > 0:
                            self.clone_type[s_pos[flips]] = 1
        else:
            n_final = 0

        self.n_active = n_final
        self.t += dt_val

        # Compute exact conservation residual R_cons combining PDE FVM balance, bounds, mitosis, rates, finiteness
        arrays_check = [
            self.c_grid, self.p_grid,
            self.x[:n_final], self.z[:n_final], self.w[:n_final], self.d[:n_final],
        ]
        if n > 0:
            arrays_check.extend(
                [
                    self._V_O2_buf[:n],
                    self._r_prol_buf[:n],
                    self._r_death_buf[:n],
                    self._chi_buf[:n],
                ]
            )
        nan_count = sum(int(np.sum(~np.isfinite(a))) for a in arrays_check)
        total_check = sum(a.size for a in arrays_check)
        nonfinite_viol = float(nan_count / total_check) if total_check > 0 else 0.0

        mass_c_viol = max(0.0, float(rel_err_c) - MASS_TOL) if math.isfinite(rel_err_c) else 1.0
        mass_p_viol = max(0.0, float(rel_err_p) - MASS_TOL) if math.isfinite(rel_err_p) else 1.0
        mit_viol = max(0.0, abs(float(delta_w_mit)) - MITOSIS_TOL) if math.isfinite(delta_w_mit) else 1.0

        rate_viol = 0.0
        rate_violation_count = 0
        if n > 0:
            vo2 = self._V_O2_buf[:n]
            rp = self._r_prol_buf[:n]
            rd = self._r_death_buf[:n]
            ch = self._chi_buf[:n]
            for arr, cap in (
                (vo2, float(cfg.V_O2_cap)),
                (rp, float(cfg.r_prol_cap)),
                (rd, float(cfg.r_death_cap)),
            ):
                fin = arr[np.isfinite(arr)]
                if fin.size > 0:
                    rate_viol += max(0.0, -float(np.min(fin)))
                    rate_viol += max(0.0, float(np.max(fin)) - cap - RATE_TOL)
                rate_violation_count += int(np.sum((~np.isfinite(arr)) | (arr < 0.0) | (arr > cap + RATE_TOL)))
            chi_fin = ch[np.isfinite(ch)]
            if chi_fin.size > 0:
                rate_viol += max(0.0, float(np.max(np.abs(chi_fin))) - float(cfg.chi_cap) - RATE_TOL)
            rate_violation_count += int(np.sum((~np.isfinite(ch)) | (np.abs(ch) > float(cfg.chi_cap) + RATE_TOL)))

        R_cons = float(
            nonfinite_viol
            + mass_c_viol
            + mass_p_viol
            + mit_viol
            + (float(pde_field_viol) if math.isfinite(pde_field_viol) else 1.0)
            + rate_viol
        )

        # Stage 5: Live tumor burdens excluding debris d
        if n_final > 0:
            w_act = self.w[:n_final]
            ct_act = self.clone_type[:n_final]
            s_burden = float(np.sum(w_act[ct_act == 0]))
            r_burden = float(np.sum(w_act[ct_act == 1]))
            total_burden = s_burden + r_burden
            z_inf_max = float(np.max(np.abs(self.z[:n_final])))
        else:
            s_burden = 0.0
            r_burden = 0.0
            total_burden = 0.0
            z_inf_max = 0.0

        denom_b = max(total_burden, 1e-12)
        s_frac = s_burden / denom_b if total_burden > 0.0 else 0.0
        r_frac = r_burden / denom_b if total_burden > 0.0 else 0.0

        stats = {
            "n_active": int(n_final),
            "t": float(self.t),
            "S_burden": float(s_burden),
            "R_burden": float(r_burden),
            "total_burden": float(total_burden),
            "S_frac": float(s_frac),
            "R_frac": float(r_frac),
            "R_cons": float(R_cons),
            "rel_mass_error_O2": float(rel_err_c),
            "rel_mass_error_drug": float(rel_err_p),
            "field_bounds_violation": float(pde_field_viol),
            "rate_bounds_violation": float(rate_viol),
            "mitosis_mass_violation": float(mit_viol),
            "rate_violation_frac": float(rate_violation_count / max(4 * max(n, 1), 1)),
            "min_c": float(min_c) if math.isfinite(min_c) else float(np.min(self.c_grid)),
            "min_p": float(min_p) if math.isfinite(min_p) else float(np.min(self.p_grid)),
            "nan_count": int(nan_count),
            "z_inf_max": float(z_inf_max),
            "n_divisions": int(k_div),
            "n_pruned": int(n_pruned),
            "n_s_to_r": int(n_s_to_r),
            "slot_overflow_count": int(self.slot_overflow_count),
        }
        self.last_stats = stats
        return stats

    def run_controller(
        self,
        controller_name: str,
        initial_state: EvolutionTissueState,
        T_max: float = 80.0,
        seed: int = 0,
        weights: Optional[EvolutionNumpyWeights] = None,
        c_ext: Optional[float] = None,
        fitness_cost: Optional[float] = None,
        mu_s_to_r: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one of the 4 clinical controllers from an identical initial snapshot."""
        if controller_name not in VALID_CONTROLLERS:
            raise ValueError(
                f"Unknown controller_name={controller_name!r}; expected one of {VALID_CONTROLLERS}."
            )
        w_active = weights if weights is not None else self.weights
        if w_active is None:
            raise ValueError("EvolutionNumpyWeights must be provided to run_controller() or __init__().")

        self.restore(initial_state)
        cfg = self.cfg
        dt_val = float(cfg.dt)
        n_steps = int(round(float(T_max) / dt_val))
        T_eff = float(n_steps) * dt_val
        B_0 = float(initial_state.B_0) if initial_state.B_0 > 0.0 else float(np.sum(self.w[:self.n_active]))
        prog_thresh = float(cfg.prog_ratio) * B_0
        stop_thresh = float(cfg.adaptive_stop_ratio) * B_0
        resume_thresh = float(cfg.adaptive_resume_ratio) * B_0

        rng = np.random.default_rng(10_000 + int(seed) * 97 + VALID_CONTROLLERS.index(controller_name))

        n0 = self.n_active
        s0 = float(np.sum(self.w[:n0][self.clone_type[:n0] == 0])) if n0 > 0 else 0.0
        r0 = float(np.sum(self.w[:n0][self.clone_type[:n0] == 1])) if n0 > 0 else 0.0
        tot0 = s0 + r0
        denom0 = max(tot0, 1e-12)

        t_hist: List[float] = [float(self.t)]
        tot_hist: List[float] = [tot0]
        s_hist: List[float] = [s0]
        r_hist: List[float] = [r0]
        s_frac_hist: List[float] = [s0 / denom0 if tot0 > 0.0 else 0.0]
        r_frac_hist: List[float] = [r0 / denom0 if tot0 > 0.0 else 0.0]
        p_ext_hist: List[float] = []
        therapy_on_hist: List[bool] = []
        r_cons_hist: List[float] = []

        therapy_on = controller_name == "adaptive_therapy"
        progressed = False
        ttp = T_eff
        cum_dose_total = 0.0
        cum_dose_to_ttp = 0.0
        on_duty_steps_total = 0
        on_duty_steps_to_ttp = 0

        s_frac_at_end_or_ttp = s_frac_hist[0]
        r_frac_at_end_or_ttp = r_frac_hist[0]
        snap_at_end_or_ttp: Optional[Dict[str, np.ndarray]] = None

        max_R_cons = 0.0
        rel_err_O2_max = 0.0
        rel_err_drug_max = 0.0
        min_c = float(np.min(self.c_grid))
        min_p = float(np.min(self.p_grid))
        nan_count_total = 0
        z_inf_max = float(np.max(np.abs(self.z[:n0]))) if n0 > 0 else 0.0
        step_violation_count = 0

        cur_burden = tot0
        for step_idx in range(n_steps):
            if controller_name == "untreated":
                p_cmd = 0.0
                active_cmd = False
            elif controller_name == "mtd_continuous":
                p_cmd = float(cfg.mtd_dose)
                active_cmd = True
            elif controller_name == "metronomic_fixed":
                p_cmd = float(cfg.metronomic_dose)
                active_cmd = True
            else:  # adaptive_therapy
                if therapy_on and cur_burden < stop_thresh:
                    therapy_on = False
                elif (not therapy_on) and cur_burden >= resume_thresh:
                    therapy_on = True
                p_cmd = float(cfg.mtd_dose) if therapy_on else 0.0
                active_cmd = bool(therapy_on)

            p_ext_hist.append(p_cmd)
            therapy_on_hist.append(active_cmd)

            st = self.step(
                weights=w_active,
                p_ext=p_cmd,
                c_ext=c_ext,
                dt=dt_val,
                fitness_cost=fitness_cost,
                mu_s_to_r=mu_s_to_r,
                rng=rng,
            )

            dose_step = p_cmd * dt_val
            cum_dose_total += dose_step
            if active_cmd:
                on_duty_steps_total += 1
            if not progressed:
                cum_dose_to_ttp += dose_step
                if active_cmd:
                    on_duty_steps_to_ttp += 1

            cur_burden = float(st["total_burden"])
            t_hist.append(float(st["t"]))
            tot_hist.append(cur_burden)
            s_hist.append(float(st["S_burden"]))
            r_hist.append(float(st["R_burden"]))
            s_frac_hist.append(float(st["S_frac"]))
            r_frac_hist.append(float(st["R_frac"]))
            r_cons_hist.append(float(st["R_cons"]))

            if float(st["R_cons"]) > max_R_cons:
                max_R_cons = float(st["R_cons"])
            if float(st["R_cons"]) > 0.0:
                step_violation_count += 1
            if float(st["rel_mass_error_O2"]) > rel_err_O2_max:
                rel_err_O2_max = float(st["rel_mass_error_O2"])
            if float(st["rel_mass_error_drug"]) > rel_err_drug_max:
                rel_err_drug_max = float(st["rel_mass_error_drug"])
            if float(st["min_c"]) < min_c:
                min_c = float(st["min_c"])
            if float(st["min_p"]) < min_p:
                min_p = float(st["min_p"])
            nan_count_total += int(st["nan_count"])
            if float(st["z_inf_max"]) > z_inf_max:
                z_inf_max = float(st["z_inf_max"])

            if (not progressed) and cur_burden >= prog_thresh:
                progressed = True
                ttp = float(st["t"])
                s_frac_at_end_or_ttp = float(st["S_frac"])
                r_frac_at_end_or_ttp = float(st["R_frac"])
                n_cur = self.n_active
                snap_at_end_or_ttp = {
                    "x": self.x[:n_cur].copy(),
                    "w": self.w[:n_cur].copy(),
                    "clone_type": self.clone_type[:n_cur].copy(),
                    "t": float(self.t),
                }

        if not progressed:
            s_frac_at_end_or_ttp = s_frac_hist[-1]
            r_frac_at_end_or_ttp = r_frac_hist[-1]
            n_cur = self.n_active
            snap_at_end_or_ttp = {
                "x": self.x[:n_cur].copy(),
                "w": self.w[:n_cur].copy(),
                "clone_type": self.clone_type[:n_cur].copy(),
                "t": float(self.t),
            }

        assert snap_at_end_or_ttp is not None
        steps_to_ttp = max(1, int(round(ttp / dt_val)))
        return {
            "controller": controller_name,
            "seed": int(seed),
            "T_max": float(T_eff),
            "dt": float(dt_val),
            "B_0": float(B_0),
            "TTP": float(ttp),
            "progressed": bool(progressed),
            "cumulative_dose_total": float(cum_dose_total),
            "cumulative_dose_to_ttp": float(cum_dose_to_ttp),
            "mean_dose_rate_to_ttp": float(cum_dose_to_ttp / max(ttp, dt_val)),
            "on_duty_fraction_total": float(on_duty_steps_total / max(n_steps, 1)),
            "on_duty_fraction_to_ttp": float(on_duty_steps_to_ttp / float(steps_to_ttp)),
            "S_frac_at_end_or_ttp": float(s_frac_at_end_or_ttp),
            "R_frac_at_end_or_ttp": float(r_frac_at_end_or_ttp),
            "S_frac_time_mean": float(np.mean(s_frac_hist[1:]) if len(s_frac_hist) > 1 else s_frac_hist[0]),
            "R_frac_time_mean": float(np.mean(r_frac_hist[1:]) if len(r_frac_hist) > 1 else r_frac_hist[0]),
            "max_R_cons": float(max_R_cons),
            "R_cons_max": float(max_R_cons),
            "step_violation_fraction": float(step_violation_count / max(n_steps, 1)),
            "rel_mass_error_O2_max": float(rel_err_O2_max),
            "rel_mass_error_drug_max": float(rel_err_drug_max),
            "min_c": float(min_c),
            "min_p": float(min_p),
            "nan_count": int(nan_count_total),
            "z_inf_max": float(z_inf_max),
            "t_history": t_hist,
            "total_burden_history": tot_hist,
            "S_burden_history": s_hist,
            "R_burden_history": r_hist,
            "S_frac_history": s_frac_hist,
            "R_frac_history": r_frac_hist,
            "p_ext_history": p_ext_hist,
            "therapy_on_history": therapy_on_hist,
            "R_cons_history": r_cons_hist,
            "x": snap_at_end_or_ttp["x"],
            "w": snap_at_end_or_ttp["w"],
            "clone_type": snap_at_end_or_ttp["clone_type"],
            "snapshot_t": snap_at_end_or_ttp["t"],
        }
