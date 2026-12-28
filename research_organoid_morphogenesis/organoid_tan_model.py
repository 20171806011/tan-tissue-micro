"""3D Stem-Cell Organoid Self-Organization, Polarity-Driven Budding & Lumen Morphogenesis.

Implements SPEC sections 1, 2, and 3 for ``research_organoid_morphogenesis``:
- Windows Numba/PyTorch DLL guard (TBB with automatic workqueue fallback) and
  bytecode guard (``sys.dont_write_bytecode = True``)
- Developmental fate constants (LGR5_STEM=0, TRANSIT_AMPLIFYING=1,
  DIFFERENTIATED_EPITHELIAL=2) and valid regimes
- OrganoidSimConfig with strict validation
- OrganoidTANCell (exact P = 772 trainable params, 3,088 B FP32 < 3.5 KB,
  exp_euler dissipative latent ODE, P1-A 2-head metric band-pass temporal
  attention with O(1)-in-W parameter count, branchless FiLM LUT conditioning
  over K = 3 fates, physics-locked readouts, and organoid_biophysical preset)
- OrganoidNumpyWeights, extract_organoid_numpy_weights, forward_step_numpy,
  eval_organoid_micro_nb, and verify_pytorch_numba_parity (10-step FP64 + FP32
  parity < 1e-5 across mixed fates {0, 1, 2})
- compute_organoid_conservation_residual (3D FVM telescoping mass balance for
  O2 and Wnt, unconditional positivity, closed-form substep DMP bounds, rate
  bounds, mitosis biomass conservation, and finiteness)
- OrganoidState & Organoid3DSimulator with Numba @njit 3D kernels:
  27-bin CSR 3D cell list, differential adhesion + lumen hydrostatic pressure +
  apical-basal cortical tension + Wnt buckling protrusion, 3D finite-difference
  gradient & 8-corner trilinear CIC gather/splat (1/dx^3 volumetric density),
  adaptive 7-point 3D Patankar-IMEX RB-GS PDE solver, conservative mitosis,
  hypoxic lumen cavitation, surface niche retention, and 3D morphometrics.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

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
# Constants, Developmental Fates & Regimes
# ---------------------------------------------------------------------------

LGR5_STEM = 0
TRANSIT_AMPLIFYING = 1
DIFFERENTIATED_EPITHELIAL = 2
NUM_FATES = 3
FATE_NAMES: Tuple[str, ...] = (
    "Lgr5_Stem",
    "Transit_Amplifying",
    "Differentiated_Epithelial",
)

VALID_REGIMES: Tuple[str, ...] = (
    "uniform_wnt_cyst",
    "physiological_budding",
    "wnt_withdrawal_collapse",
)

DEFAULT_V_O2_CAP = 0.0045
DEFAULT_R_PROL_CAP = 0.70
DEFAULT_R_APOP_CAP = 0.50
DEFAULT_GAMMA_01_CAP = 0.40
DEFAULT_GAMMA_12_CAP = 0.45
DEFAULT_CHI_CAP = 0.15
DEFAULT_WINDOW_SIZE = 5

MASS_TOL = 1e-7
MITOSIS_TOL = 1e-12
RATE_TOL = 1e-12
GOLDEN_ANGLE_INV = 0.6180339887498949

ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Any], float, int]


def _build_26_unit_directions() -> np.ndarray:
    """Return the 26 uniform 3D lattice unit vectors (6 face + 12 edge + 8 corner)."""
    dirs: List[List[float]] = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                norm = math.sqrt(float(ix * ix + iy * iy + iz * iz))
                dirs.append([ix / norm, iy / norm, iz / norm])
    return np.ascontiguousarray(np.array(dirs, dtype=np.float64))


DIRS_26 = _build_26_unit_directions()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class OrganoidSimConfig:
    """Configuration for 3D stem-cell organoid self-organization & morphogenesis."""

    # Spatial domain & time discretization
    L: float = 1.0
    G: int = 32
    dt: float = 0.25
    M_pde: int = 4
    K_rb: int = 32
    K_rb_max: int = 512
    rb_tol: float = 1e-10
    M_mech: int = 2
    max_cells: int = 4096

    # Mechanics & Steinberg differential adhesion
    r_eq: float = 0.075
    r_cut: float = 0.125
    k_rep: float = 1.20
    mu_mech: float = 0.25
    eps_g: float = 0.05

    k_adh_ss: float = 0.030
    k_adh_tt: float = 0.050
    k_adh_dd: float = 0.085
    k_adh_st: float = 0.025
    k_adh_sd: float = 0.015
    k_adh_td: float = 0.032

    # Radial / apical-basal shell & crypt buckling mechanics
    R_base: float = 0.46
    R_max_target: float = 0.68
    k_lumen_pressure: float = 0.46
    k_cortical_tension: float = 0.48
    k_bud_protrusion: float = 0.34
    w_buckling: float = 0.26

    # PDE transport (3D CIC 1/dx^3 volumetric normalization)
    D_c: float = 0.030
    K_m: float = 0.15
    c_ext: float = 1.0
    gamma_0: float = 16.0
    rho_seal: float = 450.0

    D_w: float = 0.018
    lambda_w: float = 0.35
    V_w_uptake: float = 0.0015
    K_mw: float = 0.20
    s_w_niche: float = 0.030
    w_ext_cyst: float = 1.0
    w_ext_budding: float = 0.04
    w_ext_withdrawal: float = 0.0

    # Growth, hypoxic cavitation & division
    w_div: float = 0.85
    w_init: float = 0.65
    c_cavitation: float = 0.38
    eta_deb: float = 0.35
    lambda_clr: float = 0.45
    prune_mass_tol: float = 1e-3
    w_niche_thresh: float = 0.42

    # Micro-model dimensions & hard physics caps
    W: int = DEFAULT_WINDOW_SIZE
    window_size: int = DEFAULT_WINDOW_SIZE
    d_u: int = 4
    d_z: int = 4
    d_out: int = 6
    lambda_max: Optional[float] = 2.0
    V_O2_cap: float = DEFAULT_V_O2_CAP
    r_prol_cap: float = DEFAULT_R_PROL_CAP
    r_apop_cap: float = DEFAULT_R_APOP_CAP
    gamma_01_cap: float = DEFAULT_GAMMA_01_CAP
    gamma_12_cap: float = DEFAULT_GAMMA_12_CAP
    chi_cap: float = DEFAULT_CHI_CAP

    # Conservation tolerances
    mass_tol: float = MASS_TOL
    mitosis_tol: float = MITOSIS_TOL
    rate_tol: float = RATE_TOL

    def __post_init__(self) -> None:
        if int(self.G) < 8:
            raise ValueError(f"G must be >= 8, got {self.G}")
        if int(self.M_pde) < 1:
            raise ValueError(f"M_pde must be >= 1, got {self.M_pde}")
        if int(self.M_mech) < 1:
            raise ValueError(f"M_mech must be >= 1, got {self.M_mech}")
        if int(self.K_rb) < 8:
            raise ValueError(f"K_rb must be >= 8, got {self.K_rb}")
        if int(self.K_rb_max) < int(self.K_rb):
            raise ValueError(f"K_rb_max ({self.K_rb_max}) must be >= K_rb ({self.K_rb})")
        if not math.isfinite(float(self.rb_tol)) or float(self.rb_tol) <= 0.0:
            raise ValueError(f"rb_tol must be > 0, got {self.rb_tol}")
        if int(self.max_cells) < 16:
            raise ValueError(f"max_cells must be >= 16, got {self.max_cells}")
        if int(self.window_size) != DEFAULT_WINDOW_SIZE and int(self.W) == DEFAULT_WINDOW_SIZE:
            self.W = int(self.window_size)
        else:
            self.window_size = int(self.W)
        if int(self.W) < 1:
            raise ValueError(f"W must be >= 1, got {self.W}")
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

    def adhesion_matrix(self) -> np.ndarray:
        """Return symmetric 3x3 Steinberg differential adhesion matrix K_adh."""
        return np.array(
            [
                [self.k_adh_ss, self.k_adh_st, self.k_adh_sd],
                [self.k_adh_st, self.k_adh_tt, self.k_adh_td],
                [self.k_adh_sd, self.k_adh_td, self.k_adh_dd],
            ],
            dtype=np.float64,
        )


# ---------------------------------------------------------------------------
# Parameter & Latent Bound Helpers
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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
        return float(
            np.max(
                np.asarray(alpha_z, dtype=np.float64)
                / np.maximum(np.asarray(lam, dtype=np.float64), 1e-12)
            )
        )
    raise TypeError(f"Cannot compute latent_bound_Bz for {type(model_or_weights)!r}")


def _extract_model_cfg(
    cfg: Optional[Any],
    window_size: Optional[int] = None,
) -> Tuple[float, float, float, float, float, float, int, Optional[float]]:
    v_o2_cap = float(getattr(cfg, "V_O2_cap", DEFAULT_V_O2_CAP)) if cfg is not None else DEFAULT_V_O2_CAP
    r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
    r_apop_cap = float(getattr(cfg, "r_apop_cap", DEFAULT_R_APOP_CAP)) if cfg is not None else DEFAULT_R_APOP_CAP
    gamma_01_cap = float(getattr(cfg, "gamma_01_cap", DEFAULT_GAMMA_01_CAP)) if cfg is not None else DEFAULT_GAMMA_01_CAP
    gamma_12_cap = float(getattr(cfg, "gamma_12_cap", DEFAULT_GAMMA_12_CAP)) if cfg is not None else DEFAULT_GAMMA_12_CAP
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
    return v_o2_cap, r_prol_cap, r_apop_cap, gamma_01_cap, gamma_12_cap, chi_cap, w, lmax


# ---------------------------------------------------------------------------
# OrganoidTANCell (Exact P = 772 trainable parameters, 3,088 B < 3.5 KB)
# ---------------------------------------------------------------------------


class OrganoidTANCell(nn.Module):
    """Physics-locked 772-param 3D Organoid TAN-Cell with branchless FiLM.

    Sensory input ``u = [w_loc, c_loc, rho_loc, ||grad_w||_2]`` (d_u = 4).
    Latent state ``z = [z_wnt, z_o2, z_mech, z_fate]`` (d_z = 4).
    Developmental fate ``cell_fate`` in ``{0: Lgr5_Stem, 1: Transit_Amplifying,
    2: Differentiated_Epithelial}``.
    Readouts: ``V_O2``, ``r_prol``, ``r_apop``, ``gamma_01``, ``gamma_12``, ``chi``.
    """

    model_name = "ORGANOID_TAN"

    def __init__(
        self,
        cfg: Optional[OrganoidSimConfig] = None,
        use_metric_bandpass: bool = True,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        init_preset: str = "organoid_biophysical",
        window_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if init_preset not in ("organoid_biophysical", "random"):
            raise ValueError(
                f"Unsupported init_preset={init_preset!r}; expected 'organoid_biophysical' or 'random'."
            )
        if latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )

        (
            self.V_O2_cap,
            self.r_prol_cap,
            self.r_apop_cap,
            self.gamma_01_cap,
            self.gamma_12_cap,
            self.chi_cap,
            self.window_size,
            cfg_lmax,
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
        self.d_out = 6
        self.n_heads = 2
        self.d_v = 2
        self.d_c = 4
        self.h_state = 16
        self.h_ro = 12
        self.n_fates = NUM_FATES

        # Stage 1: Rectified Surprise Gate (4 params)
        self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.0))

        # Stage 2: P1-A 2-Head 1D Metric Band-Pass Temporal Attention (50 params, O(1)-in-W)
        self.q_projs = nn.ModuleList([nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)])
        self.k_projs = nn.ModuleList([nn.Linear(self.d_u, 1) for _ in range(self.n_heads)])
        self.v_projs = nn.ModuleList([nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)])
        self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 1.5))

        # Stage 3: Bias-Free Surprise-Modulated Context Injection (16 params)
        self.W_s = nn.Linear(self.d_u, self.d_c, bias=False)

        # Stage 4: Branchless FiLM-Conditioned Dissipative Latent ODE (444 params)
        self.state_mlp_in = nn.Linear(16, self.h_state)
        self.state_mlp_out = nn.Linear(self.h_state, self.d_z)
        self.alpha_z_raw = nn.Parameter(torch.zeros(self.d_z))
        self.lambda_raw = nn.Parameter(torch.full((self.d_z,), -0.6))
        self.film_gamma_state_raw = nn.Parameter(torch.zeros((self.n_fates, self.h_state)))
        self.film_beta_state_raw = nn.Parameter(torch.zeros((self.n_fates, self.h_state)))

        # Stage 5: Branchless FiLM-Conditioned Physics-Locked Readout (258 params)
        self.ro_in = nn.Linear(self.d_z + self.d_u, self.h_ro)
        self.ro_out = nn.Linear(self.h_ro, self.d_out)
        self.film_gamma_ro_raw = nn.Parameter(torch.zeros((self.n_fates, self.h_ro)))
        self.film_beta_ro_raw = nn.Parameter(torch.zeros((self.n_fates, self.h_ro)))

        if self.init_preset == "organoid_biophysical":
            self._apply_organoid_biophysical_preset()
        else:
            self._apply_random_init()

    def _apply_random_init(self) -> None:
        with torch.no_grad():
            for proj in (*self.q_projs, *self.k_projs, *self.v_projs):
                proj.weight.mul_(1.0)
            self.W_s.weight.mul_(1.2)
            self.state_mlp_in.weight.mul_(1.1)
            self.state_mlp_out.weight.mul_(1.1)
            self.ro_in.weight.mul_(1.0)
            self.ro_out.bias.copy_(torch.tensor([-0.5, -0.5, -2.0, -1.5, -1.5, 0.0]))

    def _apply_organoid_biophysical_preset(self) -> None:
        """Deterministic analytical preset with bounded parameters (|w|<=3.5, |b|<=3.0).

        Biological cue separation:
        - r_apop is driven by hypoxia (c < c_cavitation) + high crowding (rho_loc),
          decoupled from high Wnt so uniform_wnt_cyst still undergoes central lumen cavitation.
        - High Wnt + normoxia elevates r_prol and suppresses gamma_01/gamma_12 in bud tips.
        - Wnt depletion elevates gamma_01 and gamma_12 while suppressing r_prol without
          triggering wholesale apoptosis in normoxic outer cells.
        - Branchless FiLM across fates {0: Lgr5_Stem, 1: Transit_Amplifying, 2: Differentiated}.
        """
        with torch.no_grad():
            # Stage 1: Surprise gate threshold eps ~ 0.0486
            self.eps_raw.fill_(-3.0)

            # Stage 2: 2-Head P1-A Attention (gamma ~ 1.70)
            self.gamma_raw.fill_(1.5)

            # Head 0: Wnt morphogen & Wnt gradient history (w, ||grad_w||)
            # zu = [0:z_wnt, 1:z_o2, 2:z_mech, 3:z_fate, 4:w, 5:c, 6:rho_loc, 7:grad_w]
            self.q_projs[0].weight.copy_(
                torch.tensor([[0.30, 0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.35]])
            )
            self.q_projs[0].bias.zero_()
            self.k_projs[0].weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.35]]))
            self.k_projs[0].bias.zero_()
            self.v_projs[0].weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            )
            self.v_projs[0].bias.zero_()

            # Head 1: Oxygen & crowding history (c, rho_loc)
            self.q_projs[1].weight.copy_(
                torch.tensor([[0.0, 0.30, 0.25, 0.0, 0.0, 1.0, -0.5, 0.0]])
            )
            self.q_projs[1].bias.zero_()
            self.k_projs[1].weight.copy_(torch.tensor([[0.0, 1.0, -0.5, 0.0]]))
            self.k_projs[1].bias.zero_()
            self.v_projs[1].weight.copy_(
                torch.tensor(
                    [
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ]
                )
            )
            self.v_projs[1].bias.zero_()

            # Stage 3: Bias-free surprise modulation W_s (4 x 4)
            self.W_s.weight.copy_(
                torch.tensor(
                    [
                        [1.4, 0.0, 0.0, 0.4],
                        [0.0, 0.0, 0.0, 1.2],
                        [0.0, 1.2, -0.4, 0.0],
                        [0.0, -0.4, 1.4, 0.0],
                    ]
                )
            )

            # Stage 4: Dissipative Latent ODE (16 -> 16 -> 4)
            # e = [0:w, 1:c, 2:rho, 3:gw, 4:C0(w), 5:C1(gw), 6:C2(c), 7:C3(rho),
            #      8:as0, 9:as1, 10:as2, 11:as3, 12:z_wnt, 13:z_o2, 14:z_mech, 15:z_fate]
            self.alpha_z_raw.copy_(torch.tensor([0.20, 0.20, 0.15, 0.25]))
            self.lambda_raw.copy_(torch.tensor([-0.60, -0.60, -0.50, -0.35]))

            s0_w = torch.zeros((16, 16))
            s0_b = torch.zeros(16)
            s1_w = torch.zeros((4, 16))
            s1_b = torch.zeros(4)

            # z0 (z_wnt): Wnt niche memory
            s0_w[0, 0] = 2.4
            s0_w[0, 4] = 0.8
            s0_w[0, 8] = 0.4
            s0_b[0] = -0.70
            s0_w[1, 0] = 1.6
            s0_w[1, 12] = 0.35
            s0_b[1] = -0.40
            s1_w[0, 0] = 0.85
            s1_w[0, 1] = 0.40

            # z1 (z_o2): Hypoxia memory (high when c is low)
            s0_w[2, 1] = -2.4
            s0_w[2, 6] = -0.8
            s0_w[2, 10] = -0.3
            s0_b[2] = 1.05
            s0_w[3, 1] = -1.4
            s0_w[3, 13] = 0.30
            s0_b[3] = 0.55
            s1_w[1, 2] = 0.85
            s1_w[1, 3] = 0.40

            # z2 (z_mech): Mechanical crowding/compression memory (calibrated for rho_loc in [0.01, 0.25])
            s0_w[4, 2] = 3.5
            s0_w[4, 7] = 2.0
            s0_w[4, 11] = 0.5
            s0_b[4] = -0.12
            s0_w[5, 2] = 3.0
            s0_w[5, 14] = 0.35
            s0_b[5] = -0.10
            s1_w[2, 4] = 0.85
            s1_w[2, 5] = 0.40

            # z3 (z_fate): Developmental stem-vs-differentiated vigor memory
            s0_w[6, 0] = 2.0
            s0_w[6, 1] = 1.2
            s0_w[6, 2] = -2.0
            s0_b[6] = -1.10
            s0_w[7, 4] = 1.4
            s0_w[7, 5] = 0.8
            s0_w[7, 15] = 0.35
            s0_b[7] = -0.60
            s1_w[3, 6] = 0.85
            s1_w[3, 7] = 0.45

            # Remaining hidden channels 8..11: auxiliary normoxic survival & gradient sense
            s0_w[8, 1] = 1.8
            s0_b[8] = -0.70
            s0_w[9, 3] = 1.5
            s0_b[9] = -0.35
            s1_w[0, 9] = 0.25
            s1_w[3, 8] = 0.25

            self.state_mlp_in.weight.copy_(s0_w)
            self.state_mlp_in.bias.copy_(s0_b)
            self.state_mlp_out.weight.copy_(s1_w)
            self.state_mlp_out.bias.copy_(s1_b)

            # Branchless FiLM for Stage 4 over 3 fates
            self.film_gamma_state_raw.zero_()
            self.film_beta_state_raw.zero_()
            # Fate 0 (Stem): heightened Wnt & fate vigor response
            self.film_gamma_state_raw[0, 0] = 0.6
            self.film_gamma_state_raw[0, 6] = 0.5
            self.film_beta_state_raw[0, 6] = 0.15
            # Fate 1 (TA): balanced response
            self.film_gamma_state_raw[1, 0] = 0.1
            self.film_beta_state_raw[1, 6] = -0.05
            # Fate 2 (Differentiated): attenuated Wnt/stem memory, stabilized structural state
            self.film_gamma_state_raw[2, 0] = -0.8
            self.film_gamma_state_raw[2, 6] = -0.9
            self.film_beta_state_raw[2, 6] = -0.35

            # Stage 5: Physics-Locked Readout (8 -> 12 -> 6)
            # Input: [0:z_wnt, 1:z_o2, 2:z_mech, 3:z_fate, 4:w_loc, 5:c_loc, 6:rho_loc, 7:grad_w]
            ro0_w = torch.zeros((12, 8))
            ro0_b = torch.zeros(12)

            # h0: Normoxic drive (sigmoid transition around c ~ 0.48)
            ro0_w[0, 5] = 3.4
            ro0_w[0, 1] = -0.4
            ro0_b[0] = -1.60

            # h1: Hypoxic cavitation stress (active when c < c_cavitation=0.38, decoupled from Wnt)
            ro0_w[1, 5] = -3.4
            ro0_w[1, 1] = 0.55
            ro0_b[1] = 1.45

            # h2: High Wnt niche signal (active when w > 0.42)
            ro0_w[2, 4] = 3.4
            ro0_w[2, 0] = 0.55
            ro0_b[2] = -1.35

            # h3: Wnt depletion signal (active when w -> 0)
            ro0_w[3, 4] = -3.4
            ro0_w[3, 0] = -0.50
            ro0_b[3] = 0.95

            # h4: Convex bud-tip expansion (low rho_loc + steep Wnt gradient > 0.50)
            ro0_w[4, 6] = -3.5
            ro0_w[4, 2] = -0.50
            ro0_w[4, 7] = 1.50
            ro0_b[4] = -0.75

            # h5: Crowding compression / contact inhibition (active for rho_loc >= 0.03)
            ro0_w[5, 6] = 3.5
            ro0_w[5, 2] = 1.80
            ro0_b[5] = -0.12

            # h6: Proliferative Wnt + O2 + stem vigor synergy
            ro0_w[6, 4] = 2.0
            ro0_w[6, 5] = 1.8
            ro0_w[6, 3] = 0.6
            ro0_b[6] = -1.70

            # h7: Normoxic epithelial survival gate (suppresses apoptosis in normoxic outer shell)
            ro0_w[7, 5] = 3.0
            ro0_w[7, 6] = -1.0
            ro0_b[7] = -1.05

            # h8: Normoxic differentiation drive (normoxia + depleted Wnt)
            ro0_w[8, 4] = -3.0
            ro0_w[8, 5] = 1.6
            ro0_w[8, 0] = -0.45
            ro0_b[8] = 0.10

            # h9: Moderate Wnt basal maintenance (for TA cells)
            ro0_w[9, 4] = 2.2
            ro0_w[9, 5] = 1.4
            ro0_b[9] = -0.95

            # h10: Gradient chemotaxis drive
            ro0_w[10, 7] = 2.5
            ro0_w[10, 4] = 0.8
            ro0_b[10] = -0.25

            # h11: Hypoxic metabolic throttle
            ro0_w[11, 5] = 2.6
            ro0_b[11] = -0.60

            ro1_w = torch.zeros((6, 12))
            ro1_b = torch.zeros(6)

            # Out 0: V_O2 (cap=0.0045) -> high in normoxia/dense tissue to drive core hypoxia
            ro1_w[0, 0] = 1.60
            ro1_w[0, 11] = 0.90
            ro1_w[0, 5] = 0.55
            ro1_b[0] = 0.90

            # Out 1: r_prol (cap=0.70) -> cyst ~0.075 (hollow shell), budding tip ~0.24, withdrawal < 0.02
            ro1_w[1, 0] = 0.22
            ro1_w[1, 2] = 0.22
            ro1_w[1, 6] = 0.22
            ro1_w[1, 4] = 1.10
            ro1_w[1, 5] = -0.85
            ro1_w[1, 1] = -0.22
            ro1_w[1, 3] = -0.22
            ro1_b[1] = -2.85

            # Out 2: r_apop (cap=0.50) -> DECOUPLED from Wnt; high under hypoxia (h1) + core crowding (h5), low in normoxic shell (h7)
            ro1_w[2, 1] = 3.10
            ro1_w[2, 5] = 1.05
            ro1_w[2, 7] = -1.80
            ro1_w[2, 0] = -1.15
            ro1_b[2] = -1.45

            # Out 3: gamma_01 (cap=0.40) -> suppressed by high Wnt (h2), elevated when Wnt is depleted (h3, h8)
            ro1_w[3, 2] = -2.25
            ro1_w[3, 3] = 1.85
            ro1_w[3, 8] = 1.25
            ro1_w[3, 4] = -0.35
            ro1_b[3] = -0.75

            # Out 4: gamma_12 (cap=0.45) -> suppressed by high Wnt (h2), elevated when Wnt is depleted (h3, h8)
            ro1_w[4, 2] = -2.10
            ro1_w[4, 3] = 1.20
            ro1_w[4, 8] = 0.95
            ro1_w[4, 9] = -0.55
            ro1_b[4] = -1.10

            # Out 5: chi (cap=0.15, tanh) -> gentle positive Wnt chemotaxis
            ro1_w[5, 10] = 0.45
            ro1_w[5, 2] = 0.15
            ro1_b[5] = 0.05

            self.ro_in.weight.copy_(ro0_w)
            self.ro_in.bias.copy_(ro0_b)
            self.ro_out.weight.copy_(ro1_w)
            self.ro_out.bias.copy_(ro1_b)

            # Branchless FiLM LUT for Stage 5 across K=3 fates
            # {0: Lgr5_Stem, 1: Transit_Amplifying, 2: Differentiated_Epithelial}
            self.film_gamma_ro_raw.zero_()
            self.film_beta_ro_raw.zero_()

            # Fate 0 (Lgr5_Stem): strong Wnt proliferative coupling, fast gamma_01 when Wnt drops
            self.film_gamma_ro_raw[0, 2] = 0.55
            self.film_gamma_ro_raw[0, 6] = 0.50
            self.film_beta_ro_raw[0, 6] = 0.10

            # Fate 1 (Transit_Amplifying): baseline normoxic proliferation, steady differentiation away from Wnt
            self.film_gamma_ro_raw[1, 9] = 0.45
            self.film_beta_ro_raw[1, 6] = 0.25
            self.film_beta_ro_raw[1, 8] = 0.12

            # Fate 2 (Differentiated_Epithelial): proliferation strongly suppressed, stable normoxic survival
            self.film_gamma_ro_raw[2, 2] = -1.20
            self.film_gamma_ro_raw[2, 6] = -1.50
            self.film_beta_ro_raw[2, 6] = -0.55
            self.film_beta_ro_raw[2, 0] = -0.25
            self.film_beta_ro_raw[2, 7] = 0.35
            self.film_gamma_ro_raw[2, 10] = -1.20

    def parameter_breakdown(self) -> Dict[str, Any]:
        """Return exact per-stage parameter breakdown, byte footprint, and O(1)-in-W flag."""
        p_eps = int(self.eps_raw.numel())
        p_q = sum(p.numel() for m in self.q_projs for p in m.parameters() if p.requires_grad)
        p_k = sum(p.numel() for m in self.k_projs for p in m.parameters() if p.requires_grad)
        p_v = sum(p.numel() for m in self.v_projs for p in m.parameters() if p.requires_grad)
        p_gamma = int(self.gamma_raw.numel())
        p_attn = int(p_q + p_k + p_v + p_gamma)
        p_ws = sum(p.numel() for p in self.W_s.parameters() if p.requires_grad)
        p_state_mlp = (
            sum(p.numel() for p in self.state_mlp_in.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.state_mlp_out.parameters() if p.requires_grad)
        )
        p_rates = int(self.alpha_z_raw.numel() + self.lambda_raw.numel())
        p_film_state = int(self.film_gamma_state_raw.numel() + self.film_beta_state_raw.numel())
        p_latent = int(p_state_mlp + p_rates + p_film_state)
        p_ro_mlp = (
            sum(p.numel() for p in self.ro_in.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.ro_out.parameters() if p.requires_grad)
        )
        p_film_ro = int(self.film_gamma_ro_raw.numel() + self.film_beta_ro_raw.numel())
        p_readout = int(p_ro_mlp + p_film_ro)
        total = int(p_eps + p_attn + p_ws + p_latent + p_readout)
        fp32_bytes = total * 4
        return {
            "stage1_surprise_gate": p_eps,
            "stage2_attention": p_attn,
            "stage2_q": int(p_q),
            "stage2_k": int(p_k),
            "stage2_v": int(p_v),
            "stage2_gamma": p_gamma,
            "stage3_surprise_mod": int(p_ws),
            "stage4_latent_ode": p_latent,
            "stage4_mlp": int(p_state_mlp),
            "stage4_rates": p_rates,
            "stage4_film": p_film_state,
            "stage5_readout": p_readout,
            "stage5_mlp": int(p_ro_mlp),
            "stage5_film": p_film_ro,
            "total_params": total,
            "fp32_bytes": int(fp32_bytes),
            "fp32_kb": float(fp32_bytes / 1024.0),
            "o1_in_W": True,
        }

    def forward_step(
        self,
        u: Tensor,
        z: Tensor,
        H: Tensor,
        cell_fate: Tensor,
        dt: float,
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Execute one physics-locked, strictly branchless FiLM step for a batch of cells."""
        ct = cell_fate.long()

        # Shift history buffer: H_next = [H[:, 1:, :], u[:, None, :]]
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # Stage 1: Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # Stage 2: P1-A 2-Head 1D Metric Band-Pass Temporal Attention
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(self.gamma_raw)
        c_heads: List[Tensor] = []
        for m in range(self.n_heads):
            q_m = self.q_projs[m](zu)                  # [N, 1]
            k_m = self.k_projs[m](H_next).squeeze(-1)  # [N, W]
            v_m = self.v_projs[m](H_next)              # [N, W, 2]
            if self.use_metric_bandpass:
                logits_m = -gamma[m] * (q_m - k_m).pow(2)
            else:
                logits_m = gamma[m] * (q_m * k_m)
            alpha_m = torch.softmax(logits_m, dim=-1)
            c_m = torch.bmm(alpha_m.unsqueeze(1), v_m).squeeze(1)
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)  # [N, 4]

        # Stage 3: Bias-Free Surprise Modulation
        A_surp = torch.tanh(self.W_s(S)) * C

        # Stage 4: Branchless FiLM-Conditioned Dissipative Latent ODE (pure table lookup on ct)
        gamma_state = 1.0 + 0.65 * torch.tanh(self.film_gamma_state_raw[ct])
        beta_state = 0.65 * torch.tanh(self.film_beta_state_raw[ct])
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [N, 16]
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

        # Stage 5: Branchless FiLM-Conditioned Physics-Locked Readout (pure table lookup on ct)
        gamma_ro = 1.0 + 0.65 * torch.tanh(self.film_gamma_ro_raw[ct])
        beta_ro = 0.65 * torch.tanh(self.film_beta_ro_raw[ct])
        h_r = gamma_ro * torch.tanh(self.ro_in(torch.cat([z_next, u], dim=-1))) + beta_ro
        logits = self.ro_out(h_r)

        V_O2 = self.V_O2_cap * torch.sigmoid(logits[:, 0])
        r_prol = self.r_prol_cap * torch.sigmoid(logits[:, 1])
        r_apop = self.r_apop_cap * torch.sigmoid(logits[:, 2])
        gamma_01 = self.gamma_01_cap * torch.sigmoid(logits[:, 3])
        gamma_12 = self.gamma_12_cap * torch.sigmoid(logits[:, 4])
        chi = self.chi_cap * torch.tanh(logits[:, 5])

        return z_next, H_next, {
            "V_O2": V_O2,
            "r_prol": r_prol,
            "r_apop": r_apop,
            "gamma_01": gamma_01,
            "gamma_12": gamma_12,
            "chi": chi,
        }


# ---------------------------------------------------------------------------
# NumPy Weight Extraction & Parity Reference
# ---------------------------------------------------------------------------


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -60.0, 30.0))))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


@dataclass
class OrganoidNumpyWeights:
    """Frozen contiguous NumPy weights extracted from OrganoidTANCell."""

    use_metric_bandpass: bool
    window_size: int
    V_O2_cap: float
    r_prol_cap: float
    r_apop_cap: float
    gamma_01_cap: float
    gamma_12_cap: float
    chi_cap: float

    eps: np.ndarray               # [4]
    gamma: np.ndarray             # [2]
    q_w0: np.ndarray              # [8]
    q_b0: float
    q_w1: np.ndarray              # [8]
    q_b1: float
    k_w0: np.ndarray              # [4]
    k_b0: float
    k_w1: np.ndarray              # [4]
    k_b1: float
    v_w0: np.ndarray              # [2, 4]
    v_b0: np.ndarray              # [2]
    v_w1: np.ndarray              # [2, 4]
    v_b1: np.ndarray              # [2]
    W_s: np.ndarray               # [4, 4]
    state_w0: np.ndarray          # [16, 16]
    state_b0: np.ndarray          # [16]
    state_w1: np.ndarray          # [4, 16]
    state_b1: np.ndarray          # [4]
    alpha_z: np.ndarray           # [4]
    lam: np.ndarray               # [4]
    film_gamma_state: np.ndarray  # [3, 16]
    film_beta_state: np.ndarray   # [3, 16]
    ro_w0: np.ndarray             # [12, 8]
    ro_b0: np.ndarray             # [12]
    ro_w1: np.ndarray             # [6, 12]
    ro_b1: np.ndarray             # [6]
    film_gamma_ro: np.ndarray     # [3, 12]
    film_beta_ro: np.ndarray      # [3, 12]
    latent_integrator: str = "exp_euler"
    lambda_max: Optional[float] = 2.0


def extract_organoid_numpy_weights(
    model: OrganoidTANCell,
    dtype: Any = np.float64,
) -> OrganoidNumpyWeights:
    """Extract contiguous NumPy arrays from OrganoidTANCell."""
    np_dtype = np.dtype(dtype)

    def _arr(t: Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().cpu().numpy().astype(np_dtype, copy=True))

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

    return OrganoidNumpyWeights(
        use_metric_bandpass=use_metric,
        window_size=int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE)),
        V_O2_cap=float(model.V_O2_cap),
        r_prol_cap=float(model.r_prol_cap),
        r_apop_cap=float(model.r_apop_cap),
        gamma_01_cap=float(model.gamma_01_cap),
        gamma_12_cap=float(model.gamma_12_cap),
        chi_cap=float(model.chi_cap),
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


def forward_step_numpy(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_fate: np.ndarray,
    weights: OrganoidNumpyWeights,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Reference float64 NumPy forward_step matching PyTorch & Numba kernels."""
    u64 = np.asarray(u, dtype=np.float64)
    z64 = np.asarray(z, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    ct = np.asarray(cell_fate, dtype=np.int64).reshape(-1)
    H_next = np.concatenate([H64[:, 1:, :], u64[:, None, :]], axis=1)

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

    v_o2 = weights.V_O2_cap * _sigmoid_np(logits[:, 0])
    r_prol = weights.r_prol_cap * _sigmoid_np(logits[:, 1])
    r_apop = weights.r_apop_cap * _sigmoid_np(logits[:, 2])
    gamma_01 = weights.gamma_01_cap * _sigmoid_np(logits[:, 3])
    gamma_12 = weights.gamma_12_cap * _sigmoid_np(logits[:, 4])
    chi = weights.chi_cap * np.tanh(logits[:, 5])

    return z_next, H_next, {
        "V_O2": v_o2,
        "r_prol": r_prol,
        "r_apop": r_apop,
        "gamma_01": gamma_01,
        "gamma_12": gamma_12,
        "chi": chi,
    }


# ---------------------------------------------------------------------------
# Numba @njit Micro-Kernel (Strictly Branchless on cell_fate)
# ---------------------------------------------------------------------------


@njit(inline="always")
def _sigmoid_nb(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit
def _organoid_micro_step_nb(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_fate: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    V_O2_cap: float,
    r_prol_cap: float,
    r_apop_cap: float,
    gamma_01_cap: float,
    gamma_12_cap: float,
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
    r_apop_out: np.ndarray,
    gamma_01_out: np.ndarray,
    gamma_12_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Strictly branchless FiLM OrganoidTANCell forward step across fates {0, 1, 2}."""
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 32 if W < 32 else W
    l0 = np.empty(buf_w, dtype=np.float64)
    l1 = np.empty(buf_w, dtype=np.float64)

    for i in range(n):
        ct = cell_fate[i]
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
        for t_idx in range(W):
            if t_idx < W - 1:
                h0 = H[i, t_idx + 1, 0]
                h1 = H[i, t_idx + 1, 1]
                h2 = H[i, t_idx + 1, 2]
                h3 = H[i, t_idx + 1, 3]
            else:
                h0 = u0
                h1 = u1
                h2 = u2
                h3 = u3
            H_next[i, t_idx, 0] = h0
            H_next[i, t_idx, 1] = h1
            H_next[i, t_idx, 2] = h2
            H_next[i, t_idx, 3] = h3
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
        for t_idx in range(W):
            h0 = H_next[i, t_idx, 0]
            h1 = H_next[i, t_idx, 1]
            h2 = H_next[i, t_idx, 2]
            h3 = H_next[i, t_idx, 3]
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
            l0[t_idx] = val0
            l1[t_idx] = val1
            if val0 > max0:
                max0 = val0
            if val1 > max1:
                max1 = val1

        sum_e0 = 0.0
        sum_e1 = 0.0
        for t_idx in range(W):
            e0 = math.exp(l0[t_idx] - max0)
            e1 = math.exp(l1[t_idx] - max1)
            l0[t_idx] = e0
            l1[t_idx] = e1
            sum_e0 += e0
            sum_e1 += e1

        inv_se0 = 1.0 / sum_e0
        inv_se1 = 1.0 / sum_e1
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        for t_idx in range(W):
            a0 = l0[t_idx] * inv_se0
            a1 = l1[t_idx] * inv_se1
            h0 = H_next[i, t_idx, 0]
            h1 = H_next[i, t_idx, 1]
            h2 = H_next[i, t_idx, 2]
            h3 = H_next[i, t_idx, 3]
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
        lo4 = ro_b1[4]
        lo5 = ro_b1[5]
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
            lo4 += ro_w1[4, h] * act
            lo5 += ro_w1[5, h] * act

        V_O2_out[i] = V_O2_cap * _sigmoid_nb(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid_nb(lo1)
        r_apop_out[i] = r_apop_cap * _sigmoid_nb(lo2)
        gamma_01_out[i] = gamma_01_cap * _sigmoid_nb(lo3)
        gamma_12_out[i] = gamma_12_cap * _sigmoid_nb(lo4)
        chi_out[i] = chi_cap * math.tanh(lo5)


def _run_organoid_micro_nb_inplace(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_fate: np.ndarray,
    n: int,
    dt: float,
    weights: OrganoidNumpyWeights,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_apop_out: np.ndarray,
    gamma_01_out: np.ndarray,
    gamma_12_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    if n <= 0:
        return
    W = int(weights.window_size)
    use_exp_euler = weights.latent_integrator == "exp_euler"
    _organoid_micro_step_nb(
        u, z, H, cell_fate, n, W, float(dt),
        bool(weights.use_metric_bandpass), use_exp_euler,
        float(weights.V_O2_cap), float(weights.r_prol_cap), float(weights.r_apop_cap),
        float(weights.gamma_01_cap), float(weights.gamma_12_cap), float(weights.chi_cap),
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
        V_O2_out, r_prol_out, r_apop_out, gamma_01_out, gamma_12_out, chi_out,
    )


def eval_organoid_micro_nb(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_fate: np.ndarray,
    weights: OrganoidNumpyWeights,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Standalone Numba @njit micro-step helper matching PyTorch & forward_step_numpy."""
    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    H_arr = np.ascontiguousarray(H, dtype=np.float64)
    ct_arr = np.ascontiguousarray(cell_fate, dtype=np.int64).reshape(-1)
    n = int(u_arr.shape[0])
    z_next = np.empty_like(z_arr)
    H_next = np.empty_like(H_arr)
    vo2 = np.empty((n,), dtype=np.float64)
    rp = np.empty((n,), dtype=np.float64)
    ra = np.empty((n,), dtype=np.float64)
    g01 = np.empty((n,), dtype=np.float64)
    g12 = np.empty((n,), dtype=np.float64)
    ch = np.empty((n,), dtype=np.float64)
    _run_organoid_micro_nb_inplace(
        u_arr, z_arr, H_arr, ct_arr, n, float(dt), weights,
        z_next, H_next, vo2, rp, ra, g01, g12, ch,
    )
    return z_next, H_next, {
        "V_O2": vo2,
        "r_prol": rp,
        "r_apop": ra,
        "gamma_01": g01,
        "gamma_12": g12,
        "chi": ch,
    }


def verify_pytorch_numba_parity(
    model: OrganoidTANCell,
    n_cells: int = 64,
    n_steps: int = 10,
    dt: float = 0.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify 10-step autoregressive parity (< 1e-5) in FP64 and FP32 across fates {0, 1, 2}."""
    rng = np.random.default_rng(int(seed))
    W = int(getattr(model, "window_size", DEFAULT_WINDOW_SIZE))
    n = int(n_cells)
    fate_np = np.arange(n, dtype=np.int64) % NUM_FATES
    rng.shuffle(fate_np)

    u_seq = np.stack(
        [
            np.column_stack(
                [
                    rng.uniform(0.0, 1.2, size=n),
                    rng.uniform(0.05, 1.0, size=n),
                    rng.uniform(0.0, 0.6, size=n),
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
        weights = extract_organoid_numpy_weights(m_copy, dtype=np.float64)

        z_pt = torch.tensor(z0_np, dtype=torch_dtype)
        H_pt = torch.tensor(H0_np, dtype=torch_dtype)
        ct_pt = torch.tensor(fate_np, dtype=torch.long)

        z_nb = z0_np.astype(np_dtype).astype(np.float64)
        H_nb = H0_np.astype(np_dtype).astype(np.float64)

        max_z = 0.0
        max_H = 0.0
        max_vo2 = 0.0
        max_rp = 0.0
        max_ra = 0.0
        max_g01 = 0.0
        max_g12 = 0.0
        max_chi = 0.0

        with torch.no_grad():
            for t in range(int(n_steps)):
                u_t_np = u_seq[t].astype(np_dtype).astype(np.float64)
                u_t_pt = torch.tensor(u_seq[t], dtype=torch_dtype)
                z_pt, H_pt, out_pt = m_copy.forward_step(u_t_pt, z_pt, H_pt, ct_pt, float(dt))
                z_nb, H_nb, out_nb = eval_organoid_micro_nb(u_t_np, z_nb, H_nb, fate_np, weights, float(dt))

                max_z = max(max_z, float(np.max(np.abs(z_pt.cpu().numpy().astype(np.float64) - z_nb))))
                max_H = max(max_H, float(np.max(np.abs(H_pt.cpu().numpy().astype(np.float64) - H_nb))))
                max_vo2 = max(max_vo2, float(np.max(np.abs(out_pt["V_O2"].cpu().numpy().astype(np.float64) - out_nb["V_O2"]))))
                max_rp = max(max_rp, float(np.max(np.abs(out_pt["r_prol"].cpu().numpy().astype(np.float64) - out_nb["r_prol"]))))
                max_ra = max(max_ra, float(np.max(np.abs(out_pt["r_apop"].cpu().numpy().astype(np.float64) - out_nb["r_apop"]))))
                max_g01 = max(max_g01, float(np.max(np.abs(out_pt["gamma_01"].cpu().numpy().astype(np.float64) - out_nb["gamma_01"]))))
                max_g12 = max(max_g12, float(np.max(np.abs(out_pt["gamma_12"].cpu().numpy().astype(np.float64) - out_nb["gamma_12"]))))
                max_chi = max(max_chi, float(np.max(np.abs(out_pt["chi"].cpu().numpy().astype(np.float64) - out_nb["chi"]))))

        overall = max(max_z, max_H, max_vo2, max_rp, max_ra, max_g01, max_g12, max_chi)
        return {
            "max_abs_diff": float(overall),
            "z_max_diff": float(max_z),
            "H_max_diff": float(max_H),
            "V_O2_max_diff": float(max_vo2),
            "r_prol_max_diff": float(max_rp),
            "r_apop_max_diff": float(max_ra),
            "gamma_01_max_diff": float(max_g01),
            "gamma_12_max_diff": float(max_g12),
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
        "fp64_detail": fp64_res,
        "fp32_detail": fp32_res,
    }


# ---------------------------------------------------------------------------
# 3D Spatial Cell-List, Mechanics, CIC Gather/Splat & Patankar-IMEX PDE Kernels
# ---------------------------------------------------------------------------


@njit
def _build_cell_list_3d(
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
    """O(N) 3D CSR spatial binning over n_bins_x^3 bins."""
    n_bins = n_bins_x * n_bins_x * n_bins_x
    for b in range(n_bins):
        bin_counts[b] = 0
        bin_cursor[b] = 0

    nbx2 = n_bins_x * n_bins_x
    for i in range(n):
        bx = int(math.floor((x[i, 0] + L) * inv_h_bin))
        by = int(math.floor((x[i, 1] + L) * inv_h_bin))
        bz = int(math.floor((x[i, 2] + L) * inv_h_bin))
        if bx < 0:
            bx = 0
        elif bx >= n_bins_x:
            bx = n_bins_x - 1
        if by < 0:
            by = 0
        elif by >= n_bins_x:
            by = n_bins_x - 1
        if bz < 0:
            bz = 0
        elif bz >= n_bins_x:
            bz = n_bins_x - 1
        b = bx * nbx2 + by * n_bins_x + bz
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


@njit
def _compute_organoid_forces_3d(
    x: np.ndarray,
    w_bio: np.ndarray,
    m: np.ndarray,
    fate: np.ndarray,
    w_loc: np.ndarray,
    n: int,
    n_init: int,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    K_adh: np.ndarray,
    R_base: float,
    R_max_target: float,
    k_lumen_pressure: float,
    k_cortical_tension: float,
    k_bud_protrusion_eff: float,
    w_buckling: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
) -> None:
    """27-bin 3D neighbor mechanics + differential adhesion + radial/buckling forces."""
    if n <= 0:
        return

    # Biomass centroid
    cx = 0.0
    cy = 0.0
    cz = 0.0
    m_sum = 0.0
    for i in range(n):
        mi = m[i]
        cx += mi * x[i, 0]
        cy += mi * x[i, 1]
        cz += mi * x[i, 2]
        m_sum += mi
    if m_sum > 1e-12:
        inv_ms = 1.0 / m_sum
        cx *= inv_ms
        cy *= inv_ms
        cz *= inv_ms
    else:
        inv_n = 1.0 / float(n)
        cx = 0.0
        cy = 0.0
        cz = 0.0
        for i in range(n):
            cx += x[i, 0]
            cy += x[i, 1]
            cz += x[i, 2]
        cx *= inv_n
        cy *= inv_n
        cz *= inv_n

    ratio_n = float(n) / float(n_init if n_init > 1 else 1)
    R_target = R_base * (ratio_n ** (1.0 / 3.0))
    if R_target > R_max_target:
        R_target = R_max_target
    inv_R_target = 1.0 / (R_target if R_target > 1e-8 else 1e-8)

    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    inv_half_band2 = 1.0 / (half_band * half_band)
    inv_12 = 1.0 / 12.0
    nbx2 = n_bins_x * n_bins_x

    for i in range(n):
        xi = x[i, 0]
        yi = x[i, 1]
        zi = x[i, 2]
        mi = m[i]
        ti = fate[i]
        b = cell_bin[i]
        bx = b // nbx2
        rem = b - bx * nbx2
        by = rem // n_bins_x
        bz = rem - by * n_bins_x

        fx = 0.0
        fy = 0.0
        fz = 0.0
        rho_acc = 0.0

        bx_lo = bx - 1 if bx > 0 else 0
        bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_lo = by - 1 if by > 0 else 0
        by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1
        bz_lo = bz - 1 if bz > 0 else 0
        bz_hi = bz + 1 if bz + 1 < n_bins_x else n_bins_x - 1

        for nbx in range(bx_lo, bx_hi + 1):
            off_x = nbx * nbx2
            for nby in range(by_lo, by_hi + 1):
                off_xy = off_x + nby * n_bins_x
                for nbz in range(bz_lo, bz_hi + 1):
                    nb = off_xy + nbz
                    start = bin_offsets[nb]
                    end = bin_offsets[nb + 1]
                    for p in range(start, end):
                        j = sorted_idx[p]
                        if j == i:
                            continue
                        dx_ij = xi - x[j, 0]
                        dy_ij = yi - x[j, 1]
                        dz_ij = zi - x[j, 2]
                        r2 = dx_ij * dx_ij + dy_ij * dy_ij + dz_ij * dz_ij
                        r = math.sqrt(r2 + 1e-16) + 1e-8
                        if r < r_cut:
                            mj = m[j]
                            if r < r_eq:
                                f_mag = k_rep * (1.0 - r * inv_r_eq)
                            else:
                                k_adh_ij = K_adh[ti, fate[j]]
                                f_mag = -(k_adh_ij * inv_half_band2) * (r - r_eq) * (r_cut - r)
                            scale = (mi * mj * f_mag) / r
                            fx += scale * dx_ij
                            fy += scale * dy_ij
                            fz += scale * dz_ij

                            t_rho = 1.0 - r * inv_r_cut
                            wj = w_bio[j] if w_bio[j] > 0.0 else 0.0
                            rho_acc += wj * t_rho * t_rho

        # Global radial morphogenetic forces relative to centroid
        rx = xi - cx
        ry = yi - cy
        rz = zi - cz
        r_cent = math.sqrt(rx * rx + ry * ry + rz * rz + 1e-16) + 1e-8
        r_hat_x = rx / r_cent
        r_hat_y = ry / r_cent
        r_hat_z = rz / r_cent

        # Outward lumen hydrostatic pressure inside target shell radius
        lumen_factor = 1.0 - r_cent * inv_R_target
        if lumen_factor < 0.0:
            lumen_factor = 0.0
        f_rad = k_lumen_pressure * lumen_factor

        # Apical-basal cortical shell restoring tension
        cort_mult = 1.5 if ti == 2 else 1.0
        f_rad -= k_cortical_tension * cort_mult * (r_cent - R_target)

        # Local Wnt-driven mechanical buckling protrusion (proliferative stem/TA cells)
        if ti < 2 and k_bud_protrusion_eff > 0.0:
            w_ex = w_loc[i] - w_buckling
            if w_ex > 0.0:
                f_rad += k_bud_protrusion_eff * w_ex

        fx += f_rad * r_hat_x
        fy += f_rad * r_hat_y
        fz += f_rad * r_hat_z

        F_mech[i, 0] = fx
        F_mech[i, 1] = fy
        F_mech[i, 2] = fz
        rho_loc[i] = rho_acc * inv_12


@njit
def _compute_grad_3d(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
) -> None:
    """3D finite-difference gradient on [G, G, G]."""
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in range(G):
        for j in range(G):
            for k in range(G):
                if i == 0:
                    grad_x[i, j, k] = (field[1, j, k] - field[0, j, k]) * inv_dx
                elif i == G - 1:
                    grad_x[i, j, k] = (field[G - 1, j, k] - field[G - 2, j, k]) * inv_dx
                else:
                    grad_x[i, j, k] = (field[i + 1, j, k] - field[i - 1, j, k]) * inv_2dx

                if j == 0:
                    grad_y[i, j, k] = (field[i, 1, k] - field[i, 0, k]) * inv_dx
                elif j == G - 1:
                    grad_y[i, j, k] = (field[i, G - 1, k] - field[i, G - 2, k]) * inv_dx
                else:
                    grad_y[i, j, k] = (field[i, j + 1, k] - field[i, j - 1, k]) * inv_2dx

                if k == 0:
                    grad_z[i, j, k] = (field[i, j, 1] - field[i, j, 0]) * inv_dx
                elif k == G - 1:
                    grad_z[i, j, k] = (field[i, j, G - 1] - field[i, j, G - 2]) * inv_dx
                else:
                    grad_z[i, j, k] = (field[i, j, k + 1] - field[i, j, k - 1]) * inv_2dx


@njit
def _cic_gather_3d(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    w_grid: np.ndarray,
    c_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_w_out: np.ndarray,
) -> None:
    """8-corner trilinear CIC gather of (w_loc, c_loc, rho_loc, ||grad_w||_2)."""
    dx_grid = (2.0 * L) / float(G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2

    for i in range(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        gz = (x[i, 2] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max
        if gz < 0.0:
            gz = 0.0
        elif gz > g_max:
            gz = g_max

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
        k0 = int(math.floor(gz))
        if k0 < 0:
            k0 = 0
        elif k0 > i_max:
            k0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        fz = gz - float(k0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0
        if fz < 0.0:
            fz = 0.0
        elif fz > 1.0:
            fz = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz
        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1

        a000 = omx * omy * omz
        a100 = fx * omy * omz
        a010 = omx * fy * omz
        a110 = fx * fy * omz
        a001 = omx * omy * fz
        a101 = fx * omy * fz
        a011 = omx * fy * fz
        a111 = fx * fy * fz

        w_val = (
            a000 * w_grid[i0, j0, k0] + a100 * w_grid[i1, j0, k0]
            + a010 * w_grid[i0, j1, k0] + a110 * w_grid[i1, j1, k0]
            + a001 * w_grid[i0, j0, k1] + a101 * w_grid[i1, j0, k1]
            + a011 * w_grid[i0, j1, k1] + a111 * w_grid[i1, j1, k1]
        )
        c_val = (
            a000 * c_grid[i0, j0, k0] + a100 * c_grid[i1, j0, k0]
            + a010 * c_grid[i0, j1, k0] + a110 * c_grid[i1, j1, k0]
            + a001 * c_grid[i0, j0, k1] + a101 * c_grid[i1, j0, k1]
            + a011 * c_grid[i0, j1, k1] + a111 * c_grid[i1, j1, k1]
        )
        gwx = (
            a000 * grad_x[i0, j0, k0] + a100 * grad_x[i1, j0, k0]
            + a010 * grad_x[i0, j1, k0] + a110 * grad_x[i1, j1, k0]
            + a001 * grad_x[i0, j0, k1] + a101 * grad_x[i1, j0, k1]
            + a011 * grad_x[i0, j1, k1] + a111 * grad_x[i1, j1, k1]
        )
        gwy = (
            a000 * grad_y[i0, j0, k0] + a100 * grad_y[i1, j0, k0]
            + a010 * grad_y[i0, j1, k0] + a110 * grad_y[i1, j1, k0]
            + a001 * grad_y[i0, j0, k1] + a101 * grad_y[i1, j0, k1]
            + a011 * grad_y[i0, j1, k1] + a111 * grad_y[i1, j1, k1]
        )
        gwz = (
            a000 * grad_z[i0, j0, k0] + a100 * grad_z[i1, j0, k0]
            + a010 * grad_z[i0, j1, k0] + a110 * grad_z[i1, j1, k0]
            + a001 * grad_z[i0, j0, k1] + a101 * grad_z[i1, j0, k1]
            + a011 * grad_z[i0, j1, k1] + a111 * grad_z[i1, j1, k1]
        )

        if w_val < 0.0:
            w_val = 0.0
        if c_val < 0.0:
            c_val = 0.0

        grad_w_out[i, 0] = gwx
        grad_w_out[i, 1] = gwy
        grad_w_out[i, 2] = gwz
        u_out[i, 0] = w_val
        u_out[i, 1] = c_val
        u_out[i, 2] = rho_loc[i]
        u_out[i, 3] = math.sqrt(gwx * gwx + gwy * gwy + gwz * gwz + 1e-16)


@njit
def _cic_gather_scalar_3d(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    grid: np.ndarray,
    out: np.ndarray,
) -> None:
    """8-corner trilinear CIC gather of a single [G, G, G] scalar field."""
    dx_grid = (2.0 * L) / float(G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in range(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        gz = (x[i, 2] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max
        if gz < 0.0:
            gz = 0.0
        elif gz > g_max:
            gz = g_max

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
        k0 = int(math.floor(gz))
        if k0 < 0:
            k0 = 0
        elif k0 > i_max:
            k0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        fz = gz - float(k0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0
        if fz < 0.0:
            fz = 0.0
        elif fz > 1.0:
            fz = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz
        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1
        out[i] = (
            (omx * omy * omz) * grid[i0, j0, k0] + (fx * omy * omz) * grid[i1, j0, k0]
            + (omx * fy * omz) * grid[i0, j1, k0] + (fx * fy * omz) * grid[i1, j1, k0]
            + (omx * omy * fz) * grid[i0, j0, k1] + (fx * omy * fz) * grid[i1, j0, k1]
            + (omx * fy * fz) * grid[i0, j1, k1] + (fx * fy * fz) * grid[i1, j1, k1]
        )


@njit
def _cic_splat_3d(
    x: np.ndarray,
    w_bio: np.ndarray,
    m: np.ndarray,
    niche_anchor: np.ndarray,
    u: np.ndarray,
    V_O2: np.ndarray,
    n: int,
    G: int,
    L: float,
    K_m: float,
    V_w_uptake: float,
    K_mw: float,
    s_w_niche: float,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_w: np.ndarray,
    s_w_plus: np.ndarray,
) -> None:
    """8-corner trilinear CIC splat with 1/dx^3 volumetric density normalization."""
    for i in range(G):
        for j in range(G):
            for k in range(G):
                rho_m[i, j, k] = 0.0
                kappa_c[i, j, k] = 0.0
                s_c_minus[i, j, k] = 0.0
                kappa_w[i, j, k] = 0.0
                s_w_plus[i, j, k] = 0.0

    dx_grid = (2.0 * L) / float(G - 1)
    inv_dx = 1.0 / dx_grid
    inv_dx3 = inv_dx * inv_dx * inv_dx
    g_max = float(G - 1)
    i_max = G - 2

    for idx in range(n):
        gx = (x[idx, 0] + L) * inv_dx
        gy = (x[idx, 1] + L) * inv_dx
        gz = (x[idx, 2] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max
        if gz < 0.0:
            gz = 0.0
        elif gz > g_max:
            gz = g_max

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
        k0 = int(math.floor(gz))
        if k0 < 0:
            k0 = 0
        elif k0 > i_max:
            k0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        fz = gz - float(k0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0
        if fz < 0.0:
            fz = 0.0
        elif fz > 1.0:
            fz = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz
        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1

        a000 = omx * omy * omz * inv_dx3
        a100 = fx * omy * omz * inv_dx3
        a010 = omx * fy * omz * inv_dx3
        a110 = fx * fy * omz * inv_dx3
        a001 = omx * omy * fz * inv_dx3
        a101 = fx * omy * fz * inv_dx3
        a011 = omx * fy * fz * inv_dx3
        a111 = fx * fy * fz * inv_dx3

        mi = m[idx] if m[idx] > 0.0 else 0.0
        wi = w_bio[idx] if w_bio[idx] > 0.0 else 0.0
        w_loc_i = u[idx, 0] if u[idx, 0] > 0.0 else 0.0
        c_loc_i = u[idx, 1] if u[idx, 1] > 0.0 else 0.0

        vo2_i = V_O2[idx]
        vo2_pos = vo2_i if vo2_i > 0.0 else 0.0
        vo2_neg = -vo2_i if vo2_i < 0.0 else 0.0
        den_c = K_m + c_loc_i
        kc_i = wi * (vo2_pos / den_c)
        sc_neg_i = wi * (vo2_neg * c_loc_i / den_c)

        kw_i = wi * (V_w_uptake / (K_mw + w_loc_i))
        na_i = niche_anchor[idx] if niche_anchor[idx] > 0.0 else 0.0
        sw_i = s_w_niche * na_i * wi

        # Splat m -> rho_m
        rho_m[i0, j0, k0] += a000 * mi
        rho_m[i1, j0, k0] += a100 * mi
        rho_m[i0, j1, k0] += a010 * mi
        rho_m[i1, j1, k0] += a110 * mi
        rho_m[i0, j0, k1] += a001 * mi
        rho_m[i1, j0, k1] += a101 * mi
        rho_m[i0, j1, k1] += a011 * mi
        rho_m[i1, j1, k1] += a111 * mi

        # Splat kappa_c
        kappa_c[i0, j0, k0] += a000 * kc_i
        kappa_c[i1, j0, k0] += a100 * kc_i
        kappa_c[i0, j1, k0] += a010 * kc_i
        kappa_c[i1, j1, k0] += a110 * kc_i
        kappa_c[i0, j0, k1] += a001 * kc_i
        kappa_c[i1, j0, k1] += a101 * kc_i
        kappa_c[i0, j1, k1] += a011 * kc_i
        kappa_c[i1, j1, k1] += a111 * kc_i

        if sc_neg_i > 0.0:
            s_c_minus[i0, j0, k0] += a000 * sc_neg_i
            s_c_minus[i1, j0, k0] += a100 * sc_neg_i
            s_c_minus[i0, j1, k0] += a010 * sc_neg_i
            s_c_minus[i1, j1, k0] += a110 * sc_neg_i
            s_c_minus[i0, j0, k1] += a001 * sc_neg_i
            s_c_minus[i1, j0, k1] += a101 * sc_neg_i
            s_c_minus[i0, j1, k1] += a011 * sc_neg_i
            s_c_minus[i1, j1, k1] += a111 * sc_neg_i

        # Splat kappa_w
        kappa_w[i0, j0, k0] += a000 * kw_i
        kappa_w[i1, j0, k0] += a100 * kw_i
        kappa_w[i0, j1, k0] += a010 * kw_i
        kappa_w[i1, j1, k0] += a110 * kw_i
        kappa_w[i0, j0, k1] += a001 * kw_i
        kappa_w[i1, j0, k1] += a101 * kw_i
        kappa_w[i0, j1, k1] += a011 * kw_i
        kappa_w[i1, j1, k1] += a111 * kw_i

        # Splat s_w_plus
        if sw_i > 0.0:
            s_w_plus[i0, j0, k0] += a000 * sw_i
            s_w_plus[i1, j0, k0] += a100 * sw_i
            s_w_plus[i0, j1, k0] += a010 * sw_i
            s_w_plus[i1, j1, k0] += a110 * sw_i
            s_w_plus[i0, j0, k1] += a001 * sw_i
            s_w_plus[i1, j0, k1] += a101 * sw_i
            s_w_plus[i0, j1, k1] += a011 * sw_i
            s_w_plus[i1, j1, k1] += a111 * sw_i


@njit
def _compute_gamma_bath_3d(
    rho_m: np.ndarray,
    gamma_0: float,
    rho_seal: float,
    G: int,
    gamma_bath: np.ndarray,
) -> None:
    inv_seal = 1.0 / rho_seal
    for i in range(G):
        for j in range(G):
            for k in range(G):
                gamma_bath[i, j, k] = gamma_0 * math.exp(-rho_m[i, j, k] * inv_seal)


@njit
def _rbgs_3d_phase(
    grid: np.ndarray,
    rhs: np.ndarray,
    inv_denom: np.ndarray,
    alpha: float,
    G: int,
    parity: int,
) -> None:
    """Branchless single-phase 3D RB-GS sweep over interior nodes."""
    for i in range(1, G - 1):
        for j in range(1, G - 1):
            k_start = 1 + ((parity - (i + j + 1)) & 1)
            for k in range(k_start, G - 1, 2):
                nbr = (
                    grid[i - 1, j, k] + grid[i + 1, j, k]
                    + grid[i, j - 1, k] + grid[i, j + 1, k]
                    + grid[i, j, k - 1] + grid[i, j, k + 1]
                )
                grid[i, j, k] = (rhs[i, j, k] + alpha * nbr) * inv_denom[i, j, k]


@njit
def _rbgs_3d_phase_checked(
    grid: np.ndarray,
    rhs: np.ndarray,
    inv_denom: np.ndarray,
    alpha: float,
    G: int,
    parity: int,
) -> float:
    """Single-phase 3D RB-GS sweep returning max absolute update delta."""
    max_delta = 0.0
    for i in range(1, G - 1):
        for j in range(1, G - 1):
            k_start = 1 + ((parity - (i + j + 1)) & 1)
            for k in range(k_start, G - 1, 2):
                nbr = (
                    grid[i - 1, j, k] + grid[i + 1, j, k]
                    + grid[i, j - 1, k] + grid[i, j + 1, k]
                    + grid[i, j, k - 1] + grid[i, j, k + 1]
                )
                new_v = (rhs[i, j, k] + alpha * nbr) * inv_denom[i, j, k]
                dv = math.fabs(new_v - grid[i, j, k])
                if dv > max_delta:
                    max_delta = dv
                grid[i, j, k] = new_v
    return max_delta


@njit
def _prepare_substep_3d(
    c_grid: np.ndarray,
    w_grid: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_w: np.ndarray,
    s_w_plus: np.ndarray,
    rhs_c: np.ndarray,
    rhs_w: np.ndarray,
    inv_denom_c: np.ndarray,
    inv_denom_w: np.ndarray,
    c_prev_sub: np.ndarray,
    w_prev_sub: np.ndarray,
    c_ext: float,
    w_ext: float,
    D_c: float,
    D_w: float,
    lambda_w: float,
    dx: float,
    dt_sub: float,
    G: int,
    skip_w_solve: bool,
) -> Tuple[float, float]:
    inv_dx2 = 1.0 / (dx * dx)
    alpha_c = D_c * dt_sub * inv_dx2
    alpha_w = D_w * dt_sub * inv_dx2
    six_ac = 6.0 * alpha_c
    six_aw = 6.0 * alpha_w

    for i in range(G):
        for j in range(G):
            for k in range(G):
                c_prev_sub[i, j, k] = c_grid[i, j, k]
                w_prev_sub[i, j, k] = w_grid[i, j, k]

    for j in range(G):
        for k in range(G):
            c_grid[0, j, k] = c_ext
            c_grid[G - 1, j, k] = c_ext
            if not skip_w_solve:
                w_grid[0, j, k] = w_ext
                w_grid[G - 1, j, k] = w_ext
    for i in range(G):
        for k in range(G):
            c_grid[i, 0, k] = c_ext
            c_grid[i, G - 1, k] = c_ext
            if not skip_w_solve:
                w_grid[i, 0, k] = w_ext
                w_grid[i, G - 1, k] = w_ext
    for i in range(G):
        for j in range(G):
            c_grid[i, j, 0] = c_ext
            c_grid[i, j, G - 1] = c_ext
            if not skip_w_solve:
                w_grid[i, j, 0] = w_ext
                w_grid[i, j, G - 1] = w_ext

    for i in range(1, G - 1):
        for j in range(1, G - 1):
            for k in range(1, G - 1):
                gb = gamma_bath[i, j, k]
                rhs_c[i, j, k] = c_prev_sub[i, j, k] + dt_sub * (gb * c_ext + s_c_minus[i, j, k])
                inv_denom_c[i, j, k] = 1.0 / (1.0 + dt_sub * (gb + kappa_c[i, j, k]) + six_ac)
                if not skip_w_solve:
                    rhs_w[i, j, k] = w_prev_sub[i, j, k] + dt_sub * (gb * w_ext + s_w_plus[i, j, k])
                    inv_denom_w[i, j, k] = 1.0 / (1.0 + dt_sub * (gb + kappa_w[i, j, k] + lambda_w) + six_aw)

    return alpha_c, alpha_w


@njit
def _solve_2field_3d_patankar_rbgs_substep(
    c_grid: np.ndarray,
    w_grid: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_w: np.ndarray,
    s_w_plus: np.ndarray,
    rhs_c: np.ndarray,
    rhs_w: np.ndarray,
    inv_denom_c: np.ndarray,
    inv_denom_w: np.ndarray,
    c_prev_sub: np.ndarray,
    w_prev_sub: np.ndarray,
    c_ext: float,
    w_ext: float,
    D_c: float,
    D_w: float,
    lambda_w: float,
    dx: float,
    dt_sub: float,
    K_rb_min: int,
    K_rb_max: int,
    rb_tol: float,
    G: int,
    skip_w_solve: bool = False,
) -> Tuple[int, float]:
    """Single substep of 7-point 3D adaptive Patankar-IMEX RB-GS PDE solver."""
    alpha_c, alpha_w = _prepare_substep_3d(
        c_grid, w_grid, gamma_bath, kappa_c, s_c_minus, kappa_w, s_w_plus,
        rhs_c, rhs_w, inv_denom_c, inv_denom_w, c_prev_sub, w_prev_sub,
        c_ext, w_ext, D_c, D_w, lambda_w, dx, dt_sub, G, skip_w_solve,
    )

    sweeps_done = 0
    last_max_delta = 1.0
    check_start = K_rb_min - 1 if K_rb_min > 1 else 0
    for sweep in range(K_rb_max):
        if sweep < check_start:
            _rbgs_3d_phase(c_grid, rhs_c, inv_denom_c, alpha_c, G, 0)
            _rbgs_3d_phase(c_grid, rhs_c, inv_denom_c, alpha_c, G, 1)
            if not skip_w_solve:
                _rbgs_3d_phase(w_grid, rhs_w, inv_denom_w, alpha_w, G, 0)
                _rbgs_3d_phase(w_grid, rhs_w, inv_denom_w, alpha_w, G, 1)
            sweeps_done = sweep + 1
            continue

        d0 = _rbgs_3d_phase_checked(c_grid, rhs_c, inv_denom_c, alpha_c, G, 0)
        d1 = _rbgs_3d_phase_checked(c_grid, rhs_c, inv_denom_c, alpha_c, G, 1)
        max_delta = d0 if d0 > d1 else d1
        if not skip_w_solve:
            d2 = _rbgs_3d_phase_checked(w_grid, rhs_w, inv_denom_w, alpha_w, G, 0)
            d3 = _rbgs_3d_phase_checked(w_grid, rhs_w, inv_denom_w, alpha_w, G, 1)
            if d2 > max_delta:
                max_delta = d2
            if d3 > max_delta:
                max_delta = d3

        sweeps_done = sweep + 1
        last_max_delta = max_delta
        if sweeps_done >= K_rb_min and max_delta < rb_tol:
            break

    return sweeps_done, last_max_delta


@njit
def _solve_2field_3d_patankar_rbgs(
    c_grid: np.ndarray,
    w_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_w: np.ndarray,
    s_w_plus: np.ndarray,
    rhs_c: np.ndarray,
    rhs_w: np.ndarray,
    c_prev_sub: np.ndarray,
    w_prev_sub: np.ndarray,
    c_ext: float,
    w_ext: float,
    gamma_0: float,
    rho_seal: float,
    D_c: float,
    D_w: float,
    lambda_w: float,
    dx: float,
    dt_sub: float,
    M_pde: int,
    K_rb_min: int,
    K_rb_max: int,
    rb_tol: float,
    G: int,
) -> Tuple[int, float]:
    """Multi-substep 3D Patankar-IMEX RB-GS PDE solver."""
    _compute_gamma_bath_3d(rho_m, gamma_0, rho_seal, G, gamma_bath)
    max_sweeps_used = 0
    max_delta_final = 0.0
    inv_denom_c = np.empty((G, G, G), dtype=np.float64)
    inv_denom_w = np.empty((G, G, G), dtype=np.float64)
    for _sub in range(M_pde):
        sweeps, delta = _solve_2field_3d_patankar_rbgs_substep(
            c_grid, w_grid, gamma_bath,
            kappa_c, s_c_minus, kappa_w, s_w_plus,
            rhs_c, rhs_w, inv_denom_c, inv_denom_w, c_prev_sub, w_prev_sub,
            c_ext, w_ext, D_c, D_w, lambda_w,
            dx, dt_sub, K_rb_min, K_rb_max, rb_tol, G, False,
        )
        if sweeps > max_sweeps_used:
            max_sweeps_used = sweeps
        if delta > max_delta_final:
            max_delta_final = delta
    return max_sweeps_used, max_delta_final


@njit
def _fvm_3d_substep_mass_error_nb(
    X_prev: np.ndarray,
    X_new: np.ndarray,
    gamma_bath: np.ndarray,
    kappa: np.ndarray,
    s_plus: np.ndarray,
    X_ext: float,
    D_X: float,
    lambda_X: float,
    dx: float,
    dt_sub: float,
    G: int,
) -> float:
    """Exact 3D discrete FVM telescoping interior mass-balance relative residual."""
    dx3 = dx * dx * dx
    m_prev = 0.0
    m_new = 0.0
    f_bath = 0.0
    f_sink = 0.0
    f_src = 0.0

    for i in range(1, G - 1):
        for j in range(1, G - 1):
            for k in range(1, G - 1):
                xp = X_prev[i, j, k]
                xn = X_new[i, j, k]
                if not (math.isfinite(xp) and math.isfinite(xn)):
                    return 1.0
                m_prev += xp
                m_new += xn
                f_bath += gamma_bath[i, j, k] * (X_ext - xn)
                f_sink += (kappa[i, j, k] + lambda_X) * xn
                f_src += s_plus[i, j, k]

    m_prev *= dx3
    m_new *= dx3
    f_bath *= dx3
    f_sink *= dx3
    f_src *= dx3

    # Boundary interface diffusion flux across the 6 faces of dOmega_int
    flux_sum = 0.0
    for j in range(1, G - 1):
        for k in range(1, G - 1):
            flux_sum += (X_new[0, j, k] - X_new[1, j, k]) + (X_new[G - 1, j, k] - X_new[G - 2, j, k])
    for i in range(1, G - 1):
        for k in range(1, G - 1):
            flux_sum += (X_new[i, 0, k] - X_new[i, 1, k]) + (X_new[i, G - 1, k] - X_new[i, G - 2, k])
    for i in range(1, G - 1):
        for j in range(1, G - 1):
            flux_sum += (X_new[i, j, 0] - X_new[i, j, 1]) + (X_new[i, j, G - 1] - X_new[i, j, G - 2])

    f_diff_bnd = D_X * dx * flux_sum
    balance = (m_new - m_prev) - dt_sub * (f_diff_bnd + f_bath - f_sink + f_src)

    n_int = float((G - 2) * (G - 2) * (G - 2))
    denom = m_prev
    if m_new > denom:
        denom = m_new
    omega_ext = n_int * dx3 * X_ext
    if omega_ext > denom:
        denom = omega_ext
    if 1.0 > denom:
        denom = 1.0
    return math.fabs(balance) / denom


@njit
def _position_step_3d(
    x: np.ndarray,
    w_bio: np.ndarray,
    F_mech: np.ndarray,
    grad_w: np.ndarray,
    chi: np.ndarray,
    n: int,
    dt_mech: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    """Overdamped 3D mechanical + chemotactic position update."""
    eps_g2 = eps_g * eps_g
    for i in range(n):
        gwx = grad_w[i, 0]
        gwy = grad_w[i, 1]
        gwz = grad_w[i, 2]
        inv_gn = 1.0 / math.sqrt(gwx * gwx + gwy * gwy + gwz * gwz + eps_g2)
        wi = w_bio[i] if w_bio[i] > 0.0 else 0.0
        chemo = wi * chi[i]
        nx = x[i, 0] + dt_mech * (mu_mech * F_mech[i, 0] + chemo * gwx * inv_gn)
        ny = x[i, 1] + dt_mech * (mu_mech * F_mech[i, 1] + chemo * gwy * inv_gn)
        nz = x[i, 2] + dt_mech * (mu_mech * F_mech[i, 2] + chemo * gwz * inv_gn)
        if nx < -bound:
            nx = -bound
        elif nx > bound:
            nx = bound
        if ny < -bound:
            ny = -bound
        elif ny > bound:
            ny = bound
        if nz < -bound:
            nz = -bound
        elif nz > bound:
            nz = bound
        x_out[i, 0] = nx
        x_out[i, 1] = ny
        x_out[i, 2] = nz


@njit
def _biomass_debris_3d(
    w_bio: np.ndarray,
    d_deb: np.ndarray,
    r_prol: np.ndarray,
    r_apop: np.ndarray,
    n: int,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    """Unconditionally positivity-preserving 3D biomass and lumen debris update."""
    inv_clr = 1.0 / (1.0 + dt * lambda_clr)
    for i in range(n):
        wi = w_bio[i]
        di = d_deb[i]
        rp = r_prol[i]
        ra = r_apop[i]
        denom_d = 1.0 + dt * ra
        wn = wi * (1.0 + dt * rp) / denom_d
        if wn > 1.0:
            wn = 1.0
        elif wn < 0.0:
            wn = 0.0
        l_death = wi * (dt * ra) / denom_d
        dn = (di + eta_deb * l_death) * inv_clr
        if dn > 1.0:
            dn = 1.0
        elif dn < 0.0:
            dn = 0.0
        w_out[i] = wn
        d_out[i] = dn


# ---------------------------------------------------------------------------
# Exact 3D Conservation Residual (R_cons == 0.0)
# ---------------------------------------------------------------------------


@njit
def _array_stats_nb(arr_flat: np.ndarray) -> Tuple[int, float, float, float]:
    """Single-pass finiteness, min, max, and max-abs without temporary allocations."""
    n = arr_flat.shape[0]
    nonfinite = 0
    mn = 1e300
    mx = -1e300
    mx_abs = 0.0
    has_fin = False
    for i in range(n):
        v = arr_flat[i]
        if math.isfinite(v):
            has_fin = True
            if v < mn:
                mn = v
            if v > mx:
                mx = v
            av = math.fabs(v)
            if av > mx_abs:
                mx_abs = av
        else:
            nonfinite += 1
    if not has_fin:
        return nonfinite, 0.0, 0.0, 0.0
    return nonfinite, mn, mx, mx_abs


def _to_np64(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def compute_organoid_conservation_residual(
    c_prev: ArrayLike,
    c_new: ArrayLike,
    w_prev: ArrayLike,
    w_new: ArrayLike,
    V_O2: ArrayLike,
    r_prol: ArrayLike,
    r_apop: ArrayLike,
    gamma_01: ArrayLike,
    gamma_12: ArrayLike,
    chi: ArrayLike,
    *,
    gamma_bath: Optional[ArrayLike] = None,
    kappa_c: Optional[ArrayLike] = None,
    s_c_minus: Optional[ArrayLike] = None,
    kappa_w: Optional[ArrayLike] = None,
    s_w_plus: Optional[ArrayLike] = None,
    c_ext: float = 1.0,
    w_ext: float = 0.04,
    D_c: float = 0.030,
    D_w: float = 0.018,
    lambda_w: float = 0.35,
    dx: Optional[float] = None,
    L: float = 1.0,
    dt_sub: float = 0.0625,
    delta_w_mit: float = 0.0,
    V_O2_cap: float = DEFAULT_V_O2_CAP,
    r_prol_cap: float = DEFAULT_R_PROL_CAP,
    r_apop_cap: float = DEFAULT_R_APOP_CAP,
    gamma_01_cap: float = DEFAULT_GAMMA_01_CAP,
    gamma_12_cap: float = DEFAULT_GAMMA_12_CAP,
    chi_cap: float = DEFAULT_CHI_CAP,
    mass_tol: float = MASS_TOL,
    mitosis_tol: float = MITOSIS_TOL,
    rate_tol: float = RATE_TOL,
) -> Dict[str, float]:
    """Compute exact 3D FVM mass-balance, DMP field bounds, mitosis, rate-cap, and finiteness residual."""
    c_prev_a = _to_np64(c_prev)
    c_new_a = _to_np64(c_new)
    w_prev_a = _to_np64(w_prev)
    w_new_a = _to_np64(w_new)
    vo2_a = _to_np64(V_O2).reshape(-1)
    rp_a = _to_np64(r_prol).reshape(-1)
    ra_a = _to_np64(r_apop).reshape(-1)
    g01_a = _to_np64(gamma_01).reshape(-1)
    g12_a = _to_np64(gamma_12).reshape(-1)
    chi_a = _to_np64(chi).reshape(-1)

    arrays = [c_prev_a, c_new_a, w_prev_a, w_new_a, vo2_a, rp_a, ra_a, g01_a, g12_a, chi_a]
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
    if kappa_w is not None:
        kw_a = _to_np64(kappa_w)
        arrays.append(kw_a)
    else:
        kw_a = np.zeros_like(w_new_a, dtype=np.float64)
    if s_w_plus is not None:
        sw_a = _to_np64(s_w_plus)
        arrays.append(sw_a)
    else:
        sw_a = np.zeros_like(w_new_a, dtype=np.float64)

    total_elems = sum(a.size for a in arrays)
    stats_list = [_array_stats_nb(np.ascontiguousarray(a).ravel()) for a in arrays]
    nonfinite_elems = sum(st[0] for st in stats_list)
    nonfinite_violation = float(nonfinite_elems / total_elems) if total_elems > 0 else 0.0

    scalars_ok = all(
        math.isfinite(float(s))
        for s in (c_ext, w_ext, D_c, D_w, lambda_w, L, dt_sub, delta_w_mit)
    )
    if not scalars_ok:
        nonfinite_violation = max(nonfinite_violation, 1.0)

    if (
        c_new_a.ndim != 3
        or c_new_a.shape != c_prev_a.shape
        or not (c_new_a.shape[0] == c_new_a.shape[1] == c_new_a.shape[2])
        or c_new_a.shape[0] < 3
    ):
        raise ValueError(
            f"c_prev and c_new must be matching cubic [G, G, G] arrays with G>=3, got {c_prev_a.shape} and {c_new_a.shape}"
        )
    if w_new_a.shape != c_new_a.shape or w_prev_a.shape != c_new_a.shape:
        raise ValueError(f"w_prev and w_new must match c_new shape {c_new_a.shape}")

    G = int(c_new_a.shape[0])
    dx_val = (2.0 * float(L) / float(G - 1)) if dx is None else float(dx)

    if nonfinite_violation > 0.0:
        rel_err_c = 1.0
        rel_err_w = 1.0
    else:
        rel_err_c = float(
            _fvm_3d_substep_mass_error_nb(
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
        rel_err_w = float(
            _fvm_3d_substep_mass_error_nb(
                np.ascontiguousarray(w_prev_a),
                np.ascontiguousarray(w_new_a),
                np.ascontiguousarray(gb_a),
                np.ascontiguousarray(kw_a),
                np.ascontiguousarray(sw_a),
                float(w_ext),
                float(D_w),
                float(lambda_w),
                dx_val,
                float(dt_sub),
                G,
            )
        )

    mass_violation = max(0.0, rel_err_c - float(mass_tol)) + max(0.0, rel_err_w - float(mass_tol))
    mitosis_violation = (
        max(0.0, abs(float(delta_w_mit)) - float(mitosis_tol))
        if math.isfinite(float(delta_w_mit))
        else 1.0
    )

    # stats_list index mapping:
    # 0:c_prev, 1:c_new, 2:w_prev, 3:w_new, 4:vo2, 5:rp, 6:ra, 7:g01, 8:g12, 9:chi
    # optional: gb, kc, sc, kw, sw
    sc_idx = 10 + (1 if gamma_bath is not None else 0) + (1 if kappa_c is not None else 0)
    sw_idx = sc_idx + (1 if s_c_minus is not None else 0) + (1 if kappa_w is not None else 0)

    positivity_violation = 0.0
    dmp_violation = 0.0

    if (
        c_prev_a.size > 0
        and c_new_a.size > 0
        and stats_list[0][0] < c_prev_a.size
        and stats_list[1][0] < c_new_a.size
        and math.isfinite(float(c_ext))
    ):
        c_min = stats_list[1][1]
        c_max = stats_list[1][2]
        if c_min < 0.0:
            positivity_violation = max(positivity_violation, -c_min)
        sc_max = stats_list[sc_idx][2] if s_c_minus is not None and sc_a.size > 0 and stats_list[sc_idx][0] < sc_a.size else 0.0
        c_max_dmp = max(stats_list[0][2], float(c_ext)) + float(dt_sub) * max(0.0, sc_max)
        c_dmp_viol = max(0.0, (c_max - c_max_dmp) / max(c_max_dmp, 1.0) - 1e-9)
        dmp_violation += c_dmp_viol

    if (
        w_prev_a.size > 0
        and w_new_a.size > 0
        and stats_list[2][0] < w_prev_a.size
        and stats_list[3][0] < w_new_a.size
        and math.isfinite(float(w_ext))
    ):
        w_min = stats_list[3][1]
        w_max = stats_list[3][2]
        if w_min < 0.0:
            positivity_violation = max(positivity_violation, -w_min)
        sw_max = stats_list[sw_idx][2] if s_w_plus is not None and sw_a.size > 0 and stats_list[sw_idx][0] < sw_a.size else 0.0
        w_max_dmp = max(stats_list[2][2], float(w_ext)) + float(dt_sub) * max(0.0, sw_max)
        w_dmp_viol = max(0.0, (w_max - w_max_dmp) / max(w_max_dmp, 1.0) - 1e-9)
        dmp_violation += w_dmp_viol

    rate_violation = 0.0
    for idx_arr, arr, cap in (
        (4, vo2_a, float(V_O2_cap)),
        (5, rp_a, float(r_prol_cap)),
        (6, ra_a, float(r_apop_cap)),
        (7, g01_a, float(gamma_01_cap)),
        (8, g12_a, float(gamma_12_cap)),
    ):
        if arr.size > 0 and stats_list[idx_arr][0] < arr.size:
            rate_violation += max(0.0, -stats_list[idx_arr][1])
            rate_violation += max(0.0, stats_list[idx_arr][2] - cap - float(rate_tol))

    if chi_a.size > 0 and stats_list[9][0] < chi_a.size:
        rate_violation += max(0.0, stats_list[9][3] - float(chi_cap) - float(rate_tol))

    r_cons = float(
        nonfinite_violation
        + mass_violation
        + positivity_violation
        + dmp_violation
        + rate_violation
        + mitosis_violation
    )

    return {
        "R_cons": r_cons,
        "mass_violation": float(mass_violation),
        "positivity_violation": float(positivity_violation),
        "dmp_violation": float(dmp_violation),
        "rate_violation": float(rate_violation),
        "mitosis_violation": float(mitosis_violation),
        "nonfinite_violation": float(nonfinite_violation),
        "rel_err_c": float(rel_err_c),
        "rel_err_w": float(rel_err_w),
    }


# ---------------------------------------------------------------------------
# OrganoidState & 3D Morphometrics
# ---------------------------------------------------------------------------


@dataclass
class OrganoidState:
    """Snapshot of the 3D stem-cell organoid state."""

    x: np.ndarray
    w_bio: np.ndarray
    d_deb: np.ndarray
    fate: np.ndarray
    z: np.ndarray
    H: np.ndarray
    niche_anchor: np.ndarray
    c_grid: np.ndarray
    w_grid: np.ndarray
    n_active: int
    step_idx: int
    t: float
    regime: str
    max_R_cons: float
    nan_count: int
    initial_viable_biomass: float = 0.0
    n_init: int = 320


def compute_organoid_metrics(state: OrganoidState) -> Dict[str, Any]:
    """Compute 3D morphometric, lineage, and PDE conservation diagnostics."""
    n = int(state.n_active)
    c_min = float(np.min(state.c_grid))
    c_max = float(np.max(state.c_grid))
    w_min = float(np.min(state.w_grid))
    w_max = float(np.max(state.w_grid))

    if n <= 0:
        return {
            "budding_index": 0.0,
            "asphericity": 0.0,
            "lumen_cavitation_ratio": 0.0,
            "tip_stem_frac": 0.0,
            "body_stem_frac": 0.0,
            "tip_stem_enrichment": 0.0,
            "lgr5_stem_frac": 0.0,
            "ta_frac": 0.0,
            "differentiated_frac": 0.0,
            "n_active": 0,
            "total_viable_biomass": 0.0,
            "organoid_expansion": 0.0,
            "c_min": c_min,
            "c_max": c_max,
            "w_min": w_min,
            "w_max": w_max,
            "z_inf_max": 0.0,
            "R_cons": float(state.max_R_cons),
        }

    x = state.x[:n]
    w_bio = state.w_bio[:n]
    d_deb = state.d_deb[:n]
    fate = state.fate[:n]
    z = state.z[:n]

    total_viable = float(np.sum(w_bio))
    init_viable = float(state.initial_viable_biomass)
    organoid_expansion = float(total_viable / max(init_viable, 1e-12)) if init_viable > 0.0 else 1.0

    lgr5_stem_frac = float(np.mean(fate == LGR5_STEM))
    ta_frac = float(np.mean(fate == TRANSIT_AMPLIFYING))
    differentiated_frac = float(np.mean(fate == DIFFERENTIATED_EPITHELIAL))
    z_inf_max = float(np.max(np.abs(z)))

    # Biomass-weighted centroid (fallback to geometric mean)
    m_cell = np.clip(w_bio + d_deb, 0.0, 1.0)
    m_sum = float(np.sum(m_cell))
    if m_sum > 1e-12:
        centroid = np.sum(m_cell[:, None] * x, axis=0) / m_sum
    else:
        centroid = np.mean(x, axis=0)

    rel = x - centroid[None, :]
    radii = np.sqrt(np.sum(rel * rel, axis=1) + 1e-16)
    unit_rel = rel / radii[:, None]

    # 3D Gyration tensor asphericity
    gyr = (rel.T @ rel) / float(n)
    evals = np.linalg.eigvalsh(gyr)
    lam1, lam2, lam3 = float(evals[2]), float(evals[1]), float(evals[0])
    lam_sum = lam1 + lam2 + lam3
    if lam_sum > 1e-12:
        asphericity = ((lam1 - lam2) ** 2 + (lam2 - lam3) ** 2 + (lam3 - lam1) ** 2) / (
            2.0 * (lam_sum ** 2)
        )
    else:
        asphericity = 0.0

    # 26-cone morphological budding index
    dots = unit_rel @ DIRS_26.T  # [n, 26]
    cone_id = np.argmax(dots, axis=1)
    r_med_global = float(np.median(radii))
    R_m = np.empty(26, dtype=np.float64)
    for m_idx in range(26):
        mask_m = cone_id == m_idx
        if np.any(mask_m):
            R_m[m_idx] = float(np.percentile(radii[mask_m], 90.0))
        else:
            R_m[m_idx] = r_med_global
    mean_R = float(np.mean(R_m))
    if mean_R > 1e-12:
        budding_index = float(np.std(R_m) / mean_R + 0.5 * (np.max(R_m) - np.median(R_m)) / mean_R)
    else:
        budding_index = 0.0

    # Central lumen cavitation ratio
    r_org = float(np.percentile(radii, 95.0))
    r_core = 0.45 * r_org
    if r_org > 1e-8:
        vol_core = (4.0 / 3.0) * math.pi * (r_core ** 3)
        vol_shell = (4.0 / 3.0) * math.pi * (r_org ** 3 - r_core ** 3)
        core_mask = radii < r_core
        shell_mask = (radii >= r_core) & (radii <= r_org)
        rho_core = float(np.sum(w_bio[core_mask])) / max(vol_core, 1e-12)
        rho_shell = float(np.sum(w_bio[shell_mask])) / max(vol_shell, 1e-12)
        lumen_cavitation_ratio = float(1.0 - min(1.0, rho_core / max(rho_shell, 1e-12)))
    else:
        lumen_cavitation_ratio = 0.0

    # Tip vs body Lgr5+ stem enrichment (Q75 outer front)
    r_q75 = float(np.percentile(radii, 75.0))
    tip_mask = radii >= r_q75
    body_mask = radii < r_q75
    tip_stem_frac = float(np.mean(fate[tip_mask] == LGR5_STEM)) if np.any(tip_mask) else 0.0
    body_stem_frac = float(np.mean(fate[body_mask] == LGR5_STEM)) if np.any(body_mask) else tip_stem_frac
    tip_stem_enrichment = float(tip_stem_frac - body_stem_frac)

    return {
        "budding_index": float(budding_index),
        "asphericity": float(asphericity),
        "lumen_cavitation_ratio": float(lumen_cavitation_ratio),
        "tip_stem_frac": float(tip_stem_frac),
        "body_stem_frac": float(body_stem_frac),
        "tip_stem_enrichment": float(tip_stem_enrichment),
        "lgr5_stem_frac": float(lgr5_stem_frac),
        "ta_frac": float(ta_frac),
        "differentiated_frac": float(differentiated_frac),
        "n_active": int(n),
        "total_viable_biomass": float(total_viable),
        "organoid_expansion": float(organoid_expansion),
        "c_min": float(c_min),
        "c_max": float(c_max),
        "w_min": float(w_min),
        "w_max": float(w_max),
        "z_inf_max": float(z_inf_max),
        "R_cons": float(state.max_R_cons),
    }


# ---------------------------------------------------------------------------
# Organoid3DSimulator
# ---------------------------------------------------------------------------


class Organoid3DSimulator:
    """3D Stem-Cell Organoid Self-Organization Simulator with Patankar-IMEX PDE."""

    def __init__(
        self,
        cfg: Optional[OrganoidSimConfig] = None,
        weights: Optional[OrganoidNumpyWeights] = None,
        max_cells: Optional[int] = None,
    ) -> None:
        if isinstance(cfg, OrganoidNumpyWeights) and weights is None:
            weights = cfg
            cfg = None
        self.cfg = cfg if cfg is not None else OrganoidSimConfig()
        if weights is not None:
            self.weights = weights
        else:
            model = OrganoidTANCell(cfg=self.cfg, init_preset="organoid_biophysical")
            self.weights = extract_organoid_numpy_weights(model, dtype=np.float64)

        cap = int(self.cfg.max_cells) if max_cells is None else int(max_cells)
        if cap < 16:
            raise ValueError(f"max_cells must be >= 16, got {cap}")
        self._window_size = int(self.weights.window_size)
        self._allocate_buffers(cap)

        self.n_active = 0
        self.n_init = 320
        self.step_idx = 0
        self.t = 0.0
        self.regime = "physiological_budding"
        self.max_R_cons = 0.0
        self.nan_count = 0
        self.slot_overflow_count = 0
        self.initial_viable_biomass = 0.0
        self._K_adh = self.cfg.adhesion_matrix()
        self._rng = np.random.default_rng(0)

    def _allocate_buffers(self, max_cells: int) -> None:
        self.max_cells = int(max_cells)
        cfg = self.cfg
        W = self._window_size
        G = int(cfg.G)

        self.x = np.zeros((max_cells, 3), dtype=np.float64)
        self.w_bio = np.zeros((max_cells,), dtype=np.float64)
        self.d_deb = np.zeros((max_cells,), dtype=np.float64)
        self.fate = np.zeros((max_cells,), dtype=np.int64)
        self.z = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self.H = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self.niche_anchor = np.zeros((max_cells,), dtype=np.float64)

        self.c_grid = np.full((G, G, G), float(cfg.c_ext), dtype=np.float64)
        self.w_grid = np.zeros((G, G, G), dtype=np.float64)

        # Particle scratch buffers
        self._m_buf = np.zeros((max_cells,), dtype=np.float64)
        self._F_mech_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._rho_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._u_buf = np.zeros((max_cells, cfg.d_u), dtype=np.float64)
        self._grad_w_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._w_loc_prev_buf = np.zeros((max_cells,), dtype=np.float64)
        self._w_loc_post_buf = np.zeros((max_cells,), dtype=np.float64)
        self._z_next_buf = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self._H_next_buf = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self._V_O2_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_apop_buf = np.zeros((max_cells,), dtype=np.float64)
        self._gamma_01_buf = np.zeros((max_cells,), dtype=np.float64)
        self._gamma_12_buf = np.zeros((max_cells,), dtype=np.float64)
        self._chi_buf = np.zeros((max_cells,), dtype=np.float64)
        self._x_sub_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._x_post_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._w_pre_buf = np.zeros((max_cells,), dtype=np.float64)
        self._d_next_buf = np.zeros((max_cells,), dtype=np.float64)

        # 3D CSR spatial cell-list buffers
        self._h_bin = float(cfg.r_cut)
        self._n_bins_x = max(1, int(math.ceil((2.0 * float(cfg.L)) / self._h_bin)))
        n_bins = self._n_bins_x ** 3
        self._cell_bin = np.zeros((max_cells,), dtype=np.int32)
        self._sorted_idx = np.zeros((max_cells,), dtype=np.int32)
        self._bin_counts = np.zeros((n_bins,), dtype=np.int32)
        self._bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
        self._bin_cursor = np.zeros((n_bins,), dtype=np.int32)

        # 3D PDE scratch grids
        self._grad_x_grid = np.zeros((G, G, G), dtype=np.float64)
        self._grad_y_grid = np.zeros((G, G, G), dtype=np.float64)
        self._grad_z_grid = np.zeros((G, G, G), dtype=np.float64)
        self._rho_m_grid = np.zeros((G, G, G), dtype=np.float64)
        self._gamma_bath_grid = np.zeros((G, G, G), dtype=np.float64)
        self._kappa_c_grid = np.zeros((G, G, G), dtype=np.float64)
        self._s_c_minus_grid = np.zeros((G, G, G), dtype=np.float64)
        self._kappa_w_grid = np.zeros((G, G, G), dtype=np.float64)
        self._s_w_plus_grid = np.zeros((G, G, G), dtype=np.float64)
        self._rhs_c_grid = np.zeros((G, G, G), dtype=np.float64)
        self._rhs_w_grid = np.zeros((G, G, G), dtype=np.float64)
        self._inv_denom_c_grid = np.zeros((G, G, G), dtype=np.float64)
        self._inv_denom_w_grid = np.zeros((G, G, G), dtype=np.float64)
        self._c_prev_sub_grid = np.zeros((G, G, G), dtype=np.float64)
        self._w_prev_sub_grid = np.zeros((G, G, G), dtype=np.float64)

    def _w_ext_for_regime(self, regime: str) -> float:
        if regime == "uniform_wnt_cyst":
            return float(self.cfg.w_ext_cyst)
        if regime == "physiological_budding":
            return float(self.cfg.w_ext_budding)
        if regime == "wnt_withdrawal_collapse":
            return float(self.cfg.w_ext_withdrawal)
        raise ValueError(f"Unknown regime={regime!r}; expected one of {VALID_REGIMES}.")

    def init_organoid(
        self,
        regime: str = "physiological_budding",
        seed: int = 0,
        n_cells: int = 320,
        radius: float = 0.36,
        n_foci: int = 5,
    ) -> OrganoidState:
        """Initialize a 3D spherical stem-cell aggregate with deterministic seeding."""
        if regime not in VALID_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}; expected one of {VALID_REGIMES}.")
        n = int(n_cells)
        if n < 1 or n > self.max_cells:
            raise ValueError(f"n_cells={n} out of valid range [1, {self.max_cells}].")

        cfg = self.cfg
        G = int(cfg.G)
        self.regime = str(regime)
        self._rng = np.random.default_rng(int(seed) + 101 * VALID_REGIMES.index(regime))
        pos_rng = np.random.default_rng(int(seed))

        self.x.fill(0.0)
        self.w_bio.fill(0.0)
        self.d_deb.fill(0.0)
        self.fate.fill(LGR5_STEM)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.niche_anchor.fill(0.0)

        self.n_active = n
        self.n_init = n
        self.step_idx = 0
        self.t = 0.0
        self.max_R_cons = 0.0
        self.nan_count = 0
        self.slot_overflow_count = 0

        # Deterministic 3D Fibonacci-sphere volumetric packing + small jitter
        idx = np.arange(n, dtype=np.float64)
        u_shell = (idx + 0.5) / float(n)
        r_pts = float(radius) * (u_shell ** (1.0 / 3.0))
        # Golden spiral angles on sphere with seed-dependent rotation
        z_ang = 1.0 - 2.0 * ((idx * GOLDEN_ANGLE_INV + float(pos_rng.uniform(0.0, 1.0))) % 1.0)
        r_xy = np.sqrt(np.maximum(0.0, 1.0 - z_ang * z_ang))
        phi = 2.0 * math.pi * (idx * GOLDEN_ANGLE_INV + float(pos_rng.uniform(0.0, 1.0)))
        pts = np.stack([r_pts * r_xy * np.cos(phi), r_pts * r_xy * np.sin(phi), r_pts * z_ang], axis=-1)
        pts += pos_rng.normal(0.0, 0.02 * float(cfg.r_eq), size=(n, 3))
        bound = float(cfg.L - cfg.r_eq)
        self.x[:n] = np.clip(pts, -bound, bound)

        self.w_bio[:n] = float(cfg.w_init)
        self.d_deb[:n] = 0.0
        self.fate[:n] = LGR5_STEM
        self.initial_viable_biomass = float(np.sum(self.w_bio[:n]))

        w_ext = self._w_ext_for_regime(regime)
        self.c_grid.fill(float(cfg.c_ext))
        self.w_grid.fill(w_ext)

        # Localized Paneth/niche Wnt foci on outer surface in physiological_budding
        if regime == "physiological_budding":
            radii = np.sqrt(np.sum(self.x[:n] ** 2, axis=1) + 1e-16)
            outer_idx = np.flatnonzero(radii >= 0.78 * float(radius))
            if outer_idx.size < n_foci:
                outer_idx = np.arange(n, dtype=np.int64)

            # Generate evenly spaced unit directions rotated randomly by seed
            m_foci = int(n_foci)
            f_idx = np.arange(m_foci, dtype=np.float64)
            fz = 1.0 - 2.0 * (f_idx + 0.5) / float(m_foci)
            fr = np.sqrt(np.maximum(0.0, 1.0 - fz * fz))
            fphi = 2.0 * math.pi * f_idx * GOLDEN_ANGLE_INV
            foci_dirs = np.stack([fr * np.cos(fphi), fr * np.sin(fphi), fz], axis=-1)
            # Random 3D rotation via QR decomposition
            q_mat, _ = np.linalg.qr(pos_rng.normal(size=(3, 3)))
            if np.linalg.det(q_mat) < 0.0:
                q_mat[:, 0] *= -1.0
            foci_dirs = foci_dirs @ q_mat.T

            outer_unit = self.x[outer_idx] / radii[outer_idx, None]
            for d_vec in foci_dirs:
                dots = outer_unit @ d_vec
                top_k = outer_idx[np.argsort(dots)[-4:]]
                self.niche_anchor[top_k] = 1.0

            # Pre-equilibrate Wnt field briefly on the initial configuration so hotspots are present at t=0
            np.clip(self.w_bio[:n] + self.d_deb[:n], 0.0, 1.0, out=self._m_buf[:n])
            self._u_buf[:n, 0] = w_ext
            self._u_buf[:n, 1] = float(cfg.c_ext)
            self._V_O2_buf[:n] = 0.0
            _cic_splat_3d(
                self.x, self.w_bio, self._m_buf, self.niche_anchor, self._u_buf, self._V_O2_buf,
                n, G, cfg.L, cfg.K_m, cfg.V_w_uptake, cfg.K_mw, cfg.s_w_niche,
                self._rho_m_grid, self._kappa_c_grid, self._s_c_minus_grid,
                self._kappa_w_grid, self._s_w_plus_grid,
            )
            _solve_2field_3d_patankar_rbgs(
                self.c_grid, self.w_grid, self._rho_m_grid, self._gamma_bath_grid,
                self._kappa_c_grid, self._s_c_minus_grid, self._kappa_w_grid, self._s_w_plus_grid,
                self._rhs_c_grid, self._rhs_w_grid, self._c_prev_sub_grid, self._w_prev_sub_grid,
                float(cfg.c_ext), w_ext, float(cfg.gamma_0), float(cfg.rho_seal),
                float(cfg.D_c), float(cfg.D_w), float(cfg.lambda_w),
                cfg.dx, cfg.dt_sub, 2, int(cfg.K_rb), int(cfg.K_rb_max), float(cfg.rb_tol), G,
            )

        # Populate initial sensory history buffer H(0)
        np.clip(self.w_bio[:n] + self.d_deb[:n], 0.0, 1.0, out=self._m_buf[:n])
        _build_cell_list_3d(
            self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
            self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
        )
        _cic_gather_scalar_3d(self.x, n, G, cfg.L, self.w_grid, self._w_loc_prev_buf)
        k_bud_eff = 0.0 if regime == "uniform_wnt_cyst" else float(cfg.k_bud_protrusion)
        _compute_organoid_forces_3d(
            self.x, self.w_bio, self._m_buf, self.fate, self._w_loc_prev_buf,
            n, self.n_init, self._n_bins_x,
            self._cell_bin, self._bin_offsets, self._sorted_idx,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, self._K_adh,
            cfg.R_base, cfg.R_max_target, cfg.k_lumen_pressure, cfg.k_cortical_tension,
            k_bud_eff, cfg.w_buckling,
            self._F_mech_buf, self._rho_loc_buf,
        )
        _compute_grad_3d(
            self.w_grid, G, cfg.dx, self._grad_x_grid, self._grad_y_grid, self._grad_z_grid,
        )
        _cic_gather_3d(
            self.x, n, G, cfg.L,
            self.w_grid, self.c_grid,
            self._grad_x_grid, self._grad_y_grid, self._grad_z_grid,
            self._rho_loc_buf, self._u_buf, self._grad_w_buf,
        )
        for tau in range(self._window_size):
            self.H[:n, tau, :] = self._u_buf[:n]

        return self.snapshot()

    def snapshot(self) -> OrganoidState:
        """Return a deep snapshot of the current organoid state."""
        n = self.n_active
        return OrganoidState(
            x=self.x[:n].copy(),
            w_bio=self.w_bio[:n].copy(),
            d_deb=self.d_deb[:n].copy(),
            fate=self.fate[:n].copy(),
            z=self.z[:n].copy(),
            H=self.H[:n].copy(),
            niche_anchor=self.niche_anchor[:n].copy(),
            c_grid=self.c_grid.copy(),
            w_grid=self.w_grid.copy(),
            n_active=int(n),
            step_idx=int(self.step_idx),
            t=float(self.t),
            regime=str(self.regime),
            max_R_cons=float(self.max_R_cons),
            nan_count=int(self.nan_count),
            initial_viable_biomass=float(self.initial_viable_biomass),
            n_init=int(self.n_init),
        )

    @property
    def state(self) -> OrganoidState:
        """Expose current deep snapshot as `.state` for ergonomic inspection."""
        return self.snapshot()

    def step(self, dt: Optional[float] = None) -> Dict[str, Any]:
        """Advance the 3D organoid simulation by one macro-step with per-substep FVM audit."""
        cfg = self.cfg
        dt_val = float(cfg.dt if dt is None else dt)
        m_pde = int(cfg.M_pde)
        m_mech = int(cfg.M_mech)
        dt_sub = dt_val / float(m_pde)
        dt_mech = dt_val / float(m_mech)
        G = int(cfg.G)
        dx_grid = cfg.dx
        c_ext_f = float(cfg.c_ext)
        w_ext_f = self._w_ext_for_regime(self.regime)
        k_bud_eff = 0.0 if self.regime == "uniform_wnt_cyst" else float(cfg.k_bud_protrusion)

        n = self.n_active
        if n > 0:
            np.clip(self.w_bio[:n] + self.d_deb[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_3d(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            _cic_gather_scalar_3d(self.x, n, G, cfg.L, self.w_grid, self._w_loc_prev_buf)
            _compute_organoid_forces_3d(
                self.x, self.w_bio, self._m_buf, self.fate, self._w_loc_prev_buf,
                n, self.n_init, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, self._K_adh,
                cfg.R_base, cfg.R_max_target, cfg.k_lumen_pressure, cfg.k_cortical_tension,
                k_bud_eff, cfg.w_buckling,
                self._F_mech_buf, self._rho_loc_buf,
            )
            _compute_grad_3d(
                self.w_grid, G, dx_grid, self._grad_x_grid, self._grad_y_grid, self._grad_z_grid,
            )
            _cic_gather_3d(
                self.x, n, G, cfg.L,
                self.w_grid, self.c_grid,
                self._grad_x_grid, self._grad_y_grid, self._grad_z_grid,
                self._rho_loc_buf, self._u_buf, self._grad_w_buf,
            )

            # Branchless OrganoidTANCell micro-step
            _run_organoid_micro_nb_inplace(
                self._u_buf, self.z, self.H, self.fate, n, dt_val, self.weights,
                self._z_next_buf, self._H_next_buf,
                self._V_O2_buf, self._r_prol_buf, self._r_apop_buf,
                self._gamma_01_buf, self._gamma_12_buf, self._chi_buf,
            )

            # Volumetric 1/dx^3 3D CIC splat
            _cic_splat_3d(
                self.x, self.w_bio, self._m_buf, self.niche_anchor,
                self._u_buf, self._V_O2_buf,
                n, G, cfg.L, cfg.K_m, cfg.V_w_uptake, cfg.K_mw, cfg.s_w_niche,
                self._rho_m_grid, self._kappa_c_grid, self._s_c_minus_grid,
                self._kappa_w_grid, self._s_w_plus_grid,
            )
        else:
            self._rho_m_grid.fill(0.0)
            self._kappa_c_grid.fill(0.0)
            self._s_c_minus_grid.fill(0.0)
            self._kappa_w_grid.fill(0.0)
            self._s_w_plus_grid.fill(0.0)

        _compute_gamma_bath_3d(
            self._rho_m_grid, float(cfg.gamma_0), float(cfg.rho_seal), G, self._gamma_bath_grid,
        )

        # Stage 3b: Adaptive 7-point 3D Patankar-IMEX RB-GS + per-substep conservation audit
        step_sub_R_cons = 0.0
        max_sweeps_used = 0
        vo2_chk = self._V_O2_buf[:n] if n > 0 else np.zeros((1,), dtype=np.float64)
        rp_chk = self._r_prol_buf[:n] if n > 0 else np.zeros((1,), dtype=np.float64)
        ra_chk = self._r_apop_buf[:n] if n > 0 else np.zeros((1,), dtype=np.float64)
        g01_chk = self._gamma_01_buf[:n] if n > 0 else np.zeros((1,), dtype=np.float64)
        g12_chk = self._gamma_12_buf[:n] if n > 0 else np.zeros((1,), dtype=np.float64)
        chi_chk = self._chi_buf[:n] if n > 0 else np.zeros((1,), dtype=np.float64)

        skip_w_solve = bool(
            w_ext_f == 0.0
            and not np.any(self.w_grid != 0.0)
            and not np.any(self._s_w_plus_grid != 0.0)
        )
        for _sub in range(m_pde):
            sweeps, _ = _solve_2field_3d_patankar_rbgs_substep(
                self.c_grid, self.w_grid, self._gamma_bath_grid,
                self._kappa_c_grid, self._s_c_minus_grid,
                self._kappa_w_grid, self._s_w_plus_grid,
                self._rhs_c_grid, self._rhs_w_grid,
                self._inv_denom_c_grid, self._inv_denom_w_grid,
                self._c_prev_sub_grid, self._w_prev_sub_grid,
                c_ext_f, w_ext_f, float(cfg.D_c), float(cfg.D_w), float(cfg.lambda_w),
                dx_grid, dt_sub, int(cfg.K_rb), int(cfg.K_rb_max), float(cfg.rb_tol), G,
                skip_w_solve,
            )
            if sweeps > max_sweeps_used:
                max_sweeps_used = sweeps
            sub_res = compute_organoid_conservation_residual(
                self._c_prev_sub_grid,
                self.c_grid,
                self._w_prev_sub_grid,
                self.w_grid,
                vo2_chk,
                rp_chk,
                ra_chk,
                g01_chk,
                g12_chk,
                chi_chk,
                gamma_bath=self._gamma_bath_grid,
                kappa_c=self._kappa_c_grid,
                s_c_minus=self._s_c_minus_grid,
                kappa_w=self._kappa_w_grid,
                s_w_plus=self._s_w_plus_grid,
                c_ext=c_ext_f,
                w_ext=w_ext_f,
                D_c=float(cfg.D_c),
                D_w=float(cfg.D_w),
                lambda_w=float(cfg.lambda_w),
                dx=dx_grid,
                L=float(cfg.L),
                dt_sub=dt_sub,
                delta_w_mit=0.0,
                V_O2_cap=float(cfg.V_O2_cap),
                r_prol_cap=float(cfg.r_prol_cap),
                r_apop_cap=float(cfg.r_apop_cap),
                gamma_01_cap=float(cfg.gamma_01_cap),
                gamma_12_cap=float(cfg.gamma_12_cap),
                chi_cap=float(cfg.chi_cap),
                mass_tol=float(cfg.mass_tol),
                mitosis_tol=float(cfg.mitosis_tol),
                rate_tol=float(cfg.rate_tol),
            )
            if sub_res["R_cons"] > step_sub_R_cons:
                step_sub_R_cons = sub_res["R_cons"]

        # Stage 4: Overdamped mechanics, biomass/debris, cavitation pruning, mitosis & lineage transitions
        k_div = 0
        n_pruned = 0
        delta_w_mit = 0.0
        n_post_mit = n

        if n > 0:
            bound = float(cfg.L - cfg.r_eq)
            _position_step_3d(
                self.x, self.w_bio, self._F_mech_buf, self._grad_w_buf, self._chi_buf,
                n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
            )
            for _sub_m in range(1, m_mech):
                np.copyto(self._x_sub_buf[:n], self._x_post_buf[:n])
                _build_cell_list_3d(
                    self._x_sub_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                    self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
                )
                _cic_gather_scalar_3d(self._x_sub_buf, n, G, cfg.L, self.w_grid, self._w_loc_prev_buf)
                _compute_organoid_forces_3d(
                    self._x_sub_buf, self.w_bio, self._m_buf, self.fate, self._w_loc_prev_buf,
                    n, self.n_init, self._n_bins_x,
                    self._cell_bin, self._bin_offsets, self._sorted_idx,
                    cfg.r_eq, cfg.r_cut, cfg.k_rep, self._K_adh,
                    cfg.R_base, cfg.R_max_target, cfg.k_lumen_pressure, cfg.k_cortical_tension,
                    k_bud_eff, cfg.w_buckling,
                    self._F_mech_buf, self._rho_loc_buf,
                )
                _position_step_3d(
                    self._x_sub_buf, self.w_bio, self._F_mech_buf, self._grad_w_buf, self._chi_buf,
                    n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
                )

            # Hypoxic lumen cavitation boost: low oxygen c_loc < c_cavitation elevates r_apop cleanly
            c_loc_pre = self._u_buf[:n, 1]
            hypoxic_deficit = np.maximum(0.0, (float(cfg.c_cavitation) - c_loc_pre) / max(float(cfg.c_cavitation), 1e-8))
            r_apop_eff = np.clip(
                self._r_apop_buf[:n] + 0.45 * hypoxic_deficit,
                0.0,
                float(cfg.r_apop_cap),
            )
            self._r_apop_buf[:n] = r_apop_eff

            _biomass_debris_3d(
                self.w_bio, self.d_deb, self._r_prol_buf, self._r_apop_buf,
                n, dt_val, cfg.eta_deb, cfg.lambda_clr,
                self._w_pre_buf, self._d_next_buf,
            )

            self.x[:n] = self._x_post_buf[:n]
            self.z[:n] = self._z_next_buf[:n]
            self.H[:n] = self._H_next_buf[:n]
            self.w_bio[:n] = self._w_pre_buf[:n]
            self.d_deb[:n] = self._d_next_buf[:n]

            # Gather updated w_loc for post-step mitosis niche fate & transitions
            _cic_gather_scalar_3d(self.x, n, G, cfg.L, self.w_grid, self._w_loc_post_buf)

            # Conservative mitosis (w_bio >= w_div and n < max_cells)
            parent_idx = np.flatnonzero(self.w_bio[:n] >= float(cfg.w_div))
            n_parents = int(parent_idx.size)
            if n_parents > 0:
                order = np.lexsort((parent_idx, -self.w_bio[parent_idx]))
                sorted_parents = parent_idx[order]
                n_vacant = self.max_cells - n
                k_div = min(n_parents, n_vacant)
                if n_parents > n_vacant:
                    self.slot_overflow_count += n_parents - n_vacant

                if k_div > 0:
                    p_sel = sorted_parents[:k_div]
                    d_sel = np.arange(n, n + k_div, dtype=np.int64)
                    w_pre_sel = self.w_bio[p_sel].copy()
                    w_tot_pre = float(np.sum(w_pre_sel))

                    # Unit offset direction: along Wnt gradient or deterministic 3D golden spiral
                    grad_p = self._grad_w_buf[p_sel]
                    gnorm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
                    u_grad = grad_p / gnorm_p
                    p_f = p_sel.astype(np.float64)
                    dz_g = 1.0 - 2.0 * (((p_f * GOLDEN_ANGLE_INV) % 1.0))
                    rxy_g = np.sqrt(np.maximum(0.0, 1.0 - dz_g * dz_g))
                    phi_g = 2.0 * math.pi * (p_f * GOLDEN_ANGLE_INV)
                    u_gold = np.stack([rxy_g * np.cos(phi_g), rxy_g * np.sin(phi_g), dz_g], axis=-1)
                    u_hat = np.where(gnorm_p > 1e-5, u_grad, u_gold)

                    x_daughter = np.clip(self.x[p_sel] + 0.45 * float(cfg.r_eq) * u_hat, -bound, bound)
                    half_w = 0.5 * w_pre_sel

                    self.x[d_sel] = x_daughter
                    self.z[d_sel] = self.z[p_sel]
                    self.H[d_sel] = self.H[p_sel]
                    self.w_bio[p_sel] = half_w
                    self.w_bio[d_sel] = half_w
                    self.d_deb[d_sel] = 0.0

                    # Conservative daughter fate assignment
                    p_fate = self.fate[p_sel]
                    p_wloc = self._w_loc_post_buf[p_sel]
                    d_fate = np.where(
                        p_fate == LGR5_STEM,
                        np.where(p_wloc >= float(cfg.w_niche_thresh), LGR5_STEM, TRANSIT_AMPLIFYING),
                        p_fate,
                    )
                    self.fate[d_sel] = d_fate

                    # Surface Paneth/niche retention: outermost daughter/parent retains niche_anchor
                    m_cur = np.clip(self.w_bio[:n] + self.d_deb[:n], 0.0, 1.0)
                    msum = float(np.sum(m_cur))
                    cent = (
                        np.sum(m_cur[:, None] * self.x[:n], axis=0) / msum
                        if msum > 1e-12
                        else np.mean(self.x[:n], axis=0)
                    )
                    rp_dist = np.sum((self.x[p_sel] - cent[None, :]) ** 2, axis=1)
                    rd_dist = np.sum((x_daughter - cent[None, :]) ** 2, axis=1)
                    p_anchor = self.niche_anchor[p_sel].copy()
                    daughter_outer = rd_dist >= rp_dist
                    self.niche_anchor[p_sel] = np.where(daughter_outer, 0.0, p_anchor)
                    self.niche_anchor[d_sel] = np.where(daughter_outer, p_anchor, 0.0)

                    w_tot_post = float(np.sum(self.w_bio[p_sel]) + np.sum(self.w_bio[d_sel]))
                    delta_w_mit = w_tot_post - w_tot_pre
                    n_post_mit = n + k_div

            # Recycle lysed lumen/apoptotic slots (w_bio + d_deb < prune_mass_tol)
            keep_mask = (self.w_bio[:n_post_mit] + self.d_deb[:n_post_mit]) >= float(cfg.prune_mass_tol)
            n_kept = int(np.sum(keep_mask))
            n_pruned = n_post_mit - n_kept
            if n_pruned > 0:
                if n_kept > 0:
                    self.x[:n_kept] = self.x[:n_post_mit][keep_mask]
                    self.w_bio[:n_kept] = self.w_bio[:n_post_mit][keep_mask]
                    self.d_deb[:n_kept] = self.d_deb[:n_post_mit][keep_mask]
                    self.fate[:n_kept] = self.fate[:n_post_mit][keep_mask]
                    self.z[:n_kept] = self.z[:n_post_mit][keep_mask]
                    self.H[:n_kept] = self.H[:n_post_mit][keep_mask]
                    self.niche_anchor[:n_kept] = self.niche_anchor[:n_post_mit][keep_mask]
                self.x[n_kept:n_post_mit] = 0.0
                self.w_bio[n_kept:n_post_mit] = 0.0
                self.d_deb[n_kept:n_post_mit] = 0.0
                self.fate[n_kept:n_post_mit] = LGR5_STEM
                self.z[n_kept:n_post_mit] = 0.0
                self.H[n_kept:n_post_mit] = 0.0
                self.niche_anchor[n_kept:n_post_mit] = 0.0
            n_final = n_kept

            # Seeded discrete lineage transitions (separated from branchless micro-kernel)
            if n_final > 0:
                # Recompute post-prune/post-mitosis gamma_01 and gamma_12 cleanly
                # For original surviving cells we have stored rates; for new daughters use local parent rates (or micro rates)
                # Simply map surviving pre-prune indices or use micro-step outputs over n_final via kept mapping
                if n_pruned > 0:
                    kept_idx = np.flatnonzero(keep_mask)
                else:
                    kept_idx = np.arange(n_post_mit, dtype=np.int64)

                # Build gamma_01 and gamma_12 aligned to [0..n_final-1]
                g01_full = np.zeros((n_post_mit,), dtype=np.float64)
                g12_full = np.zeros((n_post_mit,), dtype=np.float64)
                g01_full[:n] = self._gamma_01_buf[:n]
                g12_full[:n] = self._gamma_12_buf[:n]
                if k_div > 0:
                    p_sel = sorted_parents[:k_div]
                    g01_full[n:n_post_mit] = self._gamma_01_buf[p_sel]
                    g12_full[n:n_post_mit] = self._gamma_12_buf[p_sel]

                g01_cur = g01_full[kept_idx]
                g12_cur = g12_full[kept_idx]
                draws = self._rng.random(n_final)

                fate_cur = self.fate[:n_final]
                p01 = 1.0 - np.exp(-np.maximum(g01_cur, 0.0) * dt_val)
                p12 = 1.0 - np.exp(-np.maximum(g12_cur, 0.0) * dt_val)

                stem_to_ta = (fate_cur == LGR5_STEM) & (draws < p01)
                ta_to_diff = (fate_cur == TRANSIT_AMPLIFYING) & (draws < p12)
                fate_cur[stem_to_ta] = TRANSIT_AMPLIFYING
                fate_cur[ta_to_diff] = DIFFERENTIATED_EPITHELIAL
        else:
            n_final = 0

        self.n_active = n_final
        self.step_idx += 1
        self.t += dt_val

        # Mitosis conservation & array finiteness audit
        mit_viol = (
            max(0.0, abs(float(delta_w_mit)) - float(cfg.mitosis_tol))
            if math.isfinite(float(delta_w_mit))
            else 1.0
        )
        arrays_check = [
            self.c_grid,
            self.w_grid,
            self.x[:n_final],
            self.w_bio[:n_final],
            self.d_deb[:n_final],
            self.z[:n_final],
        ]
        if n > 0:
            arrays_check.extend(
                [
                    self._V_O2_buf[:n],
                    self._r_prol_buf[:n],
                    self._r_apop_buf[:n],
                    self._gamma_01_buf[:n],
                    self._gamma_12_buf[:n],
                    self._chi_buf[:n],
                ]
            )
        step_nan = sum(int(np.sum(~np.isfinite(a))) for a in arrays_check)
        total_check = sum(a.size for a in arrays_check)
        nonfinite_viol = float(step_nan / total_check) if total_check > 0 else 0.0

        step_R_cons = float(step_sub_R_cons + mit_viol + nonfinite_viol)
        self.nan_count += int(step_nan)
        if step_R_cons > self.max_R_cons:
            self.max_R_cons = step_R_cons

        return {
            "step_idx": int(self.step_idx),
            "t": float(self.t),
            "n_active": int(n_final),
            "R_cons": float(step_R_cons),
            "max_R_cons": float(self.max_R_cons),
            "nan_count": int(self.nan_count),
            "n_divisions": int(k_div),
            "n_pruned": int(n_pruned),
            "rbgs_sweeps": int(max_sweeps_used),
        }

    def run_regime(
        self,
        regime: str,
        seed: int = 0,
        n_steps: int = 80,
        n_cells: int = 320,
        radius: float = 0.36,
        n_foci: int = 5,
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """Initialize and simulate one full 3D organoid trajectory under `regime`."""
        init_state = self.init_organoid(
            regime=regime,
            seed=seed,
            n_cells=n_cells,
            radius=radius,
            n_foci=n_foci,
        )
        history: List[Dict[str, Any]] = []
        if record_history:
            history.append(
                {
                    "step_idx": 0,
                    "t": 0.0,
                    **compute_organoid_metrics(init_state),
                }
            )

        for _ in range(int(n_steps)):
            self.step()
            if record_history:
                cur_state = self.snapshot()
                history.append(
                    {
                        "step_idx": int(self.step_idx),
                        "t": float(self.t),
                        **compute_organoid_metrics(cur_state),
                    }
                )

        final_state = self.snapshot()
        final_metrics = compute_organoid_metrics(final_state)
        return {
            "regime": str(regime),
            "seed": int(seed),
            "final_state": final_state,
            "final_metrics": final_metrics,
            "history": history,
            "R_cons_max": float(final_state.max_R_cons),
            "nan_count": int(final_state.nan_count),
        }


__all__ = [
    "LGR5_STEM",
    "TRANSIT_AMPLIFYING",
    "DIFFERENTIATED_EPITHELIAL",
    "NUM_FATES",
    "FATE_NAMES",
    "VALID_REGIMES",
    "DEFAULT_V_O2_CAP",
    "DEFAULT_R_PROL_CAP",
    "DEFAULT_R_APOP_CAP",
    "DEFAULT_GAMMA_01_CAP",
    "DEFAULT_GAMMA_12_CAP",
    "DEFAULT_CHI_CAP",
    "DEFAULT_WINDOW_SIZE",
    "MASS_TOL",
    "MITOSIS_TOL",
    "RATE_TOL",
    "OrganoidSimConfig",
    "OrganoidTANCell",
    "OrganoidNumpyWeights",
    "OrganoidState",
    "Organoid3DSimulator",
    "count_parameters",
    "latent_bound_Bz",
    "extract_organoid_numpy_weights",
    "forward_step_numpy",
    "eval_organoid_micro_nb",
    "verify_pytorch_numba_parity",
    "compute_organoid_conservation_residual",
    "compute_organoid_metrics",
]
