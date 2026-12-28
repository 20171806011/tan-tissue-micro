"""Physics-Locked CardiacTANCell (709 trainable params), Conservation Residual,
and Multi-Rate Coupled Macro-Micro Cardiac Electro-Mechanics Simulator.

Implements SPEC §4 for Phase 3b (`research_phase3_cardiac_bocf`):
1. `CardiacTANCell`: 709 trainable parameters (FP32 = 2,836 B < 3.0 KB),
   strictly O(1)-in-W, Stage 1 rectified surprise gate, Stage 2 2-head P1-A
   1D metric band-pass temporal attention, Stage 3 bias-free surprise modulation,
   Stage 4 dissipative latent ODE with exact `exp_euler` integration guaranteeing
   ||z||_inf <= B_z unconditionally, and Stage 5 physics-locked conductance and
   remodeling readouts (V_o2, g_Kr_factor, g_CaL_factor, D_fibrosis_factor).
2. `compute_cardiac_conservation_residual`: Evaluates O(N + nnz) physical
   invariants across gating variables (v, w, s in [0, 1]), voltage bounds
   (u in [0, u_max_cap]), conductance bounds, finiteness, and anisotropic CSR /
   dense Laplacian row-sum zero, off-diagonal non-negativity, and symmetry.
3. `CoupledCardiacSimulator` & `run_coupled_macro_micro_rollout`: Couples slow
   macro remodeling steps (dt_macro = 0.25) to fast 4-variable BOCF 0D burst
   electrophysiology (dt_ep = 0.05 ms) and optional 2D cross-field S1-S2 tissue
   spiral-wave reentry protocols with R_cons == 0.0 verification at every step.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import importlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Physical & Architectural Defaults (SPEC §4.1 & §4.2)
# ---------------------------------------------------------------------------

DEFAULT_V_O2_CAP = 0.0040
DEFAULT_U_MAX_CAP = 2.0
DEFAULT_WINDOW_SIZE = 5

G_KR_MIN = 0.15
G_KR_MAX = 1.20
G_KR_SPAN = G_KR_MAX - G_KR_MIN  # 1.05

G_CAL_MIN = 0.50
G_CAL_MAX = 1.80
G_CAL_SPAN = G_CAL_MAX - G_CAL_MIN  # 1.30

D_FIB_MIN = 0.10
D_FIB_MAX = 1.00
D_FIB_SPAN = D_FIB_MAX - D_FIB_MIN  # 0.90

ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Any], float, int]


def _import_bocf_solver() -> Any:
    """Safely import `bocf_ep_solver` regardless of package vs. local invocation."""
    pkg_dir = str(Path(__file__).resolve().parent)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    if __package__:
        try:
            return importlib.import_module(f"{__package__}.bocf_ep_solver")
        except ImportError:
            pass
    return importlib.import_module("bocf_ep_solver")


# ---------------------------------------------------------------------------
# Parameter & Latent Bound Helpers (Compatible with tan_tissue.trust_diagnostics)
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in ``model``."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_latent_bound_Bz(model: Any) -> float:
    """Compute exact dissipative invariant ball radius B_z = max_k (alpha_{z,k} / lambda_k).

    Compatible with ``tan_tissue.trust_diagnostics.compute_latent_bound_Bz``.
    """
    if hasattr(model, "alpha_z_raw") and hasattr(model, "lambda_raw"):
        with torch.no_grad():
            alpha_z = F.softplus(model.alpha_z_raw)
            lam = 0.10 + F.softplus(model.lambda_raw)
            lam_max = getattr(model, "lambda_max", None)
            if lam_max is not None:
                lam = torch.clamp(lam, max=float(lam_max))
            return float((alpha_z / torch.clamp(lam, min=1e-12)).max().item())
    if hasattr(model, "alpha_z") and hasattr(model, "lam"):
        az = np.asarray(model.alpha_z, dtype=np.float64)
        lm = np.asarray(model.lam, dtype=np.float64)
        return float(np.max(az / np.maximum(lm, 1e-12)))
    raise TypeError(f"Cannot compute compute_latent_bound_Bz for type {type(model)!r}")


latent_bound_Bz = compute_latent_bound_Bz


def parameter_breakdown(model: nn.Module) -> Dict[str, Any]:
    """Return exact per-block parameter count, FP32 footprint, and KB summary."""
    if isinstance(model, CardiacTANCell):
        p_eps = int(model.eps_raw.numel())
        p_q = int(sum(p.numel() for m in model.q_projs for p in m.parameters() if p.requires_grad))
        p_k = int(sum(p.numel() for m in model.k_projs for p in m.parameters() if p.requires_grad))
        p_v = int(sum(p.numel() for m in model.v_projs for p in m.parameters() if p.requires_grad))
        p_gamma = int(model.gamma_raw.numel())
        p_attn = p_q + p_k + p_v + p_gamma
        p_ws = int(sum(p.numel() for p in model.W_s.parameters() if p.requires_grad))
        p_state_mlp = int(sum(p.numel() for p in model.state_mlp.parameters() if p.requires_grad))
        p_rates = int(model.alpha_z_raw.numel() + model.lambda_raw.numel())
        p_latent = p_state_mlp + p_rates
        p_ro0 = int(sum(p.numel() for p in model.readout_mlp[0].parameters() if p.requires_grad))
        p_ro1 = int(sum(p.numel() for p in model.readout_mlp[2].parameters() if p.requires_grad))
        p_readout = p_ro0 + p_ro1
        total = p_eps + p_attn + p_ws + p_latent + p_readout
        fp32_bytes = total * 4
        return {
            "surprise_gate": p_eps,
            "attention": p_attn,
            "attention_q": p_q,
            "attention_k": p_k,
            "attention_v": p_v,
            "attention_gamma": p_gamma,
            "surprise_modulation": p_ws,
            "latent_ode": p_latent,
            "latent_state_mlp": p_state_mlp,
            "latent_rates": p_rates,
            "readout": p_readout,
            "readout_hidden": p_ro0,
            "readout_out": p_ro1,
            "total": total,
            "total_params": total,
            "fp32_bytes": fp32_bytes,
            "fp32_kb": float(fp32_bytes / 1024.0),
        }

    total = count_parameters(model)
    fp32_bytes = total * 4
    return {
        "total": total,
        "total_params": total,
        "fp32_bytes": fp32_bytes,
        "fp32_kb": float(fp32_bytes / 1024.0),
    }


def map_readouts_to_bocf_scales(readouts: Dict[str, Any]) -> Dict[str, Any]:
    """Attach ORIGINAL_REQUEST.md conductance aliases (`g_so_scale`, `g_si_scale`) to readout dict."""
    mapped = dict(readouts)
    if "g_Kr_factor" in mapped:
        mapped["g_so_scale"] = mapped["g_Kr_factor"]
    if "g_CaL_factor" in mapped:
        mapped["g_si_scale"] = mapped["g_CaL_factor"]
    return mapped


def _extract_cap_and_window(
    cfg: Optional[Any],
    window_size: Optional[int] = None,
    v_o2_cap: Optional[float] = None,
) -> Tuple[float, int]:
    if v_o2_cap is not None:
        cap = float(v_o2_cap)
    elif cfg is not None:
        cap = float(getattr(cfg, "V_o2_cap", getattr(cfg, "V_O2_cap", DEFAULT_V_O2_CAP)))
    else:
        cap = DEFAULT_V_O2_CAP
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"V_o2_cap must be finite and > 0, got {cap!r}")

    if window_size is not None:
        w = int(window_size)
    elif cfg is not None:
        w = int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
    else:
        w = DEFAULT_WINDOW_SIZE
    if w < 1:
        raise ValueError(f"window_size must be >= 1, got {w}")
    return cap, w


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


# ---------------------------------------------------------------------------
# CardiacTANCell (709 trainable parameters, FP32 = 2,836 B < 3.0 KB, O(1)-in-W)
# ---------------------------------------------------------------------------

class CardiacTANCell(nn.Module):
    """Physics-locked 709-parameter Cardiac Remodeling TAN-Cell (SPEC §4.1).

    Sensory vector u_tan in R^6:
        [c_O2, b_hERG, stretch, apd90_norm, di_norm, ead_load]
        where apd90_norm = apd90_ms / 300.0, di_norm = di_ms / 500.0.
    Latent state z in R^5:
        [z0 (hypoxia stress), z1 (hERG block memory), z2 (stretch/fibrosis),
         z3 (repolarization reserve depletion), z4 (Ca2+/EAD overload memory)]
    Physics-locked readouts (d_out = 4):
        - V_o2 in [0, V_o2_cap] (default V_o2_cap = 0.0040)
        - g_Kr_factor in [0.15, 1.20]
        - g_CaL_factor in [0.50, 1.80]
        - D_fibrosis_factor in [0.10, 1.00]
    """

    model_name = "CARDIAC_TAN"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        use_metric_bandpass: bool = True,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        init_preset: str = "cardiac_biophysical",
        window_size: Optional[int] = None,
        seed: int = 0,
        V_o2_cap: Optional[float] = None,
    ) -> None:
        super().__init__()
        if init_preset not in ("cardiac_biophysical", "random"):
            raise ValueError(
                f"Unsupported init_preset={init_preset!r}; expected 'cardiac_biophysical' or 'random'."
            )
        self.V_o2_cap, self.window_size = _extract_cap_and_window(
            cfg, window_size=window_size, v_o2_cap=V_o2_cap
        )
        self.use_metric_bandpass = bool(use_metric_bandpass)
        self.latent_integrator, self.lambda_max = _validate_latent_guardrails(
            latent_integrator, lambda_max, cfg=cfg
        )
        self.init_preset = str(init_preset)
        self.seed = int(seed)

        # Exact SPEC §4.1 dimensions
        self.d_u = 6
        self.d_z = 5
        self.d_out = 4
        self.n_heads = 2
        self.d_v = 2
        self.d_c = self.n_heads * self.d_v  # 4
        self.h_state = 16
        self.h_ro = 12

        # Stage 1: Rectified Surprise Gate (6 params)
        self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.0))

        # Stage 2: P1-A 2-Head 1D Metric Band-Pass Temporal Attention (24 + 14 + 28 + 2 = 68 params)
        self.q_projs = nn.ModuleList(
            [nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)]
        )
        self.k_projs = nn.ModuleList([nn.Linear(self.d_u, 1) for _ in range(self.n_heads)])
        self.v_projs = nn.ModuleList(
            [nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)]
        )
        self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 2.0))

        # Stage 3: Bias-Free Surprise Modulation (6 x 4 = 24 params)
        self.W_s = nn.Linear(self.d_u, self.d_c, bias=False)

        # Stage 4: Dissipative Latent State ODE Update (320 + 85 + 5 + 5 = 415 params)
        d_e = self.d_u + 2 * self.d_c + self.d_z  # 6 + 8 + 5 = 19
        self.state_mlp = nn.Sequential(
            nn.Linear(d_e, self.h_state),
            nn.Tanh(),
            nn.Linear(self.h_state, self.d_z),
            nn.Tanh(),
        )
        self.alpha_z_raw = nn.Parameter(torch.zeros(self.d_z))
        self.lambda_raw = nn.Parameter(torch.full((self.d_z,), -0.8))

        # Stage 5: Physics-Locked Conductance & Remodeling Readout Head (144 + 52 = 196 params)
        self.readout_mlp = nn.Sequential(
            nn.Linear(self.d_z + self.d_u, self.h_ro),
            nn.Tanh(),
            nn.Linear(self.h_ro, self.d_out),
        )

        if self.init_preset == "cardiac_biophysical":
            self._apply_cardiac_biophysical_preset()
        else:
            self._apply_random_init(seed=self.seed)

    def _apply_random_init(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for proj in (*self.q_projs, *self.k_projs, *self.v_projs):
                std = math.sqrt(2.0 / proj.weight.shape[1])
                proj.weight.normal_(0.0, std, generator=gen)
                if proj.bias is not None:
                    proj.bias.zero_()
            self.W_s.weight.normal_(0.0, math.sqrt(2.0 / self.d_u), generator=gen)
            for layer in (self.state_mlp[0], self.state_mlp[2], self.readout_mlp[0], self.readout_mlp[2]):
                std = math.sqrt(2.0 / layer.weight.shape[1])
                layer.weight.normal_(0.0, std, generator=gen)
                layer.bias.zero_()
            self.readout_mlp[2].bias.copy_(torch.tensor([-0.5, 1.4, -0.5, 2.5]))

    def _apply_cardiac_biophysical_preset(self) -> None:
        """Deterministic analytical cardiac electro-mechanics biophysical preset (SPEC §4.1)."""
        with torch.no_grad():
            # Stage 1: Surprise gate threshold eps ~ 0.0486
            self.eps_raw.fill_(-3.0)

            # Stage 2: 2-Head P1-A Attention (gamma ~ 2.127)
            self.gamma_raw.fill_(2.0)

            # Head 0: metabolic / drug / mechanical stress history (c_O2, b_hERG, stretch)
            # zu = [z0, z1, z2, z3, z4, c_O2, b_hERG, stretch, apd90_norm, di_norm, ead_load]
            self.q_projs[0].weight.copy_(
                torch.tensor([[0.25, 0.25, 0.20, 0.0, 0.0, -0.70, 0.85, 0.65, 0.0, 0.0, 0.0]])
            )
            self.q_projs[0].bias.zero_()
            self.k_projs[0].weight.copy_(torch.tensor([[-0.70, 0.85, 0.65, 0.0, 0.0, 0.0]]))
            self.k_projs[0].bias.zero_()
            # v0[0] = 0.50 - 0.50*c_O2 + 0.60*b_hERG, v0[1] = stretch
            self.v_projs[0].weight.copy_(
                torch.tensor(
                    [
                        [-0.50, 0.60, 0.00, 0.00, 0.00, 0.00],
                        [0.00, 0.00, 1.00, 0.00, 0.00, 0.00],
                    ]
                )
            )
            self.v_projs[0].bias.copy_(torch.tensor([0.50, 0.00]))

            # Head 1: EP biomarker history (apd90_norm, di_norm, ead_load)
            self.q_projs[1].weight.copy_(
                torch.tensor([[0.0, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.80, -0.40, 0.70]])
            )
            self.q_projs[1].bias.zero_()
            self.k_projs[1].weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.80, -0.40, 0.70]]))
            self.k_projs[1].bias.zero_()
            # v1[0] = -0.25 + 0.80*apd90_norm - 0.30*di_norm, v1[1] = ead_load
            self.v_projs[1].weight.copy_(
                torch.tensor(
                    [
                        [0.00, 0.00, 0.00, 0.80, -0.30, 0.00],
                        [0.00, 0.00, 0.00, 0.00, 0.00, 1.00],
                    ]
                )
            )
            self.v_projs[1].bias.copy_(torch.tensor([-0.25, 0.00]))

            # Stage 3: Bias-free surprise modulation W_s (4 x 6)
            self.W_s.weight.copy_(
                torch.tensor(
                    [
                        [-1.40, 0.80, 0.50, 0.00, 0.00, 0.00],
                        [0.00, 1.80, 0.60, 0.00, 0.00, 0.00],
                        [0.00, 0.40, 1.80, 0.00, 0.00, 0.40],
                        [0.00, 0.60, 0.40, 1.20, -0.60, 1.40],
                    ]
                )
            )

            # Stage 4: Dissipative Latent ODE (state_mlp: 19 -> 16 -> 5)
            # e = [0:c_O2, 1:b_hERG, 2:stretch, 3:apd90_norm, 4:di_norm, 5:ead_load,
            #      6:C0, 7:C1, 8:C2, 9:C3, 10:as0, 11:as1, 12:as2, 13:as3,
            #      14:z0, 15:z1, 16:z2, 17:z3, 18:z4]
            self.alpha_z_raw.copy_(torch.tensor([0.15, 0.25, 0.25, 0.15, 0.20]))
            self.lambda_raw.copy_(torch.tensor([-0.80, -0.80, -0.80, -0.80, -0.80]))

            s0_w = torch.zeros((16, 19))
            s0_b = torch.zeros(16)
            s1_w = torch.zeros((5, 16))
            s1_b = torch.zeros(5)

            # z0: hypoxia / ischemic stress memory
            s0_w[0, 0] = -1.80
            s0_w[0, 6] = 0.35
            s0_w[0, 10] = 0.25
            s0_b[0] = 1.60
            s0_w[1, 0] = -0.90
            s0_b[1] = 0.85
            s1_w[0, 0] = 0.90
            s1_w[0, 1] = 0.50

            # z1: hERG drug block accumulation memory
            s0_w[3, 1] = 1.80
            s0_w[3, 6] = 0.40
            s0_w[3, 11] = 0.30
            s0_b[3] = -0.15
            s0_w[4, 1] = 1.00
            s0_b[4] = -0.05
            s1_w[1, 3] = 0.90
            s1_w[1, 4] = 0.50

            # z2: mechanical stretch & fibrotic uncoupling memory
            s0_w[6, 2] = 2.00
            s0_w[6, 7] = 0.40
            s0_w[6, 12] = 0.30
            s0_b[6] = -0.25
            s0_w[7, 2] = 1.10
            s0_b[7] = -0.12
            s1_w[2, 6] = 0.90
            s1_w[2, 7] = 0.50

            # z3: repolarization reserve depletion memory
            s0_w[9, 3] = 1.20
            s0_w[9, 1] = 1.00
            s0_w[9, 4] = -0.40
            s0_b[9] = -0.45
            s0_w[10, 3] = 0.80
            s0_w[10, 1] = 0.60
            s0_b[10] = -0.65
            s1_w[3, 9] = 0.85
            s1_w[3, 10] = 0.45

            # z4: Ca2+ window overload & EAD memory
            s0_w[12, 5] = 1.00
            s0_w[12, 1] = 0.90
            s0_w[12, 2] = 0.90
            s0_w[12, 13] = 0.35
            s0_b[12] = -0.25
            s0_w[13, 1] = 0.60
            s0_w[13, 2] = 0.60
            s0_b[13] = -0.15
            s1_w[4, 12] = 0.85
            s1_w[4, 13] = 0.45

            # Mild smooth self-coupling on spare hidden channels
            s0_w[2, 14] = 0.20
            s1_w[0, 2] = 0.10
            s0_w[5, 15] = 0.20
            s1_w[1, 5] = 0.10
            s0_w[8, 16] = 0.20
            s1_w[2, 8] = 0.10
            s0_w[11, 17] = 0.20
            s1_w[3, 11] = 0.10
            s0_w[14, 18] = 0.20
            s1_w[4, 14] = 0.10
            s0_w[15, 0] = -0.40
            s0_w[15, 1] = 0.40
            s1_w[3, 15] = 0.10

            self.state_mlp[0].weight.copy_(s0_w)
            self.state_mlp[0].bias.copy_(s0_b)
            self.state_mlp[2].weight.copy_(s1_w)
            self.state_mlp[2].bias.copy_(s1_b)

            # Stage 5: Physics-Locked Readout (11 -> 12 -> 4)
            # zu_next = [0:z0, 1:z1, 2:z2, 3:z3, 4:z4,
            #            5:c_O2, 6:b_hERG, 7:stretch, 8:apd90_norm, 9:di_norm, 10:ead_load]
            ro0_w = torch.zeros((12, 11))
            ro0_b = torch.zeros(12)

            ro0_w[0, 5] = 2.00
            ro0_b[0] = -1.00  # h0: O2 availability
            ro0_w[1, 0] = 0.90
            ro0_w[1, 5] = -1.20
            ro0_b[1] = 0.60   # h1: hypoxic stress
            ro0_w[2, 6] = 2.20
            ro0_b[2] = -0.80  # h2: immediate hERG blockade
            ro0_w[3, 1] = 1.40
            ro0_w[3, 3] = 0.35
            ro0_b[3] = -0.35  # h3: latent hERG block memory
            ro0_w[4, 7] = 2.20
            ro0_b[4] = -0.70  # h4: immediate stretch load
            ro0_w[5, 2] = 1.40
            ro0_w[5, 0] = 0.40
            ro0_b[5] = -0.30  # h5: fibrotic remodeling memory
            ro0_w[6, 6] = 1.10
            ro0_w[6, 7] = 1.10
            ro0_b[6] = -0.60  # h6: CaL upregulation immediate
            ro0_w[7, 4] = 1.20
            ro0_w[7, 2] = 0.40
            ro0_w[7, 10] = 0.20
            ro0_b[7] = -0.25  # h7: CaL/EAD memory
            ro0_w[8, 5] = 1.00
            ro0_w[8, 6] = -1.00
            ro0_w[8, 7] = -0.60  # h8: composite tissue health
            ro0_w[9, 6] = 0.80
            ro0_w[9, 7] = 0.80
            ro0_b[9] = -0.40  # h9: metabolic load
            ro0_w[10, 8] = 0.80
            ro0_b[10] = -0.70  # h10: mild APD cue
            ro0_w[11, 9] = 0.50
            ro0_b[11] = -0.60  # h11: mild DI cue

            ro1_w = torch.zeros((4, 12))
            ro1_b = torch.zeros(4)

            # Out 0: V_o2 in [0, 0.0040] (ctrl ~0.0015, pro ~0.0005-0.0007)
            ro1_w[0, 0] = 0.85
            ro1_w[0, 1] = -0.35
            ro1_w[0, 9] = -0.15
            ro1_b[0] = -1.33

            # Out 1: g_Kr_factor in [0.15, 1.20] (ctrl ~0.96-1.05, pro ~0.27-0.39)
            ro1_w[1, 2] = -1.30
            ro1_w[1, 3] = -0.95
            ro1_w[1, 1] = -0.25
            ro1_w[1, 10] = -0.10
            ro1_b[1] = 0.10

            # Out 2: g_CaL_factor in [0.50, 1.80] (ctrl ~0.95-1.05, pro ~1.39-1.60)
            ro1_w[2, 6] = 0.72
            ro1_w[2, 7] = 0.62
            ro1_w[2, 4] = 0.20
            ro1_w[2, 10] = 0.08
            ro1_b[2] = 0.15

            # Out 3: D_fibrosis_factor in [0.10, 1.00] (ctrl ~0.92-0.98, pro ~0.18-0.28)
            ro1_w[3, 4] = -2.05
            ro1_w[3, 5] = -1.60
            ro1_w[3, 1] = -0.55
            ro1_w[3, 8] = 0.40
            ro1_b[3] = 1.10

            self.readout_mlp[0].weight.copy_(ro0_w)
            self.readout_mlp[0].bias.copy_(ro0_b)
            self.readout_mlp[2].weight.copy_(ro1_w)
            self.readout_mlp[2].bias.copy_(ro1_b)

    def parameter_breakdown(self) -> Dict[str, Any]:
        """Return parameter breakdown dictionary for this CardiacTANCell."""
        return parameter_breakdown(self)

    def compute_latent_bound_Bz(self) -> float:
        """Return exact dissipative invariant bound B_z = max_k (alpha_{z,k} / lambda_k)."""
        return compute_latent_bound_Bz(self)

    def _apply_physical_locks(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "V_o2": self.V_o2_cap * torch.sigmoid(logits[:, 0]),
            "g_Kr_factor": G_KR_MIN + G_KR_SPAN * torch.sigmoid(logits[:, 1]),
            "g_CaL_factor": G_CAL_MIN + G_CAL_SPAN * torch.sigmoid(logits[:, 2]),
            "D_fibrosis_factor": D_FIB_MIN + D_FIB_SPAN * torch.sigmoid(logits[:, 3]),
        }

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute one macro-step TAN update and return (z_next, H_next, physics_locked_readouts)."""
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # Stage 1: Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # Stage 2: P1-A 2-Head Temporal Attention over H_next
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(self.gamma_raw)
        c_heads = []
        for m in range(self.n_heads):
            q_m = self.q_projs[m](zu)                  # [N, 1]
            k_m = self.k_projs[m](H_next).squeeze(-1)  # [N, W]
            v_m = self.v_projs[m](H_next)              # [N, W, 2]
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
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [N, 19]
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

        # Stage 5: Physics-Locked Conductance & Remodeling Readout Head
        logits = self.readout_mlp(torch.cat([z_next, u], dim=-1))
        out = self._apply_physical_locks(logits)
        return z_next, H_next, out

    def forward(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Alias delegating directly to `forward_step`."""
        return self.forward_step(u, z, H, dt)


# ---------------------------------------------------------------------------
# Conservation & Physical-Invariant Residual (SPEC §4.2)
# ---------------------------------------------------------------------------

def _to_np64(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def compute_cardiac_conservation_residual(
    u: ArrayLike,
    v: ArrayLike,
    w: ArrayLike,
    s: ArrayLike,
    V_o2: ArrayLike,
    g_Kr_factor: ArrayLike,
    g_CaL_factor: ArrayLike,
    D_fibrosis_factor: ArrayLike,
    *,
    u_max_cap: float = DEFAULT_U_MAX_CAP,
    V_o2_cap: float = DEFAULT_V_O2_CAP,
    row_ptr: Optional[ArrayLike] = None,
    col_idx: Optional[ArrayLike] = None,
    val: Optional[ArrayLike] = None,
    L_dense: Optional[ArrayLike] = None,
    csr_graph: Optional[Any] = None,
    tol: float = 1e-6,
    lap_tol: float = 1e-10,
) -> Dict[str, float]:
    """Compute cardiac conservation, gating, voltage, conductance, and Laplacian residuals.

    Returns a dictionary whose ``R_cons`` equals the sum of all violation
    components: ``0.0`` on valid runs and strictly ``> 0.0`` on any non-finite
    entry, gating breach, negative/excess voltage, conductance bound breach, or
    non-conservative/asymmetric/negative-off-diagonal Laplacian.
    """
    u_arr = _to_np64(u).reshape(-1)
    v_arr = _to_np64(v).reshape(-1)
    w_arr = _to_np64(w).reshape(-1)
    s_arr = _to_np64(s).reshape(-1)
    vo2_arr = _to_np64(V_o2).reshape(-1)
    gkr_arr = _to_np64(g_Kr_factor).reshape(-1)
    gca_arr = _to_np64(g_CaL_factor).reshape(-1)
    dfib_arr = _to_np64(D_fibrosis_factor).reshape(-1)

    state_arrays = (u_arr, v_arr, w_arr, s_arr, vo2_arr, gkr_arr, gca_arr, dfib_arr)
    fin_masks = [np.isfinite(a) for a in state_arrays]
    total_elems = int(sum(a.size for a in state_arrays))
    nonfinite_count = int(sum(int(np.sum(~m)) for m in fin_masks))

    u_max_f = float(u_max_cap)
    v_o2_cap_f = float(V_o2_cap)
    cap_nonfinite = not (math.isfinite(u_max_f) and math.isfinite(v_o2_cap_f))

    # Resolve optional Laplacian graph / dense matrix
    lap_rowsum_violation = 0.0
    lap_offdiag_neg_violation = 0.0
    lap_symmetry_violation = 0.0

    if csr_graph is not None and row_ptr is None and col_idx is None and val is None:
        row_ptr = getattr(csr_graph, "row_ptr", None)
        col_idx = getattr(csr_graph, "col_idx", None)
        val = getattr(csr_graph, "val", None)

    if L_dense is not None:
        L_mat = _to_np64(L_dense)
        l_fin = np.isfinite(L_mat)
        total_elems += int(L_mat.size)
        nonfinite_count += int(np.sum(~l_fin))
        if np.all(l_fin) and L_mat.ndim == 2 and L_mat.shape[0] == L_mat.shape[1] and L_mat.shape[0] > 0:
            row_sums = np.sum(L_mat, axis=1)
            max_rs = float(np.max(np.abs(row_sums)))
            if max_rs > float(lap_tol):
                lap_rowsum_violation = max_rs

            n_mat = L_mat.shape[0]
            if n_mat > 1:
                off_mask = ~np.eye(n_mat, dtype=bool)
                min_off = float(np.min(L_mat[off_mask]))
                if min_off < -float(lap_tol):
                    lap_offdiag_neg_violation = float(-min_off)

            diff_mat = L_mat - L_mat.T
            max_elem_sym = float(np.max(np.abs(diff_mat)))
            linf_sym = float(np.max(np.sum(np.abs(diff_mat), axis=1)))
            if max_elem_sym > float(lap_tol) or linf_sym > float(lap_tol):
                lap_symmetry_violation = linf_sym
        elif L_mat.ndim != 2 or (L_mat.ndim == 2 and L_mat.shape[0] != L_mat.shape[1]):
            lap_symmetry_violation = 1.0

    elif row_ptr is not None and col_idx is not None and val is not None:
        rp = np.asarray(row_ptr, dtype=np.int64).reshape(-1)
        ci = np.asarray(col_idx, dtype=np.int64).reshape(-1)
        va = _to_np64(val).reshape(-1)
        va_fin = np.isfinite(va)
        total_elems += int(va.size)
        nonfinite_count += int(np.sum(~va_fin))

        n_nodes = int(rp.size - 1)
        if (
            n_nodes > 0
            and np.all(va_fin)
            and rp[0] == 0
            and rp[-1] == ci.size == va.size
            and np.all(rp[1:] >= rp[:-1])
            and (ci.size == 0 or (int(np.min(ci)) >= 0 and int(np.max(ci)) < n_nodes))
        ):
            L_csr = sparse.csr_matrix((va, ci, rp), shape=(n_nodes, n_nodes), dtype=np.float64)
            row_sums = np.asarray(L_csr.sum(axis=1)).ravel()
            max_rs = float(np.max(np.abs(row_sums)))
            if max_rs > float(lap_tol):
                lap_rowsum_violation = max_rs

            L_off = L_csr.copy()
            L_off.setdiag(0.0)
            L_off.eliminate_zeros()
            if L_off.nnz > 0:
                min_off = float(np.min(L_off.data))
                if min_off < -float(lap_tol):
                    lap_offdiag_neg_violation = float(-min_off)

            diff_csr = (L_csr - L_csr.T).tocsr()
            diff_csr.eliminate_zeros()
            if diff_csr.nnz > 0:
                max_elem_sym = float(np.max(np.abs(diff_csr.data)))
                linf_sym = float(np.max(np.asarray(np.abs(diff_csr).sum(axis=1)).ravel()))
                if max_elem_sym > float(lap_tol) or linf_sym > float(lap_tol):
                    lap_symmetry_violation = linf_sym
        elif n_nodes > 0 and np.all(va_fin):
            lap_rowsum_violation = 1.0

    nonfinite_violation = float(nonfinite_count / total_elems) if total_elems > 0 else 0.0
    if cap_nonfinite:
        nonfinite_violation = max(nonfinite_violation, 1.0)

    tol_f = float(tol)

    # Gating invariants: v, w, s in [0, 1]
    gating_parts = [a[m] for a, m in zip((v_arr, w_arr, s_arr), fin_masks[1:4]) if np.any(m)]
    if gating_parts:
        g_cat = np.concatenate(gating_parts)
        g_min = float(np.min(g_cat))
        g_max = float(np.max(g_cat))
        gating_bounds_violation = float(max(0.0, -g_min, g_max - 1.0 - tol_f))
    else:
        gating_bounds_violation = 0.0

    # Voltage bounds: u in [0, u_max_cap]
    u_fin = u_arr[fin_masks[0]]
    if u_fin.size > 0 and math.isfinite(u_max_f):
        u_min = float(np.min(u_fin))
        u_max = float(np.max(u_fin))
        voltage_bounds_violation = float(max(0.0, -u_min, u_max - u_max_f - tol_f))
    else:
        voltage_bounds_violation = 0.0

    # Physics-locked conductance & remodeling bounds
    def _interval_excess(arr_fin: np.ndarray, lo: float, hi: float) -> float:
        if arr_fin.size == 0 or not (math.isfinite(lo) and math.isfinite(hi)):
            return 0.0
        vmin = float(np.min(arr_fin))
        vmax = float(np.max(arr_fin))
        return float(max(0.0, lo - vmin - tol_f, vmax - hi - tol_f))

    vo2_fin = vo2_arr[fin_masks[4]]
    vo2_viol = (
        float(max(0.0, -float(np.min(vo2_fin)), float(np.max(vo2_fin)) - v_o2_cap_f - tol_f))
        if vo2_fin.size > 0 and math.isfinite(v_o2_cap_f)
        else 0.0
    )
    gkr_viol = _interval_excess(gkr_arr[fin_masks[5]], G_KR_MIN, G_KR_MAX)
    gca_viol = _interval_excess(gca_arr[fin_masks[6]], G_CAL_MIN, G_CAL_MAX)
    dfib_viol = _interval_excess(dfib_arr[fin_masks[7]], D_FIB_MIN, D_FIB_MAX)
    conductance_bounds_violation = float(vo2_viol + gkr_viol + gca_viol + dfib_viol)

    r_cons = float(
        nonfinite_violation
        + gating_bounds_violation
        + voltage_bounds_violation
        + conductance_bounds_violation
        + lap_rowsum_violation
        + lap_offdiag_neg_violation
        + lap_symmetry_violation
    )

    return {
        "R_cons": r_cons,
        "nonfinite_violation": float(nonfinite_violation),
        "gating_bounds_violation": float(gating_bounds_violation),
        "voltage_bounds_violation": float(voltage_bounds_violation),
        "conductance_bounds_violation": float(conductance_bounds_violation),
        "laplacian_rowsum_violation": float(lap_rowsum_violation),
        "laplacian_offdiag_neg_violation": float(lap_offdiag_neg_violation),
        "laplacian_symmetry_violation": float(lap_symmetry_violation),
    }


# ---------------------------------------------------------------------------
# Multi-Rate Coupled Macro-Micro Cardiac Simulator (SPEC §4.2)
# ---------------------------------------------------------------------------

class CoupledCardiacSimulator:
    """Multi-rate coupled simulator connecting slow `CardiacTANCell` remodeling
    to fast 4-variable BOCF 0D pacing bursts and optional 2D cross-field S1-S2 tissue.
    """

    def __init__(
        self,
        tan_model: CardiacTANCell,
        bocf_params: Optional[Any] = None,
        dt_ep: float = 0.05,
        dt_macro: float = 0.25,
        bcl_ms: float = 1000.0,
    ) -> None:
        self._ep = _import_bocf_solver()
        self.tan_model = tan_model
        self.bocf_params = (
            bocf_params if bocf_params is not None else self._ep.DEFAULT_BOCF_PARAMS
        )
        self.dt_ep = float(dt_ep)
        self.dt_macro = float(dt_macro)
        self.bcl_ms = float(bcl_ms)
        if self.dt_ep <= 0.0 or self.dt_macro <= 0.0 or self.bcl_ms <= 0.0:
            raise ValueError(
                f"dt_ep, dt_macro, and bcl_ms must be > 0, got ({dt_ep}, {dt_macro}, {bcl_ms})"
            )

    def _run_2d_s1s2_protocol(
        self,
        *,
        g_Kr_mean: float,
        g_CaL_mean: float,
        D_fib_mean: float,
        V_o2_val: float,
        dt_ep: float,
        Nx: int = 72,
        Ny: int = 72,
        dx: float = 0.052,
        D_par: float = 0.0016,
        D_perp: float = 0.0004,
        theta_field: Optional[Union[float, np.ndarray]] = None,
        spatial_gkr_jitter: Optional[np.ndarray] = None,
        spatial_gcal_jitter: Optional[np.ndarray] = None,
        spatial_dfib_jitter: Optional[np.ndarray] = None,
        t_s1_dur: float = 2.0,
        t_s2: float = 495.0,
        t_s2_dur: float = 3.0,
        T_end: float = 1300.0,
        obs_window_ms: float = 250.0,
        snapshot_interval_ms: float = 10.0,
        i_stim_amp: float = 1.5,
        use_tiled16: bool = False,
        k_halo: int = 4,
    ) -> Dict[str, Any]:
        ep = self._ep
        N = int(Nx) * int(Ny)
        theta_arg: Union[float, np.ndarray] = 0.0 if theta_field is None else theta_field

        if spatial_dfib_jitter is not None:
            dfib_arr = np.clip(
                float(D_fib_mean) * np.asarray(spatial_dfib_jitter, dtype=np.float64),
                D_FIB_MIN,
                D_FIB_MAX,
            )
        else:
            dfib_arr = np.full(N, float(D_fib_mean), dtype=np.float64)

        if spatial_gkr_jitter is not None:
            gkr_arr = np.clip(
                float(g_Kr_mean) * np.asarray(spatial_gkr_jitter, dtype=np.float64).ravel(),
                G_KR_MIN,
                G_KR_MAX,
            )
        else:
            gkr_arr = np.full(N, float(g_Kr_mean), dtype=np.float64)

        if spatial_gcal_jitter is not None:
            gcal_arr = np.clip(
                float(g_CaL_mean) * np.asarray(spatial_gcal_jitter, dtype=np.float64).ravel(),
                G_CAL_MIN,
                G_CAL_MAX,
            )
        else:
            gcal_arr = np.full(N, float(g_CaL_mean), dtype=np.float64)

        csr = ep.build_anisotropic_myofibril_csr(
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            theta=theta_arg,
            D_par=float(D_par),
            D_perp=float(D_perp),
            D_fib=dfib_arr,
            dt_ep=float(dt_ep),
        )
        tiled = None
        if use_tiled16:
            eff_k = ep.resolve_tile_k_halo(float(dt_ep), csr.max_diag_abs, base_k=int(k_halo))
            tiled = ep.build_16_brick_csr(csr, k_halo=eff_k)

        def _advance(u_a: np.ndarray, v_a: np.ndarray, w_a: np.ndarray, s_a: np.ndarray, ist_a: Union[float, np.ndarray], n_st: int) -> None:
            if n_st <= 0:
                return
            if use_tiled16 and tiled is not None:
                ep.run_tiled16_bocf_csr(
                    tiled, u_a, v_a, w_a, s_a, gkr_arr, gcal_arr, ist_a, float(dt_ep), int(n_st), self.bocf_params
                )
            else:
                ep.run_untiled_bocf_csr(
                    csr, u_a, v_a, w_a, s_a, gkr_arr, gcal_arr, ist_a, float(dt_ep), int(n_st), self.bocf_params
                )

        u = np.zeros(N, dtype=np.float64)
        v = np.ones(N, dtype=np.float64)
        w = np.ones(N, dtype=np.float64)
        s = np.zeros(N, dtype=np.float64)

        ist_s1 = np.zeros((Nx, Ny), dtype=np.float64)
        ist_s1[:, : min(4, Ny)] = float(i_stim_amp)
        ist_s1_flat = ist_s1.ravel()

        ist_s2 = np.zeros((Nx, Ny), dtype=np.float64)
        ist_s2[: max(1, Nx // 2), :] = float(i_stim_amp)
        ist_s2_flat = ist_s2.ravel()

        n_s1 = max(1, int(round(float(t_s1_dur) / dt_ep)))
        n_gap = max(0, int(round((float(t_s2) - float(t_s1_dur)) / dt_ep)))
        n_s2 = max(1, int(round(float(t_s2_dur) / dt_ep)))
        t_obs_start = max(float(t_s2) + float(t_s2_dur), float(T_end) - float(obs_window_ms))
        n_pre_obs = max(0, int(round((t_obs_start - (float(t_s2) + float(t_s2_dur))) / dt_ep)))
        n_obs_total = max(1, int(round((float(T_end) - t_obs_start) / dt_ep)))
        snap_steps = max(1, int(round(float(snapshot_interval_ms) / dt_ep)))

        # Phase 1: S1 along transverse edge iy < 4
        _advance(u, v, w, s, ist_s1_flat, n_s1)
        # Phase 2: S1 propagation & repolarization gap
        _advance(u, v, w, s, 0.0, n_gap)
        # Phase 3: Cross-field S2 on left half ix < Nx // 2
        _advance(u, v, w, s, ist_s2_flat, n_s2)
        # Phase 4: Pre-observation propagation
        _advance(u, v, w, s, 0.0, n_pre_obs)

        # Phase 5: Late-window observation snapshots
        snapshots: List[np.ndarray] = []
        done = 0
        while done < n_obs_total:
            chunk = min(snap_steps, n_obs_total - done)
            _advance(u, v, w, s, 0.0, chunk)
            snapshots.append(u.reshape(Nx, Ny).copy())
            done += chunk

        snap_arr = np.stack(snapshots, axis=0)
        reentry = ep.compute_reentry_metrics(snap_arr, u_thresh=0.25, active_frac_thresh=0.05)

        vo2_arr = np.full(N, float(V_o2_val), dtype=np.float64)
        cons = compute_cardiac_conservation_residual(
            u,
            v,
            w,
            s,
            vo2_arr,
            gkr_arr,
            gcal_arr,
            dfib_arr.ravel(),
            u_max_cap=float(getattr(self.bocf_params, "u_max_cap", DEFAULT_U_MAX_CAP)),
            V_o2_cap=float(getattr(self.tan_model, "V_o2_cap", DEFAULT_V_O2_CAP)),
            row_ptr=csr.row_ptr,
            col_idx=csr.col_idx,
            val=csr.val,
        )

        return {
            "reentry_active_fraction": float(reentry["reentry_active_fraction"]),
            "final_active_fraction": float(reentry["final_active_fraction"]),
            "active_frac_max": float(reentry["active_frac_max"]),
            "final_spatial_span": float(reentry["final_spatial_span"]),
            "reentry_sustained": bool(reentry["reentry_sustained"]),
            "final_u_2d": u.reshape(Nx, Ny).copy(),
            "s1s2_R_cons": float(cons["R_cons"]),
            "s1s2_conservation": cons,
            "s1s2_nan_count": int(
                np.sum(~np.isfinite(u))
                + np.sum(~np.isfinite(v))
                + np.sum(~np.isfinite(w))
                + np.sum(~np.isfinite(s))
            ),
            "s1s2_u_min": float(np.min(u)),
            "s1s2_u_max": float(np.max(u)),
            "s1s2_v_min": float(np.min(v)),
            "s1s2_v_max": float(np.max(v)),
            "s1s2_w_min": float(np.min(w)),
            "s1s2_w_max": float(np.max(w)),
            "s1s2_s_min": float(np.min(s)),
            "s1s2_s_max": float(np.max(s)),
            "lap_rowsum_max": float(cons["laplacian_rowsum_violation"]),
            "lap_sym_err_max": float(cons["laplacian_symmetry_violation"]),
        }

    def run_rollout(
        self,
        *,
        c_O2: float,
        b_hERG: float,
        stretch: float,
        n_macro_steps: int = 6,
        n_beats: int = 3,
        bcl_ms: Optional[float] = None,
        dt_ep: Optional[float] = None,
        dt_macro: Optional[float] = None,
        stim_amp: float = 1.2,
        stim_dur_ms: float = 2.0,
        run_2d_s1s2: bool = False,
        Nx: int = 72,
        Ny: int = 72,
        dx: float = 0.052,
        D_par: float = 0.0016,
        D_perp: float = 0.0004,
        theta_field: Optional[Union[float, np.ndarray]] = None,
        spatial_gkr_jitter: Optional[np.ndarray] = None,
        spatial_gcal_jitter: Optional[np.ndarray] = None,
        spatial_dfib_jitter: Optional[np.ndarray] = None,
        t_s1_dur: float = 2.0,
        t_s2: float = 495.0,
        t_s2_dur: float = 3.0,
        T_end: float = 1300.0,
        i_stim_amp_2d: float = 1.5,
        use_tiled16: bool = False,
        k_halo: int = 4,
    ) -> Dict[str, Any]:
        """Run multi-rate macro-micro cardiac rollout and return comprehensive biomarkers & residuals."""
        if int(n_macro_steps) < 1:
            raise ValueError(f"n_macro_steps must be >= 1, got {n_macro_steps}")
        ep = self._ep
        dt_ep_f = float(self.dt_ep if dt_ep is None else dt_ep)
        dt_macro_f = float(self.dt_macro if dt_macro is None else dt_macro)
        bcl_f = float(self.bcl_ms if bcl_ms is None else bcl_ms)

        p0 = next(self.tan_model.parameters(), None)
        dtype = p0.dtype if p0 is not None else torch.float32
        device = p0.device if p0 is not None else torch.device("cpu")

        W = int(getattr(self.tan_model, "window_size", DEFAULT_WINDOW_SIZE))
        d_z = int(getattr(self.tan_model, "d_z", 5))
        d_u = int(getattr(self.tan_model, "d_u", 6))

        # Baseline physiological AP prior to remodeling
        apd90_ms = 250.0
        di_ms = max(0.0, bcl_f - apd90_ms)
        ead_load = 0.0
        ead_detected = False
        ead_amplitude = 0.0

        u0_vec = torch.tensor(
            [[
                float(c_O2),
                float(b_hERG),
                float(stretch),
                apd90_ms / 300.0,
                di_ms / 500.0,
                ead_load,
            ]],
            dtype=dtype,
            device=device,
        )
        z = torch.zeros((1, d_z), dtype=dtype, device=device)
        H = u0_vec.unsqueeze(1).repeat(1, W, 1)

        b_z = compute_latent_bound_Bz(self.tan_model)
        r_cons_max = 0.0
        z_inf_max = 0.0
        nan_count = 0
        macro_history: List[Dict[str, Any]] = []
        last_ep_res: Optional[Dict[str, Any]] = None

        v_o2_val = 0.0
        g_kr_val = 1.0
        g_cal_val = 1.0
        d_fib_val = 1.0

        with torch.no_grad():
            for step_idx in range(int(n_macro_steps)):
                u_tan = torch.tensor(
                    [[
                        float(c_O2),
                        float(b_hERG),
                        float(stretch),
                        apd90_ms / 300.0,
                        di_ms / 500.0,
                        ead_load,
                    ]],
                    dtype=dtype,
                    device=device,
                )
                assert u_tan.shape == (1, d_u)
                z, H, out = self.tan_model.forward_step(u_tan, z, H, dt=dt_macro_f)

                v_o2_val = float(out["V_o2"][0].item())
                g_kr_val = float(out["g_Kr_factor"][0].item())
                g_cal_val = float(out["g_CaL_factor"][0].item())
                d_fib_val = float(out["D_fibrosis_factor"][0].item())

                z_inf = float(torch.max(torch.abs(z)).item())
                z_inf_max = max(z_inf_max, z_inf)

                # Fast representative 0D multi-beat BOCF burst at remodeled conductances
                ep_res = ep.run_bocf_0d_burst(
                    g_Kr=g_kr_val,
                    g_CaL=g_cal_val,
                    n_beats=int(n_beats),
                    bcl_ms=bcl_f,
                    dt_ep=dt_ep_f,
                    stim_amp=float(stim_amp),
                    stim_dur_ms=float(stim_dur_ms),
                    params=self.bocf_params,
                )
                last_ep_res = ep_res

                apd90_ms = float(ep_res["apd90_ms"])
                di_ms = max(0.0, bcl_f - apd90_ms)
                ead_detected = bool(ep_res["EAD_detected"])
                ead_amplitude = float(ep_res["ead_amplitude"])
                ead_load = min(2.0, ead_amplitude * 5.0 + max(0.0, (apd90_ms - 320.0) / 200.0))

                cons = compute_cardiac_conservation_residual(
                    ep_res["u_all"],
                    ep_res["v_all"],
                    ep_res["w_all"],
                    ep_res["s_all"],
                    v_o2_val,
                    g_kr_val,
                    g_cal_val,
                    d_fib_val,
                    u_max_cap=float(getattr(self.bocf_params, "u_max_cap", DEFAULT_U_MAX_CAP)),
                    V_o2_cap=float(getattr(self.tan_model, "V_o2_cap", DEFAULT_V_O2_CAP)),
                )
                r_cons_step = float(cons["R_cons"])
                r_cons_max = max(r_cons_max, r_cons_step)

                for arr_key in ("u_all", "v_all", "w_all", "s_all"):
                    nan_count += int(np.sum(~np.isfinite(ep_res[arr_key])))
                if not (
                    math.isfinite(v_o2_val)
                    and math.isfinite(g_kr_val)
                    and math.isfinite(g_cal_val)
                    and math.isfinite(d_fib_val)
                    and math.isfinite(z_inf)
                ):
                    nan_count += 1

                macro_history.append(
                    {
                        "step": int(step_idx),
                        "V_o2": v_o2_val,
                        "g_Kr_factor": g_kr_val,
                        "g_CaL_factor": g_cal_val,
                        "D_fibrosis_factor": d_fib_val,
                        "g_so_scale": g_kr_val,
                        "g_si_scale": g_cal_val,
                        "apd90_ms": apd90_ms,
                        "di_ms": di_ms,
                        "ead_detected": ead_detected,
                        "ead_amplitude": ead_amplitude,
                        "ead_load": ead_load,
                        "z_inf": z_inf,
                        "B_z": float(b_z),
                        "R_cons": r_cons_step,
                    }
                )

        assert last_ep_res is not None
        result: Dict[str, Any] = {
            "c_O2": float(c_O2),
            "b_hERG": float(b_hERG),
            "stretch": float(stretch),
            "n_macro_steps": int(n_macro_steps),
            "final_V_o2": v_o2_val,
            "final_g_Kr_factor": g_kr_val,
            "final_g_CaL_factor": g_cal_val,
            "final_D_fibrosis_factor": d_fib_val,
            "final_g_so_scale": g_kr_val,
            "final_g_si_scale": g_cal_val,
            "final_apd90_ms": apd90_ms,
            "final_di_ms": di_ms,
            "final_ead_detected": ead_detected,
            "final_ead_amplitude": ead_amplitude,
            "final_ead_peak_count": int(last_ep_res["ead_peak_count"]),
            "final_ead_load": ead_load,
            "repolarized": bool(last_ep_res["repolarized"]),
            "u_end": float(last_ep_res["u_end"]),
            "z_final": z.squeeze(0).detach().cpu().numpy().tolist(),
            "z_inf_max": float(z_inf_max),
            "B_z": float(b_z),
            "R_cons_max": float(r_cons_max),
            "nan_count": int(nan_count),
            "macro_history": macro_history,
            "sample_ap_trace": {
                "t_ms": np.asarray(last_ep_res["t_ms"], dtype=np.float64),
                "u": np.asarray(last_ep_res["u_trace"], dtype=np.float64),
            },
        }

        if run_2d_s1s2:
            s1s2 = self._run_2d_s1s2_protocol(
                g_Kr_mean=g_kr_val,
                g_CaL_mean=g_cal_val,
                D_fib_mean=d_fib_val,
                V_o2_val=v_o2_val,
                dt_ep=dt_ep_f,
                Nx=int(Nx),
                Ny=int(Ny),
                dx=float(dx),
                D_par=float(D_par),
                D_perp=float(D_perp),
                theta_field=theta_field,
                spatial_gkr_jitter=spatial_gkr_jitter,
                spatial_gcal_jitter=spatial_gcal_jitter,
                spatial_dfib_jitter=spatial_dfib_jitter,
                t_s1_dur=float(t_s1_dur),
                t_s2=float(t_s2),
                t_s2_dur=float(t_s2_dur),
                T_end=float(T_end),
                i_stim_amp=float(i_stim_amp_2d),
                use_tiled16=bool(use_tiled16),
                k_halo=int(k_halo),
            )
            result.update(s1s2)
            result["R_cons_max"] = float(max(result["R_cons_max"], float(s1s2["s1s2_R_cons"])))
            result["nan_count"] = int(result["nan_count"] + int(s1s2["s1s2_nan_count"]))

        return result

    def __call__(self, **kwargs: Any) -> Dict[str, Any]:
        return self.run_rollout(**kwargs)


def run_coupled_macro_micro_rollout(
    tan_model: CardiacTANCell,
    *,
    c_O2: float,
    b_hERG: float,
    stretch: float,
    bocf_params: Optional[Any] = None,
    dt_ep: float = 0.05,
    dt_macro: float = 0.25,
    bcl_ms: float = 1000.0,
    n_macro_steps: int = 6,
    n_beats: int = 3,
    stim_amp: float = 1.2,
    stim_dur_ms: float = 2.0,
    run_2d_s1s2: bool = False,
    **s1s2_kwargs: Any,
) -> Dict[str, Any]:
    """Convenience wrapper delegating directly to `CoupledCardiacSimulator.run_rollout`."""
    sim = CoupledCardiacSimulator(
        tan_model=tan_model,
        bocf_params=bocf_params,
        dt_ep=dt_ep,
        dt_macro=dt_macro,
        bcl_ms=bcl_ms,
    )
    return sim.run_rollout(
        c_O2=c_O2,
        b_hERG=b_hERG,
        stretch=stretch,
        n_macro_steps=n_macro_steps,
        n_beats=n_beats,
        stim_amp=stim_amp,
        stim_dur_ms=stim_dur_ms,
        run_2d_s1s2=run_2d_s1s2,
        **s1s2_kwargs,
    )


__all__ = [
    "DEFAULT_V_O2_CAP",
    "DEFAULT_U_MAX_CAP",
    "DEFAULT_WINDOW_SIZE",
    "G_KR_MIN",
    "G_KR_MAX",
    "G_CAL_MIN",
    "G_CAL_MAX",
    "D_FIB_MIN",
    "D_FIB_MAX",
    "count_parameters",
    "compute_latent_bound_Bz",
    "latent_bound_Bz",
    "parameter_breakdown",
    "map_readouts_to_bocf_scales",
    "CardiacTANCell",
    "compute_cardiac_conservation_residual",
    "CoupledCardiacSimulator",
    "run_coupled_macro_micro_rollout",
]
