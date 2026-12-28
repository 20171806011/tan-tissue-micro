"""Shared-Backbone Branchless FiLM-Conditioned TAN-Cell (802 trainable params).

Implements the SRAM-resident heterogeneous cell-type micro-model for the
4-cell-type Tumor-Immune Microenvironment (iTME):
  - 0: Tumor
  - 1: CD8+ T-cell
  - 2: Macrophage
  - 3: CAF / Stroma

Architecture & Invariants:
  - 1 shared M3TANCell core backbone (578 trainable params = 2,312 B FP32)
  - 1 branchless FiLM lookup table (film_gamma [K, 28], film_beta [K, 28]:
    56 params/type * 4 = 224 trainable params = 896 B FP32)
  - Exact total: 802 trainable parameters (3,208 B FP32 < 2.5% of 128 KB GPU SMEM)
  - Zero conditional branching (if/else) on cell_type inside both PyTorch
    forward_step and Numba @njit kernels (zero warp divergence invariant)
  - Exact physics locks + Exponential Euler dissipative latent integrator
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _ensure_tan_tissue_importable() -> None:
    try:
        import tan_tissue  # noqa: F401
    except ModuleNotFoundError:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)


_ensure_tan_tissue_importable()

import numba

if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

from numba import njit, prange
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tan_tissue.config import SimConfig
from tan_tissue.hard_rollout import M3NumpyWeights, extract_m3_numpy_weights
from tan_tissue.models import M3TANCell, count_parameters


TUMOR = 0
CD8_TCELL = 1
MACROPHAGE = 2
CAF = 3
NUM_CELL_TYPES = 4
FILM_DIM = 28  # 16 state_mlp[0] hidden units + 12 readout_mlp[0] hidden units
CELL_TYPE_NAMES: Tuple[str, ...] = ("Tumor", "CD8+ T-cell", "Macrophage", "CAF/Stroma")
DEFAULT_R_KILL_CAP = 1.20

_DEFAULT_KILL_MASK = (0.0, 1.0, 0.15, 0.0)


class CellType(IntEnum):
    """Canonical cell-type indices for the 4-type immune TME."""

    TUMOR = 0
    CD8_TCELL = 1
    MACROPHAGE = 2
    CAF = 3


def _build_kill_mask(num_cell_types: int) -> torch.Tensor:
    mask = torch.zeros((num_cell_types,), dtype=torch.float32)
    n_copy = min(num_cell_types, len(_DEFAULT_KILL_MASK))
    for k in range(n_copy):
        mask[k] = _DEFAULT_KILL_MASK[k]
    return mask


class FiLMTANCell(nn.Module):
    """Shared M3TANCell backbone (578 params) + branchless FiLM LUT (224 params).

    Total trainable parameters for ``num_cell_types=4``: **802** (3,208 B FP32).
    """

    def __init__(
        self,
        cfg: Optional[SimConfig] = None,
        num_cell_types: int = NUM_CELL_TYPES,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        init_preset: str = "tme_biophysical",
        r_kill_cap: float = DEFAULT_R_KILL_CAP,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if int(num_cell_types) < 1:
            raise ValueError(f"num_cell_types must be >= 1, got {num_cell_types!r}.")
        if init_preset not in ("identity", "tme_biophysical"):
            raise ValueError(
                f"Unsupported init_preset={init_preset!r}; expected 'identity' or 'tme_biophysical'."
            )
        r_kill_cap_f = float(r_kill_cap)
        if not math.isfinite(r_kill_cap_f) or r_kill_cap_f < 0.0:
            raise ValueError(f"r_kill_cap must be finite and >= 0.0, got {r_kill_cap!r}.")

        self.num_cell_types = int(num_cell_types)
        self.init_preset = str(init_preset)
        self.r_kill_cap = r_kill_cap_f
        self.seed = int(seed)

        # Shared 578-parameter M3TANCell core backbone
        self.backbone = M3TANCell(
            cfg=cfg,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )

        # Branchless FiLM lookup table: (K, 28) gamma & beta => 56*4 = 224 params
        self.film_gamma = nn.Parameter(torch.ones((self.num_cell_types, FILM_DIM), dtype=torch.float32))
        self.film_beta = nn.Parameter(torch.zeros((self.num_cell_types, FILM_DIM), dtype=torch.float32))

        # Non-trainable cytotoxic capability mask (only CD8+ T-cells and macrophages kill)
        self.register_buffer("kill_type_mask", _build_kill_mask(self.num_cell_types), persistent=True)

        if self.init_preset == "tme_biophysical":
            self._init_tme_biophysical(seed=self.seed)

    @torch.no_grad()
    def _init_tme_biophysical(self, seed: int) -> None:
        """Deterministic cue-responsive non-saturated initialization for 4-type iTME."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        def _randn_like(t: torch.Tensor, std: float) -> torch.Tensor:
            return torch.randn(t.shape, generator=gen, dtype=t.dtype) * float(std)

        bb = self.backbone

        # 1. Stage-1 surprise gate & 2-head attention (mild, responsive to temporal change)
        bb.eps_raw.fill_(-3.5)
        bb.gamma_raw.fill_(1.6)
        for proj in bb.q_projs:
            proj.weight.copy_(_randn_like(proj.weight, 0.30))
            proj.bias.copy_(_randn_like(proj.bias, 0.05))
        for proj in bb.k_projs:
            proj.weight.copy_(_randn_like(proj.weight, 0.35))
            proj.bias.copy_(_randn_like(proj.bias, 0.05))
        for proj in bb.v_projs:
            proj.weight.copy_(_randn_like(proj.weight, 0.35))
            proj.bias.zero_()
        bb.W_s.weight.copy_(_randn_like(bb.W_s.weight, 0.45))

        # 2. Dissipative latent state MLP (keep pre-activations well inside linear tanh zone)
        s0 = bb.state_mlp[0]
        s1 = bb.state_mlp[2]
        s0.weight.copy_(_randn_like(s0.weight, 0.22))
        # Direct sensory-to-latent couplings for oxygen/hypoxia, chemokine, crowding, gradient
        s0.weight[0:4, 0] += 0.35
        s0.weight[4:8, 1] += 0.35
        s0.weight[8:12, 2] += 0.30
        s0.weight[12:16, 3] += 0.35
        s0.bias.copy_(_randn_like(s0.bias, 0.04))

        s1.weight.copy_(_randn_like(s1.weight, 0.20))
        for d in range(4):
            s1.weight[d, 4 * d : 4 * (d + 1)] += 0.35
        s1.bias.zero_()

        bb.alpha_z_raw.fill_(-0.2)   # alpha_z ~= 0.598
        bb.lambda_raw.fill_(-0.4)    # lam ~= 0.10 + 0.513 = 0.613 => B_z ~= 0.98

        # 3. Phenotypic readout MLP: inputs [z_next(0..3), u(4..7)], u=[c, q, rho_loc, grad_norm]
        ro0 = bb.readout_mlp[0]
        ro1 = bb.readout_mlp[2]
        ro0.weight.copy_(_randn_like(ro0.weight, 0.05))
        ro0.bias.zero_()

        # Group 0 (h 0..2): Metabolic uptake (V_max) - driven by O2 c, modulated by z[0]
        ro0.weight[0:3, 0] += 0.25
        ro0.weight[0:3, 4] += 0.55   # +c
        ro0.weight[0:3, 5] += 0.15   # +q
        ro0.weight[0:3, 6] -= 0.15   # -rho_loc

        # Group 1 (h 3..5): Proliferation & effector readiness (r_prol / r_kill numerator)
        ro0.weight[3:6, 1] += 0.25
        ro0.weight[3:6, 4] += 0.55   # +c (normoxia supports proliferation)
        ro0.weight[3:6, 5] += 0.30   # +q (chemokine activation)
        ro0.weight[3:6, 6] -= 0.40   # -rho_loc (contact inhibition)
        ro0.weight[3:6, 7] += 0.20   # +grad_norm

        # Group 2 (h 6..8): Hypoxic / crowding stress & apoptosis (r_death)
        ro0.weight[6:9, 2] += 0.22
        ro0.weight[6:9, 4] -= 0.65   # -c (hypoxia increases death)
        ro0.weight[6:9, 6] += 0.35   # +rho_loc (crowding stress)

        # Group 3 (h 9..11): Chemotaxis / directed motility (chi)
        ro0.weight[9:12, 3] += 0.20
        ro0.weight[9:12, 5] += 0.42  # +q
        ro0.weight[9:12, 7] += 0.55  # +grad_norm
        ro0.weight[9:12, 6] -= 0.12  # -rho_loc

        # Output linear ro1: [V_max, r_prol, r_death, chi]
        ro1.weight.copy_(_randn_like(ro1.weight, 0.04))
        ro1.weight[0, 0:3] += 0.55
        ro1.weight[1, 3:6] += 0.60
        ro1.weight[2, 6:9] += 0.55
        ro1.weight[3, 9:12] += 0.60
        ro1.bias.copy_(torch.tensor([0.10, -0.25, -0.35, -0.20], dtype=ro1.bias.dtype))

        # 4. Branchless FiLM table across cell types (0=Tumor, 1=CD8+ T-cell, 2=Macrophage, 3=CAF)
        self.film_gamma.fill_(1.0)
        self.film_beta.zero_()

        # Type 0: Tumor — high uptake, strong normoxic proliferation, moderate hypoxia sensitivity, near-zero chi
        if self.num_cell_types >= 1:
            self.film_gamma[0, 0:16] = 1.00
            self.film_beta[0, 0:16] = 0.08
            self.film_gamma[0, 16:19] = 1.15   # V_max
            self.film_beta[0, 16:19] = 0.42
            self.film_gamma[0, 19:22] = 1.10   # r_prol
            self.film_beta[0, 19:22] = 0.15
            self.film_gamma[0, 22:25] = 1.05   # r_death
            self.film_beta[0, 22:25] = -0.10
            self.film_gamma[0, 25:28] = 0.15   # chi (weak nutrient haptotaxis)
            self.film_beta[0, 25:28] = 0.06

        # Type 1: CD8+ T-cell — strong positive chemotaxis & high effector killing readiness
        if self.num_cell_types >= 2:
            self.film_gamma[1, 0:16] = 1.10
            self.film_beta[1, 0:16] = 0.12
            self.film_gamma[1, 16:19] = 0.95   # V_max
            self.film_beta[1, 16:19] = 0.05
            self.film_gamma[1, 19:22] = 1.05   # r_prol / effector activation
            self.film_beta[1, 19:22] = 0.55
            self.film_gamma[1, 22:25] = 0.80   # r_death (low exhaustion death)
            self.film_beta[1, 22:25] = -0.48
            self.film_gamma[1, 25:28] = 1.15   # chi (strong CXCL9/10 chemotaxis)
            self.film_beta[1, 25:28] = 0.48

        # Type 2: Macrophage — moderate chemotaxis & mild cytotoxicity
        if self.num_cell_types >= 3:
            self.film_gamma[2, 0:16] = 1.00
            self.film_beta[2, 0:16] = 0.05
            self.film_gamma[2, 16:19] = 0.90
            self.film_beta[2, 16:19] = 0.00
            self.film_gamma[2, 19:22] = 0.90
            self.film_beta[2, 19:22] = 0.15
            self.film_gamma[2, 22:25] = 0.85
            self.film_beta[2, 22:25] = -0.25
            self.film_gamma[2, 25:28] = 0.75
            self.film_beta[2, 25:28] = 0.05

        # Type 3: CAF / Stroma — metabolically & motility quiescent
        if self.num_cell_types >= 4:
            self.film_gamma[3, 0:16] = 0.65
            self.film_beta[3, 0:16] = -0.10
            self.film_gamma[3, 16:19] = 0.50   # low V_max
            self.film_beta[3, 16:19] = -0.78
            self.film_gamma[3, 19:22] = 0.45   # low r_prol
            self.film_beta[3, 19:22] = -0.90
            self.film_gamma[3, 22:25] = 0.50   # low r_death
            self.film_beta[3, 22:25] = -0.55
            self.film_gamma[3, 25:28] = 0.15   # chi ~= 0 (quiescent)
            self.film_beta[3, 25:28] = -0.02

    def parameter_breakdown(self) -> Dict[str, float | int]:
        """Return exact trainable parameter counts and SRAM byte footprint."""
        shared = count_parameters(self.backbone)
        film_lut = int(self.film_gamma.numel() + self.film_beta.numel())
        total = count_parameters(self)
        fp32_bytes = total * 4
        return {
            "shared_backbone": shared,
            "film_lut": film_lut,
            "total": total,
            "fp32_bytes": fp32_bytes,
            "smem_128kb_pct": float(fp32_bytes * 100.0 / (128 * 1024)),
        }

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        cell_type: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Branchless FiLM-modulated TAN-Cell micro-step (PyTorch)."""
        if u.shape[0] == 0:
            return (
                z.new_empty((0, 4)),
                H.new_empty((0, H.shape[1], 4)),
                {k: u.new_empty((0,)) for k in ("V_max", "r_prol", "r_death", "chi", "r_kill")},
            )

        param_dtype = self.film_gamma.dtype
        if u.dtype != param_dtype:
            u = u.to(param_dtype)
        if z.dtype != param_dtype:
            z = z.to(param_dtype)
        if H.dtype != param_dtype:
            H = H.to(param_dtype)

        # Branchless cell-type index gather (no if/else on cell_type)
        tau = torch.clamp(cell_type.to(torch.long), 0, self.num_cell_types - 1)
        g_film = self.film_gamma[tau]  # [N, 28]
        b_film = self.film_beta[tau]   # [N, 28]

        bb = self.backbone

        # Shift history window: H_next = [H[:, 1:, :], u[:, None, :]]
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # 1. Stage 1 Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(bb.eps_raw)
        S = F.relu(u - mu - eps)

        # 2. 2-Head Temporal Attention over H_next
        zu = torch.cat([z, u], dim=-1)
        gamma_attn = F.softplus(bb.gamma_raw)
        c_heads = []
        for m in range(bb.n_heads):
            q_m = bb.q_projs[m](zu)
            k_m = bb.k_projs[m](H_next).squeeze(-1)
            v_m = bb.v_projs[m](H_next)
            if bb.use_metric_bandpass:
                logits_m = -gamma_attn[m] * (q_m - k_m).pow(2)
            else:
                logits_m = gamma_attn[m] * (q_m * k_m)
            alpha_m = torch.softmax(logits_m, dim=-1)
            c_m = torch.bmm(alpha_m.unsqueeze(1), v_m).squeeze(1)
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)

        # 3. Bias-free Surprise-Modulated Context Injection
        g_surp = torch.tanh(bb.W_s(S))
        A_surp = g_surp * C

        # 4. FiLM-Modulated Dissipative Latent State ODE Update
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [N, 16]
        h_state = torch.tanh(g_film[:, :16] * bb.state_mlp[0](e) + b_film[:, :16])
        phi_e = torch.tanh(bb.state_mlp[2](h_state))

        alpha_z = F.softplus(bb.alpha_z_raw)
        lam = 0.10 + F.softplus(bb.lambda_raw)
        if bb.lambda_max is not None:
            lam = torch.clamp(lam, max=float(bb.lambda_max))

        dt_f = float(dt)
        if bb.latent_integrator == "euler":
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

        # 5. FiLM-Modulated Physics-Locked Phenotypic Readout Head
        h_ro = torch.tanh(g_film[:, 16:] * bb.readout_mlp[0](torch.cat([z_next, u], dim=-1)) + b_film[:, 16:])
        logits = bb.readout_mlp[2](h_ro)

        v_max = bb.V_max_cap * torch.sigmoid(logits[:, 0])
        r_prol = bb.r_prol_cap * torch.sigmoid(logits[:, 1])
        r_death = bb.r_death_cap * torch.sigmoid(logits[:, 2])
        chi = bb.chi_cap * torch.tanh(logits[:, 3])
        r_kill = (self.r_kill_cap * self.kill_type_mask[tau]) * torch.sigmoid(logits[:, 1] - logits[:, 2])

        out = {
            "V_max": v_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
            "r_kill": r_kill,
        }
        return z_next, H_next, out


# ==============================================================================
# NumPy Weight Extraction & Branchless Numba @njit Kernels
# ==============================================================================


@dataclass
class FiLMNumpyWeights:
    """Frozen NumPy weights for branchless Numba FiLMTANCell execution."""

    backbone: M3NumpyWeights
    film_gamma: np.ndarray       # [K, 28]
    film_beta: np.ndarray        # [K, 28]
    kill_type_mask: np.ndarray   # [K]
    r_kill_cap: float
    num_cell_types: int


def extract_film_numpy_weights(
    model: FiLMTANCell,
    dtype: Any = np.float64,
) -> FiLMNumpyWeights:
    """Extract frozen NumPy weights from a ``FiLMTANCell`` instance."""
    if not isinstance(model, FiLMTANCell):
        raise TypeError(f"Expected FiLMTANCell, got {type(model)!r}")
    np_dtype = np.dtype(dtype)
    bb_weights = extract_m3_numpy_weights(model.backbone, dtype=np_dtype)
    film_gamma = np.ascontiguousarray(model.film_gamma.detach().cpu().numpy().astype(np_dtype, copy=True))
    film_beta = np.ascontiguousarray(model.film_beta.detach().cpu().numpy().astype(np_dtype, copy=True))
    kill_mask = np.ascontiguousarray(model.kill_type_mask.detach().cpu().numpy().astype(np_dtype, copy=True))
    return FiLMNumpyWeights(
        backbone=bb_weights,
        film_gamma=film_gamma,
        film_beta=film_beta,
        kill_type_mask=kill_mask,
        r_kill_cap=float(model.r_kill_cap),
        num_cell_types=int(model.num_cell_types),
    )


@njit(inline="always")
def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(cache=True)
def _film_tan_step_seq(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    num_cell_types: int,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    r_kill_cap: float,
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
    ro_w0: np.ndarray,
    ro_b0: np.ndarray,
    ro_w1: np.ndarray,
    ro_b1: np.ndarray,
    film_gamma: np.ndarray,
    film_beta: np.ndarray,
    kill_type_mask: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    r_kill_out: np.ndarray,
) -> None:
    """Sequential branchless FiLM TAN-Cell step for small N (avoids TBB overhead)."""
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 16 if W < 16 else W
    l0 = np.empty(buf_w, dtype=np.float64)
    l1 = np.empty(buf_w, dtype=np.float64)

    for i in range(n):
        ct_idx = min(max(int(cell_type[i]), 0), num_cell_types - 1)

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
        for tau_w in range(W - 1):
            h0 = H[i, tau_w + 1, 0]
            h1 = H[i, tau_w + 1, 1]
            h2 = H[i, tau_w + 1, 2]
            h3 = H[i, tau_w + 1, 3]
            H_next[i, tau_w, 0] = h0
            H_next[i, tau_w, 1] = h1
            H_next[i, tau_w, 2] = h2
            H_next[i, tau_w, 3] = h3
            sum0 += h0
            sum1 += h1
            sum2 += h2
            sum3 += h3
        H_next[i, W - 1, 0] = u0
        H_next[i, W - 1, 1] = u1
        H_next[i, W - 1, 2] = u2
        H_next[i, W - 1, 3] = u3
        sum0 += u0
        sum1 += u1
        sum2 += u2
        sum3 += u3

        S0 = max(u0 - sum0 * inv_w - eps[0], 0.0)
        S1 = max(u1 - sum1 * inv_w - eps[1], 0.0)
        S2 = max(u2 - sum2 * inv_w - eps[2], 0.0)
        S3 = max(u3 - sum3 * inv_w - eps[3], 0.0)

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
        for tau_w in range(W):
            h0 = H_next[i, tau_w, 0]
            h1 = H_next[i, tau_w, 1]
            h2 = H_next[i, tau_w, 2]
            h3 = H_next[i, tau_w, 3]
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
            l0[tau_w] = val0
            l1[tau_w] = val1
            if val0 > max0:
                max0 = val0
            if val1 > max1:
                max1 = val1

        sum_e0 = 0.0
        sum_e1 = 0.0
        for tau_w in range(W):
            e0 = math.exp(l0[tau_w] - max0)
            e1 = math.exp(l1[tau_w] - max1)
            l0[tau_w] = e0
            l1[tau_w] = e1
            sum_e0 += e0
            sum_e1 += e1

        inv_se0 = 1.0 / sum_e0
        inv_se1 = 1.0 / sum_e1
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        for tau_w in range(W):
            a0 = l0[tau_w] * inv_se0
            a1 = l1[tau_w] * inv_se1
            h0 = H_next[i, tau_w, 0]
            h1 = H_next[i, tau_w, 1]
            h2 = H_next[i, tau_w, 2]
            h3 = H_next[i, tau_w, 3]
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
            pre = (
                state_b0[h]
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2 + state_w0[h, 3] * u3
                + state_w0[h, 4] * c0 + state_w0[h, 5] * c1 + state_w0[h, 6] * c2 + state_w0[h, 7] * c3
                + state_w0[h, 8] * as0 + state_w0[h, 9] * as1 + state_w0[h, 10] * as2 + state_w0[h, 11] * as3
                + state_w0[h, 12] * z0 + state_w0[h, 13] * z1 + state_w0[h, 14] * z2 + state_w0[h, 15] * z3
            )
            act = math.tanh(film_gamma[ct_idx, h] * pre + film_beta[ct_idx, h])
            phi0 += state_w1[0, h] * act
            phi1 += state_w1[1, h] * act
            phi2 += state_w1[2, h] * act
            phi3 += state_w1[3, h] * act

        if use_exp_euler:
            lam_k = lam[0]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            zn0 = decay * z0 + scale * (alpha_z[0] * math.tanh(phi0))

            lam_k = lam[1]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            zn1 = decay * z1 + scale * (alpha_z[1] * math.tanh(phi1))

            lam_k = lam[2]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            zn2 = decay * z2 + scale * (alpha_z[2] * math.tanh(phi2))

            lam_k = lam[3]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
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
            pre = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = math.tanh(film_gamma[ct_idx, 16 + h] * pre + film_beta[ct_idx, 16 + h])
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)
        r_kill_out[i] = (r_kill_cap * kill_type_mask[ct_idx]) * _sigmoid(lo1 - lo2)


@njit(parallel=True, cache=True)
def _film_tan_step_par(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    num_cell_types: int,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    r_kill_cap: float,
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
    ro_w0: np.ndarray,
    ro_b0: np.ndarray,
    ro_w1: np.ndarray,
    ro_b1: np.ndarray,
    film_gamma: np.ndarray,
    film_beta: np.ndarray,
    kill_type_mask: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    r_kill_out: np.ndarray,
) -> None:
    """Thread-private parallel branchless FiLM TAN-Cell step for large N."""
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 16 if W < 16 else W

    for i in prange(n):
        ct_idx = min(max(int(cell_type[i]), 0), num_cell_types - 1)
        l0 = np.empty(buf_w, dtype=np.float64)
        l1 = np.empty(buf_w, dtype=np.float64)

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
        for tau_w in range(W - 1):
            h0 = H[i, tau_w + 1, 0]
            h1 = H[i, tau_w + 1, 1]
            h2 = H[i, tau_w + 1, 2]
            h3 = H[i, tau_w + 1, 3]
            H_next[i, tau_w, 0] = h0
            H_next[i, tau_w, 1] = h1
            H_next[i, tau_w, 2] = h2
            H_next[i, tau_w, 3] = h3
            sum0 += h0
            sum1 += h1
            sum2 += h2
            sum3 += h3
        H_next[i, W - 1, 0] = u0
        H_next[i, W - 1, 1] = u1
        H_next[i, W - 1, 2] = u2
        H_next[i, W - 1, 3] = u3
        sum0 += u0
        sum1 += u1
        sum2 += u2
        sum3 += u3

        S0 = max(u0 - sum0 * inv_w - eps[0], 0.0)
        S1 = max(u1 - sum1 * inv_w - eps[1], 0.0)
        S2 = max(u2 - sum2 * inv_w - eps[2], 0.0)
        S3 = max(u3 - sum3 * inv_w - eps[3], 0.0)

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
        for tau_w in range(W):
            h0 = H_next[i, tau_w, 0]
            h1 = H_next[i, tau_w, 1]
            h2 = H_next[i, tau_w, 2]
            h3 = H_next[i, tau_w, 3]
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
            l0[tau_w] = val0
            l1[tau_w] = val1
            if val0 > max0:
                max0 = val0
            if val1 > max1:
                max1 = val1

        sum_e0 = 0.0
        sum_e1 = 0.0
        for tau_w in range(W):
            e0 = math.exp(l0[tau_w] - max0)
            e1 = math.exp(l1[tau_w] - max1)
            l0[tau_w] = e0
            l1[tau_w] = e1
            sum_e0 += e0
            sum_e1 += e1

        inv_se0 = 1.0 / sum_e0
        inv_se1 = 1.0 / sum_e1
        c0 = 0.0
        c1 = 0.0
        c2 = 0.0
        c3 = 0.0
        for tau_w in range(W):
            a0 = l0[tau_w] * inv_se0
            a1 = l1[tau_w] * inv_se1
            h0 = H_next[i, tau_w, 0]
            h1 = H_next[i, tau_w, 1]
            h2 = H_next[i, tau_w, 2]
            h3 = H_next[i, tau_w, 3]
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
            pre = (
                state_b0[h]
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2 + state_w0[h, 3] * u3
                + state_w0[h, 4] * c0 + state_w0[h, 5] * c1 + state_w0[h, 6] * c2 + state_w0[h, 7] * c3
                + state_w0[h, 8] * as0 + state_w0[h, 9] * as1 + state_w0[h, 10] * as2 + state_w0[h, 11] * as3
                + state_w0[h, 12] * z0 + state_w0[h, 13] * z1 + state_w0[h, 14] * z2 + state_w0[h, 15] * z3
            )
            act = math.tanh(film_gamma[ct_idx, h] * pre + film_beta[ct_idx, h])
            phi0 += state_w1[0, h] * act
            phi1 += state_w1[1, h] * act
            phi2 += state_w1[2, h] * act
            phi3 += state_w1[3, h] * act

        if use_exp_euler:
            lam_k = lam[0]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            zn0 = decay * z0 + scale * (alpha_z[0] * math.tanh(phi0))

            lam_k = lam[1]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            zn1 = decay * z1 + scale * (alpha_z[1] * math.tanh(phi1))

            lam_k = lam[2]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            zn2 = decay * z2 + scale * (alpha_z[2] * math.tanh(phi2))

            lam_k = lam[3]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = -math.expm1(-x_lam) / lam_k if x_lam > 1e-6 else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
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
            pre = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = math.tanh(film_gamma[ct_idx, 16 + h] * pre + film_beta[ct_idx, 16 + h])
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)
        r_kill_out[i] = (r_kill_cap * kill_type_mask[ct_idx]) * _sigmoid(lo1 - lo2)


def film_tan_step_into(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    weights: FiLMNumpyWeights,
    dt: float,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    r_kill_out: np.ndarray,
) -> None:
    """Zero-allocation branchless FiLM TAN-Cell step into preallocated buffers."""
    if n <= 0:
        return
    bb = weights.backbone
    if bb.latent_integrator not in ("euler", "exp_euler"):
        raise ValueError(
            f"Unsupported latent_integrator={bb.latent_integrator!r}; expected 'euler' or 'exp_euler'."
        )
    use_exp_euler = bb.latent_integrator == "exp_euler"
    fn = _film_tan_step_seq if n <= 2048 else _film_tan_step_par
    fn(
        u, z, H, cell_type, n, int(bb.window_size), float(dt),
        bool(bb.use_metric_bandpass), use_exp_euler, int(weights.num_cell_types),
        float(bb.V_max_cap), float(bb.r_prol_cap), float(bb.r_death_cap), float(bb.chi_cap),
        float(weights.r_kill_cap),
        bb.eps, bb.gamma,
        bb.q_w0, float(bb.q_b0), bb.q_w1, float(bb.q_b1),
        bb.k_w0, float(bb.k_b0), bb.k_w1, float(bb.k_b1),
        bb.v_w0, bb.v_b0, bb.v_w1, bb.v_b1,
        bb.W_s, bb.state_w0, bb.state_b0, bb.state_w1, bb.state_b1,
        bb.alpha_z, bb.lam, bb.ro_w0, bb.ro_b0, bb.ro_w1, bb.ro_b1,
        weights.film_gamma, weights.film_beta, weights.kill_type_mask,
        z_next, H_next, V_max_out, r_prol_out, r_death_out, chi_out, r_kill_out,
    )


def film_tan_step_numba(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    cell_type: np.ndarray,
    weights: FiLMNumpyWeights,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Run branchless Numba FiLM TAN-Cell micro-step on ``float32`` or ``float64`` inputs."""
    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    H_arr = np.ascontiguousarray(H, dtype=np.float64)
    ct_arr = np.ascontiguousarray(cell_type)

    n = int(u_arr.shape[0])
    W = int(H_arr.shape[1]) if H_arr.ndim == 3 else int(weights.backbone.window_size)

    z_next = np.empty((n, 4), dtype=np.float64)
    H_next = np.empty((n, W, 4), dtype=np.float64)
    V_max_out = np.empty((n,), dtype=np.float64)
    r_prol_out = np.empty((n,), dtype=np.float64)
    r_death_out = np.empty((n,), dtype=np.float64)
    chi_out = np.empty((n,), dtype=np.float64)
    r_kill_out = np.empty((n,), dtype=np.float64)

    if n > 0:
        film_tan_step_into(
            u_arr, z_arr, H_arr, ct_arr, n, weights, float(dt),
            z_next, H_next, V_max_out, r_prol_out, r_death_out, chi_out, r_kill_out,
        )

    out = {
        "V_max": V_max_out,
        "r_prol": r_prol_out,
        "r_death": r_death_out,
        "chi": chi_out,
        "r_kill": r_kill_out,
    }
    return z_next, H_next, out


__all__ = [
    "TUMOR",
    "CD8_TCELL",
    "MACROPHAGE",
    "CAF",
    "NUM_CELL_TYPES",
    "FILM_DIM",
    "CELL_TYPE_NAMES",
    "DEFAULT_R_KILL_CAP",
    "CellType",
    "FiLMTANCell",
    "FiLMNumpyWeights",
    "extract_film_numpy_weights",
    "film_tan_step_into",
    "film_tan_step_numba",
]
