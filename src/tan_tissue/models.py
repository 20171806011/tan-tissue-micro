"""Cell micro-models (M0, M1, M2, M3) for multicellular tissue simulation.

Implements the four-way ablation family specified in SPEC.md:
- M3TANCell (578 trainable params): Full TAN-Cell with Stage 1 rectified surprise
  gate, 2-head P1-A 1D metric band-pass temporal attention, bias-free surprise-
  modulated context injection, dissipative latent ODE (-Lambda z), and physics-
  locked phenotypic readout.
- M2NoMetricTAN (578 trainable params): Identical to M3 except attention logits
  use monotonic scalar dot-product (+gamma_m * q * k) instead of squared distance.
- M0MarkovMLP (588 trainable params): Markov-monotonic tiny MLP (u -> 24 -> 16 -> 4)
  with identical physical output locks; latent z fixed to zero and H unused.
- M1OverparamMLP (68,360 trainable params): Unconstrained 100x over-parameterized
  black-box MLP (28 -> SiLU -> 192 -> SiLU -> 192 -> SiLU -> 128 -> 8) without
  dissipative -Lambda z lock or non-negativity/upper-cap physical locks.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_V_MAX_CAP = 0.0040
DEFAULT_R_PROL_CAP = 0.60
DEFAULT_R_DEATH_CAP = 0.80
DEFAULT_CHI_CAP = 0.15
DEFAULT_WINDOW_SIZE = 5


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _get_caps(cfg: Optional[Any]) -> Tuple[float, float, float, float, int]:
    v_max_cap = float(getattr(cfg, "V_max_cap", DEFAULT_V_MAX_CAP)) if cfg is not None else DEFAULT_V_MAX_CAP
    r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
    r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
    chi_cap = float(getattr(cfg, "chi_cap", DEFAULT_CHI_CAP)) if cfg is not None else DEFAULT_CHI_CAP
    window_size = (
        int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
        if cfg is not None
        else DEFAULT_WINDOW_SIZE
    )
    return v_max_cap, r_prol_cap, r_death_cap, chi_cap, window_size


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


def _init_locked_readout_bias(linear: nn.Linear) -> None:
    """Initialize final readout bias in the active gradient regime for uptake, growth & necrosis."""
    if linear.bias is not None:
        with torch.no_grad():
            linear.bias.copy_(torch.tensor([0.7, -0.1, -0.4, 0.0], dtype=linear.bias.dtype))


class _BaseTANCell(nn.Module):
    """Shared implementation for M3 (1D metric band-pass) and M2 (dot-product)."""

    def __init__(
        self,
        cfg: Optional[Any] = None,
        use_metric_bandpass: bool = True,
        latent_integrator: str = "euler",
        lambda_max: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.V_max_cap, self.r_prol_cap, self.r_death_cap, self.chi_cap, self.window_size = _get_caps(cfg)
        self.use_metric_bandpass = bool(use_metric_bandpass)
        self.latent_integrator, self.lambda_max = _validate_latent_guardrails(
            latent_integrator, lambda_max, cfg=cfg
        )
        self.n_heads = 2
        self.d_u = 4
        self.d_z = 4
        self.d_v = 2

        # 1. Stage 1 Rectified Surprise Gate (4 params)
        self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.5))

        # 2. P1-A 2-head Temporal Attention (25 params/head * 2 = 50 params)
        self.q_projs = nn.ModuleList([nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)])
        self.k_projs = nn.ModuleList([nn.Linear(self.d_u, 1) for _ in range(self.n_heads)])
        self.v_projs = nn.ModuleList([nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)])
        with torch.no_grad():
            for proj in (*self.q_projs, *self.k_projs, *self.v_projs):
                proj.weight.mul_(1.5)
        self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 2.0))

        # 3. Bias-free Surprise-Modulated Context Injection (16 params)
        self.W_s = nn.Linear(self.d_u, self.d_u, bias=False)
        with torch.no_grad():
            self.W_s.weight.mul_(1.6)

        # 4. Dissipative Latent State ODE Update (340 + 4 + 4 = 348 params)
        s0 = nn.Linear(16, 16)
        s1 = nn.Linear(16, self.d_z)
        with torch.no_grad():
            s0.weight.mul_(1.6)
            s1.weight.mul_(1.6)
        self.state_mlp = nn.Sequential(
            s0,
            nn.Tanh(),
            s1,
            nn.Tanh(),
        )
        self.alpha_z_raw = nn.Parameter(torch.zeros(self.d_z))
        self.lambda_raw = nn.Parameter(torch.full((self.d_z,), -0.5))

        # 5. Physics-Locked Phenotypic Readout Head (108 + 52 = 160 params)
        ro0 = nn.Linear(self.d_z + self.d_u, 12)
        with torch.no_grad():
            ro0.weight.mul_(1.4)
        readout_out = nn.Linear(12, 4)
        _init_locked_readout_bias(readout_out)
        self.readout_mlp = nn.Sequential(
            ro0,
            nn.Tanh(),
            readout_out,
        )

    def _apply_physical_locks(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        v_max = self.V_max_cap * torch.sigmoid(logits[:, 0])
        r_prol = self.r_prol_cap * torch.sigmoid(logits[:, 1])
        r_death = self.r_death_cap * torch.sigmoid(logits[:, 2])
        chi = self.chi_cap * torch.tanh(logits[:, 3])
        return {
            "V_max": v_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
        }

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # Shift history window first: H_next = [H[:, 1:, :], u[:, None, :]]
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # 1. Stage 1 Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # 2. 2-Head Temporal Attention over H_next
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
            alpha_m = torch.softmax(logits_m, dim=-1)  # [N, W]
            c_m = torch.bmm(alpha_m.unsqueeze(1), v_m).squeeze(1)  # [N, 2]
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)  # [N, 4]

        # 3. Bias-free Surprise-Modulated Context Injection
        g = torch.tanh(self.W_s(S))
        A_surp = g * C

        # 4. Dissipative Latent State ODE Update
        e = torch.cat([u, C, A_surp, z], dim=-1)  # [N, 16]
        phi_e = self.state_mlp(e)
        alpha_z = F.softplus(self.alpha_z_raw)
        lam = 0.10 + F.softplus(self.lambda_raw)
        if self.lambda_max is not None:
            lam = torch.clamp(lam, max=float(self.lambda_max))
        if self.latent_integrator == "euler":
            z_next = z + float(dt) * (-lam * z + alpha_z * phi_e)
        else:
            dt_f = float(dt)
            x_lam = lam * dt_f
            decay = torch.exp(-x_lam)
            phi_scale = torch.where(
                x_lam > 1e-6,
                -torch.expm1(-x_lam) / torch.clamp(lam, min=1e-12),
                dt_f * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0),
            )
            z_next = decay * z + phi_scale * (alpha_z * phi_e)

        # 5. Physics-Locked Phenotypic Readout Head
        logits = self.readout_mlp(torch.cat([z_next, u], dim=-1))
        out = self._apply_physical_locks(logits)
        return z_next, H_next, out


class M3TANCell(_BaseTANCell):
    """Full TAN-Cell (578 trainable params) with P1-A 1D metric band-pass kernel."""

    model_name = "M3"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        latent_integrator: str = "euler",
        lambda_max: Optional[float] = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            use_metric_bandpass=True,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )


class M2NoMetricTAN(_BaseTANCell):
    """TAN-Cell ablation (578 trainable params) using monotonic dot-product attention."""

    model_name = "M2"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        latent_integrator: str = "euler",
        lambda_max: Optional[float] = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            use_metric_bandpass=False,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )


class M0MarkovMLP(nn.Module):
    """Markov-monotonic tiny MLP baseline (588 trainable params)."""

    model_name = "M0"

    def __init__(self, cfg: Optional[Any] = None) -> None:
        super().__init__()
        self.V_max_cap, self.r_prol_cap, self.r_death_cap, self.chi_cap, self.window_size = _get_caps(cfg)
        h0 = nn.Linear(4, 24)
        h1 = nn.Linear(24, 16)
        with torch.no_grad():
            h0.weight.mul_(1.4)
            h1.weight.mul_(1.4)
        out_layer = nn.Linear(16, 4)
        _init_locked_readout_bias(out_layer)
        self.mlp = nn.Sequential(
            h0,
            nn.Tanh(),
            h1,
            nn.Tanh(),
            out_layer,
        )

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        logits = self.mlp(u)
        out = {
            "V_max": self.V_max_cap * torch.sigmoid(logits[:, 0]),
            "r_prol": self.r_prol_cap * torch.sigmoid(logits[:, 1]),
            "r_death": self.r_death_cap * torch.sigmoid(logits[:, 2]),
            "chi": self.chi_cap * torch.tanh(logits[:, 3]),
        }
        z_next = torch.zeros_like(z)
        return z_next, H_next, out


class M1OverparamMLP(nn.Module):
    """Unconstrained >100x over-parameterized black-box MLP (68,360 trainable params)."""

    model_name = "M1"

    def __init__(self, cfg: Optional[Any] = None) -> None:
        super().__init__()
        _, _, _, _, self.window_size = _get_caps(cfg)
        in_dim = 4 + self.window_size * 4 + 4  # 28 for W=5
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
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
        dz = raw[:, :4]
        z_next = z + float(dt) * dz
        # Soft-clamped only against NaN/Inf at +-20; V_max can go negative!
        pheno = 20.0 * torch.tanh(raw[:, 4:] / 20.0)
        out = {
            "V_max": pheno[:, 0],
            "r_prol": pheno[:, 1],
            "r_death": pheno[:, 2],
            "chi": pheno[:, 3],
        }
        return z_next, H_next, out


def build_model(name: str, cfg: Optional[Any] = None, **kwargs: Any) -> nn.Module:
    """Factory returning M0, M1, M2, or M3 micro-model."""
    allowed_kwargs = {"latent_integrator", "lambda_max"}
    unknown_kwargs = set(kwargs.keys()) - allowed_kwargs
    if unknown_kwargs:
        raise ValueError(
            f"Unsupported keyword arguments for build_model: {sorted(unknown_kwargs)!r}."
        )
    latent_integrator = kwargs.get("latent_integrator", "euler")
    lambda_max = kwargs.get("lambda_max", None)

    key = name.strip().upper()
    if key == "M0":
        if latent_integrator != "euler" or lambda_max is not None:
            raise ValueError(
                f"Model 'M0' does not support non-default latent guardrails "
                f"(got latent_integrator={latent_integrator!r}, lambda_max={lambda_max!r})."
            )
        return M0MarkovMLP(cfg=cfg)
    if key == "M1":
        if latent_integrator != "euler" or lambda_max is not None:
            raise ValueError(
                f"Model 'M1' does not support non-default latent guardrails "
                f"(got latent_integrator={latent_integrator!r}, lambda_max={lambda_max!r})."
            )
        return M1OverparamMLP(cfg=cfg)
    if key == "M2":
        return M2NoMetricTAN(
            cfg=cfg,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )
    if key == "M3":
        return M3TANCell(
            cfg=cfg,
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )
    raise ValueError(f"Unknown model name: {name!r}. Expected one of 'M0', 'M1', 'M2', 'M3'.")
