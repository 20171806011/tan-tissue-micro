"""Autograd-safe O(N^2) soft-mode cell mechanics and Vogel disk initialization."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from tan_tissue.config import SimConfig

GOLDEN_ANGLE_INV = 0.6180339887498949


def compute_soft_forces(
    x: Tensor,
    m: Tensor,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
) -> tuple[Tensor, Tensor]:
    """Compute pairwise short-range mechanical forces and local crowding cue rho_loc.

    Uses masked O(N^2) out-of-place tensor operations that are 100% autograd-safe.
    Returns:
        F_mech: Tensor[N, 2]
        rho_loc: Tensor[N] normalized by 6.0 so typical confluent packing ~ 1.0
    """
    N = x.shape[0]
    if N == 0:
        return (
            torch.zeros((0, 2), dtype=x.dtype, device=x.device),
            torch.zeros((0,), dtype=x.dtype, device=x.device),
        )

    disp = x[:, None, :] - x[None, :, :]  # [N, N, 2], r_ij = x_i - x_j
    r_sq = (disp * disp).sum(dim=-1)
    # Autograd-safe regularization: non-zero inside sqrt avoids inf/NaN on diagonal
    r = torch.sqrt(r_sq + 1e-16) + 1e-8

    eye = torch.eye(N, dtype=torch.bool, device=x.device)
    in_range = (~eye) & (r < r_cut)
    in_rep = in_range & (r < r_eq)
    in_adh = in_range & (r >= r_eq)

    f_rep = k_rep * (1.0 - r / r_eq)
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    f_adh = -adh_scale * (r - r_eq) * (r_cut - r)

    f_scalar = torch.where(
        in_rep,
        f_rep,
        torch.where(in_adh, f_adh, torch.zeros_like(r)),
    )

    m_pair = m[:, None] * m[None, :]
    unit_dir = disp / r.unsqueeze(-1)
    pair_forces = (m_pair * f_scalar).unsqueeze(-1) * unit_dir
    F_mech = pair_forces.sum(dim=1)

    # Local crowding cue: sum_{j != i, r < r_cut} m_j * (1 - r / r_cut)^2 / 6.0
    crowd_term = torch.where(
        in_range,
        (1.0 - r / r_cut) ** 2,
        torch.zeros_like(r),
    )
    rho_loc = (crowd_term * m[None, :]).sum(dim=1) / 6.0
    return F_mech, rho_loc


def init_spheroid_disk(
    n_active: int,
    n_slots: int,
    radius: float,
    cfg: SimConfig | None = None,
    seed: int = 0,
    w_init: float = 0.65,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Initialize a 2D spheroid disk via golden-angle Vogel spiral packing.

    Active cells occupy indices [0, n_active) with w = w_init, d = 0.
    Vacant slots occupy indices [n_active, n_slots) at (0, 0) with w = 0, d = 0.
    """
    if cfg is None:
        cfg = SimConfig()
    if n_active < 0 or n_slots < n_active:
        raise ValueError(f"Invalid counts: n_active={n_active}, n_slots={n_slots}")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    x_np = np.zeros((n_slots, 2), dtype=np.float64)
    w_np = np.zeros((n_slots,), dtype=np.float64)
    d_np = np.zeros((n_slots,), dtype=np.float64)

    if n_active > 0:
        rng = np.random.default_rng(seed)
        theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
        if n_active == 1:
            x_np[0, :] = 0.0
        else:
            idx = np.arange(n_active, dtype=np.float64)
            r_k = float(radius) * np.sqrt((idx + 0.5) / float(n_active))
            theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
            x_np[:n_active, 0] = r_k * np.cos(theta_k)
            x_np[:n_active, 1] = r_k * np.sin(theta_k)
            if radius > 0.0:
                jitter = rng.normal(0.0, 0.015 * cfg.r_eq, size=(n_active, 2))
                x_np[:n_active] += jitter

        bound = cfg.L - cfg.r_eq
        x_np[:n_active] = np.clip(x_np[:n_active], -bound, bound)
        w_np[:n_active] = float(w_init)

    x_t = torch.tensor(x_np, dtype=dtype, device=dev)
    w_t = torch.tensor(w_np, dtype=dtype, device=dev)
    d_t = torch.tensor(d_np, dtype=dtype, device=dev)
    return x_t, w_t, d_t
