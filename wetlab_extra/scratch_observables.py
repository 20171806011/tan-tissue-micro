"""Differentiable 1D scratch-axis observable operator, state initialization, and wound-closure metrics.

Implements SPEC.md §§4.1, 4.3, and 4.6 inside ``wetlab_extra/`` without modifying ``src/tan_tissue/``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Callable, Union

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.pde import cic_gather, cic_gradient
from tan_tissue.soft_sim import SoftState

from wetlab_extra.fast_soft_sim import compute_soft_forces_cell_list

ArrayLike = Union[Tensor, np.ndarray]

# Physical domain and normalization constants (SPEC.md §§3.1-3.2, 4.1)
WIDTH_PARALLEL_UM = 1440.0
HEIGHT_PERPENDICULAR_UM = 1900.0
FOV_AREA_MM2 = 2.736
X_CENTER_UM = 720.0
Y_CENTER_UM = 950.0
L0_UM = 950.0
X_FOV_NORM_LIMIT = X_CENTER_UM / L0_UM  # 720.0 / 950.0 = 0.7578947368421053

N_BINS = 20
DY_NORM = 0.10
DY_UM = 95.0
A_BIN_MM2 = 0.1368
SIGMA_NORM = 0.05

W_BAR_0 = 0.6375  # Mean of U(0.425, 0.85) = 0.75 * w_div
W_ALIVE_THRESH = 0.15


def canonical_scratch_config() -> SimConfig:
    """Return canonical SimConfig for the PC-3 scratch-assay benchmark (SPEC.md §3.2)."""
    return SimConfig(
        L=1.0,
        G=64,
        dt=0.25,
        l0_um=L0_UM,
        r_eq=0.021,
        r_cut=0.033,
        rho_seal=800.0,
        M_mech=5,
    )


def scratch_bin_centers_np(n_bins: int = N_BINS, l0_um: float = L0_UM) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_centers_norm, y_centers_um) for uniform perpendicular bins over [-1, 1]."""
    dy_norm = 2.0 / float(n_bins)
    y_centers_norm = -1.0 + (np.arange(n_bins, dtype=np.float64) + 0.5) * dy_norm
    y_centers_um = (y_centers_norm + 1.0) * float(l0_um)
    return y_centers_norm, y_centers_um


def scratch_bin_centers_torch(
    n_bins: int = N_BINS,
    l0_um: float = L0_UM,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Return PyTorch (y_centers_norm, y_centers_um) tensors for uniform perpendicular bins."""
    dy_norm = 2.0 / float(n_bins)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    y_centers_norm = -1.0 + (torch.arange(n_bins, dtype=dtype, device=dev) + 0.5) * dy_norm
    y_centers_um = (y_centers_norm + 1.0) * float(l0_um)
    return y_centers_norm, y_centers_um


def compute_scratch_rho_y_torch(
    y_norm: Tensor,
    weights: Tensor | None = None,
    n_bins: int = N_BINS,
    sigma_norm: float = SIGMA_NORM,
    bin_area_mm2: float = A_BIN_MM2,
) -> Tensor:
    """Compute mass-conserving 1D partition-of-unity Gaussian kernel density (cells/mm^2).

    Autograd is preserved cleanly through both ``y_norm`` and ``weights``.
    """
    y_flat = y_norm.reshape(-1)
    dtype = y_flat.dtype if y_flat.is_floating_point() else torch.float32
    y_flat = y_flat.to(dtype=dtype)
    device = y_flat.device

    if y_flat.numel() == 0:
        return torch.zeros((n_bins,), dtype=dtype, device=device)

    if weights is None:
        q = torch.ones_like(y_flat)
    else:
        q = weights.reshape(-1).to(dtype=dtype, device=device)

    dy_norm = 2.0 / float(n_bins)
    y_centers = -1.0 + (torch.arange(n_bins, dtype=dtype, device=device) + 0.5) * dy_norm
    diff = (y_flat.unsqueeze(1) - y_centers.unsqueeze(0)) / float(sigma_norm)
    kern_raw = torch.exp(-0.5 * diff * diff)
    kern = kern_raw / (kern_raw.sum(dim=1, keepdim=True) + 1e-12)
    counts_per_bin = torch.sum(q.unsqueeze(1) * kern, dim=0)
    return counts_per_bin / float(bin_area_mm2)


def compute_scratch_rho_y_numpy(
    y_norm: np.ndarray,
    weights: np.ndarray | None = None,
    n_bins: int = N_BINS,
    sigma_norm: float = SIGMA_NORM,
    bin_area_mm2: float = A_BIN_MM2,
) -> np.ndarray:
    """NumPy equivalent of ``compute_scratch_rho_y_torch`` in float64."""
    y_flat = np.asarray(y_norm, dtype=np.float64).reshape(-1)
    if y_flat.size == 0:
        return np.zeros((n_bins,), dtype=np.float64)

    if weights is None:
        q = np.ones_like(y_flat, dtype=np.float64)
    else:
        q = np.asarray(weights, dtype=np.float64).reshape(-1)

    dy_norm = 2.0 / float(n_bins)
    y_centers = -1.0 + (np.arange(n_bins, dtype=np.float64) + 0.5) * dy_norm
    diff = (y_flat[:, None] - y_centers[None, :]) / float(sigma_norm)
    kern_raw = np.exp(-0.5 * diff * diff)
    kern = kern_raw / (np.sum(kern_raw, axis=1, keepdims=True) + 1e-12)
    counts_per_bin = np.sum(q[:, None] * kern, axis=0)
    return counts_per_bin / float(bin_area_mm2)


def _extract_x_w(state: Any) -> tuple[ArrayLike, ArrayLike]:
    """Extract active/all (x, w) arrays from SoftState, HardDiscreteSimulator, or dict."""
    if isinstance(state, dict):
        return state["x"], state["w"]
    if hasattr(state, "n_active") and hasattr(state, "x") and hasattr(state, "w"):
        n_act = int(state.n_active)
        return state.x[:n_act], state.w[:n_act]
    if hasattr(state, "x") and hasattr(state, "w"):
        return state.x, state.w
    raise TypeError(f"Unsupported state object for scratch observables: {type(state)!r}")


def compute_scratch_observables(
    state: Any,
    cfg: SimConfig | None = None,
    *,
    hard_mode: bool = False,
    w_bar_0: float = W_BAR_0,
    alive_thresh: float = W_ALIVE_THRESH,
    n_bins: int = N_BINS,
    sigma_norm: float = SIGMA_NORM,
    bin_area_mm2: float = A_BIN_MM2,
) -> dict[str, Any]:
    """Compute 1D scratch density profile ``rho_y`` and cell count ``N_eff``.

    In differentiable training mode (``hard_mode=False``), uses ``q_i = w_i / w_bar_0``
    and ``N_eff = sum(w_i) / w_bar_0``. In discrete evaluation mode (``hard_mode=True``),
    uses ``q_i = I(w_i > 0.15)``.
    """
    del cfg  # Dimensions are fixed by the physical scratch-assay FOV contract (SPEC.md §4.1).
    x_raw, w_raw = _extract_x_w(state)
    is_torch = isinstance(x_raw, Tensor) or isinstance(w_raw, Tensor)

    if is_torch:
        ref = x_raw if isinstance(x_raw, Tensor) else w_raw
        assert isinstance(ref, Tensor)
        dtype = ref.dtype if ref.is_floating_point() else torch.float32
        device = ref.device
        x_t = torch.as_tensor(x_raw, dtype=dtype, device=device)
        w_t = torch.as_tensor(w_raw, dtype=dtype, device=device).reshape(-1)
        if x_t.shape[0] == 0:
            return {
                "rho_y": torch.zeros((n_bins,), dtype=dtype, device=device),
                "N_eff": torch.zeros((), dtype=dtype, device=device),
            }
        if hard_mode:
            q = (w_t > float(alive_thresh)).to(dtype=dtype)
        else:
            q = w_t / float(w_bar_0)
        rho_y = compute_scratch_rho_y_torch(
            x_t[:, 1],
            weights=q,
            n_bins=n_bins,
            sigma_norm=sigma_norm,
            bin_area_mm2=bin_area_mm2,
        )
        n_eff = q.sum()
        return {"rho_y": rho_y, "N_eff": n_eff}

    x_np = np.asarray(x_raw, dtype=np.float64)
    w_np = np.asarray(w_raw, dtype=np.float64).reshape(-1)
    if x_np.shape[0] == 0:
        return {
            "rho_y": np.zeros((n_bins,), dtype=np.float64),
            "N_eff": 0.0,
        }
    if hard_mode:
        q_np = (w_np > float(alive_thresh)).astype(np.float64)
    else:
        q_np = w_np / float(w_bar_0)
    rho_y_np = compute_scratch_rho_y_numpy(
        x_np[:, 1],
        weights=q_np,
        n_bins=n_bins,
        sigma_norm=sigma_norm,
        bin_area_mm2=bin_area_mm2,
    )
    return {"rho_y": rho_y_np, "N_eff": float(np.sum(q_np))}


def make_scratch_target_extractor(
    cfg: SimConfig | None = None,
    *,
    w_bar_0: float = W_BAR_0,
) -> Callable[[dict[str, Any], SoftState, dict[str, Any]], dict[str, Any]]:
    """Build a ``ReplayPoolTrainer`` ``target_extractor`` injecting ``rho_y`` and ``N_eff``."""

    def _extractor(
        obs_dict: dict[str, Any],
        next_state: SoftState,
        stats: dict[str, Any],
    ) -> dict[str, Any]:
        del stats
        scratch_obs = compute_scratch_observables(
            next_state,
            cfg=cfg,
            hard_mode=False,
            w_bar_0=w_bar_0,
        )
        out = dict(obs_dict)
        out["rho_y"] = scratch_obs["rho_y"]
        out["N_eff"] = scratch_obs["N_eff"]
        return out

    return _extractor


def init_scratch_state(
    coords_um: ArrayLike,
    cfg: SimConfig | None = None,
    n_slots: int = 2800,
    seed: int = 0,
    c_ext: float = 1.0,
    p_ext: float = 0.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> SoftState:
    """Initialize a ``SoftState`` directly from real t=0h single-cell coordinates (um).

    Follows SPEC.md §4.3:
    - Maps ``coords_um`` onto dimensionless coordinates clamped to ``[-L + r_eq, L - r_eq]``.
    - Initializes desynchronized initial cell cycle phase ``w[:n_act] ~ U(0.425, 0.85)``
      (mean ``0.6375``), ``d = 0``, ``z = 0``.
    - Computes initial sensing ``u(0)`` via ``compute_soft_forces_cell_list``,
      ``cic_gather``, and ``cic_gradient``, and tiles into ``H[:n_act]``.
    """
    cfg_eff = cfg if cfg is not None else canonical_scratch_config()
    dev = torch.device(device) if device is not None else torch.device("cpu")

    if isinstance(coords_um, Tensor):
        coords_np = coords_um.detach().cpu().numpy().astype(np.float64)
    else:
        coords_np = np.asarray(coords_um, dtype=np.float64)

    if coords_np.size == 0:
        coords_np = coords_np.reshape(0, 2)
    elif coords_np.ndim != 2 or coords_np.shape[1] != 2:
        raise ValueError(f"Expected coords_um shape (N, 2), got {coords_np.shape}")

    n_act = int(coords_np.shape[0])
    if n_act > int(n_slots):
        raise ValueError(f"n_act={n_act} exceeds n_slots={n_slots}")

    x_np = np.zeros((n_slots, 2), dtype=np.float64)
    w_np = np.zeros((n_slots,), dtype=np.float64)
    d_np = np.zeros((n_slots,), dtype=np.float64)

    if n_act > 0:
        l0 = float(cfg_eff.l0_um)
        x_norm = (coords_np[:, 0] - X_CENTER_UM) / l0
        y_norm = (coords_np[:, 1] - Y_CENTER_UM) / l0
        coords_norm = np.stack([x_norm, y_norm], axis=1)
        bound = float(cfg_eff.L - cfg_eff.r_eq)
        x_np[:n_act] = np.clip(coords_norm, -bound, bound)

        rng = np.random.default_rng(seed)
        w_np[:n_act] = rng.uniform(0.425, 0.85, size=(n_act,))

    x = torch.tensor(x_np, dtype=dtype, device=dev)
    w = torch.tensor(w_np, dtype=dtype, device=dev)
    d = torch.tensor(d_np, dtype=dtype, device=dev)
    c_grid = torch.full((cfg_eff.G, cfg_eff.G), float(c_ext), dtype=dtype, device=dev)
    p_grid = torch.full((cfg_eff.G, cfg_eff.G), float(p_ext), dtype=dtype, device=dev)
    z = torch.zeros((n_slots, cfg_eff.d_z), dtype=dtype, device=dev)
    H = torch.zeros((n_slots, cfg_eff.W, cfg_eff.d_u), dtype=dtype, device=dev)

    m = torch.clamp(w + d, min=0.0, max=1.0)
    active_idx = torch.nonzero(m >= 1e-3, as_tuple=False).squeeze(-1)
    if active_idx.numel() > 0:
        x_act = x[active_idx]
        m_act = m[active_idx]
        _, rho_loc = compute_soft_forces_cell_list(
            x_act,
            m_act,
            cfg_eff.r_eq,
            cfg_eff.r_cut,
            cfg_eff.k_rep,
            cfg_eff.k_adh,
            L=cfg_eff.L,
        )
        c_cell = cic_gather(c_grid, x_act, cfg_eff.L)
        p_cell = cic_gather(p_grid, x_act, cfg_eff.L)
        grad_c = cic_gradient(c_grid, x_act, cfg_eff.L)
        grad_c_norm = torch.sqrt((grad_c * grad_c).sum(dim=-1) + 1e-16)
        u0_act = torch.stack([c_cell, p_cell, rho_loc, grad_c_norm], dim=-1)
        H = H.index_copy(0, active_idx, u0_act[:, None, :].repeat(1, cfg_eff.W, 1))

    return SoftState(
        x=x,
        z=z,
        H=H,
        w=w,
        d=d,
        c_grid=c_grid,
        p_grid=p_grid,
        t=0.0,
    )


def compute_wound_gap_from_profile(
    rho: ArrayLike,
    dy_um: float = DY_UM,
) -> tuple[float, float]:
    """Compute ``(W_gap_um, rho_flank)`` from a 20-bin 1D density profile (SPEC.md §4.6)."""
    if isinstance(rho, Tensor):
        rho_np = rho.detach().cpu().numpy().astype(np.float64)
    else:
        rho_np = np.asarray(rho, dtype=np.float64)
    if rho_np.shape != (N_BINS,):
        raise ValueError(f"Expected ({N_BINS},) density profile, got {rho_np.shape}")

    flank_idx = np.array([0, 1, 2, 17, 18, 19], dtype=np.int64)
    interior_idx = np.arange(3, 17, dtype=np.int64)
    rho_flank = float(np.mean(rho_np[flank_idx]))
    denom = max(rho_flank, 1e-6)
    deficit = np.maximum(0.0, 1.0 - rho_np[interior_idx] / denom)
    w_gap_um = float(float(dy_um) * np.sum(deficit))
    return w_gap_um, rho_flank


def compute_wound_gap_and_speed(
    rho_0h: ArrayLike,
    rho_18h: ArrayLike,
    rho_36h: ArrayLike,
    dy_um: float = DY_UM,
) -> dict[str, float]:
    """Compute W_gap(t), rho_flank(t), and 36h apparent single-front speed v_front (SPEC.md §4.6)."""
    w0, flank0 = compute_wound_gap_from_profile(rho_0h, dy_um=dy_um)
    w18, flank18 = compute_wound_gap_from_profile(rho_18h, dy_um=dy_um)
    w36, flank36 = compute_wound_gap_from_profile(rho_36h, dy_um=dy_um)
    v_front = (w0 - w36) / (2.0 * 36.0)
    return {
        "W_gap_0h_um": float(w0),
        "W_gap_18h_um": float(w18),
        "W_gap_36h_um": float(w36),
        "rho_flank_0h": float(flank0),
        "rho_flank_18h": float(flank18),
        "rho_flank_36h": float(flank36),
        "front_speed_um_per_h": float(v_front),
    }


def compute_lateral_escape_fraction(
    x: ArrayLike,
    w: ArrayLike,
    x_fov_limit: float = X_FOV_NORM_LIMIT,
    alive_thresh: float = W_ALIVE_THRESH,
) -> float:
    """Compute fraction of live cells (w > 0.15) that diffused outside |x_norm| <= 720/950."""
    if isinstance(x, Tensor):
        x_np = x.detach().cpu().numpy().astype(np.float64)
    else:
        x_np = np.asarray(x, dtype=np.float64)
    if isinstance(w, Tensor):
        w_np = w.detach().cpu().numpy().astype(np.float64).reshape(-1)
    else:
        w_np = np.asarray(w, dtype=np.float64).reshape(-1)

    if x_np.shape[0] == 0:
        return 0.0
    alive = w_np > float(alive_thresh)
    n_alive = int(np.sum(alive))
    if n_alive == 0:
        return 0.0
    escaped = alive & (np.abs(x_np[:, 0]) > float(x_fov_limit))
    return float(np.sum(escaped) / float(n_alive))
