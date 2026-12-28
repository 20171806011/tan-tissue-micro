"""3D Traceless Symmetric Nematic ECM Q-Tensor & ECMVascularTANCell (Phase 2 / Phase 3a).

Implements Track 5 Mode 1 and Lean 4 Module 8 (``TANTissue.BiologicalControlAnd3D``)
primitives inside ``research_phase2_ecm_vascular``:
  - 5-component traceless symmetric nematic tensor representation:
    q5 = (Q_xx, Q_yy, Q_xy, Q_xz, Q_yz), with Q_zz = -(Q_xx + Q_yy).
  - Exact antiparallel invariance Q(-n) = Q(n), symmetry, and tracelessness.
  - 3D trilinear Cloud-in-Cell (CIC) splat/gather operators on [-L, L]^3.
  - Direct quantitative comparison of naive vector averaging vs. nematic Q-tensor
    averaging on antiparallel collagen fiber bundles.
  - Compact 692-parameter ``ECMVascularTANCell`` (O(1)-in-W, exp_euler latent ODE,
    7 physics-locked outputs, compatible with ``tan_tissue.trust_diagnostics``).
  - Extended ``compute_phase2_conservation_residual`` verifier monitor.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tan_tissue.models import count_parameters
from tan_tissue.trust_diagnostics import compute_latent_bound_Bz


TensorOrArray = Union[np.ndarray, torch.Tensor]
ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Any], float, int]

DEFAULT_V_MAX_CAP = 0.0040
DEFAULT_R_PROL_CAP = 0.60
DEFAULT_R_DEATH_CAP = 0.80
DEFAULT_CHI_CAP = 0.15
DEFAULT_ALPHA_GUID_CAP = 2.0
DEFAULT_R_MMP_CAP = 0.20
DEFAULT_R_ECM_DEP_CAP = 0.10
DEFAULT_WINDOW_SIZE = 5


# ==============================================================================
# 1. Backend-Preserving 3D 5-Component Nematic Q-Tensor Math
# ==============================================================================


def _resolve_np_float_dtype(arr: np.ndarray) -> np.dtype:
    return np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)


def _resolve_torch_float_dtype(t: torch.Tensor) -> torch.dtype:
    if t.dtype in (torch.float32, torch.float64):
        return t.dtype
    return torch.float32


def unit_vec_to_q5(n: TensorOrArray) -> TensorOrArray:
    """Convert 3D unit vector(s) ``n [..., 3]`` into 5-component nematic ``q5 [..., 5]``.

    Ordering: ``(Q_xx, Q_yy, Q_xy, Q_xz, Q_yz)`` where
    ``Q_ij(n) = n_i n_j - (1/3) delta_ij``.
    """
    if isinstance(n, torch.Tensor):
        if n.ndim == 0 or n.shape[-1] != 3:
            raise ValueError(f"Expected n with last dimension 3, got shape {tuple(n.shape)}.")
        out_dtype = _resolve_torch_float_dtype(n)
        nt = n.to(dtype=out_dtype)
        norm = torch.linalg.vector_norm(nt, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)
        u = nt / norm
        nx, ny, nz = u[..., 0], u[..., 1], u[..., 2]
        one_third = 1.0 / 3.0
        return torch.stack(
            (nx * nx - one_third, ny * ny - one_third, nx * ny, nx * nz, ny * nz),
            dim=-1,
        )

    arr = np.asarray(n)
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(f"Expected n with last dimension 3, got shape {arr.shape}.")
    out_dtype = _resolve_np_float_dtype(arr)
    na = arr.astype(out_dtype, copy=False)
    norm = np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), out_dtype.type(1e-12))
    u = na / norm
    nx, ny, nz = u[..., 0], u[..., 1], u[..., 2]
    one_third = out_dtype.type(1.0 / 3.0)
    return np.stack(
        (nx * nx - one_third, ny * ny - one_third, nx * ny, nx * nz, ny * nz),
        axis=-1,
    ).astype(out_dtype, copy=False)


def q5_to_matrix(q5: TensorOrArray) -> TensorOrArray:
    """Reconstruct symmetric traceless 3x3 matrix ``Q [..., 3, 3]`` from ``q5 [..., 5]``."""
    if isinstance(q5, torch.Tensor):
        if q5.ndim == 0 or q5.shape[-1] != 5:
            raise ValueError(f"Expected q5 with last dimension 5, got shape {tuple(q5.shape)}.")
        out_dtype = _resolve_torch_float_dtype(q5)
        qt = q5.to(dtype=out_dtype)
        qxx, qyy, qxy, qxz, qyz = qt[..., 0], qt[..., 1], qt[..., 2], qt[..., 3], qt[..., 4]
        qzz = -(qxx + qyy)
        row0 = torch.stack((qxx, qxy, qxz), dim=-1)
        row1 = torch.stack((qxy, qyy, qyz), dim=-1)
        row2 = torch.stack((qxz, qyz, qzz), dim=-1)
        return torch.stack((row0, row1, row2), dim=-2)

    arr = np.asarray(q5)
    if arr.ndim == 0 or arr.shape[-1] != 5:
        raise ValueError(f"Expected q5 with last dimension 5, got shape {arr.shape}.")
    out_dtype = _resolve_np_float_dtype(arr)
    qa = arr.astype(out_dtype, copy=False)
    qxx, qyy, qxy, qxz, qyz = qa[..., 0], qa[..., 1], qa[..., 2], qa[..., 3], qa[..., 4]
    qzz = -(qxx + qyy)
    row0 = np.stack((qxx, qxy, qxz), axis=-1)
    row1 = np.stack((qxy, qyy, qyz), axis=-1)
    row2 = np.stack((qxz, qyz, qzz), axis=-1)
    return np.stack((row0, row1, row2), axis=-2).astype(out_dtype, copy=False)


def _as_q_matrix(q5_or_mat: TensorOrArray) -> TensorOrArray:
    """Convert ``q5 [..., 5]`` or validate ``Q [..., 3, 3]`` as a symmetric matrix."""
    if isinstance(q5_or_mat, torch.Tensor):
        if q5_or_mat.ndim >= 1 and q5_or_mat.shape[-1] == 5:
            return q5_to_matrix(q5_or_mat)
        if q5_or_mat.ndim >= 2 and q5_or_mat.shape[-2:] == (3, 3):
            out_dtype = _resolve_torch_float_dtype(q5_or_mat)
            qt = q5_or_mat.to(dtype=out_dtype)
            return 0.5 * (qt + qt.transpose(-1, -2))
        raise ValueError(
            f"Expected q5 [..., 5] or Q [..., 3, 3], got shape {tuple(q5_or_mat.shape)}."
        )

    arr = np.asarray(q5_or_mat)
    if arr.ndim >= 1 and arr.shape[-1] == 5:
        return q5_to_matrix(arr)
    if arr.ndim >= 2 and arr.shape[-2:] == (3, 3):
        out_dtype = _resolve_np_float_dtype(arr)
        qa = arr.astype(out_dtype, copy=False)
        return (0.5 * (qa + np.swapaxes(qa, -1, -2))).astype(out_dtype, copy=False)
    raise ValueError(f"Expected q5 [..., 5] or Q [..., 3, 3], got shape {arr.shape}.")


def compute_order_and_director(
    q5_or_mat: TensorOrArray,
) -> Tuple[TensorOrArray, TensorOrArray]:
    """Compute scalar nematic order ``S_ecm`` in ``[0, 1]`` and unit director ``e_max``."""
    Q = _as_q_matrix(q5_or_mat)

    if isinstance(Q, torch.Tensor):
        out_dtype = Q.dtype
        evals, evecs = torch.linalg.eigh(Q)
        lam_max = evals[..., 2]
        s_ecm = torch.clamp(1.5 * lam_max, min=0.0, max=1.0).to(dtype=out_dtype)
        e_vec = evecs[..., :, 2]
        e_norm = torch.linalg.vector_norm(e_vec, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)
        e_unit = e_vec / e_norm
        fallback = torch.zeros_like(e_unit)
        fallback[..., 0] = 1.0
        deg_mask = (s_ecm <= 1e-12).unsqueeze(-1) | (e_norm <= 1e-12)
        e_max = torch.where(deg_mask, fallback, e_unit).to(dtype=out_dtype)
        return s_ecm, e_max

    out_dtype = Q.dtype
    evals, evecs = np.linalg.eigh(Q)
    lam_max = evals[..., 2]
    s_ecm = np.clip(out_dtype.type(1.5) * lam_max, out_dtype.type(0.0), out_dtype.type(1.0)).astype(
        out_dtype, copy=False
    )
    e_vec = evecs[..., :, 2]
    e_norm = np.linalg.norm(e_vec, axis=-1, keepdims=True)
    safe_norm = np.maximum(e_norm, out_dtype.type(1e-12))
    e_unit = e_vec / safe_norm
    fallback = np.zeros_like(e_unit, dtype=out_dtype)
    fallback[..., 0] = out_dtype.type(1.0)
    deg_mask = (s_ecm <= 1e-12)[..., None] | (e_norm <= 1e-12)
    e_max = np.where(deg_mask, fallback, e_unit).astype(out_dtype, copy=False)
    return s_ecm, e_max


def compute_mobility_tensor(
    q5_or_mat: TensorOrArray,
    alpha_guid: Union[float, int, TensorOrArray],
    *,
    alpha_guid_cap: float = DEFAULT_ALPHA_GUID_CAP,
) -> TensorOrArray:
    """Compute SPD contact-guidance mobility tensor ``M_guid = I_3 + alpha_guid * Q``."""
    cap_f = float(alpha_guid_cap)
    if not math.isfinite(cap_f) or cap_f < 0.0 or cap_f >= 3.0:
        raise ValueError(
            f"alpha_guid_cap must lie in [0, 3.0) for strict positive definiteness, got {alpha_guid_cap!r}."
        )
    Q = _as_q_matrix(q5_or_mat)

    if isinstance(Q, torch.Tensor):
        out_dtype = Q.dtype
        alpha_t = torch.as_tensor(alpha_guid, dtype=out_dtype, device=Q.device)
        alpha_eff = torch.clamp(alpha_t, min=0.0, max=cap_f)
        while alpha_eff.ndim < Q.ndim:
            alpha_eff = alpha_eff.unsqueeze(-1)
        eye3 = torch.eye(3, dtype=out_dtype, device=Q.device)
        return eye3 + alpha_eff * Q

    out_dtype = Q.dtype
    if isinstance(alpha_guid, torch.Tensor):
        alpha_arr = alpha_guid.detach().cpu().numpy().astype(out_dtype, copy=False)
    else:
        alpha_arr = np.asarray(alpha_guid, dtype=out_dtype)
    alpha_eff = np.clip(alpha_arr, out_dtype.type(0.0), out_dtype.type(cap_f)).astype(
        out_dtype, copy=False
    )
    while alpha_eff.ndim < Q.ndim:
        alpha_eff = alpha_eff[..., None]
    eye3 = np.eye(3, dtype=out_dtype)
    return (eye3 + alpha_eff * Q).astype(out_dtype, copy=False)


# ==============================================================================
# 2. 3D Trilinear Cloud-in-Cell (CIC) Splat / Gather & Vector Cancellation Proof
# ==============================================================================


def _trilinear_cic_weights(
    pos: np.ndarray,
    G: int,
    L: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute clamped 8-corner trilinear CIC indices and weights on [-L, L]^3."""
    if G < 2:
        raise ValueError(f"Grid resolution G must be >= 2, got {G!r}.")
    L_f = float(L)
    if not math.isfinite(L_f) or L_f <= 0.0:
        raise ValueError(f"Half-domain L must be finite and > 0, got {L!r}.")

    p = np.asarray(pos, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected positions of shape [N, 3], got {p.shape}.")

    dx = (2.0 * L_f) / float(G - 1)
    inv_dx = 1.0 / dx
    g_max = float(G - 1)
    i_max = G - 2

    gx = np.clip((p[:, 0] + L_f) * inv_dx, 0.0, g_max)
    gy = np.clip((p[:, 1] + L_f) * inv_dx, 0.0, g_max)
    gz = np.clip((p[:, 2] + L_f) * inv_dx, 0.0, g_max)

    i0 = np.clip(np.floor(gx).astype(np.int64), 0, i_max)
    j0 = np.clip(np.floor(gy).astype(np.int64), 0, i_max)
    k0 = np.clip(np.floor(gz).astype(np.int64), 0, i_max)

    fx = np.clip(gx - i0.astype(np.float64), 0.0, 1.0)
    fy = np.clip(gy - j0.astype(np.float64), 0.0, 1.0)
    fz = np.clip(gz - k0.astype(np.float64), 0.0, 1.0)

    omx = 1.0 - fx
    omy = 1.0 - fy
    omz = 1.0 - fz

    weights = np.stack(
        (
            omx * omy * omz,
            fx * omy * omz,
            omx * fy * omz,
            fx * fy * omz,
            omx * omy * fz,
            fx * omy * fz,
            omx * fy * fz,
            fx * fy * fz,
        ),
        axis=0,
    )  # [8, N]
    return i0, j0, k0, i0 + 1, j0 + 1, k0 + 1, weights, dx


def _cic_flat_indices_and_weights(
    i0: np.ndarray,
    j0: np.ndarray,
    k0: np.ndarray,
    i1: np.ndarray,
    j1: np.ndarray,
    k1: np.ndarray,
    weights: np.ndarray,
    G: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten 8-corner CIC voxel indices and weights for fast C-level bincount."""
    g2 = G * G
    idx_corners = np.concatenate(
        (
            i0 * g2 + j0 * G + k0,
            i1 * g2 + j0 * G + k0,
            i0 * g2 + j1 * G + k0,
            i1 * g2 + j1 * G + k0,
            i0 * g2 + j0 * G + k1,
            i1 * g2 + j0 * G + k1,
            i0 * g2 + j1 * G + k1,
            i1 * g2 + j1 * G + k1,
        )
    )
    w_corners = weights.reshape(-1)
    return idx_corners, w_corners


def splat_ecm_q_tensor_3d(
    fiber_pos: np.ndarray,
    fiber_dir: np.ndarray,
    fiber_rho: np.ndarray,
    G: int,
    L: float,
    eps_rho: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """3D trilinear CIC splat of ECM fiber density ``rho_ecm`` and 5-component ``q5_grid``."""
    pos_np = np.asarray(fiber_pos, dtype=np.float64)
    dir_np = np.asarray(fiber_dir, dtype=np.float64)
    rho_np = np.asarray(fiber_rho, dtype=np.float64).reshape(-1)

    if pos_np.ndim != 2 or pos_np.shape[1] != 3:
        raise ValueError(f"Expected fiber_pos of shape [M, 3], got {pos_np.shape}.")
    if dir_np.shape != pos_np.shape:
        raise ValueError(f"Expected fiber_dir of shape {pos_np.shape}, got {dir_np.shape}.")
    if rho_np.shape[0] != pos_np.shape[0]:
        raise ValueError(
            f"Expected fiber_rho length {pos_np.shape[0]}, got {rho_np.shape[0]}."
        )
    if np.any(~np.isfinite(pos_np)) or np.any(~np.isfinite(dir_np)) or np.any(~np.isfinite(rho_np)):
        raise ValueError("fiber_pos, fiber_dir, and fiber_rho must be finite.")
    if np.any(rho_np < 0.0):
        raise ValueError("fiber_rho must be non-negative.")

    G_int = int(G)
    n_vox = G_int * G_int * G_int
    if pos_np.shape[0] == 0:
        return np.zeros((G_int, G_int, G_int), dtype=np.float64), np.zeros(
            (5, G_int, G_int, G_int), dtype=np.float64
        )

    i0, j0, k0, i1, j1, k1, weights, dx = _trilinear_cic_weights(pos_np, G_int, L)
    inv_dV = 1.0 / (dx * dx * dx)

    q5_fib = np.asarray(unit_vec_to_q5(dir_np), dtype=np.float64)  # [M, 5]
    idx_flat, w_flat = _cic_flat_indices_and_weights(i0, j0, k0, i1, j1, k1, weights, G_int)
    mass_flat = w_flat * np.tile(rho_np * inv_dV, 8)

    rho_flat = np.bincount(idx_flat, weights=mass_flat, minlength=n_vox)
    rho_ecm = np.ascontiguousarray(rho_flat.reshape(G_int, G_int, G_int), dtype=np.float64)

    q5_grid = np.zeros((5, G_int, G_int, G_int), dtype=np.float64)
    occ = rho_ecm > float(eps_rho)
    if np.any(occ):
        for m in range(5):
            q_num_flat = np.bincount(
                idx_flat,
                weights=mass_flat * np.tile(q5_fib[:, m], 8),
                minlength=n_vox,
            ).reshape(G_int, G_int, G_int)
            q5_grid[m, occ] = q_num_flat[occ] / rho_ecm[occ]

    return rho_ecm, q5_grid


def gather_ecm_q_tensor_3d(
    pos: np.ndarray,
    rho_ecm: np.ndarray,
    q5_grid: np.ndarray,
    L: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3D trilinear CIC gather returning ``(rho_cell, q5_cell, S_ecm, e_max)``."""
    pos_np = np.asarray(pos, dtype=np.float64)
    rho_g = np.asarray(rho_ecm, dtype=np.float64)
    q5_g = np.asarray(q5_grid, dtype=np.float64)

    if rho_g.ndim != 3 or rho_g.shape[0] != rho_g.shape[1] or rho_g.shape[1] != rho_g.shape[2]:
        raise ValueError(f"Expected cubic rho_ecm [G, G, G], got {rho_g.shape}.")
    G = int(rho_g.shape[0])
    if q5_g.shape != (5, G, G, G):
        raise ValueError(f"Expected q5_grid of shape (5, {G}, {G}, {G}), got {q5_g.shape}.")

    if pos_np.ndim != 2 or pos_np.shape[1] != 3:
        raise ValueError(f"Expected pos of shape [N, 3], got {pos_np.shape}.")
    n_cells = int(pos_np.shape[0])
    if n_cells == 0:
        return (
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 5), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )

    i0, j0, k0, i1, j1, k1, weights, _ = _trilinear_cic_weights(pos_np, G, L)
    corners = (
        (i0, j0, k0),
        (i1, j0, k0),
        (i0, j1, k0),
        (i1, j1, k0),
        (i0, j0, k1),
        (i1, j0, k1),
        (i0, j1, k1),
        (i1, j1, k1),
    )

    rho_cell = np.zeros((n_cells,), dtype=np.float64)
    q5_cell = np.zeros((n_cells, 5), dtype=np.float64)
    for c_idx, (ci, cj, ck) in enumerate(corners):
        wc = weights[c_idx]
        rho_cell += wc * rho_g[ci, cj, ck]
        q5_cell += wc[:, None] * q5_g[:, ci, cj, ck].T

    s_ecm, e_max = compute_order_and_director(q5_cell)
    return (
        np.ascontiguousarray(rho_cell, dtype=np.float64),
        np.ascontiguousarray(q5_cell, dtype=np.float64),
        np.ascontiguousarray(s_ecm, dtype=np.float64),
        np.ascontiguousarray(e_max, dtype=np.float64),
    )


def compare_naive_vector_vs_q_tensor(
    fiber_pos: np.ndarray,
    fiber_dir: np.ndarray,
    fiber_rho: np.ndarray,
    G: int = 16,
    L: float = 1.0,
    ref_axis: Union[Tuple[float, float, float], np.ndarray] = (1.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """Compare naive vector averaging against 5-component nematic Q-tensor splatting."""
    eps_rho = 1e-8
    pos_np = np.asarray(fiber_pos, dtype=np.float64)
    dir_np = np.asarray(fiber_dir, dtype=np.float64)
    rho_np = np.asarray(fiber_rho, dtype=np.float64).reshape(-1)
    G_int = int(G)

    rho_ecm, q5_grid = splat_ecm_q_tensor_3d(
        pos_np, dir_np, rho_np, G_int, L, eps_rho=eps_rho
    )

    ref_vec = np.asarray(ref_axis, dtype=np.float64).reshape(3)
    ref_norm = float(np.linalg.norm(ref_vec))
    r_hat = ref_vec / max(ref_norm, 1e-12)

    occ = rho_ecm > eps_rho
    n_occ = int(np.sum(occ))
    if n_occ == 0:
        return {
            "naive_vector_norm_mean": 0.0,
            "naive_vector_norm_max": 0.0,
            "q_tensor_S_ecm_mean": 0.0,
            "q_tensor_S_ecm_max": 0.0,
            "director_alignment": 0.0,
            "q_tensor_trace_abs_max": 0.0,
            "occupied_voxels": 0,
        }

    # Naive vector splatting on identical CIC weights
    i0, j0, k0, i1, j1, k1, weights, dx = _trilinear_cic_weights(pos_np, G_int, L)
    inv_dV = 1.0 / (dx * dx * dx)
    dir_norms = np.maximum(np.linalg.norm(dir_np, axis=-1, keepdims=True), 1e-12)
    dir_unit = dir_np / dir_norms

    idx_flat, w_flat = _cic_flat_indices_and_weights(i0, j0, k0, i1, j1, k1, weights, G_int)
    mass_flat = w_flat * np.tile(rho_np * inv_dV, 8)
    n_vox = G_int * G_int * G_int

    vec_grid = np.zeros((3, G_int, G_int, G_int), dtype=np.float64)
    for d in range(3):
        v_num_flat = np.bincount(
            idx_flat,
            weights=mass_flat * np.tile(dir_unit[:, d], 8),
            minlength=n_vox,
        ).reshape(G_int, G_int, G_int)
        vec_grid[d, occ] = v_num_flat[occ] / rho_ecm[occ]

    v_occ = vec_grid[:, occ]  # [3, K_occ]
    v_norms = np.linalg.norm(v_occ, axis=0)

    q5_occ = np.ascontiguousarray(q5_grid[:, occ].T, dtype=np.float64)  # [K_occ, 5]
    s_occ, e_occ = compute_order_and_director(q5_occ)
    q_mats = np.asarray(q5_to_matrix(q5_occ), dtype=np.float64)
    traces = np.abs(q_mats[:, 0, 0] + q_mats[:, 1, 1] + q_mats[:, 2, 2])
    alignments = np.abs(e_occ @ r_hat)

    return {
        "naive_vector_norm_mean": float(np.mean(v_norms)),
        "naive_vector_norm_max": float(np.max(v_norms)),
        "q_tensor_S_ecm_mean": float(np.mean(s_occ)),
        "q_tensor_S_ecm_max": float(np.max(s_occ)),
        "director_alignment": float(np.mean(alignments)),
        "q_tensor_trace_abs_max": float(np.max(traces)),
        "occupied_voxels": n_occ,
    }


# ==============================================================================
# 3. ECMVascularTANCell (692 Trainable Parameters, O(1)-in-W, exp_euler)
# ==============================================================================


class ECMVascularTANCell(nn.Module):
    """Physics-locked 7-input / 7-output TAN-Cell for 3D ECM-Vascular dynamics.

    Sensory vector ``u`` (d_u=7):
      ``[c, p, rho_loc, ||grad_c||_2, rho_ecm, S_ecm, phi_ves]``
    Physics-locked phenotypic outputs (d_out=7):
      ``V_max, r_prol, r_death, chi, alpha_guid, r_mmp, r_ecm_dep``
    Exact trainable parameter count: 692 (2,768 bytes FP32 < 3.0 KB).
    """

    model_name = "ECMVascularTANCell"

    def __init__(
        self,
        cfg: Optional[Any] = None,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        init_preset: str = "ecm_vascular",
        seed: int = 42,
    ) -> None:
        super().__init__()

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
                    f"lambda_max must be finite and >= 0.10, got {resolved_lambda_max!r}."
                )
            resolved_lambda_max = lam_max_f

        if init_preset not in ("ecm_vascular", "default"):
            raise ValueError(
                f"Unsupported init_preset={init_preset!r}; expected 'ecm_vascular' or 'default'."
            )

        self.latent_integrator: str = latent_integrator
        self.lambda_max: Optional[float] = resolved_lambda_max
        self.init_preset: str = init_preset
        self.seed: int = int(seed)

        self.V_max_cap = float(getattr(cfg, "V_max_cap", DEFAULT_V_MAX_CAP)) if cfg is not None else DEFAULT_V_MAX_CAP
        self.r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
        self.r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
        self.chi_cap = float(getattr(cfg, "chi_cap", DEFAULT_CHI_CAP)) if cfg is not None else DEFAULT_CHI_CAP
        self.alpha_guid_cap = (
            float(getattr(cfg, "alpha_guid_cap", DEFAULT_ALPHA_GUID_CAP))
            if cfg is not None
            else DEFAULT_ALPHA_GUID_CAP
        )
        self.r_mmp_cap = float(getattr(cfg, "r_mmp_cap", DEFAULT_R_MMP_CAP)) if cfg is not None else DEFAULT_R_MMP_CAP
        self.r_ecm_dep_cap = (
            float(getattr(cfg, "r_ecm_dep_cap", DEFAULT_R_ECM_DEP_CAP))
            if cfg is not None
            else DEFAULT_R_ECM_DEP_CAP
        )
        self.window_size = (
            int(getattr(cfg, "window_size", getattr(cfg, "W", DEFAULT_WINDOW_SIZE)))
            if cfg is not None
            else DEFAULT_WINDOW_SIZE
        )

        self.d_u = 7
        self.d_z = 4
        self.n_heads = 2
        self.d_v = 2
        self.C_dim = 4
        self.d_out = 7

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)

            # 1. Stage 1 Rectified Surprise Gate (7 params)
            self.eps_raw = nn.Parameter(torch.full((self.d_u,), -3.5))

            # 2. P1-A 2-head Metric Band-Pass Temporal Attention (74 params)
            self.q_projs = nn.ModuleList(
                [nn.Linear(self.d_z + self.d_u, 1) for _ in range(self.n_heads)]
            )
            self.k_projs = nn.ModuleList(
                [nn.Linear(self.d_u, 1) for _ in range(self.n_heads)]
            )
            self.v_projs = nn.ModuleList(
                [nn.Linear(self.d_u, self.d_v) for _ in range(self.n_heads)]
            )
            with torch.no_grad():
                for proj in (*self.q_projs, *self.k_projs, *self.v_projs):
                    proj.weight.mul_(1.5)
            self.gamma_raw = nn.Parameter(torch.full((self.n_heads,), 2.0))

            # 3. Bias-free Surprise-Modulated Context Injection (28 params)
            self.W_s = nn.Linear(self.d_u, self.C_dim, bias=False)
            with torch.no_grad():
                self.W_s.weight.mul_(1.6)

            # 4. Dissipative Latent State ODE Update (280 + 60 + 4 + 4 = 348 params)
            s0 = nn.Linear(self.d_u + self.C_dim + self.C_dim + self.d_z, 14)  # 19 -> 14
            s1 = nn.Linear(14, self.d_z)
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

            # 5. Physics-Locked Phenotypic Readout Head (144 + 91 = 235 params)
            ro0 = nn.Linear(self.d_z + self.d_u, 12)  # 11 -> 12
            readout_out = nn.Linear(12, self.d_out)
            self.readout_mlp = nn.Sequential(
                ro0,
                nn.Tanh(),
                readout_out,
            )

            self._apply_init_preset(ro0, readout_out)

    def _apply_init_preset(self, ro0: nn.Linear, readout_out: nn.Linear) -> None:
        with torch.no_grad():
            if self.init_preset == "default":
                ro0.weight.mul_(1.4)
                readout_out.bias.copy_(
                    torch.tensor([0.7, -0.1, -0.4, 0.0, 0.0, -0.3, -0.5], dtype=readout_out.bias.dtype)
                )
                return

            # Biologically grounded deterministic preset:
            # u indices inside [z (0:4), u (4:11)]:
            # 4: c, 5: p, 6: rho_loc, 7: ||grad_c||_2, 8: rho_ecm, 9: S_ecm, 10: phi_ves
            ro0.weight.mul_(0.35)
            ro0.bias.mul_(0.20)
            readout_out.weight.mul_(0.35)

            # Channel-aligned hidden features in ro0:
            # h0: oxygenation & vascular support (+c, +phi_ves)
            ro0.weight[0, 4] += 1.40
            ro0.weight[0, 10] += 0.90
            ro0.bias[0] -= 0.45

            # h1: drug stress & mechanical crowding (+p, +rho_loc)
            ro0.weight[1, 5] += 1.20
            ro0.weight[1, 6] += 0.90
            ro0.bias[1] -= 0.30

            # h2: ECM nematic contact guidance (+S_ecm)
            ro0.weight[2, 9] += 2.20
            ro0.bias[2] -= 0.60

            # h3: ECM density (+rho_ecm)
            ro0.weight[3, 8] += 1.60
            ro0.bias[3] -= 0.50

            # h4: chemotactic gradient cue (+||grad_c||_2)
            ro0.weight[4, 7] += 1.20

            # Map hidden features to the 7 physics-locked logits:
            # [0: V_max, 1: r_prol, 2: r_death, 3: chi, 4: alpha_guid, 5: r_mmp, 6: r_ecm_dep]
            readout_out.weight[0, 0] += 1.30   # V_max increases with oxygenation/vascularization
            readout_out.weight[1, 0] += 1.40   # r_prol increases with c, phi_ves
            readout_out.weight[1, 1] -= 1.00   # r_prol suppressed by p, crowding
            readout_out.weight[2, 0] -= 1.50   # r_death decreases with c, phi_ves
            readout_out.weight[2, 1] += 1.10   # r_death increases with p, crowding
            readout_out.weight[3, 4] += 1.10   # chi responds to ||grad_c||
            readout_out.weight[4, 2] += 2.40   # alpha_guid strongly increases with S_ecm
            readout_out.weight[4, 3] += 0.40   # alpha_guid modulated by rho_ecm
            readout_out.weight[5, 3] += 1.40   # r_mmp increases with rho_ecm
            readout_out.weight[5, 0] -= 0.40   # mild hypoxic invasion MMP boost
            readout_out.weight[6, 0] += 0.80   # r_ecm_dep supported by oxygenated cells
            readout_out.weight[6, 3] -= 0.90   # r_ecm_dep negative feedback at high rho_ecm

            readout_out.bias.copy_(
                torch.tensor([0.65, -0.20, -0.60, 0.00, 0.15, -0.65, -0.80], dtype=readout_out.bias.dtype)
            )

    def _apply_physical_locks(self, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "V_max": self.V_max_cap * torch.sigmoid(logits[:, 0]),
            "r_prol": self.r_prol_cap * torch.sigmoid(logits[:, 1]),
            "r_death": self.r_death_cap * torch.sigmoid(logits[:, 2]),
            "chi": self.chi_cap * torch.tanh(logits[:, 3]),
            "alpha_guid": self.alpha_guid_cap * torch.sigmoid(logits[:, 4]),
            "r_mmp": self.r_mmp_cap * torch.sigmoid(logits[:, 5]),
            "r_ecm_dep": self.r_ecm_dep_cap * torch.sigmoid(logits[:, 6]),
        }

    def forward_step(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        H: torch.Tensor,
        dt: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance one step for batch of N cells with arbitrary window size W >= 2."""
        if u.ndim != 2 or u.shape[1] != self.d_u:
            raise ValueError(f"Expected u of shape [N, {self.d_u}], got {tuple(u.shape)}.")
        if z.ndim != 2 or z.shape != (u.shape[0], self.d_z):
            raise ValueError(f"Expected z of shape ({u.shape[0]}, {self.d_z}), got {tuple(z.shape)}.")
        if H.ndim != 3 or H.shape[0] != u.shape[0] or H.shape[1] < 1 or H.shape[2] != self.d_u:
            raise ValueError(
                f"Expected H of shape ({u.shape[0]}, W>=1, {self.d_u}), got {tuple(H.shape)}."
            )

        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)

        # 1. Stage 1 Rectified Surprise Gate
        mu = H_next.mean(dim=1)
        eps = F.softplus(self.eps_raw)
        S = F.relu(u - mu - eps)

        # 2. P1-A 2-Head Metric Band-Pass Temporal Attention over H_next (O(1) params in W)
        zu = torch.cat([z, u], dim=-1)
        gamma = F.softplus(self.gamma_raw)
        c_heads = []
        for m in range(self.n_heads):
            q_m = self.q_projs[m](zu)                  # [N, 1]
            k_m = self.k_projs[m](H_next).squeeze(-1)  # [N, W]
            v_m = self.v_projs[m](H_next)              # [N, W, 2]
            logits_m = -gamma[m] * (q_m - k_m).pow(2)
            alpha_m = torch.softmax(logits_m, dim=-1)  # [N, W]
            c_m = torch.bmm(alpha_m.unsqueeze(1), v_m).squeeze(1)  # [N, 2]
            c_heads.append(c_m)
        C = torch.cat(c_heads, dim=-1)  # [N, 4]

        # 3. Bias-free Surprise-Modulated Context Injection
        g = torch.tanh(self.W_s(S))  # [N, 4]
        A_surp = g * C               # [N, 4]

        # 4. Dissipative Latent State ODE Update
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

        # 5. Physics-Locked Phenotypic Readout Head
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
        """Delegate directly to ``forward_step``."""
        return self.forward_step(u, z, H, dt=dt)

    def compute_latent_bound_Bz(self) -> float:
        """Compute exact dissipative invariant-ball radius ``B_z = max_j (alpha_{z,j} / lambda_j)``."""
        bz = compute_latent_bound_Bz(self)
        return float(bz) if bz is not None else 0.0

    def parameter_breakdown(self) -> Dict[str, Any]:
        """Return exact per-block and total parameter accounting within the RG envelope."""
        eps_cnt = int(self.eps_raw.numel())
        attn_cnt = int(
            sum(p.numel() for p in self.q_projs.parameters())
            + sum(p.numel() for p in self.k_projs.parameters())
            + sum(p.numel() for p in self.v_projs.parameters())
            + self.gamma_raw.numel()
        )
        ws_cnt = int(sum(p.numel() for p in self.W_s.parameters()))
        ode_cnt = int(
            sum(p.numel() for p in self.state_mlp.parameters())
            + self.alpha_z_raw.numel()
            + self.lambda_raw.numel()
        )
        ro_cnt = int(sum(p.numel() for p in self.readout_mlp.parameters()))
        total = int(count_parameters(self))
        fp32_bytes = total * 4
        return {
            "total": total,
            "fp32_bytes": fp32_bytes,
            "fp32_kb": float(fp32_bytes / 1024.0),
            "eps_raw": eps_cnt,
            "temporal_attention": attn_cnt,
            "surprise_W_s": ws_cnt,
            "latent_ode": ode_cnt,
            "readout_head": ro_cnt,
        }


# ==============================================================================
# 4. Extended Phase 2 Conservation & Positivity Residual Monitor
# ==============================================================================


def _to_np64(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def _relative_or_abs_excess(max_val: float, bound: float, tol: float) -> float:
    if not (math.isfinite(max_val) and math.isfinite(bound)):
        return 0.0
    if bound <= 1e-8:
        return max(0.0, max_val - max(0.0, bound) - tol)
    return max(0.0, (max_val / bound) - 1.0 - tol)


def compute_phase2_conservation_residual(
    V_max: ArrayLike,
    r_prol: ArrayLike,
    r_death: ArrayLike,
    c_grid: ArrayLike,
    c_max_bound: float,
    *,
    p_grid: Optional[ArrayLike] = None,
    p_max_bound: Optional[float] = None,
    alpha_guid: Optional[ArrayLike] = None,
    alpha_guid_cap: float = DEFAULT_ALPHA_GUID_CAP,
    r_mmp: Optional[ArrayLike] = None,
    r_ecm_dep: Optional[ArrayLike] = None,
    rho_ecm: Optional[ArrayLike] = None,
    S_ecm: Optional[ArrayLike] = None,
    q5_or_mat: Optional[ArrayLike] = None,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Compute Phase 2 conservation, rate-sign, positivity, ECM-order, and finiteness residual."""
    tol_f = float(tol)

    v_arr = _to_np64(V_max).reshape(-1)
    rp_arr = _to_np64(r_prol).reshape(-1)
    rd_arr = _to_np64(r_death).reshape(-1)
    c_arr = _to_np64(c_grid)

    arrays_to_check = [v_arr, rp_arr, rd_arr, c_arr]

    p_arr: Optional[np.ndarray] = None
    if p_grid is not None:
        p_arr = _to_np64(p_grid)
        arrays_to_check.append(p_arr)

    ag_arr: Optional[np.ndarray] = None
    if alpha_guid is not None:
        ag_arr = _to_np64(alpha_guid).reshape(-1)
        arrays_to_check.append(ag_arr)

    mmp_arr: Optional[np.ndarray] = None
    if r_mmp is not None:
        mmp_arr = _to_np64(r_mmp).reshape(-1)
        arrays_to_check.append(mmp_arr)

    dep_arr: Optional[np.ndarray] = None
    if r_ecm_dep is not None:
        dep_arr = _to_np64(r_ecm_dep).reshape(-1)
        arrays_to_check.append(dep_arr)

    rho_arr: Optional[np.ndarray] = None
    if rho_ecm is not None:
        rho_arr = _to_np64(rho_ecm)
        arrays_to_check.append(rho_arr)

    s_arr: Optional[np.ndarray] = None
    if S_ecm is not None:
        s_arr = _to_np64(S_ecm)
        arrays_to_check.append(s_arr)

    q_raw_arr: Optional[np.ndarray] = None
    if q5_or_mat is not None:
        q_raw_arr = _to_np64(q5_or_mat)
        arrays_to_check.append(q_raw_arr)

    total_elems = sum(int(a.size) for a in arrays_to_check)
    nonfinite_count = sum(int(np.sum(~np.isfinite(a))) for a in arrays_to_check)
    nonfinite_violation = float(nonfinite_count / total_elems) if total_elems > 0 else 0.0

    c_bound_f = float(c_max_bound)
    if not math.isfinite(c_bound_f):
        nonfinite_violation = max(nonfinite_violation, 1.0)

    p_bound_f: Optional[float] = None
    if p_max_bound is not None:
        p_bound_f = float(p_max_bound)
        if not math.isfinite(p_bound_f):
            nonfinite_violation = max(nonfinite_violation, 1.0)

    ag_cap_f = float(alpha_guid_cap)
    if not math.isfinite(ag_cap_f):
        nonfinite_violation = max(nonfinite_violation, 1.0)

    v_fin = v_arr[np.isfinite(v_arr)]
    rp_fin = rp_arr[np.isfinite(rp_arr)]
    rd_fin = rd_arr[np.isfinite(rd_arr)]
    c_fin = c_arr[np.isfinite(c_arr)]

    neg_vmax_frac = float(np.mean(v_fin < 0.0)) if v_fin.size > 0 else 0.0
    neg_rate_frac = (
        (float(np.mean(rp_fin < 0.0)) if rp_fin.size > 0 else 0.0)
        + (float(np.mean(rd_fin < 0.0)) if rd_fin.size > 0 else 0.0)
    )
    if mmp_arr is not None:
        mmp_fin = mmp_arr[np.isfinite(mmp_arr)]
        if mmp_fin.size > 0:
            neg_rate_frac += float(np.mean(mmp_fin < 0.0))
    if dep_arr is not None:
        dep_fin = dep_arr[np.isfinite(dep_arr)]
        if dep_fin.size > 0:
            neg_rate_frac += float(np.mean(dep_fin < 0.0))

    if c_fin.size > 0 and math.isfinite(c_bound_f):
        nutrient_excess = _relative_or_abs_excess(float(np.max(c_fin)), c_bound_f, tol_f)
    else:
        nutrient_excess = 0.0

    p_fin = p_arr[np.isfinite(p_arr)] if p_arr is not None else np.empty((0,), dtype=np.float64)
    if p_arr is not None and p_bound_f is not None and p_fin.size > 0 and math.isfinite(p_bound_f):
        drug_excess = _relative_or_abs_excess(float(np.max(p_fin)), p_bound_f, tol_f)
    else:
        drug_excess = 0.0

    c_min_val = float(np.min(c_fin)) if c_fin.size > 0 else 0.0
    p_min_val = float(np.min(p_fin)) if p_fin.size > 0 else 0.0
    positivity_violation = float(max(0.0, -c_min_val, -p_min_val))

    if rho_arr is not None:
        rho_fin = rho_arr[np.isfinite(rho_arr)]
        ecm_neg_density_frac = float(np.mean(rho_fin < 0.0)) if rho_fin.size > 0 else 0.0
    else:
        ecm_neg_density_frac = 0.0

    if s_arr is not None:
        s_fin = s_arr[np.isfinite(s_arr)]
        if s_fin.size > 0:
            s_min = float(np.min(s_fin))
            s_max = float(np.max(s_fin))
            ecm_order_excess = float(max(0.0, -s_min, s_max - (1.0 + tol_f)))
        else:
            ecm_order_excess = 0.0
    else:
        ecm_order_excess = 0.0

    if q_raw_arr is not None:
        if q_raw_arr.ndim >= 1 and q_raw_arr.shape[-1] == 5:
            q_mat = np.asarray(q5_to_matrix(q_raw_arr), dtype=np.float64)
        elif q_raw_arr.ndim >= 2 and q_raw_arr.shape[-2:] == (3, 3):
            q_mat = q_raw_arr
        else:
            raise ValueError(
                f"Expected q5_or_mat of shape [..., 5] or [..., 3, 3], got {q_raw_arr.shape}."
            )
        traces = q_mat[..., 0, 0] + q_mat[..., 1, 1] + q_mat[..., 2, 2]
        tr_fin = traces[np.isfinite(traces)]
        if tr_fin.size > 0:
            q_trace_excess = float(max(0.0, float(np.max(np.abs(tr_fin))) - tol_f))
        else:
            q_trace_excess = 0.0
    else:
        q_trace_excess = 0.0

    if ag_arr is not None:
        ag_fin = ag_arr[np.isfinite(ag_arr)]
        if ag_fin.size > 0 and math.isfinite(ag_cap_f):
            ag_neg = max(0.0, -float(np.min(ag_fin)))
            ag_hi = _relative_or_abs_excess(float(np.max(ag_fin)), ag_cap_f, tol_f)
            alpha_guid_excess = float(max(ag_neg, ag_hi))
        else:
            alpha_guid_excess = 0.0
    else:
        alpha_guid_excess = 0.0

    r_cons = float(
        nonfinite_violation
        + neg_vmax_frac
        + neg_rate_frac
        + nutrient_excess
        + drug_excess
        + positivity_violation
        + ecm_neg_density_frac
        + ecm_order_excess
        + q_trace_excess
        + alpha_guid_excess
    )

    return {
        "R_cons": r_cons,
        "nonfinite_violation": float(nonfinite_violation),
        "neg_vmax_frac": float(neg_vmax_frac),
        "neg_rate_frac": float(neg_rate_frac),
        "nutrient_excess": float(nutrient_excess),
        "drug_excess": float(drug_excess),
        "positivity_violation": float(positivity_violation),
        "ecm_neg_density_frac": float(ecm_neg_density_frac),
        "ecm_order_excess": float(ecm_order_excess),
        "q_trace_excess": float(q_trace_excess),
        "alpha_guid_excess": float(alpha_guid_excess),
    }
