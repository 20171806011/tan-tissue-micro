"""Self-contained Numba-accelerated 3D O(N) Tissue Simulator Backend for ``studio_sdk``.

Implements:
- ``PLASTIC_RATIO_INV``: inverse plastic constant for 2D/3D quasi-random sphere sampling.
- ``pack_3d_spheroid``: confluent FCC lattice packing with random SO(3) orientation & jitter.
- ``compute_macro_observables_3d``: 3D macroscopic biomass, radius, shell densities, and
  3-layer concentric morphology diagnostics.
- ``HardDiscreteSimulator3D``: O(N) 27-bin CSR 3D Cell-List mechanics, 8-corner trilinear CIC
  gather/splat, ``h_eff = 2/sqrt(6) * r_eq`` dimensional alignment, 7-point 3D Patankar-IMEX
  Red-Black Gauss-Seidel (``(i+j+k) & 1``) PDE solver, deterministic 3D mitosis, and
  ``excise_wedge`` cylindrical sector excision, reusing ``tan_tissue.hard_rollout.hard_tan_step``.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import tan_tissue  # noqa: F401
except ImportError:
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    _SRC_DIR = _REPO_ROOT / "src"
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))

import numba

if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

from numba import njit, prange
import numpy as np

from tan_tissue.config import SimConfig
from tan_tissue.hard_rollout import GOLDEN_ANGLE_INV, M3NumpyWeights, hard_tan_step


PLASTIC_RATIO_INV = 0.7548776662466927


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    pos = x_arr >= 0.0
    out = np.empty_like(x_arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x_arr[pos], -60.0, 60.0)))
    ex = np.exp(np.clip(x_arr[~pos], -60.0, 60.0))
    out[~pos] = ex / (1.0 + ex)
    return out


# ==============================================================================
# Numba 3D Kernels: O(N) Cell-List, 27-bin Stencil, Trilinear CIC, 3D RB-GS PDE
# ==============================================================================


@njit(cache=True)
def _build_cell_list_3d_seq(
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
    """Strictly sequential O(N) 3D CSR cell-list binning (zero race conditions)."""
    n_bins = n_bins_x * n_bins_x * n_bins_x
    for b in range(n_bins):
        bin_counts[b] = 0
        bin_cursor[b] = 0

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
        b = (bx * n_bins_x + by) * n_bins_x + bz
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


@njit(inline="always")
def _forces_cell_body_3d(
    i: int,
    x: np.ndarray,
    m: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    inv_r_eq: float,
    inv_r_cut: float,
    adh_scale: float,
    inv_12: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
) -> None:
    xi = x[i, 0]
    yi = x[i, 1]
    zi = x[i, 2]
    mi = m[i]
    b = cell_bin[i]
    n_plane = n_bins_x * n_bins_x
    bx = b // n_plane
    rem = b - bx * n_plane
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
        plane_off = nbx * n_plane
        for nby in range(by_lo, by_hi + 1):
            row_off = plane_off + nby * n_bins_x
            for nbz in range(bz_lo, bz_hi + 1):
                nb = row_off + nbz
                start = bin_offsets[nb]
                end = bin_offsets[nb + 1]
                for p in range(start, end):
                    j = sorted_idx[p]
                    if j == i:
                        continue
                    dx = xi - x[j, 0]
                    dy = yi - x[j, 1]
                    dz = zi - x[j, 2]
                    r2 = dx * dx + dy * dy + dz * dz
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
                        fz += scale * dz
                        t_rho = 1.0 - r * inv_r_cut
                        rho_acc += mj * t_rho * t_rho

    F_mech[i, 0] = fx
    F_mech[i, 1] = fy
    F_mech[i, 2] = fz
    rho_loc[i] = rho_acc * inv_12


@njit(cache=True)
def _compute_forces_and_rho_loc_3d_seq(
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
    inv_12 = 1.0 / 12.0
    for i in range(n):
        _forces_cell_body_3d(
            i, x, m, n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, inv_r_eq, inv_r_cut, adh_scale, inv_12, F_mech, rho_loc,
        )


@njit(parallel=True, cache=True)
def _compute_forces_and_rho_loc_3d_par(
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
    """Thread-private parallel 27-bin (3x3x3) neighbor stencil forces and 12.0-norm crowding cue."""
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_12 = 1.0 / 12.0
    for i in prange(n):
        _forces_cell_body_3d(
            i, x, m, n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, inv_r_eq, inv_r_cut, adh_scale, inv_12, F_mech, rho_loc,
        )


@njit(cache=True)
def _compute_grid_grad_3d_seq(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
) -> None:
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


@njit(parallel=True, cache=True)
def _compute_grid_grad_3d_par(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
) -> None:
    """Centered interior + 1-sided boundary finite differences on [G, G, G]."""
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in prange(G):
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


@njit(inline="always")
def _cic_gather_3d_body(
    i: int,
    x: np.ndarray,
    L: float,
    inv_dx: float,
    g_max: float,
    i_max: int,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
) -> None:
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

    a000 = omx * omy * omz
    a100 = fx * omy * omz
    a010 = omx * fy * omz
    a110 = fx * fy * omz
    a001 = omx * omy * fz
    a101 = fx * omy * fz
    a011 = omx * fy * fz
    a111 = fx * fy * fz

    i1 = i0 + 1
    j1 = j0 + 1
    k1 = k0 + 1

    c_val = (
        a000 * c_grid[i0, j0, k0] + a100 * c_grid[i1, j0, k0]
        + a010 * c_grid[i0, j1, k0] + a110 * c_grid[i1, j1, k0]
        + a001 * c_grid[i0, j0, k1] + a101 * c_grid[i1, j0, k1]
        + a011 * c_grid[i0, j1, k1] + a111 * c_grid[i1, j1, k1]
    )
    p_val = (
        a000 * p_grid[i0, j0, k0] + a100 * p_grid[i1, j0, k0]
        + a010 * p_grid[i0, j1, k0] + a110 * p_grid[i1, j1, k0]
        + a001 * p_grid[i0, j0, k1] + a101 * p_grid[i1, j0, k1]
        + a011 * p_grid[i0, j1, k1] + a111 * p_grid[i1, j1, k1]
    )
    gc_x = (
        a000 * grad_x[i0, j0, k0] + a100 * grad_x[i1, j0, k0]
        + a010 * grad_x[i0, j1, k0] + a110 * grad_x[i1, j1, k0]
        + a001 * grad_x[i0, j0, k1] + a101 * grad_x[i1, j0, k1]
        + a011 * grad_x[i0, j1, k1] + a111 * grad_x[i1, j1, k1]
    )
    gc_y = (
        a000 * grad_y[i0, j0, k0] + a100 * grad_y[i1, j0, k0]
        + a010 * grad_y[i0, j1, k0] + a110 * grad_y[i1, j1, k0]
        + a001 * grad_y[i0, j0, k1] + a101 * grad_y[i1, j0, k1]
        + a011 * grad_y[i0, j1, k1] + a111 * grad_y[i1, j1, k1]
    )
    gc_z = (
        a000 * grad_z[i0, j0, k0] + a100 * grad_z[i1, j0, k0]
        + a010 * grad_z[i0, j1, k0] + a110 * grad_z[i1, j1, k0]
        + a001 * grad_z[i0, j0, k1] + a101 * grad_z[i1, j0, k1]
        + a011 * grad_z[i0, j1, k1] + a111 * grad_z[i1, j1, k1]
    )

    grad_c_out[i, 0] = gc_x
    grad_c_out[i, 1] = gc_y
    grad_c_out[i, 2] = gc_z
    u_out[i, 0] = c_val
    u_out[i, 1] = p_val
    u_out[i, 2] = rho_loc[i]
    u_out[i, 3] = math.sqrt(gc_x * gc_x + gc_y * gc_y + gc_z * gc_z + 1e-16)


@njit(cache=True)
def _cic_gather_stage1_3d_seq(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in range(n):
        _cic_gather_3d_body(
            i, x, L, inv_dx, g_max, i_max, c_grid, p_grid,
            grad_x, grad_y, grad_z, rho_loc, u_out, grad_c_out,
        )


@njit(parallel=True, cache=True)
def _cic_gather_stage1_3d_par(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
) -> None:
    """8-corner trilinear CIC gather assembling u = [c, p, rho_loc^(3D), ||grad_c||_2]."""
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in prange(n):
        _cic_gather_3d_body(
            i, x, L, inv_dx, g_max, i_max, c_grid, p_grid,
            grad_x, grad_y, grad_z, rho_loc, u_out, grad_c_out,
        )


@njit(cache=True)
def _cic_splat_fields_3d_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    V_max: np.ndarray,
    n: int,
    G: int,
    L: float,
    K_m: float,
    K_mp: float,
    V_pmax: float,
    uptake_scale_3d: float,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
) -> None:
    """Strictly sequential O(N) race-free 8-corner trilinear CIC splat on [G, G, G]."""
    for p in range(G):
        for q in range(G):
            for r in range(G):
                rho_m[p, q, r] = 0.0
                kappa_c[p, q, r] = 0.0
                kappa_p[p, q, r] = 0.0
                s_c_neg[p, q, r] = 0.0

    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    inv_dx3 = inv_dx * inv_dx * inv_dx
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

        a000 = omx * omy * omz * inv_dx3
        a100 = fx * omy * omz * inv_dx3
        a010 = omx * fy * omz * inv_dx3
        a110 = fx * fy * omz * inv_dx3
        a001 = omx * omy * fz * inv_dx3
        a101 = fx * omy * fz * inv_dx3
        a011 = omx * fy * fz * inv_dx3
        a111 = fx * fy * fz * inv_dx3

        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1

        mi = m[i]
        wi = w[i]
        ci = u[i, 0]
        if ci < 0.0:
            ci = 0.0
        pi = u[i, 1]
        if pi < 0.0:
            pi = 0.0

        vmax_i = V_max[i]
        v_pos = vmax_i if vmax_i > 0.0 else 0.0
        v_neg = -vmax_i if vmax_i < 0.0 else 0.0
        mm_c_denom = K_m + ci
        kc_i = uptake_scale_3d * wi * (v_pos / mm_c_denom)
        sc_neg_i = uptake_scale_3d * wi * (v_neg * ci / mm_c_denom)
        kp_i = uptake_scale_3d * wi * (V_pmax / (K_mp + pi))

        rho_m[i0, j0, k0] += a000 * mi
        rho_m[i1, j0, k0] += a100 * mi
        rho_m[i0, j1, k0] += a010 * mi
        rho_m[i1, j1, k0] += a110 * mi
        rho_m[i0, j0, k1] += a001 * mi
        rho_m[i1, j0, k1] += a101 * mi
        rho_m[i0, j1, k1] += a011 * mi
        rho_m[i1, j1, k1] += a111 * mi

        kappa_c[i0, j0, k0] += a000 * kc_i
        kappa_c[i1, j0, k0] += a100 * kc_i
        kappa_c[i0, j1, k0] += a010 * kc_i
        kappa_c[i1, j1, k0] += a110 * kc_i
        kappa_c[i0, j0, k1] += a001 * kc_i
        kappa_c[i1, j0, k1] += a101 * kc_i
        kappa_c[i0, j1, k1] += a011 * kc_i
        kappa_c[i1, j1, k1] += a111 * kc_i

        kappa_p[i0, j0, k0] += a000 * kp_i
        kappa_p[i1, j0, k0] += a100 * kp_i
        kappa_p[i0, j1, k0] += a010 * kp_i
        kappa_p[i1, j1, k0] += a110 * kp_i
        kappa_p[i0, j0, k1] += a001 * kp_i
        kappa_p[i1, j0, k1] += a101 * kp_i
        kappa_p[i0, j1, k1] += a011 * kp_i
        kappa_p[i1, j1, k1] += a111 * kp_i

        if sc_neg_i > 0.0:
            s_c_neg[i0, j0, k0] += a000 * sc_neg_i
            s_c_neg[i1, j0, k0] += a100 * sc_neg_i
            s_c_neg[i0, j1, k0] += a010 * sc_neg_i
            s_c_neg[i1, j1, k0] += a110 * sc_neg_i
            s_c_neg[i0, j0, k1] += a001 * sc_neg_i
            s_c_neg[i1, j0, k1] += a101 * sc_neg_i
            s_c_neg[i0, j1, k1] += a011 * sc_neg_i
            s_c_neg[i1, j1, k1] += a111 * sc_neg_i

    for p in range(G):
        for q in range(G):
            for r in range(G):
                if s_c_neg[p, q, r] > 20.0:
                    s_c_neg[p, q, r] = 20.0


@njit(cache=True)
def _pde_solve_all_3d_seq(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    has_s_neg: bool,
    p_zero: bool,
    c_ext: float,
    p_ext: float,
    alpha_c: float,
    alpha_p: float,
    dt_sub: float,
    lambda_p: float,
    M_pde: int,
    K_rb: int,
    G: int,
) -> None:
    """Single-launch sequential 3D 7-point Patankar-IMEX RB-GS solver (zero barrier overhead)."""
    six_ac = 6.0 * alpha_c
    six_ap = 6.0 * alpha_p

    for _sub in range(M_pde):
        for j in range(G):
            for k in range(G):
                c_grid[0, j, k] = c_ext
                c_grid[G - 1, j, k] = c_ext
        for i in range(G):
            for k in range(G):
                c_grid[i, 0, k] = c_ext
                c_grid[i, G - 1, k] = c_ext
        for i in range(G):
            for j in range(G):
                c_grid[i, j, 0] = c_ext
                c_grid[i, j, G - 1] = c_ext

        if p_zero:
            for i in range(1, G - 1):
                for j in range(1, G - 1):
                    for k in range(1, G - 1):
                        vc = c_grid[i, j, k] + dt_sub * (gamma_bath[i, j, k] * c_ext)
                        if has_s_neg:
                            vc += dt_sub * s_c_neg[i, j, k]
                        rhs_c[i, j, k] = vc

            for _sweep in range(K_rb):
                for parity in range(2):
                    for i in range(1, G - 1):
                        for j in range(1, G - 1):
                            k_start = 1 if (((i + j + 1) & 1) == parity) else 2
                            for k in range(k_start, G - 1, 2):
                                gb = gamma_bath[i, j, k]
                                nbr_c = (
                                    c_grid[i - 1, j, k]
                                    + c_grid[i + 1, j, k]
                                    + c_grid[i, j - 1, k]
                                    + c_grid[i, j + 1, k]
                                    + c_grid[i, j, k - 1]
                                    + c_grid[i, j, k + 1]
                                )
                                c_grid[i, j, k] = (rhs_c[i, j, k] + alpha_c * nbr_c) / (
                                    1.0 + dt_sub * (gb + kappa_c[i, j, k]) + six_ac
                                )
        else:
            for j in range(G):
                for k in range(G):
                    p_grid[0, j, k] = p_ext
                    p_grid[G - 1, j, k] = p_ext
            for i in range(G):
                for k in range(G):
                    p_grid[i, 0, k] = p_ext
                    p_grid[i, G - 1, k] = p_ext
            for i in range(G):
                for j in range(G):
                    p_grid[i, j, 0] = p_ext
                    p_grid[i, j, G - 1] = p_ext

            for i in range(1, G - 1):
                for j in range(1, G - 1):
                    for k in range(1, G - 1):
                        gb = gamma_bath[i, j, k]
                        vc = c_grid[i, j, k] + dt_sub * (gb * c_ext)
                        if has_s_neg:
                            vc += dt_sub * s_c_neg[i, j, k]
                        rhs_c[i, j, k] = vc
                        rhs_p[i, j, k] = p_grid[i, j, k] + dt_sub * (gb * p_ext)

            for _sweep in range(K_rb):
                for parity in range(2):
                    for i in range(1, G - 1):
                        for j in range(1, G - 1):
                            k_start = 1 if (((i + j + 1) & 1) == parity) else 2
                            for k in range(k_start, G - 1, 2):
                                gb = gamma_bath[i, j, k]
                                nbr_c = (
                                    c_grid[i - 1, j, k]
                                    + c_grid[i + 1, j, k]
                                    + c_grid[i, j - 1, k]
                                    + c_grid[i, j + 1, k]
                                    + c_grid[i, j, k - 1]
                                    + c_grid[i, j, k + 1]
                                )
                                c_grid[i, j, k] = (rhs_c[i, j, k] + alpha_c * nbr_c) / (
                                    1.0 + dt_sub * (gb + kappa_c[i, j, k]) + six_ac
                                )
                                nbr_p = (
                                    p_grid[i - 1, j, k]
                                    + p_grid[i + 1, j, k]
                                    + p_grid[i, j - 1, k]
                                    + p_grid[i, j + 1, k]
                                    + p_grid[i, j, k - 1]
                                    + p_grid[i, j, k + 1]
                                )
                                p_grid[i, j, k] = (rhs_p[i, j, k] + alpha_p * nbr_p) / (
                                    1.0 + dt_sub * (gb + kappa_p[i, j, k] + lambda_p) + six_ap
                                )


@njit(parallel=True, cache=True)
def _pde_prepare_bath_3d_par(
    rho_m: np.ndarray,
    gamma_0: float,
    rho_seal_3d: float,
    G: int,
    gamma_bath: np.ndarray,
) -> None:
    inv_seal = 1.0 / rho_seal_3d
    for i in prange(G):
        for j in range(G):
            for k in range(G):
                gamma_bath[i, j, k] = gamma_0 * math.exp(-rho_m[i, j, k] * inv_seal)


@njit(parallel=True, cache=True)
def _pde_set_dirichlet_and_rhs_3d_par(
    field: np.ndarray,
    gamma_bath: np.ndarray,
    s_neg: np.ndarray,
    has_s_neg: bool,
    ext_val: float,
    dt_sub: float,
    G: int,
    rhs: np.ndarray,
) -> None:
    for j in range(G):
        for k in range(G):
            field[0, j, k] = ext_val
            field[G - 1, j, k] = ext_val
    for i in range(G):
        for k in range(G):
            field[i, 0, k] = ext_val
            field[i, G - 1, k] = ext_val
    for i in range(G):
        for j in range(G):
            field[i, j, 0] = ext_val
            field[i, j, G - 1] = ext_val

    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            for k in range(1, G - 1):
                val = field[i, j, k] + dt_sub * (gamma_bath[i, j, k] * ext_val)
                if has_s_neg:
                    val += dt_sub * s_neg[i, j, k]
                rhs[i, j, k] = val


@njit(parallel=True, cache=True)
def _pde_rb_sweep_c_only_3d_par(
    c_grid: np.ndarray,
    rhs_c: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    alpha_c: float,
    dt_sub: float,
    G: int,
    parity: int,
) -> None:
    """Thread-safe 3D 7-point checkerboard ((i+j+k)&1 == parity) RB-GS sweep for nutrient c."""
    six_ac = 6.0 * alpha_c
    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            k_start = 1 if (((i + j + 1) & 1) == parity) else 2
            for k in range(k_start, G - 1, 2):
                gb = gamma_bath[i, j, k]
                nbr_c = (
                    c_grid[i - 1, j, k]
                    + c_grid[i + 1, j, k]
                    + c_grid[i, j - 1, k]
                    + c_grid[i, j + 1, k]
                    + c_grid[i, j, k - 1]
                    + c_grid[i, j, k + 1]
                )
                c_grid[i, j, k] = (rhs_c[i, j, k] + alpha_c * nbr_c) / (
                    1.0 + dt_sub * (gb + kappa_c[i, j, k]) + six_ac
                )


@njit(parallel=True, cache=True)
def _pde_rb_sweep_both_3d_par(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    alpha_c: float,
    alpha_p: float,
    dt_sub: float,
    lambda_p: float,
    G: int,
    parity: int,
) -> None:
    """Thread-safe 3D 7-point checkerboard ((i+j+k)&1 == parity) RB-GS sweep for both c and p."""
    six_ac = 6.0 * alpha_c
    six_ap = 6.0 * alpha_p
    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            k_start = 1 if (((i + j + 1) & 1) == parity) else 2
            for k in range(k_start, G - 1, 2):
                gb = gamma_bath[i, j, k]
                nbr_c = (
                    c_grid[i - 1, j, k]
                    + c_grid[i + 1, j, k]
                    + c_grid[i, j - 1, k]
                    + c_grid[i, j + 1, k]
                    + c_grid[i, j, k - 1]
                    + c_grid[i, j, k + 1]
                )
                c_grid[i, j, k] = (rhs_c[i, j, k] + alpha_c * nbr_c) / (
                    1.0 + dt_sub * (gb + kappa_c[i, j, k]) + six_ac
                )
                nbr_p = (
                    p_grid[i - 1, j, k]
                    + p_grid[i + 1, j, k]
                    + p_grid[i, j - 1, k]
                    + p_grid[i, j + 1, k]
                    + p_grid[i, j, k - 1]
                    + p_grid[i, j, k + 1]
                )
                p_grid[i, j, k] = (rhs_p[i, j, k] + alpha_p * nbr_p) / (
                    1.0 + dt_sub * (gb + kappa_p[i, j, k] + lambda_p) + six_ap
                )


@njit(inline="always")
def _pos_only_3d_body(
    i: int,
    x: np.ndarray,
    w: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    chi: np.ndarray,
    dt_mech: float,
    mu_mech: float,
    eps_g2: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    gx = grad_c[i, 0]
    gy = grad_c[i, 1]
    gz = grad_c[i, 2]
    inv_gn = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + eps_g2)
    chemo = w[i] * chi[i]

    nx = x[i, 0] + dt_mech * (mu_mech * F_mech[i, 0] + chemo * gx * inv_gn)
    ny = x[i, 1] + dt_mech * (mu_mech * F_mech[i, 1] + chemo * gy * inv_gn)
    nz = x[i, 2] + dt_mech * (mu_mech * F_mech[i, 2] + chemo * gz * inv_gn)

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


@njit(cache=True)
def _position_step_only_3d_seq(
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
        _pos_only_3d_body(
            i, x, w, F_mech, grad_c, chi, dt_mech, mu_mech, eps_g2, bound, x_out
        )


@njit(parallel=True, cache=True)
def _position_step_only_3d_par(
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
    for i in prange(n):
        _pos_only_3d_body(
            i, x, w, F_mech, grad_c, chi, dt_mech, mu_mech, eps_g2, bound, x_out
        )


@njit(cache=True)
def _biomass_and_debris_3d_seq(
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
    for i in range(n):
        wi = w[i]
        di = d[i]
        rp = r_prol[i]
        rd = r_death[i]
        wn = wi + dt * (rp - rd) * wi
        if wn < 0.0:
            wn = 0.0
        elif wn > 1.0:
            wn = 1.0
        w_out[i] = wn

        dn = di + dt * (eta_deb * rd * wi - lambda_clr * di)
        if dn < 0.0:
            dn = 0.0
        elif dn > 1.0:
            dn = 1.0
        d_out[i] = dn


@njit(parallel=True, cache=True)
def _biomass_and_debris_3d_par(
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
    for i in prange(n):
        wi = w[i]
        di = d[i]
        rp = r_prol[i]
        rd = r_death[i]
        wn = wi + dt * (rp - rd) * wi
        if wn < 0.0:
            wn = 0.0
        elif wn > 1.0:
            wn = 1.0
        w_out[i] = wn

        dn = di + dt * (eta_deb * rd * wi - lambda_clr * di)
        if dn < 0.0:
            dn = 0.0
        elif dn > 1.0:
            dn = 1.0
        d_out[i] = dn


# ==============================================================================
# 3D Spheroid Packing & Macroscopic 3D Observables
# ==============================================================================


def _generate_fcc_points_in_sphere(
    radius: float,
    a_fcc: float,
    shift: Tuple[float, float, float] = (0.25, 0.25, 0.25),
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate FCC lattice points centered around origin and return ``(pts, radii_sq)``."""
    r_bound = float(radius) + 1.5 * a_fcc
    m_min = int(math.floor(-r_bound / a_fcc)) - 1
    m_max = int(math.ceil(r_bound / a_fcc)) + 1
    grid_vals = np.arange(m_min, m_max + 1, dtype=np.float64) * a_fcc
    gx, gy, gz = np.meshgrid(grid_vals, grid_vals, grid_vals, indexing="ij")
    base = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5 * a_fcc, 0.5 * a_fcc],
            [0.5 * a_fcc, 0.0, 0.5 * a_fcc],
            [0.5 * a_fcc, 0.5 * a_fcc, 0.0],
        ],
        dtype=np.float64,
    )
    pts = (base[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    pts -= np.array(shift, dtype=np.float64)[None, :] * a_fcc
    r2 = np.sum(pts * pts, axis=-1)
    return pts, r2


def pack_3d_spheroid(
    n_cells: Optional[int],
    radius: float,
    r_eq: float,
    seed: int = 0,
    jitter_frac: float = 0.015,
) -> np.ndarray:
    """Pack a 3D spheroid via FCC lattice with random SO(3) orientation and jitter."""
    if n_cells is not None and n_cells <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    if n_cells == 1:
        return np.zeros((1, 3), dtype=np.float64)

    if n_cells is None:
        a_fcc = math.sqrt(2.0) * float(r_eq)
        pts, r2 = _generate_fcc_points_in_sphere(radius, a_fcc)
        sel = pts[r2 <= float(radius) ** 2]
        if sel.shape[0] == 0:
            sel = np.zeros((1, 3), dtype=np.float64)
    else:
        vol = (4.0 / 3.0) * math.pi * (float(radius) ** 3)
        rho_eff = float(n_cells) / max(vol, 1e-12)
        a_fcc = (4.0 / max(rho_eff, 1e-12)) ** (1.0 / 3.0)
        pts, r2 = _generate_fcc_points_in_sphere(float(radius) * 1.15 + a_fcc, a_fcc)
        order = np.argsort(r2)
        sel = pts[order[: int(n_cells)]].copy()

    if sel.shape[0] > 1 and radius > 0.0 and jitter_frac > 0.0:
        rng = np.random.default_rng(seed)
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0.0:
            q_mat[:, 0] *= -1.0
        sel = sel @ q_mat.T
        sel += rng.normal(0.0, jitter_frac * float(r_eq), size=sel.shape)
        sel -= np.mean(sel, axis=0, keepdims=True)
    return np.ascontiguousarray(sel, dtype=np.float64)


def compute_macro_observables_3d(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    L: float,
    n_bins: int = 16,
    r_eq: float = 0.035,
    beta_obs: float = 20.0,
    hard_mode: bool = False,
) -> Dict[str, Any]:
    """Compute 3D macroscopic spheroid observables and spherical shell densities."""
    x_np = np.asarray(x, dtype=np.float64)
    w_np = np.asarray(w, dtype=np.float64)
    d_np = np.asarray(d, dtype=np.float64)
    rp_np = np.asarray(r_prol, dtype=np.float64)
    rd_np = np.asarray(r_death, dtype=np.float64)

    r_grid = 0.90 * float(L)
    dr = r_grid / float(n_bins)
    sigma_bin = 0.5 * dr
    gauss_norm = dr / (math.sqrt(2.0 * math.pi) * sigma_bin)
    r_centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * dr
    shell_vol = 4.0 * math.pi * (r_centers ** 2) * dr

    if x_np.shape[0] == 0:
        zero_b = np.zeros((n_bins,), dtype=np.float64)
        return {
            "M_alive": 0.0,
            "M_necr": 0.0,
            "M_tot": 0.0,
            "R_eff_3d": 0.0,
            "phi_3d": 0.0,
            "eta_3d": 0.0,
            "r_mean_prol": 0.0,
            "r_mean_quiesc": 0.0,
            "r_mean_necr": 0.0,
            "three_layer_ordered": False,
            "shell_r_centers": r_centers,
            "shell_rho_prol": zero_b.copy(),
            "shell_rho_quiesc": zero_b.copy(),
            "shell_rho_necr": zero_b.copy(),
            "z_bar": 0.0,
        }

    m = np.clip(w_np + d_np, 0.0, 1.0)
    if hard_mode:
        a = (w_np > 0.15).astype(np.float64)
    else:
        a = (w_np / (w_np + 1e-4)) * _sigmoid_np(beta_obs * (w_np - 0.15))

    p = a * _sigmoid_np(beta_obs * (rp_np - rd_np - 0.08))
    q = a - p

    m_prol = p * m
    m_quiesc = q * m
    m_necr = (1.0 - a) * m

    sum_prol = float(np.sum(m_prol))
    sum_quiesc = float(np.sum(m_quiesc))
    m_alive_sum = sum_prol + sum_quiesc
    m_necr_sum = float(np.sum(m_necr))
    m_tot_sum = float(np.sum(m))

    if m_tot_sum > 1e-12:
        x_bar = np.sum(m[:, None] * x_np, axis=0) / m_tot_sum
    else:
        x_bar = np.mean(x_np, axis=0)
    r_i = np.sqrt(np.sum((x_np - x_bar[None, :]) ** 2, axis=-1) + 1e-10)

    if m_tot_sum < 1e-6:
        r_eff_3d = 0.0
        phi_3d = 0.0
        eta_3d = 0.0
    else:
        r_eff_3d = float(
            math.sqrt((5.0 / 3.0) * float(np.sum(m * (r_i ** 2))) / (m_tot_sum + 1e-8) + (0.5 * r_eq) ** 2)
        )
        phi_3d = float((max(0.0, sum_quiesc + m_necr_sum) / (m_tot_sum + 1e-8)) ** (1.0 / 3.0))
        eta_3d = float((max(0.0, m_necr_sum) / (m_tot_sum + 1e-8)) ** (1.0 / 3.0))

    r_mean_prol = float(np.sum(m_prol * r_i) / max(sum_prol, 1e-8)) if sum_prol > 1e-6 else 0.0
    r_mean_quiesc = float(np.sum(m_quiesc * r_i) / max(sum_quiesc, 1e-8)) if sum_quiesc > 1e-6 else 0.0
    r_mean_necr = float(np.sum(m_necr * r_i) / max(m_necr_sum, 1e-8)) if m_necr_sum > 1e-6 else 0.0
    three_layer_ordered = bool(
        (sum_prol > 1e-3)
        and (sum_quiesc > 1e-3)
        and (m_necr_sum > 1e-3)
        and (r_mean_prol > r_mean_quiesc > r_mean_necr)
    )

    diff = r_i[:, None] - r_centers[None, :]
    kern = np.exp(-0.5 * (diff / sigma_bin) ** 2) * gauss_norm
    rho_prol = np.sum(m_prol[:, None] * kern, axis=0) / shell_vol
    rho_quiesc = np.sum(m_quiesc[:, None] * kern, axis=0) / shell_vol
    rho_necr = np.sum(m_necr[:, None] * kern, axis=0) / shell_vol

    return {
        "M_alive": m_alive_sum,
        "M_necr": m_necr_sum,
        "M_tot": m_tot_sum,
        "R_eff_3d": r_eff_3d,
        "phi_3d": phi_3d,
        "eta_3d": eta_3d,
        "r_mean_prol": r_mean_prol,
        "r_mean_quiesc": r_mean_quiesc,
        "r_mean_necr": r_mean_necr,
        "three_layer_ordered": three_layer_ordered,
        "shell_r_centers": r_centers,
        "shell_rho_prol": rho_prol,
        "shell_rho_quiesc": rho_quiesc,
        "shell_rho_necr": rho_necr,
        "z_bar": float(x_bar[2]),
    }


# ==============================================================================
# HardDiscreteSimulator3D
# ==============================================================================


class HardDiscreteSimulator3D:
    """O(N) 3D Cell-List + Trilinear CIC + 7-Point Patankar-IMEX RB-GS Simulator."""

    def __init__(
        self,
        cfg: SimConfig | M3NumpyWeights,
        weights: SimConfig | M3NumpyWeights | None = None,
        max_cells: int | None = None,
        uptake_scale_3d: float | None = None,
        rho_seal_3d: float | None = None,
    ) -> None:
        if isinstance(cfg, M3NumpyWeights):
            resolved_weights = cfg
            resolved_cfg = weights if isinstance(weights, SimConfig) else SimConfig()
        else:
            resolved_cfg = cfg if cfg is not None else SimConfig()
            if not isinstance(weights, M3NumpyWeights):
                raise TypeError("Expected M3NumpyWeights alongside SimConfig.")
            resolved_weights = weights

        if int(resolved_cfg.G) < 2:
            raise ValueError(f"G must be >= 2 for 3D finite differences, got {resolved_cfg.G}")
        if float(resolved_cfg.L) <= 0.0 or not math.isfinite(float(resolved_cfg.L)):
            raise ValueError(f"L must be positive and finite, got {resolved_cfg.L}")
        if float(resolved_cfg.r_eq) <= 0.0 or float(resolved_cfg.r_cut) <= float(resolved_cfg.r_eq):
            raise ValueError(
                f"Expected 0 < r_eq < r_cut, got r_eq={resolved_cfg.r_eq}, r_cut={resolved_cfg.r_cut}"
            )
        if int(resolved_cfg.M_mech) < 1 or int(resolved_cfg.M_pde) < 1 or int(resolved_cfg.K_rb) < 1:
            raise ValueError("M_mech, M_pde, and K_rb must all be >= 1.")

        self.cfg = resolved_cfg
        self.weights = resolved_weights
        self.h_eff = (2.0 / math.sqrt(6.0)) * float(resolved_cfg.r_eq)
        self.uptake_scale_3d = self.h_eff if uptake_scale_3d is None else float(uptake_scale_3d)
        self.rho_seal_3d = (
            (float(resolved_cfg.rho_seal) / self.h_eff)
            if rho_seal_3d is None
            else float(rho_seal_3d)
        )

        self._auto_capacity = max_cells is None
        cap = 28000 if max_cells is None else int(max_cells)
        if cap < 1:
            raise ValueError(f"max_cells must be >= 1, got {cap}")

        self._allocate_buffers(cap)
        self.n_active = 0
        self.t = 0.0
        self.slot_overflow_count = 0
        self.last_stats: Dict[str, Any] = {
            "V_max": np.zeros((0,), dtype=np.float64),
            "r_prol": np.zeros((0,), dtype=np.float64),
            "r_death": np.zeros((0,), dtype=np.float64),
            "chi": np.zeros((0,), dtype=np.float64),
            "neg_vmax_frac": 0.0,
            "z_max_abs": 0.0,
            "slot_overflow_count": 0,
            "n_divisions": 0,
            "n_active": 0,
            "t": 0.0,
        }

    def _allocate_buffers(self, max_cells: int) -> None:
        self.max_cells = int(max_cells)
        cfg = self.cfg
        W = self.weights.window_size
        G = int(cfg.G)

        self.x = np.zeros((max_cells, 3), dtype=np.float64)
        self.z = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self.H = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self.w = np.zeros((max_cells,), dtype=np.float64)
        self.d = np.zeros((max_cells,), dtype=np.float64)
        self.c_grid = np.full((G, G, G), cfg.c_ext_norm, dtype=np.float64)
        self.p_grid = np.zeros((G, G, G), dtype=np.float64)

        self._m_buf = np.zeros((max_cells,), dtype=np.float64)
        self._F_mech_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._rho_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._u_buf = np.zeros((max_cells, cfg.d_u), dtype=np.float64)
        self._grad_c_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._V_max_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_death_buf = np.zeros((max_cells,), dtype=np.float64)
        self._chi_buf = np.zeros((max_cells,), dtype=np.float64)
        self._x_sub_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._x_post_buf = np.zeros((max_cells, 3), dtype=np.float64)
        self._w_pre_buf = np.zeros((max_cells,), dtype=np.float64)
        self._d_next_buf = np.zeros((max_cells,), dtype=np.float64)

        self._h_bin = float(cfg.r_cut)
        self._n_bins_x = max(1, int(math.ceil((2.0 * cfg.L) / self._h_bin)))
        n_bins = self._n_bins_x ** 3
        self._cell_bin = np.zeros((max_cells,), dtype=np.int32)
        self._sorted_idx = np.zeros((max_cells,), dtype=np.int32)
        self._bin_counts = np.zeros((n_bins,), dtype=np.int32)
        self._bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
        self._bin_cursor = np.zeros((n_bins,), dtype=np.int32)

        self._grad_x_grid = np.zeros((G, G, G), dtype=np.float64)
        self._grad_y_grid = np.zeros((G, G, G), dtype=np.float64)
        self._grad_z_grid = np.zeros((G, G, G), dtype=np.float64)
        self._rho_m_grid = np.zeros((G, G, G), dtype=np.float64)
        self._gamma_bath_grid = np.zeros((G, G, G), dtype=np.float64)
        self._kappa_c_grid = np.zeros((G, G, G), dtype=np.float64)
        self._kappa_p_grid = np.zeros((G, G, G), dtype=np.float64)
        self._s_c_neg_grid = np.zeros((G, G, G), dtype=np.float64)
        self._rhs_c_grid = np.zeros((G, G, G), dtype=np.float64)
        self._rhs_p_grid = np.zeros((G, G, G), dtype=np.float64)

    def _ensure_capacity(self, required: int) -> None:
        if required <= self.max_cells:
            return
        if self._auto_capacity:
            new_cap = max(required, int(1.30 * required))
            self._allocate_buffers(new_cap)
        else:
            raise ValueError(
                f"Required active cells ({required}) exceeds max_cells={self.max_cells}."
            )

    def warmup(self) -> None:
        """Compile all 3D Numba JIT kernels and micro-step kernels without altering live state."""
        cfg = self.cfg
        n_dum = 8
        G_dum = 6
        W = self.weights.window_size
        x_d = np.linspace(-0.2, 0.2, n_dum * 3, dtype=np.float64).reshape(n_dum, 3)
        m_d = np.full((n_dum,), 0.65, dtype=np.float64)
        w_d = np.full((n_dum,), 0.65, dtype=np.float64)
        z_d = np.zeros((n_dum, cfg.d_z), dtype=np.float64)
        H_d = np.zeros((n_dum, W, cfg.d_u), dtype=np.float64)
        u_d = np.zeros((n_dum, cfg.d_u), dtype=np.float64)
        grad_d = np.zeros((n_dum, 3), dtype=np.float64)
        F_d = np.zeros((n_dum, 3), dtype=np.float64)
        rho_d = np.zeros((n_dum,), dtype=np.float64)
        vmax_d = np.zeros((n_dum,), dtype=np.float64)
        rp_d = np.zeros((n_dum,), dtype=np.float64)
        rd_d = np.zeros((n_dum,), dtype=np.float64)
        chi_d = np.zeros((n_dum,), dtype=np.float64)
        x_out_d = np.zeros_like(x_d)
        w_out_d = np.zeros_like(w_d)
        d_out_d = np.zeros_like(w_d)

        nbx = 4
        nb = nbx ** 3
        cb = np.zeros((n_dum,), dtype=np.int32)
        si = np.zeros((n_dum,), dtype=np.int32)
        bc = np.zeros((nb,), dtype=np.int32)
        bo = np.zeros((nb + 1,), dtype=np.int32)
        bcur = np.zeros((nb,), dtype=np.int32)

        _build_cell_list_3d_seq(x_d, n_dum, 1.0, 1.0 / 0.5, nbx, cb, bc, bo, bcur, si)
        _compute_forces_and_rho_loc_3d_seq(
            x_d, m_d, n_dum, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )
        _compute_forces_and_rho_loc_3d_par(
            x_d, m_d, n_dum, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )

        grid_d = np.ones((G_dum, G_dum, G_dum), dtype=np.float64)
        gx_d = np.zeros_like(grid_d)
        gy_d = np.zeros_like(grid_d)
        gz_d = np.zeros_like(grid_d)
        rm_d = np.zeros_like(grid_d)
        gb_d = np.zeros_like(grid_d)
        kc_d = np.zeros_like(grid_d)
        kp_d = np.zeros_like(grid_d)
        sc_d = np.zeros_like(grid_d)
        rhs_d = np.zeros_like(grid_d)

        _compute_grid_grad_3d_seq(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d, gz_d)
        _compute_grid_grad_3d_par(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d, gz_d)
        _cic_gather_stage1_3d_seq(
            x_d, n_dum, G_dum, 1.0, grid_d, grid_d, gx_d, gy_d, gz_d, rho_d, u_d, grad_d
        )
        _cic_gather_stage1_3d_par(
            x_d, n_dum, G_dum, 1.0, grid_d, grid_d, gx_d, gy_d, gz_d, rho_d, u_d, grad_d
        )
        hard_tan_step(u_d, z_d, H_d, self.weights, float(cfg.dt))
        n_par = 2050
        hard_tan_step(
            np.zeros((n_par, cfg.d_u), dtype=np.float64),
            np.zeros((n_par, cfg.d_z), dtype=np.float64),
            np.zeros((n_par, W, cfg.d_u), dtype=np.float64),
            self.weights,
            float(cfg.dt),
        )
        _cic_splat_fields_3d_seq(
            x_d, w_d, m_d, u_d, vmax_d, n_dum, G_dum, 1.0,
            cfg.K_m, cfg.K_mp, cfg.V_pmax, self.uptake_scale_3d,
            rm_d, kc_d, kp_d, sc_d,
        )
        _pde_prepare_bath_3d_par(rm_d, cfg.gamma_0, self.rho_seal_3d, G_dum, gb_d)
        _pde_solve_all_3d_seq(
            grid_d, grid_d.copy(), gb_d, kc_d, kp_d, sc_d, rhs_d, rhs_d.copy(),
            False, True, 1.0, 0.0, 0.5, 0.5, 0.0625, cfg.lambda_p, 1, 1, G_dum,
        )
        _pde_solve_all_3d_seq(
            grid_d, grid_d.copy(), gb_d, kc_d, kp_d, sc_d, rhs_d, rhs_d.copy(),
            False, False, 1.0, 0.0, 0.5, 0.5, 0.0625, cfg.lambda_p, 1, 1, G_dum,
        )
        _pde_set_dirichlet_and_rhs_3d_par(grid_d, gb_d, sc_d, False, 1.0, 0.0625, G_dum, rhs_d)
        for parity in (0, 1):
            _pde_rb_sweep_c_only_3d_par(grid_d, rhs_d, gb_d, kc_d, 0.5, 0.0625, G_dum, parity)
            _pde_rb_sweep_both_3d_par(
                grid_d, grid_d.copy(), rhs_d, rhs_d.copy(), gb_d, kc_d, kp_d,
                0.5, 0.5, 0.0625, cfg.lambda_p, G_dum, parity,
            )
        _position_step_only_3d_seq(
            x_d, w_d, F_d, grad_d, chi_d, n_dum,
            cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, x_out_d,
        )
        _position_step_only_3d_par(
            x_d, w_d, F_d, grad_d, chi_d, n_dum,
            cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, x_out_d,
        )
        _biomass_and_debris_3d_seq(
            w_d, w_d, rp_d, rd_d, n_dum, cfg.dt, cfg.eta_deb, cfg.lambda_clr, w_out_d, d_out_d,
        )
        _biomass_and_debris_3d_par(
            w_d, w_d, rp_d, rd_d, n_dum, cfg.dt, cfg.eta_deb, cfg.lambda_clr, w_out_d, d_out_d,
        )

    def _clear_scratch_particle_buffers(self, start: int = 0, end: int | None = None) -> None:
        stop = self.max_cells if end is None else end
        if stop <= start:
            return
        self._m_buf[start:stop] = 0.0
        self._F_mech_buf[start:stop] = 0.0
        self._rho_loc_buf[start:stop] = 0.0
        self._u_buf[start:stop] = 0.0
        self._grad_c_buf[start:stop] = 0.0
        self._V_max_buf[start:stop] = 0.0
        self._r_prol_buf[start:stop] = 0.0
        self._r_death_buf[start:stop] = 0.0
        self._chi_buf[start:stop] = 0.0
        self._x_sub_buf[start:stop] = 0.0
        self._x_post_buf[start:stop] = 0.0
        self._w_pre_buf[start:stop] = 0.0
        self._d_next_buf[start:stop] = 0.0

    def init_spheroid(
        self,
        n_cells: Optional[int],
        radius: float,
        seed: int = 0,
        w0: float = 0.65,
        c_ext: float | None = None,
        p_ext: float = 0.0,
        jitter_frac: float = 0.015,
    ) -> None:
        """Initialize 3D confluent spheroid and fill H(0) with u(0)."""
        cfg = self.cfg
        pts = pack_3d_spheroid(
            n_cells=n_cells,
            radius=radius,
            r_eq=cfg.r_eq,
            seed=seed,
            jitter_frac=jitter_frac,
        )
        n = int(pts.shape[0])
        self._ensure_capacity(max(1, n))

        c0 = cfg.c_ext_norm if c_ext is None else float(c_ext)
        p0 = float(p_ext)
        if not math.isfinite(c0) or c0 < 0.0:
            raise ValueError(f"c_ext must be finite and >= 0.0, got {c0}")
        if not math.isfinite(p0) or p0 < 0.0:
            raise ValueError(f"p_ext must be finite and >= 0.0, got {p0}")

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self._clear_scratch_particle_buffers()
        self.c_grid.fill(c0)
        self.p_grid.fill(p0)
        self.n_active = n
        self.t = 0.0
        self.slot_overflow_count = 0

        G = int(cfg.G)
        if n > 0:
            bound = cfg.L - cfg.r_eq
            self.x[:n] = np.clip(pts, -bound, bound)
            self.w[:n] = float(w0)

            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_3d_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn = _compute_forces_and_rho_loc_3d_seq if n <= 1024 else _compute_forces_and_rho_loc_3d_par
            forces_fn(
                self.x, self._m_buf, n, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            grad_fn = _compute_grid_grad_3d_seq if G <= 40 else _compute_grid_grad_3d_par
            grad_fn(
                self.c_grid, G, cfg.dx, self._grad_x_grid, self._grad_y_grid, self._grad_z_grid
            )
            gather_fn = _cic_gather_stage1_3d_seq if n <= 1024 else _cic_gather_stage1_3d_par
            gather_fn(
                self.x, n, G, cfg.L, self.c_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid, self._grad_z_grid,
                self._rho_loc_buf, self._u_buf, self._grad_c_buf,
            )
            for tau in range(self.weights.window_size):
                self.H[:n, tau, :] = self._u_buf[:n]

        self.last_stats = {
            "V_max": np.zeros((n,), dtype=np.float64),
            "r_prol": np.zeros((n,), dtype=np.float64),
            "r_death": np.zeros((n,), dtype=np.float64),
            "chi": np.zeros((n,), dtype=np.float64),
            "neg_vmax_frac": 0.0,
            "z_max_abs": 0.0,
            "slot_overflow_count": 0,
            "n_divisions": 0,
            "n_active": n,
            "t": 0.0,
        }

    def excise_wedge(self, theta_min: float, theta_max: float) -> int:
        """Remove active cells in cylindrical ``(x, y)`` sector ``[theta_min, theta_max]`` around CoM and compact."""
        t_min = float(theta_min)
        t_max = float(theta_max)
        if not (math.isfinite(t_min) and math.isfinite(t_max)):
            raise ValueError(f"theta_min and theta_max must be finite, got ({theta_min!r}, {theta_max!r})")

        n = self.n_active
        if n == 0:
            return 0

        m = np.clip(self.w[:n] + self.d[:n], 0.0, 1.0)
        m_tot = float(np.sum(m))
        if m_tot > 1e-12:
            com = np.sum(m[:, None] * self.x[:n], axis=0) / m_tot
        else:
            com = np.mean(self.x[:n], axis=0)

        dx = self.x[:n, 0] - com[0]
        dy = self.x[:n, 1] - com[1]
        theta = np.arctan2(dy, dx)

        if t_min <= t_max:
            in_wedge = (theta >= t_min) & (theta <= t_max)
        else:
            in_wedge = (theta >= t_min) | (theta <= t_max)

        keep = ~in_wedge
        n_new = int(np.sum(keep))
        removed = n - n_new
        if removed == 0:
            return 0

        if n_new > 0:
            self.x[:n_new] = self.x[:n][keep]
            self.z[:n_new] = self.z[:n][keep]
            self.H[:n_new] = self.H[:n][keep]
            self.w[:n_new] = self.w[:n][keep]
            self.d[:n_new] = self.d[:n][keep]
            self._V_max_buf[:n_new] = self._V_max_buf[:n][keep]
            self._r_prol_buf[:n_new] = self._r_prol_buf[:n][keep]
            self._r_death_buf[:n_new] = self._r_death_buf[:n][keep]
            self._chi_buf[:n_new] = self._chi_buf[:n][keep]

            if len(self.last_stats.get("r_prol", [])) == n:
                for key in ("V_max", "r_prol", "r_death", "chi"):
                    self.last_stats[key] = np.ascontiguousarray(self.last_stats[key][keep], dtype=np.float64)
                self.last_stats["neg_vmax_frac"] = float(np.mean(self.last_stats["V_max"] < 0.0))
            else:
                self.last_stats["V_max"] = self._V_max_buf[:n_new].copy()
                self.last_stats["r_prol"] = self._r_prol_buf[:n_new].copy()
                self.last_stats["r_death"] = self._r_death_buf[:n_new].copy()
                self.last_stats["chi"] = self._chi_buf[:n_new].copy()
                self.last_stats["neg_vmax_frac"] = float(np.mean(self.last_stats["V_max"] < 0.0))
            self.last_stats["z_max_abs"] = float(np.max(np.abs(self.z[:n_new])))
        else:
            for key in ("V_max", "r_prol", "r_death", "chi"):
                self.last_stats[key] = np.zeros((0,), dtype=np.float64)
            self.last_stats["neg_vmax_frac"] = 0.0
            self.last_stats["z_max_abs"] = 0.0

        # Zero vacated tail cleanly across all state and scratch particle buffers
        self.x[n_new:n] = 0.0
        self.z[n_new:n] = 0.0
        self.H[n_new:n] = 0.0
        self.w[n_new:n] = 0.0
        self.d[n_new:n] = 0.0
        self._clear_scratch_particle_buffers(n_new, n)

        self.n_active = n_new
        self.last_stats["n_active"] = n_new
        return removed

    def get_active_slice(self) -> Dict[str, Any]:
        """Return views/slices of currently active 3D cell arrays and PDE grids."""
        n = self.n_active
        return {
            "x": self.x[:n],
            "z": self.z[:n],
            "H": self.H[:n],
            "w": self.w[:n],
            "d": self.d[:n],
            "c_grid": self.c_grid,
            "p_grid": self.p_grid,
            "n_active": n,
            "t": self.t,
        }

    def step(
        self,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        dt: float | None = None,
        gamma_bath_override: np.ndarray | None = None,
        uniform_v_max: float | None = None,
        freeze_cells: bool = False,
    ) -> Dict[str, Any]:
        """Execute one 5-stage 3D macro-step via O(N) Cell-List + Trilinear CIC + 3D RB-GS."""
        cfg = self.cfg
        m_mech = int(cfg.M_mech)
        dt_val = float(cfg.dt) if dt is None else float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be finite and > 0.0, got {dt_val}")
        c_ext_f = float(c_ext)
        p_ext_f = float(p_ext)
        if not math.isfinite(c_ext_f) or c_ext_f < 0.0:
            raise ValueError(f"c_ext must be finite and >= 0.0, got {c_ext_f}")
        if not math.isfinite(p_ext_f) or p_ext_f < 0.0:
            raise ValueError(f"p_ext must be finite and >= 0.0, got {p_ext_f}")

        dt_sub = dt_val / float(cfg.M_pde)
        G = int(cfg.G)
        dx_grid = (2.0 * cfg.L) / (G - 1)
        alpha_c = cfg.D_c * dt_sub / (dx_grid * dx_grid)
        alpha_p = cfg.D_p * dt_sub / (dx_grid * dx_grid)
        n = self.n_active

        if n > 0:
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_3d_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn = _compute_forces_and_rho_loc_3d_seq if n <= 1024 else _compute_forces_and_rho_loc_3d_par
            forces_fn(
                self.x, self._m_buf, n, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            grad_fn = _compute_grid_grad_3d_seq if G <= 40 else _compute_grid_grad_3d_par
            grad_fn(
                self.c_grid, G, dx_grid, self._grad_x_grid, self._grad_y_grid, self._grad_z_grid
            )
            gather_fn = _cic_gather_stage1_3d_seq if n <= 1024 else _cic_gather_stage1_3d_par
            gather_fn(
                self.x, n, G, cfg.L, self.c_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid, self._grad_z_grid,
                self._rho_loc_buf, self._u_buf, self._grad_c_buf,
            )

            if uniform_v_max is not None:
                self._V_max_buf[:n].fill(float(uniform_v_max))
                self._r_prol_buf[:n].fill(0.0)
                self._r_death_buf[:n].fill(0.0)
                self._chi_buf[:n].fill(0.0)
                z_next = self.z[:n]
                H_next = self.H[:n]
            else:
                z_next, H_next, rates = hard_tan_step(
                    self._u_buf[:n], self.z[:n], self.H[:n], self.weights, dt_val
                )
                self._V_max_buf[:n] = rates["V_max"]
                self._r_prol_buf[:n] = rates["r_prol"]
                self._r_death_buf[:n] = rates["r_death"]
                self._chi_buf[:n] = rates["chi"]

            _cic_splat_fields_3d_seq(
                self.x, self.w, self._m_buf, self._u_buf, self._V_max_buf,
                n, G, cfg.L, cfg.K_m, cfg.K_mp, cfg.V_pmax, self.uptake_scale_3d,
                self._rho_m_grid, self._kappa_c_grid, self._kappa_p_grid, self._s_c_neg_grid,
            )
        else:
            z_next = self.z[:0]
            H_next = self.H[:0]
            self._rho_m_grid.fill(0.0)
            self._kappa_c_grid.fill(0.0)
            self._kappa_p_grid.fill(0.0)
            self._s_c_neg_grid.fill(0.0)

        if gamma_bath_override is not None:
            np.copyto(self._gamma_bath_grid, gamma_bath_override)
        else:
            _pde_prepare_bath_3d_par(
                self._rho_m_grid, cfg.gamma_0, self.rho_seal_3d, G, self._gamma_bath_grid
            )

        has_s_neg = (n > 0) and (uniform_v_max is None) and (self.weights.model_kind == "M1")
        p_zero = (p_ext_f == 0.0) and not bool(np.any(self.p_grid != 0.0))

        if G <= 40:
            _pde_solve_all_3d_seq(
                self.c_grid, self.p_grid, self._gamma_bath_grid,
                self._kappa_c_grid, self._kappa_p_grid, self._s_c_neg_grid,
                self._rhs_c_grid, self._rhs_p_grid,
                has_s_neg, p_zero, c_ext_f, p_ext_f,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G,
            )
        elif p_zero:
            for _ in range(cfg.M_pde):
                _pde_set_dirichlet_and_rhs_3d_par(
                    self.c_grid, self._gamma_bath_grid, self._s_c_neg_grid, has_s_neg,
                    c_ext_f, dt_sub, G, self._rhs_c_grid,
                )
                for _sweep in range(cfg.K_rb):
                    _pde_rb_sweep_c_only_3d_par(
                        self.c_grid, self._rhs_c_grid, self._gamma_bath_grid,
                        self._kappa_c_grid, alpha_c, dt_sub, G, 0,
                    )
                    _pde_rb_sweep_c_only_3d_par(
                        self.c_grid, self._rhs_c_grid, self._gamma_bath_grid,
                        self._kappa_c_grid, alpha_c, dt_sub, G, 1,
                    )
        else:
            for _ in range(cfg.M_pde):
                _pde_set_dirichlet_and_rhs_3d_par(
                    self.c_grid, self._gamma_bath_grid, self._s_c_neg_grid, has_s_neg,
                    c_ext_f, dt_sub, G, self._rhs_c_grid,
                )
                _pde_set_dirichlet_and_rhs_3d_par(
                    self.p_grid, self._gamma_bath_grid, self._s_c_neg_grid, False,
                    p_ext_f, dt_sub, G, self._rhs_p_grid,
                )
                for _sweep in range(cfg.K_rb):
                    _pde_rb_sweep_both_3d_par(
                        self.c_grid, self.p_grid, self._rhs_c_grid, self._rhs_p_grid,
                        self._gamma_bath_grid, self._kappa_c_grid, self._kappa_p_grid,
                        alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 0,
                    )
                    _pde_rb_sweep_both_3d_par(
                        self.c_grid, self.p_grid, self._rhs_c_grid, self._rhs_p_grid,
                        self._gamma_bath_grid, self._kappa_c_grid, self._kappa_p_grid,
                        alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 1,
                    )

        n_new = n
        k_div = 0
        if n > 0:
            if not freeze_cells:
                bound = cfg.L - cfg.r_eq
                dt_mech = dt_val / float(m_mech)
                pos_only_fn = _position_step_only_3d_seq if n <= 1024 else _position_step_only_3d_par
                forces_fn = _compute_forces_and_rho_loc_3d_seq if n <= 1024 else _compute_forces_and_rho_loc_3d_par
                bio_fn = _biomass_and_debris_3d_seq if n <= 1024 else _biomass_and_debris_3d_par

                pos_only_fn(
                    self.x, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                    n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
                )
                for _sub_m in range(1, m_mech):
                    np.copyto(self._x_sub_buf[:n], self._x_post_buf[:n])
                    _build_cell_list_3d_seq(
                        self._x_sub_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                        self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
                    )
                    forces_fn(
                        self._x_sub_buf, self._m_buf, n, self._n_bins_x,
                        self._cell_bin, self._bin_offsets, self._sorted_idx,
                        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                        self._F_mech_buf, self._rho_loc_buf,
                    )
                    pos_only_fn(
                        self._x_sub_buf, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                        n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
                    )

                bio_fn(
                    self.w, self.d, self._r_prol_buf, self._r_death_buf,
                    n, dt_val, cfg.eta_deb, cfg.lambda_clr,
                    self._w_pre_buf, self._d_next_buf,
                )

                self.x[:n] = self._x_post_buf[:n]
                self.z[:n] = z_next
                self.H[:n] = H_next
                self.w[:n] = self._w_pre_buf[:n]
                self.d[:n] = self._d_next_buf[:n]

                neg_vmax_frac = float(np.mean(self._V_max_buf[:n] < 0.0))

                parent_idx = np.flatnonzero(self.w[:n] >= cfg.w_div)
                n_parents = int(parent_idx.size)
                if n_parents > 0:
                    order = np.lexsort((parent_idx, -self.w[parent_idx]))
                    sorted_parents = parent_idx[order]

                    if self._auto_capacity and (n + n_parents > self.max_cells):
                        new_cap = max(n + n_parents, int(1.30 * (n + n_parents)))
                        x_old, z_old, H_old, w_old, d_old = (
                            self.x[:n].copy(), self.z[:n].copy(), self.H[:n].copy(),
                            self.w[:n].copy(), self.d[:n].copy(),
                        )
                        vm_old = self._V_max_buf[:n].copy()
                        rp_old = self._r_prol_buf[:n].copy()
                        rd_old = self._r_death_buf[:n].copy()
                        ch_old = self._chi_buf[:n].copy()
                        gc_old = self._grad_c_buf[:n].copy()
                        c_old, p_old = self.c_grid.copy(), self.p_grid.copy()
                        self._allocate_buffers(new_cap)
                        self.x[:n], self.z[:n], self.H[:n], self.w[:n], self.d[:n] = (
                            x_old, z_old, H_old, w_old, d_old,
                        )
                        self._V_max_buf[:n] = vm_old
                        self._r_prol_buf[:n] = rp_old
                        self._r_death_buf[:n] = rd_old
                        self._chi_buf[:n] = ch_old
                        self._grad_c_buf[:n] = gc_old
                        self.c_grid[:, :, :] = c_old
                        self.p_grid[:, :, :] = p_old

                    n_vacant = self.max_cells - n
                    k_div = min(n_parents, n_vacant)
                    if n_parents > n_vacant:
                        self.slot_overflow_count += n_parents - n_vacant

                    if k_div > 0:
                        p_sel = sorted_parents[:k_div]
                        d_sel = np.arange(n, n + k_div, dtype=np.int64)

                        grad_p = self._grad_c_buf[p_sel]
                        grad_norm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
                        u_grad = grad_p / grad_norm_p

                        p_f = p_sel.astype(np.float64)
                        phi_u = 2.0 * math.pi * p_f * GOLDEN_ANGLE_INV
                        z_u = 1.0 - 2.0 * ((p_f * PLASTIC_RATIO_INV) % 1.0)
                        r_xy = np.sqrt(np.maximum(0.0, 1.0 - z_u * z_u))
                        u_golden = np.stack([r_xy * np.cos(phi_u), r_xy * np.sin(phi_u), z_u], axis=-1)
                        u_hat = np.where(grad_norm_p > 1e-6, u_grad, u_golden)

                        x_daughter = np.clip(self.x[p_sel] + 0.015 * u_hat, -bound, bound)
                        half_w = 0.5 * self.w[p_sel]

                        self.x[d_sel] = x_daughter
                        self.z[d_sel] = self.z[p_sel]
                        self.H[d_sel] = self.H[p_sel]
                        self.w[p_sel] = half_w
                        self.w[d_sel] = half_w
                        self.d[d_sel] = 0.0

                        self._V_max_buf[d_sel] = self._V_max_buf[p_sel]
                        self._r_prol_buf[d_sel] = self._r_prol_buf[p_sel]
                        self._r_death_buf[d_sel] = self._r_death_buf[p_sel]
                        self._chi_buf[d_sel] = self._chi_buf[p_sel]
                        n_new = n + k_div
            else:
                self.z[:n] = z_next
                self.H[:n] = H_next
                neg_vmax_frac = float(np.mean(self._V_max_buf[:n] < 0.0))
        else:
            neg_vmax_frac = 0.0

        self.n_active = n_new
        self.t += dt_val
        z_max_abs = float(np.max(np.abs(self.z[:n_new]))) if n_new > 0 else 0.0

        stats = {
            "V_max": self._V_max_buf[:n_new].copy(),
            "r_prol": self._r_prol_buf[:n_new].copy(),
            "r_death": self._r_death_buf[:n_new].copy(),
            "chi": self._chi_buf[:n_new].copy(),
            "neg_vmax_frac": neg_vmax_frac,
            "z_max_abs": z_max_abs,
            "slot_overflow_count": self.slot_overflow_count,
            "n_divisions": k_div,
            "n_active": n_new,
            "t": self.t,
        }
        self.last_stats = stats
        return stats
