"""Numba-accelerated O(N) 4-Field Patankar-IMEX RB-GS Tissue & PK Simulator.

Implements SPEC §3 for Phase 1b:
- Windows Numba TBB / workqueue safety matching src/tan_tissue/hard_rollout.py
- Compiled @njit micro-model step kernels (_eval_micro_model_nb) for both
  MetabolicPKTANCell (699p, exp_euler/euler) and UnconstrainedMetabolicMLP (68k)
- 4-Field Patankar-IMEX Red-Black Gauss-Seidel PDE (_solve_4field_rbgs_nb) for
  O2 (c), Glucose (g), Warburg Acid/Lactate (h -> pH_e), and Extracellular Drug (p)
- Cell-autonomous intracellular drug p_int exact exponential integrator with
  Henderson-Hasselbalch ion-trapping factor phi_trap(pH_e, drug_type)
- O(N) CSR Cell-List mechanics (M_mech=5) & mass-conserving mitosis
- MultiFieldTissueSimulator & MetabolicTissueState with snapshot/restore, radial_profile,
  warmup, and step-level conservation auditing (R_cons).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numba

# Avoid Windows libiomp5md.dll conflict when PyTorch is imported before Numba
if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

from numba import njit, prange
import numpy as np

from .metabolic_pk_model import (
    DEFAULT_BETA_PH,
    DEFAULT_H_SCALE,
    DEFAULT_K_M_GLC,
    DEFAULT_K_PAST,
    DEFAULT_PH_BATH,
    DEFAULT_PH_FLOOR,
    DEFAULT_PH_I,
    DEFAULT_PKA_WEAK_ACID,
    DEFAULT_PKA_WEAK_BASE,
    DEFAULT_PSI_BASE,
    VALID_DRUG_TYPES,
    MetabolicNumpyWeights,
    MetabolicSimConfig,
)

GOLDEN_ANGLE_INV = 0.6180339887498949
DRUG_TYPE_TO_ID = {"weak_base": 0, "neutral": 1, "weak_acid": 2}
CONS_TOL = 1e-12


def _resolve_drug_type_id_and_pka(
    drug_type: str, cfg: MetabolicSimConfig
) -> Tuple[int, float]:
    if drug_type not in DRUG_TYPE_TO_ID:
        raise ValueError(
            f"Unsupported drug_type={drug_type!r}; expected one of {VALID_DRUG_TYPES}."
        )
    if drug_type == "weak_base":
        return 0, float(cfg.pka_weak_base)
    if drug_type == "neutral":
        return 1, 7.0
    return 2, float(cfg.pka_weak_acid)


# ==============================================================================
# Numba Inline Scalar Helpers & M8 Zero-Param Locks
# ==============================================================================


@njit(inline="always")
def _sigmoid_nb(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(inline="always")
def _warburg_factor_nb(c: float, psi_base: float, K_Past: float) -> float:
    c_pos = c if c > 0.0 else 0.0
    return psi_base + (1.0 - psi_base) * (K_Past / (K_Past + c_pos))


@njit(inline="always")
def _compute_acid_flux_nb(
    c: float,
    g: float,
    V_Glc: float,
    psi_base: float,
    K_Past: float,
    K_m_g: float,
) -> float:
    psi = _warburg_factor_nb(c, psi_base, K_Past)
    g_pos = g if g > 0.0 else 0.0
    return 2.0 * psi * V_Glc * (g_pos / (K_m_g + g_pos))


@njit(inline="always")
def _acid_to_pH_nb(
    h: float,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
) -> float:
    h_pos = h if h > 0.0 else 0.0
    ph = pH_bath - beta_pH * math.log10(1.0 + h_pos / h_scale)
    if ph < pH_floor:
        return pH_floor
    if ph > pH_bath:
        return pH_bath
    return ph


@njit(inline="always")
def _pH_to_acid_cue_nb(pH_e: float, pH_bath: float) -> float:
    a = (pH_bath - pH_e) / 1.5
    if a < 0.0:
        return 0.0
    if a > 1.0:
        return 1.0
    return a


@njit(inline="always")
def _ion_trapping_factor_nb(
    pH_e: float,
    drug_type_id: int,
    pH_i: float,
    pKa: float,
) -> float:
    if drug_type_id == 1:  # neutral
        return 1.0
    if drug_type_id == 0:  # weak_base
        num = 1.0 + math.pow(10.0, pKa - pH_i)
        den = 1.0 + math.pow(10.0, pKa - pH_e)
        return num / den
    # weak_acid (id == 2)
    num = 1.0 + math.pow(10.0, pH_i - pKa)
    den = 1.0 + math.pow(10.0, pH_e - pKa)
    return num / den


# ==============================================================================
# O(N) CSR Cell-List & 3x3 Stencil Mechanics
# ==============================================================================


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
    """Strictly sequential O(N) cell-list counting, exclusive prefix sum, and scatter."""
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


@njit(inline="always")
def _forces_cell_body(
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
    inv_6: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
) -> None:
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
        _forces_cell_body(
            i, x, m, n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, inv_r_eq, inv_r_cut, adh_scale, inv_6, F_mech, rho_loc,
        )


@njit(parallel=True, cache=True)
def _compute_forces_and_rho_loc_par(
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
    for i in prange(n):
        _forces_cell_body(
            i, x, m, n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, inv_r_eq, inv_r_cut, adh_scale, inv_6, F_mech, rho_loc,
        )


# ==============================================================================
# Grid Gradient & 4-Field Bilinear CIC Gather
# ==============================================================================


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


@njit(parallel=True, cache=True)
def _compute_grid_grad_par(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in prange(G):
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


@njit(inline="always")
def _cic_gather_4field_body(
    i: int,
    x: np.ndarray,
    L: float,
    inv_dx: float,
    g_max: float,
    i_max: int,
    c_grid: np.ndarray,
    g_grid: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    rho_loc: np.ndarray,
    p_int: np.ndarray,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
    pH_e_out: np.ndarray,
) -> None:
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
    g_val = a00 * g_grid[i0, j0] + a10 * g_grid[i1, j0] + a01 * g_grid[i0, j1] + a11 * g_grid[i1, j1]
    h_val = a00 * h_grid[i0, j0] + a10 * h_grid[i1, j0] + a01 * h_grid[i0, j1] + a11 * h_grid[i1, j1]
    p_val = a00 * p_grid[i0, j0] + a10 * p_grid[i1, j0] + a01 * p_grid[i0, j1] + a11 * p_grid[i1, j1]

    gc_x = a00 * grad_x[i0, j0] + a10 * grad_x[i1, j0] + a01 * grad_x[i0, j1] + a11 * grad_x[i1, j1]
    gc_y = a00 * grad_y[i0, j0] + a10 * grad_y[i1, j0] + a01 * grad_y[i0, j1] + a11 * grad_y[i1, j1]

    pH_e = _acid_to_pH_nb(h_val, pH_bath, beta_pH, h_scale, pH_floor)
    a_val = _pH_to_acid_cue_nb(pH_e, pH_bath)

    grad_c_out[i, 0] = gc_x
    grad_c_out[i, 1] = gc_y
    pH_e_out[i] = pH_e

    u_out[i, 0] = c_val
    u_out[i, 1] = g_val
    u_out[i, 2] = a_val
    u_out[i, 3] = p_val
    u_out[i, 4] = p_int[i]
    u_out[i, 5] = rho_loc[i]


@njit(cache=True)
def _cic_gather_4field_seq(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    g_grid: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    rho_loc: np.ndarray,
    p_int: np.ndarray,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
    pH_e_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in range(n):
        _cic_gather_4field_body(
            i, x, L, inv_dx, g_max, i_max,
            c_grid, g_grid, h_grid, p_grid, grad_x, grad_y, rho_loc, p_int,
            pH_bath, beta_pH, h_scale, pH_floor,
            u_out, grad_c_out, pH_e_out,
        )


@njit(parallel=True, cache=True)
def _cic_gather_4field_par(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    g_grid: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    rho_loc: np.ndarray,
    p_int: np.ndarray,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
    pH_e_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in prange(n):
        _cic_gather_4field_body(
            i, x, L, inv_dx, g_max, i_max,
            c_grid, g_grid, h_grid, p_grid, grad_x, grad_y, rho_loc, p_int,
            pH_bath, beta_pH, h_scale, pH_floor,
            u_out, grad_c_out, pH_e_out,
        )


@njit(inline="always")
def _cic_gather_scalar_at(
    xi: float,
    yi: float,
    L: float,
    inv_dx: float,
    g_max: float,
    i_max: int,
    grid: np.ndarray,
) -> float:
    gx = (xi + L) * inv_dx
    gy = (yi + L) * inv_dx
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
    return (
        (omx * omy) * grid[i0, j0]
        + (fx * omy) * grid[i1, j0]
        + (omx * fy) * grid[i0, j1]
        + (fx * fy) * grid[i1, j1]
    )


# ==============================================================================
# Numba Micro-Model Step Kernels (_eval_micro_model_nb)
# ==============================================================================


@njit(cache=True)
def _metabolic_tan_step_seq(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    V_O2_cap: float,
    V_Glc_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    k_in_cap: float,
    k_eff_cap: float,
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
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    V_Glc_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    k_in_out: np.ndarray,
    k_eff_out: np.ndarray,
) -> None:
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 16 if W < 16 else W
    l0 = np.empty(buf_w, dtype=np.float64)
    l1 = np.empty(buf_w, dtype=np.float64)

    for i in range(n):
        u0 = u[i, 0]
        u1 = u[i, 1]
        u2 = u[i, 2]
        u3 = u[i, 3]
        u4 = u[i, 4]
        u5 = u[i, 5]
        z0 = z[i, 0]
        z1 = z[i, 1]
        z2 = z[i, 2]
        z3 = z[i, 3]

        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        sum3 = 0.0
        sum4 = 0.0
        sum5 = 0.0
        for tau in range(W):
            if tau < W - 1:
                h0 = H[i, tau + 1, 0]
                h1 = H[i, tau + 1, 1]
                h2 = H[i, tau + 1, 2]
                h3 = H[i, tau + 1, 3]
                h4 = H[i, tau + 1, 4]
                h5 = H[i, tau + 1, 5]
            else:
                h0 = u0
                h1 = u1
                h2 = u2
                h3 = u3
                h4 = u4
                h5 = u5
            H_next[i, tau, 0] = h0
            H_next[i, tau, 1] = h1
            H_next[i, tau, 2] = h2
            H_next[i, tau, 3] = h3
            H_next[i, tau, 4] = h4
            H_next[i, tau, 5] = h5
            sum0 += h0
            sum1 += h1
            sum2 += h2
            sum3 += h3
            sum4 += h4
            sum5 += h5

        S0 = u0 - sum0 * inv_w - eps[0]
        S1 = u1 - sum1 * inv_w - eps[1]
        S2 = u2 - sum2 * inv_w - eps[2]
        S3 = u3 - sum3 * inv_w - eps[3]
        S4 = u4 - sum4 * inv_w - eps[4]
        S5 = u5 - sum5 * inv_w - eps[5]
        if S0 < 0.0:
            S0 = 0.0
        if S1 < 0.0:
            S1 = 0.0
        if S2 < 0.0:
            S2 = 0.0
        if S3 < 0.0:
            S3 = 0.0
        if S4 < 0.0:
            S4 = 0.0
        if S5 < 0.0:
            S5 = 0.0

        q0 = (
            q_b0
            + q_w0[0] * z0 + q_w0[1] * z1 + q_w0[2] * z2 + q_w0[3] * z3
            + q_w0[4] * u0 + q_w0[5] * u1 + q_w0[6] * u2 + q_w0[7] * u3 + q_w0[8] * u4 + q_w0[9] * u5
        )
        q1 = (
            q_b1
            + q_w1[0] * z0 + q_w1[1] * z1 + q_w1[2] * z2 + q_w1[3] * z3
            + q_w1[4] * u0 + q_w1[5] * u1 + q_w1[6] * u2 + q_w1[7] * u3 + q_w1[8] * u4 + q_w1[9] * u5
        )

        max0 = -1e300
        max1 = -1e300
        for tau in range(W):
            h0 = H_next[i, tau, 0]
            h1 = H_next[i, tau, 1]
            h2 = H_next[i, tau, 2]
            h3 = H_next[i, tau, 3]
            h4 = H_next[i, tau, 4]
            h5 = H_next[i, tau, 5]
            k0 = (
                k_b0
                + k_w0[0] * h0 + k_w0[1] * h1 + k_w0[2] * h2
                + k_w0[3] * h3 + k_w0[4] * h4 + k_w0[5] * h5
            )
            k1 = (
                k_b1
                + k_w1[0] * h0 + k_w1[1] * h1 + k_w1[2] * h2
                + k_w1[3] * h3 + k_w1[4] * h4 + k_w1[5] * h5
            )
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
            h4 = H_next[i, tau, 4]
            h5 = H_next[i, tau, 5]
            v00 = (
                v_b0[0]
                + v_w0[0, 0] * h0 + v_w0[0, 1] * h1 + v_w0[0, 2] * h2
                + v_w0[0, 3] * h3 + v_w0[0, 4] * h4 + v_w0[0, 5] * h5
            )
            v01 = (
                v_b0[1]
                + v_w0[1, 0] * h0 + v_w0[1, 1] * h1 + v_w0[1, 2] * h2
                + v_w0[1, 3] * h3 + v_w0[1, 4] * h4 + v_w0[1, 5] * h5
            )
            v10 = (
                v_b1[0]
                + v_w1[0, 0] * h0 + v_w1[0, 1] * h1 + v_w1[0, 2] * h2
                + v_w1[0, 3] * h3 + v_w1[0, 4] * h4 + v_w1[0, 5] * h5
            )
            v11 = (
                v_b1[1]
                + v_w1[1, 0] * h0 + v_w1[1, 1] * h1 + v_w1[1, 2] * h2
                + v_w1[1, 3] * h3 + v_w1[1, 4] * h4 + v_w1[1, 5] * h5
            )
            c0 += a0 * v00
            c1 += a0 * v01
            c2 += a1 * v10
            c3 += a1 * v11

        g_0 = math.tanh(
            W_s[0, 0] * S0 + W_s[0, 1] * S1 + W_s[0, 2] * S2
            + W_s[0, 3] * S3 + W_s[0, 4] * S4 + W_s[0, 5] * S5
        )
        g_1 = math.tanh(
            W_s[1, 0] * S0 + W_s[1, 1] * S1 + W_s[1, 2] * S2
            + W_s[1, 3] * S3 + W_s[1, 4] * S4 + W_s[1, 5] * S5
        )
        g_2 = math.tanh(
            W_s[2, 0] * S0 + W_s[2, 1] * S1 + W_s[2, 2] * S2
            + W_s[2, 3] * S3 + W_s[2, 4] * S4 + W_s[2, 5] * S5
        )
        g_3 = math.tanh(
            W_s[3, 0] * S0 + W_s[3, 1] * S1 + W_s[3, 2] * S2
            + W_s[3, 3] * S3 + W_s[3, 4] * S4 + W_s[3, 5] * S5
        )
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
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2
                + state_w0[h, 3] * u3 + state_w0[h, 4] * u4 + state_w0[h, 5] * u5
                + state_w0[h, 6] * c0 + state_w0[h, 7] * c1 + state_w0[h, 8] * c2 + state_w0[h, 9] * c3
                + state_w0[h, 10] * as0 + state_w0[h, 11] * as1 + state_w0[h, 12] * as2 + state_w0[h, 13] * as3
                + state_w0[h, 14] * z0 + state_w0[h, 15] * z1 + state_w0[h, 16] * z2 + state_w0[h, 17] * z3
            )
            act = math.tanh(acc)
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
        lo6 = ro_b1[6]
        for h in range(12):
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2
                + ro_w0[h, 7] * u3 + ro_w0[h, 8] * u4 + ro_w0[h, 9] * u5
            )
            act = math.tanh(acc)
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act
            lo4 += ro_w1[4, h] * act
            lo5 += ro_w1[5, h] * act
            lo6 += ro_w1[6, h] * act

        V_O2_out[i] = V_O2_cap * _sigmoid_nb(lo0)
        V_Glc_out[i] = V_Glc_cap * _sigmoid_nb(lo1)
        r_prol_out[i] = r_prol_cap * _sigmoid_nb(lo2)
        r_death_out[i] = r_death_cap * _sigmoid_nb(lo3)
        chi_out[i] = chi_cap * math.tanh(lo4)
        k_in_out[i] = k_in_cap * _sigmoid_nb(lo5)
        k_eff_out[i] = k_eff_cap * _sigmoid_nb(lo6)


@njit(parallel=True, cache=True)
def _metabolic_tan_step_par(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    V_O2_cap: float,
    V_Glc_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    k_in_cap: float,
    k_eff_cap: float,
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
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    V_Glc_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    k_in_out: np.ndarray,
    k_eff_out: np.ndarray,
) -> None:
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 16 if W < 16 else W

    for i in prange(n):
        u0 = u[i, 0]
        u1 = u[i, 1]
        u2 = u[i, 2]
        u3 = u[i, 3]
        u4 = u[i, 4]
        u5 = u[i, 5]
        z0 = z[i, 0]
        z1 = z[i, 1]
        z2 = z[i, 2]
        z3 = z[i, 3]

        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        sum3 = 0.0
        sum4 = 0.0
        sum5 = 0.0
        for tau in range(W):
            if tau < W - 1:
                h0 = H[i, tau + 1, 0]
                h1 = H[i, tau + 1, 1]
                h2 = H[i, tau + 1, 2]
                h3 = H[i, tau + 1, 3]
                h4 = H[i, tau + 1, 4]
                h5 = H[i, tau + 1, 5]
            else:
                h0 = u0
                h1 = u1
                h2 = u2
                h3 = u3
                h4 = u4
                h5 = u5
            H_next[i, tau, 0] = h0
            H_next[i, tau, 1] = h1
            H_next[i, tau, 2] = h2
            H_next[i, tau, 3] = h3
            H_next[i, tau, 4] = h4
            H_next[i, tau, 5] = h5
            sum0 += h0
            sum1 += h1
            sum2 += h2
            sum3 += h3
            sum4 += h4
            sum5 += h5

        S0 = u0 - sum0 * inv_w - eps[0]
        S1 = u1 - sum1 * inv_w - eps[1]
        S2 = u2 - sum2 * inv_w - eps[2]
        S3 = u3 - sum3 * inv_w - eps[3]
        S4 = u4 - sum4 * inv_w - eps[4]
        S5 = u5 - sum5 * inv_w - eps[5]
        if S0 < 0.0:
            S0 = 0.0
        if S1 < 0.0:
            S1 = 0.0
        if S2 < 0.0:
            S2 = 0.0
        if S3 < 0.0:
            S3 = 0.0
        if S4 < 0.0:
            S4 = 0.0
        if S5 < 0.0:
            S5 = 0.0

        q0 = (
            q_b0
            + q_w0[0] * z0 + q_w0[1] * z1 + q_w0[2] * z2 + q_w0[3] * z3
            + q_w0[4] * u0 + q_w0[5] * u1 + q_w0[6] * u2 + q_w0[7] * u3 + q_w0[8] * u4 + q_w0[9] * u5
        )
        q1 = (
            q_b1
            + q_w1[0] * z0 + q_w1[1] * z1 + q_w1[2] * z2 + q_w1[3] * z3
            + q_w1[4] * u0 + q_w1[5] * u1 + q_w1[6] * u2 + q_w1[7] * u3 + q_w1[8] * u4 + q_w1[9] * u5
        )

        l0 = np.empty(buf_w, dtype=np.float64)
        l1 = np.empty(buf_w, dtype=np.float64)
        max0 = -1e300
        max1 = -1e300
        for tau in range(W):
            h0 = H_next[i, tau, 0]
            h1 = H_next[i, tau, 1]
            h2 = H_next[i, tau, 2]
            h3 = H_next[i, tau, 3]
            h4 = H_next[i, tau, 4]
            h5 = H_next[i, tau, 5]
            k0 = (
                k_b0
                + k_w0[0] * h0 + k_w0[1] * h1 + k_w0[2] * h2
                + k_w0[3] * h3 + k_w0[4] * h4 + k_w0[5] * h5
            )
            k1 = (
                k_b1
                + k_w1[0] * h0 + k_w1[1] * h1 + k_w1[2] * h2
                + k_w1[3] * h3 + k_w1[4] * h4 + k_w1[5] * h5
            )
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
            h4 = H_next[i, tau, 4]
            h5 = H_next[i, tau, 5]
            v00 = (
                v_b0[0]
                + v_w0[0, 0] * h0 + v_w0[0, 1] * h1 + v_w0[0, 2] * h2
                + v_w0[0, 3] * h3 + v_w0[0, 4] * h4 + v_w0[0, 5] * h5
            )
            v01 = (
                v_b0[1]
                + v_w0[1, 0] * h0 + v_w0[1, 1] * h1 + v_w0[1, 2] * h2
                + v_w0[1, 3] * h3 + v_w0[1, 4] * h4 + v_w0[1, 5] * h5
            )
            v10 = (
                v_b1[0]
                + v_w1[0, 0] * h0 + v_w1[0, 1] * h1 + v_w1[0, 2] * h2
                + v_w1[0, 3] * h3 + v_w1[0, 4] * h4 + v_w1[0, 5] * h5
            )
            v11 = (
                v_b1[1]
                + v_w1[1, 0] * h0 + v_w1[1, 1] * h1 + v_w1[1, 2] * h2
                + v_w1[1, 3] * h3 + v_w1[1, 4] * h4 + v_w1[1, 5] * h5
            )
            c0 += a0 * v00
            c1 += a0 * v01
            c2 += a1 * v10
            c3 += a1 * v11

        g_0 = math.tanh(
            W_s[0, 0] * S0 + W_s[0, 1] * S1 + W_s[0, 2] * S2
            + W_s[0, 3] * S3 + W_s[0, 4] * S4 + W_s[0, 5] * S5
        )
        g_1 = math.tanh(
            W_s[1, 0] * S0 + W_s[1, 1] * S1 + W_s[1, 2] * S2
            + W_s[1, 3] * S3 + W_s[1, 4] * S4 + W_s[1, 5] * S5
        )
        g_2 = math.tanh(
            W_s[2, 0] * S0 + W_s[2, 1] * S1 + W_s[2, 2] * S2
            + W_s[2, 3] * S3 + W_s[2, 4] * S4 + W_s[2, 5] * S5
        )
        g_3 = math.tanh(
            W_s[3, 0] * S0 + W_s[3, 1] * S1 + W_s[3, 2] * S2
            + W_s[3, 3] * S3 + W_s[3, 4] * S4 + W_s[3, 5] * S5
        )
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
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2
                + state_w0[h, 3] * u3 + state_w0[h, 4] * u4 + state_w0[h, 5] * u5
                + state_w0[h, 6] * c0 + state_w0[h, 7] * c1 + state_w0[h, 8] * c2 + state_w0[h, 9] * c3
                + state_w0[h, 10] * as0 + state_w0[h, 11] * as1 + state_w0[h, 12] * as2 + state_w0[h, 13] * as3
                + state_w0[h, 14] * z0 + state_w0[h, 15] * z1 + state_w0[h, 16] * z2 + state_w0[h, 17] * z3
            )
            act = math.tanh(acc)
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
        lo6 = ro_b1[6]
        for h in range(12):
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2
                + ro_w0[h, 7] * u3 + ro_w0[h, 8] * u4 + ro_w0[h, 9] * u5
            )
            act = math.tanh(acc)
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act
            lo4 += ro_w1[4, h] * act
            lo5 += ro_w1[5, h] * act
            lo6 += ro_w1[6, h] * act

        V_O2_out[i] = V_O2_cap * _sigmoid_nb(lo0)
        V_Glc_out[i] = V_Glc_cap * _sigmoid_nb(lo1)
        r_prol_out[i] = r_prol_cap * _sigmoid_nb(lo2)
        r_death_out[i] = r_death_cap * _sigmoid_nb(lo3)
        chi_out[i] = chi_cap * math.tanh(lo4)
        k_in_out[i] = k_in_cap * _sigmoid_nb(lo5)
        k_eff_out[i] = k_eff_cap * _sigmoid_nb(lo6)


@njit(parallel=True, cache=True)
def _unconstrained_mlp_step_par(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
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
    V_Glc_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    k_in_out: np.ndarray,
    k_eff_out: np.ndarray,
) -> None:
    """Thread-private parallel UnconstrainedMetabolicMLP (68k) forward step."""
    in_dim = 6 + W * 6 + 4
    h0_dim = w0.shape[0]
    h1_dim = w1.shape[0]
    h2_dim = w2.shape[0]

    for i in prange(n):
        for tau in range(W - 1):
            for c in range(6):
                H_next[i, tau, c] = H[i, tau + 1, c]
        for c in range(6):
            H_next[i, W - 1, c] = u[i, c]

        inp = np.empty(in_dim, dtype=np.float64)
        for c in range(6):
            inp[c] = u[i, c]
        off = 6
        for tau in range(W):
            for c in range(6):
                inp[off] = H_next[i, tau, c]
                off += 1
        for c in range(4):
            inp[off + c] = z[i, c]

        h0 = np.empty(h0_dim, dtype=np.float64)
        for r in range(h0_dim):
            acc = b0[r]
            for c in range(in_dim):
                acc += w0[r, c] * inp[c]
            h0[r] = acc * _sigmoid_nb(acc)

        h1 = np.empty(h1_dim, dtype=np.float64)
        for r in range(h1_dim):
            acc = b1[r]
            for c in range(h0_dim):
                acc += w1[r, c] * h0[c]
            h1[r] = acc * _sigmoid_nb(acc)

        h2 = np.empty(h2_dim, dtype=np.float64)
        for r in range(h2_dim):
            acc = b2[r]
            for c in range(h1_dim):
                acc += w2[r, c] * h1[c]
            h2[r] = acc * _sigmoid_nb(acc)

        raw = np.empty(11, dtype=np.float64)
        for r in range(11):
            acc = b3[r]
            for c in range(h2_dim):
                acc += w3[r, c] * h2[c]
            raw[r] = acc

        for c in range(4):
            z_next[i, c] = z[i, c] + dt * raw[c]

        V_O2_out[i] = 20.0 * math.tanh(raw[4] / 20.0)
        V_Glc_out[i] = 20.0 * math.tanh(raw[5] / 20.0)
        r_prol_out[i] = 20.0 * math.tanh(raw[6] / 20.0)
        r_death_out[i] = 20.0 * math.tanh(raw[7] / 20.0)
        chi_out[i] = 20.0 * math.tanh(raw[8] / 20.0)
        k_in_out[i] = 20.0 * math.tanh(raw[9] / 20.0)
        k_eff_out[i] = 20.0 * math.tanh(raw[10] / 20.0)


def _eval_micro_model_nb(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    dt: float,
    weights: MetabolicNumpyWeights,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_O2_out: np.ndarray,
    V_Glc_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
    k_in_out: np.ndarray,
    k_eff_out: np.ndarray,
) -> None:
    """Dispatch Numba @njit micro-model step kernel into pre-allocated buffers."""
    if n <= 0:
        return
    W = int(weights.window_size)
    if weights.model_kind == "METABOLIC_TAN":
        if weights.latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={weights.latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )
        use_exp_euler = weights.latent_integrator == "exp_euler"
        fn = _metabolic_tan_step_seq if n <= 2048 else _metabolic_tan_step_par
        fn(
            u, z, H, n, W, float(dt),
            bool(weights.use_metric_bandpass), use_exp_euler,
            float(weights.V_O2_cap), float(weights.V_Glc_cap),
            float(weights.r_prol_cap), float(weights.r_death_cap),
            float(weights.chi_cap), float(weights.k_in_cap), float(weights.k_eff_cap),
            weights.eps, weights.gamma,
            weights.q_w0, float(weights.q_b0), weights.q_w1, float(weights.q_b1),
            weights.k_w0, float(weights.k_b0), weights.k_w1, float(weights.k_b1),
            weights.v_w0, weights.v_b0, weights.v_w1, weights.v_b1,
            weights.W_s,
            weights.state_w0, weights.state_b0, weights.state_w1, weights.state_b1,
            weights.alpha_z, weights.lam,
            weights.ro_w0, weights.ro_b0, weights.ro_w1, weights.ro_b1,
            z_next, H_next,
            V_O2_out, V_Glc_out, r_prol_out, r_death_out, chi_out, k_in_out, k_eff_out,
        )
    elif weights.model_kind == "UNCONSTRAINED_MLP":
        _unconstrained_mlp_step_par(
            u, z, H, n, W, float(dt),
            weights.mlp_w0, weights.mlp_b0,
            weights.mlp_w1, weights.mlp_b1,
            weights.mlp_w2, weights.mlp_b2,
            weights.mlp_w3, weights.mlp_b3,
            z_next, H_next,
            V_O2_out, V_Glc_out, r_prol_out, r_death_out, chi_out, k_in_out, k_eff_out,
        )
    else:
        raise ValueError(f"Unsupported model_kind={weights.model_kind!r}")


def eval_micro_model_nb(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    weights: MetabolicNumpyWeights,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Standalone Numba @njit micro-step helper matching PyTorch & forward_step_numpy."""
    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    H_arr = np.ascontiguousarray(H, dtype=np.float64)
    n = int(u_arr.shape[0])
    z_next = np.empty_like(z_arr)
    H_next = np.empty_like(H_arr)
    V_O2 = np.empty((n,), dtype=np.float64)
    V_Glc = np.empty((n,), dtype=np.float64)
    r_prol = np.empty((n,), dtype=np.float64)
    r_death = np.empty((n,), dtype=np.float64)
    chi = np.empty((n,), dtype=np.float64)
    k_in = np.empty((n,), dtype=np.float64)
    k_eff = np.empty((n,), dtype=np.float64)

    _eval_micro_model_nb(
        u_arr, z_arr, H_arr, n, float(dt), weights,
        z_next, H_next, V_O2, V_Glc, r_prol, r_death, chi, k_in, k_eff,
    )
    return z_next, H_next, {
        "V_O2": V_O2,
        "V_Glc": V_Glc,
        "r_prol": r_prol,
        "r_death": r_death,
        "chi": chi,
        "k_in": k_in,
        "k_eff": k_eff,
    }


# ==============================================================================
# 4-Field Race-Free CIC Splat & Patankar-IMEX RB-GS PDE Solver
# ==============================================================================


@njit(cache=True)
def _cic_splat_4field_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    pH_e: np.ndarray,
    V_O2: np.ndarray,
    V_Glc: np.ndarray,
    k_in: np.ndarray,
    n: int,
    G: int,
    L: float,
    K_m_c: float,
    K_m_g: float,
    psi_base: float,
    K_Past: float,
    alpha_pk: float,
    drug_type_id: int,
    pH_i: float,
    pKa: float,
    skip_p_splat: bool,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_g: np.ndarray,
    s_g_minus: np.ndarray,
    S_acid: np.ndarray,
    kappa_p: np.ndarray,
    s_p_minus: np.ndarray,
    J_acid_out: np.ndarray,
    phi_trap_out: np.ndarray,
) -> None:
    """Sequential race-free O(N) CIC splat onto [G, G] for all 4 PDE fields."""
    for p in range(G):
        for q in range(G):
            rho_m[p, q] = 0.0
            kappa_c[p, q] = 0.0
            s_c_minus[p, q] = 0.0
            kappa_g[p, q] = 0.0
            s_g_minus[p, q] = 0.0
            S_acid[p, q] = 0.0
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
        wi = w[i]
        ci_pos = u[i, 0] if u[i, 0] > 0.0 else 0.0
        gi_pos = u[i, 1] if u[i, 1] > 0.0 else 0.0
        pi_pos = u[i, 3] if u[i, 3] > 0.0 else 0.0

        # O2
        vo2_i = V_O2[i]
        vo2_pos = vo2_i if vo2_i > 0.0 else 0.0
        vo2_neg = -vo2_i if vo2_i < 0.0 else 0.0
        den_c = K_m_c + ci_pos
        kc_i = wi * (vo2_pos / den_c)
        sc_neg_i = wi * (vo2_neg * ci_pos / den_c)

        # Glucose
        vglc_i = V_Glc[i]
        vglc_pos = vglc_i if vglc_i > 0.0 else 0.0
        vglc_neg = -vglc_i if vglc_i < 0.0 else 0.0
        den_g = K_m_g + gi_pos
        kg_i = wi * (vglc_pos / den_g)
        sg_neg_i = wi * (vglc_neg * gi_pos / den_g)

        # Warburg Acid / Lactate flux (zero-param stoichiometric lock)
        j_acid_i = _compute_acid_flux_nb(ci_pos, gi_pos, vglc_i, psi_base, K_Past, K_m_g)
        J_acid_out[i] = j_acid_i
        s_acid_i = wi * j_acid_i

        # Henderson-Hasselbalch ion-trapping factor & drug uptake splat
        phi_t_i = _ion_trapping_factor_nb(pH_e[i], drug_type_id, pH_i, pKa)
        phi_trap_out[i] = phi_t_i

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

        kappa_g[i0, j0] += a00 * kg_i
        kappa_g[i1, j0] += a10 * kg_i
        kappa_g[i0, j1] += a01 * kg_i
        kappa_g[i1, j1] += a11 * kg_i

        if sg_neg_i > 0.0:
            s_g_minus[i0, j0] += a00 * sg_neg_i
            s_g_minus[i1, j0] += a10 * sg_neg_i
            s_g_minus[i0, j1] += a01 * sg_neg_i
            s_g_minus[i1, j1] += a11 * sg_neg_i

        S_acid[i0, j0] += a00 * s_acid_i
        S_acid[i1, j0] += a10 * s_acid_i
        S_acid[i0, j1] += a01 * s_acid_i
        S_acid[i1, j1] += a11 * s_acid_i

        if not skip_p_splat:
            kin_i = k_in[i]
            kin_pos = kin_i if kin_i > 0.0 else 0.0
            kin_neg = -kin_i if kin_i < 0.0 else 0.0
            kp_i = wi * alpha_pk * phi_t_i * kin_pos
            sp_neg_i = wi * alpha_pk * phi_t_i * kin_neg * pi_pos

            kappa_p[i0, j0] += a00 * kp_i
            kappa_p[i1, j0] += a10 * kp_i
            kappa_p[i0, j1] += a01 * kp_i
            kappa_p[i1, j1] += a11 * kp_i

            if sp_neg_i > 0.0:
                s_p_minus[i0, j0] += a00 * sp_neg_i
                s_p_minus[i1, j0] += a10 * sp_neg_i
                s_p_minus[i0, j1] += a01 * sp_neg_i
                s_p_minus[i1, j1] += a11 * sp_neg_i

    for p in range(G):
        for q in range(G):
            if s_c_minus[p, q] > 20.0:
                s_c_minus[p, q] = 20.0
            if s_g_minus[p, q] > 20.0:
                s_g_minus[p, q] = 20.0
            if s_p_minus[p, q] > 20.0:
                s_p_minus[p, q] = 20.0


@njit(cache=True)
def _solve_4field_rbgs_nb(
    c_grid: np.ndarray,
    g_grid: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    Gamma_h: np.ndarray,
    kappa_c: np.ndarray,
    s_c_minus: np.ndarray,
    kappa_g: np.ndarray,
    s_g_minus: np.ndarray,
    S_acid: np.ndarray,
    kappa_p: np.ndarray,
    s_p_minus: np.ndarray,
    rhs_c: np.ndarray,
    rhs_g: np.ndarray,
    rhs_h: np.ndarray,
    rhs_p: np.ndarray,
    has_neg_splits: bool,
    skip_p_solve: bool,
    c_ext: float,
    g_ext: float,
    h_ext: float,
    p_ext: float,
    gamma_0: float,
    rho_seal: float,
    gamma_buf: float,
    lambda_h_clear: float,
    lambda_p: float,
    alpha_c: float,
    alpha_g: float,
    alpha_h: float,
    alpha_p: float,
    dt_sub: float,
    M_pde: int,
    K_rb: int,
    G: int,
) -> None:
    """4-Field Patankar-IMEX Red-Black Gauss-Seidel solver (sequential single-launch)."""
    inv_seal = 1.0 / rho_seal
    for i in range(G):
        for j in range(G):
            gb = gamma_0 * math.exp(-rho_m[i, j] * inv_seal)
            gamma_bath[i, j] = gb
            Gamma_h[i, j] = gamma_buf * (gb + lambda_h_clear)

    four_ac = 4.0 * alpha_c
    four_ag = 4.0 * alpha_g
    four_ah = 4.0 * alpha_h
    four_ap = 4.0 * alpha_p

    for _sub in range(M_pde):
        # Dirichlet outer boundaries
        for j in range(G):
            c_grid[0, j] = c_ext
            c_grid[G - 1, j] = c_ext
            g_grid[0, j] = g_ext
            g_grid[G - 1, j] = g_ext
            h_grid[0, j] = h_ext
            h_grid[G - 1, j] = h_ext
            if not skip_p_solve:
                p_grid[0, j] = p_ext
                p_grid[G - 1, j] = p_ext
        for i in range(G):
            c_grid[i, 0] = c_ext
            c_grid[i, G - 1] = c_ext
            g_grid[i, 0] = g_ext
            g_grid[i, G - 1] = g_ext
            h_grid[i, 0] = h_ext
            h_grid[i, G - 1] = h_ext
            if not skip_p_solve:
                p_grid[i, 0] = p_ext
                p_grid[i, G - 1] = p_ext

        # Build interior RHS
        for i in range(1, G - 1):
            for j in range(1, G - 1):
                gb = gamma_bath[i, j]
                gh = Gamma_h[i, j]
                vc = c_grid[i, j] + dt_sub * (gb * c_ext)
                vg = g_grid[i, j] + dt_sub * (gb * g_ext)
                vh = h_grid[i, j] + dt_sub * (gh * h_ext + S_acid[i, j])
                if has_neg_splits:
                    vc += dt_sub * s_c_minus[i, j]
                    vg += dt_sub * s_g_minus[i, j]
                rhs_c[i, j] = vc
                rhs_g[i, j] = vg
                rhs_h[i, j] = vh
                if not skip_p_solve:
                    vp = p_grid[i, j] + dt_sub * (gb * p_ext)
                    if has_neg_splits:
                        vp += dt_sub * s_p_minus[i, j]
                    rhs_p[i, j] = vp

        # K_rb Red-Black Gauss-Seidel sweeps
        for _sweep in range(K_rb):
            # Red parity = 0
            for i in range(1, G - 1):
                j_start = 1 + ((0 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    gb = gamma_bath[i, j]
                    gh = Gamma_h[i, j]
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)

                    nbr_g = g_grid[i - 1, j] + g_grid[i + 1, j] + g_grid[i, j - 1] + g_grid[i, j + 1]
                    g_grid[i, j] = (rhs_g[i, j] + alpha_g * nbr_g) / (1.0 + dt_sub * (gb + kappa_g[i, j]) + four_ag)

                    nbr_h = h_grid[i - 1, j] + h_grid[i + 1, j] + h_grid[i, j - 1] + h_grid[i, j + 1]
                    h_grid[i, j] = (rhs_h[i, j] + alpha_h * nbr_h) / (1.0 + dt_sub * gh + four_ah)

                    if not skip_p_solve:
                        nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                        p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (
                            1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap
                        )

            # Black parity = 1
            for i in range(1, G - 1):
                j_start = 1 + ((1 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    gb = gamma_bath[i, j]
                    gh = Gamma_h[i, j]
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)

                    nbr_g = g_grid[i - 1, j] + g_grid[i + 1, j] + g_grid[i, j - 1] + g_grid[i, j + 1]
                    g_grid[i, j] = (rhs_g[i, j] + alpha_g * nbr_g) / (1.0 + dt_sub * (gb + kappa_g[i, j]) + four_ag)

                    nbr_h = h_grid[i - 1, j] + h_grid[i + 1, j] + h_grid[i, j - 1] + h_grid[i, j + 1]
                    h_grid[i, j] = (rhs_h[i, j] + alpha_h * nbr_h) / (1.0 + dt_sub * gh + four_ah)

                    if not skip_p_solve:
                        nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                        p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (
                            1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap
                        )


# ==============================================================================
# Cell-Autonomous Intracellular Drug p_int Update & Mechanics / Biomass
# ==============================================================================


@njit(inline="always")
def _update_p_int_body(
    i: int,
    x: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    p_int: np.ndarray,
    k_in: np.ndarray,
    k_eff: np.ndarray,
    k_met: float,
    dt: float,
    G: int,
    L: float,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
    drug_type_id: int,
    pH_i: float,
    pKa: float,
    skip_p_solve: bool,
    p_int_out: np.ndarray,
    p_loc_out: np.ndarray,
    pH_e_post_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2

    xi = x[i, 0]
    yi = x[i, 1]
    h_post = _cic_gather_scalar_at(xi, yi, L, inv_dx, g_max, i_max, h_grid)
    pH_e_post = _acid_to_pH_nb(h_post, pH_bath, beta_pH, h_scale, pH_floor)
    pH_e_post_out[i] = pH_e_post

    if skip_p_solve:
        p_loc = 0.0
    else:
        p_loc = _cic_gather_scalar_at(xi, yi, L, inv_dx, g_max, i_max, p_grid)
    p_loc_out[i] = p_loc

    phi_trap = _ion_trapping_factor_nb(pH_e_post, drug_type_id, pH_i, pKa)
    r_loss = k_eff[i] + k_met
    x_step = r_loss * dt
    if x_step < -20.0:
        x_step = -20.0

    if math.fabs(x_step) <= 1e-6:
        phi1_dt = dt * (1.0 - 0.5 * x_step + (x_step * x_step) / 6.0)
    else:
        phi1_dt = -math.expm1(-x_step) / r_loss

    p_next = math.exp(-x_step) * p_int[i] + phi1_dt * phi_trap * k_in[i] * p_loc
    if p_next < -1e6:
        p_next = -1e6
    elif p_next > 1e6:
        p_next = 1e6
    p_int_out[i] = p_next


@njit(cache=True)
def _update_p_int_seq(
    x: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    p_int: np.ndarray,
    k_in: np.ndarray,
    k_eff: np.ndarray,
    n: int,
    k_met: float,
    dt: float,
    G: int,
    L: float,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
    drug_type_id: int,
    pH_i: float,
    pKa: float,
    skip_p_solve: bool,
    p_int_out: np.ndarray,
    p_loc_out: np.ndarray,
    pH_e_post_out: np.ndarray,
) -> None:
    for i in range(n):
        _update_p_int_body(
            i, x, h_grid, p_grid, p_int, k_in, k_eff, k_met, dt, G, L,
            pH_bath, beta_pH, h_scale, pH_floor, drug_type_id, pH_i, pKa,
            skip_p_solve, p_int_out, p_loc_out, pH_e_post_out,
        )


@njit(parallel=True, cache=True)
def _update_p_int_par(
    x: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    p_int: np.ndarray,
    k_in: np.ndarray,
    k_eff: np.ndarray,
    n: int,
    k_met: float,
    dt: float,
    G: int,
    L: float,
    pH_bath: float,
    beta_pH: float,
    h_scale: float,
    pH_floor: float,
    drug_type_id: int,
    pH_i: float,
    pKa: float,
    skip_p_solve: bool,
    p_int_out: np.ndarray,
    p_loc_out: np.ndarray,
    pH_e_post_out: np.ndarray,
) -> None:
    for i in prange(n):
        _update_p_int_body(
            i, x, h_grid, p_grid, p_int, k_in, k_eff, k_met, dt, G, L,
            pH_bath, beta_pH, h_scale, pH_floor, drug_type_id, pH_i, pKa,
            skip_p_solve, p_int_out, p_loc_out, pH_e_post_out,
        )


@njit(inline="always")
def _pos_only_cell_body(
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
    gc_x = grad_c[i, 0]
    gc_y = grad_c[i, 1]
    inv_gn = 1.0 / math.sqrt(gc_x * gc_x + gc_y * gc_y + eps_g2)
    chemo = w[i] * chi[i]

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
def _position_step_only_seq(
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
        _pos_only_cell_body(
            i, x, w, F_mech, grad_c, chi, dt_mech, mu_mech, eps_g2, bound, x_out
        )


@njit(parallel=True, cache=True)
def _position_step_only_par(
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
        _pos_only_cell_body(
            i, x, w, F_mech, grad_c, chi, dt_mech, mu_mech, eps_g2, bound, x_out
        )


@njit(inline="always")
def _bio_only_cell_body(
    i: int,
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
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


@njit(cache=True)
def _biomass_and_debris_only_seq(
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
        _bio_only_cell_body(
            i, w, d, r_prol, r_death, dt, eta_deb, lambda_clr, w_out, d_out
        )


@njit(parallel=True, cache=True)
def _biomass_and_debris_only_par(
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
        _bio_only_cell_body(
            i, w, d, r_prol, r_death, dt, eta_deb, lambda_clr, w_out, d_out
        )


# ==============================================================================
# State Snapshot & 4-Field Tissue Simulator
# ==============================================================================


@dataclass
class MetabolicTissueState:
    """Deep bit-exact snapshot of MultiFieldTissueSimulator state."""

    x: np.ndarray
    z: np.ndarray
    H: np.ndarray
    w: np.ndarray
    d: np.ndarray
    p_int: np.ndarray
    c_grid: np.ndarray
    g_grid: np.ndarray
    h_grid: np.ndarray
    p_grid: np.ndarray
    n_active: int
    t: float
    slot_overflow_count: int


def _grid_acid_to_pH(grid_h: np.ndarray, cfg: MetabolicSimConfig) -> np.ndarray:
    h_pos = np.maximum(grid_h, 0.0)
    ph = float(cfg.pH_bath) - float(cfg.beta_pH) * np.log10(
        1.0 + h_pos / float(cfg.h_scale)
    )
    return np.clip(ph, float(cfg.pH_floor), float(cfg.pH_bath))


class MultiFieldTissueSimulator:
    """O(N) 4-Field Patankar-IMEX RB-GS + Cell-Autonomous PK Tissue Simulator."""

    def __init__(
        self,
        cfg_or_weights: Optional[Union[MetabolicSimConfig, MetabolicNumpyWeights]] = None,
        weights_or_cfg: Optional[Union[MetabolicSimConfig, MetabolicNumpyWeights]] = None,
        max_cells: Optional[int] = None,
    ) -> None:
        if isinstance(cfg_or_weights, MetabolicNumpyWeights):
            weights = cfg_or_weights
            cfg = (
                weights_or_cfg
                if isinstance(weights_or_cfg, MetabolicSimConfig)
                else MetabolicSimConfig()
            )
        else:
            cfg = (
                cfg_or_weights
                if isinstance(cfg_or_weights, MetabolicSimConfig)
                else MetabolicSimConfig()
            )
            weights = (
                weights_or_cfg
                if isinstance(weights_or_cfg, MetabolicNumpyWeights)
                else None
            )

        self.cfg = cfg
        self.weights = weights
        self._auto_capacity = max_cells is None
        cap = 20000 if max_cells is None else int(max_cells)
        if cap < 1:
            raise ValueError(f"max_cells must be >= 1, got {cap}")

        self._window_size = (
            int(weights.window_size) if weights is not None else int(cfg.window_size)
        )
        self._allocate_buffers(cap)
        self.n_active = 0
        self.t = 0.0
        self.slot_overflow_count = 0
        self.last_stats: Dict[str, Any] = {}

    def _allocate_buffers(self, max_cells: int) -> None:
        self.max_cells = int(max_cells)
        cfg = self.cfg
        W = self._window_size
        G = int(cfg.G)

        # Persistent dense arrays
        self.x = np.zeros((max_cells, 2), dtype=np.float64)
        self.z = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self.H = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self.w = np.zeros((max_cells,), dtype=np.float64)
        self.d = np.zeros((max_cells,), dtype=np.float64)
        self.p_int = np.zeros((max_cells,), dtype=np.float64)

        self.c_grid = np.full((G, G), float(cfg.c_ext), dtype=np.float64)
        self.g_grid = np.full((G, G), float(cfg.g_ext), dtype=np.float64)
        self.h_grid = np.full((G, G), float(cfg.h_ext), dtype=np.float64)
        self.p_grid = np.full((G, G), float(cfg.p_ext), dtype=np.float64)

        # Per-step particle scratch buffers
        self._m_buf = np.zeros((max_cells,), dtype=np.float64)
        self._F_mech_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._rho_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._u_buf = np.zeros((max_cells, cfg.d_u), dtype=np.float64)
        self._grad_c_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._pH_e_buf = np.full((max_cells,), float(cfg.pH_bath), dtype=np.float64)
        self._pH_e_post_buf = np.full((max_cells,), float(cfg.pH_bath), dtype=np.float64)
        self._p_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._phi_trap_buf = np.ones((max_cells,), dtype=np.float64)
        self._z_next_buf = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self._H_next_buf = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)

        self._V_O2_buf = np.zeros((max_cells,), dtype=np.float64)
        self._V_Glc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_death_buf = np.zeros((max_cells,), dtype=np.float64)
        self._chi_buf = np.zeros((max_cells,), dtype=np.float64)
        self._k_in_buf = np.zeros((max_cells,), dtype=np.float64)
        self._k_eff_buf = np.zeros((max_cells,), dtype=np.float64)
        self._J_acid_buf = np.zeros((max_cells,), dtype=np.float64)

        self._p_int_next_buf = np.zeros((max_cells,), dtype=np.float64)
        self._x_sub_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._x_post_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._w_pre_buf = np.zeros((max_cells,), dtype=np.float64)
        self._d_next_buf = np.zeros((max_cells,), dtype=np.float64)

        # Cell-List CSR buffers
        self._h_bin = float(cfg.r_cut)
        self._n_bins_x = max(1, int(math.ceil((2.0 * cfg.L) / self._h_bin)))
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
        self._Gamma_h_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_c_grid = np.zeros((G, G), dtype=np.float64)
        self._s_c_minus_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_g_grid = np.zeros((G, G), dtype=np.float64)
        self._s_g_minus_grid = np.zeros((G, G), dtype=np.float64)
        self._S_acid_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_p_grid = np.zeros((G, G), dtype=np.float64)
        self._s_p_minus_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_c_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_g_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_h_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_p_grid = np.zeros((G, G), dtype=np.float64)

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
            self._allocate_buffers(new_cap)
        else:
            raise ValueError(
                f"Required active cells ({required}) exceeds max_cells={self.max_cells}."
            )

    def init_spheroid(
        self,
        n_active: int,
        max_cells: Optional[int] = None,
        radius: float = 0.45,
        c_ext: Optional[float] = None,
        g_ext: Optional[float] = None,
        h_ext: Optional[float] = None,
        p_ext: Optional[float] = None,
        seed: int = 0,
        w_init: float = 0.65,
        weights: Optional[MetabolicNumpyWeights] = None,
    ) -> None:
        """Initialize `n_active` cells in a 2D Vogel golden-angle spheroid disk."""
        n = int(n_active)
        if n < 0:
            raise ValueError(f"n_active must be >= 0, got {n}")
        if weights is not None:
            self.weights = weights
            self._window_size = int(weights.window_size)

        if max_cells is not None:
            cap = int(max_cells)
            if cap < n:
                raise ValueError(f"max_cells ({cap}) must be >= n_active ({n})")
            self._auto_capacity = False
            self._allocate_buffers(cap)
        else:
            self._ensure_capacity(max(n, 1), window_size=self._window_size)

        cfg = self.cfg
        G = int(cfg.G)
        c0 = float(cfg.c_ext if c_ext is None else c_ext)
        g0 = float(cfg.g_ext if g_ext is None else g_ext)
        h0 = float(cfg.h_ext if h_ext is None else h_ext)
        p0 = float(cfg.p_ext if p_ext is None else p_ext)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self.p_int.fill(0.0)
        self.c_grid.fill(c0)
        self.g_grid.fill(g0)
        self.h_grid.fill(h0)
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
            self.w[:n] = float(w_init)

            # Compute initial u(0) via O(N) Cell-List & 4-field CIC gather, repeat across W
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par
            forces_fn(
                self.x, self._m_buf, n, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            grad_fn = _compute_grid_grad_seq if G <= 160 else _compute_grid_grad_par
            grad_fn(self.c_grid, G, cfg.dx, self._grad_x_grid, self._grad_y_grid)
            gather_fn = _cic_gather_4field_seq if n <= 2048 else _cic_gather_4field_par
            gather_fn(
                self.x, n, G, cfg.L,
                self.c_grid, self.g_grid, self.h_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid,
                self._rho_loc_buf, self.p_int,
                cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
                self._u_buf, self._grad_c_buf, self._pH_e_buf,
            )
            self._pH_e_post_buf[:n] = self._pH_e_buf[:n]
            for tau in range(self._window_size):
                self.H[:n, tau, :] = self._u_buf[:n]

        self.last_stats = self._compute_diagnostics(
            n=n,
            c_ext=c0,
            g_ext=g0,
            p_ext=p0,
            k_div=0,
            delta_w_mit=0.0,
            delta_m_drug_mit=0.0,
            has_rates=False,
        )

    def snapshot(self) -> MetabolicTissueState:
        """Return a deep bit-exact copy of the current simulator state."""
        n = self.n_active
        return MetabolicTissueState(
            x=self.x[:n].copy(),
            z=self.z[:n].copy(),
            H=self.H[:n].copy(),
            w=self.w[:n].copy(),
            d=self.d[:n].copy(),
            p_int=self.p_int[:n].copy(),
            c_grid=self.c_grid.copy(),
            g_grid=self.g_grid.copy(),
            h_grid=self.h_grid.copy(),
            p_grid=self.p_grid.copy(),
            n_active=int(n),
            t=float(self.t),
            slot_overflow_count=int(self.slot_overflow_count),
        )

    clone_state = snapshot

    def restore(self, state: MetabolicTissueState) -> None:
        """Restore simulator state bit-for-bit from a MetabolicTissueState snapshot."""
        n = int(state.n_active)
        w_dim = int(state.H.shape[1]) if state.H.ndim == 3 and state.H.shape[1] >= 1 else self._window_size
        self._ensure_capacity(max(n, 1), window_size=w_dim)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self.p_int.fill(0.0)

        if n > 0:
            self.x[:n] = state.x
            self.z[:n] = state.z
            self.H[:n] = state.H
            self.w[:n] = state.w
            self.d[:n] = state.d
            self.p_int[:n] = state.p_int

        self.c_grid[:, :] = state.c_grid
        self.g_grid[:, :] = state.g_grid
        self.h_grid[:, :] = state.h_grid
        self.p_grid[:, :] = state.p_grid
        self.n_active = n
        self.t = float(state.t)
        self.slot_overflow_count = int(state.slot_overflow_count)

    load_state = restore

    def warmup(self, weights: Optional[MetabolicNumpyWeights] = None) -> None:
        """Pre-compile all Numba @njit kernels on tiny scratch buffers."""
        w_ref = weights if weights is not None else self.weights
        cfg = self.cfg
        n_dum = 8
        G_dum = 8
        W = int(w_ref.window_size) if w_ref is not None else self._window_size

        x_d = np.linspace(-0.2, 0.2, n_dum * 2, dtype=np.float64).reshape(n_dum, 2)
        m_d = np.full((n_dum,), 0.6, dtype=np.float64)
        w_d = np.full((n_dum,), 0.6, dtype=np.float64)
        p_int_d = np.zeros((n_dum,), dtype=np.float64)
        z_d = np.zeros((n_dum, cfg.d_z), dtype=np.float64)
        H_d = np.zeros((n_dum, W, cfg.d_u), dtype=np.float64)
        u_d = np.zeros((n_dum, cfg.d_u), dtype=np.float64)
        grad_d = np.zeros((n_dum, 2), dtype=np.float64)
        ph_d = np.full((n_dum,), cfg.pH_bath, dtype=np.float64)
        ph_post_d = np.full((n_dum,), cfg.pH_bath, dtype=np.float64)
        p_loc_d = np.zeros((n_dum,), dtype=np.float64)
        phi_t_d = np.ones((n_dum,), dtype=np.float64)
        F_d = np.zeros((n_dum, 2), dtype=np.float64)
        rho_d = np.zeros((n_dum,), dtype=np.float64)

        zn_d = np.zeros_like(z_d)
        Hn_d = np.zeros_like(H_d)
        vo2_d = np.zeros((n_dum,), dtype=np.float64)
        vglc_d = np.zeros((n_dum,), dtype=np.float64)
        rp_d = np.zeros((n_dum,), dtype=np.float64)
        rd_d = np.zeros((n_dum,), dtype=np.float64)
        chi_d = np.zeros((n_dum,), dtype=np.float64)
        kin_d = np.zeros((n_dum,), dtype=np.float64)
        keff_d = np.zeros((n_dum,), dtype=np.float64)
        jacid_d = np.zeros((n_dum,), dtype=np.float64)
        p_int_out_d = np.zeros((n_dum,), dtype=np.float64)
        x_out_d = np.zeros_like(x_d)
        w_out_d = np.zeros_like(w_d)
        d_out_d = np.zeros_like(w_d)

        nbx = 8
        nb = nbx * nbx
        cb = np.zeros((n_dum,), dtype=np.int32)
        si = np.zeros((n_dum,), dtype=np.int32)
        bc = np.zeros((nb,), dtype=np.int32)
        bo = np.zeros((nb + 1,), dtype=np.int32)
        bcur = np.zeros((nb,), dtype=np.int32)

        _build_cell_list_seq(x_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bc, bo, bcur, si)
        _compute_forces_and_rho_loc_seq(
            x_d, m_d, n_dum, nbx, cb, bo, si, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d
        )
        _compute_forces_and_rho_loc_par(
            x_d, m_d, n_dum, nbx, cb, bo, si, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d
        )

        grid_d = np.ones((G_dum, G_dum), dtype=np.float64)
        gx_d = np.zeros_like(grid_d)
        gy_d = np.zeros_like(grid_d)
        rm_d = np.zeros_like(grid_d)
        gb_d = np.zeros_like(grid_d)
        gh_d = np.zeros_like(grid_d)
        kc_d = np.zeros_like(grid_d)
        sc_d = np.zeros_like(grid_d)
        kg_d = np.zeros_like(grid_d)
        sg_d = np.zeros_like(grid_d)
        sa_d = np.zeros_like(grid_d)
        kp_d = np.zeros_like(grid_d)
        sp_d = np.zeros_like(grid_d)
        rhs_d = np.zeros_like(grid_d)

        _compute_grid_grad_seq(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _compute_grid_grad_par(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _cic_gather_4field_seq(
            x_d, n_dum, G_dum, 1.0, grid_d, grid_d, grid_d * 0.0, grid_d * 0.0,
            gx_d, gy_d, rho_d, p_int_d, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
            u_d, grad_d, ph_d,
        )
        _cic_gather_4field_par(
            x_d, n_dum, G_dum, 1.0, grid_d, grid_d, grid_d * 0.0, grid_d * 0.0,
            gx_d, gy_d, rho_d, p_int_d, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
            u_d, grad_d, ph_d,
        )

        if w_ref is not None:
            _eval_micro_model_nb(
                u_d, z_d, H_d, n_dum, float(cfg.dt), w_ref,
                zn_d, Hn_d, vo2_d, vglc_d, rp_d, rd_d, chi_d, kin_d, keff_d,
            )
            if w_ref.model_kind == "METABOLIC_TAN":
                for exp_flag in (False, True):
                    _metabolic_tan_step_seq(
                        u_d, z_d, H_d, n_dum, W, float(cfg.dt),
                        w_ref.use_metric_bandpass, exp_flag,
                        w_ref.V_O2_cap, w_ref.V_Glc_cap, w_ref.r_prol_cap, w_ref.r_death_cap,
                        w_ref.chi_cap, w_ref.k_in_cap, w_ref.k_eff_cap,
                        w_ref.eps, w_ref.gamma,
                        w_ref.q_w0, w_ref.q_b0, w_ref.q_w1, w_ref.q_b1,
                        w_ref.k_w0, w_ref.k_b0, w_ref.k_w1, w_ref.k_b1,
                        w_ref.v_w0, w_ref.v_b0, w_ref.v_w1, w_ref.v_b1,
                        w_ref.W_s, w_ref.state_w0, w_ref.state_b0, w_ref.state_w1, w_ref.state_b1,
                        w_ref.alpha_z, w_ref.lam, w_ref.ro_w0, w_ref.ro_b0, w_ref.ro_w1, w_ref.ro_b1,
                        zn_d, Hn_d, vo2_d, vglc_d, rp_d, rd_d, chi_d, kin_d, keff_d,
                    )
                    _metabolic_tan_step_par(
                        u_d, z_d, H_d, n_dum, W, float(cfg.dt),
                        w_ref.use_metric_bandpass, exp_flag,
                        w_ref.V_O2_cap, w_ref.V_Glc_cap, w_ref.r_prol_cap, w_ref.r_death_cap,
                        w_ref.chi_cap, w_ref.k_in_cap, w_ref.k_eff_cap,
                        w_ref.eps, w_ref.gamma,
                        w_ref.q_w0, w_ref.q_b0, w_ref.q_w1, w_ref.q_b1,
                        w_ref.k_w0, w_ref.k_b0, w_ref.k_w1, w_ref.k_b1,
                        w_ref.v_w0, w_ref.v_b0, w_ref.v_w1, w_ref.v_b1,
                        w_ref.W_s, w_ref.state_w0, w_ref.state_b0, w_ref.state_w1, w_ref.state_b1,
                        w_ref.alpha_z, w_ref.lam, w_ref.ro_w0, w_ref.ro_b0, w_ref.ro_w1, w_ref.ro_b1,
                        zn_d, Hn_d, vo2_d, vglc_d, rp_d, rd_d, chi_d, kin_d, keff_d,
                    )

        _cic_splat_4field_seq(
            x_d, w_d, m_d, u_d, ph_d, vo2_d, vglc_d, kin_d,
            n_dum, G_dum, 1.0, cfg.K_m_c, cfg.K_m_g, cfg.psi_base, cfg.K_Past, cfg.alpha_pk,
            0, cfg.pH_i, cfg.pka_weak_base, False,
            rm_d, kc_d, sc_d, kg_d, sg_d, sa_d, kp_d, sp_d, jacid_d, phi_t_d,
        )
        _solve_4field_rbgs_nb(
            grid_d, grid_d.copy(), grid_d * 0.0, grid_d * 0.0,
            rm_d, gb_d, gh_d, kc_d, sc_d, kg_d, sg_d, sa_d, kp_d, sp_d,
            rhs_d, rhs_d.copy(), rhs_d.copy(), rhs_d.copy(),
            False, False, 1.0, 1.0, 0.0, 0.0,
            cfg.gamma_0, cfg.rho_seal, cfg.gamma_buf, cfg.lambda_h_clear, cfg.lambda_p,
            1.0, 1.0, 1.0, 1.0, 0.0625, 1, 1, G_dum,
        )
        _update_p_int_seq(
            x_d, grid_d * 0.0, grid_d * 0.0, p_int_d, kin_d, keff_d, n_dum,
            cfg.k_met, cfg.dt, G_dum, 1.0,
            cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
            0, cfg.pH_i, cfg.pka_weak_base, False,
            p_int_out_d, p_loc_d, ph_post_d,
        )
        _update_p_int_par(
            x_d, grid_d * 0.0, grid_d * 0.0, p_int_d, kin_d, keff_d, n_dum,
            cfg.k_met, cfg.dt, G_dum, 1.0,
            cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
            0, cfg.pH_i, cfg.pka_weak_base, False,
            p_int_out_d, p_loc_d, ph_post_d,
        )
        _position_step_only_seq(
            x_d, w_d, F_d, grad_d, chi_d, n_dum, cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, x_out_d
        )
        _position_step_only_par(
            x_d, w_d, F_d, grad_d, chi_d, n_dum, cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, x_out_d
        )
        _biomass_and_debris_only_seq(
            w_d, w_d, rp_d, rd_d, n_dum, cfg.dt, cfg.eta_deb, cfg.lambda_clr, w_out_d, d_out_d
        )
        _biomass_and_debris_only_par(
            w_d, w_d, rp_d, rd_d, n_dum, cfg.dt, cfg.eta_deb, cfg.lambda_clr, w_out_d, d_out_d
        )

    def _compute_core_rim_indices(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute mass-weighted CoM, normalized radii, core/rim boolean masks, and R_sph."""
        if n == 0:
            empty = np.zeros((0,), dtype=bool)
            return empty, empty, np.zeros((0,), dtype=np.float64), 0.0
        m = np.clip(self.w[:n] + self.d[:n], 0.0, 1.0)
        m_tot = float(np.sum(m))
        if m_tot > 1e-12:
            com = np.sum(m[:, None] * self.x[:n], axis=0) / m_tot
        else:
            com = np.mean(self.x[:n], axis=0)
        r = np.sqrt(np.sum((self.x[:n] - com[None, :]) ** 2, axis=-1))
        R_sph = float(np.quantile(r, 0.95))

        core_mask = r <= 0.40 * R_sph
        if int(np.sum(core_mask)) < 5:
            k_core = min(n, max(1, int(math.floor(0.15 * n))))
            idx_core = np.argsort(r)[:k_core]
            core_mask = np.zeros((n,), dtype=bool)
            core_mask[idx_core] = True

        rim_mask = r >= 0.70 * R_sph
        if int(np.sum(rim_mask)) < 5:
            k_rim = min(n, max(1, int(math.floor(0.25 * n))))
            idx_rim = np.argsort(r)[-k_rim:]
            rim_mask = np.zeros((n,), dtype=bool)
            rim_mask[idx_rim] = True

        return core_mask, rim_mask, r, R_sph

    def radial_profile(self, n_bins: int = 10) -> Dict[str, Any]:
        """Compute radial profile binned across [0, 1] of r / R_sph around CoM (SPEC §4.1 Exp M1)."""
        cfg = self.cfg
        n = self.n_active
        nb = int(n_bins)
        edges = np.linspace(0.0, 1.0, nb + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        if n == 0:
            zeros = [0.0] * nb
            return {
                "r_norm_edges": edges.tolist(),
                "r_norm_centers": centers.tolist(),
                "R_sph": 0.0,
                "counts": [0] * nb,
                "c_mean": zeros,
                "g_mean": zeros,
                "h_mean": zeros,
                "pH_mean": [float(cfg.pH_bath)] * nb,
                "p_mean": zeros,
                "p_int_mean": zeros,
                "w_mean": zeros,
            }

        _, _, r, R_sph = self._compute_core_rim_indices(n)
        r_norm = r / max(R_sph, 1e-12)
        G = int(cfg.G)
        dx_grid = (2.0 * cfg.L) / (G - 1)
        inv_dx = 1.0 / dx_grid
        g_max = float(G - 1)
        i_max = G - 2

        c_loc = np.empty((n,), dtype=np.float64)
        g_loc = np.empty((n,), dtype=np.float64)
        h_loc = np.empty((n,), dtype=np.float64)
        p_loc = np.empty((n,), dtype=np.float64)
        pH_loc = np.empty((n,), dtype=np.float64)
        for i in range(n):
            xi = float(self.x[i, 0])
            yi = float(self.x[i, 1])
            c_loc[i] = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.c_grid)
            g_loc[i] = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.g_grid)
            hv = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.h_grid)
            h_loc[i] = hv
            p_loc[i] = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.p_grid)
            pH_loc[i] = _acid_to_pH_nb(hv, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor)

        counts = []
        c_mean, g_mean, h_mean, pH_mean, p_mean, p_int_mean, w_mean = (
            [], [], [], [], [], [], [],
        )
        for b in range(nb):
            if b < nb - 1:
                mask = (r_norm >= edges[b]) & (r_norm < edges[b + 1])
            else:
                mask = r_norm >= edges[b]
            cnt = int(np.sum(mask))
            counts.append(cnt)
            if cnt > 0:
                c_mean.append(float(np.mean(c_loc[mask])))
                g_mean.append(float(np.mean(g_loc[mask])))
                h_mean.append(float(np.mean(h_loc[mask])))
                pH_mean.append(float(np.mean(pH_loc[mask])))
                p_mean.append(float(np.mean(p_loc[mask])))
                p_int_mean.append(float(np.mean(self.p_int[:n][mask])))
                w_mean.append(float(np.mean(self.w[:n][mask])))
            else:
                c_mean.append(float("nan"))
                g_mean.append(float("nan"))
                h_mean.append(float("nan"))
                pH_mean.append(float("nan"))
                p_mean.append(float("nan"))
                p_int_mean.append(float("nan"))
                w_mean.append(float("nan"))

        return {
            "r_norm_edges": edges.tolist(),
            "r_norm_centers": centers.tolist(),
            "R_sph": float(R_sph),
            "counts": counts,
            "c_mean": c_mean,
            "g_mean": g_mean,
            "h_mean": h_mean,
            "pH_mean": pH_mean,
            "p_mean": p_mean,
            "p_int_mean": p_int_mean,
            "w_mean": w_mean,
        }

    def _compute_conservation_R_cons(
        self,
        n_pre: int,
        n_post: int,
        c_ext: float,
        g_ext: float,
        p_ext: float,
        delta_w_mit: float,
        delta_m_drug_mit: float,
        has_rates: bool,
    ) -> Tuple[float, float]:
        """Compute step conservation violation R_cons and neg_uptake_frac (SPEC §3.4)."""
        cfg = self.cfg
        arrays_to_check = [
            self.c_grid,
            self.g_grid,
            self.h_grid,
            self.p_grid,
            self.x[:n_post],
            self.z[:n_post],
            self.w[:n_post],
            self.d[:n_post],
            self.p_int[:n_post],
        ]
        if has_rates and n_pre > 0:
            arrays_to_check.extend(
                [
                    self._V_O2_buf[:n_pre],
                    self._V_Glc_buf[:n_pre],
                    self._r_prol_buf[:n_pre],
                    self._r_death_buf[:n_pre],
                    self._chi_buf[:n_pre],
                    self._k_in_buf[:n_pre],
                    self._k_eff_buf[:n_pre],
                    self._J_acid_buf[:n_pre],
                ]
            )
        for arr in arrays_to_check:
            if not np.all(np.isfinite(arr)):
                return float("inf"), 1.0

        rate_viol = 0.0
        neg_uptake_frac = 0.0
        if has_rates and n_pre > 0:
            vo2 = self._V_O2_buf[:n_pre]
            vglc = self._V_Glc_buf[:n_pre]
            rprol = self._r_prol_buf[:n_pre]
            rdeath = self._r_death_buf[:n_pre]
            chi = self._chi_buf[:n_pre]
            kin = self._k_in_buf[:n_pre]
            keff = self._k_eff_buf[:n_pre]
            jacid = self._J_acid_buf[:n_pre]

            neg_mask = (vo2 < 0.0) | (vglc < 0.0) | (kin < 0.0) | (jacid < 0.0)
            neg_uptake_frac = float(np.mean(neg_mask))

            for arr, cap in (
                (vo2, cfg.V_O2_cap),
                (vglc, cfg.V_Glc_cap),
                (rprol, cfg.r_prol_cap),
                (rdeath, cfg.r_death_cap),
                (kin, cfg.k_in_cap),
                (keff, cfg.k_eff_cap),
            ):
                rate_viol += max(0.0, -float(np.min(arr)) - CONS_TOL)
                rate_viol += max(0.0, float(np.max(arr)) - float(cap) - CONS_TOL)

            rate_viol += max(0.0, float(np.max(np.abs(chi))) - float(cfg.chi_cap) - CONS_TOL)
            rate_viol += max(0.0, -float(np.min(jacid)) - CONS_TOL)

        field_viol = 0.0
        for grid, ext_v in (
            (self.c_grid, c_ext),
            (self.g_grid, g_ext),
            (self.p_grid, p_ext),
        ):
            field_viol += max(0.0, -float(np.min(grid)) - CONS_TOL)
            field_viol += max(0.0, float(np.max(grid)) - float(ext_v) - CONS_TOL)
        field_viol += max(0.0, -float(np.min(self.h_grid)) - CONS_TOL)

        cell_viol = 0.0
        if n_post > 0:
            cell_viol += max(0.0, -float(np.min(self.p_int[:n_post])) - CONS_TOL)
        cell_viol += max(0.0, abs(float(delta_w_mit)) - CONS_TOL)
        cell_viol += max(0.0, abs(float(delta_m_drug_mit)) - CONS_TOL)

        return float(rate_viol + field_viol + cell_viol), neg_uptake_frac

    def _compute_diagnostics(
        self,
        n: int,
        c_ext: float,
        g_ext: float,
        p_ext: float,
        k_div: int,
        delta_w_mit: float,
        delta_m_drug_mit: float,
        has_rates: bool,
        n_pre: int = 0,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        R_cons, neg_uptake_frac = self._compute_conservation_R_cons(
            n_pre=n_pre,
            n_post=n,
            c_ext=c_ext,
            g_ext=g_ext,
            p_ext=p_ext,
            delta_w_mit=delta_w_mit,
            delta_m_drug_mit=delta_m_drug_mit,
            has_rates=has_rates,
        )

        pH_grid = _grid_acid_to_pH(self.h_grid, cfg)
        pH_min = float(np.min(pH_grid))

        if n > 0:
            core_mask, rim_mask, _, _ = self._compute_core_rim_indices(n)
            G = int(cfg.G)
            dx_grid = (2.0 * cfg.L) / (G - 1)
            inv_dx = 1.0 / dx_grid
            g_max = float(G - 1)
            i_max = G - 2

            c_cell = np.empty((n,), dtype=np.float64)
            g_cell = np.empty((n,), dtype=np.float64)
            p_cell = np.empty((n,), dtype=np.float64)
            pH_cell = np.empty((n,), dtype=np.float64)
            for i in range(n):
                xi = float(self.x[i, 0])
                yi = float(self.x[i, 1])
                c_cell[i] = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.c_grid)
                g_cell[i] = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.g_grid)
                p_cell[i] = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.p_grid)
                hv = _cic_gather_scalar_at(xi, yi, cfg.L, inv_dx, g_max, i_max, self.h_grid)
                pH_cell[i] = _acid_to_pH_nb(hv, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor)

            pH_min = min(pH_min, float(np.min(pH_cell)))
            pH_core_mean = float(np.mean(pH_cell[core_mask]))
            pH_rim_mean = float(np.mean(pH_cell[rim_mask]))
            c_core_mean = float(np.mean(c_cell[core_mask]))
            c_rim_mean = float(np.mean(c_cell[rim_mask]))
            g_core_mean = float(np.mean(g_cell[core_mask]))
            g_rim_mean = float(np.mean(g_cell[rim_mask]))
            p_core_mean = float(np.mean(p_cell[core_mask]))
            p_rim_mean = float(np.mean(p_cell[rim_mask]))
            p_int_core_mean = float(np.mean(self.p_int[:n][core_mask]))
            p_int_rim_mean = float(np.mean(self.p_int[:n][rim_mask]))
            total_viable_biomass = float(np.sum(self.w[:n]))
            z_inf_max = float(np.max(np.abs(self.z[:n])))
        else:
            pH_core_mean = float(cfg.pH_bath)
            pH_rim_mean = float(cfg.pH_bath)
            c_core_mean = float(c_ext)
            c_rim_mean = float(c_ext)
            g_core_mean = float(g_ext)
            g_rim_mean = float(g_ext)
            p_core_mean = float(p_ext)
            p_rim_mean = float(p_ext)
            p_int_core_mean = 0.0
            p_int_rim_mean = 0.0
            total_viable_biomass = 0.0
            z_inf_max = 0.0

        return {
            "n_active": int(n),
            "t": float(self.t),
            "R_cons": float(R_cons),
            "neg_uptake_frac": float(neg_uptake_frac),
            "pH_min": float(pH_min),
            "pH_core_mean": float(pH_core_mean),
            "pH_rim_mean": float(pH_rim_mean),
            "c_core_mean": float(c_core_mean),
            "c_rim_mean": float(c_rim_mean),
            "g_core_mean": float(g_core_mean),
            "g_rim_mean": float(g_rim_mean),
            "p_core_mean": float(p_core_mean),
            "p_rim_mean": float(p_rim_mean),
            "p_int_core_mean": float(p_int_core_mean),
            "p_int_rim_mean": float(p_int_rim_mean),
            "total_viable_biomass": float(total_viable_biomass),
            "z_inf_max": float(z_inf_max),
            "n_divisions": int(k_div),
            "slot_overflow_count": int(self.slot_overflow_count),
        }

    def step(
        self,
        weights: Optional[MetabolicNumpyWeights] = None,
        c_ext: Optional[float] = None,
        g_ext: Optional[float] = None,
        h_ext: Optional[float] = None,
        p_ext: Optional[float] = None,
        gamma_buf: Optional[float] = None,
        drug_type: Optional[str] = None,
        dt: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute one macro-step of the 4-field Patankar-IMEX + PK + mechanics simulator."""
        w_active = weights if weights is not None else self.weights
        if w_active is None:
            raise ValueError("MetabolicNumpyWeights must be provided to step() or __init__().")
        self.weights = w_active

        cfg = self.cfg
        if int(w_active.window_size) != self._window_size:
            raise ValueError(
                f"weights.window_size={w_active.window_size} != simulator window_size={self._window_size}"
            )

        m_mech = int(cfg.M_mech)
        m_pde = int(cfg.M_pde)
        dt_val = float(cfg.dt if dt is None else dt)
        dt_sub = dt_val / float(m_pde)
        G = int(cfg.G)
        dx_grid = (2.0 * cfg.L) / (G - 1)
        inv_dx2 = 1.0 / (dx_grid * dx_grid)

        alpha_c = float(cfg.D_c) * dt_sub * inv_dx2
        alpha_g = float(cfg.D_g) * dt_sub * inv_dx2
        alpha_h = float(cfg.D_h) * dt_sub * inv_dx2
        alpha_p = float(cfg.D_p) * dt_sub * inv_dx2

        c_ext_f = float(cfg.c_ext if c_ext is None else c_ext)
        g_ext_f = float(cfg.g_ext if g_ext is None else g_ext)
        h_ext_f = float(cfg.h_ext if h_ext is None else h_ext)
        p_ext_f = float(cfg.p_ext if p_ext is None else p_ext)
        gamma_buf_f = float(cfg.gamma_buf if gamma_buf is None else gamma_buf)
        drug_type_s = str(cfg.drug_type if drug_type is None else drug_type)
        drug_type_id, pKa = _resolve_drug_type_id_and_pka(drug_type_s, cfg)

        # Drug fast-path ONLY skips p_grid PDE solve (NEVER intracellular p_int decay!)
        skip_p_solve = bool(p_ext_f == 0.0 and not np.any(self.p_grid != 0.0))

        n = self.n_active
        if n > 0:
            # Stage 1: O(N) Cell-List CSR, mechanical forces, and 4-field CIC gather
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par
            forces_fn(
                self.x, self._m_buf, n, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            grad_fn = _compute_grid_grad_seq if G <= 160 else _compute_grid_grad_par
            grad_fn(self.c_grid, G, dx_grid, self._grad_x_grid, self._grad_y_grid)
            gather_fn = _cic_gather_4field_seq if n <= 2048 else _cic_gather_4field_par
            gather_fn(
                self.x, n, G, cfg.L,
                self.c_grid, self.g_grid, self.h_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid,
                self._rho_loc_buf, self.p_int,
                cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
                self._u_buf, self._grad_c_buf, self._pH_e_buf,
            )

            # Stage 2: Micro-Model Forward Step
            _eval_micro_model_nb(
                self._u_buf, self.z, self.H, n, dt_val, w_active,
                self._z_next_buf, self._H_next_buf,
                self._V_O2_buf, self._V_Glc_buf,
                self._r_prol_buf, self._r_death_buf,
                self._chi_buf, self._k_in_buf, self._k_eff_buf,
            )

            # Stage 3a: Race-free sequential O(N) 4-field CIC Splat
            _cic_splat_4field_seq(
                self.x, self.w, self._m_buf, self._u_buf, self._pH_e_buf,
                self._V_O2_buf, self._V_Glc_buf, self._k_in_buf,
                n, G, cfg.L, cfg.K_m_c, cfg.K_m_g, cfg.psi_base, cfg.K_Past, cfg.alpha_pk,
                drug_type_id, cfg.pH_i, pKa, skip_p_solve,
                self._rho_m_grid,
                self._kappa_c_grid, self._s_c_minus_grid,
                self._kappa_g_grid, self._s_g_minus_grid,
                self._S_acid_grid,
                self._kappa_p_grid, self._s_p_minus_grid,
                self._J_acid_buf, self._phi_trap_buf,
            )
        else:
            self._rho_m_grid.fill(0.0)
            self._kappa_c_grid.fill(0.0)
            self._s_c_minus_grid.fill(0.0)
            self._kappa_g_grid.fill(0.0)
            self._s_g_minus_grid.fill(0.0)
            self._S_acid_grid.fill(0.0)
            self._kappa_p_grid.fill(0.0)
            self._s_p_minus_grid.fill(0.0)

        # Stage 3b: 4-Field Patankar-IMEX RB-GS PDE Sub-Stepping
        has_neg_splits = w_active.model_kind == "UNCONSTRAINED_MLP"
        _solve_4field_rbgs_nb(
            self.c_grid, self.g_grid, self.h_grid, self.p_grid,
            self._rho_m_grid, self._gamma_bath_grid, self._Gamma_h_grid,
            self._kappa_c_grid, self._s_c_minus_grid,
            self._kappa_g_grid, self._s_g_minus_grid,
            self._S_acid_grid,
            self._kappa_p_grid, self._s_p_minus_grid,
            self._rhs_c_grid, self._rhs_g_grid, self._rhs_h_grid, self._rhs_p_grid,
            has_neg_splits, skip_p_solve,
            c_ext_f, g_ext_f, h_ext_f, p_ext_f,
            float(cfg.gamma_0), float(cfg.rho_seal), gamma_buf_f,
            float(cfg.lambda_h_clear), float(cfg.lambda_p),
            alpha_c, alpha_g, alpha_h, alpha_p,
            dt_sub, m_pde, int(cfg.K_rb), G,
        )

        n_new = n
        k_div = 0
        delta_w_mit = 0.0
        delta_m_drug_mit = 0.0

        if n > 0:
            # Stage 3c: Cell-Autonomous Intracellular Drug p_int Exact Exponential Update
            p_int_fn = _update_p_int_seq if n <= 2048 else _update_p_int_par
            p_int_fn(
                self.x, self.h_grid, self.p_grid, self.p_int,
                self._k_in_buf, self._k_eff_buf, n,
                float(cfg.k_met), dt_val, G, cfg.L,
                float(cfg.pH_bath), float(cfg.beta_pH), float(cfg.h_scale), float(cfg.pH_floor),
                drug_type_id, float(cfg.pH_i), pKa, skip_p_solve,
                self._p_int_next_buf, self._p_loc_buf, self._pH_e_post_buf,
            )

            # Stage 4: O(N) Mechanics Sub-Stepping & Biomass/Debris Update
            bound = cfg.L - cfg.r_eq
            dt_mech = dt_val / float(m_mech)
            pos_only_fn = _position_step_only_seq if n <= 2048 else _position_step_only_par
            bio_only_fn = _biomass_and_debris_only_seq if n <= 2048 else _biomass_and_debris_only_par
            forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par

            pos_only_fn(
                self.x, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
            )
            for _sub_m in range(1, m_mech):
                np.copyto(self._x_sub_buf[:n], self._x_post_buf[:n])
                _build_cell_list_seq(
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

            bio_only_fn(
                self.w, self.d, self._r_prol_buf, self._r_death_buf,
                n, dt_val, cfg.eta_deb, cfg.lambda_clr,
                self._w_pre_buf, self._d_next_buf,
            )

            self.x[:n] = self._x_post_buf[:n]
            self.z[:n] = self._z_next_buf[:n]
            self.H[:n] = self._H_next_buf[:n]
            self.w[:n] = self._w_pre_buf[:n]
            self.d[:n] = self._d_next_buf[:n]
            self.p_int[:n] = self._p_int_next_buf[:n]

            # Stage 5: Conservative Mitosis into [n : max_cells]
            parent_idx = np.flatnonzero(self.w[:n] >= cfg.w_div)
            n_parents = int(parent_idx.size)
            if n_parents > 0:
                order = np.lexsort((parent_idx, -self.w[parent_idx]))
                sorted_parents = parent_idx[order]

                if self._auto_capacity and (n + n_parents > self.max_cells):
                    new_cap = max(n + n_parents, int(1.25 * (n + n_parents)))
                    x_old = self.x[:n].copy()
                    z_old = self.z[:n].copy()
                    H_old = self.H[:n].copy()
                    w_old = self.w[:n].copy()
                    d_old = self.d[:n].copy()
                    pint_old = self.p_int[:n].copy()
                    vo2_old = self._V_O2_buf[:n].copy()
                    vglc_old = self._V_Glc_buf[:n].copy()
                    rp_old = self._r_prol_buf[:n].copy()
                    rd_old = self._r_death_buf[:n].copy()
                    ch_old = self._chi_buf[:n].copy()
                    kin_old = self._k_in_buf[:n].copy()
                    keff_old = self._k_eff_buf[:n].copy()
                    ja_old = self._J_acid_buf[:n].copy()
                    gc_old = self._grad_c_buf[:n].copy()
                    c_old = self.c_grid.copy()
                    g_old = self.g_grid.copy()
                    h_old = self.h_grid.copy()
                    p_old = self.p_grid.copy()

                    self._allocate_buffers(new_cap)
                    self.x[:n] = x_old
                    self.z[:n] = z_old
                    self.H[:n] = H_old
                    self.w[:n] = w_old
                    self.d[:n] = d_old
                    self.p_int[:n] = pint_old
                    self._V_O2_buf[:n] = vo2_old
                    self._V_Glc_buf[:n] = vglc_old
                    self._r_prol_buf[:n] = rp_old
                    self._r_death_buf[:n] = rd_old
                    self._chi_buf[:n] = ch_old
                    self._k_in_buf[:n] = kin_old
                    self._k_eff_buf[:n] = keff_old
                    self._J_acid_buf[:n] = ja_old
                    self._grad_c_buf[:n] = gc_old
                    self.c_grid[:, :] = c_old
                    self.g_grid[:, :] = g_old
                    self.h_grid[:, :] = h_old
                    self.p_grid[:, :] = p_old

                n_vacant = self.max_cells - n
                k_div = min(n_parents, n_vacant)
                if n_parents > n_vacant:
                    self.slot_overflow_count += n_parents - n_vacant

                if k_div > 0:
                    p_sel = sorted_parents[:k_div]
                    d_sel = np.arange(n, n + k_div, dtype=np.int64)

                    w_pre_sel = self.w[p_sel].copy()
                    pint_pre_sel = self.p_int[p_sel].copy()
                    w_tot_pre = float(np.sum(w_pre_sel))
                    m_drug_pre = float(np.sum(w_pre_sel * pint_pre_sel))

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
                    self.w[p_sel] = half_w
                    self.w[d_sel] = half_w
                    self.p_int[d_sel] = pint_pre_sel
                    self.d[d_sel] = 0.0

                    w_tot_post = float(np.sum(self.w[p_sel]) + np.sum(self.w[d_sel]))
                    m_drug_post = float(
                        np.sum(self.w[p_sel] * self.p_int[p_sel])
                        + np.sum(self.w[d_sel] * self.p_int[d_sel])
                    )
                    delta_w_mit = w_tot_post - w_tot_pre
                    delta_m_drug_mit = m_drug_post - m_drug_pre

                    n_new = n + k_div

        self.n_active = n_new
        self.t += dt_val

        stats = self._compute_diagnostics(
            n=n_new,
            c_ext=c_ext_f,
            g_ext=g_ext_f,
            p_ext=p_ext_f,
            k_div=k_div,
            delta_w_mit=delta_w_mit,
            delta_m_drug_mit=delta_m_drug_mit,
            has_rates=(n > 0),
            n_pre=n,
        )
        self.last_stats = stats
        return stats
