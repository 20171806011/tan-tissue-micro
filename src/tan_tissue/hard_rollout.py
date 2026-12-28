"""Hard-Discrete O(N) Cell-List + CIC Grid PDE Rollout Simulator (Numba Parallel CPU).

Implements exact equivalence (< 1e-5) with SoftTissueSimulator & M3TANCell while
scaling linearly O(N) to N >= 10^5 active cells on CPU via:
- Race-free sequential O(N) spatial-hash Cell-List counting, prefix-sum, and scatter
- Parallel @njit(parallel=True) read-only 3x3 neighbor stencil mechanics & rho_loc
- Parallel @njit(parallel=True) TAN-Cell micro-model forward step (supporting M3/M2/M0 + M1)
- Race-free sequential O(N) CIC splat + parallel Red-Black Gauss-Seidel Patankar-IMEX PDE
- Deterministic mitosis into [n_active : max_cells] and angular sector `excise_wedge`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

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
import torch

from tan_tissue.config import SimConfig


GOLDEN_ANGLE_INV = 0.6180339887498949


def _softplus_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable softplus
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50.0, 20.0))))


@dataclass
class M3NumpyWeights:
    """Frozen NumPy weights extracted from M3TANCell (and ablation family M0/M1/M2)."""

    model_kind: str
    use_metric_bandpass: bool
    window_size: int
    V_max_cap: float
    r_prol_cap: float
    r_death_cap: float
    chi_cap: float

    # M3 / M2 TAN-Cell parameters
    eps: Optional[np.ndarray] = None          # [4]
    gamma: Optional[np.ndarray] = None        # [2]
    q_w0: Optional[np.ndarray] = None         # [8]
    q_b0: float = 0.0
    q_w1: Optional[np.ndarray] = None         # [8]
    q_b1: float = 0.0
    k_w0: Optional[np.ndarray] = None         # [4]
    k_b0: float = 0.0
    k_w1: Optional[np.ndarray] = None         # [4]
    k_b1: float = 0.0
    v_w0: Optional[np.ndarray] = None         # [2, 4]
    v_b0: Optional[np.ndarray] = None         # [2]
    v_w1: Optional[np.ndarray] = None         # [2, 4]
    v_b1: Optional[np.ndarray] = None         # [2]
    W_s: Optional[np.ndarray] = None          # [4, 4]
    state_w0: Optional[np.ndarray] = None     # [16, 16]
    state_b0: Optional[np.ndarray] = None     # [16]
    state_w1: Optional[np.ndarray] = None     # [4, 16]
    state_b1: Optional[np.ndarray] = None     # [4]
    alpha_z: Optional[np.ndarray] = None      # [4]
    lam: Optional[np.ndarray] = None          # [4]
    ro_w0: Optional[np.ndarray] = None        # [12, 8]
    ro_b0: Optional[np.ndarray] = None        # [12]
    ro_w1: Optional[np.ndarray] = None        # [4, 12]
    ro_b1: Optional[np.ndarray] = None        # [4]

    # M0 Markov MLP parameters
    m0_w0: Optional[np.ndarray] = None        # [24, 4]
    m0_b0: Optional[np.ndarray] = None        # [24]
    m0_w1: Optional[np.ndarray] = None        # [16, 24]
    m0_b1: Optional[np.ndarray] = None        # [16]
    m0_w2: Optional[np.ndarray] = None        # [4, 16]
    m0_b2: Optional[np.ndarray] = None        # [4]

    # M1 Overparam MLP parameters
    m1_w0: Optional[np.ndarray] = None
    m1_b0: Optional[np.ndarray] = None
    m1_w1: Optional[np.ndarray] = None
    m1_b1: Optional[np.ndarray] = None
    m1_w2: Optional[np.ndarray] = None
    m1_b2: Optional[np.ndarray] = None
    m1_w3: Optional[np.ndarray] = None
    m1_b3: Optional[np.ndarray] = None

    # Latent integration guardrails (backward-compatible defaults)
    latent_integrator: str = "euler"
    lambda_max: Optional[float] = None


def extract_m3_numpy_weights(
    model: Any,
    dtype: Any = np.float64,
) -> M3NumpyWeights:
    """Extract frozen NumPy weights from M3TANCell (or M2NoMetricTAN / M0MarkovMLP / M1OverparamMLP)."""
    np_dtype = np.dtype(dtype)

    def _arr(t: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().cpu().numpy().astype(np_dtype, copy=True))

    # M3TANCell / M2NoMetricTAN
    if hasattr(model, "eps_raw") and hasattr(model, "q_projs"):
        use_metric = bool(getattr(model, "use_metric_bandpass", True))
        kind = "M3" if use_metric else "M2"
        latent_integrator = str(getattr(model, "latent_integrator", "euler"))
        if latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )
        raw_lambda_max = getattr(model, "lambda_max", None)
        lambda_max: Optional[float] = None
        if raw_lambda_max is not None:
            lambda_max = float(raw_lambda_max)
            if not math.isfinite(lambda_max) or lambda_max < 0.10:
                raise ValueError(
                    f"lambda_max must be finite and >= 0.10, got {raw_lambda_max!r}."
                )
        eps = _softplus_np(_arr(model.eps_raw))
        gamma = _softplus_np(_arr(model.gamma_raw))
        alpha_z = _softplus_np(_arr(model.alpha_z_raw))
        lam = 0.10 + _softplus_np(_arr(model.lambda_raw))
        if lambda_max is not None:
            lam = np.minimum(lam, lambda_max)
        return M3NumpyWeights(
            model_kind=kind,
            use_metric_bandpass=use_metric,
            window_size=int(getattr(model, "window_size", 5)),
            V_max_cap=float(model.V_max_cap),
            r_prol_cap=float(model.r_prol_cap),
            r_death_cap=float(model.r_death_cap),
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
            state_w0=_arr(model.state_mlp[0].weight),
            state_b0=_arr(model.state_mlp[0].bias),
            state_w1=_arr(model.state_mlp[2].weight),
            state_b1=_arr(model.state_mlp[2].bias),
            alpha_z=np.ascontiguousarray(alpha_z, dtype=np_dtype),
            lam=np.ascontiguousarray(lam, dtype=np_dtype),
            ro_w0=_arr(model.readout_mlp[0].weight),
            ro_b0=_arr(model.readout_mlp[0].bias),
            ro_w1=_arr(model.readout_mlp[2].weight),
            ro_b1=_arr(model.readout_mlp[2].bias),
            latent_integrator=latent_integrator,
            lambda_max=lambda_max,
        )

    # M0MarkovMLP
    if getattr(model, "model_name", "") == "M0" or (
        hasattr(model, "mlp") and len(model.mlp) == 5
    ):
        return M3NumpyWeights(
            model_kind="M0",
            use_metric_bandpass=False,
            window_size=int(getattr(model, "window_size", 5)),
            V_max_cap=float(model.V_max_cap),
            r_prol_cap=float(model.r_prol_cap),
            r_death_cap=float(model.r_death_cap),
            chi_cap=float(model.chi_cap),
            m0_w0=_arr(model.mlp[0].weight),
            m0_b0=_arr(model.mlp[0].bias),
            m0_w1=_arr(model.mlp[2].weight),
            m0_b1=_arr(model.mlp[2].bias),
            m0_w2=_arr(model.mlp[4].weight),
            m0_b2=_arr(model.mlp[4].bias),
        )

    # M1OverparamMLP
    if getattr(model, "model_name", "") == "M1" or (
        hasattr(model, "mlp") and len(model.mlp) == 7
    ):
        return M3NumpyWeights(
            model_kind="M1",
            use_metric_bandpass=False,
            window_size=int(getattr(model, "window_size", 5)),
            V_max_cap=0.0,
            r_prol_cap=0.0,
            r_death_cap=0.0,
            chi_cap=0.0,
            m1_w0=_arr(model.mlp[0].weight),
            m1_b0=_arr(model.mlp[0].bias),
            m1_w1=_arr(model.mlp[2].weight),
            m1_b1=_arr(model.mlp[2].bias),
            m1_w2=_arr(model.mlp[4].weight),
            m1_b2=_arr(model.mlp[4].bias),
            m1_w3=_arr(model.mlp[6].weight),
            m1_b3=_arr(model.mlp[6].bias),
        )

    raise TypeError(f"Unsupported model type for weight extraction: {type(model)!r}")


extract_numpy_weights = extract_m3_numpy_weights


# ==============================================================================
# Numba Kernels (Race-Free Sequential O(N) + Thread-Private prange)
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
    L: float,
    inv_h_bin: float,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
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
    L: float,
    inv_h_bin: float,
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
            i, x, m, L, inv_h_bin, n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, k_adh, inv_r_eq, inv_r_cut, adh_scale, inv_6, F_mech, rho_loc,
        )


@njit(parallel=True, cache=True)
def _compute_forces_and_rho_loc_par(
    x: np.ndarray,
    m: np.ndarray,
    n: int,
    L: float,
    inv_h_bin: float,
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
    """Thread-private parallel 3x3 neighbor stencil forces and crowding cue."""
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0

    for i in prange(n):
        _forces_cell_body(
            i, x, m, L, inv_h_bin, n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, k_adh, inv_r_eq, inv_r_cut, adh_scale, inv_6, F_mech, rho_loc,
        )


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
    """Compute centered interior + 1-sided boundary finite-difference gradient on [G, G]."""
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
def _cic_gather_cell_body(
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
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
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

    c_val = (
        a00 * c_grid[i0, j0]
        + a10 * c_grid[i1, j0]
        + a01 * c_grid[i0, j1]
        + a11 * c_grid[i1, j1]
    )
    p_val = (
        a00 * p_grid[i0, j0]
        + a10 * p_grid[i1, j0]
        + a01 * p_grid[i0, j1]
        + a11 * p_grid[i1, j1]
    )
    gc_x = (
        a00 * grad_x[i0, j0]
        + a10 * grad_x[i1, j0]
        + a01 * grad_x[i0, j1]
        + a11 * grad_x[i1, j1]
    )
    gc_y = (
        a00 * grad_y[i0, j0]
        + a10 * grad_y[i1, j0]
        + a01 * grad_y[i0, j1]
        + a11 * grad_y[i1, j1]
    )

    grad_c_out[i, 0] = gc_x
    grad_c_out[i, 1] = gc_y
    u_out[i, 0] = c_val
    u_out[i, 1] = p_val
    u_out[i, 2] = rho_loc[i]
    u_out[i, 3] = math.sqrt(gc_x * gc_x + gc_y * gc_y + 1e-16)


@njit(cache=True)
def _cic_gather_stage1_seq(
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
        _cic_gather_cell_body(
            i, x, L, inv_dx, g_max, i_max, c_grid, p_grid, grad_x, grad_y, rho_loc, u_out, grad_c_out
        )


@njit(parallel=True, cache=True)
def _cic_gather_stage1_par(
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
    """Gather c, p, grad_c via bilinear CIC and assemble u = [c, p, rho_loc, ||grad_c||]."""
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2

    for i in prange(n):
        _cic_gather_cell_body(
            i, x, L, inv_dx, g_max, i_max, c_grid, p_grid, grad_x, grad_y, rho_loc, u_out, grad_c_out
        )


@njit(inline="always")
def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(cache=True)
def _m3_tan_step_seq(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    V_max_cap: float,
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
    ro_w0: np.ndarray,
    ro_b0: np.ndarray,
    ro_w1: np.ndarray,
    ro_b1: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Sequential TAN-Cell (M3/M2) step for small N (avoids TBB dispatch overhead)."""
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
            act = math.tanh(acc)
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
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = math.tanh(acc)
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)


@njit(parallel=True, cache=True)
def _m3_tan_step_kernel(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    W: int,
    dt: float,
    use_metric: bool,
    use_exp_euler: bool,
    V_max_cap: float,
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
    ro_w0: np.ndarray,
    ro_b0: np.ndarray,
    ro_w1: np.ndarray,
    ro_b1: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Thread-private parallel TAN-Cell (M3/M2) step with zero heap allocations."""
    inv_w = 1.0 / float(W)
    g0 = gamma[0]
    g1 = gamma[1]
    buf_w = 16 if W < 16 else W

    for i in prange(n):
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

        l0 = np.empty(buf_w, dtype=np.float64)
        l1 = np.empty(buf_w, dtype=np.float64)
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
            act = math.tanh(acc)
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
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = math.tanh(acc)
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)


@njit(parallel=True, cache=True)
def _m0_step_kernel(
    u: np.ndarray,
    H: np.ndarray,
    n: int,
    W: int,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Thread-private parallel M0 Markov MLP step."""
    for i in prange(n):
        u0 = u[i, 0]
        u1 = u[i, 1]
        u2 = u[i, 2]
        u3 = u[i, 3]
        for tau in range(W - 1):
            for c in range(4):
                H_next[i, tau, c] = H[i, tau + 1, c]
        H_next[i, W - 1, 0] = u0
        H_next[i, W - 1, 1] = u1
        H_next[i, W - 1, 2] = u2
        H_next[i, W - 1, 3] = u3

        h1 = np.empty(24, dtype=np.float64)
        for k in range(24):
            h1[k] = math.tanh(b0[k] + w0[k, 0] * u0 + w0[k, 1] * u1 + w0[k, 2] * u2 + w0[k, 3] * u3)

        lo0 = b2[0]
        lo1 = b2[1]
        lo2 = b2[2]
        lo3 = b2[3]
        for m in range(16):
            acc = b1[m]
            for k in range(24):
                acc += w1[m, k] * h1[k]
            act = math.tanh(acc)
            lo0 += w2[0, m] * act
            lo1 += w2[1, m] * act
            lo2 += w2[2, m] * act
            lo3 += w2[3, m] * act

        z_next[i, 0] = 0.0
        z_next[i, 1] = 0.0
        z_next[i, 2] = 0.0
        z_next[i, 3] = 0.0
        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)


@njit(parallel=True, cache=True)
def _m1_step_kernel(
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
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Thread-private parallel M1 Overparam MLP step (avoids NumPy MKL BLAS / libiomp5md)."""
    in_dim = 4 + W * 4 + 4
    h0_dim = w0.shape[0]
    h1_dim = w1.shape[0]
    h2_dim = w2.shape[0]

    for i in prange(n):
        for tau in range(W - 1):
            for c in range(4):
                H_next[i, tau, c] = H[i, tau + 1, c]
        for c in range(4):
            H_next[i, W - 1, c] = u[i, c]

        inp = np.empty(in_dim, dtype=np.float64)
        for c in range(4):
            inp[c] = u[i, c]
        off = 4
        for tau in range(W):
            for c in range(4):
                inp[off] = H_next[i, tau, c]
                off += 1
        for c in range(4):
            inp[off + c] = z[i, c]

        h0 = np.empty(h0_dim, dtype=np.float64)
        for r in range(h0_dim):
            acc = b0[r]
            for c in range(in_dim):
                acc += w0[r, c] * inp[c]
            h0[r] = acc * _sigmoid(acc)

        h1 = np.empty(h1_dim, dtype=np.float64)
        for r in range(h1_dim):
            acc = b1[r]
            for c in range(h0_dim):
                acc += w1[r, c] * h0[c]
            h1[r] = acc * _sigmoid(acc)

        h2 = np.empty(h2_dim, dtype=np.float64)
        for r in range(h2_dim):
            acc = b2[r]
            for c in range(h1_dim):
                acc += w2[r, c] * h1[c]
            h2[r] = acc * _sigmoid(acc)

        raw = np.empty(8, dtype=np.float64)
        for r in range(8):
            acc = b3[r]
            for c in range(h2_dim):
                acc += w3[r, c] * h2[c]
            raw[r] = acc

        for c in range(4):
            z_next[i, c] = z[i, c] + dt * raw[c]
        V_max_out[i] = 20.0 * math.tanh(raw[4] / 20.0)
        r_prol_out[i] = 20.0 * math.tanh(raw[5] / 20.0)
        r_death_out[i] = 20.0 * math.tanh(raw[6] / 20.0)
        chi_out[i] = 20.0 * math.tanh(raw[7] / 20.0)


def _run_model_into(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    dt: float,
    weights: M3NumpyWeights,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    if n == 0:
        return
    W = weights.window_size
    if weights.model_kind in ("M3", "M2"):
        if weights.latent_integrator not in ("euler", "exp_euler"):
            raise ValueError(
                f"Unsupported latent_integrator={weights.latent_integrator!r}; expected 'euler' or 'exp_euler'."
            )
        use_exp_euler = weights.latent_integrator == "exp_euler"
        fn = _m3_tan_step_seq if n <= 2048 else _m3_tan_step_kernel
        fn(
            u, z, H, n, W, float(dt),
            weights.use_metric_bandpass,
            use_exp_euler,
            weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
            weights.eps, weights.gamma,
            weights.q_w0, weights.q_b0, weights.q_w1, weights.q_b1,
            weights.k_w0, weights.k_b0, weights.k_w1, weights.k_b1,
            weights.v_w0, weights.v_b0, weights.v_w1, weights.v_b1,
            weights.W_s,
            weights.state_w0, weights.state_b0, weights.state_w1, weights.state_b1,
            weights.alpha_z, weights.lam,
            weights.ro_w0, weights.ro_b0, weights.ro_w1, weights.ro_b1,
            z_next, H_next, V_max_out, r_prol_out, r_death_out, chi_out,
        )
    elif weights.model_kind == "M0":
        _m0_step_kernel(
            u, H, n, W,
            weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
            weights.m0_w0, weights.m0_b0, weights.m0_w1, weights.m0_b1, weights.m0_w2, weights.m0_b2,
            z_next, H_next, V_max_out, r_prol_out, r_death_out, chi_out,
        )
    elif weights.model_kind == "M1":
        _m1_step_kernel(
            u, z, H, n, W, float(dt),
            weights.m1_w0, weights.m1_b0,
            weights.m1_w1, weights.m1_b1,
            weights.m1_w2, weights.m1_b2,
            weights.m1_w3, weights.m1_b3,
            z_next, H_next, V_max_out, r_prol_out, r_death_out, chi_out,
        )
    else:
        raise ValueError(f"Unsupported model_kind={weights.model_kind!r}")


def hard_tan_step(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    weights: M3NumpyWeights,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Standalone Numba parallel micro-step matching M3TANCell.forward_step to < 1e-5."""
    u_arr = np.ascontiguousarray(u, dtype=np.float64)
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    H_arr = np.ascontiguousarray(H, dtype=np.float64)
    n = int(u_arr.shape[0])
    z_next = np.empty_like(z_arr)
    H_next = np.empty_like(H_arr)
    V_max = np.empty((n,), dtype=np.float64)
    r_prol = np.empty((n,), dtype=np.float64)
    r_death = np.empty((n,), dtype=np.float64)
    chi = np.empty((n,), dtype=np.float64)

    _run_model_into(
        u_arr, z_arr, H_arr, n, float(dt), weights,
        z_next, H_next, V_max, r_prol, r_death, chi,
    )
    return z_next, H_next, {
        "V_max": V_max,
        "r_prol": r_prol,
        "r_death": r_death,
        "chi": chi,
    }


@njit(cache=True)
def _cic_splat_fields_seq(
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
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
) -> None:
    """Strictly sequential O(N) race-free CIC splat of rho_m, kappa_c, kappa_p, s_c_neg."""
    for p in range(G):
        for q in range(G):
            rho_m[p, q] = 0.0
            kappa_c[p, q] = 0.0
            kappa_p[p, q] = 0.0
            s_c_neg[p, q] = 0.0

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
        kc_i = wi * (v_pos / mm_c_denom)
        sc_neg_i = wi * (v_neg * ci / mm_c_denom)
        kp_i = wi * (V_pmax / (K_mp + pi))

        rho_m[i0, j0] += a00 * mi
        rho_m[i1, j0] += a10 * mi
        rho_m[i0, j1] += a01 * mi
        rho_m[i1, j1] += a11 * mi

        kappa_c[i0, j0] += a00 * kc_i
        kappa_c[i1, j0] += a10 * kc_i
        kappa_c[i0, j1] += a01 * kc_i
        kappa_c[i1, j1] += a11 * kc_i

        kappa_p[i0, j0] += a00 * kp_i
        kappa_p[i1, j0] += a10 * kp_i
        kappa_p[i0, j1] += a01 * kp_i
        kappa_p[i1, j1] += a11 * kp_i

        if sc_neg_i > 0.0:
            s_c_neg[i0, j0] += a00 * sc_neg_i
            s_c_neg[i1, j0] += a10 * sc_neg_i
            s_c_neg[i0, j1] += a01 * sc_neg_i
            s_c_neg[i1, j1] += a11 * sc_neg_i

    for p in range(G):
        for q in range(G):
            if s_c_neg[p, q] > 20.0:
                s_c_neg[p, q] = 20.0


@njit(cache=True)
def _pde_solve_all_seq(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    has_s_neg: bool,
    c_ext: float,
    p_ext: float,
    gamma_0: float,
    rho_seal: float,
    alpha_c: float,
    alpha_p: float,
    dt_sub: float,
    lambda_p: float,
    M_pde: int,
    K_rb: int,
    G: int,
) -> None:
    """Single-launch sequential O(M_pde * K_rb * G^2) Patankar-IMEX RB-GS PDE solver."""
    inv_seal = 1.0 / rho_seal
    for i in range(G):
        for j in range(G):
            gamma_bath[i, j] = gamma_0 * math.exp(-rho_m[i, j] * inv_seal)

    four_ac = 4.0 * alpha_c
    four_ap = 4.0 * alpha_p

    for _sub in range(M_pde):
        for j in range(G):
            c_grid[0, j] = c_ext
            c_grid[G - 1, j] = c_ext
            p_grid[0, j] = p_ext
            p_grid[G - 1, j] = p_ext
        for i in range(G):
            c_grid[i, 0] = c_ext
            c_grid[i, G - 1] = c_ext
            p_grid[i, 0] = p_ext
            p_grid[i, G - 1] = p_ext

        for i in range(1, G - 1):
            for j in range(1, G - 1):
                gb = gamma_bath[i, j]
                vc = c_grid[i, j] + dt_sub * (gb * c_ext)
                if has_s_neg:
                    vc += dt_sub * s_c_neg[i, j]
                rhs_c[i, j] = vc
                rhs_p[i, j] = p_grid[i, j] + dt_sub * (gb * p_ext)

        for _sweep in range(K_rb):
            # Red parity = 0
            for i in range(1, G - 1):
                j_start = 1 + ((0 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    gb = gamma_bath[i, j]
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)
                    nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                    p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap)
            # Black parity = 1
            for i in range(1, G - 1):
                j_start = 1 + ((1 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    gb = gamma_bath[i, j]
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)
                    nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                    p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap)


@njit(parallel=True, cache=True)
def _pde_prepare_bath_par(
    rho_m: np.ndarray,
    gamma_0: float,
    rho_seal: float,
    G: int,
    gamma_bath: np.ndarray,
) -> None:
    inv_seal = 1.0 / rho_seal
    for p in prange(G):
        for q in range(G):
            gamma_bath[p, q] = gamma_0 * math.exp(-rho_m[p, q] * inv_seal)


@njit(parallel=True, cache=True)
def _pde_set_dirichlet_and_rhs_par(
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
        field[0, j] = ext_val
        field[G - 1, j] = ext_val
    for i in range(G):
        field[i, 0] = ext_val
        field[i, G - 1] = ext_val

    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            val = field[i, j] + dt_sub * (gamma_bath[i, j] * ext_val)
            if has_s_neg:
                val += dt_sub * s_neg[i, j]
            rhs[i, j] = val


@njit(parallel=True, cache=True)
def _pde_rb_sweep_both_par(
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
    """Thread-safe checkerboard sweep updating both c and p for a given parity."""
    four_ac = 4.0 * alpha_c
    four_ap = 4.0 * alpha_p
    for i in prange(1, G - 1):
        j_start = 1 + ((parity - (i + 1)) & 1)
        for j in range(j_start, G - 1, 2):
            gb = gamma_bath[i, j]
            nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
            c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)
            nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
            p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap)


@njit(inline="always")
def _pos_cell_body(
    i: int,
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    chi: np.ndarray,
    dt: float,
    mu_mech: float,
    eps_g2: float,
    bound: float,
    eta_deb: float,
    lambda_clr: float,
    x_out: np.ndarray,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    gc_x = grad_c[i, 0]
    gc_y = grad_c[i, 1]
    inv_gn = 1.0 / math.sqrt(gc_x * gc_x + gc_y * gc_y + eps_g2)
    wi = w[i]
    di = d[i]
    chemo = wi * chi[i]

    nx = x[i, 0] + dt * (mu_mech * F_mech[i, 0] + chemo * gc_x * inv_gn)
    ny = x[i, 1] + dt * (mu_mech * F_mech[i, 1] + chemo * gc_y * inv_gn)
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
def _position_and_biomass_seq(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    chi: np.ndarray,
    n: int,
    dt: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    eta_deb: float,
    lambda_clr: float,
    x_out: np.ndarray,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in range(n):
        _pos_cell_body(
            i, x, w, d, F_mech, grad_c, r_prol, r_death, chi,
            dt, mu_mech, eps_g2, bound, eta_deb, lambda_clr, x_out, w_out, d_out,
        )


@njit(parallel=True, cache=True)
def _position_and_biomass_par(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    chi: np.ndarray,
    n: int,
    dt: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    eta_deb: float,
    lambda_clr: float,
    x_out: np.ndarray,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in prange(n):
        _pos_cell_body(
            i, x, w, d, F_mech, grad_c, r_prol, r_death, chi,
            dt, mu_mech, eps_g2, bound, eta_deb, lambda_clr, x_out, w_out, d_out,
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
# HardDiscreteSimulator
# ==============================================================================


class HardDiscreteSimulator:
    """O(N) Hard-Discrete Cell-List + CIC Grid PDE Tissue Simulator."""

    def __init__(
        self,
        cfg_or_weights: SimConfig | M3NumpyWeights,
        weights_or_cfg: SimConfig | M3NumpyWeights | None = None,
        max_cells: int | None = None,
    ) -> None:
        if isinstance(cfg_or_weights, M3NumpyWeights):
            weights = cfg_or_weights
            cfg = weights_or_cfg if isinstance(weights_or_cfg, SimConfig) else SimConfig()
        else:
            cfg = cfg_or_weights if cfg_or_weights is not None else SimConfig()
            if not isinstance(weights_or_cfg, M3NumpyWeights):
                raise TypeError("Expected M3NumpyWeights alongside SimConfig.")
            weights = weights_or_cfg

        self.cfg = cfg
        self.weights = weights
        self._auto_capacity = max_cells is None
        cap = 20000 if max_cells is None else int(max_cells)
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

        # Persistent dense arrays
        self.x = np.zeros((max_cells, 2), dtype=np.float64)
        self.z = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self.H = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self.w = np.zeros((max_cells,), dtype=np.float64)
        self.d = np.zeros((max_cells,), dtype=np.float64)
        self.c_grid = np.full((G, G), cfg.c_ext_norm, dtype=np.float64)
        self.p_grid = np.zeros((G, G), dtype=np.float64)

        # Per-step particle scratch buffers
        self._m_buf = np.zeros((max_cells,), dtype=np.float64)
        self._F_mech_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._rho_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._u_buf = np.zeros((max_cells, cfg.d_u), dtype=np.float64)
        self._grad_c_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._z_next_buf = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self._H_next_buf = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self._V_max_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_death_buf = np.zeros((max_cells,), dtype=np.float64)
        self._chi_buf = np.zeros((max_cells,), dtype=np.float64)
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
        self._kappa_c_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_p_grid = np.zeros((G, G), dtype=np.float64)
        self._s_c_neg_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_c_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_p_grid = np.zeros((G, G), dtype=np.float64)

    def _ensure_capacity(self, required: int) -> None:
        if required <= self.max_cells:
            return
        if self._auto_capacity:
            new_cap = max(required, int(1.25 * required))
            self._allocate_buffers(new_cap)
        else:
            raise ValueError(
                f"Required active cells ({required}) exceeds max_cells={self.max_cells}."
            )

    @staticmethod
    def _to_np(arr: Any, dtype: Any = np.float64) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy().astype(dtype, copy=True)
        return np.asarray(arr, dtype=dtype)

    def initialize_state(
        self,
        x: Any,
        z: Any,
        H: Any,
        w: Any,
        d: Any,
        c_grid: Any = None,
        p_grid: Any = None,
        t: float = 0.0,
        c_ext: float | None = None,
        p_ext: float = 0.0,
    ) -> None:
        """Load initial active cells (m_i >= 1e-3) from SoftState or dense arrays."""
        x_np = self._to_np(x, np.float64)
        z_np = self._to_np(z, np.float64)
        H_np = self._to_np(H, np.float64)
        w_np = self._to_np(w, np.float64)
        d_np = self._to_np(d, np.float64)

        m_np = np.clip(w_np + d_np, 0.0, 1.0)
        active = m_np >= 1e-3
        n_act = int(np.sum(active))
        self._ensure_capacity(n_act)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)

        if n_act > 0:
            self.x[:n_act] = x_np[active]
            self.z[:n_act] = z_np[active]
            self.H[:n_act] = H_np[active]
            self.w[:n_act] = w_np[active]
            self.d[:n_act] = d_np[active]

        G = int(self.cfg.G)
        if c_grid is not None:
            self.c_grid[:, :] = self._to_np(c_grid, np.float64)
        else:
            c0 = self.cfg.c_ext_norm if c_ext is None else float(c_ext)
            self.c_grid.fill(c0)
        if p_grid is not None:
            self.p_grid[:, :] = self._to_np(p_grid, np.float64)
        else:
            self.p_grid.fill(float(p_ext))

        self.n_active = n_act
        self.t = float(t)
        self.slot_overflow_count = 0
        self.last_stats = {
            "V_max": np.zeros((n_act,), dtype=np.float64),
            "r_prol": np.zeros((n_act,), dtype=np.float64),
            "r_death": np.zeros((n_act,), dtype=np.float64),
            "chi": np.zeros((n_act,), dtype=np.float64),
            "neg_vmax_frac": 0.0,
            "z_max_abs": float(np.max(np.abs(self.z[:n_act]))) if n_act > 0 else 0.0,
            "slot_overflow_count": 0,
            "n_divisions": 0,
            "n_active": n_act,
            "t": self.t,
        }

    set_state = initialize_state

    def init_from_soft_state(self, state: Any) -> None:
        """Initialize HardDiscreteSimulator cleanly from a SoftState instance."""
        self.initialize_state(
            x=state.x,
            z=state.z,
            H=state.H,
            w=state.w,
            d=state.d,
            c_grid=state.c_grid,
            p_grid=state.p_grid,
            t=float(state.t),
        )

    def init_disk(
        self,
        n_cells: int,
        radius: float,
        seed: int = 0,
        w0: float = 0.65,
        c_ext: float | None = None,
        p_ext: float = 0.0,
    ) -> None:
        """Initialize `n_cells` in a 2D Vogel golden-angle disk and fill H(0) with u(0)."""
        n = int(n_cells)
        if n < 0:
            raise ValueError(f"n_cells must be >= 0, got {n}")
        self._ensure_capacity(n)

        cfg = self.cfg
        G = int(cfg.G)
        c0 = cfg.c_ext_norm if c_ext is None else float(c_ext)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self.c_grid.fill(c0)
        self.p_grid.fill(float(p_ext))
        self.n_active = n
        self.t = 0.0
        self.slot_overflow_count = 0

        if n > 0:
            rng = np.random.default_rng(seed)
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
            self.w[:n] = float(w0)

            # Compute initial u(0) via O(N) Cell-List & CIC gather, repeat across W slots
            self._m_buf[:n] = np.clip(self.w[:n] + self.d[:n], 0.0, 1.0)
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            _compute_forces_and_rho_loc_par(
                self.x, self._m_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            _compute_grid_grad_par(self.c_grid, G, cfg.dx, self._grad_x_grid, self._grad_y_grid)
            _cic_gather_stage1_par(
                self.x, n, G, cfg.L, self.c_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid, self._rho_loc_buf,
                self._u_buf, self._grad_c_buf,
            )
            for tau in range(self.weights.window_size):
                self.H[:n, tau, :] = self._u_buf[:n]

    def warmup(self) -> None:
        """Compile all Numba JIT kernels on tiny scratch arrays without touching live state."""
        cfg = self.cfg
        n_dum = 8
        G_dum = 8
        W = self.weights.window_size
        x_d = np.linspace(-0.2, 0.2, n_dum * 2, dtype=np.float64).reshape(n_dum, 2)
        m_d = np.full((n_dum,), 0.6, dtype=np.float64)
        w_d = np.full((n_dum,), 0.6, dtype=np.float64)
        z_d = np.zeros((n_dum, cfg.d_z), dtype=np.float64)
        H_d = np.zeros((n_dum, W, cfg.d_u), dtype=np.float64)
        u_d = np.zeros((n_dum, cfg.d_u), dtype=np.float64)
        grad_d = np.zeros((n_dum, 2), dtype=np.float64)
        F_d = np.zeros((n_dum, 2), dtype=np.float64)
        rho_d = np.zeros((n_dum,), dtype=np.float64)
        zn_d = np.zeros_like(z_d)
        Hn_d = np.zeros_like(H_d)
        vmax_d = np.zeros((n_dum,), dtype=np.float64)
        rp_d = np.zeros((n_dum,), dtype=np.float64)
        rd_d = np.zeros((n_dum,), dtype=np.float64)
        chi_d = np.zeros((n_dum,), dtype=np.float64)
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
            x_d, m_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )
        _compute_forces_and_rho_loc_par(
            x_d, m_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )

        grid_d = np.ones((G_dum, G_dum), dtype=np.float64)
        gx_d = np.zeros_like(grid_d)
        gy_d = np.zeros_like(grid_d)
        rm_d = np.zeros_like(grid_d)
        gb_d = np.zeros_like(grid_d)
        kc_d = np.zeros_like(grid_d)
        kp_d = np.zeros_like(grid_d)
        sc_d = np.zeros_like(grid_d)
        rhs_d = np.zeros_like(grid_d)

        _compute_grid_grad_seq(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _compute_grid_grad_par(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _cic_gather_stage1_seq(x_d, n_dum, G_dum, 1.0, grid_d, grid_d, gx_d, gy_d, rho_d, u_d, grad_d)
        _cic_gather_stage1_par(x_d, n_dum, G_dum, 1.0, grid_d, grid_d, gx_d, gy_d, rho_d, u_d, grad_d)
        _run_model_into(u_d, z_d, H_d, n_dum, cfg.dt, self.weights, zn_d, Hn_d, vmax_d, rp_d, rd_d, chi_d)
        if self.weights.model_kind in ("M3", "M2"):
            for exp_flag in (False, True):
                _m3_tan_step_seq(
                    u_d, z_d, H_d, n_dum, W, float(cfg.dt),
                    self.weights.use_metric_bandpass,
                    exp_flag,
                    self.weights.V_max_cap, self.weights.r_prol_cap, self.weights.r_death_cap, self.weights.chi_cap,
                    self.weights.eps, self.weights.gamma,
                    self.weights.q_w0, self.weights.q_b0, self.weights.q_w1, self.weights.q_b1,
                    self.weights.k_w0, self.weights.k_b0, self.weights.k_w1, self.weights.k_b1,
                    self.weights.v_w0, self.weights.v_b0, self.weights.v_w1, self.weights.v_b1,
                    self.weights.W_s,
                    self.weights.state_w0, self.weights.state_b0, self.weights.state_w1, self.weights.state_b1,
                    self.weights.alpha_z, self.weights.lam,
                    self.weights.ro_w0, self.weights.ro_b0, self.weights.ro_w1, self.weights.ro_b1,
                    zn_d, Hn_d, vmax_d, rp_d, rd_d, chi_d,
                )
                _m3_tan_step_kernel(
                    u_d, z_d, H_d, n_dum, W, float(cfg.dt),
                    self.weights.use_metric_bandpass,
                    exp_flag,
                    self.weights.V_max_cap, self.weights.r_prol_cap, self.weights.r_death_cap, self.weights.chi_cap,
                    self.weights.eps, self.weights.gamma,
                    self.weights.q_w0, self.weights.q_b0, self.weights.q_w1, self.weights.q_b1,
                    self.weights.k_w0, self.weights.k_b0, self.weights.k_w1, self.weights.k_b1,
                    self.weights.v_w0, self.weights.v_b0, self.weights.v_w1, self.weights.v_b1,
                    self.weights.W_s,
                    self.weights.state_w0, self.weights.state_b0, self.weights.state_w1, self.weights.state_b1,
                    self.weights.alpha_z, self.weights.lam,
                    self.weights.ro_w0, self.weights.ro_b0, self.weights.ro_w1, self.weights.ro_b1,
                    zn_d, Hn_d, vmax_d, rp_d, rd_d, chi_d,
                )
        _cic_splat_fields_seq(
            x_d, w_d, m_d, u_d, vmax_d, n_dum, G_dum, 1.0,
            cfg.K_m, cfg.K_mp, cfg.V_pmax, rm_d, kc_d, kp_d, sc_d,
        )
        _pde_solve_all_seq(
            grid_d, grid_d.copy(), rm_d, gb_d, kc_d, kp_d, sc_d, rhs_d, rhs_d.copy(),
            False, 1.0, 0.0, cfg.gamma_0, cfg.rho_seal, 1.5, 1.5, 0.0625, cfg.lambda_p, 1, 1, G_dum,
        )
        _pde_prepare_bath_par(rm_d, cfg.gamma_0, cfg.rho_seal, G_dum, gb_d)
        _pde_set_dirichlet_and_rhs_par(grid_d, gb_d, sc_d, False, 1.0, 0.0625, G_dum, rhs_d)
        _pde_rb_sweep_both_par(
            grid_d, grid_d.copy(), rhs_d, rhs_d.copy(), gb_d, kc_d, kp_d,
            1.5, 1.5, 0.0625, cfg.lambda_p, G_dum, 0,
        )
        _pde_rb_sweep_both_par(
            grid_d, grid_d.copy(), rhs_d, rhs_d.copy(), gb_d, kc_d, kp_d,
            1.5, 1.5, 0.0625, cfg.lambda_p, G_dum, 1,
        )
        _position_and_biomass_seq(
            x_d, w_d, w_d, F_d, grad_d, rp_d, rd_d, chi_d, n_dum,
            cfg.dt, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, cfg.eta_deb, cfg.lambda_clr,
            x_out_d, w_out_d, d_out_d,
        )
        _position_and_biomass_par(
            x_d, w_d, w_d, F_d, grad_d, rp_d, rd_d, chi_d, n_dum,
            cfg.dt, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, cfg.eta_deb, cfg.lambda_clr,
            x_out_d, w_out_d, d_out_d,
        )
        _position_step_only_seq(
            x_d, w_d, F_d, grad_d, chi_d, n_dum,
            cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq,
            x_out_d,
        )
        _position_step_only_par(
            x_d, w_d, F_d, grad_d, chi_d, n_dum,
            cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq,
            x_out_d,
        )
        _biomass_and_debris_only_seq(
            w_d, w_d, rp_d, rd_d, n_dum,
            cfg.dt, cfg.eta_deb, cfg.lambda_clr,
            w_out_d, d_out_d,
        )
        _biomass_and_debris_only_par(
            w_d, w_d, rp_d, rd_d, n_dum,
            cfg.dt, cfg.eta_deb, cfg.lambda_clr,
            w_out_d, d_out_d,
        )

    def excise_wedge(self, theta_min: float, theta_max: float) -> int:
        """Remove active cells inside angular sector [theta_min, theta_max] around CoM and compact."""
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

        if theta_min <= theta_max:
            in_wedge = (theta >= theta_min) & (theta <= theta_max)
        else:
            # Wrap-around sector across +-pi
            in_wedge = (theta >= theta_min) | (theta <= theta_max)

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
            if len(self.last_stats.get("r_prol", [])) == n:
                for key in ("V_max", "r_prol", "r_death", "chi"):
                    self.last_stats[key] = self.last_stats[key][keep]
                self.last_stats["neg_vmax_frac"] = float(np.mean(self.last_stats["V_max"] < 0.0))
            self.last_stats["z_max_abs"] = float(np.max(np.abs(self.z[:n_new])))
        else:
            for key in ("V_max", "r_prol", "r_death", "chi"):
                self.last_stats[key] = np.zeros((0,), dtype=np.float64)
            self.last_stats["neg_vmax_frac"] = 0.0
            self.last_stats["z_max_abs"] = 0.0

        # Zero vacated tail cleanly
        self.x[n_new:n] = 0.0
        self.z[n_new:n] = 0.0
        self.H[n_new:n] = 0.0
        self.w[n_new:n] = 0.0
        self.d[n_new:n] = 0.0
        self.n_active = n_new
        self.last_stats["n_active"] = n_new
        return removed

    def get_active_slice(self) -> Dict[str, Any]:
        """Return views/slices of currently active cell arrays."""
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
    ) -> Dict[str, Any]:
        """Execute one canonical 5-stage macro-step using O(N) Cell-List + Numba parallel kernels."""
        cfg = self.cfg
        m_mech = int(cfg.M_mech)
        if m_mech < 1:
            raise ValueError(f"M_mech must be >= 1, got {cfg.M_mech}")
        dt_val = cfg.dt if dt is None else float(dt)
        dt_sub = dt_val / float(cfg.M_pde)
        G = int(cfg.G)
        dx_grid = (2.0 * cfg.L) / (G - 1)
        alpha_c = cfg.D_c * dt_sub / (dx_grid * dx_grid)
        alpha_p = cfg.D_p * dt_sub / (dx_grid * dx_grid)
        n = self.n_active
        c_ext_f = float(c_ext)
        p_ext_f = float(p_ext)

        if n > 0:
            # Stage 1: Sense & O(N) Cell-List Mechanics
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par
            forces_fn(
                self.x, self._m_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            grad_fn = _compute_grid_grad_seq if G <= 160 else _compute_grid_grad_par
            grad_fn(self.c_grid, G, dx_grid, self._grad_x_grid, self._grad_y_grid)
            gather_fn = _cic_gather_stage1_seq if n <= 2048 else _cic_gather_stage1_par
            gather_fn(
                self.x, n, G, cfg.L, self.c_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid, self._rho_loc_buf,
                self._u_buf, self._grad_c_buf,
            )

            # Stage 2: Window Shift & Cell Micro-Model
            _run_model_into(
                self._u_buf, self.z, self.H, n, dt_val, self.weights,
                self._z_next_buf, self._H_next_buf,
                self._V_max_buf, self._r_prol_buf, self._r_death_buf, self._chi_buf,
            )

            # Stage 3: Race-Free CIC Splat + Patankar-IMEX RB-GS PDE Sub-Stepping
            _cic_splat_fields_seq(
                self.x, self.w, self._m_buf, self._u_buf, self._V_max_buf,
                n, G, cfg.L, cfg.K_m, cfg.K_mp, cfg.V_pmax,
                self._rho_m_grid, self._kappa_c_grid, self._kappa_p_grid, self._s_c_neg_grid,
            )
        else:
            self._rho_m_grid.fill(0.0)
            self._kappa_c_grid.fill(0.0)
            self._kappa_p_grid.fill(0.0)
            self._s_c_neg_grid.fill(0.0)

        has_s_neg = self.weights.model_kind == "M1"
        if G <= 320:
            _pde_solve_all_seq(
                self.c_grid, self.p_grid, self._rho_m_grid, self._gamma_bath_grid,
                self._kappa_c_grid, self._kappa_p_grid, self._s_c_neg_grid,
                self._rhs_c_grid, self._rhs_p_grid,
                has_s_neg, c_ext_f, p_ext_f, cfg.gamma_0, cfg.rho_seal,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G,
            )
        else:
            _pde_prepare_bath_par(self._rho_m_grid, cfg.gamma_0, cfg.rho_seal, G, self._gamma_bath_grid)
            for _ in range(cfg.M_pde):
                _pde_set_dirichlet_and_rhs_par(
                    self.c_grid, self._gamma_bath_grid, self._s_c_neg_grid, has_s_neg,
                    c_ext_f, dt_sub, G, self._rhs_c_grid,
                )
                _pde_set_dirichlet_and_rhs_par(
                    self.p_grid, self._gamma_bath_grid, self._s_c_neg_grid, False,
                    p_ext_f, dt_sub, G, self._rhs_p_grid,
                )
                for _ in range(cfg.K_rb):
                    _pde_rb_sweep_both_par(
                        self.c_grid, self.p_grid, self._rhs_c_grid, self._rhs_p_grid,
                        self._gamma_bath_grid, self._kappa_c_grid, self._kappa_p_grid,
                        alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 0,
                    )
                    _pde_rb_sweep_both_par(
                        self.c_grid, self.p_grid, self._rhs_c_grid, self._rhs_p_grid,
                        self._gamma_bath_grid, self._kappa_c_grid, self._kappa_p_grid,
                        alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 1,
                    )

        n_new = n
        k_div = 0
        if n > 0:
            bound = cfg.L - cfg.r_eq
            # Stage 4 & 5 pre-mitosis: Position, Biomass & Debris update
            if m_mech == 1:
                pos_fn = _position_and_biomass_seq if n <= 2048 else _position_and_biomass_par
                pos_fn(
                    self.x, self.w, self.d, self._F_mech_buf, self._grad_c_buf,
                    self._r_prol_buf, self._r_death_buf, self._chi_buf,
                    n, dt_val, cfg.mu_mech, cfg.eps_g, bound, cfg.eta_deb, cfg.lambda_clr,
                    self._x_post_buf, self._w_pre_buf, self._d_next_buf,
                )
            else:
                dt_mech = dt_val / float(m_mech)
                pos_only_fn = _position_step_only_seq if n <= 2048 else _position_step_only_par
                bio_only_fn = _biomass_and_debris_only_seq if n <= 2048 else _biomass_and_debris_only_par
                forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par

                # Substep 0 reuses Stage 1's _F_mech_buf and step-initial self.x, self.w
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
                        self._x_sub_buf, self._m_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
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

            neg_vmax_frac = float(np.mean(self._V_max_buf[:n] < 0.0))

            # Stage 5: Deterministic Mitosis into [n : max_cells]
            parent_idx = np.flatnonzero(self.w[:n] >= cfg.w_div)
            n_parents = int(parent_idx.size)
            if n_parents > 0:
                # Sort descending w_pre, tie-break ascending parent index
                order = np.lexsort((parent_idx, -self.w[parent_idx]))
                sorted_parents = parent_idx[order]

                if self._auto_capacity and (n + n_parents > self.max_cells):
                    # Preserve existing state and grow buffers when auto-capacity enabled
                    old_cap = self.max_cells
                    new_cap = max(n + n_parents, int(1.25 * (n + n_parents)))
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
                    self.c_grid[:, :] = c_old
                    self.p_grid[:, :] = p_old

                n_vacant = self.max_cells - n
                k_div = min(n_parents, n_vacant)
                if n_parents > n_vacant:
                    self.slot_overflow_count += (n_parents - n_vacant)

                if k_div > 0:
                    p_sel = sorted_parents[:k_div]
                    d_sel = np.arange(n, n + k_div, dtype=np.int64)

                    grad_p = self._grad_c_buf[p_sel]
                    grad_norm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
                    u_grad = grad_p / grad_norm_p

                    angles = 2.0 * math.pi * p_sel.astype(np.float64) * GOLDEN_ANGLE_INV
                    u_golden = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
                    u_hat = np.where(grad_norm_p > 1e-6, u_grad, u_golden)

                    x_daughter = np.clip(self.x[p_sel] + 0.015 * u_hat, -bound, bound)
                    half_w = 0.5 * self.w[p_sel]

                    self.x[d_sel] = x_daughter
                    self.z[d_sel] = self.z[p_sel]
                    self.H[d_sel] = self.H[p_sel]
                    self.w[p_sel] = half_w
                    self.w[d_sel] = half_w
                    self.d[d_sel] = 0.0

                    # Align rates on daughter slots with parent rates for immediate observables
                    self._V_max_buf[d_sel] = self._V_max_buf[p_sel]
                    self._r_prol_buf[d_sel] = self._r_prol_buf[p_sel]
                    self._r_death_buf[d_sel] = self._r_death_buf[p_sel]
                    self._chi_buf[d_sel] = self._chi_buf[p_sel]

                    n_new = n + k_div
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

    @property
    def V_max(self) -> np.ndarray:
        return self.last_stats["V_max"]

    @property
    def r_prol(self) -> np.ndarray:
        return self.last_stats["r_prol"]

    @property
    def r_death(self) -> np.ndarray:
        return self.last_stats["r_death"]

    @property
    def chi(self) -> np.ndarray:
        return self.last_stats["chi"]
