"""Hexagonal Hepatic Lobule M-Matrix ADR Solver & Multi-Organ Closed-Loop Simulator.

Implements SPEC §1.3 & §1.4 of Frontier Research Phase 3a (`research_phase3a_liver_pk/`):
1. Hexagonal Hepatic Lobule Geometry & Darcy Potential Flow (`LobuleConfig`,
   `compute_lobule_geometry`, `compute_porto_central_xi`):
   6 periportal triads (PT) at regular hexagon vertices -> 1 central vein (CV)
   sink at origin, with exact inward sinusoidal velocity v = U_0 * clamp_mag(+grad phi).
2. Implicit Upwind ADR M-Matrix Solver (`solve_masked_adr_m_matrix`,
   `check_m_matrix_properties`):
   No-flux Neumann boundary isolation across `mask_hex`, upwind advection split,
   zero-RHS fast path, sequential parent -> CYP metabolite coupling (no upper clamp
   on m), unconditionally preserving c, p, m >= 0 even at Pe in [50, 5000].
3. Lobule-Cell Coupling & Patankar Biomass (`HexagonalLobuleSim`,
   `patankar_biomass_step`, masked bilinear CIC gather/gradient/splat):
   Strictly coordinate-blind sensory vector u_i = [c_i, p_i, m_i, rho_loc_i, ||grad c_i||_2]
   and unconditionally bounded Patankar biomass turnover w_i in [0, 1].
4. Multi-Organ Closed-Loop Simulator (`MultiOrganConfig`, `MultiOrganLiverPKSimulator`):
   Couples SystemicPBPK <-> HexagonalLobuleSim (PT P_in & live CYP eta_hep) <->
   Tumor Compartment (B_tumor, E_tumor) <-> Cardiac hERG/QT risk (R_cardiac) ->
   Composite Multi-Organ Therapeutic Index (TI) and unified R_cons conservation audit.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from research_phase3a_liver_pk.pbpk_liver_model import (
    DEFAULT_E_CYP_CAP,
    DEFAULT_E_Z1_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_O2_CAP,
    PBPKConfig,
    SystemicPBPK,
    compute_phase3a_conservation_residual,
)


_SQRT3_HALF = 0.5 * math.sqrt(3.0)


# ---------------------------------------------------------------------------
# 1. Geometry, Darcy Flow & M-Matrix Helpers (SPEC §1.3.1 & §1.3.2)
# ---------------------------------------------------------------------------

@dataclass
class LobuleConfig:
    """Configuration for the 2D hexagonal hepatic lobule and ADR PDE solver."""

    L: float = 1.0
    G: int = 49
    R_hex: float = 0.85
    l0_um: float = 300.0
    n_cells: int = 360
    r_pt: float = 0.14
    r_cv: float = 0.12
    pt_inlet_radius: float = 0.22
    cv_outlet_radius: float = 0.14
    U_0: float = 0.35
    v_max: float = 2.8
    D_c: float = 0.016
    D_p: float = 0.014
    D_m: float = 0.014
    gamma_pt_c: float = 25.0
    gamma_pt_p: float = 12.0
    gamma_pt_m: float = 12.0
    gamma_cv: float = 10.0
    o2_uptake_scale: float = 8.2
    cyp_kappa_scale: float = 0.10
    V_max_loc: float = 2.0
    K_m_loc: float = 1.0
    r_cut: float = 0.16
    w_init: float = 0.85
    c_portal_base: float = 1.0
    c_init: float = 0.65
    solver: str = "spsolve"
    seed: int = 0

    def __post_init__(self) -> None:
        if int(self.G) < 9:
            raise ValueError(f"Grid size G must be >= 9, got {self.G}.")
        if float(self.L) <= 0.0 or float(self.R_hex) <= 0.0 or float(self.R_hex) >= float(self.L):
            raise ValueError(f"Require 0 < R_hex < L, got R_hex={self.R_hex}, L={self.L}.")
        if int(self.n_cells) < 3:
            raise ValueError(f"n_cells must be >= 3, got {self.n_cells}.")
        if self.solver not in ("spsolve", "bicgstab"):
            raise ValueError(f"Unsupported solver={self.solver!r}; expected 'spsolve' or 'bicgstab'.")

    @property
    def dx(self) -> float:
        return 2.0 * float(self.L) / (int(self.G) - 1)


@dataclass
class LobuleGeometry:
    """Precomputed hexagonal lobule grid geometry and Darcy sinusoidal velocity field."""

    L: float
    G: int
    dx: float
    R_hex: float
    l0_um: float
    coords_1d: np.ndarray        # [G]
    X: np.ndarray                # [G, G]
    Y: np.ndarray                # [G, G]
    mask_hex: np.ndarray         # [G, G] bool
    pt_coords: np.ndarray        # [6, 2]
    cv_coord: np.ndarray         # [2]
    mask_pt: np.ndarray          # [G, G] bool
    mask_cv: np.ndarray          # [G, G] bool
    phi: np.ndarray              # [G, G]
    vx: np.ndarray               # [G, G]
    vy: np.ndarray               # [G, G]
    v_mag: np.ndarray            # [G, G]
    xi_grid: np.ndarray          # [G, G]
    mean_inward_radial_v: float
    peclet_domain_c: float


@dataclass
class ADRSolveResult:
    """Diagnostic result container for one Implicit Upwind ADR M-matrix solve."""

    field: np.ndarray
    M_csr: sp.csr_matrix
    m_matrix_props: Dict[str, Union[float, bool]]
    rel_residual: float
    abs_residual: float
    raw_min: float
    raw_max: float
    iterations: int
    converged: bool
    zero_rhs_fast_path: bool
    solve_time_ms: float
    solver_used: str


def is_inside_hexagon(
    x: Union[np.ndarray, float],
    y: Union[np.ndarray, float],
    R_hex: float = 0.85,
    tol: float = 1e-12,
) -> Union[np.ndarray, bool]:
    """Return True for points inside or on the regular hexagon with vertices at k*pi/3."""
    apothem = _SQRT3_HALF * float(R_hex) + float(tol)
    ax = np.abs(x)
    ay = np.abs(y)
    inside = (ay <= apothem) & (_SQRT3_HALF * ax + 0.5 * ay <= apothem)
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return bool(inside)
    return np.asarray(inside, dtype=bool)


def compute_porto_central_xi(
    pos: np.ndarray,
    pt_coords: np.ndarray,
    cv_coord: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute continuous porto-central coordinate xi in [0, 1] (0=PT/rim, 1=CV).

    Uses the exact hexagonal radial apothem metric anchored to the 6 PT vertices
    and central vein so concentric lobular zones Z1 (xi < 1/3), Z2 (1/3 <= xi < 2/3),
    and Z3 (xi >= 2/3) align with Halpern et al. (2017) pericentral-to-periportal rings.
    Strictly reserved for post-hoc spatial stratification & evaluation; NEVER
    passed as an input feature to any cell model.
    """
    pts = np.asarray(pos, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected pos of shape [N, 2], got {pts.shape}.")
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    cv = np.zeros((2,), dtype=np.float64) if cv_coord is None else np.asarray(cv_coord, dtype=np.float64)
    r_hex = float(np.mean(np.linalg.norm(pt_coords - cv[None, :], axis=1)))
    apothem = max(_SQRT3_HALF * r_hex, 1e-12)
    rel = pts - cv[None, :]
    ax = np.abs(rel[:, 0])
    ay = np.abs(rel[:, 1])
    h_norm = np.maximum(ay, _SQRT3_HALF * ax + 0.5 * ay) / apothem
    xi = 1.0 - np.clip(h_norm, 0.0, 1.0)
    return np.clip(xi, 0.0, 1.0)


def assign_zones_from_xi(xi: np.ndarray) -> np.ndarray:
    """Map continuous xi in [0, 1] to Zone labels {1, 2, 3}."""
    xi_arr = np.asarray(xi, dtype=np.float64)
    zones = np.full(xi_arr.shape, 2, dtype=np.int64)
    zones[xi_arr < (1.0 / 3.0)] = 1
    zones[xi_arr >= (2.0 / 3.0)] = 3
    return zones


def compute_darcy_potential_and_velocity(
    X: np.ndarray,
    Y: np.ndarray,
    mask_hex: np.ndarray,
    pt_coords: np.ndarray,
    r_pt: float = 0.14,
    r_cv: float = 0.12,
    U_0: float = 0.45,
    v_max: float = 3.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute regularized harmonic potential phi and inward Darcy flow v = U_0 * clamp(+grad phi).

    Because phi has local minima at the 6 periportal triads and a maximum at the
    central vein (0, 0), periportal-to-central sinusoidal flow follows +grad(phi).
    """
    r_pt_sq = float(r_pt) ** 2
    r_cv_sq = float(r_cv) ** 2
    r2_cv = X * X + Y * Y + r_cv_sq

    phi = -np.log(r2_cv)
    grad_x = -2.0 * X / r2_cv
    grad_y = -2.0 * Y / r2_cv

    weight = 1.0 / float(pt_coords.shape[0])
    for k in range(pt_coords.shape[0]):
        dx_k = X - pt_coords[k, 0]
        dy_k = Y - pt_coords[k, 1]
        r2_k = dx_k * dx_k + dy_k * dy_k + r_pt_sq
        phi = phi + weight * np.log(r2_k)
        grad_x = grad_x + weight * (2.0 * dx_k / r2_k)
        grad_y = grad_y + weight * (2.0 * dy_k / r2_k)

    grad_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    scale = np.where(grad_mag > float(v_max), float(v_max) / np.maximum(grad_mag, 1e-16), 1.0)
    vx = float(U_0) * grad_x * scale
    vy = float(U_0) * grad_y * scale

    vx = np.where(mask_hex, vx, 0.0)
    vy = np.where(mask_hex, vy, 0.0)
    v_mag = np.sqrt(vx * vx + vy * vy)
    return phi, vx, vy, v_mag


def compute_lobule_geometry(cfg: Optional[LobuleConfig] = None) -> LobuleGeometry:
    """Build full hexagonal hepatic lobule geometry, PT/CV masks, Darcy flow, and xi."""
    c = cfg if cfg is not None else LobuleConfig()
    G = int(c.G)
    L = float(c.L)
    dx = c.dx
    R_hex = float(c.R_hex)

    coords_1d = np.linspace(-L, L, G, dtype=np.float64)
    X, Y = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    mask_hex = is_inside_hexagon(X, Y, R_hex=R_hex)

    angles = np.arange(6, dtype=np.float64) * (math.pi / 3.0)
    pt_coords = np.stack([R_hex * np.cos(angles), R_hex * np.sin(angles)], axis=1)
    cv_coord = np.zeros((2,), dtype=np.float64)

    # Periportal triad inlet nodes (strictly inside mask_hex, guaranteeing >= 1 node per triad)
    mask_pt = np.zeros((G, G), dtype=bool)
    r_in_sq = float(c.pt_inlet_radius) ** 2
    for k in range(6):
        d2 = (X - pt_coords[k, 0]) ** 2 + (Y - pt_coords[k, 1]) ** 2
        local_pt = mask_hex & (d2 <= r_in_sq)
        if not np.any(local_pt):
            masked_d2 = np.where(mask_hex, d2, np.inf)
            idx_min = np.unravel_index(int(np.argmin(masked_d2)), (G, G))
            local_pt[idx_min] = True
        mask_pt |= local_pt

    # Central vein sink nodes (strictly inside mask_hex, guaranteeing center node)
    d2_cv = X * X + Y * Y
    mask_cv = mask_hex & (d2_cv <= float(c.cv_outlet_radius) ** 2)
    if not np.any(mask_cv):
        masked_cv = np.where(mask_hex, d2_cv, np.inf)
        idx_cv = np.unravel_index(int(np.argmin(masked_cv)), (G, G))
        mask_cv[idx_cv] = True

    phi, vx, vy, v_mag = compute_darcy_potential_and_velocity(
        X=X,
        Y=Y,
        mask_hex=mask_hex,
        pt_coords=pt_coords,
        r_pt=c.r_pt,
        r_cv=c.r_cv,
        U_0=c.U_0,
        v_max=c.v_max,
    )

    # Compute continuous porto-central xi on the grid (post-hoc visualization/analysis only)
    grid_pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    xi_grid = compute_porto_central_xi(grid_pts, pt_coords, cv_coord).reshape(G, G)

    # Verify mean inward radial velocity on lobule annulus 0.15*R_hex <= r <= 0.85*R_hex
    r_grid = np.sqrt(X * X + Y * Y)
    annulus = mask_hex & (r_grid >= 0.15 * R_hex) & (r_grid <= 0.85 * R_hex)
    if np.any(annulus):
        r_safe = np.maximum(r_grid[annulus], 1e-12)
        inward_v = -(vx[annulus] * X[annulus] + vy[annulus] * Y[annulus]) / r_safe
        mean_inward_radial_v = float(np.mean(inward_v))
    else:
        mean_inward_radial_v = 0.0

    u_char = float(np.mean(v_mag[mask_hex])) if np.any(mask_hex) else 0.0
    peclet_c = float(u_char * R_hex / max(float(c.D_c), 1e-12))

    return LobuleGeometry(
        L=L,
        G=G,
        dx=dx,
        R_hex=R_hex,
        l0_um=float(c.l0_um),
        coords_1d=coords_1d,
        X=X,
        Y=Y,
        mask_hex=mask_hex,
        pt_coords=pt_coords,
        cv_coord=cv_coord,
        mask_pt=mask_pt,
        mask_cv=mask_cv,
        phi=phi,
        vx=vx,
        vy=vy,
        v_mag=v_mag,
        xi_grid=xi_grid,
        mean_inward_radial_v=mean_inward_radial_v,
        peclet_domain_c=peclet_c,
    )


def check_m_matrix_properties(M: sp.spmatrix) -> Dict[str, Union[float, bool]]:
    """Verify Z-matrix sign pattern and strict row diagonal dominance margin >= 1.0."""
    M_csr = M.tocsr()
    if M_csr.shape[0] != M_csr.shape[1] or M_csr.shape[0] == 0:
        raise ValueError(f"M must be a non-empty square sparse matrix, got shape {M_csr.shape}.")

    diag = np.asarray(M_csr.diagonal(), dtype=np.float64)
    off = M_csr - sp.diags(diag, offsets=0, format="csr")
    off.eliminate_zeros()

    if off.nnz > 0:
        max_offdiag = float(np.max(off.data))
        abs_off_row_sum = np.asarray(np.abs(off).sum(axis=1), dtype=np.float64).ravel()
    else:
        max_offdiag = 0.0
        abs_off_row_sum = np.zeros_like(diag)

    min_diag = float(np.min(diag))
    row_margins = diag - abs_off_row_sum
    min_row_margin = float(np.min(row_margins))

    is_m = bool(
        np.all(np.isfinite(diag))
        and np.all(np.isfinite(off.data))
        and (min_diag >= 1.0 - 1e-12)
        and (max_offdiag <= 0.0)
        and (min_row_margin >= 1.0 - 1e-12)
    )
    return {
        "is_m_matrix": is_m,
        "min_diag": min_diag,
        "max_offdiag": max_offdiag,
        "min_row_margin": min_row_margin,
    }


def _validate_grid_array(
    val: Union[float, np.ndarray],
    shape: Tuple[int, int],
    name: str,
    require_nonneg: bool = True,
) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(val, dtype=np.float64), shape).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite everywhere.")
    if require_nonneg and np.any(arr < 0.0):
        raise ValueError(f"{name} must be >= 0 everywhere, got min={float(np.min(arr))}.")
    return arr


def assemble_masked_adr_m_matrix(
    f_prev: np.ndarray,
    vx: Union[float, np.ndarray],
    vy: Union[float, np.ndarray],
    D: Union[float, np.ndarray],
    kappa: Union[float, np.ndarray],
    gamma: Union[float, np.ndarray],
    f_in: Union[float, np.ndarray],
    source: Union[float, np.ndarray],
    mask_hex: np.ndarray,
    dt: float,
    dx: float,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Assemble sparse CSR Implicit Upwind ADR M-matrix with hexagonal no-flux mask isolation.

    Only edges whose endpoints both belong to ``mask_hex`` are coupled (no-flux Neumann
    isolation across the hexagonal boundary). Exterior nodes outside ``mask_hex`` are
    decoupled: ``A_ii = 1, A_ij = 0 (j != i), b_i = 0``.
    """
    f_arr = np.asarray(f_prev, dtype=np.float64)
    if f_arr.ndim != 2:
        raise ValueError(f"Expected 2D f_prev, got shape {f_arr.shape}.")
    shape = f_arr.shape
    G0, G1 = shape
    if G0 < 2 or G1 < 2:
        raise ValueError(f"Grid dimensions must be >= 2, got {shape}.")
    if not np.all(np.isfinite(f_arr)) or np.any(f_arr < 0.0):
        raise ValueError("f_prev must be finite and >= 0 everywhere.")

    mask = np.asarray(mask_hex, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"mask_hex shape {mask.shape} != f_prev shape {shape}.")

    dt_f = float(dt)
    dx_f = float(dx)
    if not math.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt!r}.")
    if not math.isfinite(dx_f) or dx_f <= 0.0:
        raise ValueError(f"dx must be finite and > 0, got {dx!r}.")

    vx_arr = _validate_grid_array(vx, shape, "vx", require_nonneg=False)
    vy_arr = _validate_grid_array(vy, shape, "vy", require_nonneg=False)
    D_arr = _validate_grid_array(D, shape, "D", require_nonneg=True)
    kappa_arr = _validate_grid_array(kappa, shape, "kappa", require_nonneg=True)
    gamma_arr = _validate_grid_array(gamma, shape, "gamma", require_nonneg=True)
    f_in_arr = _validate_grid_array(f_in, shape, "f_in", require_nonneg=True)
    src_arr = _validate_grid_array(source, shape, "source", require_nonneg=True)

    # Zero out exterior inactive nodes cleanly
    kappa_m = np.where(mask, kappa_arr, 0.0)
    gamma_m = np.where(mask, gamma_arr, 0.0)
    f_in_m = np.where(mask, f_in_arr, 0.0)
    src_m = np.where(mask, src_arr, 0.0)
    f_m = np.where(mask, f_arr, 0.0)

    diag = np.where(mask, 1.0 + dt_f * (kappa_m + gamma_m), 1.0)
    rhs = np.where(mask, f_m + dt_f * (gamma_m * f_in_m + src_m), 0.0)

    inv_dx = dt_f / dx_f
    inv_dx2 = dt_f / (dx_f * dx_f)

    n_total = G0 * G1
    node_ids = np.arange(n_total, dtype=np.int64).reshape(shape)
    rows_list = [node_ids.ravel()]
    cols_list = [node_ids.ravel()]
    vals_list = [diag.ravel().copy()]  # placeholder replaced after neighbor accumulation

    vel_axes = (vx_arr, vy_arr)
    for axis in (0, 1):
        n_ax = shape[axis]
        sl_lo = [slice(None), slice(None)]
        sl_hi = [slice(None), slice(None)]
        sl_lo[axis] = slice(0, n_ax - 1)
        sl_hi[axis] = slice(1, n_ax)
        t_lo = tuple(sl_lo)
        t_hi = tuple(sl_hi)

        edge_active = mask[t_lo] & mask[t_hi]
        d_face = 0.5 * (D_arr[t_lo] + D_arr[t_hi]) * inv_dx2
        u_ax = vel_axes[axis]
        u_pos = np.maximum(u_ax, 0.0) * inv_dx
        u_neg = np.maximum(-u_ax, 0.0) * inv_dx

        # hi (i+1) receives from lo (i) when u >= 0 at hi, plus symmetric diffusion
        w_hi_to_lo = np.where(edge_active, d_face + u_pos[t_hi], 0.0)
        diag[t_hi] += w_hi_to_lo

        # lo (i) receives from hi (i+1) when u < 0 at lo, plus symmetric diffusion
        w_lo_to_hi = np.where(edge_active, d_face + u_neg[t_lo], 0.0)
        diag[t_lo] += w_lo_to_hi

        ids_lo = node_ids[t_lo].ravel()
        ids_hi = node_ids[t_hi].ravel()

        w_m_flat = w_hi_to_lo.ravel()
        nz_m = w_m_flat > 0.0
        if np.any(nz_m):
            rows_list.append(ids_hi[nz_m])
            cols_list.append(ids_lo[nz_m])
            vals_list.append(-w_m_flat[nz_m])

        w_p_flat = w_lo_to_hi.ravel()
        nz_p = w_p_flat > 0.0
        if np.any(nz_p):
            rows_list.append(ids_lo[nz_p])
            cols_list.append(ids_hi[nz_p])
            vals_list.append(-w_p_flat[nz_p])

    vals_list[0] = diag.ravel()
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    M_csr = sp.coo_matrix((vals, (rows, cols)), shape=(n_total, n_total), dtype=np.float64).tocsr()
    return M_csr, rhs.ravel().copy()


def solve_masked_adr_m_matrix(
    f_prev: np.ndarray,
    vx: Union[float, np.ndarray],
    vy: Union[float, np.ndarray],
    D: Union[float, np.ndarray],
    kappa: Union[float, np.ndarray],
    gamma: Union[float, np.ndarray],
    f_in: Union[float, np.ndarray],
    source: Union[float, np.ndarray],
    mask_hex: np.ndarray,
    dt: float,
    dx: float,
    solver: str = "spsolve",
    rtol: float = 1e-12,
    atol: float = 1e-13,
    maxiter: int = 2000,
) -> ADRSolveResult:
    """Solve Implicit Upwind ADR M-matrix system on hexagonal mask with zero-RHS fast path."""
    if solver not in ("spsolve", "bicgstab"):
        raise ValueError(f"Unsupported solver={solver!r}; expected 'spsolve' or 'bicgstab'.")

    t0 = time.perf_counter()
    f_arr = np.asarray(f_prev, dtype=np.float64)
    shape = f_arr.shape
    mask = np.asarray(mask_hex, dtype=bool)

    M_csr, b = assemble_masked_adr_m_matrix(
        f_prev=f_arr,
        vx=vx,
        vy=vy,
        D=D,
        kappa=kappa,
        gamma=gamma,
        f_in=f_in,
        source=source,
        mask_hex=mask,
        dt=dt,
        dx=dx,
    )
    m_props = check_m_matrix_properties(M_csr)

    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ADRSolveResult(
            field=np.zeros(shape, dtype=np.float64),
            M_csr=M_csr,
            m_matrix_props=m_props,
            rel_residual=0.0,
            abs_residual=0.0,
            raw_min=0.0,
            raw_max=0.0,
            iterations=0,
            converged=True,
            zero_rhs_fast_path=True,
            solve_time_ms=elapsed_ms,
            solver_used="zero_rhs_fast_path",
        )

    denom = max(b_norm, 1e-12)
    solver_used = solver
    iters = 1
    x_raw: np.ndarray

    if solver == "bicgstab":
        try:
            ilu = spla.spilu(
                M_csr.tocsc(),
                drop_tol=1e-4,
                fill_factor=10,
                permc_spec="NATURAL",
            )
            precond = spla.LinearOperator(M_csr.shape, matvec=ilu.solve, dtype=np.float64)
            it_count = 0

            def _cb(_xk: np.ndarray) -> None:
                nonlocal it_count
                it_count += 1

            x0 = np.where(mask, f_arr, 0.0).ravel()
            x_cand, info = spla.bicgstab(
                M_csr,
                b,
                x0=x0,
                rtol=rtol,
                atol=atol,
                maxiter=maxiter,
                M=precond,
                callback=_cb,
            )
            x_cand = np.asarray(x_cand, dtype=np.float64)
            cand_rel = float(np.linalg.norm(M_csr @ x_cand - b)) / denom
            if info == 0 and np.all(np.isfinite(x_cand)) and cand_rel < 1e-9 and float(np.min(x_cand)) >= -1e-12:
                x_raw = x_cand
                iters = max(it_count, 1)
            else:
                x_raw = np.asarray(spla.spsolve(M_csr, b), dtype=np.float64)
                solver_used = "bicgstab->spsolve"
                iters = max(it_count, 1)
        except RuntimeError:
            x_raw = np.asarray(spla.spsolve(M_csr, b), dtype=np.float64)
            solver_used = "bicgstab->spsolve"
            iters = 1
    else:
        x_raw = np.asarray(spla.spsolve(M_csr, b), dtype=np.float64)
        iters = 1

    raw_min = float(np.min(x_raw))
    raw_max = float(np.max(x_raw))

    # Guard against tiny IEEE-754 negative roundoff (e.g. -1e-18) while flagging real undershoots
    if raw_min < -1e-11:
        x_clean = x_raw
        converged = False
    else:
        x_clean = np.maximum(x_raw, 0.0)
        converged = True

    field = np.where(mask, x_clean.reshape(shape), 0.0)
    abs_res = float(np.linalg.norm(M_csr @ field.ravel() - b))
    rel_res = abs_res / denom
    converged = bool(converged and np.all(np.isfinite(field)) and (rel_res < 1e-9))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ADRSolveResult(
        field=field,
        M_csr=M_csr,
        m_matrix_props=m_props,
        rel_residual=rel_res,
        abs_residual=abs_res,
        raw_min=raw_min,
        raw_max=raw_max,
        iterations=iters,
        converged=converged,
        zero_rhs_fast_path=False,
        solve_time_ms=elapsed_ms,
        solver_used=solver_used,
    )


# ---------------------------------------------------------------------------
# 2. Masked Bilinear CIC Gather / Gradient / Splat & Patankar Biomass (SPEC §1.3.3)
# ---------------------------------------------------------------------------

def _cic_indices_and_weights_np(
    pos: np.ndarray,
    G: int,
    L: float,
    mask_hex: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute bilinear CIC indices and mask-normalized weights for ``pos [N, 2]``."""
    dx = 2.0 * float(L) / (G - 1)
    gx = np.clip((pos[:, 0] + float(L)) / dx, 0.0, float(G - 1))
    gy = np.clip((pos[:, 1] + float(L)) / dx, 0.0, float(G - 1))

    i0 = np.clip(np.floor(gx).astype(np.int64), 0, G - 2)
    j0 = np.clip(np.floor(gy).astype(np.int64), 0, G - 2)

    fx = np.clip(gx - i0, 0.0, 1.0)
    fy = np.clip(gy - j0, 0.0, 1.0)
    omx = 1.0 - fx
    omy = 1.0 - fy

    a00 = omx * omy
    a10 = fx * omy
    a01 = omx * fy
    a11 = fx * fy

    if mask_hex is not None:
        m00 = mask_hex[i0, j0].astype(np.float64)
        m10 = mask_hex[i0 + 1, j0].astype(np.float64)
        m01 = mask_hex[i0, j0 + 1].astype(np.float64)
        m11 = mask_hex[i0 + 1, j0 + 1].astype(np.float64)
        w00 = a00 * m00
        w10 = a10 * m10
        w01 = a01 * m01
        w11 = a11 * m11
        w_sum = w00 + w10 + w01 + w11
        valid = w_sum > 1e-12
        inv_sum = np.where(valid, 1.0 / np.maximum(w_sum, 1e-12), 0.0)
        a00 = np.where(valid, w00 * inv_sum, a00)
        a10 = np.where(valid, w10 * inv_sum, a10)
        a01 = np.where(valid, w01 * inv_sum, a01)
        a11 = np.where(valid, w11 * inv_sum, a11)

    return i0, j0, a00, a10, a01, a11


def cic_gather_masked(
    field: np.ndarray,
    pos: np.ndarray,
    L: float,
    mask_hex: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bilinear CIC gather of ``field [G, G]`` at ``pos [N, 2]`` respecting ``mask_hex``."""
    pts = np.asarray(pos, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    fld = np.asarray(field, dtype=np.float64)
    G = fld.shape[0]
    i0, j0, a00, a10, a01, a11 = _cic_indices_and_weights_np(pts, G, L, mask_hex=mask_hex)
    return (
        a00 * fld[i0, j0]
        + a10 * fld[i0 + 1, j0]
        + a01 * fld[i0, j0 + 1]
        + a11 * fld[i0 + 1, j0 + 1]
    )


def cic_gradient_norm_masked(
    field: np.ndarray,
    pos: np.ndarray,
    L: float,
    mask_hex: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute masked finite-difference gradient norm ``||grad f||_2`` via CIC gather."""
    pts = np.asarray(pos, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    fld = np.asarray(field, dtype=np.float64)
    G = fld.shape[0]
    dx = 2.0 * float(L) / (G - 1)

    if mask_hex is None:
        grad_x, grad_y = np.gradient(fld, dx, dx)
    else:
        mask = np.asarray(mask_hex, dtype=bool)
        grad_x = np.zeros_like(fld)
        grad_y = np.zeros_like(fld)

        # X derivatives along axis 0 inside mask_hex
        both_x = mask[2:, :] & mask[1:-1, :] & mask[:-2, :]
        fwd_x = mask[2:, :] & mask[1:-1, :] & (~mask[:-2, :])
        bwd_x = (~mask[2:, :]) & mask[1:-1, :] & mask[:-2, :]
        gx_int = np.zeros((G - 2, G), dtype=np.float64)
        gx_int = np.where(both_x, (fld[2:, :] - fld[:-2, :]) / (2.0 * dx), gx_int)
        gx_int = np.where(fwd_x, (fld[2:, :] - fld[1:-1, :]) / dx, gx_int)
        gx_int = np.where(bwd_x, (fld[1:-1, :] - fld[:-2, :]) / dx, gx_int)
        grad_x[1:-1, :] = gx_int
        top_x = mask[0, :] & mask[1, :]
        bot_x = mask[G - 1, :] & mask[G - 2, :]
        grad_x[0, :] = np.where(top_x, (fld[1, :] - fld[0, :]) / dx, 0.0)
        grad_x[G - 1, :] = np.where(bot_x, (fld[G - 1, :] - fld[G - 2, :]) / dx, 0.0)

        # Y derivatives along axis 1 inside mask_hex
        both_y = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
        fwd_y = mask[:, 2:] & mask[:, 1:-1] & (~mask[:, :-2])
        bwd_y = (~mask[:, 2:]) & mask[:, 1:-1] & mask[:, :-2]
        gy_int = np.zeros((G, G - 2), dtype=np.float64)
        gy_int = np.where(both_y, (fld[:, 2:] - fld[:, :-2]) / (2.0 * dx), gy_int)
        gy_int = np.where(fwd_y, (fld[:, 2:] - fld[:, 1:-1]) / dx, gy_int)
        gy_int = np.where(bwd_y, (fld[:, 1:-1] - fld[:, :-2]) / dx, gy_int)
        grad_y[:, 1:-1] = gy_int
        left_y = mask[:, 0] & mask[:, 1]
        right_y = mask[:, G - 1] & mask[:, G - 2]
        grad_y[:, 0] = np.where(left_y, (fld[:, 1] - fld[:, 0]) / dx, 0.0)
        grad_y[:, G - 1] = np.where(right_y, (fld[:, G - 1] - fld[:, G - 2]) / dx, 0.0)

    gx_p = cic_gather_masked(grad_x, pts, L, mask_hex=mask_hex)
    gy_p = cic_gather_masked(grad_y, pts, L, mask_hex=mask_hex)
    return np.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-16)


def cic_splat_masked(
    pos: np.ndarray,
    values: np.ndarray,
    G: int,
    L: float,
    mask_hex: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bilinear CIC splat of scalar ``values [N]`` onto ``[G, G]`` areal density inside ``mask_hex``."""
    pts = np.asarray(pos, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((G, G), dtype=np.float64)
    if vals.shape != (pts.shape[0],):
        raise ValueError(f"Expected values shape ({pts.shape[0]},), got {vals.shape}.")

    dx = 2.0 * float(L) / (G - 1)
    inv_dx2 = 1.0 / (dx * dx)
    i0, j0, a00, a10, a01, a11 = _cic_indices_and_weights_np(pts, G, L, mask_hex=mask_hex)

    scaled = vals * inv_dx2
    grid = np.zeros((G, G), dtype=np.float64)
    np.add.at(grid, (i0, j0), a00 * scaled)
    np.add.at(grid, (i0 + 1, j0), a10 * scaled)
    np.add.at(grid, (i0, j0 + 1), a01 * scaled)
    np.add.at(grid, (i0 + 1, j0 + 1), a11 * scaled)
    if mask_hex is not None:
        grid = np.where(mask_hex, grid, 0.0)
    return grid


def compute_local_crowding(
    pos: np.ndarray,
    w: np.ndarray,
    r_cut: float = 0.16,
) -> np.ndarray:
    """Compute local hepatocyte crowding cue ``rho_loc`` from pairwise cell-cell distances."""
    pts = np.asarray(pos, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    N = pts.shape[0]
    if N == 0:
        return np.zeros((0,), dtype=np.float64)

    disp = pts[:, None, :] - pts[None, :, :]
    r = np.sqrt(np.sum(disp * disp, axis=-1) + 1e-16)
    rc = float(r_cut)
    in_range = (r < rc) & (~np.eye(N, dtype=bool))
    weight_ij = np.where(in_range, (1.0 - r / rc) ** 2, 0.0)
    rho_loc = (weight_ij @ w_arr) / 6.0
    return np.maximum(rho_loc, 0.0)


def patankar_biomass_step(
    w: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Unconditionally bounded Patankar biomass turnover preserving ``w_next in [0, 1]``.

    ``w_next = w * (1 + dt * r_prol) / (1 + dt * (r_prol * w + r_death))``.
    """
    dt_f = float(dt)
    if not math.isfinite(dt_f) or dt_f < 0.0:
        raise ValueError(f"dt must be finite and >= 0, got {dt!r}.")
    w_arr = np.clip(np.asarray(w, dtype=np.float64), 0.0, 1.0)
    rp = np.maximum(np.asarray(r_prol, dtype=np.float64), 0.0)
    rd = np.maximum(np.asarray(r_death, dtype=np.float64), 0.0)
    num = w_arr * (1.0 + dt_f * rp)
    den = 1.0 + dt_f * (rp * w_arr + rd)
    return np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)


def seed_hepatocytes_in_hexagon(
    n_cells: int,
    R_hex: float = 0.85,
    r_cv_lumen: float = 0.06,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically seed ``n_cells`` hepatocytes uniformly across the hexagonal lobule."""
    n_target = int(n_cells)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    rng = np.random.default_rng(int(seed))
    r_outer = float(R_hex) * 0.95
    r_inner = float(r_cv_lumen)

    # Generate Vogel spiral over the full [r_inner, r_outer] disk, filter to hexagon,
    # and subsample uniformly across radius so all 3 zones span the entire lobule.
    k_total = max(int(math.ceil(n_target * 1.45)), n_target + 32)
    while True:
        pts = []
        for idx in range(k_total):
            frac = (idx + 0.5) / k_total
            r = math.sqrt(r_inner * r_inner + frac * (r_outer * r_outer - r_inner * r_inner))
            theta = idx * golden_angle + float(rng.uniform(-0.015, 0.015))
            x = r * math.cos(theta)
            y = r * math.sin(theta)
            if is_inside_hexagon(x, y, R_hex=R_hex * 0.96, tol=0.0):
                pts.append((x, y))
        if len(pts) >= n_target:
            break
        k_total = int(k_total * 1.5)

    pts_arr = np.asarray(pts, dtype=np.float64)
    sel_idx = np.linspace(0, len(pts_arr) - 1, n_target, dtype=np.int64)
    return pts_arr[sel_idx]


# ---------------------------------------------------------------------------
# 3. Hexagonal Lobule Simulator (SPEC §1.3)
# ---------------------------------------------------------------------------

class HexagonalLobuleSim:
    """Perfused Hexagonal Hepatic Lobule Simulator with 3-Zone Metabolic Zonation.

    Couples the 6-PT -> 1-CV Darcy potential flow and Implicit Upwind ADR M-matrix
    PDE solver (for O2 ``c``, parent drug ``p``, and toxic metabolite ``m``) with
    strictly coordinate-blind cell micro-models and Patankar biomass turnover.
    """

    def __init__(
        self,
        cfg: Optional[LobuleConfig] = None,
        cell_model: Optional[torch.nn.Module] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else LobuleConfig()
        self.geom = compute_lobule_geometry(self.cfg)
        self.cell_model = cell_model
        self.reset(cell_model=cell_model, seed=self.cfg.seed)

    def reset(
        self,
        cell_model: Optional[torch.nn.Module] = None,
        seed: Optional[int] = None,
        c_init: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Reset hepatocyte positions, biomass, latent states, and PDE grids."""
        if cell_model is not None:
            self.cell_model = cell_model
        use_seed = self.cfg.seed if seed is None else int(seed)
        c0 = self.cfg.c_init if c_init is None else float(c_init)

        self.pos = seed_hepatocytes_in_hexagon(
            n_cells=self.cfg.n_cells,
            R_hex=self.cfg.R_hex,
            r_cv_lumen=max(0.05, 0.5 * self.cfg.cv_outlet_radius),
            seed=use_seed,
        )
        # Post-hoc stratification coordinates ONLY (never fed to cell_model!)
        self.xi = compute_porto_central_xi(self.pos, self.geom.pt_coords, self.geom.cv_coord)
        self.zones = assign_zones_from_xi(self.xi)

        self.w0 = np.full((self.cfg.n_cells,), float(self.cfg.w_init), dtype=np.float64)
        self.w = self.w0.copy()

        self.c_grid = np.where(self.geom.mask_hex, c0, 0.0).astype(np.float64)
        self.p_grid = np.zeros((self.cfg.G, self.cfg.G), dtype=np.float64)
        self.m_grid = np.zeros((self.cfg.G, self.cfg.G), dtype=np.float64)
        self.t = 0.0

        self.z: Optional[torch.Tensor] = None
        self.H: Optional[torch.Tensor] = None
        self._init_cell_latent()
        self.baseline_cyp_mass: Optional[float] = None
        self.last_readouts: Optional[Dict[str, np.ndarray]] = None
        self.last_matrices: Optional[Dict[str, sp.csr_matrix]] = None
        return self.get_zone_metrics()

    def _init_cell_latent(self) -> None:
        if self.cell_model is None:
            self.z = None
            self.H = None
            return
        u0 = self.sense_local_inputs()
        u0_t = torch.from_numpy(u0).to(dtype=torch.float32)
        self.z, self.H = self.cell_model.init_state(self.cfg.n_cells, u_init=u0_t)

    def sense_local_inputs(self) -> np.ndarray:
        """Gather strictly coordinate-blind ``u_i = [c_i, p_i, m_i, rho_loc_i, ||grad c_i||_2]``."""
        c_i = cic_gather_masked(self.c_grid, self.pos, self.cfg.L, self.geom.mask_hex)
        p_i = cic_gather_masked(self.p_grid, self.pos, self.cfg.L, self.geom.mask_hex)
        m_i = cic_gather_masked(self.m_grid, self.pos, self.cfg.L, self.geom.mask_hex)
        rho_i = compute_local_crowding(self.pos, self.w, r_cut=self.cfg.r_cut)
        grad_c_i = cic_gradient_norm_masked(self.c_grid, self.pos, self.cfg.L, self.geom.mask_hex)
        return np.stack([c_i, p_i, m_i, rho_i, grad_c_i], axis=-1).astype(np.float64)

    def _eval_cell_model(
        self,
        u_np: np.ndarray,
        dt: float,
        cell_model: Optional[torch.nn.Module] = None,
        update_latent: bool = True,
    ) -> Dict[str, np.ndarray]:
        model = cell_model if cell_model is not None else self.cell_model
        if model is None:
            raise ValueError("No cell_model provided to HexagonalLobuleSim.")
        if self.z is None or self.H is None:
            u0_t = torch.from_numpy(u_np).to(dtype=torch.float32)
            self.z, self.H = model.init_state(self.cfg.n_cells, u_init=u0_t)

        first_param = next(model.parameters())
        dev = first_param.device
        dtp = first_param.dtype
        u_t = torch.from_numpy(u_np).to(device=dev, dtype=dtp)
        z_in = self.z.to(device=dev, dtype=dtp)
        H_in = self.H.to(device=dev, dtype=dtp)

        with torch.no_grad():
            z_next, H_next, out = model.forward_step(u_t, z_in, H_in, float(dt))

        if update_latent:
            self.z = z_next.detach()
            self.H = H_next.detach()

        return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in out.items()}

    def step(
        self,
        dt: float = 0.25,
        P_in: float = 0.0,
        c_portal: Optional[float] = None,
        m_in: float = 0.0,
        cell_model: Optional[torch.nn.Module] = None,
        update_biomass: bool = True,
        solver: Optional[str] = None,
        D_override: Optional[Tuple[float, float, float]] = None,
        U_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Advance lobule cell states, biomass, and (c, p, m) ADR fields by ``dt``."""
        dt_f = float(dt)
        if not math.isfinite(dt_f) or dt_f <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}.")
        p_in_f = float(P_in)
        m_in_f = float(m_in)
        c_in_f = self.cfg.c_portal_base if c_portal is None else float(c_portal)
        if p_in_f < 0.0 or m_in_f < 0.0 or c_in_f < 0.0:
            raise ValueError("Inlet concentrations c_portal, P_in, m_in must be >= 0.")

        use_solver = self.cfg.solver if solver is None else str(solver)
        D_c = self.cfg.D_c if D_override is None else float(D_override[0])
        D_p = self.cfg.D_p if D_override is None else float(D_override[1])
        D_m = self.cfg.D_m if D_override is None else float(D_override[2])
        vx = self.geom.vx * float(U_scale)
        vy = self.geom.vy * float(U_scale)

        # 1. Sense strictly coordinate-blind microenvironmental cues u_i
        u_np = self.sense_local_inputs()
        p_cell = u_np[:, 1]

        # 2. Evaluate cell micro-model (strictly coordinate-blind)
        readouts = self._eval_cell_model(u_np, dt=dt_f, cell_model=cell_model, update_latent=True)

        V_O2 = np.clip(readouts["V_O2"], 0.0, DEFAULT_V_O2_CAP)
        e_CYP = np.clip(readouts["e_CYP"], 0.0, DEFAULT_E_CYP_CAP)
        r_death = np.clip(readouts["r_death"], 0.0, DEFAULT_R_DEATH_CAP)
        r_prol = np.clip(readouts["r_prol"], 0.0, DEFAULT_R_PROL_CAP)

        if self.baseline_cyp_mass is None:
            self.baseline_cyp_mass = max(float(np.sum(self.w * e_CYP)), 1e-8)

        # 3. Patankar biomass turnover w_i in [0, 1]
        if update_biomass:
            self.w = patankar_biomass_step(self.w, r_prol=r_prol, r_death=r_death, dt=dt_f)

        # 4. Bilinear CIC splat of metabolic sinks inside mask_hex
        o2_cell_sink = self.cfg.o2_uptake_scale * self.w * V_O2
        kappa_c = cic_splat_masked(self.pos, o2_cell_sink, self.cfg.G, self.cfg.L, self.geom.mask_hex)

        mm_parent = self.cfg.V_max_loc / (self.cfg.K_m_loc + np.maximum(p_cell, 0.0))
        cyp_cell_sink = self.cfg.cyp_kappa_scale * self.w * e_CYP * mm_parent
        kappa_p = cic_splat_masked(self.pos, cyp_cell_sink, self.cfg.G, self.cfg.L, self.geom.mask_hex)

        # PT / CV Robin-like coupling gamma & inlet values
        gamma_c = np.where(self.geom.mask_pt, self.cfg.gamma_pt_c, 0.0) + np.where(
            self.geom.mask_cv, self.cfg.gamma_cv, 0.0
        )
        f_in_c = np.where(self.geom.mask_pt, c_in_f, 0.0)

        gamma_p = np.where(self.geom.mask_pt, self.cfg.gamma_pt_p, 0.0) + np.where(
            self.geom.mask_cv, self.cfg.gamma_cv, 0.0
        )
        f_in_p = np.where(self.geom.mask_pt, p_in_f, 0.0)

        gamma_m = np.where(self.geom.mask_pt, self.cfg.gamma_pt_m, 0.0) + np.where(
            self.geom.mask_cv, self.cfg.gamma_cv, 0.0
        )
        f_in_m = np.where(self.geom.mask_pt, m_in_f, 0.0)

        zero_src = np.zeros_like(self.c_grid)

        # 5. Solve O2 (c) and Parent Drug (p) via Implicit Upwind M-matrix solver
        res_c = solve_masked_adr_m_matrix(
            f_prev=self.c_grid,
            vx=vx,
            vy=vy,
            D=D_c,
            kappa=kappa_c,
            gamma=gamma_c,
            f_in=f_in_c,
            source=zero_src,
            mask_hex=self.geom.mask_hex,
            dt=dt_f,
            dx=self.cfg.dx,
            solver=use_solver,
        )
        res_p = solve_masked_adr_m_matrix(
            f_prev=self.p_grid,
            vx=vx,
            vy=vy,
            D=D_p,
            kappa=kappa_p,
            gamma=gamma_p,
            f_in=f_in_p,
            source=zero_src,
            mask_hex=self.geom.mask_hex,
            dt=dt_f,
            dx=self.cfg.dx,
            solver=use_solver,
        )

        # 6. Post-solve hepatic CYP metabolite source S_m = kappa_p * p^{n+1} >= 0 (NO upper clamp!)
        S_m = np.maximum(kappa_p * res_p.field, 0.0)
        res_m = solve_masked_adr_m_matrix(
            f_prev=self.m_grid,
            vx=vx,
            vy=vy,
            D=D_m,
            kappa=zero_src,
            gamma=gamma_m,
            f_in=f_in_m,
            source=S_m,
            mask_hex=self.geom.mask_hex,
            dt=dt_f,
            dx=self.cfg.dx,
            solver=use_solver,
        )

        self.c_grid = res_c.field
        self.p_grid = res_p.field
        self.m_grid = res_m.field
        self.t = float(self.t + dt_f)
        self.last_readouts = readouts
        self.last_matrices = {"M_c": res_c.M_csr, "M_p": res_p.M_csr, "M_m": res_m.M_csr}

        zone_metrics = self.get_zone_metrics(readouts=readouts, u_np=u_np)
        eta_hep = self.compute_eta_hep(e_CYP)

        return {
            "t": self.t,
            "u": u_np,
            "readouts": readouts,
            "w": self.w.copy(),
            "eta_hep": eta_hep,
            "zone_metrics": zone_metrics,
            "solve_c": res_c,
            "solve_p": res_p,
            "solve_m": res_m,
            "M_matrices": self.last_matrices,
        }

    def equilibrate(
        self,
        n_steps: int = 12,
        dt: float = 0.25,
        c_portal: Optional[float] = None,
        cell_model: Optional[torch.nn.Module] = None,
        update_biomass: bool = False,
    ) -> Dict[str, Any]:
        """Equilibrate lobule O2 and cell latent zonation states under drug-free perfusion."""
        last_snap: Dict[str, Any] = {}
        for _ in range(int(n_steps)):
            last_snap = self.step(
                dt=dt,
                P_in=0.0,
                c_portal=c_portal,
                m_in=0.0,
                cell_model=cell_model,
                update_biomass=update_biomass,
            )
        # Re-anchor baseline CYP capacity at the equilibrated healthy state
        if last_snap:
            e_cyp = last_snap["readouts"]["e_CYP"]
            self.w0 = self.w.copy()
            self.baseline_cyp_mass = max(float(np.sum(self.w * e_cyp)), 1e-8)
            last_snap["eta_hep"] = 1.0
        return last_snap

    def compute_eta_hep(self, e_CYP: Optional[np.ndarray] = None) -> float:
        """Compute live CYP hepatic capacity factor eta_hep in [0.05, 1.50] (SPEC §1.4)."""
        if e_CYP is None:
            if self.last_readouts is not None:
                e_cyp = self.last_readouts["e_CYP"]
            else:
                return 1.0
        else:
            e_cyp = np.asarray(e_CYP, dtype=np.float64)
        base = self.baseline_cyp_mass if self.baseline_cyp_mass is not None else max(float(np.sum(self.w0 * e_cyp)), 1e-8)
        ratio = float(np.sum(self.w * e_cyp)) / max(float(base), 1e-8)
        return float(np.clip(ratio, 0.05, 1.50))

    def get_zone_metrics(
        self,
        readouts: Optional[Dict[str, np.ndarray]] = None,
        u_np: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute post-hoc Zone-1 / Zone-2 / Zone-3 stratified readouts and viabilities."""
        u_curr = self.sense_local_inputs() if u_np is None else u_np
        viab_cell = np.clip(self.w / np.maximum(self.w0, 1e-8), 0.0, 1.0)

        out: Dict[str, float] = {
            "viability_all": float(np.mean(viab_cell)),
            "c_mean_all": float(np.mean(u_curr[:, 0])),
            "p_mean_all": float(np.mean(u_curr[:, 1])),
            "m_mean_all": float(np.mean(u_curr[:, 2])),
        }
        ro = readouts if readouts is not None else self.last_readouts

        for z_idx in (1, 2, 3):
            z_mask = self.zones == z_idx
            prefix = f"Z{z_idx}"
            if np.any(z_mask):
                out[f"{prefix}_count"] = float(np.sum(z_mask))
                out[f"{prefix}_viability"] = float(np.mean(viab_cell[z_mask]))
                out[f"{prefix}_c"] = float(np.mean(u_curr[z_mask, 0]))
                out[f"{prefix}_p"] = float(np.mean(u_curr[z_mask, 1]))
                out[f"{prefix}_m"] = float(np.mean(u_curr[z_mask, 2]))
                if ro is not None:
                    out[f"{prefix}_V_O2"] = float(np.mean(ro["V_O2"][z_mask]))
                    out[f"{prefix}_e_Z1"] = float(np.mean(ro["e_Z1"][z_mask]))
                    out[f"{prefix}_e_CYP"] = float(np.mean(ro["e_CYP"][z_mask]))
                    out[f"{prefix}_r_death"] = float(np.mean(ro["r_death"][z_mask]))
                    out[f"{prefix}_r_prol"] = float(np.mean(ro["r_prol"][z_mask]))
            else:
                out[f"{prefix}_count"] = 0.0
                out[f"{prefix}_viability"] = 1.0
                out[f"{prefix}_c"] = 0.0
                out[f"{prefix}_p"] = 0.0
                out[f"{prefix}_m"] = 0.0
        return out


# ---------------------------------------------------------------------------
# 4. Multi-Organ Closed-Loop Simulator & Therapeutic Index (SPEC §1.4)
# ---------------------------------------------------------------------------

@dataclass
class MultiOrganConfig:
    """Configuration for closed-loop PBPK + Lobule + Tumor + Cardiac simulator."""

    pbpk: PBPKConfig = field(default_factory=PBPKConfig)
    lobule: LobuleConfig = field(default_factory=LobuleConfig)
    pbpk_to_lobule_scale: float = 1.0

    # Tumor compartment (SPEC §1.4 exact defaults)
    r_tum_grow: float = 0.015
    B_cap: float = 1.5
    k_tum_kill: float = 0.09
    EC50_tum: float = 0.8
    B_tumor_init: float = 1.0

    # Cardiac hERG / QT prolongation (SPEC §1.4 exact defaults)
    IC50_P: float = 6.0
    IC50_M: float = 2.0
    alpha_M_cardiac: float = 1.5
    n_H: float = 1.5

    # Composite Multi-Organ Therapeutic Index (SPEC §1.4 exact defaults)
    eps_TI: float = 0.05
    w_DILI: float = 1.0
    w_cardiac: float = 1.0


class MultiOrganLiverPKSimulator:
    """Closed-loop multi-organ simulator linking Systemic PBPK, Hexagonal Lobule,
    Downstream Tumor Burden, and Off-Target Cardiac hERG/QT Safety.
    """

    def __init__(
        self,
        cfg: Optional[MultiOrganConfig] = None,
        cell_model: Optional[torch.nn.Module] = None,
        pbpk: Optional[SystemicPBPK] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else MultiOrganConfig()
        self.pbpk = pbpk if pbpk is not None else SystemicPBPK(self.cfg.pbpk)
        self.lobule = HexagonalLobuleSim(self.cfg.lobule, cell_model=cell_model)
        self.cell_model = cell_model
        self.reset(cell_model=cell_model, seed=self.cfg.lobule.seed)

    def reset(
        self,
        cell_model: Optional[torch.nn.Module] = None,
        seed: Optional[int] = None,
        equilibrate_steps: int = 8,
        equilibrate_dt: float = 0.25,
    ) -> Dict[str, Any]:
        """Reset all 4 organ compartments and optionally pre-equilibrate healthy lobule."""
        if cell_model is not None:
            self.cell_model = cell_model
        self.pbpk.reset_state()
        self.lobule.reset(cell_model=self.cell_model, seed=seed)
        self.B_tumor_0 = float(self.cfg.B_tumor_init)
        self.B_tumor = float(self.cfg.B_tumor_init)
        self.t = 0.0
        self.eta_hep = 1.0
        self.b_herg_history: list[float] = []

        if self.cell_model is not None and int(equilibrate_steps) > 0:
            self.lobule.equilibrate(
                n_steps=int(equilibrate_steps),
                dt=float(equilibrate_dt),
                cell_model=self.cell_model,
                update_biomass=False,
            )
            self.lobule.t = 0.0
        return self.get_summary_metrics()

    def compute_herg_risk_step(self, P_plasma: float, M_plasma: float) -> float:
        """Compute instantaneous cardiac hERG/QT risk ``b_hERG(t) in [0, 1)``."""
        p_pos = max(float(P_plasma), 0.0)
        m_pos = max(float(M_plasma), 0.0)
        n_h = float(self.cfg.n_H)
        term_p = (p_pos / float(self.cfg.IC50_P)) ** n_h
        term_m = (float(self.cfg.alpha_M_cardiac) * m_pos / float(self.cfg.IC50_M)) ** n_h
        num = term_p + term_m
        return float(num / (1.0 + num))

    def step_tumor(self, P_periph: float, dt: float) -> float:
        """Advance tumor burden ``B_tumor`` with unconditional positivity (SPEC §1.4)."""
        dt_f = float(dt)
        p_pos = max(float(P_periph), 0.0)
        b_curr = max(float(self.B_tumor), 0.0)
        exponent = dt_f * float(self.cfg.r_tum_grow) * (1.0 - b_curr / float(self.cfg.B_cap))
        exponent = max(min(exponent, 50.0), -50.0)
        kill_frac = p_pos / (float(self.cfg.EC50_tum) + p_pos)
        denom = 1.0 + dt_f * float(self.cfg.k_tum_kill) * kill_frac
        self.B_tumor = float(max(0.0, b_curr * math.exp(exponent) / max(denom, 1e-12)))
        return self.B_tumor

    def step(
        self,
        dt: float = 0.5,
        dose_iv: float = 0.0,
        dose_oral: float = 0.0,
        c_portal: Optional[float] = None,
        cell_model: Optional[torch.nn.Module] = None,
    ) -> Dict[str, Any]:
        """Advance coupled SystemicPBPK, HexagonalLobuleSim, Tumor, and Cardiac hERG by ``dt``."""
        dt_f = float(dt)
        if not math.isfinite(dt_f) or dt_f <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}.")

        # 1. Systemic PBPK step modulated by live lobular CYP capacity eta_hep
        pbpk_snap = self.pbpk.step(
            dt=dt_f,
            dose_iv=float(dose_iv),
            dose_oral=float(dose_oral),
            eta_hep=float(self.eta_hep),
        )
        p_plasma = float(pbpk_snap["P_plasma"])
        m_plasma = float(pbpk_snap["M_plasma"])
        p_periph = float(pbpk_snap["P_periph"])

        # 2. Hepatic Lobule step driven by plasma/portal parent concentration P_in(t)
        p_in_lobule = max(0.0, float(self.cfg.pbpk_to_lobule_scale) * p_plasma)
        lobule_snap = self.lobule.step(
            dt=dt_f,
            P_in=p_in_lobule,
            c_portal=c_portal,
            m_in=0.0,
            cell_model=cell_model,
            update_biomass=True,
        )
        self.eta_hep = float(lobule_snap["eta_hep"])

        # 3. Tumor burden efficacy step
        b_tum = self.step_tumor(P_periph=p_periph, dt=dt_f)

        # 4. Cardiac hERG/QT risk step
        b_herg = self.compute_herg_risk_step(P_plasma=p_plasma, M_plasma=m_plasma)
        self.b_herg_history.append(b_herg)
        self.t = float(self.t + dt_f)

        # 5. Per-step conservation audit (non-mutating, strictly finite)
        step_audit = compute_phase3a_conservation_residual(
            readouts=lobule_snap["readouts"],
            pbpk_state=self.pbpk,
            pbpk_mass_balance=pbpk_snap["mass_balance"],
            c_grid=self.lobule.c_grid,
            p_grid=self.lobule.p_grid,
            m_grid=self.lobule.m_grid,
            M_csr=lobule_snap["M_matrices"],
            B_tumor=np.asarray([b_tum], dtype=np.float64),
            R_cardiac=np.asarray([b_herg], dtype=np.float64),
        )

        return {
            "t": self.t,
            "pbpk": pbpk_snap,
            "lobule": lobule_snap,
            "B_tumor": b_tum,
            "b_hERG": b_herg,
            "eta_hep": self.eta_hep,
            "audit": step_audit,
        }

    def compute_therapeutic_index(self) -> Dict[str, float]:
        """Compute E_tumor, R_cardiac, DILI_injury, V_liver, V_Z3, and composite TI."""
        zm = self.lobule.get_zone_metrics()
        v_z1 = float(zm["Z1_viability"])
        v_z2 = float(zm["Z2_viability"])
        v_z3 = float(zm["Z3_viability"])
        v_liver = float(zm["viability_all"])
        dili_injury = float(np.clip(1.0 - v_z3, 0.0, 1.0))

        e_tumor = float(np.clip(1.0 - self.B_tumor / max(self.B_tumor_0, 1e-12), 0.0, 1.0))
        if self.b_herg_history:
            arr_h = np.asarray(self.b_herg_history, dtype=np.float64)
            peak_herg = float(np.max(arr_h))
            mean_herg = float(np.mean(arr_h))
            r_cardiac = float(np.clip(0.60 * peak_herg + 0.40 * mean_herg, 0.0, 1.0))
        else:
            peak_herg = 0.0
            mean_herg = 0.0
            r_cardiac = 0.0

        denom = (
            float(self.cfg.eps_TI)
            + float(self.cfg.w_DILI) * dili_injury
            + float(self.cfg.w_cardiac) * r_cardiac
        )
        ti = float((e_tumor * v_liver) / max(denom, 1e-12))

        return {
            "E_tumor": e_tumor,
            "B_tumor_final": float(self.B_tumor),
            "R_cardiac": r_cardiac,
            "peak_b_hERG": peak_herg,
            "mean_b_hERG": mean_herg,
            "V_Z1": v_z1,
            "V_Z2": v_z2,
            "V_Z3": v_z3,
            "V_liver": v_liver,
            "DILI_injury": dili_injury,
            "TI": ti,
        }

    def get_summary_metrics(self) -> Dict[str, Any]:
        ti_dict = self.compute_therapeutic_index()
        mb = self.pbpk.get_mass_balance()
        return {
            **ti_dict,
            "t": float(self.t),
            "eta_hep": float(self.eta_hep),
            "pbpk_mass_balance": mb,
            "pbpk_rel_mass_error": float(mb["rel_mass_error"]),
        }

    def rollout(
        self,
        dt: float = 0.5,
        n_steps: Optional[int] = None,
        iv_doses: Optional[Sequence[float]] = None,
        oral_doses: Optional[Sequence[float]] = None,
        c_portal: Union[float, Sequence[float], None] = None,
        cell_model: Optional[torch.nn.Module] = None,
        reset: bool = True,
        equilibrate_steps: int = 8,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run multi-step closed-loop multi-organ simulation with full trajectory & R_cons audit."""
        if reset:
            self.reset(
                cell_model=cell_model,
                seed=seed,
                equilibrate_steps=equilibrate_steps,
                equilibrate_dt=0.25,
            )

        if n_steps is None:
            if iv_doses is not None:
                steps = len(iv_doses)
            elif oral_doses is not None:
                steps = len(oral_doses)
            elif isinstance(c_portal, (list, tuple, np.ndarray)):
                steps = len(c_portal)
            else:
                raise ValueError("Must provide n_steps or a dose/c_portal sequence.")
        else:
            steps = int(n_steps)
        if steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {steps}.")

        def _resolve_seq(seq: Optional[Sequence[float]], name: str) -> np.ndarray:
            if seq is None:
                return np.zeros(steps, dtype=np.float64)
            arr = np.asarray(seq, dtype=np.float64)
            if arr.shape != (steps,):
                raise ValueError(f"{name} length {arr.shape} does not match n_steps={steps}.")
            return arr

        iv_arr = _resolve_seq(iv_doses, "iv_doses")
        oral_arr = _resolve_seq(oral_doses, "oral_doses")
        if c_portal is None:
            c_arr = np.full(steps, float(self.cfg.lobule.c_portal_base), dtype=np.float64)
        elif isinstance(c_portal, (int, float, np.floating, np.integer)):
            c_arr = np.full(steps, float(c_portal), dtype=np.float64)
        else:
            c_arr = _resolve_seq(c_portal, "c_portal")

        hist_keys = (
            "t",
            "P_plasma",
            "P_liver",
            "P_periph",
            "M_plasma",
            "M_liver",
            "M_periph",
            "B_tumor",
            "b_hERG",
            "eta_hep",
            "Z1_viability",
            "Z2_viability",
            "Z3_viability",
            "viability_all",
            "Z1_m",
            "Z3_m",
            "rel_mass_error",
        )
        history: Dict[str, list[float]] = {k: [] for k in hist_keys}
        max_r_cons = 0.0
        comp_keys = (
            "nonfinite_violation",
            "readout_bounds_violation",
            "pbpk_positivity_violation",
            "pbpk_mass_balance_violation",
            "pde_positivity_violation",
            "m_matrix_violation",
            "organ_bounds_violation",
        )
        max_audit: Dict[str, float] = {k: 0.0 for k in comp_keys}

        for i in range(steps):
            snap = self.step(
                dt=dt,
                dose_iv=float(iv_arr[i]),
                dose_oral=float(oral_arr[i]),
                c_portal=float(c_arr[i]),
                cell_model=cell_model,
            )
            pb = snap["pbpk"]
            zm = snap["lobule"]["zone_metrics"]
            history["t"].append(float(snap["t"]))
            history["P_plasma"].append(float(pb["P_plasma"]))
            history["P_liver"].append(float(pb["P_liver"]))
            history["P_periph"].append(float(pb["P_periph"]))
            history["M_plasma"].append(float(pb["M_plasma"]))
            history["M_liver"].append(float(pb["M_liver"]))
            history["M_periph"].append(float(pb["M_periph"]))
            history["B_tumor"].append(float(snap["B_tumor"]))
            history["b_hERG"].append(float(snap["b_hERG"]))
            history["eta_hep"].append(float(snap["eta_hep"]))
            history["Z1_viability"].append(float(zm["Z1_viability"]))
            history["Z2_viability"].append(float(zm["Z2_viability"]))
            history["Z3_viability"].append(float(zm["Z3_viability"]))
            history["viability_all"].append(float(zm["viability_all"]))
            history["Z1_m"].append(float(zm["Z1_m"]))
            history["Z3_m"].append(float(zm["Z3_m"]))
            history["rel_mass_error"].append(float(pb["mass_balance"]["rel_mass_error"]))

            step_audit = snap["audit"]
            max_r_cons = max(max_r_cons, float(step_audit["R_cons"]))
            for ck in comp_keys:
                max_audit[ck] = max(max_audit[ck], float(step_audit[ck]))

        summary = self.get_summary_metrics()
        final_audit = compute_phase3a_conservation_residual(
            readouts=self.lobule.last_readouts,
            pbpk_state=self.pbpk,
            pbpk_mass_balance=summary["pbpk_mass_balance"],
            c_grid=self.lobule.c_grid,
            p_grid=self.lobule.p_grid,
            m_grid=self.lobule.m_grid,
            M_csr=self.lobule.last_matrices,
            B_tumor=np.asarray(history["B_tumor"], dtype=np.float64),
            R_cardiac=np.asarray([*history["b_hERG"], summary["R_cardiac"]], dtype=np.float64),
        )
        r_cons_total = float(max(max_r_cons, float(final_audit["R_cons"])))
        for ck in comp_keys:
            max_audit[ck] = max(max_audit[ck], float(final_audit[ck]))
        max_audit["R_cons"] = r_cons_total

        traj = {k: np.asarray(v, dtype=np.float64) for k, v in history.items()}
        return {
            **summary,
            "total_iv_dose": float(np.sum(iv_arr)),
            "total_oral_dose": float(np.sum(oral_arr)),
            "total_dose": float(np.sum(iv_arr) + np.sum(oral_arr)),
            "max_rel_mass_error": float(np.max(traj["rel_mass_error"])),
            "R_cons": r_cons_total,
            "audit": max_audit,
            "trajectory": traj,
            "final_zone_metrics": self.lobule.get_zone_metrics(),
            "final_grids": {
                "c_grid": self.lobule.c_grid.copy(),
                "p_grid": self.lobule.p_grid.copy(),
                "m_grid": self.lobule.m_grid.copy(),
            },
            "cell_positions": self.lobule.pos.copy(),
            "cell_w": self.lobule.w.copy(),
            "cell_xi": self.lobule.xi.copy(),
            "cell_zones": self.lobule.zones.copy(),
        }


__all__ = [
    "LobuleConfig",
    "LobuleGeometry",
    "ADRSolveResult",
    "MultiOrganConfig",
    "is_inside_hexagon",
    "compute_porto_central_xi",
    "assign_zones_from_xi",
    "compute_darcy_potential_and_velocity",
    "compute_lobule_geometry",
    "check_m_matrix_properties",
    "assemble_masked_adr_m_matrix",
    "solve_masked_adr_m_matrix",
    "cic_gather_masked",
    "cic_gradient_norm_masked",
    "cic_splat_masked",
    "compute_local_crowding",
    "patankar_biomass_step",
    "seed_hepatocytes_in_hexagon",
    "HexagonalLobuleSim",
    "MultiOrganLiverPKSimulator",
]
