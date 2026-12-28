"""2D/3D Implicit Upwind Advection-Diffusion-Reaction Patankar M-Matrix Solver.

Implements Milestone 2 of Phase 2 / Phase 3a (`tan-tissue-micro`):
  1. Explicit Upwind Breakdown Witness matching Lean 4 Module 8
     `TANTissue.BiologicalControlAnd3D.explicit_advection_cfl_breakdown`
     (U=300 um/s, dt_sub=5400 s, dx=20 um -> CFL_adv=81,000, c_next=-80,999 < 0),
     plus multi-node finite-logged explicit upwind rollout diagnostics.
  2. Vectorized 2D & 3D Implicit Upwind ADR Patankar M-Matrix assembly and solvers
     (`splu`, `bicgstab_ilu`, `bicgstab_jacobi`, and contrast `rb_gs` solver),
     with strict Krylov undershoot verification and [0, c_ext] box invariance.
  3. Dimensionless (Pe_domain, CFL_adv) solver benchmark sweep demonstrating
     RB-GS stall at high Peclet/CFL vs unconditional machine-precision convergence
     of Implicit Upwind Sparse LU and BiCGSTAB+ILU.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


_VALID_BC_TYPES = {"dirichlet", "neumann"}
_VALID_METHODS = {"splu", "bicgstab_ilu", "bicgstab_jacobi", "rb_gs"}


@dataclass
class AdvectionSolveResult:
    """Result container for 2D/3D Implicit Upwind ADR Patankar solves."""

    c_next: np.ndarray
    rel_residual: float
    abs_residual: float
    raw_c_min: float
    raw_c_max: float
    c_min: float
    c_max: float
    box_invariant: bool
    m_matrix_min_row_margin: float
    iterations: int
    converged: bool
    solve_time_ms: float
    method_used: str


def explicit_upwind_1d_step(
    cfl: float | np.ndarray,
    c_curr: float | np.ndarray,
    c_up: float | np.ndarray,
) -> float | np.ndarray:
    """Compute one explicit 1D upwind step: (1 - CFL) * c_curr + CFL * c_up.

    Matches Lean 4 `TANTissue.BiologicalControlAnd3D.explicitUpwindStep`.
    """
    if np.ndim(cfl) == 0 and np.ndim(c_curr) == 0 and np.ndim(c_up) == 0:
        cfl_f = float(cfl)
        return (1.0 - cfl_f) * float(c_curr) + cfl_f * float(c_up)
    cfl_arr = np.asarray(cfl, dtype=np.float64)
    curr_arr = np.asarray(c_curr, dtype=np.float64)
    up_arr = np.asarray(c_up, dtype=np.float64)
    return (1.0 - cfl_arr) * curr_arr + cfl_arr * up_arr


def demonstrate_explicit_cfl_breakdown(
    U: float = 300.0,
    dt_sub: float = 5400.0,
    dx: float = 20.0,
    c_curr: float = 1.0,
    c_up: float = 0.0,
) -> dict[str, Any]:
    """Verify the Lean 4 `explicit_advection_cfl_breakdown` numerical witness.

    At hepatic lobule defaults (U=300 um/s, dt_sub=5400 s, dx=20 um):
      CFL_adv = 81000.0 and explicit_upwind_1d_step(81000.0, 1.0, 0.0) = -80999.0 < 0.
    """
    if dx <= 0.0:
        raise ValueError(f"dx must be positive, got {dx}")
    cfl_adv = float(U) * float(dt_sub) / float(dx)
    c_next = float(explicit_upwind_1d_step(cfl_adv, float(c_curr), float(c_up)))
    went_negative = bool(c_next < 0.0)
    return {
        "U_um_s": float(U),
        "dt_sub_s": float(dt_sub),
        "dx_um": float(dx),
        "cfl_adv": cfl_adv,
        "c_curr": float(c_curr),
        "c_up": float(c_up),
        "explicit_one_step_c_next": c_next,
        "went_negative": went_negative,
        "lean4_witness_verified": bool(went_negative and np.isfinite(c_next)),
    }


def _face_names(ndim: int) -> tuple[str, ...]:
    if ndim == 2:
        return ("x_min", "x_max", "y_min", "y_max")
    if ndim == 3:
        return ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    raise ValueError(f"Only 2D and 3D grids are supported, got ndim={ndim}")


def _validate_and_broadcast(
    val: float | np.ndarray,
    shape: tuple[int, ...],
    name: str,
    require_nonneg: bool = True,
) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(val, dtype=np.float64), shape).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite everywhere")
    if require_nonneg and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative everywhere, got min={float(np.min(arr))}")
    return arr


def _resolve_bc_spec(
    shape: tuple[int, ...],
    c_ext_arr: np.ndarray,
    bc_types: dict[str, str] | None,
    bc_values: dict[str, float | np.ndarray] | None,
) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    ndim = len(shape)
    valid_faces = _face_names(ndim)
    resolved_types: dict[str, str] = {f: "neumann" for f in valid_faces}
    resolved_types["x_min"] = "dirichlet"

    if bc_types is not None:
        for face, btype in bc_types.items():
            if face not in resolved_types:
                raise ValueError(f"Unknown boundary face {face!r} for {ndim}D grid")
            btype_l = str(btype).lower()
            if btype_l not in _VALID_BC_TYPES:
                raise ValueError(f"Invalid bc_type {btype!r} for {face}; expected 'dirichlet' or 'neumann'")
            resolved_types[face] = btype_l

    resolved_values: dict[str, np.ndarray] = {}
    bc_vals_in = {} if bc_values is None else bc_values
    for face in bc_vals_in:
        if face not in resolved_types:
            raise ValueError(f"Unknown boundary value face {face!r} for {ndim}D grid")

    for axis, (f_min, f_max) in enumerate([("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max")][:ndim]):
        face_shape = shape[:axis] + shape[axis + 1 :]
        for face, idx in ((f_min, 0), (f_max, shape[axis] - 1)):
            if resolved_types[face] != "dirichlet":
                continue
            if face in bc_vals_in:
                raw_val = np.asarray(bc_vals_in[face], dtype=np.float64)
                if raw_val.shape == shape:
                    sl = [slice(None)] * ndim
                    sl[axis] = idx
                    b_arr = np.asarray(raw_val[tuple(sl)], dtype=np.float64).copy()
                else:
                    b_arr = np.broadcast_to(raw_val, face_shape).copy()
            else:
                sl = [slice(None)] * ndim
                sl[axis] = idx
                b_arr = np.asarray(c_ext_arr[tuple(sl)], dtype=np.float64).copy()
            if not np.all(np.isfinite(b_arr)):
                raise ValueError(f"Boundary value for {face!r} must be finite")
            if np.any(b_arr < 0.0):
                raise ValueError(f"Boundary value for {face!r} must be >= 0, got min={float(np.min(b_arr))}")
            resolved_values[face] = b_arr

    return resolved_types, resolved_values


def _assemble_stencil_and_rhs(
    c_prev: np.ndarray,
    u: tuple[np.ndarray | float, ...],
    D: float | np.ndarray,
    kappa: float | np.ndarray,
    gamma: float | np.ndarray,
    c_ext: float | np.ndarray,
    dt: float,
    dx: float,
    bc_types: dict[str, str] | None = None,
    bc_values: dict[str, float | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Build vectorized 2D/3D Patankar upwind stencil arrays and RHS vector."""
    c_prev_arr = np.asarray(c_prev, dtype=np.float64)
    if c_prev_arr.ndim not in (2, 3):
        raise ValueError(f"c_prev must be 2D or 3D, got shape {c_prev_arr.shape}")
    shape = c_prev_arr.shape
    ndim = c_prev_arr.ndim
    if min(shape) < 2:
        raise ValueError(f"All grid dimensions must be >= 2, got shape {shape}")
    if not np.all(np.isfinite(c_prev_arr)):
        raise ValueError("c_prev must be finite everywhere")
    if np.any(c_prev_arr < 0.0):
        raise ValueError(f"c_prev must be >= 0, got min={float(np.min(c_prev_arr))}")

    dt_f = float(dt)
    dx_f = float(dx)
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    if not np.isfinite(dx_f) or dx_f <= 0.0:
        raise ValueError(f"dx must be finite and > 0, got {dx}")

    if not isinstance(u, (tuple, list)) or len(u) != ndim:
        raise ValueError(f"Velocity tuple u must have length {ndim} for {ndim}D grid")
    u_arrs = [_validate_and_broadcast(u[a], shape, f"u[{a}]", require_nonneg=False) for a in range(ndim)]

    D_arr = _validate_and_broadcast(D, shape, "D", require_nonneg=True)
    kappa_arr = _validate_and_broadcast(kappa, shape, "kappa", require_nonneg=True)
    gamma_arr = _validate_and_broadcast(gamma, shape, "gamma", require_nonneg=True)
    c_ext_arr = _validate_and_broadcast(c_ext, shape, "c_ext", require_nonneg=True)

    resolved_types, resolved_values = _resolve_bc_spec(shape, c_ext_arr, bc_types, bc_values)

    diag = 1.0 + dt_f * (kappa_arr + gamma_arr)
    rhs = c_prev_arr + dt_f * (gamma_arr * c_ext_arr)

    inv_dx = dt_f / dx_f
    inv_dx2 = dt_f / (dx_f * dx_f)

    # Directional neighbor off-diagonal magnitudes (positive entries; M holds -coeff)
    nbr_minus: list[np.ndarray] = []
    nbr_plus: list[np.ndarray] = []

    axis_names = [("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max")][:ndim]
    for axis, (f_min, f_max) in enumerate(axis_names):
        n_ax = shape[axis]
        sl_lo = [slice(None)] * ndim
        sl_hi = [slice(None)] * ndim
        sl_lo[axis] = slice(0, n_ax - 1)
        sl_hi[axis] = slice(1, n_ax)
        t_lo = tuple(sl_lo)
        t_hi = tuple(sl_hi)

        d_face = 0.5 * (D_arr[t_lo] + D_arr[t_hi]) * inv_dx2
        u_ax = u_arrs[axis]
        u_pos = np.maximum(u_ax, 0.0) * inv_dx
        u_neg = np.maximum(-u_ax, 0.0) * inv_dx

        c_m = np.zeros(shape, dtype=np.float64)
        c_p = np.zeros(shape, dtype=np.float64)

        # Coupling between hi (i+1) and its minus neighbor lo (i):
        # diffusion d_face + upwind when u >= 0 at hi
        w_hi_to_lo = d_face + u_pos[t_hi]
        c_m[t_hi] = w_hi_to_lo
        diag[t_hi] += w_hi_to_lo

        # Coupling between lo (i) and its plus neighbor hi (i+1):
        # diffusion d_face + upwind when u < 0 at lo
        w_lo_to_hi = d_face + u_neg[t_lo]
        c_p[t_lo] = w_lo_to_hi
        diag[t_lo] += w_lo_to_hi

        # Boundary face at axis == 0 (f_min)
        if resolved_types[f_min] == "dirichlet":
            sl_0 = [slice(None)] * ndim
            sl_0[axis] = 0
            t_0 = tuple(sl_0)
            w_bnd = D_arr[t_0] * inv_dx2 + u_pos[t_0]
            diag[t_0] += w_bnd
            rhs[t_0] += w_bnd * resolved_values[f_min]

        # Boundary face at axis == n_ax - 1 (f_max)
        if resolved_types[f_max] == "dirichlet":
            sl_end = [slice(None)] * ndim
            sl_end[axis] = n_ax - 1
            t_end = tuple(sl_end)
            w_bnd = D_arr[t_end] * inv_dx2 + u_neg[t_end]
            diag[t_end] += w_bnd
            rhs[t_end] += w_bnd * resolved_values[f_max]

        nbr_minus.append(c_m)
        nbr_plus.append(c_p)

    # Upper box bound from initial condition, bath c_ext, and Dirichlet faces
    c_upper = max(float(np.max(c_prev_arr)), float(np.max(c_ext_arr)))
    for b_arr in resolved_values.values():
        if b_arr.size > 0:
            c_upper = max(c_upper, float(np.max(b_arr)))

    return {
        "shape": shape,
        "ndim": ndim,
        "diag": diag,
        "rhs": rhs,
        "nbr_minus": nbr_minus,
        "nbr_plus": nbr_plus,
        "bc_types": resolved_types,
        "bc_values": resolved_values,
        "c_upper_inferred": c_upper,
    }


def assemble_adr_m_matrix(
    c_prev: np.ndarray,
    u: tuple[np.ndarray | float, ...],
    D: float | np.ndarray,
    kappa: float | np.ndarray,
    gamma: float | np.ndarray,
    c_ext: float | np.ndarray,
    dt: float,
    dx: float,
    bc_types: dict[str, str] | None = None,
    bc_values: dict[str, float | np.ndarray] | None = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble the 2D or 3D Implicit Upwind ADR Patankar M-matrix and RHS vector.

    System: (I + dt * (A_adv,upwind + A_diff + diag(kappa + gamma))) c^{n+1} = b.
    """
    stencil = _assemble_stencil_and_rhs(
        c_prev=c_prev,
        u=u,
        D=D,
        kappa=kappa,
        gamma=gamma,
        c_ext=c_ext,
        dt=dt,
        dx=dx,
        bc_types=bc_types,
        bc_values=bc_values,
    )
    return _stencil_to_csr(stencil), stencil["rhs"].ravel().copy()


def _stencil_to_csr(stencil: dict[str, Any]) -> sp.csr_matrix:
    shape: tuple[int, ...] = stencil["shape"]
    ndim: int = stencil["ndim"]
    n_total = int(np.prod(shape))
    node_ids = np.arange(n_total, dtype=np.int64).reshape(shape)

    rows_list: list[np.ndarray] = [node_ids.ravel()]
    cols_list: list[np.ndarray] = [node_ids.ravel()]
    vals_list: list[np.ndarray] = [stencil["diag"].ravel()]

    for axis in range(ndim):
        n_ax = shape[axis]
        sl_lo = [slice(None)] * ndim
        sl_hi = [slice(None)] * ndim
        sl_lo[axis] = slice(0, n_ax - 1)
        sl_hi[axis] = slice(1, n_ax)
        t_lo = tuple(sl_lo)
        t_hi = tuple(sl_hi)

        ids_lo = node_ids[t_lo].ravel()
        ids_hi = node_ids[t_hi].ravel()

        w_hi_to_lo = stencil["nbr_minus"][axis][t_hi].ravel()
        mask_m = w_hi_to_lo != 0.0
        if np.any(mask_m):
            rows_list.append(ids_hi[mask_m])
            cols_list.append(ids_lo[mask_m])
            vals_list.append(-w_hi_to_lo[mask_m])

        w_lo_to_hi = stencil["nbr_plus"][axis][t_lo].ravel()
        mask_p = w_lo_to_hi != 0.0
        if np.any(mask_p):
            rows_list.append(ids_lo[mask_p])
            cols_list.append(ids_hi[mask_p])
            vals_list.append(-w_lo_to_hi[mask_p])

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_total, n_total), dtype=np.float64).tocsr()


def verify_m_matrix_properties(M: sp.spmatrix) -> dict[str, float | bool]:
    """Verify M-matrix Z-sign structure and strict row diagonal dominance >= 1.0."""
    M_csr = M.tocsr()
    if M_csr.shape[0] != M_csr.shape[1] or M_csr.shape[0] == 0:
        raise ValueError(f"M must be a non-empty square sparse matrix, got shape {M_csr.shape}")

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


def _rb_gs_solve(
    c_init: np.ndarray,
    stencil: dict[str, Any],
    rb_sweeps: int,
) -> np.ndarray:
    """Vectorized 2D/3D Red-Black Gauss-Seidel solver on the exact M x = b stencil."""
    shape: tuple[int, ...] = stencil["shape"]
    ndim: int = stencil["ndim"]
    diag = stencil["diag"]
    inv_diag = 1.0 / diag
    rhs = stencil["rhs"]
    nbr_minus: list[np.ndarray] = stencil["nbr_minus"]
    nbr_plus: list[np.ndarray] = stencil["nbr_plus"]

    if ndim == 2:
        ii, jj = np.ogrid[: shape[0], : shape[1]]
        parity = (ii + jj) & 1
    else:
        ii, jj, kk = np.ogrid[: shape[0], : shape[1], : shape[2]]
        parity = (ii + jj + kk) & 1
    red_mask = parity == 0
    black_mask = ~red_mask

    c = c_init.astype(np.float64, copy=True)

    for _ in range(int(rb_sweeps)):
        for mask in (red_mask, black_mask):
            acc = rhs.copy()
            for axis in range(ndim):
                n_ax = shape[axis]
                sl_lo = [slice(None)] * ndim
                sl_hi = [slice(None)] * ndim
                sl_lo[axis] = slice(0, n_ax - 1)
                sl_hi[axis] = slice(1, n_ax)
                t_lo = tuple(sl_lo)
                t_hi = tuple(sl_hi)
                acc[t_hi] += nbr_minus[axis][t_hi] * c[t_lo]
                acc[t_lo] += nbr_plus[axis][t_lo] * c[t_hi]
            c_new = acc * inv_diag
            c[mask] = c_new[mask]

    return c


def _run_bicgstab(
    M_csr: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray,
    precond: spla.LinearOperator,
    rtol: float,
    atol: float,
    maxiter: int,
) -> tuple[np.ndarray, int, int]:
    iters = 0

    def _cb(_xk: np.ndarray) -> None:
        nonlocal iters
        iters += 1

    x, info = spla.bicgstab(
        M_csr,
        b,
        x0=x0,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        M=precond,
        callback=_cb,
    )
    return np.asarray(x, dtype=np.float64), int(info), int(iters)


def _solve_single_method(
    method: str,
    M_csr: sp.csr_matrix,
    b: np.ndarray,
    c_prev: np.ndarray,
    stencil: dict[str, Any],
    rtol: float,
    atol: float,
    maxiter: int,
    rb_sweeps: int,
) -> tuple[np.ndarray, int, bool]:
    """Run one solver method without fallback; returns (x_flat, iterations, driver_ok)."""
    n_total = M_csr.shape[0]
    x0 = c_prev.ravel()

    if method == "splu":
        lu = spla.splu(M_csr.tocsc())
        x = np.asarray(lu.solve(b), dtype=np.float64)
        return x, 1, True

    if method == "bicgstab_ilu":
        ilu = spla.spilu(
            M_csr.tocsc(),
            drop_tol=1e-4,
            fill_factor=10,
            permc_spec="NATURAL",
        )
        precond = spla.LinearOperator((n_total, n_total), matvec=ilu.solve, dtype=np.float64)
        x, info, iters = _run_bicgstab(M_csr, b, x0, precond, rtol, atol, maxiter)
        return x, iters, (info == 0)

    if method == "bicgstab_jacobi":
        inv_diag = 1.0 / np.asarray(M_csr.diagonal(), dtype=np.float64)
        precond = spla.LinearOperator(
            (n_total, n_total),
            matvec=lambda v: inv_diag * v,
            dtype=np.float64,
        )
        x, info, iters = _run_bicgstab(M_csr, b, x0, precond, rtol, atol, maxiter)
        return x, iters, (info == 0)

    if method == "rb_gs":
        c_grid = _rb_gs_solve(c_prev, stencil, rb_sweeps=rb_sweeps)
        return c_grid.ravel(), int(rb_sweeps), True

    raise ValueError(f"Unsupported method {method!r}")


def solve_adr_implicit_upwind(
    c_prev: np.ndarray,
    u: tuple[np.ndarray | float, ...],
    D: float | np.ndarray,
    kappa: float | np.ndarray,
    gamma: float | np.ndarray,
    c_ext: float | np.ndarray,
    dt: float,
    dx: float,
    method: str = "bicgstab_ilu",
    bc_types: dict[str, str] | None = None,
    bc_values: dict[str, float | np.ndarray] | None = None,
    c_max_bound: float | None = None,
    maxiter: int = 2000,
    rtol: float = 1e-12,
    atol: float = 1e-13,
    rb_sweeps: int = 12,
    allow_fallback: bool = True,
) -> AdvectionSolveResult:
    """Solve 2D/3D Implicit Upwind ADR Patankar system with strict M-matrix & box checks."""
    if method not in _VALID_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {sorted(_VALID_METHODS)}")

    t0 = time.perf_counter()
    stencil = _assemble_stencil_and_rhs(
        c_prev=c_prev,
        u=u,
        D=D,
        kappa=kappa,
        gamma=gamma,
        c_ext=c_ext,
        dt=dt,
        dx=dx,
        bc_types=bc_types,
        bc_values=bc_values,
    )
    shape: tuple[int, ...] = stencil["shape"]
    M_csr = _stencil_to_csr(stencil)
    b = stencil["rhs"].ravel()
    m_props = verify_m_matrix_properties(M_csr)
    min_row_margin = float(m_props["min_row_margin"])

    c_ext_max = float(stencil["c_upper_inferred"])
    if c_max_bound is not None:
        c_max_b = float(c_max_bound)
        if not np.isfinite(c_max_b) or c_max_b < 0.0:
            raise ValueError(f"c_max_bound must be finite and >= 0, got {c_max_bound}")
        c_ext_max = max(c_ext_max, c_max_b)

    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AdvectionSolveResult(
            c_next=np.zeros(shape, dtype=np.float64),
            rel_residual=0.0,
            abs_residual=0.0,
            raw_c_min=0.0,
            raw_c_max=0.0,
            c_min=0.0,
            c_max=0.0,
            box_invariant=True,
            m_matrix_min_row_margin=min_row_margin,
            iterations=0,
            converged=True,
            solve_time_ms=elapsed_ms,
            method_used=method,
        )

    denom_norm = max(b_norm, 1e-12)
    c_prev_arr = np.asarray(c_prev, dtype=np.float64)

    def _eval_raw(x_vec: np.ndarray) -> tuple[float, float, float, float, bool]:
        if not np.all(np.isfinite(x_vec)):
            return float("inf"), float("inf"), float("nan"), float("nan"), False
        res_vec = M_csr @ x_vec - b
        abs_r = float(np.linalg.norm(res_vec))
        rel_r = abs_r / denom_norm
        r_min = float(np.min(x_vec))
        r_max = float(np.max(x_vec))
        ok = bool(
            (rel_r < 1e-10)
            and (r_min >= -1e-11)
            and (r_max <= c_ext_max + 1e-11)
        )
        return abs_r, rel_r, r_min, r_max, ok

    if method == "rb_gs":
        x_raw, iters, _ = _solve_single_method(
            "rb_gs", M_csr, b, c_prev_arr, stencil, rtol, atol, maxiter, rb_sweeps
        )
        abs_r, rel_r, r_min, r_max, _ = _eval_raw(x_raw)
        c_next = x_raw.reshape(shape)
        box_inv = bool(np.all(np.isfinite(x_raw)) and (0.0 <= r_min) and (r_max <= c_ext_max))
        converged = bool(np.isfinite(rel_r) and (rel_r < 1e-10) and box_inv)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AdvectionSolveResult(
            c_next=c_next,
            rel_residual=rel_r,
            abs_residual=abs_r,
            raw_c_min=r_min,
            raw_c_max=r_max,
            c_min=r_min,
            c_max=r_max,
            box_invariant=box_inv,
            m_matrix_min_row_margin=min_row_margin,
            iterations=iters,
            converged=converged,
            solve_time_ms=elapsed_ms,
            method_used="rb_gs",
        )

    if method == "bicgstab_ilu" and allow_fallback:
        chain = ["bicgstab_ilu", "bicgstab_jacobi", "splu"]
    else:
        chain = [method]

    chosen_path: list[str] = []
    x_raw = np.empty(M_csr.shape[0], dtype=np.float64)
    total_iters = 0
    raw_ok = False
    abs_r = float("inf")
    rel_r = float("inf")
    r_min = float("nan")
    r_max = float("nan")

    for sub_method in chain:
        chosen_path.append(sub_method)
        try:
            cand_x, sub_iters, driver_ok = _solve_single_method(
                sub_method, M_csr, b, c_prev_arr, stencil, rtol, atol, maxiter, rb_sweeps
            )
            total_iters += sub_iters
            c_abs, c_rel, c_rmin, c_rmax, c_ok = _eval_raw(cand_x)
            x_raw = cand_x
            abs_r, rel_r, r_min, r_max = c_abs, c_rel, c_rmin, c_rmax
            raw_ok = bool(driver_ok and c_ok)
            if raw_ok:
                break
        except RuntimeError:
            # e.g., spilu zero-pivot / numerical breakdown -> fall through if allowed
            if len(chosen_path) == len(chain):
                x_raw = np.full(M_csr.shape[0], np.nan, dtype=np.float64)
                raw_ok = False

    method_used = "->".join(chosen_path)

    if raw_ok:
        x_proj = np.clip(x_raw, 0.0, c_ext_max)
        post_abs = float(np.linalg.norm(M_csr @ x_proj - b))
        post_rel = post_abs / denom_norm
        c_min = float(np.min(x_proj))
        c_max = float(np.max(x_proj))
        box_inv = bool((0.0 <= c_min) and (c_min <= c_max) and (c_max <= c_ext_max))
        converged = bool((post_rel < 1e-10) and box_inv)
        c_next = x_proj.reshape(shape)
        final_abs = post_abs
        final_rel = post_rel
    else:
        c_next = x_raw.reshape(shape)
        c_min = r_min
        c_max = r_max
        box_inv = bool(
            np.all(np.isfinite(x_raw)) and (0.0 <= c_min) and (c_min <= c_max) and (c_max <= c_ext_max)
        )
        converged = False
        final_abs = abs_r
        final_rel = rel_r

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AdvectionSolveResult(
        c_next=c_next,
        rel_residual=final_rel,
        abs_residual=final_abs,
        raw_c_min=r_min,
        raw_c_max=r_max,
        c_min=c_min,
        c_max=c_max,
        box_invariant=box_inv,
        m_matrix_min_row_margin=min_row_margin,
        iterations=total_iters,
        converged=converged,
        solve_time_ms=elapsed_ms,
        method_used=method_used,
    )


def run_explicit_upwind_rollout(
    c_prev: np.ndarray,
    u: tuple[np.ndarray | float, ...],
    D: float | np.ndarray,
    kappa: float | np.ndarray,
    gamma: float | np.ndarray,
    c_ext: float | np.ndarray,
    dt: float,
    dx: float,
    steps: int = 10,
    bc_types: dict[str, str] | None = None,
    bc_values: dict[str, float | np.ndarray] | None = None,
    overflow_guard: float = 1e150,
) -> dict[str, Any]:
    """Run multi-step explicit upwind ADR rollout with strictly finite breakdown logging.

    Never leaks NaN/Inf in returned metrics. Aborts rollout immediately when
    non-finite values or overflow-guard bounds (> overflow_guard) are reached.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    c_curr = np.asarray(c_prev, dtype=np.float64).copy()
    if c_curr.ndim not in (1, 2, 3):
        raise ValueError(f"c_prev must be 1D, 2D, or 3D, got shape {c_curr.shape}")
    shape = c_curr.shape
    ndim = c_curr.ndim
    if not np.all(np.isfinite(c_curr)):
        raise ValueError("c_prev must be finite")

    dt_f = float(dt)
    dx_f = float(dx)
    if dt_f <= 0.0 or dx_f <= 0.0:
        raise ValueError("dt and dx must be positive")
    if len(u) != ndim:
        raise ValueError(f"u tuple must have length {ndim}")

    u_arrs = [_validate_and_broadcast(u[a], shape, f"u[{a}]", require_nonneg=False) for a in range(ndim)]
    D_arr = _validate_and_broadcast(D, shape, "D", require_nonneg=True)
    kappa_arr = _validate_and_broadcast(kappa, shape, "kappa", require_nonneg=True)
    gamma_arr = _validate_and_broadcast(gamma, shape, "gamma", require_nonneg=True)
    c_ext_arr = _validate_and_broadcast(c_ext, shape, "c_ext", require_nonneg=True)

    if ndim >= 2:
        resolved_types, resolved_values = _resolve_bc_spec(shape, c_ext_arr, bc_types, bc_values)
    else:
        resolved_types = {"x_min": "dirichlet", "x_max": "neumann"}
        if bc_types is not None:
            resolved_types.update(bc_types)
        resolved_values = {}
        if resolved_types["x_min"] == "dirichlet":
            v0 = c_ext_arr[0] if bc_values is None or "x_min" not in bc_values else float(bc_values["x_min"])
            resolved_values["x_min"] = np.asarray(v0, dtype=np.float64)
        if resolved_types["x_max"] == "dirichlet":
            v1 = c_ext_arr[-1] if bc_values is None or "x_max" not in bc_values else float(bc_values["x_max"])
            resolved_values["x_max"] = np.asarray(v1, dtype=np.float64)

    cfl_adv_max = float(max(np.max(np.abs(ua)) for ua in u_arrs) * dt_f / dx_f)
    axis_names = [("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max")][:ndim]

    went_negative = bool(np.min(c_curr) < 0.0)
    first_negative_step = 0 if went_negative else -1
    exploded_nonfinite = False
    first_nonfinite_step = -1
    last_finite_c_min = float(np.min(c_curr))
    last_finite_c_max = float(np.max(c_curr))
    last_finite_field = c_curr.copy()
    steps_completed = 0

    inv_dx = dt_f / dx_f
    inv_dx2 = dt_f / (dx_f * dx_f)

    for step_idx in range(1, int(steps) + 1):
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            delta = dt_f * (gamma_arr * (c_ext_arr - c_curr) - kappa_arr * c_curr)
            for axis, (f_min, f_max) in enumerate(axis_names):
                n_ax = shape[axis]
                u_ax = u_arrs[axis]
                u_pos = np.maximum(u_ax, 0.0)
                u_neg = np.maximum(-u_ax, 0.0)

                sl_lo = [slice(None)] * ndim
                sl_hi = [slice(None)] * ndim
                sl_lo[axis] = slice(0, n_ax - 1)
                sl_hi[axis] = slice(1, n_ax)
                t_lo = tuple(sl_lo)
                t_hi = tuple(sl_hi)

                # Interior diffusion & upwind advection
                d_face = 0.5 * (D_arr[t_lo] + D_arr[t_hi]) * inv_dx2
                diff_flux = d_face * (c_curr[t_hi] - c_curr[t_lo])
                delta[t_lo] += diff_flux
                delta[t_hi] -= diff_flux

                delta[t_hi] -= (u_pos[t_hi] * inv_dx) * (c_curr[t_hi] - c_curr[t_lo])
                delta[t_lo] += (u_neg[t_lo] * inv_dx) * (c_curr[t_hi] - c_curr[t_lo])

                if resolved_types[f_min] == "dirichlet":
                    sl_0 = [slice(None)] * ndim
                    sl_0[axis] = 0
                    t_0 = tuple(sl_0)
                    c_bnd = resolved_values[f_min]
                    delta[t_0] += (D_arr[t_0] * inv_dx2 + u_pos[t_0] * inv_dx) * (c_bnd - c_curr[t_0])

                if resolved_types[f_max] == "dirichlet":
                    sl_end = [slice(None)] * ndim
                    sl_end[axis] = n_ax - 1
                    t_end = tuple(sl_end)
                    c_bnd = resolved_values[f_max]
                    delta[t_end] += (D_arr[t_end] * inv_dx2 + u_neg[t_end] * inv_dx) * (c_bnd - c_curr[t_end])

            c_next = c_curr + delta

        if (not np.all(np.isfinite(c_next))) or float(np.max(np.abs(c_next))) > overflow_guard:
            exploded_nonfinite = True
            first_nonfinite_step = step_idx
            break

        c_curr = c_next
        steps_completed = step_idx
        c_min_step = float(np.min(c_curr))
        c_max_step = float(np.max(c_curr))
        last_finite_c_min = c_min_step
        last_finite_c_max = c_max_step
        last_finite_field = c_curr.copy()
        if (not went_negative) and (c_min_step < 0.0):
            went_negative = True
            first_negative_step = step_idx

    return {
        "cfl_adv_max": cfl_adv_max,
        "went_negative": went_negative,
        "first_negative_step": first_negative_step,
        "exploded_nonfinite": exploded_nonfinite,
        "first_nonfinite_step": first_nonfinite_step,
        "last_finite_c_min": last_finite_c_min,
        "last_finite_c_max": last_finite_c_max,
        "steps_completed": steps_completed,
        "last_finite_field": last_finite_field,
    }


def benchmark_peclet_cfl_sweep(
    pe_values: tuple[float, ...] | list[float] = (1, 10, 100, 1000, 10000),
    cfl_values: tuple[float, ...] | list[float] = (1, 100, 81000),
    grid_size: int = 32,
    L_domain: float = 1.0,
) -> list[dict[str, Any]]:
    """Benchmark RB-GS, BiCGSTAB+Jacobi, BiCGSTAB+ILU, and Sparse LU across (Pe, CFL).

    Domain Peclet number: Pe_domain = U * L_domain / D  (so D = U * L_domain / Pe_domain).
    Cell Peclet number:   Pe_cell   = U * dx / D = Pe_domain / (grid_size - 1).
    Advective CFL:        CFL_adv   = U * dt / dx       (so dt = CFL_adv * dx / U).
    """
    if grid_size < 3:
        raise ValueError(f"grid_size must be >= 3, got {grid_size}")
    if L_domain <= 0.0:
        raise ValueError(f"L_domain must be > 0, got {L_domain}")

    G = int(grid_size)
    dx = float(L_domain) / float(G - 1)
    U = 1.0
    kappa = 0.05 * (U / float(L_domain))  # O(1) Damkohler Da = 0.05
    gamma = 0.0
    c_ext = 1.0
    c_prev = np.zeros((G, G), dtype=np.float64)
    bc_types = {"x_min": "dirichlet", "x_max": "neumann", "y_min": "neumann", "y_max": "neumann"}
    bc_values = {"x_min": 1.0}

    methods = ("rb_gs", "bicgstab_jacobi", "bicgstab_ilu", "splu")
    records: list[dict[str, Any]] = []

    for pe in pe_values:
        pe_f = float(pe)
        D = U * float(L_domain) / pe_f
        pe_cell = pe_f / float(G - 1)
        for cfl in cfl_values:
            cfl_f = float(cfl)
            dt = cfl_f * dx / U
            for method in methods:
                res = solve_adr_implicit_upwind(
                    c_prev=c_prev,
                    u=(U, 0.0),
                    D=D,
                    kappa=kappa,
                    gamma=gamma,
                    c_ext=c_ext,
                    dt=dt,
                    dx=dx,
                    method=method,
                    bc_types=bc_types,
                    bc_values=bc_values,
                    c_max_bound=1.0,
                    rb_sweeps=12,
                    allow_fallback=False,
                )
                records.append(
                    {
                        "Pe_domain": pe_f,
                        "Pe_cell": pe_cell,
                        "CFL_adv": cfl_f,
                        "method": method,
                        "rel_residual": float(res.rel_residual),
                        "c_min": float(res.c_min),
                        "c_max": float(res.c_max),
                        "box_invariant": bool(res.box_invariant),
                        "solve_time_ms": float(res.solve_time_ms),
                        "converged": bool(res.converged),
                    }
                )
    return records
