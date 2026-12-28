"""2-Field Patankar-IMEX + Contact-Dependent Juxtacrine Immune-TME Simulator.

Implements Milestone 2 of the Heterogeneous 4-Cell-Type Tumor-Immune
Microenvironment (iTME) prototype (`immune_tme_demo/`):
  - Cell types: 0=Tumor, 1=CD8+ T-cell, 2=Macrophage, 3=CAF/Stroma
  - Two reaction-diffusion PDE fields via unconditional-positivity Patankar-IMEX RB-GS:
      1. Oxygen c(x, t) in [0, c_ext]
      2. Chemokine CXCL9/10 q(x, t) >= 0 (decoupled bath washout gamma_q_scale=0.0)
  - O(N) Cell-List mechanics + CAF barrier + contact-dependent juxtacrine killing
    inside a compiled Numba @njit 3x3 neighbor loop with ZERO branching on cell_type
  - End-to-end Numba @njit per-step rollout when running with FiLMNumpyWeights / use_numba=True
    (zero per-step Python/PyTorch roundtrips), plus full PyTorch path support (use_numba=False)
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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

from tan_tissue.trust_diagnostics import compute_conservation_residual

try:
    from .film_tan_model import (
        CAF,
        CD8_TCELL,
        MACROPHAGE,
        NUM_CELL_TYPES,
        TUMOR,
        FiLMNumpyWeights,
        FiLMTANCell,
        extract_film_numpy_weights,
        film_tan_step_into,
    )
except ImportError:
    from film_tan_model import (  # type: ignore[no-redef]
        CAF,
        CD8_TCELL,
        MACROPHAGE,
        NUM_CELL_TYPES,
        TUMOR,
        FiLMNumpyWeights,
        FiLMTANCell,
        extract_film_numpy_weights,
        film_tan_step_into,
    )


GOLDEN_ANGLE_INV = 0.6180339887498949
ACTIVE_MASS_THRESH = 1e-3
LIVE_BIOMASS_THRESH = 1e-3
_PARALLEL_CELL_THRESHOLD = 2048
_PARALLEL_GRID_THRESHOLD = 160


# ==============================================================================
# State & Configuration Dataclasses
# ==============================================================================


@dataclass
class TMEState:
    """Complete state container for the 4-cell-type Immune-TME simulation."""

    x: np.ndarray               # [max_cells, 2], float64
    z: np.ndarray               # [max_cells, 4], float64
    H: np.ndarray               # [max_cells, W, 4], float64
    w: np.ndarray               # [max_cells], float64 (viable biomass in [0, 1])
    d: np.ndarray               # [max_cells], float64 (necrotic debris in [0, 1])
    cell_type: np.ndarray       # [max_cells], uint8 (0..3)
    c_grid: np.ndarray          # [G, G], float64 (oxygen field)
    q_grid: np.ndarray          # [G, G], float64 (chemokine CXCL9/10 field)
    t: float = 0.0
    step_idx: int = 0
    R_core: float = 0.25
    initial_tumor_biomass: float = 0.0

    def copy(self) -> TMEState:
        """Return a deep copy of the TMEState."""
        return TMEState(
            x=self.x.copy(),
            z=self.z.copy(),
            H=self.H.copy(),
            w=self.w.copy(),
            d=self.d.copy(),
            cell_type=self.cell_type.copy(),
            c_grid=self.c_grid.copy(),
            q_grid=self.q_grid.copy(),
            t=float(self.t),
            step_idx=int(self.step_idx),
            R_core=float(self.R_core),
            initial_tumor_biomass=float(self.initial_tumor_biomass),
        )


@dataclass
class TMERegimeConfig:
    """Biophysical, numerical, and regime parameters for the Immune-TME simulator."""

    # Spatial / PDE defaults
    L: float = 1.0
    G: int = 64
    dt: float = 0.25
    M_pde: int = 4
    K_rb: int = 12
    D_c: float = 0.025
    K_m: float = 0.15
    c_ext: float = 1.0
    gamma_0: float = 20.0
    rho_seal: float = 120.0
    D_q: float = 0.030
    lambda_q: float = 0.08
    q_ext: float = 0.0
    gamma_q_scale: float = 0.0
    K_hyp: float = 0.35
    beta_hyp: float = 1.5

    # Mechanics & Biomass
    r_eq: float = 0.035
    r_cut: float = 0.055
    k_rep: float = 0.80
    k_adh: float = 0.04
    mu_mech: float = 0.25
    eps_g: float = 0.05
    M_mech: int = 4
    w_div: float = 0.85
    eta_deb: float = 0.85
    lambda_clr: float = 0.02
    W: int = 5

    # Type-specific physical constants (4-element tuples indexed branchlessly by tau)
    kappa_mob: Tuple[float, float, float, float] = (0.35, 2.2, 0.9, 0.02)
    mech_mob: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.02)
    q_sec_base: Tuple[float, float, float, float] = (0.0020, 0.0, 0.0035, 0.0)
    w_c_grad: Tuple[float, float, float, float] = (0.15, 0.0, 0.0, 0.0)
    w_q_grad: Tuple[float, float, float, float] = (0.0, 1.0, 0.85, 0.0)
    prol_scale: Tuple[float, float, float, float] = (1.0, 0.05, 0.02, 0.02)
    death_scale: Tuple[float, float, float, float] = (1.0, 0.12, 0.10, 0.05)
    is_tumor_mask: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    is_caf_mask: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    is_infiltrating_mask: Tuple[float, float, float, float] = (0.0, 1.0, 0.5, 0.0)

    # Regime knobs
    name: str = "hot_inflamed"
    n_tumor: int = 260
    n_tcell: int = 140
    n_macrophage: int = 45
    n_caf: int = 16
    max_cells: int = 2048
    chemokine_secretion_scale: float = 1.6
    caf_barrier_strength: float = 0.15
    caf_rep_extra: float = 0.0
    killing_boost: float = 1.45
    intervention_step: Optional[int] = None
    post_chemokine_secretion_scale: Optional[float] = None
    post_caf_barrier_strength: Optional[float] = None
    post_caf_rep_extra: Optional[float] = None
    post_killing_boost: Optional[float] = None
    n_steps: int = 40
    R_tumor: float = 0.25
    w_init: float = 0.65

    def __post_init__(self) -> None:
        if int(self.G) < 3:
            raise ValueError(f"G must be >= 3, got {self.G}")
        if int(self.M_pde) < 1:
            raise ValueError(f"M_pde must be >= 1, got {self.M_pde}")
        if int(self.M_mech) < 1:
            raise ValueError(f"M_mech must be >= 1, got {self.M_mech}")
        if int(self.K_rb) < 1:
            raise ValueError(f"K_rb must be >= 1, got {self.K_rb}")
        if int(self.W) < 1:
            raise ValueError(f"W must be >= 1, got {self.W}")
        if int(self.max_cells) < (
            int(self.n_tumor) + int(self.n_tcell) + int(self.n_macrophage) + int(self.n_caf)
        ):
            raise ValueError("max_cells must be >= total initial cell count.")

    @property
    def dx(self) -> float:
        return 2.0 * float(self.L) / float(self.G - 1)

    @property
    def dt_sub(self) -> float:
        return float(self.dt) / float(self.M_pde)

    @property
    def dt_mech(self) -> float:
        return float(self.dt) / float(self.M_mech)

    def effective_knobs(
        self, step_idx: int
    ) -> Tuple[float, float, float, float]:
        """Return (chemokine_secretion_scale, caf_barrier_strength, caf_rep_extra, killing_boost)."""
        if (
            self.intervention_step is not None
            and int(step_idx) >= int(self.intervention_step)
        ):
            chem = (
                float(self.post_chemokine_secretion_scale)
                if self.post_chemokine_secretion_scale is not None
                else float(self.chemokine_secretion_scale)
            )
            bar = (
                float(self.post_caf_barrier_strength)
                if self.post_caf_barrier_strength is not None
                else float(self.caf_barrier_strength)
            )
            rep = (
                float(self.post_caf_rep_extra)
                if self.post_caf_rep_extra is not None
                else float(self.caf_rep_extra)
            )
            kill = (
                float(self.post_killing_boost)
                if self.post_killing_boost is not None
                else float(self.killing_boost)
            )
            return chem, bar, rep, kill
        return (
            float(self.chemokine_secretion_scale),
            float(self.caf_barrier_strength),
            float(self.caf_rep_extra),
            float(self.killing_boost),
        )


def get_regime_config(regime_name: str, seed: int = 0) -> TMERegimeConfig:
    """Return canonical TMERegimeConfig preset for one of the 3 iTME regimes."""
    _ = int(seed)
    key = str(regime_name).strip().lower()
    if key == "hot_inflamed":
        return TMERegimeConfig(
            name="hot_inflamed",
            n_tumor=260,
            n_tcell=140,
            n_macrophage=45,
            n_caf=16,
            max_cells=2048,
            chemokine_secretion_scale=1.6,
            caf_barrier_strength=0.15,
            caf_rep_extra=0.0,
            killing_boost=1.45,
            intervention_step=None,
            n_steps=40,
        )
    if key == "cold_excluded":
        return TMERegimeConfig(
            name="cold_excluded",
            n_tumor=260,
            n_tcell=140,
            n_macrophage=45,
            n_caf=140,
            max_cells=2048,
            chemokine_secretion_scale=0.55,
            caf_barrier_strength=45.0,
            caf_rep_extra=5.0,
            killing_boost=1.0,
            intervention_step=None,
            n_steps=40,
        )
    if key == "intervention":
        return TMERegimeConfig(
            name="intervention",
            n_tumor=260,
            n_tcell=140,
            n_macrophage=45,
            n_caf=140,
            max_cells=2048,
            chemokine_secretion_scale=0.55,
            caf_barrier_strength=45.0,
            caf_rep_extra=5.0,
            killing_boost=1.0,
            intervention_step=4,
            post_chemokine_secretion_scale=1.8,
            post_caf_barrier_strength=0.20,
            post_caf_rep_extra=0.0,
            post_killing_boost=1.55,
            n_steps=40,
        )
    raise ValueError(
        f"Unknown regime_name={regime_name!r}; expected 'hot_inflamed', 'cold_excluded', or 'intervention'."
    )


# ==============================================================================
# Numba @njit O(N) Cell-List, Branchless Mechanics, Barrier, Killing & PDE Kernels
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
    """Strictly sequential O(N) CSR Cell-List counting, prefix-sum, and scatter."""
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
def _tme_forces_cell_body(
    i: int,
    x: np.ndarray,
    m: np.ndarray,
    cell_type: np.ndarray,
    num_cell_types: int,
    is_caf_mask: np.ndarray,
    is_inf_mask: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    caf_rep_extra: float,
    inv_r_eq: float,
    inv_r_cut: float,
    adh_scale: float,
    inv_6: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
    rho_caf: np.ndarray,
) -> None:
    """Single 3x3 neighbor loop with ZERO if/else branching on cell_type."""
    xi = x[i, 0]
    yi = x[i, 1]
    mi = m[i]
    ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
    caf_i = is_caf_mask[ti]
    inf_i = is_inf_mask[ti]

    b = cell_bin[i]
    bx = b // n_bins_x
    by = b - bx * n_bins_x

    fx = 0.0
    fy = 0.0
    rho_acc = 0.0
    rho_caf_acc = 0.0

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
                    tj = min(max(int(cell_type[j]), 0), num_cell_types - 1)
                    caf_j = is_caf_mask[tj]
                    inf_j = is_inf_mask[tj]
                    is_caf_inf = caf_i * inf_j + caf_j * inf_i
                    pair_rep_mult = 1.0 + caf_rep_extra * is_caf_inf
                    t_rho = 1.0 - r * inv_r_cut
                    if r < r_eq:
                        f_mag = k_rep * pair_rep_mult * (1.0 - r * inv_r_eq)
                    else:
                        adh_weight = 1.0 - min(1.0, caf_rep_extra * is_caf_inf)
                        f_mag = (
                            -adh_weight * adh_scale * (r - r_eq) * (r_cut - r)
                            + 0.35 * k_rep * caf_rep_extra * is_caf_inf * t_rho
                        )
                    scale = (mi * mj * f_mag) / r
                    fx += scale * dx
                    fy += scale * dy
                    t_rho2 = t_rho * t_rho
                    rho_acc += mj * t_rho2
                    rho_caf_acc += caf_j * mj * t_rho2

    F_mech[i, 0] = fx
    F_mech[i, 1] = fy
    rho_loc[i] = rho_acc * inv_6
    rho_caf[i] = rho_caf_acc * inv_6


@njit(cache=True)
def _compute_tme_forces_seq(
    x: np.ndarray,
    m: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    is_caf_mask: np.ndarray,
    is_inf_mask: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    caf_rep_extra: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
    rho_caf: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0
    for i in range(n):
        _tme_forces_cell_body(
            i, x, m, cell_type, num_cell_types, is_caf_mask, is_inf_mask,
            n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, caf_rep_extra, inv_r_eq, inv_r_cut, adh_scale, inv_6,
            F_mech, rho_loc, rho_caf,
        )


@njit(parallel=True, cache=True)
def _compute_tme_forces_par(
    x: np.ndarray,
    m: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    is_caf_mask: np.ndarray,
    is_inf_mask: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    caf_rep_extra: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
    rho_caf: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0
    for i in prange(n):
        _tme_forces_cell_body(
            i, x, m, cell_type, num_cell_types, is_caf_mask, is_inf_mask,
            n_bins_x, cell_bin, bin_offsets, sorted_idx,
            r_eq, r_cut, k_rep, caf_rep_extra, inv_r_eq, inv_r_cut, adh_scale, inv_6,
            F_mech, rho_loc, rho_caf,
        )


@njit(inline="always")
def _jux_kill_cell_body(
    i: int,
    x: np.ndarray,
    w: np.ndarray,
    r_kill: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    num_cell_types: int,
    is_tumor_mask: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_cut: float,
    inv_r_cut: float,
    caf_barrier_strength: float,
    killing_boost: float,
    jux_kill_out: np.ndarray,
) -> None:
    """Contact-dependent juxtacrine killing flux with zero branching on cell_type."""
    ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
    tum_i = is_tumor_mask[ti]
    barrier_denom = 1.0 + 0.5 * caf_barrier_strength * rho_caf[i]
    prefactor = tum_i / barrier_denom

    xi = x[i, 0]
    yi = x[i, 1]
    b = cell_bin[i]
    bx = b // n_bins_x
    by = b - bx * n_bins_x

    bx_lo = bx - 1 if bx > 0 else 0
    bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
    by_lo = by - 1 if by > 0 else 0
    by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1

    kill_acc = 0.0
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
                    kill_acc += killing_boost * w[j] * r_kill[j] * (1.0 - r * inv_r_cut)

    jux_kill_out[i] = prefactor * kill_acc


@njit(cache=True)
def _compute_jux_kill_seq(
    x: np.ndarray,
    w: np.ndarray,
    r_kill: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    is_tumor_mask: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_cut: float,
    caf_barrier_strength: float,
    killing_boost: float,
    jux_kill_out: np.ndarray,
) -> None:
    inv_r_cut = 1.0 / r_cut
    for i in range(n):
        _jux_kill_cell_body(
            i, x, w, r_kill, rho_caf, cell_type, num_cell_types, is_tumor_mask,
            n_bins_x, cell_bin, bin_offsets, sorted_idx, r_cut, inv_r_cut,
            caf_barrier_strength, killing_boost, jux_kill_out,
        )


@njit(parallel=True, cache=True)
def _compute_jux_kill_par(
    x: np.ndarray,
    w: np.ndarray,
    r_kill: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    is_tumor_mask: np.ndarray,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_cut: float,
    caf_barrier_strength: float,
    killing_boost: float,
    jux_kill_out: np.ndarray,
) -> None:
    inv_r_cut = 1.0 / r_cut
    for i in prange(n):
        _jux_kill_cell_body(
            i, x, w, r_kill, rho_caf, cell_type, num_cell_types, is_tumor_mask,
            n_bins_x, cell_bin, bin_offsets, sorted_idx, r_cut, inv_r_cut,
            caf_barrier_strength, killing_boost, jux_kill_out,
        )


@njit(cache=True)
def _compute_two_grid_grads_seq(
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    G: int,
    dx_grid: float,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in range(G):
        for j in range(G):
            if i == 0:
                grad_cx[i, j] = (c_grid[1, j] - c_grid[0, j]) * inv_dx
                grad_qx[i, j] = (q_grid[1, j] - q_grid[0, j]) * inv_dx
            elif i == G - 1:
                grad_cx[i, j] = (c_grid[G - 1, j] - c_grid[G - 2, j]) * inv_dx
                grad_qx[i, j] = (q_grid[G - 1, j] - q_grid[G - 2, j]) * inv_dx
            else:
                grad_cx[i, j] = (c_grid[i + 1, j] - c_grid[i - 1, j]) * inv_2dx
                grad_qx[i, j] = (q_grid[i + 1, j] - q_grid[i - 1, j]) * inv_2dx

            if j == 0:
                grad_cy[i, j] = (c_grid[i, 1] - c_grid[i, 0]) * inv_dx
                grad_qy[i, j] = (q_grid[i, 1] - q_grid[i, 0]) * inv_dx
            elif j == G - 1:
                grad_cy[i, j] = (c_grid[i, G - 1] - c_grid[i, G - 2]) * inv_dx
                grad_qy[i, j] = (q_grid[i, G - 1] - q_grid[i, G - 2]) * inv_dx
            else:
                grad_cy[i, j] = (c_grid[i, j + 1] - c_grid[i, j - 1]) * inv_2dx
                grad_qy[i, j] = (q_grid[i, j + 1] - q_grid[i, j - 1]) * inv_2dx


@njit(parallel=True, cache=True)
def _compute_two_grid_grads_par(
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    G: int,
    dx_grid: float,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in prange(G):
        for j in range(G):
            if i == 0:
                grad_cx[i, j] = (c_grid[1, j] - c_grid[0, j]) * inv_dx
                grad_qx[i, j] = (q_grid[1, j] - q_grid[0, j]) * inv_dx
            elif i == G - 1:
                grad_cx[i, j] = (c_grid[G - 1, j] - c_grid[G - 2, j]) * inv_dx
                grad_qx[i, j] = (q_grid[G - 1, j] - q_grid[G - 2, j]) * inv_dx
            else:
                grad_cx[i, j] = (c_grid[i + 1, j] - c_grid[i - 1, j]) * inv_2dx
                grad_qx[i, j] = (q_grid[i + 1, j] - q_grid[i - 1, j]) * inv_2dx

            if j == 0:
                grad_cy[i, j] = (c_grid[i, 1] - c_grid[i, 0]) * inv_dx
                grad_qy[i, j] = (q_grid[i, 1] - q_grid[i, 0]) * inv_dx
            elif j == G - 1:
                grad_cy[i, j] = (c_grid[i, G - 1] - c_grid[i, G - 2]) * inv_dx
                grad_qy[i, j] = (q_grid[i, G - 1] - q_grid[i, G - 2]) * inv_dx
            else:
                grad_cy[i, j] = (c_grid[i, j + 1] - c_grid[i, j - 1]) * inv_2dx
                grad_qy[i, j] = (q_grid[i, j + 1] - q_grid[i, j - 1]) * inv_2dx


@njit(inline="always")
def _cic_gather_tme_body(
    i: int,
    x: np.ndarray,
    cell_type: np.ndarray,
    num_cell_types: int,
    w_c_grad: np.ndarray,
    w_q_grad: np.ndarray,
    L: float,
    inv_dx: float,
    g_max: float,
    i_max: int,
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_drive_out: np.ndarray,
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
    q_val = (
        a00 * q_grid[i0, j0]
        + a10 * q_grid[i1, j0]
        + a01 * q_grid[i0, j1]
        + a11 * q_grid[i1, j1]
    )
    gcx = (
        a00 * grad_cx[i0, j0]
        + a10 * grad_cx[i1, j0]
        + a01 * grad_cx[i0, j1]
        + a11 * grad_cx[i1, j1]
    )
    gcy = (
        a00 * grad_cy[i0, j0]
        + a10 * grad_cy[i1, j0]
        + a01 * grad_cy[i0, j1]
        + a11 * grad_cy[i1, j1]
    )
    gqx = (
        a00 * grad_qx[i0, j0]
        + a10 * grad_qx[i1, j0]
        + a01 * grad_qx[i0, j1]
        + a11 * grad_qx[i1, j1]
    )
    gqy = (
        a00 * grad_qy[i0, j0]
        + a10 * grad_qy[i1, j0]
        + a01 * grad_qy[i0, j1]
        + a11 * grad_qy[i1, j1]
    )

    ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
    wc = w_c_grad[ti]
    wq = w_q_grad[ti]
    gdx = wc * gcx + wq * gqx
    gdy = wc * gcy + wq * gqy

    grad_drive_out[i, 0] = gdx
    grad_drive_out[i, 1] = gdy
    u_out[i, 0] = c_val
    u_out[i, 1] = q_val
    u_out[i, 2] = rho_loc[i]
    u_out[i, 3] = math.sqrt(gdx * gdx + gdy * gdy + 1e-16)


@njit(cache=True)
def _cic_gather_tme_seq(
    x: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    w_c_grad: np.ndarray,
    w_q_grad: np.ndarray,
    G: int,
    L: float,
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_drive_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in range(n):
        _cic_gather_tme_body(
            i, x, cell_type, num_cell_types, w_c_grad, w_q_grad,
            L, inv_dx, g_max, i_max,
            c_grid, q_grid, grad_cx, grad_cy, grad_qx, grad_qy, rho_loc,
            u_out, grad_drive_out,
        )


@njit(parallel=True, cache=True)
def _cic_gather_tme_par(
    x: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    w_c_grad: np.ndarray,
    w_q_grad: np.ndarray,
    G: int,
    L: float,
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_drive_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2
    for i in prange(n):
        _cic_gather_tme_body(
            i, x, cell_type, num_cell_types, w_c_grad, w_q_grad,
            L, inv_dx, g_max, i_max,
            c_grid, q_grid, grad_cx, grad_cy, grad_qx, grad_qy, rho_loc,
            u_out, grad_drive_out,
        )


@njit(cache=True)
def _cic_splat_tme_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    V_max: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    q_sec_base: np.ndarray,
    chemokine_secretion_scale: float,
    K_hyp: float,
    beta_hyp: float,
    G: int,
    L: float,
    K_m: float,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    s_q: np.ndarray,
) -> None:
    """Race-free sequential O(N) CIC splat for rho_m, kappa_c, and chemokine source s_q >= 0."""
    for p in range(G):
        for q in range(G):
            rho_m[p, q] = 0.0
            kappa_c[p, q] = 0.0
            s_q[p, q] = 0.0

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

        vmax_i = V_max[i]
        v_pos = vmax_i if vmax_i > 0.0 else 0.0
        kc_i = wi * (v_pos / (K_m + ci))

        ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
        hyp_factor = 1.0 + beta_hyp * (K_hyp / (K_hyp + ci))
        sq_i = chemokine_secretion_scale * q_sec_base[ti] * hyp_factor * wi
        if sq_i < 0.0:
            sq_i = 0.0

        rho_m[i0, j0] += a00 * mi
        rho_m[i1, j0] += a10 * mi
        rho_m[i0, j1] += a01 * mi
        rho_m[i1, j1] += a11 * mi

        kappa_c[i0, j0] += a00 * kc_i
        kappa_c[i1, j0] += a10 * kc_i
        kappa_c[i0, j1] += a01 * kc_i
        kappa_c[i1, j1] += a11 * kc_i

        if sq_i > 0.0:
            s_q[i0, j0] += a00 * sq_i
            s_q[i1, j0] += a10 * sq_i
            s_q[i0, j1] += a01 * sq_i
            s_q[i1, j1] += a11 * sq_i


@njit(cache=True)
def _pde_solve_tme_seq(
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    s_q: np.ndarray,
    rhs_c: np.ndarray,
    rhs_q: np.ndarray,
    c_ext: float,
    q_ext: float,
    gamma_0: float,
    rho_seal: float,
    gamma_q_scale: float,
    alpha_c: float,
    alpha_q: float,
    dt_sub: float,
    lambda_q: float,
    M_pde: int,
    K_rb: int,
    G: int,
) -> None:
    """Unconditional-positivity 2-field Patankar-IMEX RB-GS PDE solver for (c, q)."""
    inv_seal = 1.0 / rho_seal
    for i in range(G):
        for j in range(G):
            gamma_bath[i, j] = gamma_0 * math.exp(-rho_m[i, j] * inv_seal)

    four_ac = 4.0 * alpha_c
    four_aq = 4.0 * alpha_q

    for _sub in range(M_pde):
        for j in range(G):
            c_grid[0, j] = c_ext
            c_grid[G - 1, j] = c_ext
            q_grid[0, j] = q_ext
            q_grid[G - 1, j] = q_ext
        for i in range(G):
            c_grid[i, 0] = c_ext
            c_grid[i, G - 1] = c_ext
            q_grid[i, 0] = q_ext
            q_grid[i, G - 1] = q_ext

        for i in range(1, G - 1):
            for j in range(1, G - 1):
                gb = gamma_bath[i, j]
                rhs_c[i, j] = c_grid[i, j] + dt_sub * (gb * c_ext)
                rhs_q[i, j] = q_grid[i, j] + dt_sub * (gamma_q_scale * gb * q_ext + s_q[i, j])

        for _sweep in range(K_rb):
            # Red parity = 0
            for i in range(1, G - 1):
                j_start = 1 + ((0 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    gb = gamma_bath[i, j]
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (
                        1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac
                    )
                    nbr_q = q_grid[i - 1, j] + q_grid[i + 1, j] + q_grid[i, j - 1] + q_grid[i, j + 1]
                    q_grid[i, j] = (rhs_q[i, j] + alpha_q * nbr_q) / (
                        1.0 + dt_sub * (gamma_q_scale * gb + lambda_q) + four_aq
                    )
            # Black parity = 1
            for i in range(1, G - 1):
                j_start = 1 + ((1 - (i + 1)) & 1)
                for j in range(j_start, G - 1, 2):
                    gb = gamma_bath[i, j]
                    nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                    c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (
                        1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac
                    )
                    nbr_q = q_grid[i - 1, j] + q_grid[i + 1, j] + q_grid[i, j - 1] + q_grid[i, j + 1]
                    q_grid[i, j] = (rhs_q[i, j] + alpha_q * nbr_q) / (
                        1.0 + dt_sub * (gamma_q_scale * gb + lambda_q) + four_aq
                    )


@njit(inline="always")
def _tme_pos_step_body(
    i: int,
    x: np.ndarray,
    w: np.ndarray,
    F_mech: np.ndarray,
    grad_drive: np.ndarray,
    chi: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    num_cell_types: int,
    kappa_mob: np.ndarray,
    mech_mob: np.ndarray,
    is_inf_mask: np.ndarray,
    caf_barrier_strength: float,
    dt_mech: float,
    mu_mech: float,
    eps_g2: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
    gdx = grad_drive[i, 0]
    gdy = grad_drive[i, 1]
    inv_gn = 1.0 / math.sqrt(gdx * gdx + gdy * gdy + eps_g2)
    chemo = w[i] * kappa_mob[ti] * chi[i]
    mob_damp = 1.0 / (1.0 + caf_barrier_strength * rho_caf[i] * is_inf_mask[ti])
    mmob = mech_mob[ti]

    vx = mmob * mu_mech * F_mech[i, 0] + mob_damp * chemo * gdx * inv_gn
    vy = mmob * mu_mech * F_mech[i, 1] + mob_damp * chemo * gdy * inv_gn
    nx = x[i, 0] + dt_mech * vx
    ny = x[i, 1] + dt_mech * vy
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
def _tme_pos_step_seq(
    x: np.ndarray,
    w: np.ndarray,
    F_mech: np.ndarray,
    grad_drive: np.ndarray,
    chi: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    kappa_mob: np.ndarray,
    mech_mob: np.ndarray,
    is_inf_mask: np.ndarray,
    caf_barrier_strength: float,
    dt_mech: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in range(n):
        _tme_pos_step_body(
            i, x, w, F_mech, grad_drive, chi, rho_caf, cell_type, num_cell_types,
            kappa_mob, mech_mob, is_inf_mask, caf_barrier_strength, dt_mech, mu_mech, eps_g2, bound, x_out,
        )


@njit(parallel=True, cache=True)
def _tme_pos_step_par(
    x: np.ndarray,
    w: np.ndarray,
    F_mech: np.ndarray,
    grad_drive: np.ndarray,
    chi: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    kappa_mob: np.ndarray,
    mech_mob: np.ndarray,
    is_inf_mask: np.ndarray,
    caf_barrier_strength: float,
    dt_mech: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    x_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in prange(n):
        _tme_pos_step_body(
            i, x, w, F_mech, grad_drive, chi, rho_caf, cell_type, num_cell_types,
            kappa_mob, mech_mob, is_inf_mask, caf_barrier_strength, dt_mech, mu_mech, eps_g2, bound, x_out,
        )


@njit(inline="always")
def _tme_bio_body(
    i: int,
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    jux_kill_flux: np.ndarray,
    cell_type: np.ndarray,
    num_cell_types: int,
    prol_scale: np.ndarray,
    death_scale: np.ndarray,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
    r_prol_eff_out: np.ndarray,
    r_death_eff_out: np.ndarray,
) -> None:
    ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
    wi = w[i]
    di = d[i]
    # Live cells (w >= 1e-3) proliferate and die; dead debris cells decay via lambda_clr
    live = 1.0 if wi >= 1e-3 else 0.0
    rp_eff = live * prol_scale[ti] * r_prol[i]
    rd_eff = live * (death_scale[ti] * r_death[i] + jux_kill_flux[i])

    wn = wi + dt * (rp_eff - rd_eff) * wi
    if wn < 0.0:
        wn = 0.0
    elif wn > 1.0:
        wn = 1.0
    w_out[i] = wn

    dn = di + dt * (eta_deb * rd_eff * wi - lambda_clr * di)
    if dn < 0.0:
        dn = 0.0
    elif dn > 1.0:
        dn = 1.0
    d_out[i] = dn

    r_prol_eff_out[i] = rp_eff
    r_death_eff_out[i] = rd_eff


@njit(cache=True)
def _tme_bio_seq(
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    jux_kill_flux: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    prol_scale: np.ndarray,
    death_scale: np.ndarray,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
    r_prol_eff_out: np.ndarray,
    r_death_eff_out: np.ndarray,
) -> None:
    for i in range(n):
        _tme_bio_body(
            i, w, d, r_prol, r_death, jux_kill_flux, cell_type, num_cell_types,
            prol_scale, death_scale, dt, eta_deb, lambda_clr,
            w_out, d_out, r_prol_eff_out, r_death_eff_out,
        )


@njit(parallel=True, cache=True)
def _tme_bio_par(
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    jux_kill_flux: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    prol_scale: np.ndarray,
    death_scale: np.ndarray,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
    w_out: np.ndarray,
    d_out: np.ndarray,
    r_prol_eff_out: np.ndarray,
    r_death_eff_out: np.ndarray,
) -> None:
    for i in prange(n):
        _tme_bio_body(
            i, w, d, r_prol, r_death, jux_kill_flux, cell_type, num_cell_types,
            prol_scale, death_scale, dt, eta_deb, lambda_clr,
            w_out, d_out, r_prol_eff_out, r_death_eff_out,
        )


# ==============================================================================
# Public Metrics & Conservation Helpers
# ==============================================================================


def compute_tme_metrics(state: TMEState) -> Dict[str, float]:
    """Compute macroscopic tumor, immune infiltration, and field metrics."""
    w = state.w
    ct = state.cell_type
    live = w >= LIVE_BIOMASS_THRESH

    tumor_live = live & (ct == TUMOR)
    tcell_live = live & (ct == CD8_TCELL)
    mac_live = live & (ct == MACROPHAGE)
    caf_live = live & (ct == CAF)

    tumor_biomass = float(np.sum(w[tumor_live]))
    init_bio = float(state.initial_tumor_biomass)
    tumor_survival = float(tumor_biomass / init_bio) if init_bio > 1e-12 else 0.0

    tumor_count = float(np.sum(tumor_live))
    tcell_count = float(np.sum(tcell_live))
    macrophage_count = float(np.sum(mac_live))
    caf_count = float(np.sum(caf_live))

    if np.any(tcell_live):
        r_tc = np.hypot(state.x[tcell_live, 0], state.x[tcell_live, 1])
        in_core = r_tc <= float(state.R_core)
        core_tcell_infiltration = float(np.mean(in_core))
        mean_tcell_radius = float(np.mean(r_tc))
        margin_tcell_fraction = float(1.0 - core_tcell_infiltration)
    else:
        core_tcell_infiltration = 0.0
        mean_tcell_radius = 0.0
        margin_tcell_fraction = 0.0

    return {
        "tumor_biomass": tumor_biomass,
        "tumor_survival": tumor_survival,
        "tumor_count": tumor_count,
        "tcell_count": tcell_count,
        "macrophage_count": macrophage_count,
        "caf_count": caf_count,
        "core_tcell_infiltration": core_tcell_infiltration,
        "mean_tcell_radius": mean_tcell_radius,
        "margin_tcell_fraction": margin_tcell_fraction,
        "mean_c": float(np.mean(state.c_grid)),
        "mean_q": float(np.mean(state.q_grid)),
        "max_q": float(np.max(state.q_grid)),
    }


def compute_tme_conservation(
    V_max: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    c_ext: float,
) -> Dict[str, float]:
    """Verify conservation residual, rate positivity, field bounds, and finiteness."""
    res = compute_conservation_residual(
        V_max=V_max,
        r_prol=r_prol,
        r_death=r_death,
        c_grid=c_grid,
        p_grid=q_grid,
        c_max_bound=float(c_ext),
        p_max_bound=None,
    )
    c_arr = np.asarray(c_grid, dtype=np.float64)
    q_arr = np.asarray(q_grid, dtype=np.float64)
    v_arr = np.asarray(V_max, dtype=np.float64)
    rp_arr = np.asarray(r_prol, dtype=np.float64)
    rd_arr = np.asarray(r_death, dtype=np.float64)

    all_finite = bool(
        np.all(np.isfinite(c_arr))
        and np.all(np.isfinite(q_arr))
        and np.all(np.isfinite(v_arr))
        and np.all(np.isfinite(rp_arr))
        and np.all(np.isfinite(rd_arr))
    )
    min_c = float(np.min(c_arr)) if c_arr.size > 0 and np.all(np.isfinite(c_arr)) else float("nan")
    max_c = float(np.max(c_arr)) if c_arr.size > 0 and np.all(np.isfinite(c_arr)) else float("nan")
    min_q = float(np.min(q_arr)) if q_arr.size > 0 and np.all(np.isfinite(q_arr)) else float("nan")
    max_q = float(np.max(q_arr)) if q_arr.size > 0 and np.all(np.isfinite(q_arr)) else float("nan")

    out = dict(res)
    out.update(
        {
            "min_c": min_c,
            "max_c": max_c,
            "min_q": min_q,
            "max_q": max_q,
            "all_finite": 1.0 if all_finite else 0.0,
        }
    )
    return out


# ==============================================================================
# TMESimulator
# ==============================================================================


class TMESimulator:
    """2-Field Patankar-IMEX + O(N) Cell-List Immune-TME Simulator."""

    def __init__(
        self,
        cfg: TMERegimeConfig,
        model_or_weights: Union[FiLMTANCell, FiLMNumpyWeights],
        use_numba: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg

        if isinstance(model_or_weights, FiLMNumpyWeights):
            self.weights: Optional[FiLMNumpyWeights] = model_or_weights
            self.model: Optional[FiLMTANCell] = None
            self.use_numba = True if use_numba is None else bool(use_numba)
            if not self.use_numba:
                raise ValueError("use_numba=False requires a FiLMTANCell PyTorch module.")
        elif isinstance(model_or_weights, FiLMTANCell):
            self.model = model_or_weights
            self.use_numba = True if use_numba is None else bool(use_numba)
            self.weights = extract_film_numpy_weights(model_or_weights, dtype=np.float64)
        else:
            raise TypeError(
                f"Expected FiLMTANCell or FiLMNumpyWeights, got {type(model_or_weights)!r}."
            )

        # Branchless type lookup arrays
        self._kappa_mob = np.asarray(cfg.kappa_mob, dtype=np.float64)
        self._mech_mob = np.asarray(cfg.mech_mob, dtype=np.float64)
        self._q_sec_base = np.asarray(cfg.q_sec_base, dtype=np.float64)
        self._w_c_grad = np.asarray(cfg.w_c_grad, dtype=np.float64)
        self._w_q_grad = np.asarray(cfg.w_q_grad, dtype=np.float64)
        self._prol_scale = np.asarray(cfg.prol_scale, dtype=np.float64)
        self._death_scale = np.asarray(cfg.death_scale, dtype=np.float64)
        self._is_tumor_mask = np.asarray(cfg.is_tumor_mask, dtype=np.float64)
        self._is_caf_mask = np.asarray(cfg.is_caf_mask, dtype=np.float64)
        self._is_inf_mask = np.asarray(cfg.is_infiltrating_mask, dtype=np.float64)

        self._allocate_scratch(int(cfg.max_cells), int(cfg.G), int(cfg.W))
        if self.use_numba:
            self.warmup()

    def _allocate_scratch(self, max_cells: int, G: int, W: int) -> None:
        cfg = self.cfg
        self._cap = int(max_cells)
        self._G = int(G)
        self._W = int(W)

        self._x_act = np.zeros((max_cells, 2), dtype=np.float64)
        self._x_sub = np.zeros((max_cells, 2), dtype=np.float64)
        self._x_post = np.zeros((max_cells, 2), dtype=np.float64)
        self._z_act = np.zeros((max_cells, 4), dtype=np.float64)
        self._z_next = np.zeros((max_cells, 4), dtype=np.float64)
        self._H_act = np.zeros((max_cells, W, 4), dtype=np.float64)
        self._H_next = np.zeros((max_cells, W, 4), dtype=np.float64)
        self._w_act = np.zeros((max_cells,), dtype=np.float64)
        self._d_act = np.zeros((max_cells,), dtype=np.float64)
        self._m_act = np.zeros((max_cells,), dtype=np.float64)
        self._ct_act = np.zeros((max_cells,), dtype=np.uint8)

        self._F_mech = np.zeros((max_cells, 2), dtype=np.float64)
        self._rho_loc = np.zeros((max_cells,), dtype=np.float64)
        self._rho_caf = np.zeros((max_cells,), dtype=np.float64)
        self._u_act = np.zeros((max_cells, 4), dtype=np.float64)
        self._grad_drive = np.zeros((max_cells, 2), dtype=np.float64)

        self._V_max = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol = np.zeros((max_cells,), dtype=np.float64)
        self._r_death = np.zeros((max_cells,), dtype=np.float64)
        self._chi = np.zeros((max_cells,), dtype=np.float64)
        self._r_kill = np.zeros((max_cells,), dtype=np.float64)
        self._jux_kill = np.zeros((max_cells,), dtype=np.float64)

        self._w_pre = np.zeros((max_cells,), dtype=np.float64)
        self._d_pre = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_eff = np.zeros((max_cells,), dtype=np.float64)
        self._r_death_eff = np.zeros((max_cells,), dtype=np.float64)

        self._h_bin = float(cfg.r_cut)
        self._n_bins_x = max(1, int(math.ceil((2.0 * float(cfg.L)) / self._h_bin)))
        n_bins = self._n_bins_x * self._n_bins_x
        self._cell_bin = np.zeros((max_cells,), dtype=np.int32)
        self._sorted_idx = np.zeros((max_cells,), dtype=np.int32)
        self._bin_counts = np.zeros((n_bins,), dtype=np.int32)
        self._bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
        self._bin_cursor = np.zeros((n_bins,), dtype=np.int32)

        self._grad_cx = np.zeros((G, G), dtype=np.float64)
        self._grad_cy = np.zeros((G, G), dtype=np.float64)
        self._grad_qx = np.zeros((G, G), dtype=np.float64)
        self._grad_qy = np.zeros((G, G), dtype=np.float64)
        self._rho_m = np.zeros((G, G), dtype=np.float64)
        self._gamma_bath = np.zeros((G, G), dtype=np.float64)
        self._kappa_c = np.zeros((G, G), dtype=np.float64)
        self._s_q = np.zeros((G, G), dtype=np.float64)
        self._rhs_c = np.zeros((G, G), dtype=np.float64)
        self._rhs_q = np.zeros((G, G), dtype=np.float64)

    def warmup(self) -> None:
        """Pre-compile Numba @njit kernels on tiny scratch buffers."""
        if self.weights is None:
            return
        cfg = self.cfg
        n_d = 8
        G_d = 8
        W_d = self.weights.backbone.window_size
        nbx = 8
        nb = nbx * nbx

        x_d = np.linspace(-0.2, 0.2, n_d * 2, dtype=np.float64).reshape(n_d, 2)
        m_d = np.full((n_d,), 0.65, dtype=np.float64)
        w_d = np.full((n_d,), 0.65, dtype=np.float64)
        d_d = np.zeros((n_d,), dtype=np.float64)
        ct_d = np.arange(n_d, dtype=np.uint8) % NUM_CELL_TYPES
        z_d = np.zeros((n_d, 4), dtype=np.float64)
        H_d = np.zeros((n_d, W_d, 4), dtype=np.float64)
        u_d = np.zeros((n_d, 4), dtype=np.float64)
        gd_d = np.zeros((n_d, 2), dtype=np.float64)
        F_d = np.zeros((n_d, 2), dtype=np.float64)
        rl_d = np.zeros((n_d,), dtype=np.float64)
        rc_d = np.zeros((n_d,), dtype=np.float64)
        zn_d = np.zeros_like(z_d)
        Hn_d = np.zeros_like(H_d)
        vm_d = np.zeros((n_d,), dtype=np.float64)
        rp_d = np.zeros((n_d,), dtype=np.float64)
        rd_d = np.zeros((n_d,), dtype=np.float64)
        ch_d = np.zeros((n_d,), dtype=np.float64)
        rk_d = np.zeros((n_d,), dtype=np.float64)
        jk_d = np.zeros((n_d,), dtype=np.float64)
        xo_d = np.zeros_like(x_d)
        wo_d = np.zeros_like(w_d)
        do_d = np.zeros_like(d_d)
        rpe_d = np.zeros_like(rp_d)
        rde_d = np.zeros_like(rd_d)

        cb = np.zeros((n_d,), dtype=np.int32)
        si = np.zeros((n_d,), dtype=np.int32)
        bc = np.zeros((nb,), dtype=np.int32)
        bo = np.zeros((nb + 1,), dtype=np.int32)
        bcur = np.zeros((nb,), dtype=np.int32)

        _build_cell_list_seq(x_d, n_d, 1.0, 1.0 / 0.25, nbx, cb, bc, bo, bcur, si)
        for fn_f in (_compute_tme_forces_seq, _compute_tme_forces_par):
            fn_f(
                x_d, m_d, ct_d, n_d, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
                nbx, cb, bo, si, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, 0.0,
                F_d, rl_d, rc_d,
            )
        for fn_k in (_compute_jux_kill_seq, _compute_jux_kill_par):
            fn_k(
                x_d, w_d, rk_d, rc_d, ct_d, n_d, NUM_CELL_TYPES, self._is_tumor_mask,
                nbx, cb, bo, si, cfg.r_cut, 1.0, 1.0, jk_d,
            )

        g1 = np.ones((G_d, G_d), dtype=np.float64)
        g2 = np.zeros((G_d, G_d), dtype=np.float64)
        gcx, gcy, gqx, gqy = g2.copy(), g2.copy(), g2.copy(), g2.copy()
        _compute_two_grid_grads_seq(g1, g2, G_d, 2.0 / (G_d - 1), gcx, gcy, gqx, gqy)
        _compute_two_grid_grads_par(g1, g2, G_d, 2.0 / (G_d - 1), gcx, gcy, gqx, gqy)

        for fn_g in (_cic_gather_tme_seq, _cic_gather_tme_par):
            fn_g(
                x_d, ct_d, n_d, NUM_CELL_TYPES, self._w_c_grad, self._w_q_grad,
                G_d, 1.0, g1, g2, gcx, gcy, gqx, gqy, rl_d, u_d, gd_d,
            )

        film_tan_step_into(
            u_d, z_d, H_d, ct_d, n_d, self.weights, float(cfg.dt),
            zn_d, Hn_d, vm_d, rp_d, rd_d, ch_d, rk_d,
        )

        rm_d, kc_d, sq_d, gb_d = g2.copy(), g2.copy(), g2.copy(), g2.copy()
        rc_grid, rq_grid = g2.copy(), g2.copy()
        _cic_splat_tme_seq(
            x_d, w_d, m_d, u_d, vm_d, ct_d, n_d, NUM_CELL_TYPES,
            self._q_sec_base, 1.0, cfg.K_hyp, cfg.beta_hyp,
            G_d, 1.0, cfg.K_m, rm_d, kc_d, sq_d,
        )
        _pde_solve_tme_seq(
            g1, g2.copy(), rm_d, gb_d, kc_d, sq_d, rc_grid, rq_grid,
            1.0, 0.0, cfg.gamma_0, cfg.rho_seal, cfg.gamma_q_scale,
            0.05, 0.05, 0.0625, cfg.lambda_q, 1, 1, G_d,
        )

        for fn_p in (_tme_pos_step_seq, _tme_pos_step_par):
            fn_p(
                x_d, w_d, F_d, gd_d, ch_d, rc_d, ct_d, n_d, NUM_CELL_TYPES,
                self._kappa_mob, self._mech_mob, self._is_inf_mask, 0.15, cfg.dt_mech, cfg.mu_mech,
                cfg.eps_g, cfg.L - cfg.r_eq, xo_d,
            )
        for fn_b in (_tme_bio_seq, _tme_bio_par):
            fn_b(
                w_d, d_d, rp_d, rd_d, jk_d, ct_d, n_d, NUM_CELL_TYPES,
                self._prol_scale, self._death_scale, float(cfg.dt), cfg.eta_deb,
                cfg.lambda_clr, wo_d, do_d, rpe_d, rde_d,
            )

    def _compute_initial_sensory(
        self,
        x_act: np.ndarray,
        m_act: np.ndarray,
        ct_act: np.ndarray,
        c_grid: np.ndarray,
        q_grid: np.ndarray,
    ) -> np.ndarray:
        """Compute initial sensory vectors u(0) for active cells."""
        n = int(x_act.shape[0])
        if n == 0:
            return np.zeros((0, 4), dtype=np.float64)
        cfg = self.cfg
        G = int(cfg.G)
        if n > self._cap or G != self._G:
            self._allocate_scratch(max(n, self._cap), G, int(cfg.W))

        _build_cell_list_seq(
            x_act, n, float(cfg.L), 1.0 / self._h_bin, self._n_bins_x,
            self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
        )
        forces_fn = _compute_tme_forces_seq if n <= _PARALLEL_CELL_THRESHOLD else _compute_tme_forces_par
        forces_fn(
            x_act, m_act, ct_act, n, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
            self._n_bins_x, self._cell_bin, self._bin_offsets, self._sorted_idx,
            float(cfg.r_eq), float(cfg.r_cut), float(cfg.k_rep), float(cfg.k_adh), 0.0,
            self._F_mech, self._rho_loc, self._rho_caf,
        )
        grad_fn = _compute_two_grid_grads_seq if G <= _PARALLEL_GRID_THRESHOLD else _compute_two_grid_grads_par
        grad_fn(
            c_grid, q_grid, G, cfg.dx,
            self._grad_cx, self._grad_cy, self._grad_qx, self._grad_qy,
        )
        gather_fn = _cic_gather_tme_seq if n <= _PARALLEL_CELL_THRESHOLD else _cic_gather_tme_par
        gather_fn(
            x_act, ct_act, n, NUM_CELL_TYPES, self._w_c_grad, self._w_q_grad,
            G, float(cfg.L), c_grid, q_grid,
            self._grad_cx, self._grad_cy, self._grad_qx, self._grad_qy,
            self._rho_loc, self._u_act, self._grad_drive,
        )
        return self._u_act[:n].copy()

    def init_state(self, seed: int = 0) -> TMEState:
        """Initialize heterogeneous 4-cell-type iTME state deterministically from seed."""
        cfg = self.cfg
        rng = np.random.default_rng(int(seed))
        max_cells = int(cfg.max_cells)
        G = int(cfg.G)
        W = int(cfg.W)
        bound = float(cfg.L) - float(cfg.r_eq)
        R_tumor = float(cfg.R_tumor)

        x = np.zeros((max_cells, 2), dtype=np.float64)
        z = np.zeros((max_cells, 4), dtype=np.float64)
        H = np.zeros((max_cells, W, 4), dtype=np.float64)
        w = np.zeros((max_cells,), dtype=np.float64)
        d = np.zeros((max_cells,), dtype=np.float64)
        cell_type = np.zeros((max_cells,), dtype=np.uint8)

        n_tum = int(cfg.n_tumor)
        n_tc = int(cfg.n_tcell)
        n_mac = int(cfg.n_macrophage)
        n_caf = int(cfg.n_caf)
        n_total = n_tum + n_tc + n_mac + n_caf

        cursor = 0

        # 1. Tumor spheroid core: Vogel golden-angle disk inside [0, R_tumor]
        if n_tum > 0:
            theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
            idx = np.arange(n_tum, dtype=np.float64)
            r_k = R_tumor * np.sqrt((idx + 0.5) / float(n_tum))
            theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
            x[cursor : cursor + n_tum, 0] = r_k * np.cos(theta_k)
            x[cursor : cursor + n_tum, 1] = r_k * np.sin(theta_k)
            x[cursor : cursor + n_tum] += rng.normal(0.0, 0.015 * cfg.r_eq, size=(n_tum, 2))
            cell_type[cursor : cursor + n_tum] = TUMOR
            w[cursor : cursor + n_tum] = float(cfg.w_init)
            cursor += n_tum

        # 2. Resident / peritumoral macrophages inside [0.06, R_tumor + 0.03]
        if n_mac > 0:
            theta0_m = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_m = np.arange(n_mac, dtype=np.float64)
            r_lo_m = 0.06
            r_hi_m = R_tumor + 0.03
            r_m = np.sqrt(r_lo_m**2 + ((idx_m + 0.5) / float(n_mac)) * (r_hi_m**2 - r_lo_m**2))
            th_m = theta0_m + 2.0 * math.pi * idx_m * GOLDEN_ANGLE_INV
            x[cursor : cursor + n_mac, 0] = r_m * np.cos(th_m)
            x[cursor : cursor + n_mac, 1] = r_m * np.sin(th_m)
            x[cursor : cursor + n_mac] += rng.normal(0.0, 0.015 * cfg.r_eq, size=(n_mac, 2))
            cell_type[cursor : cursor + n_mac] = MACROPHAGE
            w[cursor : cursor + n_mac] = float(cfg.w_init)
            cursor += n_mac

        # 3. CD8+ T-cells initialized in peritumoral surveillance zone outside CAF ring
        if n_tc > 0:
            theta0_t = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_t = np.arange(n_tc, dtype=np.float64)
            r_lo_t = R_tumor + 0.12
            r_hi_t = R_tumor + 0.28
            r_t = np.sqrt(r_lo_t**2 + ((idx_t + 0.5) / float(n_tc)) * (r_hi_t**2 - r_lo_t**2))
            th_t = theta0_t + 2.0 * math.pi * idx_t * GOLDEN_ANGLE_INV
            x[cursor : cursor + n_tc, 0] = r_t * np.cos(th_t)
            x[cursor : cursor + n_tc, 1] = r_t * np.sin(th_t)
            x[cursor : cursor + n_tc] += rng.normal(0.0, 0.02 * cfg.r_eq, size=(n_tc, 2))
            cell_type[cursor : cursor + n_tc] = CD8_TCELL
            w[cursor : cursor + n_tc] = float(cfg.w_init)
            cursor += n_tc

        # 4. CAFs in peritumoral stromal ring [R_tumor + 0.03, R_tumor + 0.11]
        if n_caf > 0:
            theta0_c = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_c = np.arange(n_caf, dtype=np.float64)
            r_lo_c = R_tumor + 0.03
            r_hi_c = R_tumor + 0.11
            r_c = np.sqrt(r_lo_c**2 + ((idx_c + 0.5) / float(n_caf)) * (r_hi_c**2 - r_lo_c**2))
            th_c = theta0_c + 2.0 * math.pi * idx_c * GOLDEN_ANGLE_INV
            x[cursor : cursor + n_caf, 0] = r_c * np.cos(th_c)
            x[cursor : cursor + n_caf, 1] = r_c * np.sin(th_c)
            x[cursor : cursor + n_caf] += rng.normal(0.0, 0.01 * cfg.r_eq, size=(n_caf, 2))
            cell_type[cursor : cursor + n_caf] = CAF
            w[cursor : cursor + n_caf] = float(cfg.w_init)
            cursor += n_caf

        if n_total > 0:
            x[:n_total] = np.clip(x[:n_total], -bound, bound)

        c_grid = np.full((G, G), float(cfg.c_ext), dtype=np.float64)
        q_grid = np.full((G, G), float(cfg.q_ext), dtype=np.float64)

        if n_total > 0:
            m_init = np.clip(w[:n_total] + d[:n_total], 0.0, 1.0)
            u0 = self._compute_initial_sensory(
                x[:n_total], m_init, cell_type[:n_total], c_grid, q_grid
            )
            for tw in range(W):
                H[:n_total, tw, :] = u0

        init_tumor_biomass = float(np.sum(w[:n_tum])) if n_tum > 0 else 0.0
        return TMEState(
            x=x,
            z=z,
            H=H,
            w=w,
            d=d,
            cell_type=cell_type,
            c_grid=c_grid,
            q_grid=q_grid,
            t=0.0,
            step_idx=0,
            R_core=R_tumor,
            initial_tumor_biomass=init_tumor_biomass,
        )

    def init_benchmark_spheroid(self, n_cells: int, seed: int = 0) -> TMEState:
        """Initialize a mixed 4-cell-type spheroid (45% Tumor, 25% T-cell, 15% Mac, 15% CAF)."""
        n = int(n_cells)
        cfg = self.cfg
        rng = np.random.default_rng(int(seed))
        max_cells = max(int(cfg.max_cells), n)
        G = int(cfg.G)
        W = int(cfg.W)
        bound = float(cfg.L) - float(cfg.r_eq)

        x = np.zeros((max_cells, 2), dtype=np.float64)
        z = np.zeros((max_cells, 4), dtype=np.float64)
        H = np.zeros((max_cells, W, 4), dtype=np.float64)
        w = np.zeros((max_cells,), dtype=np.float64)
        d = np.zeros((max_cells,), dtype=np.float64)
        cell_type = np.zeros((max_cells,), dtype=np.uint8)

        if n > 0:
            radius = min(0.70, max(0.25, 0.25 * math.sqrt(float(n) / 460.0)))
            theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
            idx = np.arange(n, dtype=np.float64)
            r_k = radius * np.sqrt((idx + 0.5) / float(n))
            theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
            x[:n, 0] = r_k * np.cos(theta_k)
            x[:n, 1] = r_k * np.sin(theta_k)
            x[:n] += rng.normal(0.0, 0.01 * cfg.r_eq, size=(n, 2))
            x[:n] = np.clip(x[:n], -bound, bound)
            w[:n] = float(cfg.w_init)

            # Deterministic 45% / 25% / 15% / 15% cell-type assignment shuffled by seed
            n_tum = int(round(0.45 * n))
            n_tc = int(round(0.25 * n))
            n_mac = int(round(0.15 * n))
            n_caf = max(0, n - n_tum - n_tc - n_mac)
            types = np.empty((n,), dtype=np.uint8)
            types[:n_tum] = TUMOR
            types[n_tum : n_tum + n_tc] = CD8_TCELL
            types[n_tum + n_tc : n_tum + n_tc + n_mac] = MACROPHAGE
            types[n_tum + n_tc + n_mac :] = CAF
            rng.shuffle(types)
            cell_type[:n] = types

        c_grid = np.full((G, G), float(cfg.c_ext), dtype=np.float64)
        q_grid = np.full((G, G), float(cfg.q_ext), dtype=np.float64)

        if n > 0:
            m_init = np.clip(w[:n] + d[:n], 0.0, 1.0)
            u0 = self._compute_initial_sensory(x[:n], m_init, cell_type[:n], c_grid, q_grid)
            for tw in range(W):
                H[:n, tw, :] = u0

        init_tumor_biomass = float(np.sum(w[:n][cell_type[:n] == TUMOR])) if n > 0 else 0.0
        return TMEState(
            x=x,
            z=z,
            H=H,
            w=w,
            d=d,
            cell_type=cell_type,
            c_grid=c_grid,
            q_grid=q_grid,
            t=0.0,
            step_idx=0,
            R_core=float(cfg.R_tumor),
            initial_tumor_biomass=init_tumor_biomass,
        )

    def step(self, state: TMEState) -> Tuple[TMEState, Dict[str, Any]]:
        """Execute one canonical 5-stage macro-step for the 4-cell-type iTME."""
        cfg = self.cfg
        G = int(state.c_grid.shape[0])
        dx_grid = 2.0 * float(cfg.L) / float(G - 1)
        dt_val = float(cfg.dt)
        dt_sub = dt_val / float(cfg.M_pde)
        dt_mech = dt_val / float(cfg.M_mech)
        alpha_c = float(cfg.D_c) * dt_sub / (dx_grid * dx_grid)
        alpha_q = float(cfg.D_q) * dt_sub / (dx_grid * dx_grid)
        bound = float(cfg.L) - float(cfg.r_eq)

        chem_scale, caf_barrier, caf_rep_extra, kill_boost = cfg.effective_knobs(
            state.step_idx
        )

        max_cells = int(state.w.shape[0])
        W = int(state.H.shape[1])
        if max_cells > self._cap or G != self._G or W != self._W:
            self._allocate_scratch(max(max_cells, self._cap), G, W)

        m_all = np.clip(state.w + state.d, 0.0, 1.0)
        active_mask = m_all >= ACTIVE_MASS_THRESH
        active_idx = np.flatnonzero(active_mask)
        n = int(active_idx.size)

        c_next = state.c_grid.copy()
        q_next = state.q_grid.copy()

        if n == 0:
            self._rho_m.fill(0.0)
            self._kappa_c.fill(0.0)
            self._s_q.fill(0.0)
            _pde_solve_tme_seq(
                c_next, q_next, self._rho_m, self._gamma_bath,
                self._kappa_c, self._s_q, self._rhs_c, self._rhs_q,
                float(cfg.c_ext), float(cfg.q_ext), float(cfg.gamma_0), float(cfg.rho_seal),
                float(cfg.gamma_q_scale), alpha_c, alpha_q, dt_sub, float(cfg.lambda_q),
                int(cfg.M_pde), int(cfg.K_rb), G,
            )
            empty_f = np.zeros((0,), dtype=np.float64)
            cons = compute_tme_conservation(
                empty_f, empty_f, empty_f, c_next, q_next, float(cfg.c_ext)
            )
            next_state = TMEState(
                x=state.x.copy(),
                z=state.z.copy(),
                H=state.H.copy(),
                w=state.w.copy(),
                d=state.d.copy(),
                cell_type=state.cell_type.copy(),
                c_grid=c_next,
                q_grid=q_next,
                t=float(state.t + dt_val),
                step_idx=int(state.step_idx + 1),
                R_core=float(state.R_core),
                initial_tumor_biomass=float(state.initial_tumor_biomass),
            )
            aux = {
                "V_max": empty_f,
                "r_prol": empty_f,
                "r_death": empty_f,
                "chi": empty_f,
                "r_kill": empty_f,
                "R_cons": float(cons["R_cons"]),
                "max_z_abs": 0.0,
                "n_active": 0,
                "n_divisions": 0,
            }
            return next_state, aux

        # Gather contiguous active slices into preallocated scratch buffers
        np.take(state.x, active_idx, axis=0, out=self._x_act[:n])
        np.take(state.z, active_idx, axis=0, out=self._z_act[:n])
        np.take(state.H, active_idx, axis=0, out=self._H_act[:n])
        np.take(state.w, active_idx, axis=0, out=self._w_act[:n])
        np.take(state.d, active_idx, axis=0, out=self._d_act[:n])
        np.take(m_all, active_idx, axis=0, out=self._m_act[:n])
        np.take(state.cell_type, active_idx, axis=0, out=self._ct_act[:n])

        x_act = self._x_act[:n]
        z_act = self._z_act[:n]
        H_act = self._H_act[:n]
        w_act = self._w_act[:n]
        d_act = self._d_act[:n]
        m_act = self._m_act[:n]
        ct_act = self._ct_act[:n]

        # Stage 1: O(N) Cell-List Mechanics + CAF Density + 2-Field CIC Sense
        _build_cell_list_seq(
            x_act, n, float(cfg.L), 1.0 / self._h_bin, self._n_bins_x,
            self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
        )
        forces_fn = _compute_tme_forces_seq if n <= _PARALLEL_CELL_THRESHOLD else _compute_tme_forces_par
        forces_fn(
            x_act, m_act, ct_act, n, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
            self._n_bins_x, self._cell_bin, self._bin_offsets, self._sorted_idx,
            float(cfg.r_eq), float(cfg.r_cut), float(cfg.k_rep), float(cfg.k_adh), caf_rep_extra,
            self._F_mech, self._rho_loc, self._rho_caf,
        )
        grad_fn = _compute_two_grid_grads_seq if G <= _PARALLEL_GRID_THRESHOLD else _compute_two_grid_grads_par
        grad_fn(
            c_next, q_next, G, dx_grid,
            self._grad_cx, self._grad_cy, self._grad_qx, self._grad_qy,
        )
        gather_fn = _cic_gather_tme_seq if n <= _PARALLEL_CELL_THRESHOLD else _cic_gather_tme_par
        gather_fn(
            x_act, ct_act, n, NUM_CELL_TYPES, self._w_c_grad, self._w_q_grad,
            G, float(cfg.L), c_next, q_next,
            self._grad_cx, self._grad_cy, self._grad_qx, self._grad_qy,
            self._rho_loc, self._u_act, self._grad_drive,
        )

        # Stage 2: Branchless FiLM-TAN Micro-Model (Numba zero-roundtrip or PyTorch)
        if self.use_numba:
            assert self.weights is not None
            film_tan_step_into(
                self._u_act, z_act, H_act, ct_act, n, self.weights, dt_val,
                self._z_next, self._H_next,
                self._V_max, self._r_prol, self._r_death, self._chi, self._r_kill,
            )
        else:
            assert self.model is not None
            p_first = next(self.model.parameters(), None)
            device = p_first.device if p_first is not None else torch.device("cpu")
            dtype_t = p_first.dtype if p_first is not None else torch.float32
            with torch.no_grad():
                u_t = torch.as_tensor(self._u_act[:n], dtype=dtype_t, device=device)
                z_t = torch.as_tensor(z_act, dtype=dtype_t, device=device)
                H_t = torch.as_tensor(H_act, dtype=dtype_t, device=device)
                ct_t = torch.as_tensor(ct_act, dtype=torch.long, device=device)
                zn_t, Hn_t, rates_t = self.model.forward_step(u_t, z_t, H_t, ct_t, dt_val)
                self._z_next[:n] = zn_t.detach().cpu().numpy().astype(np.float64)
                self._H_next[:n] = Hn_t.detach().cpu().numpy().astype(np.float64)
                self._V_max[:n] = rates_t["V_max"].detach().cpu().numpy().astype(np.float64)
                self._r_prol[:n] = rates_t["r_prol"].detach().cpu().numpy().astype(np.float64)
                self._r_death[:n] = rates_t["r_death"].detach().cpu().numpy().astype(np.float64)
                self._chi[:n] = rates_t["chi"].detach().cpu().numpy().astype(np.float64)
                self._r_kill[:n] = rates_t["r_kill"].detach().cpu().numpy().astype(np.float64)

        # Juxtacrine Contact Killing (inside compiled Numba 3x3 neighbor loop, zero branching)
        jux_fn = _compute_jux_kill_seq if n <= _PARALLEL_CELL_THRESHOLD else _compute_jux_kill_par
        jux_fn(
            x_act, w_act, self._r_kill, self._rho_caf, ct_act, n, NUM_CELL_TYPES,
            self._is_tumor_mask, self._n_bins_x, self._cell_bin, self._bin_offsets,
            self._sorted_idx, float(cfg.r_cut), caf_barrier, kill_boost, self._jux_kill,
        )

        # Stage 3: 2-Field Patankar-IMEX RB-GS PDE
        _cic_splat_tme_seq(
            x_act, w_act, m_act, self._u_act, self._V_max, ct_act, n, NUM_CELL_TYPES,
            self._q_sec_base, chem_scale, float(cfg.K_hyp), float(cfg.beta_hyp),
            G, float(cfg.L), float(cfg.K_m),
            self._rho_m, self._kappa_c, self._s_q,
        )
        _pde_solve_tme_seq(
            c_next, q_next, self._rho_m, self._gamma_bath,
            self._kappa_c, self._s_q, self._rhs_c, self._rhs_q,
            float(cfg.c_ext), float(cfg.q_ext), float(cfg.gamma_0), float(cfg.rho_seal),
            float(cfg.gamma_q_scale), alpha_c, alpha_q, dt_sub, float(cfg.lambda_q),
            int(cfg.M_pde), int(cfg.K_rb), G,
        )

        # Stage 4: Overdamped Position Update (M_mech substeps)
        pos_fn = _tme_pos_step_seq if n <= _PARALLEL_CELL_THRESHOLD else _tme_pos_step_par
        pos_fn(
            x_act, w_act, self._F_mech, self._grad_drive, self._chi, self._rho_caf, ct_act,
            n, NUM_CELL_TYPES, self._kappa_mob, self._mech_mob, self._is_inf_mask, caf_barrier,
            dt_mech, float(cfg.mu_mech), float(cfg.eps_g), bound, self._x_post,
        )
        for _sub_m in range(1, int(cfg.M_mech)):
            np.copyto(self._x_sub[:n], self._x_post[:n])
            _build_cell_list_seq(
                self._x_sub, n, float(cfg.L), 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn(
                self._x_sub, m_act, ct_act, n, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
                self._n_bins_x, self._cell_bin, self._bin_offsets, self._sorted_idx,
                float(cfg.r_eq), float(cfg.r_cut), float(cfg.k_rep), float(cfg.k_adh), caf_rep_extra,
                self._F_mech, self._rho_loc, self._rho_caf,
            )
            pos_fn(
                self._x_sub, w_act, self._F_mech, self._grad_drive, self._chi, self._rho_caf, ct_act,
                n, NUM_CELL_TYPES, self._kappa_mob, self._mech_mob, self._is_inf_mask, caf_barrier,
                dt_mech, float(cfg.mu_mech), float(cfg.eps_g), bound, self._x_post,
            )

        # Stage 5: Biomass, Debris & Deterministic Mitosis
        bio_fn = _tme_bio_seq if n <= _PARALLEL_CELL_THRESHOLD else _tme_bio_par
        bio_fn(
            w_act, d_act, self._r_prol, self._r_death, self._jux_kill, ct_act, n, NUM_CELL_TYPES,
            self._prol_scale, self._death_scale, dt_val, float(cfg.eta_deb), float(cfg.lambda_clr),
            self._w_pre, self._d_pre, self._r_prol_eff, self._r_death_eff,
        )

        x_next = state.x.copy()
        z_next = state.z.copy()
        H_next = state.H.copy()
        w_next = state.w.copy()
        d_next = state.d.copy()
        ct_next = state.cell_type.copy()

        x_next[active_idx] = self._x_post[:n]
        z_next[active_idx] = self._z_next[:n]
        H_next[active_idx] = self._H_next[:n]
        w_next[active_idx] = self._w_pre[:n]
        d_next[active_idx] = self._d_pre[:n]

        # Vacant slots after biomass/debris update
        m_post_all = np.clip(w_next + d_next, 0.0, 1.0)
        vacant_idx = np.flatnonzero(m_post_all < ACTIVE_MASS_THRESH)
        # Clear completely dead slots cleanly
        if vacant_idx.size > 0:
            w_next[vacant_idx] = 0.0
            d_next[vacant_idx] = 0.0
            z_next[vacant_idx] = 0.0
            H_next[vacant_idx] = 0.0

        w_pre_slice = self._w_pre[:n]
        parent_local = np.flatnonzero(w_pre_slice >= float(cfg.w_div))
        k_div = 0
        if parent_local.size > 0 and vacant_idx.size > 0:
            order = np.lexsort((parent_local, -w_pre_slice[parent_local]))
            sorted_parents = parent_local[order]
            k_div = min(int(sorted_parents.size), int(vacant_idx.size))
            p_loc = sorted_parents[:k_div]
            p_sel = active_idx[p_loc]
            v_sel = vacant_idx[:k_div]

            grad_p = self._grad_drive[p_loc]
            grad_norm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
            u_grad = grad_p / grad_norm_p

            angles = 2.0 * math.pi * p_sel.astype(np.float64) * GOLDEN_ANGLE_INV
            u_golden = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
            u_hat = np.where(grad_norm_p > 1e-6, u_grad, u_golden)

            x_daughter = np.clip(x_next[p_sel] + 0.015 * u_hat, -bound, bound)
            half_w = 0.5 * w_next[p_sel]

            x_next[v_sel] = x_daughter
            z_next[v_sel] = z_next[p_sel]
            H_next[v_sel] = H_next[p_sel]
            w_next[p_sel] = half_w
            w_next[v_sel] = half_w
            d_next[v_sel] = 0.0
            ct_next[v_sel] = ct_next[p_sel]

        V_max_slice = self._V_max[:n].copy()
        r_prol_slice = self._r_prol_eff[:n].copy()
        r_death_slice = self._r_death_eff[:n].copy()
        chi_slice = self._chi[:n].copy()
        r_kill_slice = self._r_kill[:n].copy()

        cons = compute_tme_conservation(
            V_max_slice, r_prol_slice, r_death_slice, c_next, q_next, float(cfg.c_ext)
        )
        n_active_post = int(np.sum(np.clip(w_next + d_next, 0.0, 1.0) >= ACTIVE_MASS_THRESH))
        max_z_abs = float(np.max(np.abs(z_next))) if max_cells > 0 else 0.0

        next_state = TMEState(
            x=x_next,
            z=z_next,
            H=H_next,
            w=w_next,
            d=d_next,
            cell_type=ct_next,
            c_grid=c_next,
            q_grid=q_next,
            t=float(state.t + dt_val),
            step_idx=int(state.step_idx + 1),
            R_core=float(state.R_core),
            initial_tumor_biomass=float(state.initial_tumor_biomass),
        )
        aux: Dict[str, Any] = {
            "V_max": V_max_slice,
            "r_prol": r_prol_slice,
            "r_death": r_death_slice,
            "chi": chi_slice,
            "r_kill": r_kill_slice,
            "R_cons": float(cons["R_cons"]),
            "max_z_abs": max_z_abs,
            "n_active": n_active_post,
            "n_divisions": k_div,
        }
        return next_state, aux

    def run(
        self,
        seed: int = 0,
        n_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute full multi-step rollout and collect conservation & trajectory metrics."""
        steps = int(self.cfg.n_steps if n_steps is None else n_steps)
        state = self.init_state(seed=int(seed))

        m0 = compute_tme_metrics(state)
        m0["t"] = float(state.t)
        m0["step_idx"] = int(state.step_idx)
        m0["R_cons"] = 0.0
        trajectory: List[Dict[str, float]] = [m0]

        max_R_cons = 0.0
        min_c = float(np.min(state.c_grid))
        max_c = float(np.max(state.c_grid))
        min_q = float(np.min(state.q_grid))
        max_z_abs = float(np.max(np.abs(state.z))) if state.z.size > 0 else 0.0

        for _ in range(steps):
            state, aux = self.step(state)
            step_R = float(aux["R_cons"])
            if not math.isfinite(step_R) or step_R > max_R_cons:
                max_R_cons = step_R
            min_c = min(min_c, float(np.min(state.c_grid)))
            max_c = max(max_c, float(np.max(state.c_grid)))
            min_q = min(min_q, float(np.min(state.q_grid)))
            max_z_abs = max(max_z_abs, float(aux["max_z_abs"]))

            mt = compute_tme_metrics(state)
            mt["t"] = float(state.t)
            mt["step_idx"] = int(state.step_idx)
            mt["R_cons"] = step_R
            trajectory.append(mt)

        final_metrics = dict(trajectory[-1])
        return {
            "regime": str(self.cfg.name),
            "seed": int(seed),
            "trajectory": trajectory,
            "final_metrics": final_metrics,
            "final_state": state,
            "max_R_cons": float(max_R_cons),
            "min_c": float(min_c),
            "max_c": float(max_c),
            "min_q": float(min_q),
            "max_z_abs": float(max_z_abs),
        }


# ==============================================================================
# Public Rollout & Benchmark Functions (Frozen Signatures)
# ==============================================================================


def run_tme_regime(
    regime_name: str,
    model_or_weights: Union[FiLMTANCell, FiLMNumpyWeights],
    seed: int = 0,
    n_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one of the 3 canonical iTME regimes with the shared FiLM model/weights."""
    cfg = get_regime_config(regime_name, seed=seed)
    sim = TMESimulator(cfg, model_or_weights)
    return sim.run(seed=seed, n_steps=n_steps)


def benchmark_tme_throughput(
    model_or_weights: Union[FiLMTANCell, FiLMNumpyWeights],
    ns: Tuple[int, ...] = (1000, 5000, 10000),
    n_steps: int = 5,
    G: int = 64,
    seed: int = 0,
) -> List[Dict[str, float]]:
    """Benchmark end-to-end Numba CPU rollout scaling on mixed 4-cell-type spheroids."""
    weights = (
        model_or_weights
        if isinstance(model_or_weights, FiLMNumpyWeights)
        else extract_film_numpy_weights(model_or_weights, dtype=np.float64)
    )
    results: List[Dict[str, float]] = []

    for n_cells in ns:
        n_int = int(n_cells)
        cap = max(2048, int(1.25 * n_int))
        cfg = TMERegimeConfig(
            name="benchmark",
            G=int(G),
            n_tumor=0,
            n_tcell=0,
            n_macrophage=0,
            n_caf=0,
            max_cells=cap,
            chemokine_secretion_scale=1.2,
            caf_barrier_strength=0.5,
            caf_rep_extra=0.0,
            killing_boost=1.0,
            n_steps=int(n_steps),
        )
        sim = TMESimulator(cfg, weights, use_numba=True)
        state = sim.init_benchmark_spheroid(n_cells=n_int, seed=int(seed))

        # 1 warmup step (also ensures parallel >2048 kernels are compiled)
        warm_state, _ = sim.step(state)
        del warm_state

        curr_state = state.copy()
        max_R_cons = 0.0
        nan_count = 0

        t0 = time.perf_counter()
        for _ in range(int(n_steps)):
            curr_state, aux = sim.step(curr_state)
            step_R = float(aux["R_cons"])
            if not math.isfinite(step_R):
                nan_count += 1
            elif step_R > max_R_cons:
                max_R_cons = step_R
            if (
                not np.all(np.isfinite(curr_state.x))
                or not np.all(np.isfinite(curr_state.z))
                or not np.all(np.isfinite(curr_state.w))
                or not np.all(np.isfinite(curr_state.c_grid))
                or not np.all(np.isfinite(curr_state.q_grid))
            ):
                nan_count += 1
        elapsed = time.perf_counter() - t0

        ms_per_step = (elapsed / max(1, int(n_steps))) * 1000.0
        cells_per_sec = float(n_int * int(n_steps)) / max(elapsed, 1e-12)
        results.append(
            {
                "N": int(n_int),
                "G": int(G),
                "ms_per_step": float(ms_per_step),
                "cells_per_sec": float(cells_per_sec),
                "max_R_cons": float(max_R_cons),
                "nan_count": int(nan_count),
            }
        )

    return results


__all__ = [
    "TMEState",
    "TMERegimeConfig",
    "TMESimulator",
    "get_regime_config",
    "run_tme_regime",
    "compute_tme_metrics",
    "compute_tme_conservation",
    "benchmark_tme_throughput",
]
