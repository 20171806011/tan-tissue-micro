"""Gene-signature to TAN biophysical state and initial condition mapper."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

# Windows OpenMP / Numba safety guards MUST be applied before importing torch/numba.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"

for _path in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
from scipy.spatial import cKDTree
import torch

from tan_tissue.models import DEFAULT_WINDOW_SIZE, M3TANCell, count_parameters
from tan_tissue.trust_diagnostics import compute_latent_bound_Bz

from .schema_io import GENE_PANELS, SpatialTissueDataset, sanitize_text

# Canonical cell-type constants matching immune_tme_demo.film_tan_model.CellType
TUMOR: int = 0
CD8_TCELL: int = 1
MACROPHAGE: int = 2
CAF: int = 3

# Biophysical constants aligned with SPEC §2.3 & tan_tissue.config.SimConfig
C_EXT_NORM: float = 1.0
PH_BATH: float = 7.40
PH_FLOOR: float = 6.00
PH_CELL_MIN: float = 6.20
PH_CELL_MAX: float = 7.40
BETA_PH: float = 1.0
H_SCALE: float = 0.10
R_CUT_MECH: float = 0.055
DEFAULT_DT_WARMUP: float = 0.25

DEFAULT_M3_CHECKPOINT: Path = _REPO_ROOT / "results" / "checkpoints" / "step1_M3_best.pt"

_MODULE_PANEL_MAP: Tuple[Tuple[str, str], ...] = (
    ("hypoxia_score", "hypoxia"),
    ("prolif_score", "proliferation"),
    ("necrosis_score", "necrosis"),
    ("immune_score", "immune"),
    ("stroma_score", "stroma"),
)


def compute_pH_from_acid(h: Union[np.ndarray, float]) -> np.ndarray:
    """Convert non-negative Warburg acid field ``h`` to extracellular pH in [6.00, 7.40]."""
    h_arr = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    pH = PH_BATH - BETA_PH * np.log10(1.0 + h_arr / H_SCALE)
    return np.clip(pH, PH_FLOOR, PH_BATH)


def compute_acid_from_pH(pH: Union[np.ndarray, float]) -> np.ndarray:
    """Invert extracellular pH in [6.20, 7.40] to initial non-negative Warburg acid ``h_0``."""
    pH_clamped = np.clip(np.asarray(pH, dtype=np.float64), PH_CELL_MIN, PH_BATH)
    h_0 = H_SCALE * (np.power(10.0, (PH_BATH - pH_clamped) / BETA_PH) - 1.0)
    return np.maximum(h_0, 0.0)


def compute_module_scores(dataset: SpatialTissueDataset) -> Dict[str, np.ndarray]:
    """Compute log1p-normalized, z-scored, sigmoid-bounded [0, 1] gene module scores.

    Parameters
    ----------
    dataset:
        Validated ``SpatialTissueDataset`` containing ``counts_matrix`` [N, G_g] and
        ``gene_names``.

    Returns
    -------
    Dict[str, np.ndarray]
        Mapping with the 5 canonical keys:
        ``hypoxia_score``, ``prolif_score``, ``necrosis_score``,
        ``immune_score``, ``stroma_score``.
        Each array has shape ``[N]``, dtype ``float64``, strictly in ``(0, 1)``.
        Missing gene panels safely fall back to ``mean_z = 0.0 -> 0.5``.
    """
    if not isinstance(dataset, SpatialTissueDataset):
        raise TypeError(f"Expected SpatialTissueDataset, got {type(dataset).__name__}")

    counts = np.asarray(dataset.counts_matrix, dtype=np.float64)
    n_obs = counts.shape[0]

    # Library-size normalization to 1e4 with zero-row guard, then log1p
    row_sums = counts.sum(axis=1, keepdims=True)
    denom = np.where(row_sums > 0.0, row_sums, 1.0)
    norm = (counts / denom) * 1e4
    log_expr = np.log1p(norm)

    # Per-gene z-score across observations (std > 1e-8 guard)
    gene_mean = np.mean(log_expr, axis=0, keepdims=True)
    gene_std = np.std(log_expr, axis=0, keepdims=True)
    z_matrix = np.where(
        gene_std > 1e-8,
        (log_expr - gene_mean) / np.where(gene_std > 1e-8, gene_std, 1.0),
        0.0,
    )

    # Case-insensitive gene index lookup
    gene_index: Dict[str, int] = {}
    for j, gname in enumerate(dataset.gene_names):
        key = str(gname).strip().upper()
        if key and key not in gene_index:
            gene_index[key] = j

    scores: Dict[str, np.ndarray] = {}
    for score_key, panel_key in _MODULE_PANEL_MAP:
        panel_genes = GENE_PANELS[panel_key]
        cols = [gene_index[g.upper()] for g in panel_genes if g.upper() in gene_index]
        if cols:
            mean_z = np.mean(z_matrix[:, cols], axis=1)
        else:
            mean_z = np.zeros((n_obs,), dtype=np.float64)
        score = 1.0 / (1.0 + np.exp(-np.clip(mean_z, -20.0, 20.0)))
        scores[score_key] = np.ascontiguousarray(score, dtype=np.float64)

    return scores


@dataclass
class BiophysicalState:
    """Mapped initial biophysical state and dual-model sensory/latent tensors."""

    coords_norm: np.ndarray
    coords_um: np.ndarray
    module_scores: Dict[str, np.ndarray]
    c_0_cell: np.ndarray
    pH_0_cell: np.ndarray
    c_0_grid: np.ndarray
    pH_0_grid: np.ndarray
    h_0_grid: np.ndarray
    q_0_grid: np.ndarray
    stroma_grid: np.ndarray
    cell_type_id: np.ndarray
    cell_type_label: List[str]
    w_0: np.ndarray
    d_0: np.ndarray
    z_0: np.ndarray
    H_0: np.ndarray
    u_0: np.ndarray
    u_film_0: np.ndarray
    H_film_0: np.ndarray
    m3_rates_0: Dict[str, np.ndarray]
    R_core: float
    scale_um_per_unit: float
    center_um: np.ndarray
    platform: Literal["visium", "merfish"]
    sample_id: str
    m3_checkpoint_params: int
    m3_B_z: float

    @property
    def n_obs(self) -> int:
        return int(self.coords_norm.shape[0])

    @property
    def grid_size(self) -> int:
        return int(self.c_0_grid.shape[0])

    def validate(self) -> Dict[str, Any]:
        """Verify finiteness, domain bounds, physical ranges, and latent contraction."""
        nan_count = 0

        def _check_finite(name: str, arr: np.ndarray) -> np.ndarray:
            nonlocal nan_count
            a = np.asarray(arr, dtype=np.float64)
            bad = int(np.sum(~np.isfinite(a)))
            if bad > 0:
                nan_count += bad
                raise ValueError(f"{name} contains {bad} non-finite values")
            return a

        coords_n = _check_finite("coords_norm", self.coords_norm)
        coords_u = _check_finite("coords_um", self.coords_um)
        if coords_n.ndim != 2 or coords_n.shape[1] != 2 or coords_n.shape[0] < 1:
            raise ValueError(f"coords_norm must have shape [N>=1, 2], got {coords_n.shape}")
        n = coords_n.shape[0]
        if coords_u.shape != (n, 2):
            raise ValueError(f"coords_um shape {coords_u.shape} != ({n}, 2)")
        if np.any(coords_n < -1.0 - 1e-12) or np.any(coords_n > 1.0 + 1e-12):
            raise ValueError(
                f"coords_norm out of [-1, 1] bounds: min={coords_n.min()}, max={coords_n.max()}"
            )

        for score_key, _ in _MODULE_PANEL_MAP:
            if score_key not in self.module_scores:
                raise ValueError(f"Missing module_scores key {score_key!r}")
            s = _check_finite(f"module_scores[{score_key!r}]", self.module_scores[score_key])
            if s.shape != (n,):
                raise ValueError(f"module_scores[{score_key!r}] shape {s.shape} != ({n},)")
            if np.any(s < 0.0) or np.any(s > 1.0):
                raise ValueError(f"module_scores[{score_key!r}] outside [0, 1]")

        c_cell = _check_finite("c_0_cell", self.c_0_cell)
        pH_cell = _check_finite("pH_0_cell", self.pH_0_cell)
        w_0 = _check_finite("w_0", self.w_0)
        d_0 = _check_finite("d_0", self.d_0)
        for arr_name, arr in (("c_0_cell", c_cell), ("pH_0_cell", pH_cell), ("w_0", w_0), ("d_0", d_0)):
            if arr.shape != (n,):
                raise ValueError(f"{arr_name} shape {arr.shape} != ({n},)")

        if np.any(c_cell < 0.0) or np.any(c_cell > 1.0):
            raise ValueError(f"c_0_cell outside [0, 1]: [{c_cell.min()}, {c_cell.max()}]")
        if np.any(pH_cell < 6.0) or np.any(pH_cell > 7.5):
            raise ValueError(f"pH_0_cell outside [6.0, 7.5]: [{pH_cell.min()}, {pH_cell.max()}]")
        if np.any(w_0 <= 0.0):
            raise ValueError("w_0 must be strictly positive")
        if np.any(d_0 < 0.0):
            raise ValueError("d_0 must be non-negative")

        c_grid = _check_finite("c_0_grid", self.c_0_grid)
        pH_grid = _check_finite("pH_0_grid", self.pH_0_grid)
        h_grid = _check_finite("h_0_grid", self.h_0_grid)
        q_grid = _check_finite("q_0_grid", self.q_0_grid)
        s_grid = _check_finite("stroma_grid", self.stroma_grid)
        g_shape = c_grid.shape
        if len(g_shape) != 2 or g_shape[0] != g_shape[1] or g_shape[0] < 3:
            raise ValueError(f"Invalid grid shape {g_shape}")
        for g_name, g_arr in (
            ("pH_0_grid", pH_grid),
            ("h_0_grid", h_grid),
            ("q_0_grid", q_grid),
            ("stroma_grid", s_grid),
        ):
            if g_arr.shape != g_shape:
                raise ValueError(f"{g_name} shape {g_arr.shape} != {g_shape}")

        if np.any(c_grid < 0.0) or np.any(c_grid > 1.0):
            raise ValueError(f"c_0_grid outside [0, 1]: [{c_grid.min()}, {c_grid.max()}]")
        if np.any(pH_grid < 6.0) or np.any(pH_grid > 7.5):
            raise ValueError(f"pH_0_grid outside [6.0, 7.5]: [{pH_grid.min()}, {pH_grid.max()}]")
        if np.any(h_grid < 0.0) or np.any(q_grid < 0.0) or np.any(s_grid < 0.0):
            raise ValueError("h_0_grid, q_0_grid, stroma_grid must be non-negative")

        ct = np.asarray(self.cell_type_id)
        if ct.shape != (n,) or np.any(ct < 0) or np.any(ct > 3):
            raise ValueError("cell_type_id must have shape [N] with values in {0, 1, 2, 3}")
        if len(self.cell_type_label) != n:
            raise ValueError(f"cell_type_label length {len(self.cell_type_label)} != {n}")

        z_0 = _check_finite("z_0", self.z_0)
        H_0 = _check_finite("H_0", self.H_0)
        u_0 = _check_finite("u_0", self.u_0)
        u_f = _check_finite("u_film_0", self.u_film_0)
        H_f = _check_finite("H_film_0", self.H_film_0)
        if z_0.shape != (n, 4):
            raise ValueError(f"z_0 shape {z_0.shape} != ({n}, 4)")
        if u_0.shape != (n, 4) or u_f.shape != (n, 4):
            raise ValueError("u_0 and u_film_0 must have shape [N, 4]")
        if H_0.shape != (n, DEFAULT_WINDOW_SIZE, 4) or H_f.shape != (n, DEFAULT_WINDOW_SIZE, 4):
            raise ValueError(f"H_0 and H_film_0 must have shape [N, {DEFAULT_WINDOW_SIZE}, 4]")

        z_inf = float(np.max(np.abs(z_0)))
        if not math.isfinite(self.m3_B_z) or self.m3_B_z <= 0.0:
            raise ValueError(f"Invalid m3_B_z={self.m3_B_z!r}")
        if z_inf > float(self.m3_B_z) + 1e-7:
            raise ValueError(f"||z_0||_inf={z_inf:.6f} exceeds m3_B_z={self.m3_B_z:.6f}")

        for rk in ("V_max", "r_prol", "r_death", "chi"):
            if rk not in self.m3_rates_0:
                raise ValueError(f"Missing m3_rates_0 key {rk!r}")
            r_arr = _check_finite(f"m3_rates_0[{rk!r}]", self.m3_rates_0[rk])
            if r_arr.shape != (n,):
                raise ValueError(f"m3_rates_0[{rk!r}] shape {r_arr.shape} != ({n},)")

        center = _check_finite("center_um", self.center_um)
        if center.shape != (2,):
            raise ValueError(f"center_um shape {center.shape} != (2,)")
        if not (math.isfinite(self.R_core) and 0.0 < self.R_core <= 1.0):
            raise ValueError(f"Invalid R_core={self.R_core!r}")
        if not (math.isfinite(self.scale_um_per_unit) and self.scale_um_per_unit > 0.0):
            raise ValueError(f"Invalid scale_um_per_unit={self.scale_um_per_unit!r}")

        return {
            "valid": True,
            "nan_count": int(nan_count),
            "n_obs": n,
            "grid_size": int(g_shape[0]),
            "z_inf_norm": z_inf,
            "m3_B_z": float(self.m3_B_z),
            "c_0_range": [float(c_cell.min()), float(c_cell.max())],
            "pH_0_range": [float(pH_cell.min()), float(pH_cell.max())],
        }


def _compute_grid_gradient(field: np.ndarray, dx: float) -> Tuple[np.ndarray, np.ndarray]:
    """Centered interior + one-sided boundary finite difference on [G, G] matching hard_rollout."""
    G = field.shape[0]
    grad_x = np.empty_like(field, dtype=np.float64)
    grad_y = np.empty_like(field, dtype=np.float64)
    inv_dx = 1.0 / dx
    inv_2dx = 0.5 * inv_dx

    grad_x[0, :] = (field[1, :] - field[0, :]) * inv_dx
    grad_x[G - 1, :] = (field[G - 1, :] - field[G - 2, :]) * inv_dx
    if G > 2:
        grad_x[1:-1, :] = (field[2:, :] - field[:-2, :]) * inv_2dx

    grad_y[:, 0] = (field[:, 1] - field[:, 0]) * inv_dx
    grad_y[:, G - 1] = (field[:, G - 1] - field[:, G - 2]) * inv_dx
    if G > 2:
        grad_y[:, 1:-1] = (field[:, 2:] - field[:, :-2]) * inv_2dx

    return grad_x, grad_y


def _bilinear_cic_sample(
    x_norm: np.ndarray,
    field: np.ndarray,
    L: float,
) -> np.ndarray:
    """Bilinear CIC interpolation from [G, G] node-centered [-L, L]^2 grid to [N] points."""
    G = field.shape[0]
    dx = (2.0 * L) / float(G - 1)
    inv_dx = 1.0 / dx
    g_max = float(G - 1)
    i_max = G - 2

    gx = np.clip((x_norm[:, 0] + L) * inv_dx, 0.0, g_max)
    gy = np.clip((x_norm[:, 1] + L) * inv_dx, 0.0, g_max)

    i0 = np.clip(np.floor(gx).astype(np.int64), 0, i_max)
    j0 = np.clip(np.floor(gy).astype(np.int64), 0, i_max)
    fx = np.clip(gx - i0, 0.0, 1.0)
    fy = np.clip(gy - j0, 0.0, 1.0)

    omx = 1.0 - fx
    omy = 1.0 - fy
    return (
        (omx * omy) * field[i0, j0]
        + (fx * omy) * field[i0 + 1, j0]
        + (omx * fy) * field[i0, j0 + 1]
        + (fx * fy) * field[i0 + 1, j0 + 1]
    )


def _compute_initial_crowding(coords_norm: np.ndarray, w_0: np.ndarray, r_cut: float = R_CUT_MECH) -> np.ndarray:
    """Compute local mechanical crowding cue rho_loc matching tan_tissue's (1 - r/r_cut)^2 / 6 kernel."""
    n = coords_norm.shape[0]
    rho_loc = np.zeros((n,), dtype=np.float64)
    if n <= 1:
        return rho_loc

    # Guard against fully identical coordinates collapsing onto one point
    if float(np.max(np.ptp(coords_norm, axis=0))) < 1e-12:
        return rho_loc

    tree = cKDTree(coords_norm)
    pairs = tree.query_pairs(r=r_cut, output_type="ndarray")
    if pairs.size == 0:
        return rho_loc

    inv_r_cut = 1.0 / r_cut
    inv_6 = 1.0 / 6.0
    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]
    diff = coords_norm[i_idx] - coords_norm[j_idx]
    dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-16) + 1e-8
    valid = dist < r_cut
    if not np.any(valid):
        return rho_loc

    i_idx = i_idx[valid]
    j_idx = j_idx[valid]
    t_rho = 1.0 - dist[valid] * inv_r_cut
    kernel = t_rho * t_rho * inv_6

    np.add.at(rho_loc, i_idx, w_0[j_idx] * kernel)
    np.add.at(rho_loc, j_idx, w_0[i_idx] * kernel)
    return rho_loc


def _rbf_interpolate_grid(
    coords_norm: np.ndarray,
    values: np.ndarray,
    X_grid: np.ndarray,
    Y_grid: np.ndarray,
    bath_value: float,
    L: float,
    sigma: float,
    relax_outside_tissue: bool = True,
) -> np.ndarray:
    """Gaussian RBF interpolation from observation points to [G, G] with bath relaxation."""
    G = X_grid.shape[0]
    pts_grid = np.column_stack([X_grid.ravel(), Y_grid.ravel()])
    diff_x = pts_grid[:, 0:1] - coords_norm[:, 0:1].T
    diff_y = pts_grid[:, 1:2] - coords_norm[:, 1:2].T
    d2 = diff_x * diff_x + diff_y * diff_y
    weights = np.exp(-0.5 * d2 / (sigma * sigma))

    w_sum = np.sum(weights, axis=1)
    weighted_val = weights @ values
    w_max = max(float(np.max(w_sum)), 1e-12)

    if relax_outside_tissue:
        # Smoothly blend toward bath_value where point support drops or at outer Dirichlet boundary
        reg = 0.04 * w_max
        alpha = w_sum / (w_sum + reg)
        # Enforce bath condition smoothly near [-L, L] border
        r_inf = np.maximum(np.abs(pts_grid[:, 0]), np.abs(pts_grid[:, 1])) / L
        border_decay = np.clip((1.0 - r_inf) / 0.14, 0.0, 1.0)
        alpha = alpha * border_decay
        interp = np.where(w_sum > 1e-15, weighted_val / np.maximum(w_sum, 1e-15), bath_value)
        out = alpha * interp + (1.0 - alpha) * bath_value
    else:
        interp = np.where(w_sum > 1e-15, weighted_val / np.maximum(w_sum, 1e-15), bath_value)
        reg = 0.04 * w_max
        alpha = w_sum / (w_sum + reg)
        out = alpha * interp + (1.0 - alpha) * bath_value

    return np.ascontiguousarray(out.reshape(G, G), dtype=np.float64)


def _assign_cell_types(
    dataset: SpatialTissueDataset,
    module_scores: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, List[str]]:
    """Assign heterogeneous TME cell types {TUMOR=0, CD8_TCELL=1, MACROPHAGE=2, CAF=3}."""
    n = dataset.n_obs
    hyp = module_scores["hypoxia_score"]
    prolif = module_scores["prolif_score"]
    immune = module_scores["immune_score"]
    stroma = module_scores["stroma_score"]

    hints: Optional[List[str]] = None
    if "cell_type_hint" in dataset.metadata.columns:
        hints = [str(v).strip().lower() for v in dataset.metadata["cell_type_hint"].tolist()]

    cell_type_id = np.zeros((n,), dtype=np.int64)
    cell_type_label: List[str] = [""] * n

    for i in range(n):
        hint = hints[i] if hints is not None else ""
        if "macrophage" in hint:
            cell_type_id[i] = MACROPHAGE
            cell_type_label[i] = "macrophage"
        elif (
            immune[i] >= 0.58
            and immune[i] > stroma[i] + 0.05
            and immune[i] > hyp[i]
        ):
            cell_type_id[i] = CD8_TCELL
            cell_type_label[i] = "cd8_tcell"
        elif stroma[i] >= 0.58 and stroma[i] >= prolif[i]:
            cell_type_id[i] = CAF
            cell_type_label[i] = "caf_stroma"
        else:
            cell_type_id[i] = TUMOR
            cell_type_label[i] = "tumor_hypoxic" if hyp[i] >= prolif[i] else "tumor_prolif"

    return cell_type_id, cell_type_label


def _resolve_checkpoint_path(checkpoint_path: Optional[Union[str, Path]]) -> Path:
    if checkpoint_path is None:
        resolved = DEFAULT_M3_CHECKPOINT
    else:
        resolved = Path(checkpoint_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Frozen M3 checkpoint not found: {resolved.name}"
        )
    return resolved


def map_spatial_to_biophysical(
    dataset: SpatialTissueDataset,
    checkpoint_path: Union[Path, str, None] = None,
    G: int = 64,
    L: float = 1.0,
) -> BiophysicalState:
    """Map a spatial transcriptomics slice into a validated TAN biophysical initial state.

    Parameters
    ----------
    dataset:
        Validated ``SpatialTissueDataset`` from ``schema_io``.
    checkpoint_path:
        Optional path to ``results/checkpoints/step1_M3_best.pt`` (defaults to repo checkpoint).
    G:
        Uniform PDE grid resolution ``[G, G]`` (default ``64``).
    L:
        Half-width of normalized simulation domain ``[-L, L]^2`` (default ``1.0``).
    """
    if not isinstance(dataset, SpatialTissueDataset):
        raise TypeError(f"Expected SpatialTissueDataset, got {type(dataset).__name__}")
    G_i = int(G)
    L_f = float(L)
    if G_i < 3:
        raise ValueError(f"Grid size G must be >= 3, got {G!r}")
    if not math.isfinite(L_f) or L_f <= 0.0:
        raise ValueError(f"Domain half-width L must be finite and > 0, got {L!r}")

    n_obs = dataset.n_obs
    coords_um = np.ascontiguousarray(dataset.coords_um, dtype=np.float64)
    module_scores = compute_module_scores(dataset)

    # 1. Aspect-preserving coordinate normalization into [-0.80, 0.80]^2 with degenerate guard
    center_um = np.mean(coords_um, axis=0)
    rel_um = coords_um - center_um[None, :]
    half_x = float(np.max(np.abs(rel_um[:, 0])))
    half_y = float(np.max(np.abs(rel_um[:, 1])))
    half_extent = max(half_x, half_y)

    is_degenerate_coords = half_extent < 1e-9
    if is_degenerate_coords:
        coords_norm = np.zeros((n_obs, 2), dtype=np.float64)
        scale_um_per_unit = 1.0
    else:
        scale_um_per_unit = half_extent / 0.80
        coords_norm = np.clip(rel_um / scale_um_per_unit, -0.80, 0.80)
    coords_norm = np.ascontiguousarray(coords_norm, dtype=np.float64)

    # 2. Monotonic oxygen & extracellular pH inference per spot/cell
    hypoxia_score = module_scores["hypoxia_score"]
    prolif_score = module_scores["prolif_score"]
    necrosis_score = module_scores["necrosis_score"]
    immune_score = module_scores["immune_score"]
    stroma_score = module_scores["stroma_score"]

    hyp_severity = np.clip(0.65 * hypoxia_score + 0.35 * necrosis_score, 0.0, 1.0)
    c_0_cell = np.ascontiguousarray(np.clip(0.96 - 0.90 * hyp_severity, 0.04, 1.0), dtype=np.float64)
    pH_0_cell = np.ascontiguousarray(np.clip(7.40 - 1.15 * hyp_severity, PH_CELL_MIN, PH_CELL_MAX), dtype=np.float64)
    h_0_cell = compute_acid_from_pH(pH_0_cell)

    # 3. Cell-type assignment and core radius estimate
    cell_type_id, cell_type_label = _assign_cell_types(dataset, module_scores)

    if is_degenerate_coords:
        R_core = 0.25
    else:
        tumor_mask = cell_type_id == TUMOR
        pts_core = coords_norm[tumor_mask] if np.any(tumor_mask) else coords_norm
        core_center = np.mean(pts_core, axis=0)
        radii = np.linalg.norm(pts_core - core_center[None, :], axis=1)
        r_est = float(np.quantile(radii, 0.85)) if radii.size > 0 else 0.25
        R_core = float(np.clip(r_est, 0.15, 0.85))

    # 4. Initial biomass (w_0) & necrotic debris (d_0)
    w_0 = np.ascontiguousarray(
        np.clip(0.62 + 0.16 * prolif_score - 0.12 * necrosis_score, 0.35, 0.82),
        dtype=np.float64,
    )
    d_0 = np.ascontiguousarray(np.clip(0.18 * necrosis_score, 0.0, 0.50), dtype=np.float64)

    # 5. Smooth [G, G] physical fields via Gaussian RBF + bath boundary relaxation
    axis = np.linspace(-L_f, L_f, G_i, dtype=np.float64)
    X_grid, Y_grid = np.meshgrid(axis, axis, indexing="ij")
    dx = (2.0 * L_f) / float(G_i - 1)
    sigma_rbf = 0.22 if is_degenerate_coords else float(np.clip(1.45 / math.sqrt(max(n_obs, 1)), 0.07, 0.22))

    c_0_grid = np.clip(
        _rbf_interpolate_grid(
            coords_norm, c_0_cell, X_grid, Y_grid,
            bath_value=C_EXT_NORM, L=L_f, sigma=sigma_rbf, relax_outside_tissue=True,
        ),
        0.0,
        C_EXT_NORM,
    )
    h_0_grid = np.maximum(
        _rbf_interpolate_grid(
            coords_norm, h_0_cell, X_grid, Y_grid,
            bath_value=0.0, L=L_f, sigma=sigma_rbf, relax_outside_tissue=True,
        ),
        0.0,
    )
    pH_0_grid = compute_pH_from_acid(h_0_grid)

    # Chemokine proxy field (CXCL9/10): produced by tumor/macrophage compartments and local immune activation
    q_cell_source = np.clip(
        0.04 + 0.18 * immune_score + 0.10 * (1.0 - c_0_cell),
        0.0,
        1.0,
    )
    q_0_grid = np.maximum(
        _rbf_interpolate_grid(
            coords_norm, q_cell_source, X_grid, Y_grid,
            bath_value=0.0, L=L_f, sigma=sigma_rbf, relax_outside_tissue=True,
        ),
        0.0,
    )
    stroma_grid = np.clip(
        _rbf_interpolate_grid(
            coords_norm, stroma_score, X_grid, Y_grid,
            bath_value=0.0, L=L_f, sigma=sigma_rbf, relax_outside_tissue=True,
        ),
        0.0,
        1.0,
    )

    # 6. Grid gradients, local crowding, and dual-model sensory vectors u_0 / u_film_0
    grad_cx, grad_cy = _compute_grid_gradient(c_0_grid, dx)
    grad_cx_cell = _bilinear_cic_sample(coords_norm, grad_cx, L_f)
    grad_cy_cell = _bilinear_cic_sample(coords_norm, grad_cy, L_f)
    grad_c_norm = np.sqrt(grad_cx_cell * grad_cx_cell + grad_cy_cell * grad_cy_cell + 1e-16)

    grad_qx, grad_qy = _compute_grid_gradient(q_0_grid, dx)
    grad_qx_cell = _bilinear_cic_sample(coords_norm, grad_qx, L_f)
    grad_qy_cell = _bilinear_cic_sample(coords_norm, grad_qy, L_f)
    grad_q_norm = np.sqrt(grad_qx_cell * grad_qx_cell + grad_qy_cell * grad_qy_cell + 1e-16)
    q_0_cell = np.maximum(_bilinear_cic_sample(coords_norm, q_0_grid, L_f), 0.0)

    rho_loc_0 = _compute_initial_crowding(coords_norm, w_0, r_cut=R_CUT_MECH)

    # M3TANCell sensory contract: [c_cell, p_cell=0.0, rho_loc, ||grad_c||]
    u_m3_0 = np.ascontiguousarray(
        np.column_stack([c_0_cell, np.zeros((n_obs,), dtype=np.float64), rho_loc_0, grad_c_norm]),
        dtype=np.float64,
    )
    H_m3_0 = np.ascontiguousarray(
        np.repeat(u_m3_0[:, None, :], DEFAULT_WINDOW_SIZE, axis=1),
        dtype=np.float64,
    )

    # FiLMTANCell sensory contract: [c_cell, q_cell, rho_loc, ||grad_drive||]
    u_film_0 = np.ascontiguousarray(
        np.column_stack([c_0_cell, q_0_cell, rho_loc_0, grad_q_norm]),
        dtype=np.float64,
    )
    H_film_0 = np.ascontiguousarray(
        np.repeat(u_film_0[:, None, :], DEFAULT_WINDOW_SIZE, axis=1),
        dtype=np.float64,
    )

    # 7. Load frozen 578p M3TANCell checkpoint (step1_M3_best.pt) & run 1 warmup step
    ckpt_file = _resolve_checkpoint_path(checkpoint_path)
    ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, Mapping) and "state_dict" in ckpt else ckpt

    m3_model = M3TANCell(latent_integrator="exp_euler")
    m3_model.load_state_dict(state_dict, strict=True)
    m3_model.eval()
    m3_n_params = count_parameters(m3_model)
    m3_B_z_opt = compute_latent_bound_Bz(m3_model)
    m3_B_z = float(m3_B_z_opt) if m3_B_z_opt is not None else 1.0

    with torch.no_grad():
        u_t = torch.as_tensor(u_m3_0, dtype=torch.float32)
        z_init_t = torch.zeros((n_obs, 4), dtype=torch.float32)
        H_t = torch.as_tensor(H_m3_0, dtype=torch.float32)
        z_next_t, _, out_t = m3_model.forward_step(u_t, z_init_t, H_t, dt=DEFAULT_DT_WARMUP)

    z_0 = np.ascontiguousarray(z_next_t.detach().cpu().numpy(), dtype=np.float64)
    m3_rates_0: Dict[str, np.ndarray] = {
        k: np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float64)
        for k, v in out_t.items()
    }

    state = BiophysicalState(
        coords_norm=coords_norm,
        coords_um=coords_um,
        module_scores=module_scores,
        c_0_cell=c_0_cell,
        pH_0_cell=pH_0_cell,
        c_0_grid=np.ascontiguousarray(c_0_grid, dtype=np.float64),
        pH_0_grid=np.ascontiguousarray(pH_0_grid, dtype=np.float64),
        h_0_grid=np.ascontiguousarray(h_0_grid, dtype=np.float64),
        q_0_grid=np.ascontiguousarray(q_0_grid, dtype=np.float64),
        stroma_grid=np.ascontiguousarray(stroma_grid, dtype=np.float64),
        cell_type_id=cell_type_id,
        cell_type_label=cell_type_label,
        w_0=w_0,
        d_0=d_0,
        z_0=z_0,
        H_0=H_m3_0,
        u_0=u_m3_0,
        u_film_0=u_film_0,
        H_film_0=H_film_0,
        m3_rates_0=m3_rates_0,
        R_core=R_core,
        scale_um_per_unit=float(scale_um_per_unit),
        center_um=np.ascontiguousarray(center_um, dtype=np.float64),
        platform=dataset.platform,
        sample_id=sanitize_text(dataset.sample_id),
        m3_checkpoint_params=int(m3_n_params),
        m3_B_z=float(m3_B_z),
    )
    state.validate()
    return state


__all__ = [
    "CAF",
    "CD8_TCELL",
    "MACROPHAGE",
    "TUMOR",
    "BiophysicalState",
    "compute_acid_from_pH",
    "compute_module_scores",
    "compute_pH_from_acid",
    "map_spatial_to_biophysical",
]
