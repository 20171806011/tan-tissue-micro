"""Physics-locked biophysical calibrator, 4-arm counterfactual engine, and exporters."""

from __future__ import annotations

import html as html_lib
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

# Windows OpenMP / Numba safety guards MUST be applied before importing torch/numba.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"

for _path in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numba  # noqa: E402

if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

from numba import njit  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
import torch  # noqa: E402

from immune_tme_demo.film_tan_model import (  # noqa: E402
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
from immune_tme_demo.tme_sim import (  # noqa: E402
    _build_cell_list_seq,
    _compute_jux_kill_seq,
    _compute_tme_forces_seq,
    _tme_pos_step_seq,
)
from research_phase1b_metabolism.metabolic_pk_model import (  # noqa: E402
    ion_trapping_factor_np,
    warburg_factor_np,
)
from tan_tissue.hard_rollout import (  # noqa: E402
    M3NumpyWeights,
    extract_m3_numpy_weights,
    hard_tan_step,
)
from tan_tissue.models import DEFAULT_WINDOW_SIZE, M3TANCell, count_parameters  # noqa: E402
from tan_tissue.trust_diagnostics import compute_conservation_residual  # noqa: E402

from .biophysical_mapper import (  # noqa: E402
    BETA_PH,
    C_EXT_NORM,
    DEFAULT_M3_CHECKPOINT,
    H_SCALE,
    PH_BATH,
    PH_FLOOR,
    BiophysicalState,
    compute_pH_from_acid,
)
from .schema_io import sanitize_text  # noqa: E402

ARM_NAMES: Tuple[str, ...] = (
    "untreated_control",
    "chemo_monotherapy",
    "alkalization_plus_chemo",
    "stromal_priming_plus_chemo",
)

ARM_DISPLAY_NAMES: Dict[str, str] = {
    "untreated_control": "Untreated Control",
    "chemo_monotherapy": "Chemo Monotherapy",
    "alkalization_plus_chemo": "Alkalization + Chemo",
    "stromal_priming_plus_chemo": "Stromal Priming + Chemo",
}

GOLDEN_ANGLE_INV: float = 0.6180339887498949
ACTIVE_MASS_THRESH: float = 1e-3
LIVE_BIOMASS_THRESH: float = 1e-3

# Weak-base Henderson-Hasselbalch constants (SPEC §2.3)
PH_I_DEFAULT: float = 7.20
PKA_WEAK_BASE_DEFAULT: float = 8.40

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>`]+", re.IGNORECASE)


# ==============================================================================
# Fast Physics-Locked Parameter Calibrator
# ==============================================================================


@dataclass(frozen=True)
class CalibratedSliceParams:
    """Closed-form biophysical parameters calibrated from a mapped spatial slice."""

    acidosis_severity: float
    acid_flux_scale: float
    caf_frac: float
    stroma_ring_score: float
    caf_barrier_base: float
    caf_rep_base: float
    chemokine_base: float
    tumor_frac: float
    cd8_frac: float
    mean_hypoxia: float
    mean_pH_0: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "acidosis_severity": float(self.acidosis_severity),
            "acid_flux_scale": float(self.acid_flux_scale),
            "caf_frac": float(self.caf_frac),
            "stroma_ring_score": float(self.stroma_ring_score),
            "caf_barrier_base": float(self.caf_barrier_base),
            "caf_rep_base": float(self.caf_rep_base),
            "chemokine_base": float(self.chemokine_base),
            "tumor_frac": float(self.tumor_frac),
            "cd8_frac": float(self.cd8_frac),
            "mean_hypoxia": float(self.mean_hypoxia),
            "mean_pH_0": float(self.mean_pH_0),
        }


def calibrate_biophysical_params(bio_state: BiophysicalState) -> CalibratedSliceParams:
    """Deterministically calibrate TME & metabolic biophysical parameters from ``bio_state``."""
    if not isinstance(bio_state, BiophysicalState):
        raise TypeError(f"Expected BiophysicalState, got {type(bio_state).__name__}")

    ct = np.asarray(bio_state.cell_type_id, dtype=np.int64)
    hypoxia_score = np.asarray(bio_state.module_scores["hypoxia_score"], dtype=np.float64)
    immune_score = np.asarray(bio_state.module_scores["immune_score"], dtype=np.float64)
    stroma_score = np.asarray(bio_state.module_scores["stroma_score"], dtype=np.float64)

    has_tumor = bool(np.any(ct == TUMOR))
    if has_tumor:
        acid_raw = float(np.mean(np.where(ct == TUMOR, hypoxia_score, 0.0)))
    else:
        acid_raw = float(np.mean(hypoxia_score))
    acidosis_severity = float(np.clip(acid_raw, 0.0, 1.0))
    acid_flux_scale = float(np.clip(0.35 + 2.15 * acidosis_severity, 0.35, 2.50))

    caf_frac = float(np.mean(ct == CAF))
    stroma_ring_score = float(np.percentile(stroma_score, 85))
    caf_barrier_base = float(
        np.clip(0.20 + 48.0 * caf_frac + 18.0 * max(0.0, stroma_ring_score - 0.55), 0.15, 45.0)
    )
    caf_rep_base = float(np.clip(5.0 * (caf_barrier_base / 45.0), 0.0, 5.0))
    chemokine_base = float(np.clip(0.55 + 0.90 * float(np.mean(immune_score)), 0.50, 1.60))

    return CalibratedSliceParams(
        acidosis_severity=acidosis_severity,
        acid_flux_scale=acid_flux_scale,
        caf_frac=caf_frac,
        stroma_ring_score=stroma_ring_score,
        caf_barrier_base=caf_barrier_base,
        caf_rep_base=caf_rep_base,
        chemokine_base=chemokine_base,
        tumor_frac=float(np.mean(ct == TUMOR)),
        cd8_frac=float(np.mean(ct == CD8_TCELL)),
        mean_hypoxia=float(np.mean(hypoxia_score)),
        mean_pH_0=float(np.mean(bio_state.pH_0_cell)),
    )


@dataclass(frozen=True)
class _ArmKnobs:
    arm_name: str
    p_ext: float
    gamma_buf: float
    caf_barrier: float
    caf_rep_extra: float
    chemokine_scale: float


def _build_arm_knobs(params: CalibratedSliceParams) -> Dict[str, _ArmKnobs]:
    return {
        "untreated_control": _ArmKnobs(
            arm_name="untreated_control",
            p_ext=0.0,
            gamma_buf=1.0,
            caf_barrier=params.caf_barrier_base,
            caf_rep_extra=params.caf_rep_base,
            chemokine_scale=params.chemokine_base,
        ),
        "chemo_monotherapy": _ArmKnobs(
            arm_name="chemo_monotherapy",
            p_ext=1.0,
            gamma_buf=1.0,
            caf_barrier=params.caf_barrier_base,
            caf_rep_extra=params.caf_rep_base,
            chemokine_scale=params.chemokine_base,
        ),
        "alkalization_plus_chemo": _ArmKnobs(
            arm_name="alkalization_plus_chemo",
            p_ext=1.0,
            gamma_buf=14.0,
            caf_barrier=params.caf_barrier_base,
            caf_rep_extra=params.caf_rep_base,
            chemokine_scale=params.chemokine_base,
        ),
        "stromal_priming_plus_chemo": _ArmKnobs(
            arm_name="stromal_priming_plus_chemo",
            p_ext=1.0,
            gamma_buf=1.0,
            caf_barrier=0.15,
            caf_rep_extra=0.0,
            chemokine_scale=max(params.chemokine_base, 1.50),
        ),
    }


# ==============================================================================
# Numba 4-Field CIC & Patankar-IMEX RB-GS PDE Kernels
# ==============================================================================


@njit(cache=True)
def _compute_three_grid_grads_seq(
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    p_grid: np.ndarray,
    G: int,
    dx_grid: float,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
    grad_px: np.ndarray,
    grad_py: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in range(G):
        for j in range(G):
            if i == 0:
                grad_cx[i, j] = (c_grid[1, j] - c_grid[0, j]) * inv_dx
                grad_qx[i, j] = (q_grid[1, j] - q_grid[0, j]) * inv_dx
                grad_px[i, j] = (p_grid[1, j] - p_grid[0, j]) * inv_dx
            elif i == G - 1:
                grad_cx[i, j] = (c_grid[G - 1, j] - c_grid[G - 2, j]) * inv_dx
                grad_qx[i, j] = (q_grid[G - 1, j] - q_grid[G - 2, j]) * inv_dx
                grad_px[i, j] = (p_grid[G - 1, j] - p_grid[G - 2, j]) * inv_dx
            else:
                grad_cx[i, j] = (c_grid[i + 1, j] - c_grid[i - 1, j]) * inv_2dx
                grad_qx[i, j] = (q_grid[i + 1, j] - q_grid[i - 1, j]) * inv_2dx
                grad_px[i, j] = (p_grid[i + 1, j] - p_grid[i - 1, j]) * inv_2dx

            if j == 0:
                grad_cy[i, j] = (c_grid[i, 1] - c_grid[i, 0]) * inv_dx
                grad_qy[i, j] = (q_grid[i, 1] - q_grid[i, 0]) * inv_dx
                grad_py[i, j] = (p_grid[i, 1] - p_grid[i, 0]) * inv_dx
            elif j == G - 1:
                grad_cy[i, j] = (c_grid[i, G - 1] - c_grid[i, G - 2]) * inv_dx
                grad_qy[i, j] = (q_grid[i, G - 1] - q_grid[i, G - 2]) * inv_dx
                grad_py[i, j] = (p_grid[i, G - 1] - p_grid[i, G - 2]) * inv_dx
            else:
                grad_cy[i, j] = (c_grid[i, j + 1] - c_grid[i, j - 1]) * inv_2dx
                grad_qy[i, j] = (q_grid[i, j + 1] - q_grid[i, j - 1]) * inv_2dx
                grad_py[i, j] = (p_grid[i, j + 1] - p_grid[i, j - 1]) * inv_2dx


@njit(cache=True)
def _cic_gather_4field_seq(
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
    p_grid: np.ndarray,
    pH_grid: np.ndarray,
    ecm_grid: np.ndarray,
    grad_cx: np.ndarray,
    grad_cy: np.ndarray,
    grad_qx: np.ndarray,
    grad_qy: np.ndarray,
    grad_ex: np.ndarray,
    grad_ey: np.ndarray,
    rho_loc: np.ndarray,
    c_cell_out: np.ndarray,
    q_cell_out: np.ndarray,
    p_cell_out: np.ndarray,
    pH_cell_out: np.ndarray,
    ecm_cell_out: np.ndarray,
    grad_ecm_out: np.ndarray,
    u_m3_out: np.ndarray,
    u_film_out: np.ndarray,
    grad_drive_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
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
        a00 = omx * omy
        a10 = fx * omy
        a01 = omx * fy
        a11 = fx * fy
        i1 = i0 + 1
        j1 = j0 + 1

        c_val = a00 * c_grid[i0, j0] + a10 * c_grid[i1, j0] + a01 * c_grid[i0, j1] + a11 * c_grid[i1, j1]
        q_val = a00 * q_grid[i0, j0] + a10 * q_grid[i1, j0] + a01 * q_grid[i0, j1] + a11 * q_grid[i1, j1]
        p_val = a00 * p_grid[i0, j0] + a10 * p_grid[i1, j0] + a01 * p_grid[i0, j1] + a11 * p_grid[i1, j1]
        ph_val = a00 * pH_grid[i0, j0] + a10 * pH_grid[i1, j0] + a01 * pH_grid[i0, j1] + a11 * pH_grid[i1, j1]
        e_val = a00 * ecm_grid[i0, j0] + a10 * ecm_grid[i1, j0] + a01 * ecm_grid[i0, j1] + a11 * ecm_grid[i1, j1]

        gcx = a00 * grad_cx[i0, j0] + a10 * grad_cx[i1, j0] + a01 * grad_cx[i0, j1] + a11 * grad_cx[i1, j1]
        gcy = a00 * grad_cy[i0, j0] + a10 * grad_cy[i1, j0] + a01 * grad_cy[i0, j1] + a11 * grad_cy[i1, j1]
        gqx = a00 * grad_qx[i0, j0] + a10 * grad_qx[i1, j0] + a01 * grad_qx[i0, j1] + a11 * grad_qx[i1, j1]
        gqy = a00 * grad_qy[i0, j0] + a10 * grad_qy[i1, j0] + a01 * grad_qy[i0, j1] + a11 * grad_qy[i1, j1]
        gex = a00 * grad_ex[i0, j0] + a10 * grad_ex[i1, j0] + a01 * grad_ex[i0, j1] + a11 * grad_ex[i1, j1]
        gey = a00 * grad_ey[i0, j0] + a10 * grad_ey[i1, j0] + a01 * grad_ey[i0, j1] + a11 * grad_ey[i1, j1]

        ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
        gdx = w_c_grad[ti] * gcx + w_q_grad[ti] * gqx
        gdy = w_c_grad[ti] * gcy + w_q_grad[ti] * gqy
        grad_c_norm = math.sqrt(gcx * gcx + gcy * gcy + 1e-16)
        grad_drive_norm = math.sqrt(gdx * gdx + gdy * gdy + 1e-16)

        c_cell_out[i] = c_val
        q_cell_out[i] = q_val
        p_cell_out[i] = p_val
        pH_cell_out[i] = ph_val
        ecm_cell_out[i] = e_val
        grad_ecm_out[i, 0] = gex
        grad_ecm_out[i, 1] = gey
        grad_drive_out[i, 0] = gdx
        grad_drive_out[i, 1] = gdy

        # M3TANCell sensory vector: [c_cell, p_cell, rho_loc, ||grad_c||]
        u_m3_out[i, 0] = c_val
        u_m3_out[i, 1] = p_val
        u_m3_out[i, 2] = rho_loc[i]
        u_m3_out[i, 3] = grad_c_norm

        # FiLMTANCell sensory vector: [c_cell, q_cell, rho_loc, ||grad_drive||]
        u_film_out[i, 0] = c_val
        u_film_out[i, 1] = q_val
        u_film_out[i, 2] = rho_loc[i]
        u_film_out[i, 3] = grad_drive_norm


@njit(cache=True)
def _cic_splat_4field_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    c_cell: np.ndarray,
    p_cell: np.ndarray,
    V_O2_eff: np.ndarray,
    J_acid: np.ndarray,
    rho_caf: np.ndarray,
    cell_type: np.ndarray,
    n: int,
    num_cell_types: int,
    q_sec_base: np.ndarray,
    chemokine_scale: float,
    K_hyp: float,
    beta_hyp: float,
    G: int,
    L: float,
    K_m: float,
    K_mp: float,
    V_pmax: float,
    rho_m: np.ndarray,
    rho_caf_grid: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_q: np.ndarray,
    s_h: np.ndarray,
) -> None:
    for p in range(G):
        for q in range(G):
            rho_m[p, q] = 0.0
            rho_caf_grid[p, q] = 0.0
            kappa_c[p, q] = 0.0
            kappa_p[p, q] = 0.0
            s_q[p, q] = 0.0
            s_h[p, q] = 0.0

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
        ci = c_cell[i] if c_cell[i] > 0.0 else 0.0
        pi = p_cell[i] if p_cell[i] > 0.0 else 0.0
        vo2_i = V_O2_eff[i] if V_O2_eff[i] > 0.0 else 0.0
        ja_i = J_acid[i] if J_acid[i] > 0.0 else 0.0

        kc_i = wi * (vo2_i / (K_m + ci))
        kp_i = wi * (V_pmax / (K_mp + pi))
        sh_i = wi * ja_i

        ti = min(max(int(cell_type[i]), 0), num_cell_types - 1)
        hyp_factor = 1.0 + beta_hyp * (K_hyp / (K_hyp + ci))
        sq_i = chemokine_scale * q_sec_base[ti] * hyp_factor * wi
        if sq_i < 0.0:
            sq_i = 0.0
        rcaf_i = 1.0 if ti == CAF else 0.0

        rho_m[i0, j0] += a00 * mi
        rho_m[i1, j0] += a10 * mi
        rho_m[i0, j1] += a01 * mi
        rho_m[i1, j1] += a11 * mi

        if rcaf_i > 0.0:
            rho_caf_grid[i0, j0] += a00 * mi
            rho_caf_grid[i1, j0] += a10 * mi
            rho_caf_grid[i0, j1] += a01 * mi
            rho_caf_grid[i1, j1] += a11 * mi

        kappa_c[i0, j0] += a00 * kc_i
        kappa_c[i1, j0] += a10 * kc_i
        kappa_c[i0, j1] += a01 * kc_i
        kappa_c[i1, j1] += a11 * kc_i

        kappa_p[i0, j0] += a00 * kp_i
        kappa_p[i1, j0] += a10 * kp_i
        kappa_p[i0, j1] += a01 * kp_i
        kappa_p[i1, j1] += a11 * kp_i

        if sq_i > 0.0:
            s_q[i0, j0] += a00 * sq_i
            s_q[i1, j0] += a10 * sq_i
            s_q[i0, j1] += a01 * sq_i
            s_q[i1, j1] += a11 * sq_i

        if sh_i > 0.0:
            s_h[i0, j0] += a00 * sh_i
            s_h[i1, j0] += a10 * sh_i
            s_h[i0, j1] += a01 * sh_i
            s_h[i1, j1] += a11 * sh_i


@njit(cache=True)
def _pde_solve_4field_seq(
    c_grid: np.ndarray,
    q_grid: np.ndarray,
    h_grid: np.ndarray,
    p_grid: np.ndarray,
    rho_m: np.ndarray,
    rho_caf_grid: np.ndarray,
    ecm_grid: np.ndarray,
    gamma_bath: np.ndarray,
    gamma_bath_p: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_q: np.ndarray,
    s_h: np.ndarray,
    rhs_c: np.ndarray,
    rhs_q: np.ndarray,
    rhs_h: np.ndarray,
    rhs_p: np.ndarray,
    c_ext: float,
    q_ext: float,
    h_ext: float,
    p_ext: float,
    gamma_0: float,
    rho_seal: float,
    gamma_buf: float,
    lambda_h_clear: float,
    lambda_q: float,
    lambda_p: float,
    caf_barrier: float,
    alpha_c: float,
    alpha_q: float,
    alpha_h: float,
    alpha_p: float,
    dt_sub: float,
    M_pde: int,
    K_rb: int,
    G: int,
) -> None:
    """4-field unconditional-positivity Patankar-IMEX RB-GS PDE solver (c, q, h, p)."""
    inv_seal = 1.0 / rho_seal
    for i in range(G):
        for j in range(G):
            gb = gamma_0 * math.exp(-rho_m[i, j] * inv_seal)
            gamma_bath[i, j] = gb
            # Stromal ECM barrier reduces local microvascular drug extravasation near CAF
            gamma_bath_p[i, j] = gb / (1.0 + 0.04 * caf_barrier * rho_caf_grid[i, j])

    four_ac = 4.0 * alpha_c
    four_aq = 4.0 * alpha_q
    four_ah = 4.0 * alpha_h
    four_ap = 4.0 * alpha_p

    for _sub in range(M_pde):
        for j in range(G):
            c_grid[0, j] = c_ext
            c_grid[G - 1, j] = c_ext
            q_grid[0, j] = q_ext
            q_grid[G - 1, j] = q_ext
            h_grid[0, j] = h_ext
            h_grid[G - 1, j] = h_ext
            p_grid[0, j] = p_ext
            p_grid[G - 1, j] = p_ext
        for i in range(G):
            c_grid[i, 0] = c_ext
            c_grid[i, G - 1] = c_ext
            q_grid[i, 0] = q_ext
            q_grid[i, G - 1] = q_ext
            h_grid[i, 0] = h_ext
            h_grid[i, G - 1] = h_ext
            p_grid[i, 0] = p_ext
            p_grid[i, G - 1] = p_ext

        for i in range(1, G - 1):
            for j in range(1, G - 1):
                gb = gamma_bath[i, j]
                gb_p = gamma_bath_p[i, j]
                rhs_c[i, j] = c_grid[i, j] + dt_sub * (gb * c_ext)
                rhs_q[i, j] = q_grid[i, j] + dt_sub * s_q[i, j]
                rhs_h[i, j] = h_grid[i, j] + dt_sub * (s_h[i, j] + (gamma_buf * gb) * h_ext)
                rhs_p[i, j] = p_grid[i, j] + dt_sub * (gb_p * p_ext)

        for _sweep in range(K_rb):
            for parity in (0, 1):
                for i in range(1, G - 1):
                    j_start = 1 + ((parity - (i + 1)) & 1)
                    for j in range(j_start, G - 1, 2):
                        gb = gamma_bath[i, j]
                        gb_p = gamma_bath_p[i, j]
                        gamma_h = gamma_buf * (gb + lambda_h_clear)

                        nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
                        c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (
                            1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac
                        )

                        nbr_q = q_grid[i - 1, j] + q_grid[i + 1, j] + q_grid[i, j - 1] + q_grid[i, j + 1]
                        q_grid[i, j] = (rhs_q[i, j] + alpha_q * nbr_q) / (
                            1.0 + dt_sub * lambda_q + four_aq
                        )

                        nbr_h = h_grid[i - 1, j] + h_grid[i + 1, j] + h_grid[i, j - 1] + h_grid[i, j + 1]
                        h_grid[i, j] = (rhs_h[i, j] + alpha_h * nbr_h) / (
                            1.0 + dt_sub * gamma_h + four_ah
                        )

                        nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
                        p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (
                            1.0 + dt_sub * (gb_p + kappa_p[i, j] + lambda_p) + four_ap
                        )


# ==============================================================================
# Conservation Audit, Safe Correlations, and Multi-Seed Hypothesis Testing
# ==============================================================================


def audit_step_conservation(
    *,
    V_max: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    q_grid: np.ndarray,
    h_grid: np.ndarray,
    pH_grid: np.ndarray,
    p_int: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    p_ext: float,
) -> Dict[str, Any]:
    """Audit strict positivity, bounds, finiteness, and conservation residual R_cons."""
    res_cp = compute_conservation_residual(
        V_max=V_max,
        r_prol=r_prol,
        r_death=r_death,
        c_grid=c_grid,
        p_grid=p_grid,
        c_max_bound=1.0,
        p_max_bound=max(float(p_ext), 1e-6),
    )
    res_qh = compute_conservation_residual(
        V_max=V_max,
        r_prol=r_prol,
        r_death=r_death,
        c_grid=q_grid,
        p_grid=h_grid,
        c_max_bound=1e6,
        p_max_bound=None,
    )

    extra_arrays = (
        c_grid,
        p_grid,
        q_grid,
        h_grid,
        pH_grid,
        p_int,
        w,
        d,
        V_max,
        r_prol,
        r_death,
    )
    nan_count = int(sum(int(np.sum(~np.isfinite(np.asarray(arr, dtype=np.float64)))) for arr in extra_arrays))

    q_arr = np.asarray(q_grid, dtype=np.float64)
    h_arr = np.asarray(h_grid, dtype=np.float64)
    ph_arr = np.asarray(pH_grid, dtype=np.float64)
    pint_arr = np.asarray(p_int, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    d_arr = np.asarray(d, dtype=np.float64)
    c_arr = np.asarray(c_grid, dtype=np.float64)

    neg_extra = 0.0
    for arr in (q_arr, h_arr, pint_arr, w_arr, d_arr):
        if arr.size > 0:
            fin = arr[np.isfinite(arr)]
            if fin.size > 0:
                min_v = float(np.min(fin))
                if min_v < 0.0:
                    neg_extra += -min_v

    ph_fin = ph_arr[np.isfinite(ph_arr)]
    min_pH = float(np.min(ph_fin)) if ph_fin.size > 0 else float("nan")
    max_pH = float(np.max(ph_fin)) if ph_fin.size > 0 else float("nan")
    ph_violation = max(0.0, PH_FLOOR - min_pH) if math.isfinite(min_pH) else 1.0

    c_fin = c_arr[np.isfinite(c_arr)]
    min_c = float(np.min(c_fin)) if c_fin.size > 0 else float("nan")
    max_c = float(np.max(c_fin)) if c_fin.size > 0 else float("nan")

    total_r = float(res_cp["R_cons"]) + float(res_qh["R_cons"]) + neg_extra + ph_violation + (
        1.0 if nan_count > 0 else 0.0
    )
    if not math.isfinite(total_r):
        total_r = 1.0

    return {
        "R_cons": float(total_r),
        "nan_count": int(nan_count),
        "min_c": min_c,
        "max_c": max_c,
        "min_pH": min_pH,
        "max_pH": max_pH,
        "R_cons_cp": float(res_cp["R_cons"]),
        "R_cons_qh": float(res_qh["R_cons"]),
    }


def safe_correlation(a: Sequence[float], b: Sequence[float]) -> Dict[str, Dict[str, float]]:
    """Compute Pearson & Spearman correlations safely without NaN on constant/small inputs."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 3:
        return {"pearson": {"r": 0.0, "p": 1.0}, "spearman": {"r": 0.0, "p": 1.0}}
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return {"pearson": {"r": 0.0, "p": 1.0}, "spearman": {"r": 0.0, "p": 1.0}}
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return {"pearson": {"r": 0.0, "p": 1.0}, "spearman": {"r": 0.0, "p": 1.0}}

    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    p_r = float(pr) if math.isfinite(float(pr)) else 0.0
    p_p = float(pp) if math.isfinite(float(pp)) else 1.0
    s_r = float(sr) if math.isfinite(float(sr)) else 0.0
    s_p = float(sp) if math.isfinite(float(sp)) else 1.0
    return {
        "pearson": {"r": p_r, "p": p_p},
        "spearman": {"r": s_r, "p": s_p},
    }


def compare_arms_across_seeds(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> Dict[str, float]:
    """Compare two multi-seed sample vectors using Welch's t-test and Mann-Whitney U."""
    a = np.asarray(values_a, dtype=np.float64).ravel()
    b = np.asarray(values_b, dtype=np.float64).ravel()
    n_a = int(a.size)
    n_b = int(b.size)
    if n_a < 2 or n_b < 2 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return {"welch_t": 0.0, "welch_p": 1.0, "mwu_u": 0.0, "mwu_p": 1.0, "n_seeds": min(n_a, n_b)}

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))

    if std_a < 1e-12 and std_b < 1e-12:
        if abs(mean_a - mean_b) < 1e-12:
            return {"welch_t": 0.0, "welch_p": 1.0, "mwu_u": 0.5 * n_a * n_b, "mwu_p": 1.0, "n_seeds": min(n_a, n_b)}
        # Strictly deterministic separation across identical replicates
        t_val = math.copysign(1e6, mean_a - mean_b)
        mwu_res = stats.mannwhitneyu(a, b, alternative="two-sided")
        return {
            "welch_t": float(t_val),
            "welch_p": 0.0,
            "mwu_u": float(mwu_res.statistic),
            "mwu_p": float(mwu_res.pvalue) if math.isfinite(float(mwu_res.pvalue)) else 1.0,
            "n_seeds": min(n_a, n_b),
        }

    t_res = stats.ttest_ind(a, b, equal_var=False)
    mwu_res = stats.mannwhitneyu(a, b, alternative="two-sided")
    t_stat = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
    t_p = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0
    u_stat = float(mwu_res.statistic) if math.isfinite(float(mwu_res.statistic)) else 0.0
    u_p = float(mwu_res.pvalue) if math.isfinite(float(mwu_res.pvalue)) else 1.0
    return {
        "welch_t": t_stat,
        "welch_p": t_p,
        "mwu_u": u_stat,
        "mwu_p": u_p,
        "n_seeds": min(n_a, n_b),
    }


# ==============================================================================
# Result Containers
# ==============================================================================


@dataclass
class CounterfactualArmResult:
    """Simulation outcome for one counterfactual intervention arm."""

    arm_name: str
    n_steps: int
    dt: float
    seed: int
    initial_tumor_biomass: float
    final_tumor_biomass: float
    tumor_survival: float
    tumor_reduction_pct: float
    core_tcell_infiltration: float
    mean_tcell_radius: float
    mean_c: float
    min_c: float
    max_c: float
    mean_pH: float
    min_pH: float
    max_pH: float
    mean_p_int_tumor: float
    max_R_cons: float
    nan_count: int
    spot_final_viability: np.ndarray
    trajectory: List[Dict[str, float]]
    final_c_grid: np.ndarray
    final_pH_grid: np.ndarray
    final_q_grid: np.ndarray
    final_p_grid: np.ndarray
    final_coords: np.ndarray
    final_cell_type: np.ndarray
    final_w: np.ndarray

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": sanitize_text(self.arm_name),
            "display_name": ARM_DISPLAY_NAMES.get(self.arm_name, self.arm_name),
            "n_steps": int(self.n_steps),
            "dt": float(self.dt),
            "seed": int(self.seed),
            "initial_tumor_biomass": float(self.initial_tumor_biomass),
            "final_tumor_biomass": float(self.final_tumor_biomass),
            "tumor_survival": float(self.tumor_survival),
            "tumor_reduction_pct": float(self.tumor_reduction_pct),
            "core_tcell_infiltration": float(self.core_tcell_infiltration),
            "mean_tcell_radius": float(self.mean_tcell_radius),
            "mean_c": float(self.mean_c),
            "min_c": float(self.min_c),
            "max_c": float(self.max_c),
            "mean_pH": float(self.mean_pH),
            "min_pH": float(self.min_pH),
            "max_pH": float(self.max_pH),
            "mean_p_int_tumor": float(self.mean_p_int_tumor),
            "max_R_cons": float(self.max_R_cons),
            "nan_count": int(self.nan_count),
        }


@dataclass
class CounterfactualResult:
    """Complete 4-arm counterfactual prediction result for a spatial tissue slice."""

    sample_id: str
    platform: str
    n_obs: int
    seed: int
    n_steps: int
    dt: float
    calibrated_params: CalibratedSliceParams
    arms: Dict[str, CounterfactualArmResult]
    ranked_interventions: List[str]
    recommended_intervention: str
    spatial_correlations: Dict[str, Dict[str, Dict[str, Dict[str, float]]]]
    max_R_cons: float
    min_c: float
    max_c: float
    min_pH: float
    max_pH: float
    nan_count: int
    m3_params: int = 578
    film_params: int = 802

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": sanitize_text(self.sample_id),
            "platform": sanitize_text(self.platform),
            "n_obs": int(self.n_obs),
            "seed": int(self.seed),
            "n_steps": int(self.n_steps),
            "dt": float(self.dt),
            "models": {
                "m3_checkpoint": "results/checkpoints/step1_M3_best.pt",
                "m3_params": int(self.m3_params),
                "film_params": int(self.film_params),
            },
            "calibrated_params": self.calibrated_params.to_dict(),
            "arms": {k: v.to_summary_dict() for k, v in self.arms.items()},
            "ranked_interventions": list(self.ranked_interventions),
            "recommended_intervention": str(self.recommended_intervention),
            "spatial_correlations": self.spatial_correlations,
            "conservation_audit": {
                "max_R_cons": float(self.max_R_cons),
                "min_c": float(self.min_c),
                "max_c": float(self.max_c),
                "min_pH": float(self.min_pH),
                "max_pH": float(self.max_pH),
                "nan_count": int(self.nan_count),
            },
        }


# ==============================================================================
# SpatialCounterfactualEngine
# ==============================================================================


class SpatialCounterfactualEngine:
    """Hybrid 4-field + 4-cell-type physics-locked counterfactual tissue rollout engine."""

    def __init__(
        self,
        checkpoint_path: Union[Path, str, None] = None,
        *,
        L: float = 1.0,
        G: int = 64,
        dt: float = 0.25,
        M_pde: int = 4,
        K_rb: int = 12,
        M_mech: int = 4,
        k_drug_kill: float = 0.18,
        killing_boost: float = 1.85,
        film_seed: int = 42,
    ) -> None:
        self.L = float(L)
        self.G = int(G)
        self.dt = float(dt)
        self.M_pde = int(M_pde)
        self.K_rb = int(K_rb)
        self.M_mech = int(M_mech)
        self.k_drug_kill = float(k_drug_kill)
        self.killing_boost = float(killing_boost)

        # Biophysical constants matching SimConfig & immune_tme_demo
        self.D_c = 0.025
        self.K_m = 0.15
        self.c_ext = C_EXT_NORM
        self.D_q = 0.030
        self.lambda_q = 0.08
        self.q_ext = 0.0
        self.D_h = 0.025
        self.h_ext = 0.0
        self.lambda_h_clear = 0.08
        self.D_p = 0.025
        self.K_mp = 0.25
        self.V_pmax = 0.0040
        self.lambda_p = 0.14
        self.gamma_0 = 20.0
        self.rho_seal = 120.0
        self.K_hyp = 0.35
        self.beta_hyp = 1.5

        # Mechanics & cell-cycle constants
        self.r_eq = 0.035
        self.r_cut = 0.055
        self.k_rep = 0.80
        self.k_adh = 0.04
        self.mu_mech = 0.25
        self.eps_g = 0.05
        self.w_div = 0.85
        self.eta_deb = 0.85
        self.lambda_clr = 0.02

        # Type-specific branchless masks (0=TUMOR, 1=CD8_TCELL, 2=MACROPHAGE, 3=CAF)
        self._kappa_mob = np.array([0.35, 2.20, 0.90, 0.02], dtype=np.float64)
        self._mech_mob = np.array([1.00, 1.00, 1.00, 0.02], dtype=np.float64)
        self._q_sec_base = np.array([0.0020, 0.0, 0.0035, 0.0], dtype=np.float64)
        self._w_c_grad = np.array([0.15, 0.0, 0.0, 0.0], dtype=np.float64)
        self._w_q_grad = np.array([0.0, 1.0, 0.85, 0.0], dtype=np.float64)
        self._prol_scale = np.array([0.65, 0.05, 0.02, 0.02], dtype=np.float64)
        self._death_scale = np.array([1.00, 0.12, 0.10, 0.05], dtype=np.float64)
        self._is_tumor_mask = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._is_caf_mask = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._is_inf_mask = np.array([0.0, 1.0, 0.5, 0.0], dtype=np.float64)

        # Load frozen 578p M3TANCell
        ckpt_path = DEFAULT_M3_CHECKPOINT if checkpoint_path is None else Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Frozen M3 checkpoint not found: {ckpt_path.name}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, Mapping) and "state_dict" in ckpt else ckpt
        self.m3_model = M3TANCell(latent_integrator="exp_euler")
        self.m3_model.load_state_dict(state_dict, strict=True)
        self.m3_model.eval()
        self.m3_params = int(count_parameters(self.m3_model))
        self.m3_weights: M3NumpyWeights = extract_m3_numpy_weights(self.m3_model, dtype=np.float64)

        # Load frozen 802p FiLMTANCell
        self.film_model = FiLMTANCell(
            init_preset="tme_biophysical",
            seed=int(film_seed),
            latent_integrator="exp_euler",
        )
        self.film_model.eval()
        self.film_params = int(count_parameters(self.film_model))
        self.film_weights: FiLMNumpyWeights = extract_film_numpy_weights(self.film_model, dtype=np.float64)

        self._warmup_kernels()

    def _warmup_kernels(self) -> None:
        n_d = 8
        G_d = 8
        W_d = DEFAULT_WINDOW_SIZE
        nbx = 8
        nb = nbx * nbx

        x_d = np.linspace(-0.2, 0.2, n_d * 2, dtype=np.float64).reshape(n_d, 2)
        m_d = np.full((n_d,), 0.65, dtype=np.float64)
        w_d = np.full((n_d,), 0.65, dtype=np.float64)
        ct_d = np.arange(n_d, dtype=np.uint8) % NUM_CELL_TYPES
        z_d = np.zeros((n_d, 4), dtype=np.float64)
        H_d = np.zeros((n_d, W_d, 4), dtype=np.float64)
        u_d = np.zeros((n_d, 4), dtype=np.float64)
        gd_d = np.zeros((n_d, 2), dtype=np.float64)
        F_d = np.zeros((n_d, 2), dtype=np.float64)
        rl_d = np.zeros((n_d,), dtype=np.float64)
        rc_d = np.zeros((n_d,), dtype=np.float64)
        cc_d = np.ones((n_d,), dtype=np.float64)
        qc_d = np.zeros((n_d,), dtype=np.float64)
        pc_d = np.zeros((n_d,), dtype=np.float64)
        phc_d = np.full((n_d,), 7.2, dtype=np.float64)
        vo2_d = np.full((n_d,), 0.002, dtype=np.float64)
        ja_d = np.zeros((n_d,), dtype=np.float64)
        rk_d = np.zeros((n_d,), dtype=np.float64)
        jk_d = np.zeros((n_d,), dtype=np.float64)
        xo_d = np.zeros_like(x_d)
        zn_d = np.zeros_like(z_d)
        Hn_d = np.zeros_like(H_d)
        vm_d = np.zeros((n_d,), dtype=np.float64)
        rp_d = np.zeros((n_d,), dtype=np.float64)
        rd_d = np.zeros((n_d,), dtype=np.float64)
        ch_d = np.zeros((n_d,), dtype=np.float64)

        cb = np.zeros((n_d,), dtype=np.int32)
        si = np.zeros((n_d,), dtype=np.int32)
        bc = np.zeros((nb,), dtype=np.int32)
        bo = np.zeros((nb + 1,), dtype=np.int32)
        bcur = np.zeros((nb,), dtype=np.int32)

        _build_cell_list_seq(x_d, n_d, 1.0, 1.0 / 0.25, nbx, cb, bc, bo, bcur, si)
        _compute_tme_forces_seq(
            x_d, m_d, ct_d, n_d, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
            nbx, cb, bo, si, self.r_eq, self.r_cut, self.k_rep, self.k_adh, 0.0,
            F_d, rl_d, rc_d,
        )
        _compute_jux_kill_seq(
            x_d, w_d, rk_d, rc_d, ct_d, n_d, NUM_CELL_TYPES, self._is_tumor_mask,
            nbx, cb, bo, si, self.r_cut, 1.0, 1.0, jk_d,
        )

        g1 = np.ones((G_d, G_d), dtype=np.float64)
        g0 = np.zeros((G_d, G_d), dtype=np.float64)
        gph = np.full((G_d, G_d), 7.4, dtype=np.float64)
        gcx, gcy, gqx, gqy, gpx, gpy = (g0.copy() for _ in range(6))
        _compute_three_grid_grads_seq(g1, g0, g0, G_d, 2.0 / (G_d - 1), gcx, gcy, gqx, gqy, gpx, gpy)
        _cic_gather_4field_seq(
            x_d, ct_d, n_d, NUM_CELL_TYPES, self._w_c_grad, self._w_q_grad,
            G_d, 1.0, g1, g0, g0, gph, g0, gcx, gcy, gqx, gqy, gpx, gpy, rl_d,
            cc_d, qc_d, pc_d, phc_d, cc_d.copy(), gd_d.copy(), u_d, u_d.copy(), gd_d,
        )
        hard_tan_step(u_d, z_d, H_d, self.m3_weights, self.dt)
        film_tan_step_into(
            u_d, z_d, H_d, ct_d, n_d, self.film_weights, self.dt,
            zn_d, Hn_d, vm_d, rp_d, rd_d, ch_d, rk_d,
        )
        rm, rcg, kc, kp, sq, sh, gb, gbp, rc_g, rq_g, rh_g, rp_g = (g0.copy() for _ in range(12))
        _cic_splat_4field_seq(
            x_d, w_d, m_d, cc_d, pc_d, vo2_d, ja_d, rc_d, ct_d, n_d, NUM_CELL_TYPES,
            self._q_sec_base, 1.0, self.K_hyp, self.beta_hyp, G_d, 1.0, self.K_m, self.K_mp, self.V_pmax,
            rm, rcg, kc, kp, sq, sh,
        )
        _pde_solve_4field_seq(
            g1, g0.copy(), g0.copy(), g0.copy(), rm, rcg, g0, gb, gbp, kc, kp, sq, sh,
            rc_g, rq_g, rh_g, rp_g, 1.0, 0.0, 0.0, 0.0,
            self.gamma_0, self.rho_seal, 1.0, self.lambda_h_clear, self.lambda_q, self.lambda_p,
            0.15, 0.05, 0.05, 0.05, 0.05, 0.0625, 1, 1, G_d,
        )
        _tme_pos_step_seq(
            x_d, w_d, F_d, gd_d, ch_d, rc_d, ct_d, n_d, NUM_CELL_TYPES,
            self._kappa_mob, self._mech_mob, self._is_inf_mask, 0.15, 0.05,
            self.mu_mech, self.eps_g, self.L - self.r_eq, xo_d,
        )

    def _prepare_base_snapshot(
        self,
        bio_state: BiophysicalState,
        seed: int,
    ) -> Dict[str, Any]:
        """Apply one seeded micro-perturbation ONCE before cloning bit-identically to all 4 arms."""
        n_0 = bio_state.n_obs
        max_cells = max(2048, 3 * n_0)
        W = DEFAULT_WINDOW_SIZE
        G = int(bio_state.grid_size)
        bound = float(self.L) - float(self.r_eq)

        rng = np.random.default_rng(int(seed))
        dx_pert = rng.normal(0.0, 0.008 * self.r_eq, size=(n_0, 2))
        dw_pert = rng.normal(0.0, 0.02 * bio_state.w_0)

        x = np.zeros((max_cells, 2), dtype=np.float64)
        w = np.zeros((max_cells,), dtype=np.float64)
        d = np.zeros((max_cells,), dtype=np.float64)
        p_int = np.zeros((max_cells,), dtype=np.float64)
        ct = np.zeros((max_cells,), dtype=np.uint8)
        origin_idx = np.full((max_cells,), -1, dtype=np.int64)

        z_m3 = np.zeros((max_cells, 4), dtype=np.float64)
        H_m3 = np.zeros((max_cells, W, 4), dtype=np.float64)
        z_film = np.zeros((max_cells, 4), dtype=np.float64)
        H_film = np.zeros((max_cells, W, 4), dtype=np.float64)

        x[:n_0] = np.clip(bio_state.coords_norm + dx_pert, -bound, bound)
        w[:n_0] = np.clip(bio_state.w_0 + dw_pert, 0.05, 0.95)
        d[:n_0] = np.clip(bio_state.d_0, 0.0, 1.0)
        ct[:n_0] = bio_state.cell_type_id.astype(np.uint8)
        origin_idx[:n_0] = np.arange(n_0, dtype=np.int64)

        z_m3[:n_0] = bio_state.z_0
        H_m3[:n_0] = bio_state.H_0
        H_film[:n_0] = bio_state.H_film_0

        # Warm up FiLM latent z_film 1 step deterministically on sensory state (in-place)
        zn_f = np.empty((n_0, 4), dtype=np.float64)
        Hn_f = np.empty((n_0, W, 4), dtype=np.float64)
        film_tan_step_into(
            bio_state.u_film_0.copy(),
            np.zeros((n_0, 4), dtype=np.float64),
            H_film[:n_0].copy(),
            ct[:n_0],
            n_0,
            self.film_weights,
            self.dt,
            zn_f,
            Hn_f,
            np.empty((n_0,), dtype=np.float64),
            np.empty((n_0,), dtype=np.float64),
            np.empty((n_0,), dtype=np.float64),
            np.empty((n_0,), dtype=np.float64),
            np.empty((n_0,), dtype=np.float64),
        )
        z_film[:n_0] = zn_f
        H_film[:n_0] = Hn_f

        tumor_mask_0 = ct[:n_0] == TUMOR
        init_tumor_biomass = float(np.sum(w[:n_0][tumor_mask_0])) if np.any(tumor_mask_0) else 0.0
        w_0_ref = w[:n_0].copy()

        # Scale-invariant tissue sealing calibrated from initial CIC tissue density
        rm_init = np.zeros((G, G), dtype=np.float64)
        rcg_init = np.zeros((G, G), dtype=np.float64)
        kc_init = np.zeros((G, G), dtype=np.float64)
        kp_init = np.zeros((G, G), dtype=np.float64)
        sq_init = np.zeros((G, G), dtype=np.float64)
        sh_init = np.zeros((G, G), dtype=np.float64)
        _cic_splat_4field_seq(
            x[:n_0], w[:n_0], np.clip(w[:n_0] + d[:n_0], 0.0, 1.0),
            bio_state.c_0_cell, np.zeros((n_0,), dtype=np.float64),
            np.full((n_0,), 0.002, dtype=np.float64), np.zeros((n_0,), dtype=np.float64),
            np.zeros((n_0,), dtype=np.float64), ct[:n_0], n_0, NUM_CELL_TYPES,
            self._q_sec_base, 1.0, self.K_hyp, self.beta_hyp, G, self.L, self.K_m, self.K_mp, self.V_pmax,
            rm_init, rcg_init, kc_init, kp_init, sq_init, sh_init,
        )
        nz_rm = rm_init[rm_init > 1.0]
        if nz_rm.size > 0:
            p75_rho = float(np.percentile(nz_rm, 75))
            rho_seal_eff = float(np.clip(p75_rho / 5.5, 12.0, 140.0))
        else:
            rho_seal_eff = 60.0

        return {
            "n_0": n_0,
            "max_cells": max_cells,
            "G": G,
            "W": W,
            "R_core": float(bio_state.R_core),
            "rho_seal_eff": rho_seal_eff,
            "stroma_grid_0": bio_state.stroma_grid.copy(),
            "x": x,
            "w": w,
            "d": d,
            "p_int": p_int,
            "ct": ct,
            "origin_idx": origin_idx,
            "z_m3": z_m3,
            "H_m3": H_m3,
            "z_film": z_film,
            "H_film": H_film,
            "c_grid": bio_state.c_0_grid.copy(),
            "q_grid": bio_state.q_0_grid.copy(),
            "h_grid": bio_state.h_0_grid.copy(),
            "pH_grid": bio_state.pH_0_grid.copy(),
            "init_tumor_biomass": init_tumor_biomass,
            "w_0_ref": w_0_ref,
        }

    def _run_single_arm(
        self,
        snapshot: Mapping[str, Any],
        knobs: _ArmKnobs,
        params: CalibratedSliceParams,
        *,
        n_steps: int,
        dt: float,
        seed: int,
    ) -> CounterfactualArmResult:
        """Roll out one counterfactual arm from a bit-identical deep copy of ``snapshot``."""
        n_0 = int(snapshot["n_0"])
        max_cells = int(snapshot["max_cells"])
        G = int(snapshot["G"])
        W = int(snapshot["W"])
        R_core = float(snapshot["R_core"])
        rho_seal_eff = float(snapshot["rho_seal_eff"])
        init_tumor_biomass = float(snapshot["init_tumor_biomass"])
        w_0_ref: np.ndarray = snapshot["w_0_ref"]

        # Deep clone bit-identical initial arrays
        x = snapshot["x"].copy()
        w = snapshot["w"].copy()
        d = snapshot["d"].copy()
        p_int = snapshot["p_int"].copy()
        ct = snapshot["ct"].copy()
        origin_idx = snapshot["origin_idx"].copy()
        z_m3 = snapshot["z_m3"].copy()
        H_m3 = snapshot["H_m3"].copy()
        z_film = snapshot["z_film"].copy()
        H_film = snapshot["H_film"].copy()

        c_grid = snapshot["c_grid"].copy()
        q_grid = snapshot["q_grid"].copy()
        h_grid = snapshot["h_grid"].copy()
        pH_grid = snapshot["pH_grid"].copy()
        ecm_retain = min(1.0, knobs.caf_barrier / max(params.caf_barrier_base, 0.15))
        ecm_grid = ecm_retain * snapshot["stroma_grid_0"]
        # Start extracellular drug at 0 inside tissue; Dirichlet bath applies p_ext on boundary
        p_grid = np.zeros((G, G), dtype=np.float64)

        dx_grid = (2.0 * self.L) / float(G - 1)
        dt_sub = dt / float(self.M_pde)
        dt_mech = dt / float(self.M_mech)
        bound = self.L - self.r_eq
        alpha_c = self.D_c * dt_sub / (dx_grid * dx_grid)
        alpha_q = self.D_q * dt_sub / (dx_grid * dx_grid)
        alpha_h = self.D_h * dt_sub / (dx_grid * dx_grid)
        alpha_p = self.D_p * dt_sub / (dx_grid * dx_grid)

        h_bin = float(self.r_cut)
        n_bins_x = max(1, int(math.ceil((2.0 * self.L) / h_bin)))
        n_bins = n_bins_x * n_bins_x
        cell_bin = np.zeros((max_cells,), dtype=np.int32)
        sorted_idx = np.zeros((max_cells,), dtype=np.int32)
        bin_counts = np.zeros((n_bins,), dtype=np.int32)
        bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
        bin_cursor = np.zeros((n_bins,), dtype=np.int32)

        # Reusable scratch arrays
        grad_cx = np.zeros((G, G), dtype=np.float64)
        grad_cy = np.zeros((G, G), dtype=np.float64)
        grad_qx = np.zeros((G, G), dtype=np.float64)
        grad_qy = np.zeros((G, G), dtype=np.float64)
        grad_ex = np.zeros((G, G), dtype=np.float64)
        grad_ey = np.zeros((G, G), dtype=np.float64)

        rho_m = np.zeros((G, G), dtype=np.float64)
        rho_caf_grid = np.zeros((G, G), dtype=np.float64)
        gamma_bath = np.zeros((G, G), dtype=np.float64)
        gamma_bath_p = np.zeros((G, G), dtype=np.float64)
        kappa_c = np.zeros((G, G), dtype=np.float64)
        kappa_p = np.zeros((G, G), dtype=np.float64)
        s_q = np.zeros((G, G), dtype=np.float64)
        s_h = np.zeros((G, G), dtype=np.float64)
        rhs_c = np.zeros((G, G), dtype=np.float64)
        rhs_q = np.zeros((G, G), dtype=np.float64)
        rhs_h = np.zeros((G, G), dtype=np.float64)
        rhs_p = np.zeros((G, G), dtype=np.float64)

        F_mech = np.zeros((max_cells, 2), dtype=np.float64)
        rho_loc = np.zeros((max_cells,), dtype=np.float64)
        rho_caf = np.zeros((max_cells,), dtype=np.float64)
        barrier_density = np.zeros((max_cells,), dtype=np.float64)
        c_cell = np.zeros((max_cells,), dtype=np.float64)
        q_cell = np.zeros((max_cells,), dtype=np.float64)
        p_cell = np.zeros((max_cells,), dtype=np.float64)
        pH_cell = np.zeros((max_cells,), dtype=np.float64)
        ecm_cell = np.zeros((max_cells,), dtype=np.float64)
        grad_ecm = np.zeros((max_cells, 2), dtype=np.float64)
        u_m3_act = np.zeros((max_cells, 4), dtype=np.float64)
        u_film_act = np.zeros((max_cells, 4), dtype=np.float64)
        grad_drive = np.zeros((max_cells, 2), dtype=np.float64)
        x_post = np.zeros((max_cells, 2), dtype=np.float64)
        x_sub = np.zeros((max_cells, 2), dtype=np.float64)

        zn_film = np.zeros((max_cells, 4), dtype=np.float64)
        Hn_film = np.zeros((max_cells, W, 4), dtype=np.float64)
        V_max_film = np.zeros((max_cells,), dtype=np.float64)
        r_prol_film = np.zeros((max_cells,), dtype=np.float64)
        r_death_film = np.zeros((max_cells,), dtype=np.float64)
        chi_film = np.zeros((max_cells,), dtype=np.float64)
        r_kill_film = np.zeros((max_cells,), dtype=np.float64)
        jux_kill = np.zeros((max_cells,), dtype=np.float64)

        def _collect_step_metrics(step_idx: int, r_cons_val: float, n_div: int) -> Dict[str, float]:
            live = w >= LIVE_BIOMASS_THRESH
            tum_live = live & (ct == TUMOR)
            tc_live = live & (ct == CD8_TCELL)
            tum_bio = float(np.sum(w[tum_live]))
            tum_surv = float(tum_bio / init_tumor_biomass) if init_tumor_biomass > 1e-12 else 0.0
            if np.any(tc_live):
                r_tc = np.hypot(x[tc_live, 0], x[tc_live, 1])
                infil = float(np.mean(r_tc <= R_core))
                mean_r_tc = float(np.mean(r_tc))
            else:
                infil = 0.0
                mean_r_tc = 0.0
            mean_pint_t = float(np.mean(p_int[tum_live])) if np.any(tum_live) else 0.0
            return {
                "step": float(step_idx),
                "t": float(step_idx * dt),
                "tumor_biomass": tum_bio,
                "tumor_survival": tum_surv,
                "core_tcell_infiltration": infil,
                "mean_tcell_radius": mean_r_tc,
                "min_c": float(np.min(c_grid)),
                "max_c": float(np.max(c_grid)),
                "mean_c": float(np.mean(c_grid)),
                "min_pH": float(np.min(pH_grid)),
                "max_pH": float(np.max(pH_grid)),
                "mean_pH": float(np.mean(pH_grid)),
                "mean_q": float(np.mean(q_grid)),
                "mean_p": float(np.mean(p_grid)),
                "mean_p_int_tumor": mean_pint_t,
                "R_cons": float(r_cons_val),
                "n_active": float(np.sum(np.clip(w + d, 0.0, 1.0) >= ACTIVE_MASS_THRESH)),
                "n_divisions": float(n_div),
            }

        trajectory: List[Dict[str, float]] = [_collect_step_metrics(0, 0.0, 0)]
        max_R_cons = 0.0
        total_nan_count = 0
        min_c_all = float(np.min(c_grid))
        max_c_all = float(np.max(c_grid))
        min_pH_all = float(np.min(pH_grid))
        max_pH_all = float(np.max(pH_grid))

        for step_idx in range(1, int(n_steps) + 1):
            m_all = np.clip(w + d, 0.0, 1.0)
            active_idx = np.flatnonzero(m_all >= ACTIVE_MASS_THRESH)
            n = int(active_idx.size)

            if n == 0:
                rho_m.fill(0.0)
                rho_caf_grid.fill(0.0)
                kappa_c.fill(0.0)
                kappa_p.fill(0.0)
                s_q.fill(0.0)
                s_h.fill(0.0)
                _pde_solve_4field_seq(
                    c_grid, q_grid, h_grid, p_grid,
                    rho_m, rho_caf_grid, ecm_grid, gamma_bath, gamma_bath_p,
                    kappa_c, kappa_p, s_q, s_h, rhs_c, rhs_q, rhs_h, rhs_p,
                    self.c_ext, self.q_ext, self.h_ext, knobs.p_ext,
                    self.gamma_0, rho_seal_eff, knobs.gamma_buf,
                    self.lambda_h_clear, self.lambda_q, self.lambda_p,
                    knobs.caf_barrier, alpha_c, alpha_q, alpha_h, alpha_p,
                    dt_sub, self.M_pde, self.K_rb, G,
                )
                pH_grid = compute_pH_from_acid(h_grid)
                empty_f = np.zeros((0,), dtype=np.float64)
                audit = audit_step_conservation(
                    V_max=empty_f, r_prol=empty_f, r_death=empty_f,
                    c_grid=c_grid, p_grid=p_grid, q_grid=q_grid, h_grid=h_grid, pH_grid=pH_grid,
                    p_int=p_int, w=w, d=d, p_ext=knobs.p_ext,
                )
                max_R_cons = max(max_R_cons, audit["R_cons"])
                total_nan_count += audit["nan_count"]
                min_c_all = min(min_c_all, audit["min_c"])
                max_c_all = max(max_c_all, audit["max_c"])
                min_pH_all = min(min_pH_all, audit["min_pH"])
                max_pH_all = max(max_pH_all, audit["max_pH"])
                trajectory.append(_collect_step_metrics(step_idx, audit["R_cons"], 0))
                continue

            x_act = x[active_idx]
            w_act = w[active_idx]
            d_act = d[active_idx]
            m_act = m_all[active_idx]
            ct_act = ct[active_idx]
            p_int_act = p_int[active_idx]
            z_m3_act = z_m3[active_idx]
            H_m3_act = H_m3[active_idx]
            z_film_act = z_film[active_idx]
            H_film_act = H_film[active_idx]

            # Stage 1: O(N) Cell-List Mechanics + CAF Density + 4-Field CIC Sense
            _build_cell_list_seq(
                x_act, n, self.L, 1.0 / h_bin, n_bins_x,
                cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx,
            )
            _compute_tme_forces_seq(
                x_act, m_act, ct_act, n, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
                n_bins_x, cell_bin, bin_offsets, sorted_idx,
                self.r_eq, self.r_cut, self.k_rep, self.k_adh, knobs.caf_rep_extra,
                F_mech, rho_loc, rho_caf,
            )
            _compute_three_grid_grads_seq(
                c_grid, q_grid, ecm_grid, G, dx_grid,
                grad_cx, grad_cy, grad_qx, grad_qy, grad_ex, grad_ey,
            )
            _cic_gather_4field_seq(
                x_act, ct_act, n, NUM_CELL_TYPES, self._w_c_grad, self._w_q_grad,
                G, self.L, c_grid, q_grid, p_grid, pH_grid, ecm_grid,
                grad_cx, grad_cy, grad_qx, grad_qy, grad_ex, grad_ey, rho_loc[:n],
                c_cell, q_cell, p_cell, pH_cell, ecm_cell, grad_ecm,
                u_m3_act, u_film_act, grad_drive,
            )
            barrier_density[:n] = rho_caf[:n] + 1.2 * ecm_cell[:n]
            if knobs.caf_rep_extra > 0.0:
                inf_w = self._is_inf_mask[ct_act][:, None]
                F_mech[:n] -= 0.40 * knobs.caf_rep_extra * inf_w * grad_ecm[:n]

            # Stage 2: Dual Frozen Physics-Locked Micro-Models (578p M3 + 802p FiLM)
            zn_m3, Hn_m3, out_m3 = hard_tan_step(
                u_m3_act[:n], z_m3_act, H_m3_act, self.m3_weights, dt
            )
            film_tan_step_into(
                u_film_act, z_film_act, H_film_act, ct_act, n, self.film_weights, dt,
                zn_film, Hn_film, V_max_film, r_prol_film, r_death_film, chi_film, r_kill_film,
            )

            # Coupled metabolic uptake and glycolytic acid flux (SPEC §3.4)
            # Only metabolically active hypoxic tumor cells drive strong Warburg acid flux.
            is_tum_act = self._is_tumor_mask[ct_act]
            V_O2_eff = np.where(
                ct_act == TUMOR,
                0.5 * out_m3["V_max"] + 0.5 * V_max_film[:n],
                V_max_film[:n],
            )
            c_act = np.maximum(c_cell[:n], 0.0)
            psi_w = warburg_factor_np(c_act)
            V_Glc_eff = V_O2_eff * (1.0 + 1.5 * psi_w)
            g_eff = np.clip(0.35 + 0.65 * c_act, 0.15, 1.0)
            J_acid = np.maximum(
                (0.95 * is_tum_act + 0.03 * (1.0 - is_tum_act))
                * params.acid_flux_scale * 2.0 * psi_w * V_Glc_eff * (g_eff / (0.15 + g_eff)),
                0.0,
            )

            # Juxtacrine contact killing inside 3x3 neighbor stencil (impeded by CAF/ECM barrier)
            _compute_jux_kill_seq(
                x_act, w_act, r_kill_film, barrier_density, ct_act, n, NUM_CELL_TYPES,
                self._is_tumor_mask, n_bins_x, cell_bin, bin_offsets, sorted_idx,
                self.r_cut, knobs.caf_barrier, self.killing_boost, jux_kill,
            )

            # Stage 3: 4-Field Patankar-IMEX RB-GS PDE (c, q, h, p)
            _cic_splat_4field_seq(
                x_act, w_act, m_act, c_cell, p_cell, V_O2_eff, J_acid, rho_caf, ct_act, n,
                NUM_CELL_TYPES, self._q_sec_base, knobs.chemokine_scale,
                self.K_hyp, self.beta_hyp, G, self.L, self.K_m, self.K_mp, self.V_pmax,
                rho_m, rho_caf_grid, kappa_c, kappa_p, s_q, s_h,
            )
            _pde_solve_4field_seq(
                c_grid, q_grid, h_grid, p_grid,
                rho_m, rho_caf_grid, ecm_grid, gamma_bath, gamma_bath_p,
                kappa_c, kappa_p, s_q, s_h, rhs_c, rhs_q, rhs_h, rhs_p,
                self.c_ext, self.q_ext, self.h_ext, knobs.p_ext,
                self.gamma_0, rho_seal_eff, knobs.gamma_buf,
                self.lambda_h_clear, self.lambda_q, self.lambda_p,
                knobs.caf_barrier, alpha_c, alpha_q, alpha_h, alpha_p,
                dt_sub, self.M_pde, self.K_rb, G,
            )
            pH_grid = compute_pH_from_acid(h_grid)

            # Stage 4: Overdamped Mechanics & Chemotaxis (M_mech substeps)
            _tme_pos_step_seq(
                x_act, w_act, F_mech, grad_drive, chi_film, barrier_density, ct_act,
                n, NUM_CELL_TYPES, self._kappa_mob, self._mech_mob, self._is_inf_mask,
                knobs.caf_barrier, dt_mech, self.mu_mech, self.eps_g, bound, x_post,
            )
            for _sub_m in range(1, self.M_mech):
                np.copyto(x_sub[:n], x_post[:n])
                _build_cell_list_seq(
                    x_sub, n, self.L, 1.0 / h_bin, n_bins_x,
                    cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx,
                )
                _compute_tme_forces_seq(
                    x_sub, m_act, ct_act, n, NUM_CELL_TYPES, self._is_caf_mask, self._is_inf_mask,
                    n_bins_x, cell_bin, bin_offsets, sorted_idx,
                    self.r_eq, self.r_cut, self.k_rep, self.k_adh, knobs.caf_rep_extra,
                    F_mech, rho_loc, rho_caf,
                )
                barrier_density[:n] = rho_caf[:n] + 1.2 * ecm_cell[:n]
                if knobs.caf_rep_extra > 0.0:
                    inf_w = self._is_inf_mask[ct_act][:, None]
                    F_mech[:n] -= 0.40 * knobs.caf_rep_extra * inf_w * grad_ecm[:n]
                _tme_pos_step_seq(
                    x_sub, w_act, F_mech, grad_drive, chi_film, barrier_density, ct_act,
                    n, NUM_CELL_TYPES, self._kappa_mob, self._mech_mob, self._is_inf_mask,
                    knobs.caf_barrier, dt_mech, self.mu_mech, self.eps_g, bound, x_post,
                )

            # Stage 5: Intracellular PK, Tumor-Selective Drug Killing, Biomass & Mitosis
            # Small-molecule drug uptake experiences local CAF permeability attenuation
            # (rho_caf) and Henderson-Hasselbalch weak-base ion trapping (phi_trap).
            barrier_perm = 1.0 / (1.0 + 0.08 * knobs.caf_barrier * rho_caf[:n])
            phi_trap = ion_trapping_factor_np(
                pH_cell[:n], drug_type="weak_base", pH_i=PH_I_DEFAULT, pKa=PKA_WEAK_BASE_DEFAULT
            )
            k_in_eff = 0.45 * barrier_perm * phi_trap
            k_eff = 0.35
            decay_pk = math.exp(-k_eff * dt)
            expm1_factor = -math.expm1(-k_eff * dt) / k_eff
            p_int_next = np.maximum(
                p_int_act * decay_pk + (k_in_eff * np.maximum(p_cell[:n], 0.0)) * expm1_factor,
                0.0,
            )

            live_f = (w_act >= LIVE_BIOMASS_THRESH).astype(np.float64)
            r_prol_coupled = np.where(
                ct_act == TUMOR,
                0.5 * out_m3["r_prol"] + 0.5 * r_prol_film[:n],
                r_prol_film[:n],
            )
            r_drug_kill = is_tum_act * self.k_drug_kill * p_int_next
            rp_eff = live_f * self._prol_scale[ct_act] * r_prol_coupled
            rd_eff = live_f * (
                self._death_scale[ct_act] * r_death_film[:n]
                + jux_kill[:n]
                + r_drug_kill
            )

            w_new = np.clip(w_act + dt * (rp_eff - rd_eff) * w_act, 0.0, 1.0)
            d_new = np.clip(d_act + dt * (self.eta_deb * rd_eff * w_act - self.lambda_clr * d_act), 0.0, 1.0)

            x[active_idx] = x_post[:n]
            z_m3[active_idx] = zn_m3
            H_m3[active_idx] = Hn_m3
            z_film[active_idx] = zn_film[:n]
            H_film[active_idx] = Hn_film[:n]
            p_int[active_idx] = p_int_next
            w[active_idx] = w_new
            d[active_idx] = d_new

            m_post_all = np.clip(w + d, 0.0, 1.0)
            vacant_idx = np.flatnonzero(m_post_all < ACTIVE_MASS_THRESH)
            if vacant_idx.size > 0:
                w[vacant_idx] = 0.0
                d[vacant_idx] = 0.0
                p_int[vacant_idx] = 0.0
                z_m3[vacant_idx] = 0.0
                H_m3[vacant_idx] = 0.0
                z_film[vacant_idx] = 0.0
                H_film[vacant_idx] = 0.0
                origin_idx[vacant_idx] = -1

            # Deterministic mitosis preserving origin_idx
            parent_local = np.flatnonzero(w_new >= self.w_div)
            k_div = 0
            if parent_local.size > 0 and vacant_idx.size > 0:
                order = np.lexsort((parent_local, -w_new[parent_local]))
                sorted_parents = parent_local[order]
                k_div = min(int(sorted_parents.size), int(vacant_idx.size))
                p_loc = sorted_parents[:k_div]
                p_sel = active_idx[p_loc]
                v_sel = vacant_idx[:k_div]

                grad_p = grad_drive[p_loc]
                grad_norm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
                u_grad = grad_p / grad_norm_p
                angles = 2.0 * math.pi * p_sel.astype(np.float64) * GOLDEN_ANGLE_INV
                u_golden = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
                u_hat = np.where(grad_norm_p > 1e-6, u_grad, u_golden)

                x[v_sel] = np.clip(x[p_sel] + 0.015 * u_hat, -bound, bound)
                half_w = 0.5 * w[p_sel]
                w[p_sel] = half_w
                w[v_sel] = half_w
                d[v_sel] = 0.0
                p_int[v_sel] = p_int[p_sel]
                ct[v_sel] = ct[p_sel]
                origin_idx[v_sel] = origin_idx[p_sel]
                z_m3[v_sel] = z_m3[p_sel]
                H_m3[v_sel] = H_m3[p_sel]
                z_film[v_sel] = z_film[p_sel]
                H_film[v_sel] = H_film[p_sel]

            audit = audit_step_conservation(
                V_max=V_O2_eff,
                r_prol=rp_eff,
                r_death=rd_eff,
                c_grid=c_grid,
                p_grid=p_grid,
                q_grid=q_grid,
                h_grid=h_grid,
                pH_grid=pH_grid,
                p_int=p_int,
                w=w,
                d=d,
                p_ext=knobs.p_ext,
            )
            max_R_cons = max(max_R_cons, audit["R_cons"])
            total_nan_count += audit["nan_count"]
            min_c_all = min(min_c_all, audit["min_c"])
            max_c_all = max(max_c_all, audit["max_c"])
            min_pH_all = min(min_pH_all, audit["min_pH"])
            max_pH_all = max(max_pH_all, audit["max_pH"])
            trajectory.append(_collect_step_metrics(step_idx, audit["R_cons"], k_div))

        # Lineage-tracked spot_final_viability of exact length N_0
        valid_lineage = (origin_idx >= 0) & (origin_idx < n_0) & (w >= LIVE_BIOMASS_THRESH)
        if np.any(valid_lineage):
            spot_sum = np.bincount(
                origin_idx[valid_lineage],
                weights=w[valid_lineage],
                minlength=n_0,
            ).astype(np.float64)
        else:
            spot_sum = np.zeros((n_0,), dtype=np.float64)
        spot_final_viability = np.ascontiguousarray(
            spot_sum / np.maximum(w_0_ref, 1e-8),
            dtype=np.float64,
        )

        final_m = trajectory[-1]
        tum_surv_final = float(final_m["tumor_survival"])
        active_post = np.flatnonzero(np.clip(w + d, 0.0, 1.0) >= ACTIVE_MASS_THRESH)

        return CounterfactualArmResult(
            arm_name=knobs.arm_name,
            n_steps=int(n_steps),
            dt=float(dt),
            seed=int(seed),
            initial_tumor_biomass=init_tumor_biomass,
            final_tumor_biomass=float(final_m["tumor_biomass"]),
            tumor_survival=tum_surv_final,
            tumor_reduction_pct=float(100.0 * (1.0 - tum_surv_final)),
            core_tcell_infiltration=float(final_m["core_tcell_infiltration"]),
            mean_tcell_radius=float(final_m["mean_tcell_radius"]),
            mean_c=float(final_m["mean_c"]),
            min_c=float(min_c_all),
            max_c=float(max_c_all),
            mean_pH=float(final_m["mean_pH"]),
            min_pH=float(min_pH_all),
            max_pH=float(max_pH_all),
            mean_p_int_tumor=float(final_m["mean_p_int_tumor"]),
            max_R_cons=float(max_R_cons),
            nan_count=int(total_nan_count),
            spot_final_viability=spot_final_viability,
            trajectory=trajectory,
            final_c_grid=np.ascontiguousarray(c_grid, dtype=np.float64),
            final_pH_grid=np.ascontiguousarray(pH_grid, dtype=np.float64),
            final_q_grid=np.ascontiguousarray(q_grid, dtype=np.float64),
            final_p_grid=np.ascontiguousarray(p_grid, dtype=np.float64),
            final_coords=np.ascontiguousarray(x[active_post], dtype=np.float64),
            final_cell_type=np.ascontiguousarray(ct[active_post], dtype=np.int64),
            final_w=np.ascontiguousarray(w[active_post], dtype=np.float64),
        )

    def run_counterfactuals(
        self,
        bio_state: BiophysicalState,
        *,
        n_steps: int = 40,
        dt: Optional[float] = None,
        seed: int = 0,
    ) -> CounterfactualResult:
        """Run all 4 counterfactual perturbations from a single spatial ``BiophysicalState``."""
        if not isinstance(bio_state, BiophysicalState):
            raise TypeError(f"Expected BiophysicalState, got {type(bio_state).__name__}")
        bio_state.validate()

        dt_eff = float(self.dt if dt is None else dt)
        steps_eff = int(n_steps)
        if steps_eff < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")
        if not math.isfinite(dt_eff) or dt_eff <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt_eff!r}")

        params = calibrate_biophysical_params(bio_state)
        arm_knobs = _build_arm_knobs(params)
        snapshot = self._prepare_base_snapshot(bio_state, seed=int(seed))

        arms: Dict[str, CounterfactualArmResult] = {}
        for arm_name in ARM_NAMES:
            arms[arm_name] = self._run_single_arm(
                snapshot,
                arm_knobs[arm_name],
                params,
                n_steps=steps_eff,
                dt=dt_eff,
                seed=int(seed),
            )

        # Rank interventions from lowest tumor survival (strongest reduction) to highest
        treatment_arms = [a for a in ARM_NAMES if a != "untreated_control"]
        ranked_treatments = sorted(
            treatment_arms,
            key=lambda name: (arms[name].tumor_survival, -arms[name].core_tcell_infiltration),
        )
        ranked_all = ranked_treatments + ["untreated_control"]
        recommended = ranked_treatments[0]

        spatial_corrs: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
        for arm_name, arm_res in arms.items():
            spatial_corrs[arm_name] = {
                sig_key: safe_correlation(bio_state.module_scores[sig_key], arm_res.spot_final_viability)
                for sig_key in ("hypoxia_score", "stroma_score", "immune_score", "prolif_score")
            }

        max_R_cons = max(arm.max_R_cons for arm in arms.values())
        min_c = min(arm.min_c for arm in arms.values())
        max_c = max(arm.max_c for arm in arms.values())
        min_pH = min(arm.min_pH for arm in arms.values())
        max_pH = max(arm.max_pH for arm in arms.values())
        nan_count = sum(arm.nan_count for arm in arms.values())

        return CounterfactualResult(
            sample_id=sanitize_text(bio_state.sample_id),
            platform=sanitize_text(bio_state.platform),
            n_obs=int(bio_state.n_obs),
            seed=int(seed),
            n_steps=steps_eff,
            dt=dt_eff,
            calibrated_params=params,
            arms=arms,
            ranked_interventions=ranked_all,
            recommended_intervention=recommended,
            spatial_correlations=spatial_corrs,
            max_R_cons=float(max_R_cons),
            min_c=float(min_c),
            max_c=float(max_c),
            min_pH=float(min_pH),
            max_pH=float(max_pH),
            nan_count=int(nan_count),
            m3_params=self.m3_params,
            film_params=self.film_params,
        )


# ==============================================================================
# VTK Legacy ASCII 3.0 & Zero-CDN Standalone HTML Exporters
# ==============================================================================


def _format_vtk_float(value: float) -> str:
    val = float(value)
    if val == 0.0:
        val = 0.0
    return f"{val:.9g}"


def export_vtk_polydata(
    out_path: Union[str, Path],
    bio_state: BiophysicalState,
    result: CounterfactualResult,
) -> Path:
    """Export mapped spatial spots + gene modules + counterfactual viabilities as VTK 3.0 POLYDATA."""
    if not isinstance(bio_state, BiophysicalState):
        raise TypeError(f"Expected BiophysicalState, got {type(bio_state).__name__}")
    if not isinstance(result, CounterfactualResult):
        raise TypeError(f"Expected CounterfactualResult, got {type(result).__name__}")

    n_pts = int(bio_state.n_obs)
    coords_2d = np.asarray(bio_state.coords_norm, dtype=np.float64)
    if coords_2d.shape != (n_pts, 2) or not np.all(np.isfinite(coords_2d)):
        raise ValueError("Invalid or non-finite bio_state.coords_norm for VTK export")
    coords_3d = np.column_stack([coords_2d, np.zeros((n_pts,), dtype=np.float64)])

    scalar_fields: List[Tuple[str, np.ndarray]] = [
        ("hypoxia_score", bio_state.module_scores["hypoxia_score"]),
        ("prolif_score", bio_state.module_scores["prolif_score"]),
        ("necrosis_score", bio_state.module_scores["necrosis_score"]),
        ("immune_score", bio_state.module_scores["immune_score"]),
        ("stroma_score", bio_state.module_scores["stroma_score"]),
        ("c_0", bio_state.c_0_cell),
        ("pH_0", bio_state.pH_0_cell),
        ("cell_type_id", bio_state.cell_type_id.astype(np.float64)),
        ("viability_untreated", result.arms["untreated_control"].spot_final_viability),
        ("viability_chemo", result.arms["chemo_monotherapy"].spot_final_viability),
        ("viability_alkalization", result.arms["alkalization_plus_chemo"].spot_final_viability),
        ("viability_stromal_priming", result.arms["stromal_priming_plus_chemo"].spot_final_viability),
    ]

    for name, arr in scalar_fields:
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != (n_pts,) or not np.all(np.isfinite(a)):
            raise ValueError(f"Scalar '{name}' must be finite 1D of length {n_pts}")

    lines: List[str] = [
        "# vtk DataFile Version 3.0",
        f"TAN Spatial Omics Bridge Counterfactual State ({sanitize_text(bio_state.sample_id)})",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n_pts} float",
    ]
    for row in coords_3d:
        lines.append(
            f"{_format_vtk_float(row[0])} {_format_vtk_float(row[1])} {_format_vtk_float(row[2])}"
        )

    lines.append(f"VERTICES {n_pts} {2 * n_pts}")
    for idx in range(n_pts):
        lines.append(f"1 {idx}")

    lines.append(f"POINT_DATA {n_pts}")
    for name, arr in scalar_fields:
        lines.append(f"SCALARS {name} float 1")
        lines.append("LOOKUP_TABLE default")
        lines.extend(_format_vtk_float(v) for v in np.asarray(arr, dtype=np.float64))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target


def _build_trajectory_svg(arms: Mapping[str, CounterfactualArmResult]) -> str:
    W, H = 560, 230
    pad_l, pad_r, pad_t, pad_b = 54, 18, 22, 34
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    colors = {
        "untreated_control": "#94a3b8",
        "chemo_monotherapy": "#f59e0b",
        "alkalization_plus_chemo": "#10b981",
        "stromal_priming_plus_chemo": "#38bdf8",
    }

    max_t = max((row["t"] for arm in arms.values() for row in arm.trajectory), default=10.0)
    max_y = max((row["tumor_survival"] for arm in arms.values() for row in arm.trajectory), default=1.2)
    max_y = max(1.15, min(2.5, max_y * 1.08))

    def x_px(t_val: float) -> float:
        return pad_l + (t_val / max(max_t, 1e-9)) * pw

    def y_px(y_val: float) -> float:
        return pad_t + ph - (y_val / max(max_y, 1e-9)) * ph

    elems: List[str] = [
        f'<svg viewBox="0 0 {W} {H}" class="chart-svg" xmlns="http://www.w3.org/2000/svg">',
    ]
    for g in range(5):
        yv = max_y * (g / 4.0)
        yy = y_px(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        elems.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{yv:.2f}</text>'
        )

    elems.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>')
    elems.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>')
    elems.append(f'<text x="{pad_l}" y="{H - 10}" fill="#94a3b8" font-size="10">t = 0</text>')
    elems.append(f'<text x="{W - pad_r}" y="{H - 10}" fill="#94a3b8" font-size="10" text-anchor="end">t = {max_t:.1f}</text>')

    lx = pad_l + 6
    for arm_name in ARM_NAMES:
        arm = arms[arm_name]
        pts = " ".join(
            f"{'M' if idx == 0 else 'L'}{x_px(r['t']):.1f},{y_px(r['tumor_survival']):.1f}"
            for idx, r in enumerate(arm.trajectory)
        )
        col = colors.get(arm_name, "#e2e8f0")
        elems.append(f'<path d="{pts}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        short_lbl = ARM_DISPLAY_NAMES.get(arm_name, arm_name)
        elems.append(f'<rect x="{lx}" y="6" width="10" height="4" fill="{col}"/>')
        elems.append(f'<text x="{lx + 14}" y="11" fill="#cbd5e1" font-size="9.5">{html_lib.escape(short_lbl)}</text>')
        lx += len(short_lbl) * 5.6 + 24

    elems.append("</svg>")
    return "".join(elems)


def _build_bar_svg(arms: Mapping[str, CounterfactualArmResult]) -> str:
    W, H = 560, 230
    pad_l, pad_r, pad_t, pad_b = 54, 18, 20, 44
    pw = W - pad_l - pad_r
    ph = H - pad_t - pad_b

    colors = {
        "untreated_control": "#94a3b8",
        "chemo_monotherapy": "#f59e0b",
        "alkalization_plus_chemo": "#10b981",
        "stromal_priming_plus_chemo": "#38bdf8",
    }

    max_y = max((arm.tumor_survival for arm in arms.values()), default=1.2)
    max_y = max(1.15, min(2.5, max_y * 1.12))

    elems: List[str] = [
        f'<svg viewBox="0 0 {W} {H}" class="chart-svg" xmlns="http://www.w3.org/2000/svg">',
    ]
    for g in range(5):
        yv = max_y * (g / 4.0)
        yy = pad_t + ph - (yv / max_y) * ph
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{W - pad_r}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        elems.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{yv:.2f}</text>'
        )

    elems.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>')
    elems.append(f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#475569" stroke-width="1"/>')

    n_arms = len(ARM_NAMES)
    slot_w = pw / float(n_arms)
    bar_w = min(68.0, slot_w * 0.56)

    for idx, arm_name in enumerate(ARM_NAMES):
        arm = arms[arm_name]
        bh = (arm.tumor_survival / max_y) * ph
        bx = pad_l + idx * slot_w + 0.5 * (slot_w - bar_w)
        by = pad_t + ph - bh
        col = colors.get(arm_name, "#e2e8f0")
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
        elems.append(
            f'<text x="{bx + 0.5 * bar_w:.1f}" y="{max(12.0, by - 5.0):.1f}" fill="#e2e8f0" font-size="10" text-anchor="middle">{arm.tumor_survival:.3f}</text>'
        )
        lbl = ARM_DISPLAY_NAMES.get(arm_name, arm_name).replace(" + ", "+")
        elems.append(
            f'<text x="{bx + 0.5 * bar_w:.1f}" y="{H - 18}" fill="#cbd5e1" font-size="9.5" text-anchor="middle">{html_lib.escape(lbl)}</text>'
        )

    elems.append("</svg>")
    return "".join(elems)


def _build_spatial_svg(bio_state: BiophysicalState) -> str:
    W, H = 360, 360
    pad = 22
    span = W - 2 * pad
    type_colors = ("#f97316", "#22d3ee", "#a855f7", "#94a3b8")
    type_names = ("Tumor", "CD8+ T-cell", "Macrophage", "CAF/Stroma")

    pts = bio_state.coords_norm
    ct = bio_state.cell_type_id
    n = bio_state.n_obs
    if n > 1200:
        keep = np.unique(np.linspace(0, n - 1, 1200, dtype=int))
    else:
        keep = np.arange(n, dtype=int)

    elems: List[str] = [
        f'<svg viewBox="0 0 {W} {H}" class="spatial-svg" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="{pad}" y="{pad}" width="{span}" height="{span}" fill="#060b16" stroke="#334155" rx="6"/>',
    ]
    r_core_px = bio_state.R_core * 0.5 * span
    elems.append(
        f'<circle cx="{W / 2:.1f}" cy="{H / 2:.1f}" r="{r_core_px:.1f}" fill="none" stroke="#38bdf8" stroke-dasharray="4,3" stroke-width="1.2" opacity="0.65"/>'
    )
    radius = 3.2 if len(keep) < 600 else 2.2
    for idx in keep:
        px = pad + ((float(pts[idx, 0]) + 1.0) * 0.5) * span
        py = pad + (1.0 - (float(pts[idx, 1]) + 1.0) * 0.5) * span
        col = type_colors[int(ct[idx]) % len(type_colors)]
        elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{col}" opacity="0.88"/>')

    lx = pad + 6
    for k, nm in enumerate(type_names):
        elems.append(f'<circle cx="{lx}" cy="{H - 10}" r="4" fill="{type_colors[k]}"/>')
        elems.append(f'<text x="{lx + 7}" y="{H - 7}" fill="#cbd5e1" font-size="9">{nm}</text>')
        lx += len(nm) * 5.6 + 22
    elems.append("</svg>")
    return "".join(elems)


def export_html_report(
    out_path: Union[str, Path],
    bio_state: BiophysicalState,
    result: CounterfactualResult,
) -> Path:
    """Export a zero-CDN, self-contained HTML counterfactual report with inline CSS & SVG."""
    if not isinstance(bio_state, BiophysicalState):
        raise TypeError(f"Expected BiophysicalState, got {type(bio_state).__name__}")
    if not isinstance(result, CounterfactualResult):
        raise TypeError(f"Expected CounterfactualResult, got {type(result).__name__}")

    sample_esc = html_lib.escape(sanitize_text(result.sample_id))
    platform_esc = html_lib.escape(sanitize_text(result.platform))
    rec_esc = html_lib.escape(ARM_DISPLAY_NAMES.get(result.recommended_intervention, result.recommended_intervention))

    lock_ok = (
        result.max_R_cons == 0.0
        and result.nan_count == 0
        and result.min_c >= 0.0
        and result.min_pH >= PH_FLOOR
    )
    badge_cls = "badge-pass" if lock_ok else "badge-fail"
    badge_txt = "PHYSICS-LOCK PASS (R_cons=0.0)" if lock_ok else "PHYSICS-LOCK VIOLATION"

    traj_svg = _build_trajectory_svg(result.arms)
    bar_svg = _build_bar_svg(result.arms)
    spatial_svg = _build_spatial_svg(bio_state)

    rows_html: List[str] = []
    for rank, arm_name in enumerate(result.ranked_interventions, start=1):
        arm = result.arms[arm_name]
        disp = html_lib.escape(ARM_DISPLAY_NAMES.get(arm_name, arm_name))
        rows_html.append(
            "<tr>"
            f"<td>#{rank}</td>"
            f"<td><strong>{disp}</strong></td>"
            f"<td>{arm.tumor_survival:.4f}</td>"
            f"<td>{arm.tumor_reduction_pct:+.2f}%</td>"
            f"<td>{arm.core_tcell_infiltration:.4f}</td>"
            f"<td>{arm.mean_pH:.3f} (min {arm.min_pH:.3f})</td>"
            f"<td>{arm.mean_p_int_tumor:.4f}</td>"
            f"<td>{arm.max_R_cons:.2e}</td>"
            "</tr>"
        )

    corr_rows_html: List[str] = []
    rec_corrs = result.spatial_correlations.get(result.recommended_intervention, {})
    for sig_key, vals in rec_corrs.items():
        pr = vals["pearson"]
        sr = vals["spearman"]
        corr_rows_html.append(
            "<tr>"
            f"<td>{html_lib.escape(sig_key)}</td>"
            f"<td>{pr['r']:+.4f} (p={pr['p']:.2e})</td>"
            f"<td>{sr['r']:+.4f} (p={sr['p']:.2e})</td>"
            "</tr>"
        )

    cp = result.calibrated_params
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TAN Spatial Omics Bridge — {sample_esc}</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #0f172a;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --ok: #10b981;
    --ok-bg: rgba(16, 185, 129, 0.14);
    --bad: #f43f5e;
    --bad-bg: rgba(244, 63, 94, 0.14);
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1220px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
  }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 14px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.38rem; }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; }}
  .meta {{ color: var(--muted); font-size: 0.85rem; display: flex; flex-wrap: wrap; gap: 12px; }}
  .badge {{ padding: 7px 14px; border-radius: 8px; font-weight: 700; font-size: 0.84rem; }}
  .badge-pass {{ background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(16,185,129,0.45); }}
  .badge-fail {{ background: var(--bad-bg); color: var(--bad); border: 1px solid rgba(244,63,94,0.45); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .kpi {{ background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi-lbl {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.18rem; font-weight: 700; margin-top: 4px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .grid-main {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }}
  @media (max-width: 960px) {{ .grid-2, .grid-main {{ grid-template-columns: 1fr; }} }}
  .chart-svg, .spatial-svg {{ width: 100%; height: auto; display: block; background: var(--panel-alt); border-radius: 8px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
</style>
</head>
<body>
<div class="container">
  <section class="card header">
    <div>
      <h1>Spatial Omics Counterfactual Report — {sample_esc}</h1>
      <div class="meta">
        <span>Platform: <strong>{platform_esc}</strong></span>
        <span>Observations: <strong>{result.n_obs}</strong></span>
        <span>Steps: <strong>{result.n_steps} (dt={result.dt:.2f})</strong></span>
        <span>Models: <strong>M3TANCell ({result.m3_params}p) + FiLMTANCell ({result.film_params}p)</strong></span>
      </div>
    </div>
    <div class="badge {badge_cls}">{badge_txt} | nan_count={result.nan_count}</div>
  </section>

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-lbl">Recommended Intervention</div><div class="kpi-val">{rec_esc}</div></div>
    <div class="kpi"><div class="kpi-lbl">Acidosis Severity / Flux</div><div class="kpi-val">{cp.acidosis_severity:.3f} / {cp.acid_flux_scale:.2f}x</div></div>
    <div class="kpi"><div class="kpi-lbl">CAF Barrier Base</div><div class="kpi-val">{cp.caf_barrier_base:.2f} (CAF {cp.caf_frac*100:.1f}%)</div></div>
    <div class="kpi"><div class="kpi-lbl">Field Bounds</div><div class="kpi-val">c=[{result.min_c:.3f}, {result.max_c:.3f}] pH=[{result.min_pH:.2f}, {result.max_pH:.2f}]</div></div>
  </section>

  <section class="card">
    <h2>4-Arm Counterfactual Tumor Survival Response</h2>
    <div class="grid-2">
      <div>{traj_svg}</div>
      <div>{bar_svg}</div>
    </div>
  </section>

  <section class="grid-main">
    <div class="card">
      <h2>Ranked Counterfactual Interventions</h2>
      <table>
        <thead>
          <tr><th>Rank</th><th>Arm</th><th>Survival</th><th>Reduction</th><th>Core CD8+</th><th>Mean pH</th><th>Tumor p_int</th><th>R_cons</th></tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
      <h2 style="margin-top:16px;">Baseline Signature vs. Final Viability ({rec_esc})</h2>
      <table>
        <thead><tr><th>Gene Module</th><th>Pearson r (p)</th><th>Spearman rho (p)</th></tr></thead>
        <tbody>{''.join(corr_rows_html)}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>Patient Spatial Microenvironment</h2>
      {spatial_svg}
    </div>
  </section>
</div>
</body>
</html>
"""

    sanitized_html = sanitize_text(html_doc)
    if _HTTP_URL_RE.search(sanitized_html):
        raise AssertionError("HTML report contains external URL after sanitization")
    if _ABS_WIN_PATH_RE.search(sanitized_html):
        raise AssertionError("HTML report contains Windows absolute path after sanitization")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(sanitized_html, encoding="utf-8", newline="\n")
    return target


__all__ = [
    "ARM_DISPLAY_NAMES",
    "ARM_NAMES",
    "CalibratedSliceParams",
    "CounterfactualArmResult",
    "CounterfactualResult",
    "SpatialCounterfactualEngine",
    "audit_step_conservation",
    "calibrate_biophysical_params",
    "compare_arms_across_seeds",
    "export_html_report",
    "export_vtk_polydata",
    "safe_correlation",
]
