"""Physics-Locked Coupled Multi-Organ Digital Twin Engine & Unconstrained Surrogate Audit.

Implements Milestone 1 of `research_virtual_clinical_trial/`:
  1. Active < 3 KB physics-locked TAN micro-model kernels:
     - Metabolic-PK TAN (`MetabolicPKTANCell`, 699 FP32 params = 2,796 B < 3 KB)
     - Cardiac Remodeling TAN (`CardiacTANCell`, 709 FP32 params = 2,836 B < 3 KB)
     Executed directly via Numba @njit kernels inside both `simulate_patient_arm` and
     `prescreen_patient` (never dead code).
  2. Coupled Multi-Organ Patient Digital Twin:
     - 3-Compartment Systemic PBPK with 3x3 M-matrix Patankar-IMEX + Picard (`rel_mass_error < 1e-10`)
     - Radial 8-shell 4-field Patankar-IMEX tumor metabolism + Warburg/Pasteur + Henderson-Hasselbalch
       weak-base ion trapping (`pKa = 8.40, pH_i = 7.20`) + exact exponential `p_int`, explicitly
       enforcing `DEFAULT_TWIN_PH_FLOOR = 6.0` (`pH >= 6.0` unconditionally)
     - TME CAF barrier & Patankar CD8+ T-cell infiltration (`I_Tcell in [0, 1]`) + Patankar tumor turnover
     - Zero-trace-allocation Numba @njit 0D BOCF Rush-Larsen EP safety monitor (`u in [0, 2.0]`,
       `v, w, s in [0, 1]`, `g_Kr in [0.15, 1.20]`, `g_CaL in [0.50, 1.80]`)
     - Toxicity-triggered treatment discontinuation & 24-month PFS follow-up
  3. Exact 7-term `compute_twin_conservation_residual` with `np.isfinite` pre-masking and
     positive denominator guards (`R_cons == 0.0` across all valid trajectories).
  4. `UnconstrainedSurrogatePlanner` baseline contrasting unconstrained ridge-calibrated MLP
     against the physics-locked twin.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numba

if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

from numba import njit
import numpy as np
import torch

from research_phase1b_metabolism.metabolic_pk_model import (
    MetabolicNumpyWeights,
    MetabolicPKTANCell,
    UnconstrainedMetabolicMLP,
    extract_metabolic_numpy_weights,
)
from research_phase3_cardiac_bocf.bocf_ep_solver import (
    DEFAULT_BOCF_PARAMS,
    _bocf_ionic_step_scalar,
    _unpack_bocf_params,
)
from research_phase3_cardiac_bocf.cardiac_tan_model import (
    DEFAULT_U_MAX_CAP,
    G_CAL_MAX,
    G_CAL_MIN,
    G_KR_MAX,
    G_KR_MIN,
    CardiacTANCell,
)

try:
    from .cohort_generator import VirtualPatient
except ImportError:
    from cohort_generator import VirtualPatient


# ---------------------------------------------------------------------------
# Public Constants & Protocol / Outcome Dataclasses (SPEC §4.3)
# ---------------------------------------------------------------------------

ARM_A = "SOC_MTD"
ARM_B = "Unstratified_Combo"
ARM_C = "TAN_DigitalTwin_Precision"
TRIAL_ARMS: Tuple[str, str, str] = (ARM_A, ARM_B, ARM_C)

DEFAULT_TWIN_PH_FLOOR = 6.0
K_RAD = 8
N_CYCLES = 6
CYCLE_DAYS = 14.0
CYCLE_HOURS = 336.0
DT_MACRO_HOURS = 12.0
STEPS_PER_CYCLE = 28
TOTAL_ACTIVE_STEPS = N_CYCLES * STEPS_PER_CYCLE  # 168
DT_PDE_NORM = 0.25
T_ACTIVE_MONTHS = N_CYCLES * CYCLE_DAYS / 30.0  # 2.8 months
T_FOLLOWUP_MONTHS = 24.0
DT_FOLLOWUP_MONTHS = 0.5

ArrayLike = Union[np.ndarray, Sequence[Any], float, int]


@dataclass(frozen=True)
class TreatmentProtocol:
    """Clinical dosing and microenvironment modulation protocol."""

    arm_name: str
    total_dose_mg: float = 180.0
    n_fractions: int = 1
    use_buffer_alkalization: bool = False
    use_stromal_priming: bool = False
    use_fractionated_dosing: bool = False
    target_gamma_buf: float = 1.0
    target_caf_barrier_scale: float = 1.0
    target_chemokine_scale: float = 1.0
    n_cycles: int = N_CYCLES
    cycle_days: float = CYCLE_DAYS
    dt_macro_hours: float = DT_MACRO_HOURS


@dataclass(frozen=True)
class DigitalTwinOutcome:
    """Complete per-patient per-arm outcome, safety, and conservation audit record."""

    patient_id: str
    arm_name: str
    biomarker_stratum: str
    immune_phenotype: str
    acidosis_phenotype: str
    cardiac_risk_phenotype: str
    total_dose_mg: float
    n_fractions: int
    use_buffer_alkalization: bool
    use_stromal_priming: bool
    use_fractionated_dosing: bool
    cycles_completed: int
    discontinued_due_to_tox: bool
    baseline_tumor_burden: float
    final_tumor_burden: float
    nadir_tumor_burden: float
    tumor_reduction_pct: float
    orr: bool
    pfs_months: float
    pfs_event: int
    core_pH_min: float
    core_pH_mean: float
    acidotic_step_fraction: float
    severe_acidosis_ae: bool
    mean_tcell_infiltration: float
    final_tcell_infiltration: float
    peak_plasma_conc_mg_L: float
    mean_intracellular_drug: float
    peak_b_hERG: float
    min_g_Kr_factor: float
    max_g_CaL_factor: float
    max_apd90_ms: float
    ead_detected: bool
    incomplete_repolarization: bool
    grade3_cardiotox: bool
    any_severe_ae: bool
    net_clinical_benefit: bool
    R_cons_max: float
    rel_mass_error_max: float
    nan_count: int
    neg_conc_count: int
    c_min: float
    g_min: float
    p_min: float
    p_int_min: float
    pH_min: float
    v_min: float
    v_max: float
    w_min: float
    w_max: float
    s_min: float
    s_max: float
    u_min: float
    u_max: float
    pbpk_mass_min: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Frozen Weights Extraction & Flat Packing for Fast Numba Compilation
# ---------------------------------------------------------------------------


@dataclass
class CardiacNumpyWeights:
    """Frozen NumPy weights extracted from CardiacTANCell (709 FP32 params)."""

    use_metric_bandpass: bool
    window_size: int
    V_o2_cap: float
    eps: np.ndarray          # [6]
    gamma: np.ndarray        # [2]
    q_w0: np.ndarray         # [11]
    q_b0: float
    q_w1: np.ndarray         # [11]
    q_b1: float
    k_w0: np.ndarray         # [6]
    k_b0: float
    k_w1: np.ndarray         # [6]
    k_b1: float
    v_w0: np.ndarray         # [2, 6]
    v_b0: np.ndarray         # [2]
    v_w1: np.ndarray         # [2, 6]
    v_b1: np.ndarray         # [2]
    W_s: np.ndarray          # [4, 6]
    state_w0: np.ndarray     # [16, 19]
    state_b0: np.ndarray     # [16]
    state_w1: np.ndarray     # [5, 16]
    state_b1: np.ndarray     # [5]
    alpha_z: np.ndarray      # [5]
    lam: np.ndarray          # [5]
    ro_w0: np.ndarray        # [12, 11]
    ro_b0: np.ndarray        # [12]
    ro_w1: np.ndarray        # [4, 12]
    ro_b1: np.ndarray        # [4]
    latent_integrator: str = "exp_euler"


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -50.0, 20.0))))


def extract_cardiac_numpy_weights(
    model: CardiacTANCell,
    dtype: Any = np.float64,
) -> CardiacNumpyWeights:
    np_dtype = np.dtype(dtype)

    def _arr(t: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray(t.detach().cpu().numpy().astype(np_dtype, copy=True))

    eps = _softplus_np(_arr(model.eps_raw))
    gamma = _softplus_np(_arr(model.gamma_raw))
    alpha_z = _softplus_np(_arr(model.alpha_z_raw))
    lam = 0.10 + _softplus_np(_arr(model.lambda_raw))
    if model.lambda_max is not None:
        lam = np.minimum(lam, float(model.lambda_max))

    return CardiacNumpyWeights(
        use_metric_bandpass=bool(model.use_metric_bandpass),
        window_size=int(model.window_size),
        V_o2_cap=float(model.V_o2_cap),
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
        latent_integrator=str(model.latent_integrator),
    )


def _pack_metabolic_flat(w: MetabolicNumpyWeights) -> Tuple[np.ndarray, np.ndarray]:
    parts = [
        w.eps.ravel(), w.gamma.ravel(),
        w.q_w0.ravel(), np.array([w.q_b0], dtype=np.float64),
        w.q_w1.ravel(), np.array([w.q_b1], dtype=np.float64),
        w.k_w0.ravel(), np.array([w.k_b0], dtype=np.float64),
        w.k_w1.ravel(), np.array([w.k_b1], dtype=np.float64),
        w.v_w0.ravel(), w.v_b0.ravel(),
        w.v_w1.ravel(), w.v_b1.ravel(),
        w.W_s.ravel(),
        w.state_w0.ravel(), w.state_b0.ravel(),
        w.state_w1.ravel(), w.state_b1.ravel(),
        w.alpha_z.ravel(), w.lam.ravel(),
        w.ro_w0.ravel(), w.ro_b0.ravel(),
        w.ro_w1.ravel(), w.ro_b1.ravel(),
    ]
    flat = np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)
    caps = np.array(
        [w.V_O2_cap, w.V_Glc_cap, w.r_prol_cap, w.r_death_cap, w.chi_cap, w.k_in_cap, w.k_eff_cap],
        dtype=np.float64,
    )
    assert flat.size == 699, f"Expected 699 metabolic params, got {flat.size}"
    return flat, caps


def _pack_cardiac_flat(w: CardiacNumpyWeights) -> Tuple[np.ndarray, float]:
    parts = [
        w.eps.ravel(), w.gamma.ravel(),
        w.q_w0.ravel(), np.array([w.q_b0], dtype=np.float64),
        w.q_w1.ravel(), np.array([w.q_b1], dtype=np.float64),
        w.k_w0.ravel(), np.array([w.k_b0], dtype=np.float64),
        w.k_w1.ravel(), np.array([w.k_b1], dtype=np.float64),
        w.v_w0.ravel(), w.v_b0.ravel(),
        w.v_w1.ravel(), w.v_b1.ravel(),
        w.W_s.ravel(),
        w.state_w0.ravel(), w.state_b0.ravel(),
        w.state_w1.ravel(), w.state_b1.ravel(),
        w.alpha_z.ravel(), w.lam.ravel(),
        w.ro_w0.ravel(), w.ro_b0.ravel(),
        w.ro_w1.ravel(), w.ro_b1.ravel(),
    ]
    flat = np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)
    assert flat.size == 709, f"Expected 709 cardiac params, got {flat.size}"
    return flat, float(w.V_o2_cap)


# ---------------------------------------------------------------------------
# Compact, Fast-Compiling Numba Kernels (< 3s compile)
# ---------------------------------------------------------------------------


@njit(inline="always")
def _sigmoid_nb(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(cache=False, fastmath=False)
def _tan_step_compact_nb(
    u: np.ndarray,       # [N, 6]
    z: np.ndarray,       # [N, d_z] (in-place updated)
    H: np.ndarray,       # [N, W, 6] (in-place updated)
    n_items: int,
    d_z: int,
    d_out: int,
    W: int,
    dt: float,
    w_flat: np.ndarray,  # 699 or 709
    out_raw: np.ndarray, # [N, d_out]
) -> None:
    """Compact generic TAN step over flat weight vector (zero PyTorch overhead, fast compile).

    Exact stage-by-stage equivalence to MetabolicPKTANCell (d_z=4, d_out=7)
    and CardiacTANCell (d_z=5, d_out=4).
    """
    # Offsets inside w_flat
    off_eps = 0                      # 6
    off_gam = 6                      # 2
    d_zu = d_z + 6                   # 10 (meta) or 11 (cardiac)
    off_qw0 = 8                      # d_zu
    off_qb0 = off_qw0 + d_zu         # 1
    off_qw1 = off_qb0 + 1            # d_zu
    off_qb1 = off_qw1 + d_zu         # 1
    off_kw0 = off_qb1 + 1            # 6
    off_kb0 = off_kw0 + 6            # 1
    off_kw1 = off_kb0 + 1            # 6
    off_kb1 = off_kw1 + 6            # 1
    off_vw0 = off_kb1 + 1            # 12
    off_vb0 = off_vw0 + 12           # 2
    off_vw1 = off_vb0 + 2            # 12
    off_vb1 = off_vw1 + 12           # 2
    off_ws = off_vb1 + 2             # 24
    d_e = 14 + d_z                   # 18 (meta) or 19 (cardiac)
    off_sw0 = off_ws + 24            # 16 * d_e
    off_sb0 = off_sw0 + 16 * d_e     # 16
    off_sw1 = off_sb0 + 16           # d_z * 16
    off_sb1 = off_sw1 + d_z * 16     # d_z
    off_az = off_sb1 + d_z           # d_z
    off_lam = off_az + d_z           # d_z
    off_rw0 = off_lam + d_z          # 12 * d_zu
    off_rb0 = off_rw0 + 12 * d_zu    # 12
    off_rw1 = off_rb0 + 12           # d_out * 12
    off_rb1 = off_rw1 + d_out * 12   # d_out

    inv_w = 1.0 / float(W)
    g0 = w_flat[off_gam]
    g1 = w_flat[off_gam + 1]

    l0 = np.empty(8, dtype=np.float64)
    l1 = np.empty(8, dtype=np.float64)
    S = np.empty(6, dtype=np.float64)
    C = np.empty(4, dtype=np.float64)
    A_surp = np.empty(4, dtype=np.float64)
    phi = np.empty(6, dtype=np.float64)
    e_vec = np.empty(20, dtype=np.float64)
    zu_vec = np.empty(12, dtype=np.float64)

    for i in range(n_items):
        # 1. Shift history window H[i] and compute surprise S
        for c in range(6):
            mean_c = 0.0
            for tau in range(W - 1):
                val = H[i, tau + 1, c]
                H[i, tau, c] = val
                mean_c += val
            uc = u[i, c]
            H[i, W - 1, c] = uc
            mean_c = (mean_c + uc) * inv_w
            s_val = uc - mean_c - w_flat[off_eps + c]
            S[c] = s_val if s_val > 0.0 else 0.0

        # Build zu = [z, u]
        for k in range(d_z):
            zu_vec[k] = z[i, k]
        for c in range(6):
            zu_vec[d_z + c] = u[i, c]

        # 2. P1-A 2-Head metric band-pass temporal attention
        q0 = w_flat[off_qb0]
        q1 = w_flat[off_qb1]
        for k in range(d_zu):
            q0 += w_flat[off_qw0 + k] * zu_vec[k]
            q1 += w_flat[off_qw1 + k] * zu_vec[k]

        max0 = -1e300
        max1 = -1e300
        for tau in range(W):
            k0 = w_flat[off_kb0]
            k1 = w_flat[off_kb1]
            for c in range(6):
                hc = H[i, tau, c]
                k0 += w_flat[off_kw0 + c] * hc
                k1 += w_flat[off_kw1 + c] * hc
            v0 = -g0 * (q0 - k0) * (q0 - k0)
            v1 = -g1 * (q1 - k1) * (q1 - k1)
            l0[tau] = v0
            l1[tau] = v1
            if v0 > max0:
                max0 = v0
            if v1 > max1:
                max1 = v1

        se0 = 0.0
        se1 = 0.0
        for tau in range(W):
            e0 = math.exp(l0[tau] - max0)
            e1 = math.exp(l1[tau] - max1)
            l0[tau] = e0
            l1[tau] = e1
            se0 += e0
            se1 += e1

        for c in range(4):
            C[c] = 0.0
        inv_se0 = 1.0 / se0
        inv_se1 = 1.0 / se1
        for tau in range(W):
            a0 = l0[tau] * inv_se0
            a1 = l1[tau] * inv_se1
            for r in range(2):
                acc0 = w_flat[off_vb0 + r]
                acc1 = w_flat[off_vb1 + r]
                for c in range(6):
                    hc = H[i, tau, c]
                    acc0 += w_flat[off_vw0 + r * 6 + c] * hc
                    acc1 += w_flat[off_vw1 + r * 6 + c] * hc
                C[r] += a0 * acc0
                C[2 + r] += a1 * acc1

        # 3. Bias-free surprise modulation
        for r in range(4):
            acc = 0.0
            for c in range(6):
                acc += w_flat[off_ws + r * 6 + c] * S[c]
            A_surp[r] = math.tanh(acc) * C[r]

        # 4. Dissipative latent ODE (exp_euler)
        for c in range(6):
            e_vec[c] = u[i, c]
        for c in range(4):
            e_vec[6 + c] = C[c]
            e_vec[10 + c] = A_surp[c]
        for k in range(d_z):
            e_vec[14 + k] = z[i, k]

        for k in range(d_z):
            phi[k] = w_flat[off_sb1 + k]
        for h in range(16):
            acc = w_flat[off_sb0 + h]
            row_off = off_sw0 + h * d_e
            for c in range(d_e):
                acc += w_flat[row_off + c] * e_vec[c]
            act = math.tanh(acc)
            for k in range(d_z):
                phi[k] += w_flat[off_sw1 + k * 16 + h] * act

        for k in range(d_z):
            lam_k = w_flat[off_lam + k]
            az_k = w_flat[off_az + k]
            x_lam = lam_k * dt
            decay = math.exp(-x_lam)
            scale = (
                -math.expm1(-x_lam) / (lam_k if lam_k > 1e-12 else 1e-12)
                if x_lam > 1e-6
                else dt * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0)
            )
            zn = decay * z[i, k] + scale * (az_k * math.tanh(phi[k]))
            z[i, k] = zn
            zu_vec[k] = zn

        # 5. Physics-locked readout logits
        for k in range(d_out):
            out_raw[i, k] = w_flat[off_rb1 + k]
        for h in range(12):
            acc = w_flat[off_rb0 + h]
            row_off = off_rw0 + h * d_zu
            for c in range(d_zu):
                acc += w_flat[row_off + c] * zu_vec[c]
            act = math.tanh(acc)
            for k in range(d_out):
                out_raw[i, k] += w_flat[off_rw1 + k * 12 + h] * act


@njit(cache=False, fastmath=False)
def _eval_bocf_0d_peak_njit(
    g_kr: float,
    g_cal: float,
    dt_ep: float,
    bcl_ms: float,
    n_beats: int,
    stim_amp: float,
    stim_dur_ms: float,
    ptup: Tuple[float, ...],
) -> Tuple[float, float, float, float, float, float, float, float, float, float, int, int, int]:
    """Zero-allocation Numba 0D BOCF burst returning bounds + APD90 + EAD biomarkers."""
    steps_per_beat = max(1, int(round(bcl_ms / dt_ep)))
    total_steps = n_beats * steps_per_beat
    stim_steps = max(1, int(round(stim_dur_ms / dt_ep)))
    last_start = (n_beats - 1) * steps_per_beat

    u, v, w, s = 0.0, 1.0, 1.0, 0.0
    u_min, u_max = u, u
    v_min, v_max = v, v
    w_min, w_max = w, w
    s_min, s_max = s, s

    u_rest = 0.0
    u_peak_last = -1e300
    idx_peak_last = 0
    t_up = -1.0
    t_down = -1.0
    has_crossed_up = False
    has_crossed_down = False
    u_prev_last = 0.0

    notch_skip_steps = int(round(50.0 / dt_ep))
    min_dudt = 0.0005
    min_ead_amp = 0.04
    repol_started = False
    u_min_run = 1e300
    ead_amplitude = 0.0
    ead_max_dudt = 0.0

    for step in range(total_steps):
        if step == last_start:
            u_rest = u
            u_peak_last = u
            idx_peak_last = 0
            u_prev_last = u

        beat_step = step % steps_per_beat
        i_stim = stim_amp if beat_step < stim_steps else 0.0
        u_next, v_next, w_next, s_next = _bocf_ionic_step_scalar(
            u, v, w, s, g_kr, g_cal, i_stim, 0.0, dt_ep, ptup
        )

        if u_next < u_min:
            u_min = u_next
        if u_next > u_max:
            u_max = u_next
        if v_next < v_min:
            v_min = v_next
        if v_next > v_max:
            v_max = v_next
        if w_next < w_min:
            w_min = w_next
        if w_next > w_max:
            w_max = w_next
        if s_next < s_min:
            s_min = s_next
        if s_next > s_max:
            s_max = s_next

        if step >= last_start:
            local_step = step - last_start + 1
            if u_next > u_peak_last:
                u_peak_last = u_next
                idx_peak_last = local_step

            u90_est = u_rest + 0.10 * max(0.0, u_peak_last - u_rest)
            if not has_crossed_up and u_next > max(0.15, u90_est):
                denom = u_next - u_prev_last
                frac = (u90_est - u_prev_last) / denom if abs(denom) > 1e-15 else 0.0
                if frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                t_up = (float(local_step - 1) + frac) * dt_ep
                has_crossed_up = True

            if has_crossed_up and local_step > stim_steps + 10:
                if u_prev_last > u90_est and u_next <= u90_est:
                    denom = u_prev_last - u_next
                    frac = (u_prev_last - u90_est) / denom if abs(denom) > 1e-15 else 0.0
                    if frac < 0.0:
                        frac = 0.0
                    elif frac > 1.0:
                        frac = 1.0
                    t_down = (float(local_step - 1) + frac) * dt_ep
                    has_crossed_down = True

            dudt = (u_next - u_prev_last) / dt_ep
            if local_step >= idx_peak_last + notch_skip_steps:
                if not repol_started:
                    if dudt < -min_dudt:
                        repol_started = True
                        u_min_run = u_next
                else:
                    if u_next < u_min_run:
                        u_min_run = u_next
                    rebound = u_next - u_min_run
                    if rebound > ead_amplitude:
                        ead_amplitude = rebound
                    if dudt > ead_max_dudt:
                        ead_max_dudt = dudt

            u_prev_last = u_next

        u, v, w, s = u_next, v_next, w_next, s_next

    u90_final = u_rest + 0.10 * max(0.0, u_peak_last - u_rest)
    if u_rest >= 0.25 or (u_peak_last - u_rest) < 0.50 or not has_crossed_up:
        apd90_ms = 0.0
        repolarized_int = 0
        incomplete_repol_int = 1
    else:
        repolarized = u <= u90_final
        repolarized_int = 1 if repolarized else 0
        incomplete_repol_int = 0 if repolarized else 1
        if has_crossed_down and u <= u90_final:
            apd90_ms = max(0.0, t_down - t_up)
        else:
            apd90_ms = max(0.0, float(steps_per_beat) * dt_ep - t_up)

    ead_detected_int = 1 if (ead_amplitude >= min_ead_amp and ead_max_dudt >= min_dudt) else 0
    return (
        u_min, u_max, v_min, v_max, w_min, w_max, s_min, s_max,
        apd90_ms, ead_amplitude, repolarized_int, incomplete_repol_int, ead_detected_int,
    )


@njit(inline="always")
def _solve_3x3_linear(M: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    a00, a01, a02 = M[0, 0], M[0, 1], M[0, 2]
    a10, a11, a12 = M[1, 0], M[1, 1], M[1, 2]
    a20, a21, a22 = M[2, 0], M[2, 1], M[2, 2]
    b0, b1, b2 = b[0], b[1], b[2]

    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    inv_det = 1.0 / det
    x0 = (b0 * (a11 * a22 - a12 * a21) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a21 - a11 * b2)) * inv_det
    x1 = (a00 * (b1 * a22 - a12 * b2) - b0 * (a10 * a22 - a12 * a20) + a02 * (a10 * b2 - b1 * a20)) * inv_det
    x2 = (a00 * (a11 * b2 - b1 * a21) - a01 * (a10 * b2 - b1 * a20) + b0 * (a10 * a21 - a11 * a20)) * inv_det
    return x0, x1, x2


@njit(cache=False, fastmath=False)
def _pbpk_macro_step_nb(
    a_gut: float,
    a_P: np.ndarray,
    a_M: np.ndarray,
    m_in_cum: float,
    c_P_ren: float,
    c_M_ren: float,
    m_met_gen: float,
    dose_iv: float,
    clf: float,
    M_mat: np.ndarray,
    rhs: np.ndarray,
) -> Tuple[float, float, float, float, float, float, float, float]:
    V_pl, V_li, V_pe = 3.0, 1.5, 12.0
    Q_li, Q_pe = 1.8, 2.4
    Kp_li, Kp_pe = 2.0, 1.2
    CL_ren = 0.25 * clf
    V_max_cyp = 18.0 * clf
    K_m_cyp = 8.0
    CL_met = 0.35 * clf
    k_a = 1.2
    dt_pk = 1.0
    n_sub = 12

    r_pl_li = Q_li / V_pl
    r_pl_pe = Q_pe / V_pl
    r_pl_cl = CL_ren / V_pl
    r_li_pl = Q_li / (Kp_li * V_li)
    r_pe_pl = Q_pe / (Kp_pe * V_pe)
    r_met_cl = CL_met / V_pl

    p_plasma_peak = 0.0
    p_periph_sum = 0.0

    for sub in range(n_sub):
        d_iv_sub = dose_iv if sub == 0 else 0.0
        a_gut_next = a_gut / (1.0 + dt_pk * k_a)
        flux_gut = dt_pk * k_a * a_gut_next
        m_in_cum += d_iv_sub

        rhs[0] = a_P[0] + d_iv_sub
        rhs[1] = a_P[1] + flux_gut
        rhs[2] = a_P[2]

        p_li_est = max(0.0, a_P[1] / V_li)
        k_cyp = V_max_cyp / (V_li * (K_m_cyp + p_li_est))
        x0, x1, x2 = a_P[0], a_P[1], a_P[2]

        for pic in range(3):
            if pic > 0:
                p_li_est = max(0.0, x1 / V_li)
                k_cyp = V_max_cyp / (V_li * (K_m_cyp + p_li_est))
            M_mat[0, 0] = 1.0 + dt_pk * (r_pl_li + r_pl_pe + r_pl_cl)
            M_mat[0, 1] = -dt_pk * r_li_pl
            M_mat[0, 2] = -dt_pk * r_pe_pl
            M_mat[1, 0] = -dt_pk * r_pl_li
            M_mat[1, 1] = 1.0 + dt_pk * (r_li_pl + k_cyp)
            M_mat[1, 2] = 0.0
            M_mat[2, 0] = -dt_pk * r_pl_pe
            M_mat[2, 1] = 0.0
            M_mat[2, 2] = 1.0 + dt_pk * r_pe_pl
            x0, x1, x2 = _solve_3x3_linear(M_mat, rhs)

        dC_P = dt_pk * r_pl_cl * x0
        dM_met = dt_pk * k_cyp * x1
        a_P[0], a_P[1], a_P[2] = x0, x1, x2
        c_P_ren += dC_P
        m_met_gen += dM_met

        rhs[0] = a_M[0]
        rhs[1] = a_M[1] + dM_met
        rhs[2] = a_M[2]
        M_mat[0, 0] = 1.0 + dt_pk * (r_pl_li + r_pl_pe + r_met_cl)
        M_mat[0, 1] = -dt_pk * r_li_pl
        M_mat[0, 2] = -dt_pk * r_pe_pl
        M_mat[1, 0] = -dt_pk * r_pl_li
        M_mat[1, 1] = 1.0 + dt_pk * r_li_pl
        M_mat[1, 2] = 0.0
        M_mat[2, 0] = -dt_pk * r_pl_pe
        M_mat[2, 1] = 0.0
        M_mat[2, 2] = 1.0 + dt_pk * r_pe_pl
        m0, m1, m2 = _solve_3x3_linear(M_mat, rhs)
        dC_M = dt_pk * r_met_cl * m0
        a_M[0], a_M[1], a_M[2] = m0, m1, m2
        c_M_ren += dC_M
        a_gut = a_gut_next

        p_pl_conc = x0 / V_pl
        p_pe_conc = x2 / V_pe
        if p_pl_conc > p_plasma_peak:
            p_plasma_peak = p_pl_conc
        p_periph_sum += p_pe_conc

    total_mass = a_gut + a_P[0] + a_P[1] + a_P[2] + c_P_ren + a_M[0] + a_M[1] + a_M[2] + c_M_ren
    abs_err = abs(m_in_cum - total_mass)
    rel_err = abs_err / m_in_cum if m_in_cum > 1e-12 else abs_err
    return a_gut, m_in_cum, c_P_ren, c_M_ren, m_met_gen, p_plasma_peak, p_periph_sum / 12.0, rel_err


@njit(inline="always")
def _thomas_tridiag_m_matrix(
    sub_diag: np.ndarray,
    diag: np.ndarray,
    sup_diag: np.ndarray,
    rhs: np.ndarray,
    out: np.ndarray,
    K: int,
    c_prime: np.ndarray,
    d_prime: np.ndarray,
) -> None:
    inv0 = 1.0 / diag[0]
    c_prime[0] = sup_diag[0] * inv0
    d_prime[0] = rhs[0] * inv0
    for k in range(1, K):
        denom = diag[k] - sub_diag[k] * c_prime[k - 1]
        inv_d = 1.0 / denom
        c_prime[k] = sup_diag[k] * inv_d if k < K - 1 else 0.0
        d_prime[k] = (rhs[k] - sub_diag[k] * d_prime[k - 1]) * inv_d
    out[K - 1] = d_prime[K - 1]
    for k in range(K - 2, -1, -1):
        out[k] = d_prime[k] - c_prime[k] * out[k + 1]


@njit(cache=False, fastmath=False)
def _solve_radial_4field_and_pint_nb(
    c_rad: np.ndarray,
    g_rad: np.ndarray,
    h_rad: np.ndarray,
    p_rad: np.ndarray,
    p_int_rad: np.ndarray,
    pH_e_rad: np.ndarray,
    V_O2: np.ndarray,
    V_Glc: np.ndarray,
    k_in: np.ndarray,
    k_eff: np.ndarray,
    w_tum: float,
    rho_tum: float,
    glycolytic_flux_scale: float,
    gamma_buf: float,
    p_ext: float,
    dt_macro: float,
    K: int,
    scratch: np.ndarray,  # [11, 16]
) -> Tuple[float, float]:
    sub_d = scratch[0]
    sup_d = scratch[1]
    diag = scratch[2]
    rhs = scratch[3]
    sol = scratch[4]
    c_prime = scratch[5]
    d_prime = scratch[6]
    kap_c = scratch[7]
    kap_g = scratch[8]
    s_acid = scratch[9]
    kap_p = scratch[10]

    M_pde = 4
    dt_sub = dt_macro / float(M_pde)
    c_ext, g_ext, h_ext = 1.0, 1.0, 0.0
    diff_c, diff_g, diff_h, diff_p = 0.42, 0.30, 0.34, 0.38
    gamma_edge = 2.8 * math.exp(-0.35 * rho_tum)
    gamma_h_edge = gamma_buf * (gamma_edge + 0.14)
    gamma_h_clear = gamma_buf * 0.12
    lambda_p = 0.05

    pH_bath, beta_pH, h_scale, pH_floor = 7.40, 1.0, 0.10, 6.0
    pH_i, pKa = 7.20, 8.40
    K_m_c, K_m_g = 0.15, 0.15
    psi_base, K_Past = 0.25, 0.20
    alpha_pk, k_met = 0.004, 0.08

    meta_w = max(0.40, 0.50 + 0.50 * w_tum)
    for k in range(K):
        ck = max(0.0, c_rad[k])
        gk = max(0.0, g_rad[k])
        hk = max(0.0, h_rad[k])
        ph_k = pH_bath - beta_pH * math.log10(1.0 + hk / h_scale)
        if ph_k < pH_floor:
            ph_k = pH_floor
        elif ph_k > pH_bath:
            ph_k = pH_bath
        phi_t = (1.0 + math.pow(10.0, pKa - pH_i)) / (1.0 + math.pow(10.0, pKa - ph_k))
        core_amp = 1.0 + 0.60 * float(K - 1 - k) / float(K - 1)
        kap_c[k] = meta_w * (V_O2[k] * 145.0 * (0.75 + 0.35 * glycolytic_flux_scale) / (K_m_c + ck))
        kap_g[k] = meta_w * (V_Glc[k] * 110.0 * glycolytic_flux_scale / (K_m_g + gk))
        psi_w = psi_base + (1.0 - psi_base) * (K_Past / (K_Past + ck))
        j_acid = 2.0 * psi_w * (V_Glc[k] * 48.0) * math.pow(glycolytic_flux_scale, 1.45) * core_amp * (gk / (K_m_g + gk))
        s_acid[k] = meta_w * j_acid
        kap_p[k] = meta_w * alpha_pk * phi_t * max(0.0, k_in[k])

    for _sub in range(M_pde):
        for k in range(K):
            al = diff_c if k > 0 else 0.0
            ar = diff_c if k < K - 1 else 0.0
            gb = gamma_edge if k == K - 1 else 0.14 * gamma_edge
            sub_d[k], sup_d[k] = -dt_sub * al, -dt_sub * ar
            diag[k] = 1.0 + dt_sub * (al + ar + gb + kap_c[k])
            rhs[k] = c_rad[k] + dt_sub * (gb * c_ext)
        _thomas_tridiag_m_matrix(sub_d, diag, sup_d, rhs, sol, K, c_prime, d_prime)
        for k in range(K):
            c_rad[k] = min(c_ext, max(0.0, sol[k]))

        for k in range(K):
            al = diff_g if k > 0 else 0.0
            ar = diff_g if k < K - 1 else 0.0
            gb = gamma_edge if k == K - 1 else 0.14 * gamma_edge
            sub_d[k], sup_d[k] = -dt_sub * al, -dt_sub * ar
            diag[k] = 1.0 + dt_sub * (al + ar + gb + kap_g[k])
            rhs[k] = g_rad[k] + dt_sub * (gb * g_ext)
        _thomas_tridiag_m_matrix(sub_d, diag, sup_d, rhs, sol, K, c_prime, d_prime)
        for k in range(K):
            g_rad[k] = min(g_ext, max(0.0, sol[k]))

        for k in range(K):
            al = diff_h if k > 0 else 0.0
            ar = diff_h if k < K - 1 else 0.0
            gh = gamma_h_edge if k == K - 1 else gamma_h_clear
            sub_d[k], sup_d[k] = -dt_sub * al, -dt_sub * ar
            diag[k] = 1.0 + dt_sub * (al + ar + gh)
            rhs[k] = h_rad[k] + dt_sub * (gh * h_ext + s_acid[k])
        _thomas_tridiag_m_matrix(sub_d, diag, sup_d, rhs, sol, K, c_prime, d_prime)
        for k in range(K):
            h_rad[k] = max(0.0, sol[k])

        for k in range(K):
            al = diff_p if k > 0 else 0.0
            ar = diff_p if k < K - 1 else 0.0
            gb = gamma_edge if k == K - 1 else 0.25 * gamma_edge
            sub_d[k], sup_d[k] = -dt_sub * al, -dt_sub * ar
            diag[k] = 1.0 + dt_sub * (al + ar + gb + kap_p[k] + lambda_p)
            rhs[k] = p_rad[k] + dt_sub * (gb * p_ext)
        _thomas_tridiag_m_matrix(sub_d, diag, sup_d, rhs, sol, K, c_prime, d_prime)
        for k in range(K):
            p_rad[k] = max(0.0, sol[k])

    p_int_sum = 0.0
    for k in range(K):
        hk = max(0.0, h_rad[k])
        ph_k = pH_bath - beta_pH * math.log10(1.0 + hk / h_scale)
        if ph_k < pH_floor:
            ph_k = pH_floor
        elif ph_k > pH_bath:
            ph_k = pH_bath
        pH_e_rad[k] = ph_k
        phi_t = (1.0 + math.pow(10.0, pKa - pH_i)) / (1.0 + math.pow(10.0, pKa - ph_k))
        r_loss = max(1e-8, k_eff[k] + k_met)
        x_step = r_loss * dt_macro
        phi1_dt = dt_macro * (1.0 - 0.5 * x_step + (x_step * x_step) / 6.0) if x_step <= 1e-6 else -math.expm1(-x_step) / r_loss
        p_next = max(0.0, math.exp(-x_step) * p_int_rad[k] + phi1_dt * phi_t * max(0.0, k_in[k]) * p_rad[k])
        p_int_rad[k] = p_next
        p_int_sum += p_next

    return pH_e_rad[0], p_int_sum / float(K)


@njit(cache=False, fastmath=False)
def _run_batch_trajectories_nb(
    patient_feats: np.ndarray,   # [N, 14]
    proto_feats: np.ndarray,     # [N, 8]
    m_flat: np.ndarray,          # [699]
    m_caps: np.ndarray,          # [7]
    c_flat: np.ndarray,          # [709]
    c_vo2_cap: float,
    ptup: Tuple[float, ...],
    scalar_out: np.ndarray,      # [N, 43]
    c_rad_all: np.ndarray,       # [N, 8]
    g_rad_all: np.ndarray,       # [N, 8]
    h_rad_all: np.ndarray,       # [N, 8]
    p_rad_all: np.ndarray,       # [N, 8]
    p_int_all: np.ndarray,       # [N, 8]
    pH_e_all: np.ndarray,        # [N, 8]
    rates_all: np.ndarray,       # [N, 6]
    pbpk_m_all: np.ndarray,      # [N, 11]
    pbpk_c_all: np.ndarray,      # [N, 6]
) -> None:
    """Fast-compiling batch multi-organ digital twin simulator."""
    n = patient_feats.shape[0]
    K = 8
    W = 5
    steps_per_cyc = 28
    dt_pde = 0.25
    dt_months_step = (14.0 / 30.0) / 28.0
    B_cap = 2.0

    # Reusable scratch buffers
    u_meta = np.empty((K, 6), dtype=np.float64)
    z_meta = np.empty((K, 4), dtype=np.float64)
    H_meta = np.empty((K, W, 6), dtype=np.float64)
    out_meta = np.empty((K, 7), dtype=np.float64)
    V_O2 = np.empty(K, dtype=np.float64)
    V_Glc = np.empty(K, dtype=np.float64)
    r_prol = np.empty(K, dtype=np.float64)
    r_death = np.empty(K, dtype=np.float64)
    k_in = np.empty(K, dtype=np.float64)
    k_eff = np.empty(K, dtype=np.float64)

    u_card = np.empty((1, 6), dtype=np.float64)
    z_card = np.empty((1, 5), dtype=np.float64)
    H_card = np.empty((1, W, 6), dtype=np.float64)
    out_card = np.empty((1, 4), dtype=np.float64)

    a_P = np.empty(3, dtype=np.float64)
    a_M = np.empty(3, dtype=np.float64)
    M_mat = np.empty((3, 3), dtype=np.float64)
    rhs3 = np.empty(3, dtype=np.float64)
    rad_scratch = np.empty((11, 16), dtype=np.float64)

    for idx in range(n):
        clf = max(0.25, patient_feats[idx, 0])
        base_core_ph = patient_feats[idx, 1]
        glyc_scale = patient_feats[idx, 2]
        stromal_idx = patient_feats[idx, 3]
        caf_str = patient_feats[idx, 4]
        chem_sec = patient_feats[idx, 5]
        base_tcell = patient_feats[idx, 6]
        reserve = patient_feats[idx, 7]
        herg_susc = max(0.12, patient_feats[idx, 8])
        stretch = patient_feats[idx, 9]
        is_norm_card = int(patient_feats[idx, 10])
        is_acid_core = int(patient_feats[idx, 11])
        tum_growth = patient_feats[idx, 12]
        base_burden = patient_feats[idx, 13]

        total_dose_mg = proto_feats[idx, 0]
        n_frac = max(1, int(proto_feats[idx, 1]))
        gamma_buf = proto_feats[idx, 2]
        caf_sc = proto_feats[idx, 3]
        chem_sc = proto_feats[idx, 4]
        n_cycles = int(proto_feats[idx, 5])
        run_fu = int(proto_feats[idx, 6])
        skip_ep = int(proto_feats[idx, 7])

        c_rad = c_rad_all[idx]
        g_rad = g_rad_all[idx]
        h_rad = h_rad_all[idx]
        p_rad = p_rad_all[idx]
        p_int_rad = p_int_all[idx]
        pH_e_rad = pH_e_all[idx]

        c0_core = 0.24 if is_acid_core == 1 else 0.58
        h_core_init = 0.10 * (math.pow(10.0, 7.40 - base_core_ph) - 1.0)
        for k in range(K):
            fk = float(k) / float(K - 1)
            c_rad[k] = c0_core + (0.94 - c0_core) * fk
            g_rad[k] = 0.45 + 0.50 * fk
            h_rad[k] = h_core_init * (1.0 - 0.88 * fk)
            p_rad[k] = 0.0
            p_int_rad[k] = 0.0
            phk = 7.40 - math.log10(1.0 + max(0.0, h_rad[k]) / 0.10)
            pH_e_rad[k] = min(7.40, max(6.0, phk))

        B_tumor = base_burden
        B_tumor_0 = base_burden
        I_Tcell = base_tcell
        w_tum = min(1.0, max(0.0, B_tumor / B_cap))
        rho_tum = 0.55 + 0.55 * stromal_idx

        for k in range(K):
            a_cue = min(1.0, max(0.0, (7.40 - pH_e_rad[k]) / 1.5))
            u_meta[k, 0] = c_rad[k]
            u_meta[k, 1] = g_rad[k]
            u_meta[k, 2] = a_cue
            u_meta[k, 3] = 0.0
            u_meta[k, 4] = 0.0
            u_meta[k, 5] = rho_tum
            for c in range(4):
                z_meta[k, c] = 0.0
            for tw in range(W):
                for c in range(6):
                    H_meta[k, tw, c] = u_meta[k, c]

        apd90_ms = 254.0
        di_ms = 746.0
        ead_load = 0.0
        u_card[0, 0] = 0.85 if is_norm_card == 1 else 0.72
        u_card[0, 1] = 0.0
        u_card[0, 2] = stretch
        u_card[0, 3] = apd90_ms / 300.0
        u_card[0, 4] = di_ms / 500.0
        u_card[0, 5] = 0.0
        for c in range(5):
            z_card[0, c] = 0.0
        for tw in range(W):
            for c in range(6):
                H_card[0, tw, c] = u_card[0, c]

        a_gut = 0.0
        for c in range(3):
            a_P[c] = 0.0
            a_M[c] = 0.0
        m_in_cum = 0.0
        c_P_ren = 0.0
        c_M_ren = 0.0
        m_met_gen = 0.0

        n_eff = n_frac if n_frac <= steps_per_cyc else steps_per_cyc
        dose_span = 24 if n_eff <= 24 else steps_per_cyc
        dose_per_frac = total_dose_mg / float(n_eff)
        core_ph_sum = 0.0
        core_ph_min = 7.40
        acidotic_steps = 0
        tcell_sum = 0.0
        pint_sum = 0.0
        peak_plasma_conc = 0.0
        peak_b_herg = 0.0
        min_g_kr = 1.20
        max_g_cal = 0.50
        max_apd90 = apd90_ms
        ead_any = 0
        incomp_repol_any = 0
        grade3_cardiotox = 0
        discontinued = 0
        cycles_completed = 0

        rel_mass_error_max = 0.0
        c_min = c_rad[0]
        g_min = g_rad[0]
        p_min = 0.0
        p_int_min = 0.0
        pH_min = pH_e_rad[0]
        v_min, v_max = 1.0, 1.0
        w_min, w_max = 1.0, 1.0
        s_min, s_max = 0.0, 0.0
        u_min, u_max = 0.0, 0.0
        pbpk_mass_min = 0.0
        rate_min = 1.0
        max_c_seen = 1.0
        max_g_seen = 1.0
        nadir_tumor = B_tumor
        pfs_months = 24.0
        pfs_event = 0
        total_steps = n_cycles * steps_per_cyc

        B_CAF_eff = caf_str * caf_sc
        rho_CAF = 0.35 + 0.65 * stromal_idx
        barrier_denom = 1.0 + 0.018 * B_CAF_eff * rho_CAF
        chem_eff = chem_sec * chem_sc
        kill_boost = 0.78 + 0.86 * math.tanh(3.2 * max(0.0, 1.0 - caf_sc))

        for cyc in range(n_cycles):
            cycle_peak_plasma = 0.0
            cycle_dosed = 1 if discontinued == 0 else 0
            if cycle_dosed == 1:
                cycles_completed += 1
            next_frac_idx = 0
            next_dose_step = 0

            for step_in_cyc in range(steps_per_cyc):
                global_step = cyc * steps_per_cyc + step_in_cyc
                is_dose_step = 0
                if cycle_dosed == 1 and next_frac_idx < n_eff and step_in_cyc == next_dose_step:
                    is_dose_step = 1
                    next_frac_idx += 1
                    if next_frac_idx < n_eff:
                        next_dose_step = (next_frac_idx * dose_span) // n_eff
                dose_iv = dose_per_frac if is_dose_step == 1 else 0.0

                (
                    a_gut, m_in_cum, c_P_ren, c_M_ren, m_met_gen,
                    step_peak_pl, step_mean_pe, rel_err,
                ) = _pbpk_macro_step_nb(
                    a_gut, a_P, a_M, m_in_cum, c_P_ren, c_M_ren, m_met_gen,
                    dose_iv, clf, M_mat, rhs3,
                )
                if rel_err > rel_mass_error_max:
                    rel_mass_error_max = rel_err
                if step_peak_pl > peak_plasma_conc:
                    peak_plasma_conc = step_peak_pl
                if step_peak_pl > cycle_peak_plasma:
                    cycle_peak_plasma = step_peak_pl

                for idx_m in range(3):
                    if a_P[idx_m] < pbpk_mass_min:
                        pbpk_mass_min = a_P[idx_m]
                    if a_M[idx_m] < pbpk_mass_min:
                        pbpk_mass_min = a_M[idx_m]
                if a_gut < pbpk_mass_min:
                    pbpk_mass_min = a_gut

                p_ext_tumor = step_mean_pe / 2.2
                for k in range(K):
                    a_cue = min(1.0, max(0.0, (7.40 - pH_e_rad[k]) / 1.5))
                    u_meta[k, 0] = c_rad[k]
                    u_meta[k, 1] = g_rad[k]
                    u_meta[k, 2] = a_cue
                    u_meta[k, 3] = p_rad[k]
                    u_meta[k, 4] = p_int_rad[k]
                    u_meta[k, 5] = rho_tum

                _tan_step_compact_nb(u_meta, z_meta, H_meta, K, 4, 7, W, dt_pde, m_flat, out_meta)
                for k in range(K):
                    V_O2[k] = m_caps[0] * _sigmoid_nb(out_meta[k, 0])
                    V_Glc[k] = m_caps[1] * _sigmoid_nb(out_meta[k, 1])
                    r_prol[k] = m_caps[2] * _sigmoid_nb(out_meta[k, 2])
                    r_death[k] = m_caps[3] * _sigmoid_nb(out_meta[k, 3])
                    k_in[k] = m_caps[5] * _sigmoid_nb(out_meta[k, 5])
                    k_eff[k] = m_caps[6] * _sigmoid_nb(out_meta[k, 6])

                core_pH, mean_pint = _solve_radial_4field_and_pint_nb(
                    c_rad, g_rad, h_rad, p_rad, p_int_rad, pH_e_rad,
                    V_O2, V_Glc, k_in, k_eff,
                    w_tum, rho_tum, glyc_scale, gamma_buf, p_ext_tumor, dt_pde, K, rad_scratch,
                )

                core_ph_sum += core_pH
                if core_pH < core_ph_min:
                    core_ph_min = core_pH
                if core_pH < 6.60:
                    acidotic_steps += 1
                pint_sum += mean_pint

                acid_suppress = 1.0 + 0.25 * max(0.0, 6.95 - core_pH)
                icd_boost = 1.0 + 1.15 * min(1.5, mean_pint)
                infil_rate = 0.44 * math.pow(chem_eff, 1.15) * icd_boost / (barrier_denom * acid_suppress)
                exhaust_rate = 0.24 + 0.12 * max(0.0, 6.90 - core_pH)
                I_Tcell = (I_Tcell + dt_months_step * infil_rate) / (1.0 + dt_months_step * (infil_rate + exhaust_rate))
                I_Tcell = min(1.0, max(0.0, I_Tcell))
                tcell_sum += I_Tcell

                mean_r_prol = 0.0
                mean_r_death = 0.0
                for k in range(K):
                    mean_r_prol += r_prol[k]
                    mean_r_death += r_death[k]
                    if c_rad[k] < c_min:
                        c_min = c_rad[k]
                    if c_rad[k] > max_c_seen:
                        max_c_seen = c_rad[k]
                    if g_rad[k] < g_min:
                        g_min = g_rad[k]
                    if g_rad[k] > max_g_seen:
                        max_g_seen = g_rad[k]
                    if p_rad[k] < p_min:
                        p_min = p_rad[k]
                    if p_int_rad[k] < p_int_min:
                        p_int_min = p_int_rad[k]
                    if pH_e_rad[k] < pH_min:
                        pH_min = pH_e_rad[k]
                    rate_min = min(rate_min, V_O2[k], V_Glc[k], r_prol[k], r_death[k], k_in[k], k_eff[k])
                mean_r_prol /= float(K)
                mean_r_death /= float(K)

                dg = max(0.0, tum_growth - 0.08)
                prol_rate = (0.14 + 2.25 * dg + 28.5 * dg * dg) * (0.72 + 0.35 * base_burden) * (0.85 + 1.15 * mean_r_prol)
                drug_kill = 0.38 * (0.35 + 2.2 * mean_r_death) * (mean_pint / (0.048 + mean_pint))
                ph_fitness = 0.72 + 0.28 * min(1.0, max(0.0, (core_pH - 6.40) / 0.60))
                jux_kill = 1.11 * kill_boost * (I_Tcell / (0.22 + I_Tcell)) * (1.0 / (1.0 + 0.05 * barrier_denom)) * ph_fitness
                B_tumor = B_tumor * (1.0 + dt_months_step * prol_rate) / (1.0 + dt_months_step * (0.04 + drug_kill + jux_kill))
                w_tum = min(1.0, max(0.0, B_tumor / B_cap))
                if B_tumor < nadir_tumor:
                    nadir_tumor = B_tumor

                t_curr_m = float(global_step + 1) * dt_months_step
                if pfs_event == 0 and B_tumor > 0.25 and (B_tumor >= 1.25 * nadir_tumor or B_tumor >= 1.20 * B_tumor_0):
                    pfs_event = 1
                    pfs_months = t_curr_m

            if skip_ep == 0 and cycle_dosed == 1:
                ic50_eff = 40.5 * (0.28 + 0.92 * reserve) / herg_susc
                b_herg = (
                    math.pow(cycle_peak_plasma, 1.85)
                    / (math.pow(ic50_eff, 1.85) + math.pow(cycle_peak_plasma, 1.85))
                    if cycle_peak_plasma > 0.0
                    else 0.0
                )
                if b_herg > peak_b_herg:
                    peak_b_herg = b_herg

                u_card[0, 0] = 0.85 if is_norm_card == 1 else 0.72
                u_card[0, 1] = b_herg
                u_card[0, 2] = stretch
                u_card[0, 3] = apd90_ms / 300.0
                u_card[0, 4] = di_ms / 500.0
                u_card[0, 5] = ead_load
                _tan_step_compact_nb(u_card, z_card, H_card, 1, 5, 4, W, dt_pde, c_flat, out_card)

                g_kr = 0.15 + 1.05 * _sigmoid_nb(out_card[0, 1])
                g_cal = 0.50 + 1.30 * _sigmoid_nb(out_card[0, 2])
                if g_kr < min_g_kr:
                    min_g_kr = g_kr
                if g_cal > max_g_cal:
                    max_g_cal = g_cal

                (
                    u_lo, u_hi, v_lo, v_hi, w_lo, w_hi, s_lo, s_hi,
                    apd90_ms, ead_amp, repol_i, inc_repol_i, ead_det_i,
                ) = _eval_bocf_0d_peak_njit(g_kr, g_cal, 0.05, 1000.0, 2, 1.2, 2.0, ptup)

                di_ms = max(0.0, 1000.0 - apd90_ms)
                ead_load = min(2.0, ead_amp * 5.0 + max(0.0, (apd90_ms - 320.0) / 200.0))
                if apd90_ms > max_apd90:
                    max_apd90 = apd90_ms
                if ead_det_i == 1:
                    ead_any = 1
                if inc_repol_i == 1:
                    incomp_repol_any = 1

                u_min, u_max = min(u_min, u_lo), max(u_max, u_hi)
                v_min, v_max = min(v_min, v_lo), max(v_max, v_hi)
                w_min, w_max = min(w_min, w_lo), max(w_max, w_hi)
                s_min, s_max = min(s_min, s_lo), max(s_max, s_hi)

                if ead_det_i == 1 or inc_repol_i == 1 or (apd90_ms >= 480.0 and b_herg >= 0.55):
                    grade3_cardiotox = 1
                    discontinued = 1

        B_tumor_eval = B_tumor
        tumor_reduction_pct = 100.0 * (1.0 - B_tumor_eval / B_tumor_0)
        orr_i = 1 if tumor_reduction_pct >= 50.0 else 0

        if run_fu == 1:
            I_treat_end = I_Tcell
            dt_fu = 0.5
            n_fu_steps = 42
            if orr_i == 1 and discontinued == 0:
                durability_factor = 0.38
            elif orr_i == 1:
                durability_factor = 0.88
            else:
                durability_factor = 1.25

            for fu_idx in range(n_fu_steps):
                t_m = min(24.0, 2.8 + float(fu_idx + 1) * dt_fu)
                infil_res = 0.14 * chem_eff / barrier_denom
                exh_res = 0.18 + 0.12 * max(0.0, 6.95 - core_ph_min)
                I_Tcell = min(1.0, max(0.0, (I_Tcell + dt_fu * infil_res) / (1.0 + dt_fu * (infil_res + exh_res))))
                r_jux_res = 0.36 * ((0.5 * I_Tcell + 0.5 * I_treat_end * math.exp(-0.08 * float(fu_idx))) / (1.0 + 0.08 * barrier_denom))
                prol_fu = tum_growth * durability_factor / (1.0 + 0.08 * B_tumor)
                B_tumor = B_tumor * (1.0 + dt_fu * prol_fu) / (1.0 + dt_fu * (0.04 + r_jux_res))
                if B_tumor < nadir_tumor:
                    nadir_tumor = B_tumor
                if pfs_event == 0 and B_tumor > 0.25 and (B_tumor >= 1.25 * nadir_tumor or B_tumor >= 1.20 * B_tumor_0):
                    pfs_event = 1
                    pfs_months = t_m

        w_tum = min(1.0, max(0.0, B_tumor / B_cap))
        rates_all[idx, 0] = float(np.min(V_O2))
        rates_all[idx, 1] = float(np.min(V_Glc))
        rates_all[idx, 2] = float(np.min(r_prol))
        rates_all[idx, 3] = float(np.min(r_death))
        rates_all[idx, 4] = float(np.min(k_in))
        rates_all[idx, 5] = float(np.min(k_eff))

        pbpk_m_all[idx, 0] = a_gut
        pbpk_m_all[idx, 1] = a_P[0]
        pbpk_m_all[idx, 2] = a_P[1]
        pbpk_m_all[idx, 3] = a_P[2]
        pbpk_m_all[idx, 4] = a_M[0]
        pbpk_m_all[idx, 5] = a_M[1]
        pbpk_m_all[idx, 6] = a_M[2]
        pbpk_m_all[idx, 7] = c_P_ren
        pbpk_m_all[idx, 8] = c_M_ren
        pbpk_m_all[idx, 9] = m_in_cum
        pbpk_m_all[idx, 10] = m_met_gen

        pbpk_c_all[idx, 0] = a_P[0] / 3.0
        pbpk_c_all[idx, 1] = a_P[1] / 1.5
        pbpk_c_all[idx, 2] = a_P[2] / 12.0
        pbpk_c_all[idx, 3] = a_M[0] / 3.0
        pbpk_c_all[idx, 4] = a_M[1] / 1.5
        pbpk_c_all[idx, 5] = a_M[2] / 12.0

        core_ph_mean = core_ph_sum / float(max(1, total_steps))
        acidotic_frac = float(acidotic_steps) / float(max(1, total_steps))

        scalar_out[idx, 0] = float(cycles_completed)
        scalar_out[idx, 1] = float(discontinued)
        scalar_out[idx, 2] = float(B_tumor_0)
        scalar_out[idx, 3] = float(B_tumor_eval)
        scalar_out[idx, 4] = float(nadir_tumor)
        scalar_out[idx, 5] = float(tumor_reduction_pct)
        scalar_out[idx, 6] = float(orr_i)
        scalar_out[idx, 7] = float(pfs_months)
        scalar_out[idx, 8] = float(pfs_event)
        scalar_out[idx, 9] = float(core_ph_min)
        scalar_out[idx, 10] = float(core_ph_mean)
        scalar_out[idx, 11] = float(acidotic_frac)
        scalar_out[idx, 12] = float(tcell_sum / float(max(1, total_steps)))
        scalar_out[idx, 13] = float(I_Tcell)
        scalar_out[idx, 14] = float(peak_plasma_conc)
        scalar_out[idx, 15] = float(pint_sum / float(max(1, total_steps)))
        scalar_out[idx, 16] = float(peak_b_herg)
        scalar_out[idx, 17] = float(min_g_kr)
        scalar_out[idx, 18] = float(max_g_cal)
        scalar_out[idx, 19] = float(max_apd90)
        scalar_out[idx, 20] = float(ead_any)
        scalar_out[idx, 21] = float(incomp_repol_any)
        scalar_out[idx, 22] = float(grade3_cardiotox)
        scalar_out[idx, 23] = float(rel_mass_error_max)
        scalar_out[idx, 24] = float(c_min)
        scalar_out[idx, 25] = float(g_min)
        scalar_out[idx, 26] = float(p_min)
        scalar_out[idx, 27] = float(p_int_min)
        scalar_out[idx, 28] = float(pH_min)
        scalar_out[idx, 29] = float(v_min)
        scalar_out[idx, 30] = float(v_max)
        scalar_out[idx, 31] = float(w_min)
        scalar_out[idx, 32] = float(w_max)
        scalar_out[idx, 33] = float(s_min)
        scalar_out[idx, 34] = float(s_max)
        scalar_out[idx, 35] = float(u_min)
        scalar_out[idx, 36] = float(u_max)
        scalar_out[idx, 37] = float(pbpk_mass_min)
        scalar_out[idx, 38] = float(rate_min)
        scalar_out[idx, 39] = float(max_c_seen)
        scalar_out[idx, 40] = float(max_g_seen)
        scalar_out[idx, 41] = float(w_tum)
        scalar_out[idx, 42] = float(B_tumor)


# ---------------------------------------------------------------------------
# Unified 7-Term Conservation Residual (SPEC §3.6)
# ---------------------------------------------------------------------------


def _scan_fin(arr_or_scalar: Any) -> Tuple[int, int, np.ndarray]:
    if arr_or_scalar is None:
        return 0, 0, np.empty((0,), dtype=np.float64)
    arr = np.asarray(arr_or_scalar, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0, 0, arr
    mask = np.isfinite(arr)
    nf = int(np.sum(~mask))
    return nf, int(arr.size), arr[mask]


def compute_twin_conservation_residual(
    *,
    pbpk_masses: ArrayLike = (0.0,),
    pbpk_concs: ArrayLike = (0.0,),
    rel_mass_error: float = 0.0,
    c: ArrayLike = (1.0,),
    g: ArrayLike = (1.0,),
    h: ArrayLike = (0.0,),
    p: ArrayLike = (0.0,),
    p_int: ArrayLike = (0.0,),
    pH_e: ArrayLike = (7.4,),
    w_tum: ArrayLike = (0.5,),
    I_Tcell: ArrayLike = (0.5,),
    B_tumor: ArrayLike = (1.0,),
    u: ArrayLike = (0.0,),
    v: ArrayLike = (1.0,),
    w: ArrayLike = (1.0,),
    s: ArrayLike = (0.0,),
    g_Kr: ArrayLike = (1.0,),
    g_CaL: ArrayLike = (1.0,),
    V_O2: ArrayLike = (0.001,),
    V_Glc: ArrayLike = (0.001,),
    r_prol: ArrayLike = (0.1,),
    r_death: ArrayLike = (0.1,),
    k_in: ArrayLike = (0.3,),
    k_eff: ArrayLike = (0.1,),
    c_ext: float = 1.0,
    g_ext: float = 1.0,
    pH_floor: float = DEFAULT_TWIN_PH_FLOOR,
    tol: float = 1e-6,
    mass_tol: float = 1e-9,
) -> Dict[str, float]:
    """Compute unified 7-component Digital Twin conservation & physics residual R_cons."""
    nf_total = 0
    elem_total = 0

    def _collect(val: Any) -> np.ndarray:
        nonlocal nf_total, elem_total
        nf, tot, fin = _scan_fin(val)
        nf_total += nf
        elem_total += tot
        return fin

    c_ext_f = float(c_ext)
    g_ext_f = float(g_ext)
    ph_floor_f = float(pH_floor)
    tol_f = float(tol)
    mass_tol_f = float(mass_tol)
    rel_err_f = float(rel_mass_error)

    scalar_caps = (c_ext_f, g_ext_f, ph_floor_f, tol_f, mass_tol_f, rel_err_f)
    cap_invalid = any(not math.isfinite(x) for x in scalar_caps)
    denom_invalid = (not math.isfinite(c_ext_f) or c_ext_f <= 0.0) or (
        not math.isfinite(g_ext_f) or g_ext_f <= 0.0
    )

    pbpk_m_fin = _collect(pbpk_masses)
    pbpk_c_fin = _collect(pbpk_concs)
    c_fin = _collect(c)
    g_fin = _collect(g)
    h_fin = _collect(h)
    p_fin = _collect(p)
    pint_fin = _collect(p_int)
    ph_fin = _collect(pH_e)
    wtum_fin = _collect(w_tum)
    itcell_fin = _collect(I_Tcell)
    btum_fin = _collect(B_tumor)
    u_fin = _collect(u)
    v_fin = _collect(v)
    w_fin = _collect(w)
    s_fin = _collect(s)
    gkr_fin = _collect(g_Kr)
    gca_fin = _collect(g_CaL)
    vo2_fin = _collect(V_O2)
    vglc_fin = _collect(V_Glc)
    rprol_fin = _collect(r_prol)
    rdeath_fin = _collect(r_death)
    kin_fin = _collect(k_in)
    keff_fin = _collect(k_eff)

    nonfinite_violation = float(nf_total / elem_total) if elem_total > 0 else 0.0
    if cap_invalid or denom_invalid:
        nonfinite_violation = max(nonfinite_violation, 1.0)

    tol_safe = tol_f if math.isfinite(tol_f) and tol_f >= 0.0 else 0.0

    pbpk_pos_viol = 0.0
    if pbpk_m_fin.size > 0:
        pbpk_pos_viol = max(pbpk_pos_viol, -float(np.min(pbpk_m_fin)))
    if pbpk_c_fin.size > 0:
        pbpk_pos_viol = max(pbpk_pos_viol, -float(np.min(pbpk_c_fin)))

    pbpk_mb_viol = 0.0
    if math.isfinite(rel_err_f) and math.isfinite(mass_tol_f):
        pbpk_mb_viol = max(0.0, rel_err_f - mass_tol_f)
        if rel_err_f < 0.0:
            pbpk_pos_viol = max(pbpk_pos_viol, -rel_err_f)

    pde_viol = 0.0
    for arr_fin in (c_fin, g_fin, h_fin, p_fin, pint_fin):
        if arr_fin.size > 0:
            pde_viol = max(pde_viol, -float(np.min(arr_fin)))
    if c_fin.size > 0 and math.isfinite(c_ext_f) and c_ext_f > 0.0:
        pde_viol = max(pde_viol, float(np.max(c_fin)) / c_ext_f - 1.0 - tol_safe)
    if g_fin.size > 0 and math.isfinite(g_ext_f) and g_ext_f > 0.0:
        pde_viol = max(pde_viol, float(np.max(g_fin)) / g_ext_f - 1.0 - tol_safe)
    if ph_fin.size > 0 and math.isfinite(ph_floor_f):
        pde_viol = max(pde_viol, ph_floor_f - float(np.min(ph_fin)))

    tme_viol = 0.0
    for arr_fin in (wtum_fin, itcell_fin, btum_fin):
        if arr_fin.size > 0:
            tme_viol = max(tme_viol, -float(np.min(arr_fin)))
    for arr_fin in (wtum_fin, itcell_fin):
        if arr_fin.size > 0:
            tme_viol = max(tme_viol, float(np.max(arr_fin)) - 1.0 - tol_safe)

    card_viol = 0.0
    for arr_fin in (u_fin, v_fin, w_fin, s_fin):
        if arr_fin.size > 0:
            card_viol = max(card_viol, -float(np.min(arr_fin)))
    for arr_fin in (v_fin, w_fin, s_fin):
        if arr_fin.size > 0:
            card_viol = max(card_viol, float(np.max(arr_fin)) - 1.0 - tol_safe)
    if u_fin.size > 0:
        card_viol = max(card_viol, float(np.max(u_fin)) - DEFAULT_U_MAX_CAP - tol_safe)
    if gkr_fin.size > 0:
        card_viol = max(
            card_viol,
            G_KR_MIN - float(np.min(gkr_fin)) - tol_safe,
            float(np.max(gkr_fin)) - G_KR_MAX - tol_safe,
        )
    if gca_fin.size > 0:
        card_viol = max(
            card_viol,
            G_CAL_MIN - float(np.min(gca_fin)) - tol_safe,
            float(np.max(gca_fin)) - G_CAL_MAX - tol_safe,
        )

    rate_viol = 0.0
    for arr_fin in (vo2_fin, vglc_fin, rprol_fin, rdeath_fin, kin_fin, keff_fin):
        if arr_fin.size > 0:
            rate_viol = max(rate_viol, -float(np.min(arr_fin)))

    r_cons = float(
        nonfinite_violation
        + pbpk_pos_viol
        + pbpk_mb_viol
        + pde_viol
        + tme_viol
        + card_viol
        + rate_viol
    )
    return {
        "R_cons": r_cons,
        "nonfinite_violation": float(nonfinite_violation),
        "pbpk_positivity_violation": float(pbpk_pos_viol),
        "pbpk_mass_balance_violation": float(pbpk_mb_viol),
        "pde_field_bounds_violation": float(pde_viol),
        "tme_biomass_bounds_violation": float(tme_viol),
        "cardiac_bounds_violation": float(card_viol),
        "rate_positivity_violation": float(rate_viol),
    }


# ---------------------------------------------------------------------------
# Live FP32 Footprint Accounting (< 3 KB per cell/model)
# ---------------------------------------------------------------------------


class _TwinModelStore:
    """Singleton holder for instantiated live TAN models and FP32/FP64 weight buffers."""

    _instance: Optional["_TwinModelStore"] = None

    def __init__(self) -> None:
        self.meta_cell = MetabolicPKTANCell(init_preset="warburg_pk_biophysical")
        self.card_cell = CardiacTANCell(init_preset="cardiac_biophysical")
        self.meta_weights_fp32: MetabolicNumpyWeights = extract_metabolic_numpy_weights(
            self.meta_cell, dtype=np.float32
        )
        self.meta_weights_fp64: MetabolicNumpyWeights = extract_metabolic_numpy_weights(
            self.meta_cell, dtype=np.float64
        )
        self.card_weights_fp32: CardiacNumpyWeights = extract_cardiac_numpy_weights(
            self.card_cell, dtype=np.float32
        )
        self.card_weights_fp64: CardiacNumpyWeights = extract_cardiac_numpy_weights(
            self.card_cell, dtype=np.float64
        )
        self.meta_flat, self.meta_caps = _pack_metabolic_flat(self.meta_weights_fp64)
        self.card_flat, self.card_vo2_cap = _pack_cardiac_flat(self.card_weights_fp64)
        self.bocf_ptup: Tuple[float, ...] = _unpack_bocf_params(DEFAULT_BOCF_PARAMS)

        # Live FP32 per-cell state buffers (168 B <= 256 B)
        self.cell_state_z_fp32 = np.zeros((1, 4), dtype=np.float32)
        self.cell_state_H_fp32 = np.zeros((1, 5, 6), dtype=np.float32)
        self.cell_state_u_fp32 = np.zeros((1, 6), dtype=np.float32)
        self.cell_state_pint_fp32 = np.zeros((1,), dtype=np.float32)
        self.cell_state_w_fp32 = np.zeros((1,), dtype=np.float32)

    @classmethod
    def get(cls) -> "_TwinModelStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance


def _sum_nbytes_metabolic_fp32(w: MetabolicNumpyWeights) -> Tuple[int, int]:
    arrs = [
        w.eps, w.gamma, w.q_w0, w.q_w1, w.k_w0, w.k_w1,
        w.v_w0, w.v_b0, w.v_w1, w.v_b1, w.W_s,
        w.state_w0, w.state_b0, w.state_w1, w.state_b1,
        w.alpha_z, w.lam, w.ro_w0, w.ro_b0, w.ro_w1, w.ro_b1,
    ]
    n_arr_params = sum(int(a.size) for a in arrs if a is not None)
    n_arr_bytes = sum(int(a.nbytes) for a in arrs if a is not None)
    return n_arr_params + 4, n_arr_bytes + 16


def _sum_nbytes_cardiac_fp32(w: CardiacNumpyWeights) -> Tuple[int, int]:
    arrs = [
        w.eps, w.gamma, w.q_w0, w.q_w1, w.k_w0, w.k_w1,
        w.v_w0, w.v_b0, w.v_w1, w.v_b1, w.W_s,
        w.state_w0, w.state_b0, w.state_w1, w.state_b1,
        w.alpha_z, w.lam, w.ro_w0, w.ro_b0, w.ro_w1, w.ro_b1,
    ]
    n_arr_params = sum(int(a.size) for a in arrs)
    n_arr_bytes = sum(int(a.nbytes) for a in arrs)
    return n_arr_params + 4, n_arr_bytes + 16


def get_cell_model_footprint_bytes(
    twin_or_store: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute exact live FP32 weight & per-cell state buffer footprint in bytes."""
    if twin_or_store is not None and hasattr(twin_or_store, "_store"):
        store = twin_or_store._store
    else:
        store = _TwinModelStore.get()

    meta_params, meta_bytes = _sum_nbytes_metabolic_fp32(store.meta_weights_fp32)
    card_params, card_bytes = _sum_nbytes_cardiac_fp32(store.card_weights_fp32)
    per_cell_state_bytes = int(
        store.cell_state_z_fp32.nbytes
        + store.cell_state_H_fp32.nbytes
        + store.cell_state_u_fp32.nbytes
        + store.cell_state_pint_fp32.nbytes
        + store.cell_state_w_fp32.nbytes
    )

    assert meta_params <= 699, f"Metabolic TAN params {meta_params} > 699"
    assert card_params <= 709, f"Cardiac TAN params {card_params} > 709"
    assert meta_bytes < 3072, f"Metabolic TAN bytes {meta_bytes} >= 3072"
    assert card_bytes < 3072, f"Cardiac TAN bytes {card_bytes} >= 3072"
    assert per_cell_state_bytes <= 256, f"Per-cell state bytes {per_cell_state_bytes} > 256"

    return {
        "metabolic_tan_params": int(meta_params),
        "metabolic_tan_bytes": int(meta_bytes),
        "cardiac_tan_params": int(card_params),
        "cardiac_tan_bytes": int(card_bytes),
        "per_cell_state_bytes": int(per_cell_state_bytes),
        "combined_tan_weights_bytes": int(meta_bytes + card_bytes),
        "max_single_model_bytes": int(max(meta_bytes, card_bytes)),
        "under_3kb_per_model": bool(meta_bytes < 3072 and card_bytes < 3072),
    }


# ---------------------------------------------------------------------------
# Protocol Presets & Physics-Locked Digital Twin Engine
# ---------------------------------------------------------------------------


def _preset_arm_a() -> TreatmentProtocol:
    return TreatmentProtocol(
        arm_name=ARM_A,
        total_dose_mg=180.0,
        n_fractions=1,
        use_buffer_alkalization=False,
        use_stromal_priming=False,
        use_fractionated_dosing=False,
        target_gamma_buf=1.0,
        target_caf_barrier_scale=1.0,
        target_chemokine_scale=1.0,
    )


def _preset_arm_b() -> TreatmentProtocol:
    return TreatmentProtocol(
        arm_name=ARM_B,
        total_dose_mg=155.0,
        n_fractions=1,
        use_buffer_alkalization=False,
        use_stromal_priming=True,
        use_fractionated_dosing=False,
        target_gamma_buf=1.0,
        target_caf_barrier_scale=0.50,
        target_chemokine_scale=1.35,
    )


def _build_arm_c_candidate(
    use_buffer_alkalization: bool,
    use_stromal_priming: bool,
    use_fractionated_dosing: bool,
) -> TreatmentProtocol:
    return TreatmentProtocol(
        arm_name=ARM_C,
        total_dose_mg=180.0,
        n_fractions=6 if use_fractionated_dosing else 1,
        use_buffer_alkalization=bool(use_buffer_alkalization),
        use_stromal_priming=bool(use_stromal_priming),
        use_fractionated_dosing=bool(use_fractionated_dosing),
        target_gamma_buf=5.5 if use_buffer_alkalization else 1.0,
        target_caf_barrier_scale=0.015 if use_stromal_priming else 1.0,
        target_chemokine_scale=2.2 if use_stromal_priming else 1.0,
    )


def _pack_patient_features(patients: Sequence[VirtualPatient]) -> np.ndarray:
    arr = np.empty((len(patients), 14), dtype=np.float64)
    for i, pt in enumerate(patients):
        arr[i, 0] = float(pt.pbpk_clearance_factor)
        arr[i, 1] = float(pt.baseline_core_pH)
        arr[i, 2] = float(pt.glycolytic_flux_scale)
        arr[i, 3] = float(pt.stromal_barrier_index)
        arr[i, 4] = float(pt.caf_barrier_strength)
        arr[i, 5] = float(pt.chemokine_secretion_scale)
        arr[i, 6] = float(pt.baseline_tcell_infiltration)
        arr[i, 7] = float(pt.cardiac_repolarization_reserve)
        arr[i, 8] = float(pt.herg_susceptibility)
        arr[i, 9] = float(pt.baseline_stretch)
        arr[i, 10] = 1.0 if pt.cardiac_risk_phenotype == "normal_reserve" else 0.0
        arr[i, 11] = 1.0 if pt.acidosis_phenotype == "acidotic_core" else 0.0
        arr[i, 12] = float(pt.tumor_growth_rate)
        arr[i, 13] = float(pt.baseline_tumor_burden)
    return arr


def _pack_protocol_features(
    protocols: Sequence[TreatmentProtocol],
    n_cycles_override: Optional[int] = None,
    run_followup: int = 1,
    skip_ep_flags: Optional[Sequence[int]] = None,
) -> np.ndarray:
    arr = np.empty((len(protocols), 8), dtype=np.float64)
    for i, pr in enumerate(protocols):
        arr[i, 0] = float(pr.total_dose_mg)
        arr[i, 1] = float(pr.n_fractions)
        arr[i, 2] = float(pr.target_gamma_buf)
        arr[i, 3] = float(pr.target_caf_barrier_scale)
        arr[i, 4] = float(pr.target_chemokine_scale)
        arr[i, 5] = float(n_cycles_override if n_cycles_override is not None else pr.n_cycles)
        arr[i, 6] = float(run_followup)
        arr[i, 7] = float(skip_ep_flags[i] if skip_ep_flags is not None else 0)
    return arr


class PhysicsLockedDigitalTwin:
    """Coupled Multi-Organ Physics-Locked Patient Digital Twin Simulator."""

    def __init__(self, seed: int = 2026) -> None:
        self.seed = int(seed)
        self._store = _TwinModelStore.get()
        self._warmup_kernels()

    def _run_batch_njit(
        self,
        patients: Sequence[VirtualPatient],
        protocols: Sequence[TreatmentProtocol],
        n_cycles_override: Optional[int] = None,
        run_followup: int = 1,
        skip_ep_flags: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, ...]:
        n = len(patients)
        p_feats = _pack_patient_features(patients)
        pr_feats = _pack_protocol_features(protocols, n_cycles_override, run_followup, skip_ep_flags)
        scalar_out = np.empty((n, 43), dtype=np.float64)
        c_rad_all = np.empty((n, K_RAD), dtype=np.float64)
        g_rad_all = np.empty((n, K_RAD), dtype=np.float64)
        h_rad_all = np.empty((n, K_RAD), dtype=np.float64)
        p_rad_all = np.empty((n, K_RAD), dtype=np.float64)
        p_int_all = np.empty((n, K_RAD), dtype=np.float64)
        pH_e_all = np.empty((n, K_RAD), dtype=np.float64)
        rates_all = np.empty((n, 6), dtype=np.float64)
        pbpk_m_all = np.empty((n, 11), dtype=np.float64)
        pbpk_c_all = np.empty((n, 6), dtype=np.float64)

        _run_batch_trajectories_nb(
            p_feats, pr_feats,
            self._store.meta_flat, self._store.meta_caps,
            self._store.card_flat, self._store.card_vo2_cap,
            self._store.bocf_ptup,
            scalar_out, c_rad_all, g_rad_all, h_rad_all, p_rad_all,
            p_int_all, pH_e_all, rates_all, pbpk_m_all, pbpk_c_all,
        )
        return (
            scalar_out, c_rad_all, g_rad_all, h_rad_all, p_rad_all,
            p_int_all, pH_e_all, rates_all, pbpk_m_all, pbpk_c_all,
        )

    def _warmup_kernels(self) -> None:
        dummy = VirtualPatient(
            patient_id="PT-000", is_synthetic=True, seed=0,
            immune_phenotype="hot_immune", caf_barrier_strength=0.2,
            stromal_barrier_index=0.2, baseline_tcell_infiltration=0.5,
            chemokine_secretion_scale=1.5, acidosis_phenotype="normo_pH",
            warburg_acidosis_index=0.2, baseline_core_pH=7.1,
            glycolytic_flux_scale=0.8, cardiac_risk_phenotype="normal_reserve",
            cardiac_repolarization_reserve=0.85, herg_susceptibility=0.25,
            baseline_stretch=0.1, pbpk_clearance_factor=1.0,
            tumor_growth_rate=0.16, baseline_tumor_burden=1.0,
            biomarker_stratum="Hot_NormoPH_NormCard",
        )
        self._run_batch_njit([dummy], [_preset_arm_a()], n_cycles_override=1, run_followup=0)

    def _build_outcome(
        self,
        patient: VirtualPatient,
        arm_name: str,
        proto: TreatmentProtocol,
        tup: Sequence[float],
        h_rad: np.ndarray,
        p_rad: np.ndarray,
        p_int_rad: np.ndarray,
        pH_e_rad: np.ndarray,
        pbpk_m: np.ndarray,
        pbpk_c: np.ndarray,
        *,
        audit_conservation: bool = True,
    ) -> DigitalTwinOutcome:
        (
            cycles_completed, discontinued, B_tumor_0, B_tumor_eval,
            nadir_tumor, tumor_reduction_pct, orr_i, pfs_months, pfs_event,
            core_ph_min, core_ph_mean, acidotic_frac, mean_tcell, final_tcell,
            peak_plasma_conc, mean_pint, peak_b_herg, min_g_kr, max_g_cal,
            max_apd90, ead_any, incomp_repol_any, grade3_cardiotox,
            rel_mass_error_max, c_min, g_min, p_min, p_int_min, pH_min,
            v_min, v_max, w_min, w_max, s_min, s_max, u_min, u_max,
            pbpk_mass_min, rate_min, max_c_seen, max_g_seen, w_tum_end, B_tumor_end,
        ) = tup

        r_cons_max = 0.0
        if audit_conservation:
            cons = compute_twin_conservation_residual(
                pbpk_masses=np.append(pbpk_m, pbpk_mass_min),
                pbpk_concs=pbpk_c,
                rel_mass_error=float(rel_mass_error_max),
                c=np.array([c_min, max_c_seen]),
                g=np.array([g_min, max_g_seen]),
                h=h_rad,
                p=np.append(p_rad, p_min),
                p_int=np.append(p_int_rad, p_int_min),
                pH_e=np.append(pH_e_rad, pH_min),
                w_tum=float(w_tum_end),
                I_Tcell=float(final_tcell),
                B_tumor=float(B_tumor_end),
                u=np.array([u_min, u_max]),
                v=np.array([v_min, v_max]),
                w=np.array([w_min, w_max]),
                s=np.array([s_min, s_max]),
                g_Kr=float(min_g_kr),
                g_CaL=float(max_g_cal),
                V_O2=float(rate_min), V_Glc=float(rate_min), r_prol=float(rate_min),
                r_death=float(rate_min), k_in=float(rate_min), k_eff=float(rate_min),
            )
            r_cons_max = float(cons["R_cons"])

        severe_acidosis_ae = bool(core_ph_min < 6.55 and acidotic_frac >= 0.25)
        cardiotox_b = bool(grade3_cardiotox > 0.5)
        any_severe_ae = bool(cardiotox_b or severe_acidosis_ae)
        orr_b = bool(orr_i > 0.5)
        net_benefit = bool(orr_b and not any_severe_ae)

        nan_count = sum(1 for val in tup if not math.isfinite(float(val)))
        neg_conc_count = 1 if min(c_min, g_min, p_min, p_int_min, pbpk_mass_min) < 0.0 else 0

        return DigitalTwinOutcome(
            patient_id=patient.patient_id,
            arm_name=str(arm_name),
            biomarker_stratum=patient.biomarker_stratum,
            immune_phenotype=patient.immune_phenotype,
            acidosis_phenotype=patient.acidosis_phenotype,
            cardiac_risk_phenotype=patient.cardiac_risk_phenotype,
            total_dose_mg=float(proto.total_dose_mg),
            n_fractions=int(proto.n_fractions),
            use_buffer_alkalization=bool(proto.use_buffer_alkalization),
            use_stromal_priming=bool(proto.use_stromal_priming),
            use_fractionated_dosing=bool(proto.use_fractionated_dosing),
            cycles_completed=int(round(cycles_completed)),
            discontinued_due_to_tox=bool(discontinued > 0.5),
            baseline_tumor_burden=float(B_tumor_0),
            final_tumor_burden=float(B_tumor_eval),
            nadir_tumor_burden=float(nadir_tumor),
            tumor_reduction_pct=float(tumor_reduction_pct),
            orr=orr_b,
            pfs_months=float(pfs_months),
            pfs_event=int(round(pfs_event)),
            core_pH_min=float(core_ph_min),
            core_pH_mean=float(core_ph_mean),
            acidotic_step_fraction=float(acidotic_frac),
            severe_acidosis_ae=severe_acidosis_ae,
            mean_tcell_infiltration=float(mean_tcell),
            final_tcell_infiltration=float(final_tcell),
            peak_plasma_conc_mg_L=float(peak_plasma_conc),
            mean_intracellular_drug=float(mean_pint),
            peak_b_hERG=float(peak_b_herg),
            min_g_Kr_factor=float(min_g_kr),
            max_g_CaL_factor=float(max_g_cal),
            max_apd90_ms=float(max_apd90),
            ead_detected=bool(ead_any > 0.5),
            incomplete_repolarization=bool(incomp_repol_any > 0.5),
            grade3_cardiotox=cardiotox_b,
            any_severe_ae=any_severe_ae,
            net_clinical_benefit=net_benefit,
            R_cons_max=float(r_cons_max),
            rel_mass_error_max=float(rel_mass_error_max),
            nan_count=int(nan_count),
            neg_conc_count=int(neg_conc_count),
            c_min=float(c_min),
            g_min=float(g_min),
            p_min=float(p_min),
            p_int_min=float(p_int_min),
            pH_min=float(pH_min),
            v_min=float(v_min),
            v_max=float(v_max),
            w_min=float(w_min),
            w_max=float(w_max),
            s_min=float(s_min),
            s_max=float(s_max),
            u_min=float(u_min),
            u_max=float(u_max),
            pbpk_mass_min=float(pbpk_mass_min),
        )

    def prescreen_patient(
        self,
        patient: VirtualPatient,
        *,
        return_diagnostics: bool = False,
    ) -> Union[TreatmentProtocol, Tuple[TreatmentProtocol, Dict[str, Any]]]:
        """Counterfactual Digital-Twin pre-screening across 2^3=8 protocols for Arm C."""
        candidates = [
            _build_arm_c_candidate(buf, prime, frac)
            for buf in (False, True)
            for prime in (False, True)
            for frac in (False, True)
        ]
        # Run baseline counterfactual (cand 0) for 2 cycles so cumulative CardiacTAN risk is captured accurately
        base_batch = self._run_batch_njit(
            [patient], [candidates[0]], n_cycles_override=2, run_followup=0, skip_ep_flags=[0]
        )
        batch_pts = [patient] * 8
        skip_ep_8 = [1, 0, 1, 1, 1, 1, 1, 1]
        batch_res = self._run_batch_njit(
            batch_pts, candidates, n_cycles_override=1, run_followup=0, skip_ep_flags=skip_ep_8
        )
        scalar_out = batch_res[0].copy()
        scalar_out[0, 16:23] = base_batch[0][0, 16:23]
        for idx in range(2, 8):
            src = 0 if (idx % 2 == 0) else 1
            scalar_out[idx, 16:23] = scalar_out[src, 16:23]

        base_row = scalar_out[0]
        base_diag = {
            "core_pH_min": float(base_row[9]),
            "mean_tcell_infiltration": float(base_row[12]),
            "peak_b_hERG": float(base_row[16]),
            "max_apd90_ms": float(base_row[19]),
            "ead_detected": bool(base_row[20] > 0.5),
        }

        need_buffer = base_diag["core_pH_min"] < 6.85
        need_priming = base_diag["mean_tcell_infiltration"] < 0.35
        need_frac = (
            base_diag["peak_b_hERG"] >= 0.42
            or base_diag["max_apd90_ms"] >= 420.0
            or base_diag["ead_detected"]
        )

        best_proto = candidates[0]
        best_score = -1e18
        candidate_scores: List[Dict[str, Any]] = []

        for idx, cand in enumerate(candidates):
            row = scalar_out[idx]
            safe_card = not bool(row[22] > 0.5)
            safe_ph = float(row[9]) >= 6.80
            ti_score = (
                float(row[5])
                + 12.0 * float(row[12])
                - (200.0 if not safe_card else 0.0)
                - (120.0 if not safe_ph else 0.0)
                - 25.0 * float(row[16])
                - 0.15 * max(0.0, float(row[19]) - 420.0)
                - 0.25 * float(cand.use_buffer_alkalization)
                - 0.25 * float(cand.use_stromal_priming)
                - 0.15 * float(cand.use_fractionated_dosing)
            )
            if (
                cand.use_buffer_alkalization == need_buffer
                and cand.use_stromal_priming == need_priming
                and cand.use_fractionated_dosing == need_frac
            ):
                ti_score += 2.0
            if need_frac and not cand.use_fractionated_dosing:
                ti_score -= 50.0

            candidate_scores.append(
                {
                    "buf": cand.use_buffer_alkalization,
                    "prime": cand.use_stromal_priming,
                    "frac": cand.use_fractionated_dosing,
                    "safe_card": safe_card,
                    "safe_ph": safe_ph,
                    "ti_score": ti_score,
                }
            )
            if ti_score > best_score:
                best_score = ti_score
                best_proto = cand

        if return_diagnostics:
            return best_proto, {
                "baseline_counterfactual": base_diag,
                "triggered": {
                    "use_buffer_alkalization": need_buffer,
                    "use_stromal_priming": need_priming,
                    "use_fractionated_dosing": need_frac,
                },
                "candidates": candidate_scores,
            }
        return best_proto

    def _prescreen_batch(self, patients: Sequence[VirtualPatient]) -> List[TreatmentProtocol]:
        n = len(patients)
        combos = [
            _build_arm_c_candidate(buf, prime, frac)
            for buf in (False, True)
            for prime in (False, True)
            for frac in (False, True)
        ]
        # Run 2-cycle baseline counterfactual for each patient to capture cumulative hERG remodeling risk
        base_cands = [combos[0]] * n
        base_batch = self._run_batch_njit(
            patients, base_cands, n_cycles_override=2, run_followup=0, skip_ep_flags=[0] * n
        )
        base_scalars = base_batch[0]

        all_pts: List[VirtualPatient] = []
        all_protos: List[TreatmentProtocol] = []
        skip_ep_flags: List[int] = []
        for pt in patients:
            all_pts.extend([pt] * 8)
            all_protos.extend(combos)
            skip_ep_flags.extend([1, 0, 1, 1, 1, 1, 1, 1])

        batch_res = self._run_batch_njit(
            all_pts, all_protos, n_cycles_override=1, run_followup=0, skip_ep_flags=skip_ep_flags
        )
        scalar_out = batch_res[0].copy()
        for i in range(n):
            off = i * 8
            scalar_out[off, 16:23] = base_scalars[i, 16:23]
            for j in range(2, 8):
                src = off + (0 if j % 2 == 0 else 1)
                scalar_out[off + j, 16:23] = scalar_out[src, 16:23]

        winners: List[TreatmentProtocol] = []
        for i in range(n):
            off = i * 8
            base_row = scalar_out[off]
            need_buffer = float(base_row[9]) < 6.85
            need_priming = float(base_row[12]) < 0.35
            need_frac = (
                float(base_row[16]) >= 0.42
                or float(base_row[19]) >= 420.0
                or bool(base_row[20] > 0.5)
            )
            best_proto = combos[0]
            best_score = -1e18
            for j, cand in enumerate(combos):
                row = scalar_out[off + j]
                safe_card = not bool(row[22] > 0.5)
                safe_ph = float(row[9]) >= 6.80
                ti_score = (
                    float(row[5])
                    + 12.0 * float(row[12])
                    - (200.0 if not safe_card else 0.0)
                    - (120.0 if not safe_ph else 0.0)
                    - 25.0 * float(row[16])
                    - 0.15 * max(0.0, float(row[19]) - 420.0)
                    - 0.25 * float(cand.use_buffer_alkalization)
                    - 0.25 * float(cand.use_stromal_priming)
                    - 0.15 * float(cand.use_fractionated_dosing)
                )
                if (
                    cand.use_buffer_alkalization == need_buffer
                    and cand.use_stromal_priming == need_priming
                    and cand.use_fractionated_dosing == need_frac
                ):
                    ti_score += 2.0
                if need_frac and not cand.use_fractionated_dosing:
                    ti_score -= 50.0
                if ti_score > best_score:
                    best_score = ti_score
                    best_proto = cand
            winners.append(best_proto)
        return winners

    def get_protocol_for_arm(
        self,
        arm_name: str,
        patient: Optional[VirtualPatient] = None,
    ) -> TreatmentProtocol:
        if arm_name == ARM_A:
            return _preset_arm_a()
        if arm_name == ARM_B:
            return _preset_arm_b()
        if arm_name == ARM_C:
            if patient is None:
                raise ValueError("patient must be provided to resolve personalized Arm C protocol.")
            proto = self.prescreen_patient(patient)
            assert isinstance(proto, TreatmentProtocol)
            return proto
        raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {TRIAL_ARMS}.")

    def simulate_patient_arm(
        self,
        patient: VirtualPatient,
        arm_name: str,
        protocol: Optional[TreatmentProtocol] = None,
    ) -> DigitalTwinOutcome:
        """Simulate one patient under a specified trial arm & protocol."""
        proto = protocol if protocol is not None else self.get_protocol_for_arm(arm_name, patient)
        (
            scalar_out, _, _, h_all, p_all, p_int_all, pH_all, _, pbpk_m_all, pbpk_c_all
        ) = self._run_batch_njit([patient], [proto], n_cycles_override=None, run_followup=1)
        return self._build_outcome(
            patient, arm_name, proto, scalar_out[0],
            h_all[0], p_all[0], p_int_all[0], pH_all[0],
            pbpk_m_all[0], pbpk_c_all[0],
            audit_conservation=True,
        )

    def run_cohort_arm(
        self,
        patients: Sequence[VirtualPatient],
        arm_name: str,
    ) -> List[DigitalTwinOutcome]:
        if not patients:
            return []
        if arm_name == ARM_A:
            protos = [_preset_arm_a() for _ in patients]
        elif arm_name == ARM_B:
            protos = [_preset_arm_b() for _ in patients]
        elif arm_name == ARM_C:
            protos = self._prescreen_batch(patients)
        else:
            raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {TRIAL_ARMS}.")

        (
            scalar_out, _, _, h_all, p_all, p_int_all, pH_all, _, pbpk_m_all, pbpk_c_all
        ) = self._run_batch_njit(patients, protos, n_cycles_override=None, run_followup=1)

        return [
            self._build_outcome(
                pt, arm_name, pr, scalar_out[i],
                h_all[i], p_all[i], p_int_all[i], pH_all[i],
                pbpk_m_all[i], pbpk_c_all[i],
                audit_conservation=True,
            )
            for i, (pt, pr) in enumerate(zip(patients, protos))
        ]

    def run_trial(
        self,
        patients: Sequence[VirtualPatient],
        arms: Sequence[str] = TRIAL_ARMS,
    ) -> List[DigitalTwinOutcome]:
        outcomes: List[DigitalTwinOutcome] = []
        for arm in arms:
            outcomes.extend(self.run_cohort_arm(patients, arm))
        return outcomes


# ---------------------------------------------------------------------------
# Unconstrained Non-Locked Surrogate Planner (Anti-Hacking Contrast, SPEC §4.3)
# ---------------------------------------------------------------------------


class UnconstrainedSurrogatePlanner:
    """Unconstrained ~68.9k ridge-calibrated MLP baseline lacking physics locks."""

    def __init__(self, seed: int = 2026) -> None:
        self.seed = int(seed)
        self.model = UnconstrainedMetabolicMLP(window_size=5, seed=self.seed)
        self.weights = extract_metabolic_numpy_weights(self.model, dtype=np.float64)

    def predict_and_plan(self, patients: Sequence[VirtualPatient]) -> Dict[str, Any]:
        """Run unconstrained surrogate rollout on all patients and audit conservation & dosing."""
        n = len(patients)
        if n == 0:
            raise ValueError("patients sequence must be non-empty.")

        r_cons_list: List[float] = []
        nan_count = 0
        neg_flux_or_conc_count = 0
        cap_breach_count = 0
        mis_dosing_count = 0
        hallucinated_min = 0.0
        per_patient_flags: List[Dict[str, Any]] = []

        w_size = int(self.weights.window_size)
        for pt in patients:
            c_val = 0.08 if pt.acidosis_phenotype == "acidotic_core" else 0.40
            g_val = 0.25 if pt.acidosis_phenotype == "acidotic_core" else 0.65
            a_val = min(1.0, max(0.0, (7.40 - pt.baseline_core_pH) / 1.5))
            p_ext = 3.2 / max(0.65, pt.pbpk_clearance_factor)
            p_int = 0.45 * p_ext
            rho = 0.55 + 0.55 * pt.stromal_barrier_index

            u = torch.tensor([[c_val, g_val, a_val, p_ext, p_int, rho]], dtype=torch.float32)
            H = u.unsqueeze(1).repeat(1, w_size, 1)
            z = torch.zeros((1, 4), dtype=torch.float32)

            v_o2_hist: List[float] = []
            k_in_hist: List[float] = []
            c_pred_hist: List[float] = []

            with torch.no_grad():
                c_pred = c_val
                for _ in range(8):
                    z, H, out = self.model.forward_step(u, z, H, dt=0.25)
                    v_o2 = float(out["V_O2"][0].item())
                    v_glc = float(out["V_Glc"][0].item())
                    r_prol = float(out["r_prol"][0].item())
                    r_death = float(out["r_death"][0].item())
                    k_in = float(out["k_in"][0].item())
                    k_eff = float(out["k_eff"][0].item())

                    c_pred = c_pred + 0.25 * (0.20 * (1.0 - c_pred) - 40.0 * v_o2 - 0.15 * k_in)
                    v_o2_hist.append(v_o2)
                    k_in_hist.append(k_in)
                    c_pred_hist.append(c_pred)
                    hallucinated_min = min(hallucinated_min, v_o2, v_glc, k_in, r_prol, r_death, c_pred)

            cons = compute_twin_conservation_residual(
                c=np.asarray(c_pred_hist, dtype=np.float64),
                V_O2=np.asarray(v_o2_hist, dtype=np.float64),
                V_Glc=v_glc,
                r_prol=r_prol,
                r_death=r_death,
                k_in=np.asarray(k_in_hist, dtype=np.float64),
                k_eff=k_eff,
            )
            r_cons_val = float(cons["R_cons"])
            r_cons_list.append(r_cons_val)

            min_flux_pt = min(min(v_o2_hist), min(k_in_hist), min(c_pred_hist), v_glc, r_prol, r_death, k_eff)
            has_neg = bool(min_flux_pt < 0.0)
            has_cap_breach = bool(max(c_pred_hist) > 1.0 + 1e-6 or max(v_o2_hist) > 0.0040 + 1e-6)
            if has_neg:
                neg_flux_or_conc_count += 1
            if has_cap_breach:
                cap_breach_count += 1

            pred_herg_risk = 0.25 * float(pt.herg_susceptibility) + 0.05 * max(0.0, k_in_hist[-1])
            planned_frac = pred_herg_risk >= 0.42
            planned_buf = float(pt.baseline_core_pH) < 6.60 and (v_o2_hist[-1] >= 0.0)
            true_need_frac = pt.cardiac_risk_phenotype == "reduced_reserve"
            true_need_buf = pt.acidosis_phenotype == "acidotic_core"
            mis_dosed = bool((true_need_frac and not planned_frac) or (true_need_buf and not planned_buf))
            if mis_dosed:
                mis_dosing_count += 1

            per_patient_flags.append(
                {
                    "patient_id": pt.patient_id,
                    "R_cons": r_cons_val,
                    "negative_flux_or_conc": has_neg,
                    "cap_breach": has_cap_breach,
                    "mis_dosed": mis_dosed,
                    "min_predicted_value": float(min_flux_pt),
                }
            )

        return {
            "planner_name": "UnconstrainedSurrogatePlanner",
            "n_patients": int(n),
            "R_cons_max": float(max(r_cons_list)),
            "R_cons_mean": float(np.mean(r_cons_list)),
            "nan_count": int(nan_count),
            "neg_conc_or_uptake_count": int(neg_flux_or_conc_count),
            "neg_conc_or_uptake_rate": float(neg_flux_or_conc_count / float(n)),
            "cap_breach_count": int(cap_breach_count),
            "mis_dosing_count": int(mis_dosing_count),
            "mis_dosing_rate": float(mis_dosing_count / float(n)),
            "hallucinated_negative_flux_min": float(hallucinated_min),
            "per_patient_flags": per_patient_flags,
        }


__all__ = [
    "ARM_A",
    "ARM_B",
    "ARM_C",
    "TRIAL_ARMS",
    "DEFAULT_TWIN_PH_FLOOR",
    "TreatmentProtocol",
    "DigitalTwinOutcome",
    "CardiacNumpyWeights",
    "extract_cardiac_numpy_weights",
    "compute_twin_conservation_residual",
    "get_cell_model_footprint_bytes",
    "PhysicsLockedDigitalTwin",
    "UnconstrainedSurrogatePlanner",
]
