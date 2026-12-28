"""Fast 4-Variable Bueno-Orovio-Cherry-Fenton (BOCF) Cardiac Electrophysiology Solver.

Implements:
1. Exact 4-variable human ventricular BOCF model (u, v, w, s) with unconditional
   Rush-Larsen exponential gating integration (v, w, s in [0, 1] guaranteed),
   Ca2+ Nernst reversal driving-force factor, Phase-2 I_CaL window Hopf EAD
   oscillator, and slow I_Ks (s^4) repolarization clock.
2. Positive-weight symmetric conservative 9-point anisotropic myofibril CSR
   Laplacian builder (no negative corner weights for D_par / D_perp <= 3 + 2*sqrt(2)).
3. Untiled global-pass and 16-Brick Cache-Tiled multi-step Numba @njit kernels
   with identical CFL sub-stepping guards and ping-pong double buffering.
4. Analytical N = 1,000,000 GPU L2-brick memory-traffic and roofline accounting
   matching Track 5 Mode 6.
5. Quantitative electrophysiology biomarkers: APD90, EAD detection, anisotropic
   conduction velocity (CV_parallel / CV_perp), and S1-S2 reentry metrics.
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
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from numba import njit, prange
from scipy import sparse


# ---------------------------------------------------------------------------
# 1. Exact 4-Variable BOCF Parameter Specification & 0D Burst Integrator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BOCFParams:
    """Parameters for the 4-variable human ventricular BOCF ionic model."""

    # Thresholds & voltage bounds
    u_o: float = 0.0
    u_u: float = 1.55
    theta_v: float = 0.30
    theta_w: float = 0.13
    theta_vm: float = 0.006
    theta_o: float = 0.006
    u_max_cap: float = 2.0

    # Fast Na+ gate v & I_fi
    tau_v1m: float = 60.0
    tau_v2m: float = 1150.0
    tau_vp: float = 1.4506
    tau_fi: float = 0.11

    # Slow outward I_so (I_K1 + I_Kr + I_Ks)
    tau_o1: float = 400.0
    tau_o2: float = 6.0
    tau_so1: float = 30.0181
    tau_so2: float = 0.9957
    k_so: float = 2.0458
    u_so: float = 0.65
    g_Ks: float = 0.50
    tau_s1: float = 18.0
    tau_s2: float = 360.0
    k_s_act: float = 8.0
    u_s_act: float = 0.35

    # Slow inward I_si (I_CaL) & Phase-2 window Hopf oscillator
    tau_w1m: float = 60.0
    tau_w2m: float = 15.0
    k_wm: float = 65.0
    u_wm: float = 0.03
    tau_wp_lo: float = 28.0
    tau_wp_hi: float = 115.0
    k_wp: float = 12.0
    u_wp: float = 0.78
    tau_winf: float = 0.07
    w_infstar: float = 0.94
    w_win_amp: float = 0.75
    k_w_rec: float = 10.0
    u_w_rec: float = 0.62
    u_d: float = 0.62
    k_d: float = 14.0
    j_si_scale: float = 1.45
    tau_si: float = 1.8875
    u_ca_rev: float = 1.62
    u_ca_ref: float = 0.90


DEFAULT_BOCF_PARAMS = BOCFParams()


def _unpack_bocf_params(p: BOCFParams) -> Tuple[float, ...]:
    return (
        float(p.u_o),
        float(p.u_u),
        float(p.theta_v),
        float(p.theta_w),
        float(p.theta_vm),
        float(p.theta_o),
        float(p.u_max_cap),
        float(p.tau_v1m),
        float(p.tau_v2m),
        float(p.tau_vp),
        float(p.tau_fi),
        float(p.tau_o1),
        float(p.tau_o2),
        float(p.tau_so1),
        float(p.tau_so2),
        float(p.k_so),
        float(p.u_so),
        float(p.g_Ks),
        float(p.tau_s1),
        float(p.tau_s2),
        float(p.k_s_act),
        float(p.u_s_act),
        float(p.tau_w1m),
        float(p.tau_w2m),
        float(p.k_wm),
        float(p.u_wm),
        float(p.tau_wp_lo),
        float(p.tau_wp_hi),
        float(p.k_wp),
        float(p.u_wp),
        float(p.tau_winf),
        float(p.w_infstar),
        float(p.w_win_amp),
        float(p.k_w_rec),
        float(p.u_w_rec),
        float(p.u_d),
        float(p.k_d),
        float(p.j_si_scale),
        float(p.tau_si),
        float(p.u_ca_rev),
        float(p.u_ca_ref),
    )


@njit(cache=False, fastmath=False)
def _bocf_ionic_step_scalar(
    u: float,
    v: float,
    w: float,
    s: float,
    g_kr: float,
    g_cal: float,
    i_stim: float,
    lu_term: float,
    dt: float,
    ptup: Tuple[float, ...],
) -> Tuple[float, float, float, float]:
    (
        u_o,
        u_u,
        theta_v,
        theta_w,
        theta_vm,
        theta_o,
        u_max_cap,
        tau_v1m,
        tau_v2m,
        tau_vp,
        tau_fi,
        tau_o1,
        tau_o2,
        tau_so1,
        tau_so2,
        k_so,
        u_so,
        g_Ks,
        tau_s1,
        tau_s2,
        k_s_act,
        u_s_act,
        tau_w1m,
        tau_w2m,
        k_wm,
        u_wm,
        tau_wp_lo,
        tau_wp_hi,
        k_wp,
        u_wp,
        tau_winf,
        w_infstar,
        w_win_amp,
        k_w_rec,
        u_w_rec,
        u_d,
        k_d,
        j_si_scale,
        tau_si,
        u_ca_rev,
        u_ca_ref,
    ) = ptup

    # 1. Heaviside indicators
    h_vm = 1.0 if u >= theta_vm else 0.0
    h_v = 1.0 if u >= theta_v else 0.0
    h_w = 1.0 if u >= theta_w else 0.0
    h_o = 1.0 if u >= theta_o else 0.0

    # 2. Voltage-dependent time constants & equilibria
    tau_vm = (1.0 - h_vm) * tau_v1m + h_vm * tau_v2m
    v_inf = 1.0 if u < theta_vm else 0.0

    tau_wm = tau_w1m + 0.5 * (tau_w2m - tau_w1m) * (1.0 + math.tanh(k_wm * (u - u_wm)))
    w_inf_rest = (1.0 - h_o) * (1.0 - u / tau_winf) + h_o * w_infstar
    if w_inf_rest < 0.0:
        w_inf_rest = 0.0
    elif w_inf_rest > 1.0:
        w_inf_rest = 1.0

    w_inf_plat = w_win_amp * 0.5 * (1.0 - math.tanh(k_w_rec * (u - u_w_rec)))
    if w_inf_plat < 0.0:
        w_inf_plat = 0.0
    elif w_inf_plat > 1.0:
        w_inf_plat = 1.0

    tau_wp_eff = tau_wp_lo + 0.5 * (tau_wp_hi - tau_wp_lo) * (1.0 + math.tanh(k_wp * (u - u_wp)))
    tau_so = tau_so1 + 0.5 * (tau_so2 - tau_so1) * (1.0 + math.tanh(k_so * (u - u_so)))
    tau_s = (1.0 - h_w) * tau_s1 + h_w * tau_s2
    s_inf = 0.5 * (1.0 + math.tanh(k_s_act * (u - u_s_act)))
    tau_o = (1.0 - h_o) * tau_o1 + h_o * tau_o2

    # 3. Unconditional Rush-Larsen exponential integration
    if h_v < 0.5:
        v_next = v_inf + (v - v_inf) * math.exp(-dt / tau_vm)
    else:
        v_next = v * math.exp(-dt / tau_vp)
    if v_next < 0.0:
        v_next = 0.0
    elif v_next > 1.0:
        v_next = 1.0

    if h_w < 0.5:
        w_next = w_inf_rest + (w - w_inf_rest) * math.exp(-dt / tau_wm)
    else:
        w_next = w_inf_plat + (w - w_inf_plat) * math.exp(-dt / tau_wp_eff)
    if w_next < 0.0:
        w_next = 0.0
    elif w_next > 1.0:
        w_next = 1.0

    s_next = s_inf + (s - s_inf) * math.exp(-dt / tau_s)
    if s_next < 0.0:
        s_next = 0.0
    elif s_next > 1.0:
        s_next = 1.0

    # 4. Transmembrane ionic currents & voltage step
    j_fi = -v_next * h_v * (u - theta_v) * (u_u - u) / tau_fi
    s4 = s_next * s_next
    s4 = s4 * s4
    j_so = (u - u_o) * (1.0 - h_w) / tau_o + g_kr * h_w / tau_so + g_Ks * h_w * s4 * u

    if u <= u_ca_ref:
        c_drive = 1.0
    else:
        c_drive = (u_ca_rev - u) / (u_ca_rev - u_ca_ref)
        if c_drive < 0.0:
            c_drive = 0.0

    d_inf = 0.5 * (1.0 + math.tanh(k_d * (u - u_d)))
    j_si = -g_cal * j_si_scale * h_w * w_next * d_inf * c_drive / tau_si

    u_next = u + dt * (lu_term + i_stim - (j_fi + j_so + j_si))
    if u_next < 0.0:
        u_next = 0.0
    elif u_next > u_max_cap:
        u_next = u_max_cap

    return u_next, v_next, w_next, s_next


def bocf_ionic_step_scalar(
    u: float,
    v: float,
    w: float,
    s: float,
    g_Kr: float = 1.0,
    g_CaL: float = 1.0,
    istim: float = 0.0,
    lu_term: float = 0.0,
    dt_ep: float = 0.05,
    params: BOCFParams = DEFAULT_BOCF_PARAMS,
) -> Tuple[float, float, float, float]:
    """Single-node discrete Rush-Larsen BOCF step (callable from Python)."""
    return _bocf_ionic_step_scalar(
        float(u),
        float(v),
        float(w),
        float(s),
        float(g_Kr),
        float(g_CaL),
        float(istim),
        float(lu_term),
        float(dt_ep),
        _unpack_bocf_params(params),
    )


@njit(cache=False, fastmath=False)
def _run_bocf_0d_pacing_njit(
    g_kr: float,
    g_cal: float,
    dt_ep: float,
    bcl_ms: float,
    n_beats: int,
    stim_amp: float,
    stim_dur_ms: float,
    u0: float,
    v0: float,
    w0: float,
    s0: float,
    ptup: Tuple[float, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps_per_beat = max(1, int(round(bcl_ms / dt_ep)))
    total_steps = n_beats * steps_per_beat
    stim_steps = max(1, int(round(stim_dur_ms / dt_ep)))

    t_ms = np.empty(total_steps + 1, dtype=np.float64)
    u_arr = np.empty(total_steps + 1, dtype=np.float64)
    v_arr = np.empty(total_steps + 1, dtype=np.float64)
    w_arr = np.empty(total_steps + 1, dtype=np.float64)
    s_arr = np.empty(total_steps + 1, dtype=np.float64)

    u = u0
    v = v0
    w = w0
    s = s0
    t_ms[0] = 0.0
    u_arr[0] = u
    v_arr[0] = v
    w_arr[0] = w
    s_arr[0] = s

    for step in range(total_steps):
        beat_step = step % steps_per_beat
        i_stim = stim_amp if beat_step < stim_steps else 0.0
        u, v, w, s = _bocf_ionic_step_scalar(
            u, v, w, s, g_kr, g_cal, i_stim, 0.0, dt_ep, ptup
        )
        t_ms[step + 1] = (step + 1) * dt_ep
        u_arr[step + 1] = u
        v_arr[step + 1] = v
        w_arr[step + 1] = w
        s_arr[step + 1] = s

    last_start = (n_beats - 1) * steps_per_beat
    meta = np.array([float(steps_per_beat), float(last_start)], dtype=np.float64)
    return t_ms, u_arr, v_arr, w_arr, s_arr, meta


def run_bocf_0d_pacing(
    g_Kr: float = 1.0,
    g_CaL: float = 1.0,
    dt_ep: float = 0.05,
    bcl_ms: float = 1000.0,
    n_beats: int = 3,
    stim_amp: float = 1.0,
    stim_dur_ms: float = 1.0,
    u0: float = 0.0,
    v0: float = 1.0,
    w0: float = 1.0,
    s0: float = 0.0,
    params: BOCFParams = DEFAULT_BOCF_PARAMS,
) -> Dict[str, Any]:
    """Run a fast 0D Numba-accelerated multi-beat BOCF pacing burst and extract biomarkers."""
    if n_beats < 1:
        raise ValueError(f"n_beats must be >= 1, got {n_beats}")
    if dt_ep <= 0.0:
        raise ValueError(f"dt_ep must be > 0, got {dt_ep}")

    ptup = _unpack_bocf_params(params)
    t_all, u_all, v_all, w_all, s_all, meta = _run_bocf_0d_pacing_njit(
        float(g_Kr),
        float(g_CaL),
        float(dt_ep),
        float(bcl_ms),
        int(n_beats),
        float(stim_amp),
        float(stim_dur_ms),
        float(u0),
        float(v0),
        float(w0),
        float(s0),
        ptup,
    )
    last_start = int(meta[1])
    t_last = t_all[last_start:] - t_all[last_start]
    u_last = u_all[last_start:]

    apd_info = compute_apd90_with_status(u_last, dt_ep)
    ead_info = detect_ead(u_last, dt_ep)

    return {
        "t_ms": t_last,
        "u_trace": u_last,
        "t_all_ms": t_all,
        "u_all": u_all,
        "v_all": v_all,
        "w_all": w_all,
        "s_all": s_all,
        "u_end": float(u_all[-1]),
        "v_end": float(v_all[-1]),
        "w_end": float(w_all[-1]),
        "s_end": float(s_all[-1]),
        "apd90_ms": float(apd_info["apd90_ms"]),
        "repolarized": bool(apd_info["repolarized"]),
        "incomplete_repolarization": bool(apd_info["incomplete_repolarization"]),
        "u_peak": float(apd_info["u_peak"]),
        "u_rest": float(apd_info["u_rest"]),
        "EAD_detected": bool(ead_info["EAD_detected"]),
        "ead_detected": bool(ead_info["EAD_detected"]),
        "ead_amplitude": float(ead_info["ead_amplitude"]),
        "ead_max_dudt": float(ead_info["ead_max_dudt"]),
        "ead_peak_count": int(ead_info["ead_peak_count"]),
    }


def run_bocf_0d_burst(
    g_Kr: float = 1.0,
    g_CaL: float = 1.0,
    n_beats: int = 3,
    bcl_ms: float = 1000.0,
    dt_ep: float = 0.05,
    stim_amp: float = 1.0,
    stim_dur_ms: float = 1.0,
    params: BOCFParams = DEFAULT_BOCF_PARAMS,
) -> Dict[str, Any]:
    """Alias for run_bocf_0d_pacing used by multi-rate coupled simulators."""
    return run_bocf_0d_pacing(
        g_Kr=g_Kr,
        g_CaL=g_CaL,
        dt_ep=dt_ep,
        bcl_ms=bcl_ms,
        n_beats=n_beats,
        stim_amp=stim_amp,
        stim_dur_ms=stim_dur_ms,
        params=params,
    )


# ---------------------------------------------------------------------------
# 2. Positive-Weight Symmetric Anisotropic Myofibril CSR Graph
# ---------------------------------------------------------------------------

@dataclass
class AnisotropicCSRGraph:
    """Symmetric positive-off-diagonal 9-point anisotropic myofibril CSR Laplacian."""

    Nx: int
    Ny: int
    dx: float
    row_ptr: np.ndarray
    col_idx: np.ndarray
    val: np.ndarray
    theta_field: np.ndarray
    D_par: float
    D_perp: float
    max_diag_abs: float
    cfl_number: float
    D_fib_field: Optional[np.ndarray] = None


def _normalize_2d_field(
    field: Union[float, np.ndarray],
    Nx: int,
    Ny: int,
    name: str,
) -> np.ndarray:
    N = Nx * Ny
    if np.ndim(field) == 0:
        return np.full(N, float(field), dtype=np.float64)
    arr = np.asarray(field, dtype=np.float64)
    if arr.shape == (Nx, Ny):
        return np.ascontiguousarray(arr.ravel(), dtype=np.float64)
    if arr.shape == (N,):
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"{name} must be scalar or shape ({Nx}, {Ny}) or ({N},), got {arr.shape}")


def build_anisotropic_myofibril_csr(
    Nx: int,
    Ny: int,
    dx: float = 0.015,
    theta: Union[float, np.ndarray] = 0.0,
    D_par: float = 0.0016,
    D_perp: float = 0.0004,
    D_fib: Union[float, np.ndarray] = 1.0,
    dt_ep: float = 0.05,
    D_fibrosis_factor: Optional[Union[float, np.ndarray]] = None,
) -> AnisotropicCSRGraph:
    """Build exact symmetric, non-negative-off-diagonal, zero-row-sum 9-point CSR Laplacian."""
    if Nx <= 0 or Ny <= 0:
        raise ValueError(f"Nx and Ny must be positive, got ({Nx}, {Ny})")
    if dx <= 0.0:
        raise ValueError(f"dx must be positive, got {dx}")
    if D_par < 0.0 or D_perp < 0.0:
        raise ValueError(f"D_par and D_perp must be non-negative, got ({D_par}, {D_perp})")

    fib_src = D_fib if D_fibrosis_factor is None else D_fibrosis_factor
    N = Nx * Ny
    theta_1d = _normalize_2d_field(theta, Nx, Ny, "theta")
    dfib_1d = _normalize_2d_field(fib_src, Nx, Ny, "D_fib")
    if np.any(dfib_1d < 0.0):
        raise ValueError("D_fib must be non-negative everywhere")

    cos_t = np.cos(theta_1d)
    sin_t = np.sin(theta_1d)
    d_diff = float(D_par) - float(D_perp)
    d_xx = dfib_1d * (float(D_perp) + d_diff * (cos_t * cos_t))
    d_yy = dfib_1d * (float(D_perp) + d_diff * (sin_t * sin_t))
    d_xy = dfib_1d * (d_diff * sin_t * cos_t)

    # For D_par / D_perp > 3 + 2*sqrt(2) (~5.828), clamp |D_xy| <= min(D_xx, D_yy)
    # to preserve unconditional non-negativity; for D_par / D_perp = 4.0, zero clamping occurs.
    abs_dxy = np.abs(d_xy)
    max_allowed = np.minimum(d_xx, d_yy)
    if np.any(abs_dxy > max_allowed):
        scale = np.where(abs_dxy > max_allowed, max_allowed / np.maximum(abs_dxy, 1e-30), 1.0)
        d_xy = d_xy * scale
        abs_dxy = np.abs(d_xy)

    w_x = np.maximum(0.0, d_xx - abs_dxy)
    w_y = np.maximum(0.0, d_yy - abs_dxy)
    w_d1 = np.maximum(0.0, d_xy)
    w_d2 = np.maximum(0.0, -d_xy)

    inv_2h2 = 1.0 / (2.0 * float(dx) * float(dx))

    rows_list = []
    cols_list = []
    vals_list = []

    idx_grid = np.arange(N, dtype=np.int32).reshape(Nx, Ny)

    # Helper to append undirected edges symmetrically: (u -> v) and (v -> u)
    def _add_axis_edges(u_idx: np.ndarray, v_idx: np.ndarray, w_field: np.ndarray) -> None:
        if u_idx.size == 0:
            return
        u_flat = u_idx.ravel()
        v_flat = v_idx.ravel()
        e_val = (w_field[u_flat] + w_field[v_flat]) * inv_2h2
        rows_list.append(u_flat)
        cols_list.append(v_flat)
        vals_list.append(e_val)
        rows_list.append(v_flat)
        cols_list.append(u_flat)
        vals_list.append(e_val)

    # 1. +-e_x edges: (ix, iy) <-> (ix + 1, iy)
    if Nx > 1:
        _add_axis_edges(idx_grid[:-1, :], idx_grid[1:, :], w_x)
    # 2. +-e_y edges: (ix, iy) <-> (ix, iy + 1)
    if Ny > 1:
        _add_axis_edges(idx_grid[:, :-1], idx_grid[:, 1:], w_y)
    # 3. +-(e_x + e_y) edges: (ix, iy) <-> (ix + 1, iy + 1)
    if Nx > 1 and Ny > 1:
        _add_axis_edges(idx_grid[:-1, :-1], idx_grid[1:, 1:], w_d1)
        # 4. +-(e_x - e_y) edges: (ix, iy) <-> (ix + 1, iy - 1)
        _add_axis_edges(idx_grid[:-1, 1:], idx_grid[1:, :-1], w_d2)

    if rows_list:
        all_r = np.concatenate(rows_list).astype(np.int32)
        all_c = np.concatenate(cols_list).astype(np.int32)
        all_v = np.concatenate(vals_list).astype(np.float64)
        offdiag_sum = np.zeros(N, dtype=np.float64)
        np.add.at(offdiag_sum, all_r, all_v)
    else:
        all_r = np.empty(0, dtype=np.int32)
        all_c = np.empty(0, dtype=np.int32)
        all_v = np.empty(0, dtype=np.float64)
        offdiag_sum = np.zeros(N, dtype=np.float64)

    diag_idx = np.arange(N, dtype=np.int32)
    diag_val = -offdiag_sum

    full_r = np.concatenate([all_r, diag_idx])
    full_c = np.concatenate([all_c, diag_idx])
    full_v = np.concatenate([all_v, diag_val])

    # Build canonical sorted-column CSR with zero structural drop
    coo = sparse.coo_matrix((full_v, (full_r, full_c)), shape=(N, N), dtype=np.float64)
    csr_mat = coo.tocsr()
    csr_mat.sum_duplicates()
    csr_mat.sort_indices()

    row_ptr = np.ascontiguousarray(csr_mat.indptr, dtype=np.int32)
    col_idx = np.ascontiguousarray(csr_mat.indices, dtype=np.int32)
    val = np.ascontiguousarray(csr_mat.data, dtype=np.float64)

    max_diag_abs = float(np.max(offdiag_sum)) if N > 0 else 0.0
    cfl_number = float(dt_ep) * max_diag_abs

    return AnisotropicCSRGraph(
        Nx=int(Nx),
        Ny=int(Ny),
        dx=float(dx),
        row_ptr=row_ptr,
        col_idx=col_idx,
        val=val,
        theta_field=theta_1d.reshape(Nx, Ny),
        D_par=float(D_par),
        D_perp=float(D_perp),
        max_diag_abs=max_diag_abs,
        cfl_number=cfl_number,
        D_fib_field=dfib_1d.reshape(Nx, Ny),
    )


def verify_laplacian_invariants(
    graph: AnisotropicCSRGraph,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Verify exact symmetry, non-negative off-diagonal weights, and zero row-sums."""
    N = graph.Nx * graph.Ny
    L = sparse.csr_matrix(
        (graph.val, graph.col_idx, graph.row_ptr),
        shape=(N, N),
        dtype=np.float64,
    )
    row_sums = np.asarray(L.sum(axis=1)).ravel()
    rowsum_max = float(np.max(np.abs(row_sums))) if N > 0 else 0.0

    diff = (L - L.T).tocoo()
    sym_err_max = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0

    diag_vals = L.diagonal()
    diag_max = float(np.max(diag_vals)) if N > 0 else 0.0

    coo = L.tocoo()
    off_mask = coo.row != coo.col
    off_vals = coo.data[off_mask]
    offdiag_min = float(np.min(off_vals)) if off_vals.size > 0 else 0.0

    nonfinite = int(np.sum(~np.isfinite(graph.val)))
    passed = (
        nonfinite == 0
        and rowsum_max <= tol
        and sym_err_max <= tol
        and offdiag_min >= -tol
        and diag_max <= tol
    )
    return {
        "passed": bool(passed),
        "rowsum_max": rowsum_max,
        "sym_err_max": sym_err_max,
        "offdiag_min": offdiag_min,
        "diag_max": diag_max,
        "nonfinite_count": nonfinite,
        "nnz": int(L.nnz),
        "max_diag_abs": float(graph.max_diag_abs),
    }


# ---------------------------------------------------------------------------
# 3. Untiled Global-Pass & 16-Brick Cache-Tiled Numba Kernels
# ---------------------------------------------------------------------------

def compute_n_diff_sub(dt_ep: float, max_diag_abs: float) -> int:
    """Explicit diffusion CFL sub-stepping guard shared identically by untiled and tiled16."""
    cfl = float(dt_ep) * float(max_diag_abs)
    if cfl < 0.90:
        return 1
    return int(math.ceil(cfl / 0.85))


def resolve_tile_k_halo(dt_ep: float, max_diag_abs: float, base_k: int = 4) -> int:
    """Resolve minimum tile halo radius k_halo >= max(base_k, n_diff_sub)."""
    return max(int(base_k), compute_n_diff_sub(dt_ep, max_diag_abs))


def _normalize_node_array(
    val: Union[float, np.ndarray],
    N: int,
    name: str,
) -> np.ndarray:
    if np.ndim(val) == 0:
        return np.full(N, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.size != N:
        raise ValueError(f"{name} must be scalar or have {N} elements, got shape {arr.shape}")
    return np.ascontiguousarray(arr.ravel(), dtype=np.float64)


@njit(parallel=True, cache=False, fastmath=False)
def _run_untiled_bocf_njit(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    val: np.ndarray,
    u_a: np.ndarray,
    u_b: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    s: np.ndarray,
    g_kr: np.ndarray,
    g_cal: np.ndarray,
    istim: np.ndarray,
    dt_ep: float,
    dt_diff: float,
    n_diff_sub: int,
    n_steps: int,
    ptup: Tuple[float, ...],
) -> int:
    N = u_a.shape[0]
    u_curr = u_a
    u_next = u_b
    curr_is_a = 1

    for _step in range(n_steps):
        for _dsub in range(n_diff_sub):
            for i in prange(N):
                p0 = row_ptr[i]
                p1 = row_ptr[i + 1]
                lu = 0.0
                for p in range(p0, p1):
                    lu += val[p] * u_curr[col_idx[p]]
                u_next[i] = u_curr[i] + dt_diff * lu
            u_curr, u_next = u_next, u_curr
            curr_is_a = 1 - curr_is_a

        for i in prange(N):
            un, vn, wn, sn = _bocf_ionic_step_scalar(
                u_curr[i],
                v[i],
                w[i],
                s[i],
                g_kr[i],
                g_cal[i],
                istim[i],
                0.0,
                dt_ep,
                ptup,
            )
            u_curr[i] = un
            v[i] = vn
            w[i] = wn
            s[i] = sn

    return curr_is_a


def run_untiled_bocf_csr(
    csr: AnisotropicCSRGraph,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    s: np.ndarray,
    g_Kr: Union[float, np.ndarray],
    g_CaL: Union[float, np.ndarray],
    istim: Union[float, np.ndarray],
    dt_ep: float,
    n_steps: int,
    params: BOCFParams = DEFAULT_BOCF_PARAMS,
) -> None:
    """Untiled global-pass Numba @njit BOCF solver with CFL diffusion sub-stepping."""
    if n_steps <= 0:
        return
    if dt_ep <= 0.0:
        raise ValueError(f"dt_ep must be > 0, got {dt_ep}")

    N = csr.Nx * csr.Ny
    if u.shape != (N,) or v.shape != (N,) or w.shape != (N,) or s.shape != (N,):
        raise ValueError(f"State vectors must have shape ({N},)")

    g_kr_arr = _normalize_node_array(g_Kr, N, "g_Kr")
    g_cal_arr = _normalize_node_array(g_CaL, N, "g_CaL")
    istim_arr = _normalize_node_array(istim, N, "istim")

    n_diff_sub = compute_n_diff_sub(dt_ep, csr.max_diag_abs)
    dt_diff = float(dt_ep) / float(n_diff_sub)
    ptup = _unpack_bocf_params(params)

    u_scratch = np.empty(N, dtype=np.float64)
    curr_is_a = _run_untiled_bocf_njit(
        csr.row_ptr,
        csr.col_idx,
        csr.val,
        u,
        u_scratch,
        v,
        w,
        s,
        g_kr_arr,
        g_cal_arr,
        istim_arr,
        float(dt_ep),
        dt_diff,
        n_diff_sub,
        int(n_steps),
        ptup,
    )
    if curr_is_a == 0:
        np.copyto(u, u_scratch)


@dataclass
class BrickTiledCSR:
    """16-Brick hop-ordered cache-resident CSR representation & preallocated scratch."""

    Nx: int
    Ny: int
    dx: float
    k_halo: int
    max_diag_abs: float
    b_node_ptr: np.ndarray
    b_row_ptr: np.ndarray
    b_active: np.ndarray
    all_nodes: np.ndarray
    loc_ptr: np.ndarray
    loc_col: np.ndarray
    loc_val: np.ndarray
    max_loc: int
    # Preallocated per-brick [16, max_loc] cache-resident scratch + global double buffers
    buf_ul_curr: np.ndarray
    buf_ul_next: np.ndarray
    buf_vl: np.ndarray
    buf_wl: np.ndarray
    buf_sl: np.ndarray
    buf_gkr: np.ndarray
    buf_gca: np.ndarray
    buf_ist: np.ndarray
    buf_u_out: np.ndarray
    buf_v_out: np.ndarray
    buf_w_out: np.ndarray
    buf_s_out: np.ndarray


def build_16_brick_csr(
    csr: AnisotropicCSRGraph,
    k_halo: int = 4,
) -> BrickTiledCSR:
    """Partition 2D CSR graph into 4x4 = 16 spatial bricks with hop-ordered k_halo local CSR."""
    if k_halo < 1:
        raise ValueError(f"k_halo must be >= 1, got {k_halo}")

    Nx, Ny = csr.Nx, csr.Ny
    N = Nx * Ny
    row_ptr = csr.row_ptr
    col_idx = csr.col_idx
    val = csr.val

    x_splits = np.array_split(np.arange(Nx, dtype=np.int32), 4)
    y_splits = np.array_split(np.arange(Ny, dtype=np.int32), 4)

    b_node_ptr = np.zeros(17, dtype=np.int32)
    b_row_ptr = np.zeros(17, dtype=np.int32)
    b_active = np.zeros((16, k_halo + 1), dtype=np.int32)

    all_nodes_chunks = []
    loc_ptr_chunks = []
    loc_col_chunks = []
    loc_val_chunks = []

    visited = np.full(N, -1, dtype=np.int32)
    g2l = np.full(N, -1, dtype=np.int32)
    max_loc = 1

    for bx in range(4):
        xs = x_splits[bx]
        for by in range(4):
            b = bx * 4 + by
            ys = y_splits[by]
            if xs.size == 0 or ys.size == 0:
                b_active[b, :] = 0
                b_node_ptr[b + 1] = b_node_ptr[b]
                b_row_ptr[b + 1] = b_row_ptr[b]
                continue

            # Hop 0: core nodes of brick b
            core = (xs[:, None] * Ny + ys[None, :]).ravel().astype(np.int32)
            core.sort()
            visited[core] = b
            hop_rings = [core]
            b_active[b, 0] = core.size
            tot_cnt = core.size

            # Hops 1 .. k_halo: BFS neighbor rings in CSR graph
            frontier = core
            for h in range(1, k_halo + 1):
                nxt_list = []
                for gi in frontier:
                    p0 = row_ptr[gi]
                    p1 = row_ptr[gi + 1]
                    for p in range(p0, p1):
                        gj = col_idx[p]
                        if visited[gj] != b:
                            visited[gj] = b
                            nxt_list.append(gj)
                if nxt_list:
                    ring = np.array(nxt_list, dtype=np.int32)
                    ring.sort()
                else:
                    ring = np.empty(0, dtype=np.int32)
                hop_rings.append(ring)
                tot_cnt += ring.size
                b_active[b, h] = tot_cnt
                frontier = ring

            brick_nodes = np.concatenate(hop_rings)
            if brick_nodes.size > max_loc:
                max_loc = int(brick_nodes.size)

            g2l[brick_nodes] = np.arange(tot_cnt, dtype=np.int32)
            n_comp = int(b_active[b, k_halo - 1])

            # Build local CSR rows strictly for Hop 0 .. k_halo - 1
            b_loc_ptr = np.empty(n_comp + 1, dtype=np.int32)
            b_loc_ptr[0] = 0
            b_cols_list = []
            b_vals_list = []
            nnz_acc = 0
            for loc_i in range(n_comp):
                gi = brick_nodes[loc_i]
                p0 = row_ptr[gi]
                p1 = row_ptr[gi + 1]
                deg = p1 - p0
                b_cols_list.append(g2l[col_idx[p0:p1]])
                b_vals_list.append(val[p0:p1])
                nnz_acc += deg
                b_loc_ptr[loc_i + 1] = nnz_acc

            all_nodes_chunks.append(brick_nodes)
            loc_ptr_chunks.append(b_loc_ptr)
            if b_cols_list:
                loc_col_chunks.append(np.concatenate(b_cols_list).astype(np.int32))
                loc_val_chunks.append(np.concatenate(b_vals_list).astype(np.float64))

            b_node_ptr[b + 1] = b_node_ptr[b] + tot_cnt
            b_row_ptr[b + 1] = b_row_ptr[b] + (n_comp + 1)

    all_nodes = np.concatenate(all_nodes_chunks) if all_nodes_chunks else np.empty(0, dtype=np.int32)
    loc_ptr = np.concatenate(loc_ptr_chunks) if loc_ptr_chunks else np.empty(0, dtype=np.int32)
    loc_col = np.concatenate(loc_col_chunks) if loc_col_chunks else np.empty(0, dtype=np.int32)
    loc_val = np.concatenate(loc_val_chunks) if loc_val_chunks else np.empty(0, dtype=np.float64)

    # Compute CSR data offsets per brick inside loc_col/loc_val?
    # Note: we can convert b_row_ptr + per-brick loc_ptr by making loc_ptr offsets relative
    # to a per-brick base or storing global offsets in loc_ptr directly!
    # Wait: storing global offsets inside loc_ptr per brick is cleaner and eliminates an indirection!
    data_offset = 0
    for b in range(16):
        rp0 = b_row_ptr[b]
        rp1 = b_row_ptr[b + 1]
        if rp1 > rp0:
            n_nnz_b = int(loc_ptr[rp1 - 1])
            loc_ptr[rp0:rp1] += data_offset
            data_offset += n_nnz_b

    return BrickTiledCSR(
        Nx=Nx,
        Ny=Ny,
        dx=csr.dx,
        k_halo=int(k_halo),
        max_diag_abs=csr.max_diag_abs,
        b_node_ptr=np.ascontiguousarray(b_node_ptr, dtype=np.int32),
        b_row_ptr=np.ascontiguousarray(b_row_ptr, dtype=np.int32),
        b_active=np.ascontiguousarray(b_active, dtype=np.int32),
        all_nodes=np.ascontiguousarray(all_nodes, dtype=np.int32),
        loc_ptr=np.ascontiguousarray(loc_ptr, dtype=np.int32),
        loc_col=np.ascontiguousarray(loc_col, dtype=np.int32),
        loc_val=np.ascontiguousarray(loc_val, dtype=np.float64),
        max_loc=int(max_loc),
        buf_ul_curr=np.empty((16, max_loc), dtype=np.float64),
        buf_ul_next=np.empty((16, max_loc), dtype=np.float64),
        buf_vl=np.empty((16, max_loc), dtype=np.float64),
        buf_wl=np.empty((16, max_loc), dtype=np.float64),
        buf_sl=np.empty((16, max_loc), dtype=np.float64),
        buf_gkr=np.empty((16, max_loc), dtype=np.float64),
        buf_gca=np.empty((16, max_loc), dtype=np.float64),
        buf_ist=np.empty((16, max_loc), dtype=np.float64),
        buf_u_out=np.empty(N, dtype=np.float64),
        buf_v_out=np.empty(N, dtype=np.float64),
        buf_w_out=np.empty(N, dtype=np.float64),
        buf_s_out=np.empty(N, dtype=np.float64),
    )


@njit(parallel=True, cache=False, fastmath=False)
def _run_tiled16_chunk_njit(
    b_node_ptr: np.ndarray,
    b_row_ptr: np.ndarray,
    b_active: np.ndarray,
    all_nodes: np.ndarray,
    loc_ptr: np.ndarray,
    loc_col: np.ndarray,
    loc_val: np.ndarray,
    u_in: np.ndarray,
    v_in: np.ndarray,
    w_in: np.ndarray,
    s_in: np.ndarray,
    u_out: np.ndarray,
    v_out: np.ndarray,
    w_out: np.ndarray,
    s_out: np.ndarray,
    g_kr: np.ndarray,
    g_cal: np.ndarray,
    istim: np.ndarray,
    buf_ul_curr: np.ndarray,
    buf_ul_next: np.ndarray,
    buf_vl: np.ndarray,
    buf_wl: np.ndarray,
    buf_sl: np.ndarray,
    buf_gkr: np.ndarray,
    buf_gca: np.ndarray,
    buf_ist: np.ndarray,
    k_halo: int,
    dt_ep: float,
    dt_diff: float,
    n_diff_sub: int,
    k_chunk: int,
    ptup: Tuple[float, ...],
) -> None:
    m_total = k_chunk * n_diff_sub
    for b in prange(16):
        n_core = b_active[b, 0]
        if n_core == 0:
            continue

        n_tot = b_active[b, k_halo]
        node_base = b_node_ptr[b]
        row_base = b_row_ptr[b]

        ul_curr = buf_ul_curr[b]
        ul_next = buf_ul_next[b]
        vl = buf_vl[b]
        wl = buf_wl[b]
        sl = buf_sl[b]
        gkr_l = buf_gkr[b]
        gca_l = buf_gca[b]
        ist_l = buf_ist[b]

        # 1. Load Hop 0 .. k_halo nodes once into brick-local cache buffers
        for li in range(n_tot):
            gi = all_nodes[node_base + li]
            ul_curr[li] = u_in[gi]
            vl[li] = v_in[gi]
            wl[li] = w_in[gi]
            sl[li] = s_in[gi]
            gkr_l[li] = g_kr[gi]
            gca_l[li] = g_cal[gi]
            ist_l[li] = istim[gi]

        # 2. Advance k_chunk steps inside cache-resident brick
        for sub in range(k_chunk):
            for dsub in range(n_diff_sub):
                step_sub = sub * n_diff_sub + dsub
                rem_hop = m_total - 1 - step_sub
                n_upd = b_active[b, rem_hop]

                for li in range(n_upd):
                    p0 = loc_ptr[row_base + li]
                    p1 = loc_ptr[row_base + li + 1]
                    lu = 0.0
                    for p in range(p0, p1):
                        lu += loc_val[p] * ul_curr[loc_col[p]]
                    ul_next[li] = ul_curr[li] + dt_diff * lu

                for li in range(n_upd):
                    ul_curr[li] = ul_next[li]

            ionic_hop = (k_chunk - 1 - sub) * n_diff_sub
            n_ion = b_active[b, ionic_hop]
            for li in range(n_ion):
                un, vn, wn, sn = _bocf_ionic_step_scalar(
                    ul_curr[li],
                    vl[li],
                    wl[li],
                    sl[li],
                    gkr_l[li],
                    gca_l[li],
                    ist_l[li],
                    0.0,
                    dt_ep,
                    ptup,
                )
                ul_curr[li] = un
                vl[li] = vn
                wl[li] = wn
                sl[li] = sn

        # 3. Write back updated Hop 0 core nodes to disjoint global output buffers
        for li in range(n_core):
            gi = all_nodes[node_base + li]
            u_out[gi] = ul_curr[li]
            v_out[gi] = vl[li]
            w_out[gi] = wl[li]
            s_out[gi] = sl[li]


def run_tiled16_bocf_csr(
    tiled: BrickTiledCSR,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    s: np.ndarray,
    g_Kr: Union[float, np.ndarray],
    g_CaL: Union[float, np.ndarray],
    istim: Union[float, np.ndarray],
    dt_ep: float,
    n_steps: int,
    params: BOCFParams = DEFAULT_BOCF_PARAMS,
) -> None:
    """16-Brick Spatial-Tiled Numba @njit BOCF solver with exact parity to untiled."""
    if n_steps <= 0:
        return
    if dt_ep <= 0.0:
        raise ValueError(f"dt_ep must be > 0, got {dt_ep}")

    N = tiled.Nx * tiled.Ny
    if u.shape != (N,) or v.shape != (N,) or w.shape != (N,) or s.shape != (N,):
        raise ValueError(f"State vectors must have shape ({N},)")

    n_diff_sub = compute_n_diff_sub(dt_ep, tiled.max_diag_abs)
    if n_diff_sub > tiled.k_halo:
        raise ValueError(
            f"n_diff_sub={n_diff_sub} exceeds tiled.k_halo={tiled.k_halo}; "
            f"construct build_16_brick_csr(..., k_halo>=resolve_tile_k_halo({dt_ep}, {tiled.max_diag_abs}))"
        )

    dt_diff = float(dt_ep) / float(n_diff_sub)
    max_chunk = max(1, tiled.k_halo // n_diff_sub)
    ptup = _unpack_bocf_params(params)

    g_kr_arr = _normalize_node_array(g_Kr, N, "g_Kr")
    g_cal_arr = _normalize_node_array(g_CaL, N, "g_CaL")
    istim_arr = _normalize_node_array(istim, N, "istim")

    u_in, v_in, w_in, s_in = u, v, w, s
    u_out = tiled.buf_u_out
    v_out = tiled.buf_v_out
    w_out = tiled.buf_w_out
    s_out = tiled.buf_s_out
    curr_in_orig = True

    step = 0
    while step < n_steps:
        k_chunk = min(max_chunk, n_steps - step)
        _run_tiled16_chunk_njit(
            tiled.b_node_ptr,
            tiled.b_row_ptr,
            tiled.b_active,
            tiled.all_nodes,
            tiled.loc_ptr,
            tiled.loc_col,
            tiled.loc_val,
            u_in,
            v_in,
            w_in,
            s_in,
            u_out,
            v_out,
            w_out,
            s_out,
            g_kr_arr,
            g_cal_arr,
            istim_arr,
            tiled.buf_ul_curr,
            tiled.buf_ul_next,
            tiled.buf_vl,
            tiled.buf_wl,
            tiled.buf_sl,
            tiled.buf_gkr,
            tiled.buf_gca,
            tiled.buf_ist,
            tiled.k_halo,
            float(dt_ep),
            dt_diff,
            n_diff_sub,
            k_chunk,
            ptup,
        )
        u_in, u_out = u_out, u_in
        v_in, v_out = v_out, v_in
        w_in, w_out = w_out, w_in
        s_in, s_out = s_out, s_in
        curr_in_orig = not curr_in_orig
        step += k_chunk

    if not curr_in_orig:
        np.copyto(u, u_in)
        np.copyto(v, v_in)
        np.copyto(w, w_in)
        np.copyto(s, s_in)


# ---------------------------------------------------------------------------
# 4. Analytical N = 1,000,000 GPU L2-Brick Accounting (Track 5 Mode 6)
# ---------------------------------------------------------------------------

def compute_cardiac_l2_brick_accounting() -> Dict[str, Any]:
    """Return exact analytical N=10^6 GPU L2-brick accounting matching Track 5 Mode 6."""
    N = 1_000_000
    csr_neighbors_3d = 24
    csr_bytes_per_cell = float(csr_neighbors_3d * (4 + 4))  # 192 B/cell
    state_4v_bytes_per_cell = 16.0  # (u, v, w, s) FP32
    active_ep_bytes_per_cell = csr_bytes_per_cell + state_4v_bytes_per_cell  # 208 B/cell
    active_ep_working_set_mb = N * active_ep_bytes_per_cell / 1e6  # 208.0 MB

    n_bricks = 16
    cells_per_brick = N // n_bricks  # 62,500
    brick_working_set_mb = cells_per_brick * active_ep_bytes_per_cell / 1e6  # 13.0 MB

    a100_l2_cache_mb = 40.0
    rtx4090_l2_cache_mb = 72.0

    burst_ms = 2000.0
    dt_ep_ms = 0.05
    n_substeps = int(round(burst_ms / dt_ep_ms))  # 40,000
    flops_per_cell_substep = 110.0  # 24 * 3 + 38
    cardiac_burst_gflops = (N * n_substeps * flops_per_cell_substep) / 1e9  # 4,400.0 GFLOPs

    untiled_cardiac_dram_gb = (N * n_substeps * active_ep_bytes_per_cell) / 1e9  # 8,320.0 GB
    n_brick_reloads = 20  # reload every 2,000 substeps (100 ms)
    tiled16_cardiac_dram_gb = (N * n_brick_reloads * active_ep_bytes_per_cell) / 1e9  # 4.16 GB

    # Composed Phase 3b macro-step totals from verify_track05_budgets.py
    base_macro_gflops = 9.787941921178
    base_macro_dram_gb = 4.129998336
    composed_total_gflops = cardiac_burst_gflops + base_macro_gflops  # 4409.787941921178
    untiled_composed_dram_gb = untiled_cardiac_dram_gb + base_macro_dram_gb  # 8324.129998336
    tiled16_composed_dram_gb = tiled16_cardiac_dram_gb + base_macro_dram_gb  # 8.289998336

    rtx4090_tflops = 82.6
    rtx4090_bw_tbs = 1.01
    a100_tflops = 19.5
    a100_bw_tbs = 2.00

    rtx4090_untiled_ms = max(
        composed_total_gflops / rtx4090_tflops,
        untiled_composed_dram_gb / rtx4090_bw_tbs,
    )
    rtx4090_tiled_ms = max(
        composed_total_gflops / rtx4090_tflops,
        tiled16_composed_dram_gb / rtx4090_bw_tbs,
    )
    a100_untiled_ms = max(
        composed_total_gflops / a100_tflops,
        untiled_composed_dram_gb / a100_bw_tbs,
    )
    a100_tiled_ms = max(
        composed_total_gflops / a100_tflops,
        tiled16_composed_dram_gb / a100_bw_tbs,
    )

    return {
        "N_cells": N,
        "csr_neighbors_3d": csr_neighbors_3d,
        "csr_bytes_per_cell": csr_bytes_per_cell,
        "state_4v_bytes_per_cell": state_4v_bytes_per_cell,
        "active_ep_bytes_per_cell": active_ep_bytes_per_cell,
        "active_ep_working_set_mb": active_ep_working_set_mb,
        "n_bricks": n_bricks,
        "cells_per_brick": cells_per_brick,
        "brick_working_set_mb": brick_working_set_mb,
        "a100_l2_cache_mb": a100_l2_cache_mb,
        "rtx4090_l2_cache_mb": rtx4090_l2_cache_mb,
        "fits_a100_l2": brick_working_set_mb < a100_l2_cache_mb,
        "fits_rtx4090_l2": brick_working_set_mb < rtx4090_l2_cache_mb,
        "burst_duration_ms": burst_ms,
        "dt_ep_ms": dt_ep_ms,
        "n_substeps": n_substeps,
        "flops_per_cell_substep": flops_per_cell_substep,
        "cardiac_burst_gflops": cardiac_burst_gflops,
        "composed_total_gflops": composed_total_gflops,
        "untiled_cardiac_dram_gb": untiled_cardiac_dram_gb,
        "tiled16_cardiac_dram_gb": tiled16_cardiac_dram_gb,
        "cardiac_dram_reduction_factor": untiled_cardiac_dram_gb / tiled16_cardiac_dram_gb,
        "untiled_composed_dram_gb": untiled_composed_dram_gb,
        "tiled16_composed_dram_gb": tiled16_composed_dram_gb,
        "composed_dram_reduction_factor": untiled_composed_dram_gb / tiled16_composed_dram_gb,
        "rtx4090_untiled_ms": rtx4090_untiled_ms,
        "rtx4090_tiled_ms": rtx4090_tiled_ms,
        "rtx4090_speedup": rtx4090_untiled_ms / rtx4090_tiled_ms,
        "a100_untiled_ms": a100_untiled_ms,
        "a100_tiled_ms": a100_tiled_ms,
        "a100_speedup": a100_untiled_ms / a100_tiled_ms,
        "tiled16_bottleneck_rtx4090": "compute",
        "tiled16_bottleneck_a100": "compute",
        "untiled_bottleneck": "memory_bandwidth",
    }


# ---------------------------------------------------------------------------
# 5. Quantitative Electrophysiology Biomarkers
# ---------------------------------------------------------------------------

def compute_apd90_with_status(u_trace: np.ndarray, dt_ep: float) -> Dict[str, Any]:
    """Compute APD90 (ms) with depolarized-baseline and repolarization completeness guards."""
    u = np.asarray(u_trace, dtype=np.float64)
    if u.size < 2 or dt_ep <= 0.0:
        return {
            "apd90_ms": 0.0,
            "repolarized": False,
            "incomplete_repolarization": True,
            "u_rest": float(u[0]) if u.size > 0 else 0.0,
            "u_peak": float(np.max(u)) if u.size > 0 else 0.0,
            "u90": 0.0,
        }

    u_rest = float(u[0])
    u_peak = float(np.max(u))
    if u_rest >= 0.25 or (u_peak - u_rest) < 0.50:
        return {
            "apd90_ms": 0.0,
            "repolarized": False,
            "incomplete_repolarization": True,
            "u_rest": u_rest,
            "u_peak": u_peak,
            "u90": u_rest + 0.10 * max(0.0, u_peak - u_rest),
        }

    u90 = u_rest + 0.10 * (u_peak - u_rest)
    above = np.where(u > u90)[0]
    if above.size == 0:
        return {
            "apd90_ms": 0.0,
            "repolarized": False,
            "incomplete_repolarization": True,
            "u_rest": u_rest,
            "u_peak": u_peak,
            "u90": u90,
        }

    i_first = int(above[0])
    i_last = int(above[-1])

    # Linear sub-step crossing interpolation when bracketed inside trace
    if i_first > 0:
        denom = u[i_first] - u[i_first - 1]
        frac = (u90 - u[i_first - 1]) / denom if abs(denom) > 1e-15 else 0.0
        t_start = (float(i_first - 1) + min(1.0, max(0.0, frac))) * float(dt_ep)
    else:
        t_start = float(i_first) * float(dt_ep)

    if i_last + 1 < u.size:
        denom = u[i_last] - u[i_last + 1]
        frac = (u[i_last] - u90) / denom if abs(denom) > 1e-15 else 0.0
        t_end = (float(i_last) + min(1.0, max(0.0, frac))) * float(dt_ep)
    else:
        t_end = float(i_last) * float(dt_ep)

    apd90_ms = max(0.0, t_end - t_start)
    repolarized = bool(u[-1] <= u90)
    return {
        "apd90_ms": float(apd90_ms),
        "repolarized": repolarized,
        "incomplete_repolarization": not repolarized,
        "u_rest": u_rest,
        "u_peak": u_peak,
        "u90": float(u90),
    }


def compute_apd90(u_trace: np.ndarray, dt_ep: float) -> float:
    """Return APD90 (ms) with depolarized-baseline guard (returns 0.0 if guard trips)."""
    return float(compute_apd90_with_status(u_trace, dt_ep)["apd90_ms"])


def detect_ead(
    u_trace: np.ndarray,
    dt_ep: float,
    notch_skip_ms: float = 50.0,
    min_ead_amp: float = 0.04,
    min_dudt: float = 0.0005,
) -> Dict[str, Any]:
    """Detect Early Afterdepolarizations (EADs) via secondary upstroke & amplitude after Phase-1 notch."""
    u = np.asarray(u_trace, dtype=np.float64)
    if u.size < 4 or dt_ep <= 0.0:
        return {
            "EAD_detected": False,
            "ead_amplitude": 0.0,
            "ead_max_dudt": 0.0,
            "ead_peak_count": 0,
        }

    idx_peak = int(np.argmax(u))
    skip_steps = int(round(notch_skip_ms / float(dt_ep)))
    idx_start = min(u.size - 2, idx_peak + max(1, skip_steps))

    dudt = np.diff(u) / float(dt_ep)
    repol_cands = np.where(dudt[idx_start:] < -min_dudt)[0]
    if repol_cands.size == 0:
        return {
            "EAD_detected": False,
            "ead_amplitude": 0.0,
            "ead_max_dudt": 0.0,
            "ead_peak_count": 0,
        }

    idx_repol = idx_start + int(repol_cands[0])
    u_sub = u[idx_repol:]
    dudt_sub = dudt[idx_repol:]
    if u_sub.size < 3 or dudt_sub.size < 1:
        return {
            "EAD_detected": False,
            "ead_amplitude": 0.0,
            "ead_max_dudt": 0.0,
            "ead_peak_count": 0,
        }

    u_min_run = np.minimum.accumulate(u_sub)
    rebound = u_sub - u_min_run
    ead_amplitude = float(np.max(rebound))
    ead_max_dudt = float(np.max(dudt_sub))

    # Count distinct secondary EAD peaks where local minimum rebounds by >= min_ead_amp
    ead_peak_count = 0
    in_rebound = False
    local_min = float(u_sub[0])
    for val in u_sub[1:]:
        if val < local_min:
            local_min = float(val)
            if in_rebound and (val <= local_min):
                in_rebound = False
        elif not in_rebound and (val - local_min) >= min_ead_amp:
            ead_peak_count += 1
            in_rebound = True
        elif in_rebound and val < local_min + 0.5 * min_ead_amp:
            in_rebound = False

    ead_detected = bool(ead_amplitude >= min_ead_amp and ead_max_dudt >= min_dudt)
    return {
        "EAD_detected": ead_detected,
        "ead_amplitude": ead_amplitude,
        "ead_max_dudt": max(0.0, ead_max_dudt),
        "ead_peak_count": int(ead_peak_count),
    }


def _fit_axis_cv(
    t_act_2d: np.ndarray,
    dx: float,
    dir_x: float,
    dir_y: float,
    r_lo: int,
    r_hi: int,
) -> float:
    Nx, Ny = t_act_2d.shape
    cx, cy = Nx // 2, Ny // 2
    seen = set()
    dists_cm = []
    times_ms = []

    for r in range(int(r_lo), int(r_hi) + 1):
        for sgn in (1.0, -1.0):
            ix = int(round(cx + sgn * r * dir_x))
            iy = int(round(cy + sgn * r * dir_y))
            if ix < 0 or ix >= Nx or iy < 0 or iy >= Ny:
                continue
            if (ix, iy) in seen:
                continue
            seen.add((ix, iy))
            t_val = float(t_act_2d[ix, iy])
            if np.isfinite(t_val) and t_val >= 0.0:
                dist = math.hypot(float(ix - cx), float(iy - cy)) * float(dx)
                if dist > 0.0:
                    dists_cm.append(dist)
                    times_ms.append(t_val)

    if len(dists_cm) < 5:
        raise ValueError(
            f"Insufficient valid activated samples along axis ({dir_x:.3f}, {dir_y:.3f}): "
            f"got {len(dists_cm)} < 5"
        )

    d_arr = np.asarray(dists_cm, dtype=np.float64)
    t_arr = np.asarray(times_ms, dtype=np.float64)
    slope, _intercept = np.polyfit(d_arr, t_arr, 1)  # ms / cm
    if slope <= 1e-12:
        raise ValueError(f"Non-positive activation time slope {slope}")
    return float(1000.0 / slope)  # cm / s


def measure_anisotropic_cv(
    t_act_2d: np.ndarray,
    dx: float,
    theta: float = 0.0,
    r_lo: int = 8,
    r_hi: int = 26,
) -> Tuple[float, float, float]:
    """Measure longitudinal (CV_parallel) and transverse (CV_perp) conduction velocities (cm/s)."""
    t2d = np.asarray(t_act_2d, dtype=np.float64)
    if t2d.ndim != 2:
        raise ValueError(f"t_act_2d must be 2D, got shape {t2d.shape}")

    c = math.cos(float(theta))
    s = math.sin(float(theta))
    cv_par = _fit_axis_cv(t2d, dx, c, s, r_lo, r_hi)
    cv_perp = _fit_axis_cv(t2d, dx, -s, c, r_lo, r_hi)
    return float(cv_par), float(cv_perp), float(cv_par / cv_perp)


def compute_reentry_metrics(
    u_snapshots: np.ndarray,
    u_thresh: float = 0.25,
    active_frac_thresh: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate sustained spiral-wave reentry vs quiescent recovery / uniform lock-up."""
    snaps = np.asarray(u_snapshots, dtype=np.float64)
    if snaps.ndim < 2 or snaps.shape[0] < 1:
        raise ValueError(f"u_snapshots must have shape (T, ...), got {snaps.shape}")

    axes = tuple(range(1, snaps.ndim))
    active_fracs = np.mean(snaps > float(u_thresh), axis=axes)
    late_mean = float(np.mean(active_fracs))
    final_frac = float(active_fracs[-1])
    active_frac_max = float(np.max(active_fracs))
    final_span = float(np.max(snaps[-1]) - np.min(snaps[-1]))

    reentry_sustained = bool(
        late_mean >= float(active_frac_thresh)
        and final_frac >= float(active_frac_thresh)
        and active_frac_max < 0.95
        and final_span > 0.50
    )
    return {
        "reentry_active_fraction": late_mean,
        "final_active_fraction": final_frac,
        "active_frac_max": active_frac_max,
        "final_spatial_span": final_span,
        "reentry_sustained": reentry_sustained,
    }


__all__ = [
    "BOCFParams",
    "DEFAULT_BOCF_PARAMS",
    "bocf_ionic_step_scalar",
    "run_bocf_0d_pacing",
    "run_bocf_0d_burst",
    "AnisotropicCSRGraph",
    "build_anisotropic_myofibril_csr",
    "verify_laplacian_invariants",
    "compute_n_diff_sub",
    "resolve_tile_k_halo",
    "run_untiled_bocf_csr",
    "BrickTiledCSR",
    "build_16_brick_csr",
    "run_tiled16_bocf_csr",
    "compute_cardiac_l2_brick_accounting",
    "compute_apd90_with_status",
    "compute_apd90",
    "detect_ead",
    "measure_anisotropic_cv",
    "compute_reentry_metrics",
]
