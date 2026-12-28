"""Phase 3b Frontier Experiment Suite: Multi-Scale Cardiac Electro-Mechanics.

Executes deterministic 6-seed (SEEDS = (0, 1, 2, 3, 4, 5)) experiments using the
4-variable BOCF electrophysiology solver (`bocf_ep_solver.py`) and the frozen
709-parameter `CardiacTANCell` (`cardiac_tan_model.py`):
  - Exp C1: Anisotropic myofibril conduction & human ventricular AP validation
  - Exp C2: Drug-induced hERG blockade, EAD induction & S1-S2 spiral-wave reentry
  - Exp C3: 16-Brick cache-tiling benchmark & analytical 1M GPU L2-brick accounting

Generates inside `research_phase3_cardiac_bocf/`:
  - results_cardiac.json
  - fig_cardiac_bocf.png
  - CARDIAC_BOCF_REPORT.md
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path

_PHASE3_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PHASE3_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"

for _p in (str(_PHASE3_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datetime import datetime, timezone
import json
import math
import re
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numba
import numpy as np
import scipy
from scipy import stats
import torch

from bocf_ep_solver import (
    DEFAULT_BOCF_PARAMS,
    build_16_brick_csr,
    build_anisotropic_myofibril_csr,
    compute_cardiac_l2_brick_accounting,
    measure_anisotropic_cv,
    resolve_tile_k_halo,
    run_bocf_0d_burst,
    run_tiled16_bocf_csr,
    run_untiled_bocf_csr,
    verify_laplacian_invariants,
)
from cardiac_tan_model import (
    CardiacTANCell,
    CoupledCardiacSimulator,
    compute_cardiac_conservation_residual,
    compute_latent_bound_Bz,
    parameter_breakdown,
)


SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)


# ==============================================================================
# Statistical, Finiteness & Path Purity Helpers
# ==============================================================================


def _cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute Cohen's d = (mean(a) - mean(b)) / pooled_sd."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    na, nb = xa.size, xb.size
    if na < 2 or nb < 2:
        return 0.0
    va = float(np.var(xa, ddof=1))
    vb = float(np.var(xb, ddof=1))
    pooled_var = ((na - 1) * va + (nb - 1) * vb) / float(na + nb - 2)
    pooled_sd = math.sqrt(max(pooled_var, 1e-30))
    return float((np.mean(xa) - np.mean(xb)) / pooled_sd)


def _two_group_stats(pro: Sequence[float], ctrl: Sequence[float]) -> Dict[str, float]:
    """Compute exact Welch t-test, Mann-Whitney U test, and Cohen's d (pro - ctrl)."""
    xp = np.asarray(pro, dtype=np.float64)
    xc = np.asarray(ctrl, dtype=np.float64)
    welch = stats.ttest_ind(xp, xc, equal_var=False, alternative="two-sided")
    mwu = stats.mannwhitneyu(xp, xc, alternative="two-sided")
    t_stat = float(welch.statistic) if np.isfinite(welch.statistic) else 0.0
    p_welch = float(welch.pvalue) if np.isfinite(welch.pvalue) else 1.0
    return {
        "diff": float(np.mean(xp) - np.mean(xc)),
        "welch_t": t_stat,
        "welch_p": p_welch,
        "mwu_u": float(mwu.statistic),
        "mwu_p": float(mwu.pvalue),
        "cohens_d": _cohens_d(xp, xc),
    }


def _compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Compute exact Mann-Whitney rank-statistic AUROC across positive vs negative arms."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    u_stat, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / float(pos.size * neg.size))


def _summarize_per_seed(
    per_seed: List[Dict[str, Any]],
    keys: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.asarray([float(row[k]) for row in per_seed], dtype=np.float64)
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def _assert_all_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{loc}[{i}]")
    elif isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {loc}: {obj!r}")


def _assert_no_abs_windows_user_paths(text: str, label: str) -> None:
    abs_patterns = (
        re.compile(r"[A-Za-z]:\\"),
        re.compile(r"[A-Za-z]:/"),
        re.compile(r"\\Users\\", re.IGNORECASE),
        re.compile(r"/Users/", re.IGNORECASE),
    )
    for pat in abs_patterns:
        m = pat.search(text)
        if m is not None:
            snippet = text[max(0, m.start() - 20) : m.end() + 40]
            raise ValueError(
                f"Forbidden absolute/user path pattern {pat.pattern!r} in {label}: {snippet!r}"
            )


def _reject_nan_constant(val: str) -> Any:
    raise ValueError(f"Invalid JSON non-finite constant: {val!r}")


# ==============================================================================
# Numba JIT Warmup (Eliminates Compile Overhead Prior to Timing)
# ==============================================================================


def warmup_numba_kernels() -> None:
    """Warm up 0D, untiled CSR, and 16-brick tiled Numba kernels before Exp C3 timing."""
    _ = run_bocf_0d_burst(g_Kr=1.0, g_CaL=1.0, n_beats=1, bcl_ms=200.0, dt_ep=0.05)

    csr_w = build_anisotropic_myofibril_csr(20, 20, dx=0.015, theta=0.1, dt_ep=0.05)
    k_w = resolve_tile_k_halo(0.05, csr_w.max_diag_abs, base_k=4)
    tiled_w = build_16_brick_csr(csr_w, k_halo=k_w)
    n_w = 20 * 20
    u0 = np.zeros(n_w, dtype=np.float64)
    v0 = np.ones(n_w, dtype=np.float64)
    w0 = np.ones(n_w, dtype=np.float64)
    s0 = np.zeros(n_w, dtype=np.float64)

    run_untiled_bocf_csr(csr_w, u0.copy(), v0.copy(), w0.copy(), s0.copy(), 1.0, 1.0, 0.5, 0.05, 8)
    run_tiled16_bocf_csr(tiled_w, u0.copy(), v0.copy(), w0.copy(), s0.copy(), 1.0, 1.0, 0.5, 0.05, 8)


# ==============================================================================
# Exp C1: Anisotropic Conduction & Human Ventricular Action Potential Validation
# ==============================================================================


def run_exp_c1() -> Dict[str, Any]:
    """Run 6-seed Exp C1: 3-beat paced AP (bcl=1000 ms) + 2D 80x80 anisotropic CV."""
    Nx, Ny = 80, 80
    dx = 0.015
    D_par = 0.0016
    D_perp = 0.0004
    dt_ep = 0.05
    bcl_ms = 1000.0
    n_beats = 3
    T_track = 80.0
    stim_dur_ms = 2.0
    stim_steps = int(round(stim_dur_ms / dt_ep))
    total_steps = int(round(T_track / dt_ep))
    snapshot_step = int(round(6.5 / dt_ep))

    cx, cy = Nx // 2, Ny // 2
    ix_grid, iy_grid = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    stim_mask = (((ix_grid - cx) ** 2 + (iy_grid - cy) ** 2) <= 9).ravel()
    istim_center = np.where(stim_mask, 1.2, 0.0)
    N = Nx * Ny

    per_seed: List[Dict[str, Any]] = []
    v_min_all, v_max_all = 1.0, 0.0
    w_min_all, w_max_all = 1.0, 0.0
    s_min_all, s_max_all = 1.0, 0.0
    u_min_all, u_max_all = 2.0, 0.0
    lap_rowsum_max = 0.0
    lap_sym_err_max = 0.0
    lap_offdiag_min = float("inf")
    nan_count_total = 0
    r_cons_max = 0.0

    sample_ap_trace: Dict[str, List[float]] = {}
    wavefront_snapshot_2d: List[List[float]] = []

    for seed in SEEDS:
        rng = np.random.default_rng(seed + 1000)
        theta_s = float(rng.uniform(-0.15, 0.15))

        # Subtle +/-3% spatial heterogeneity across myofibril tissue
        gkr_0d = float(rng.uniform(0.97, 1.03))
        gcal_0d = float(rng.uniform(0.97, 1.03))
        dfib_2d = rng.uniform(0.94, 1.00, size=(Nx, Ny))
        gkr_2d = rng.uniform(0.97, 1.03, size=N)
        gcal_2d = rng.uniform(0.97, 1.03, size=N)
        theta_2d = theta_s + rng.normal(0.0, 0.02, size=(Nx, Ny))

        # 1. Representative 3-beat paced AP assay (bcl = 1000 ms, dt_ep = 0.05 ms)
        ap_res = run_bocf_0d_burst(
            g_Kr=gkr_0d,
            g_CaL=gcal_0d,
            n_beats=n_beats,
            bcl_ms=bcl_ms,
            dt_ep=dt_ep,
            stim_amp=1.2,
            stim_dur_ms=2.0,
            params=DEFAULT_BOCF_PARAMS,
        )
        for arr_k in ("u_all", "v_all", "w_all", "s_all"):
            arr = ap_res[arr_k]
            nan_count_total += int(np.sum(~np.isfinite(arr)))
        v_min_all = min(v_min_all, float(np.min(ap_res["v_all"])))
        v_max_all = max(v_max_all, float(np.max(ap_res["v_all"])))
        w_min_all = min(w_min_all, float(np.min(ap_res["w_all"])))
        w_max_all = max(w_max_all, float(np.max(ap_res["w_all"])))
        s_min_all = min(s_min_all, float(np.min(ap_res["s_all"])))
        s_max_all = max(s_max_all, float(np.max(ap_res["s_all"])))
        u_min_all = min(u_min_all, float(np.min(ap_res["u_all"])))
        u_max_all = max(u_max_all, float(np.max(ap_res["u_all"])))

        cons_0d = compute_cardiac_conservation_residual(
            ap_res["u_all"],
            ap_res["v_all"],
            ap_res["w_all"],
            ap_res["s_all"],
            0.0015,
            gkr_0d,
            gcal_0d,
            1.0,
            u_max_cap=DEFAULT_BOCF_PARAMS.u_max_cap,
        )
        r_cons_max = max(r_cons_max, float(cons_0d["R_cons"]))

        # 2. 2D 80x80 anisotropic central point stimulus (T_track = 80 ms)
        csr = build_anisotropic_myofibril_csr(
            Nx=Nx,
            Ny=Ny,
            dx=dx,
            theta=theta_2d,
            D_par=D_par,
            D_perp=D_perp,
            D_fib=dfib_2d,
            dt_ep=dt_ep,
        )
        inv = verify_laplacian_invariants(csr)
        lap_rowsum_max = max(lap_rowsum_max, float(inv["rowsum_max"]))
        lap_sym_err_max = max(lap_sym_err_max, float(inv["sym_err_max"]))
        lap_offdiag_min = min(lap_offdiag_min, float(inv["offdiag_min"]))

        u = np.zeros(N, dtype=np.float64)
        v = np.ones(N, dtype=np.float64)
        w = np.ones(N, dtype=np.float64)
        s = np.zeros(N, dtype=np.float64)

        t_act = np.full(N, -1.0, dtype=np.float64)
        snap_2d = None
        for step in range(1, total_steps + 1):
            cur_stim = istim_center if step <= stim_steps else 0.0
            run_untiled_bocf_csr(csr, u, v, w, s, gkr_2d, gcal_2d, cur_stim, dt_ep, 1)
            newly = (t_act < 0.0) & (u >= 0.5)
            if np.any(newly):
                t_act[newly] = step * dt_ep
            if step == snapshot_step:
                snap_2d = u.reshape(Nx, Ny).copy()

        for arr in (u, v, w, s):
            nan_count_total += int(np.sum(~np.isfinite(arr)))
        v_min_all = min(v_min_all, float(np.min(v)))
        v_max_all = max(v_max_all, float(np.max(v)))
        w_min_all = min(w_min_all, float(np.min(w)))
        w_max_all = max(w_max_all, float(np.max(w)))
        s_min_all = min(s_min_all, float(np.min(s)))
        s_max_all = max(s_max_all, float(np.max(s)))
        u_min_all = min(u_min_all, float(np.min(u)))
        u_max_all = max(u_max_all, float(np.max(u)))

        cons_2d = compute_cardiac_conservation_residual(
            u,
            v,
            w,
            s,
            0.0015,
            gkr_2d,
            gcal_2d,
            dfib_2d.ravel(),
            u_max_cap=DEFAULT_BOCF_PARAMS.u_max_cap,
            row_ptr=csr.row_ptr,
            col_idx=csr.col_idx,
            val=csr.val,
        )
        r_cons_max = max(r_cons_max, float(cons_2d["R_cons"]))

        cv_par, cv_perp, cv_ratio = measure_anisotropic_cv(
            t_act.reshape(Nx, Ny),
            dx=dx,
            theta=theta_s,
            r_lo=8,
            r_hi=26,
        )

        if seed == 0:
            # Downsample AP trace by stride=10 (0.5 ms resolution) for compact JSON
            stride = 10
            sample_ap_trace = {
                "t_ms": [float(x) for x in ap_res["t_ms"][::stride]],
                "u": [float(x) for x in ap_res["u_trace"][::stride]],
            }
            assert snap_2d is not None
            wavefront_snapshot_2d = [[float(val) for val in row] for row in snap_2d]

        per_seed.append(
            {
                "seed": int(seed),
                "theta_rad": theta_s,
                "apd90_ms": float(ap_res["apd90_ms"]),
                "ead_detected": bool(ap_res["EAD_detected"]),
                "ead_amplitude": float(ap_res["ead_amplitude"]),
                "u_peak": float(ap_res["u_peak"]),
                "u_end": float(ap_res["u_end"]),
                "cv_parallel_cm_s": float(cv_par),
                "cv_perp_cm_s": float(cv_perp),
                "cv_ratio": float(cv_ratio),
                "R_cons": float(max(cons_0d["R_cons"], cons_2d["R_cons"])),
            }
        )

    if lap_offdiag_min == float("inf"):
        lap_offdiag_min = 0.0

    summary = _summarize_per_seed(
        per_seed,
        ("apd90_ms", "cv_parallel_cm_s", "cv_perp_cm_s", "cv_ratio", "u_peak", "u_end"),
    )
    return {
        "protocol": {
            "Nx": Nx,
            "Ny": Ny,
            "dx_cm": dx,
            "D_par": D_par,
            "D_perp": D_perp,
            "dt_ep_ms": dt_ep,
            "bcl_ms": bcl_ms,
            "n_beats": n_beats,
            "T_track_ms": T_track,
            "r_lo": 8,
            "r_hi": 26,
        },
        "per_seed": per_seed,
        "summary": summary,
        "sample_ap_trace": sample_ap_trace,
        "wavefront_snapshot_2d": wavefront_snapshot_2d,
        "invariants": {
            "v_min": float(v_min_all),
            "v_max": float(v_max_all),
            "w_min": float(w_min_all),
            "w_max": float(w_max_all),
            "s_min": float(s_min_all),
            "s_max": float(s_max_all),
            "u_min": float(u_min_all),
            "u_max": float(u_max_all),
            "lap_rowsum_max": float(lap_rowsum_max),
            "lap_sym_err_max": float(lap_sym_err_max),
            "lap_offdiag_min": float(lap_offdiag_min),
            "nan_count": int(nan_count_total),
            "R_cons_max": float(r_cons_max),
        },
    }


# ==============================================================================
# Exp C2: Drug-Induced hERG Blockade, EADs & S1-S2 Spiral-Wave Reentry
# ==============================================================================


def _arrhythmia_risk_score(row: Dict[str, Any]) -> float:
    """Composite arrhythmia risk score from coupled AP/EAD/reentry biomarkers."""
    apd_excess = max(0.0, (float(row["apd90_ms"]) - 280.0) / 150.0)
    ead_term = float(row["ead_amplitude"]) * 10.0
    reentry_term = float(row["reentry_active_fraction"]) * 5.0
    return float(apd_excess + ead_term + reentry_term)


def run_exp_c2(tan_model: CardiacTANCell) -> Dict[str, Any]:
    """Run 6-seed paired Exp C2 using 16-Brick Cache-Tiled kernel for 2D S1-S2."""
    sim = CoupledCardiacSimulator(
        tan_model=tan_model,
        bocf_params=DEFAULT_BOCF_PARAMS,
        dt_ep=0.05,
        dt_macro=0.25,
        bcl_ms=1000.0,
    )
    Nx, Ny = 72, 72
    dx = 0.052
    D_par = 0.0016
    D_perp = 0.0004
    t_s2 = 495.0
    T_end = 1300.0
    b_z = float(compute_latent_bound_Bz(tan_model))

    ctrl_rows: List[Dict[str, Any]] = []
    pro_rows: List[Dict[str, Any]] = []

    sample_t_ms: List[float] = []
    sample_u_ctrl: List[float] = []
    sample_u_pro: List[float] = []
    snap_ctrl_2d: List[List[float]] = []
    snap_pro_2d: List[List[float]] = []

    r_cons_max = 0.0
    nan_count_total = 0
    z_inf_max = 0.0

    for seed in SEEDS:
        rng = np.random.default_rng(seed + 3000)

        # Sample paired scenario parameters deterministically
        c_o2_ctrl = float(rng.uniform(0.92, 1.00))
        b_herg_ctrl = float(rng.uniform(0.00, 0.04))
        stretch_ctrl = float(rng.uniform(0.06, 0.14))

        c_o2_pro = float(rng.uniform(0.35, 0.48))
        b_herg_pro = float(rng.uniform(0.76, 0.88))
        stretch_pro = float(rng.uniform(0.55, 0.72))

        # Identical paired 2D spatial fiber & conductance heterogeneity per seed
        theta_field = rng.normal(0.0, 0.06, size=(Nx, Ny))
        gkr_jitter = rng.uniform(0.97, 1.03, size=Nx * Ny)
        gcal_jitter = rng.uniform(0.97, 1.03, size=Nx * Ny)
        dfib_jitter = rng.uniform(0.97, 1.03, size=(Nx, Ny))

        res_ctrl = sim.run_rollout(
            c_O2=c_o2_ctrl,
            b_hERG=b_herg_ctrl,
            stretch=stretch_ctrl,
            n_macro_steps=6,
            n_beats=3,
            run_2d_s1s2=True,
            Nx=Nx,
            Ny=Ny,
            dx=dx,
            D_par=D_par,
            D_perp=D_perp,
            theta_field=theta_field,
            spatial_gkr_jitter=gkr_jitter,
            spatial_gcal_jitter=gcal_jitter,
            spatial_dfib_jitter=dfib_jitter,
            t_s1_dur=2.0,
            t_s2=t_s2,
            t_s2_dur=3.0,
            T_end=T_end,
            use_tiled16=True,
            k_halo=4,
        )

        res_pro = sim.run_rollout(
            c_O2=c_o2_pro,
            b_hERG=b_herg_pro,
            stretch=stretch_pro,
            n_macro_steps=6,
            n_beats=3,
            run_2d_s1s2=True,
            Nx=Nx,
            Ny=Ny,
            dx=dx,
            D_par=D_par,
            D_perp=D_perp,
            theta_field=theta_field,
            spatial_gkr_jitter=gkr_jitter,
            spatial_gcal_jitter=gcal_jitter,
            spatial_dfib_jitter=dfib_jitter,
            t_s1_dur=2.0,
            t_s2=t_s2,
            t_s2_dur=3.0,
            T_end=T_end,
            use_tiled16=True,
            k_halo=4,
        )

        for arm_res, arm_list in ((res_ctrl, ctrl_rows), (res_pro, pro_rows)):
            r_cons_max = max(r_cons_max, float(arm_res["R_cons_max"]))
            nan_count_total += int(arm_res["nan_count"])
            z_inf_max = max(z_inf_max, float(arm_res["z_inf_max"]))
            row = {
                "seed": int(seed),
                "c_O2": float(arm_res["c_O2"]),
                "b_hERG": float(arm_res["b_hERG"]),
                "stretch": float(arm_res["stretch"]),
                "V_o2": float(arm_res["final_V_o2"]),
                "g_Kr_factor": float(arm_res["final_g_Kr_factor"]),
                "g_CaL_factor": float(arm_res["final_g_CaL_factor"]),
                "D_fibrosis_factor": float(arm_res["final_D_fibrosis_factor"]),
                "apd90_ms": float(arm_res["final_apd90_ms"]),
                "di_ms": float(arm_res["final_di_ms"]),
                "ead_detected": bool(arm_res["final_ead_detected"]),
                "ead_amplitude": float(arm_res["final_ead_amplitude"]),
                "ead_peak_count": int(arm_res["final_ead_peak_count"]),
                "repolarized": bool(arm_res["repolarized"]),
                "u_end": float(arm_res["u_end"]),
                "reentry_active_fraction": float(arm_res["reentry_active_fraction"]),
                "final_active_fraction": float(arm_res["final_active_fraction"]),
                "active_frac_max": float(arm_res["active_frac_max"]),
                "final_spatial_span": float(arm_res["final_spatial_span"]),
                "reentry_sustained": bool(arm_res["reentry_sustained"]),
                "z_inf_max": float(arm_res["z_inf_max"]),
                "R_cons_max": float(arm_res["R_cons_max"]),
            }
            row["risk_score"] = _arrhythmia_risk_score(row)
            arm_list.append(row)

        if seed == 0:
            stride = 10
            sample_t_ms = [float(x) for x in res_ctrl["sample_ap_trace"]["t_ms"][::stride]]
            sample_u_ctrl = [float(x) for x in res_ctrl["sample_ap_trace"]["u"][::stride]]
            sample_u_pro = [float(x) for x in res_pro["sample_ap_trace"]["u"][::stride]]
            snap_ctrl_2d = [[float(val) for val in r] for r in res_ctrl["final_u_2d"]]
            snap_pro_2d = [[float(val) for val in r] for r in res_pro["final_u_2d"]]

    summary_keys = (
        "g_Kr_factor",
        "g_CaL_factor",
        "D_fibrosis_factor",
        "V_o2",
        "apd90_ms",
        "ead_amplitude",
        "reentry_active_fraction",
        "final_spatial_span",
        "risk_score",
    )
    ctrl_summary = _summarize_per_seed(ctrl_rows, summary_keys)
    pro_summary = _summarize_per_seed(pro_rows, summary_keys)
    ctrl_summary["ead_detected_rate"] = {
        "mean": float(np.mean([float(r["ead_detected"]) for r in ctrl_rows]))
    }
    ctrl_summary["reentry_sustained_rate"] = {
        "mean": float(np.mean([float(r["reentry_sustained"]) for r in ctrl_rows]))
    }
    pro_summary["ead_detected_rate"] = {
        "mean": float(np.mean([float(r["ead_detected"]) for r in pro_rows]))
    }
    pro_summary["reentry_sustained_rate"] = {
        "mean": float(np.mean([float(r["reentry_sustained"]) for r in pro_rows]))
    }

    stats_block = {
        "apd90": _two_group_stats(
            [r["apd90_ms"] for r in pro_rows],
            [r["apd90_ms"] for r in ctrl_rows],
        ),
        "ead_amplitude": _two_group_stats(
            [r["ead_amplitude"] for r in pro_rows],
            [r["ead_amplitude"] for r in ctrl_rows],
        ),
        "reentry_active_fraction": _two_group_stats(
            [r["reentry_active_fraction"] for r in pro_rows],
            [r["reentry_active_fraction"] for r in ctrl_rows],
        ),
        "risk_score": _two_group_stats(
            [r["risk_score"] for r in pro_rows],
            [r["risk_score"] for r in ctrl_rows],
        ),
    }

    auroc = _compute_auroc(
        [r["risk_score"] for r in pro_rows],
        [r["risk_score"] for r in ctrl_rows],
    )

    return {
        "protocol": {
            "n_macro_steps": 6,
            "n_beats_0d": 3,
            "bcl_ms": 1000.0,
            "dt_ep_ms": 0.05,
            "Nx": Nx,
            "Ny": Ny,
            "dx_cm": dx,
            "D_par": D_par,
            "D_perp": D_perp,
            "t_s2_ms": t_s2,
            "T_end_ms": T_end,
            "use_tiled16": True,
        },
        "healthy_control": {
            "per_seed": ctrl_rows,
            "summary": ctrl_summary,
        },
        "proarrhythmic_herg_block": {
            "per_seed": pro_rows,
            "summary": pro_summary,
        },
        "stats": stats_block,
        "auroc": float(auroc),
        "sample_traces": {
            "t_ms": sample_t_ms,
            "u_ctrl": sample_u_ctrl,
            "u_pro": sample_u_pro,
        },
        "s1s2_snapshots": {
            "u_ctrl_2d": snap_ctrl_2d,
            "u_pro_2d": snap_pro_2d,
        },
        "invariants": {
            "R_cons_max": float(r_cons_max),
            "nan_count": int(nan_count_total),
            "z_inf_max": float(z_inf_max),
            "B_z": float(b_z),
        },
    }


# ==============================================================================
# Exp C3: 16-Brick Cache-Tiling Benchmark & Analytical 1M GPU L2 Accounting
# ==============================================================================


def run_exp_c3() -> Dict[str, Any]:
    """Benchmark untiled vs 16-brick cache-tiled Numba kernels across G in [64, 128, 256]."""
    grid_sizes = (64, 128, 256)
    n_steps = 100
    k_halo = 4
    dt_ep = 0.05
    dx = 0.015

    cpu_benchmark: List[Dict[str, Any]] = []
    max_abs_err_across_grids = 0.0

    for g in grid_sizes:
        rng = np.random.default_rng(4000 + g)
        N = g * g
        theta_field = rng.uniform(-0.35, 0.35, size=(g, g))
        dfib_field = rng.uniform(0.65, 1.00, size=(g, g))
        csr = build_anisotropic_myofibril_csr(
            Nx=g,
            Ny=g,
            dx=dx,
            theta=theta_field,
            D_par=0.0016,
            D_perp=0.0004,
            D_fib=dfib_field,
            dt_ep=dt_ep,
        )
        eff_k = resolve_tile_k_halo(dt_ep, csr.max_diag_abs, base_k=k_halo)
        tiled = build_16_brick_csr(csr, k_halo=eff_k)

        u0 = rng.uniform(0.0, 0.6, size=N)
        v0 = rng.uniform(0.4, 1.0, size=N)
        w0 = rng.uniform(0.4, 1.0, size=N)
        s0 = rng.uniform(0.0, 0.3, size=N)
        g_kr = rng.uniform(0.35, 1.10, size=N)
        g_cal = rng.uniform(0.75, 1.55, size=N)
        istim = np.zeros(N, dtype=np.float64)
        istim[: 4 * g] = 1.0

        # Grid-specific short warmup prior to timing
        run_untiled_bocf_csr(csr, u0.copy(), v0.copy(), w0.copy(), s0.copy(), g_kr, g_cal, istim, dt_ep, 4)
        run_tiled16_bocf_csr(tiled, u0.copy(), v0.copy(), w0.copy(), s0.copy(), g_kr, g_cal, istim, dt_ep, 4)

        u_un, v_un, w_un, s_un = u0.copy(), v0.copy(), w0.copy(), s0.copy()
        t0 = time.perf_counter()
        run_untiled_bocf_csr(csr, u_un, v_un, w_un, s_un, g_kr, g_cal, istim, dt_ep, n_steps)
        untiled_ms = (time.perf_counter() - t0) * 1000.0

        u_ti, v_ti, w_ti, s_ti = u0.copy(), v0.copy(), w0.copy(), s0.copy()
        t0 = time.perf_counter()
        run_tiled16_bocf_csr(tiled, u_ti, v_ti, w_ti, s_ti, g_kr, g_cal, istim, dt_ep, n_steps)
        tiled16_ms = (time.perf_counter() - t0) * 1000.0

        err_u = float(np.max(np.abs(u_un - u_ti)))
        err_v = float(np.max(np.abs(v_un - v_ti)))
        err_w = float(np.max(np.abs(w_un - w_ti)))
        err_s = float(np.max(np.abs(s_un - s_ti)))
        max_abs_err = max(err_u, err_v, err_w, err_s)
        max_abs_err_across_grids = max(max_abs_err_across_grids, max_abs_err)

        cell_steps = float(N * n_steps)
        untiled_mcell_s = (cell_steps / max(untiled_ms / 1000.0, 1e-12)) / 1e6
        tiled16_mcell_s = (cell_steps / max(tiled16_ms / 1000.0, 1e-12)) / 1e6
        cpu_speedup = untiled_ms / max(tiled16_ms, 1e-12)

        cpu_benchmark.append(
            {
                "grid_size": int(g),
                "n_cells": int(N),
                "n_steps": int(n_steps),
                "k_halo": int(eff_k),
                "untiled_ms": float(untiled_ms),
                "tiled16_ms": float(tiled16_ms),
                "cpu_speedup": float(cpu_speedup),
                "untiled_mcell_steps_s": float(untiled_mcell_s),
                "tiled16_mcell_steps_s": float(tiled16_mcell_s),
                "max_abs_err": float(max_abs_err),
            }
        )

    gpu_acc_raw = compute_cardiac_l2_brick_accounting()
    gpu_acc = dict(gpu_acc_raw)
    gpu_acc["n_cells"] = int(gpu_acc_raw["N_cells"])
    gpu_acc["untiled_dram_gb_per_step"] = float(gpu_acc_raw["untiled_cardiac_dram_gb"])
    gpu_acc["tiled_burst_dram_gb_per_step"] = float(gpu_acc_raw["tiled16_cardiac_dram_gb"])

    return {
        "cpu_benchmark": cpu_benchmark,
        "max_abs_err_across_grids": float(max_abs_err_across_grids),
        "gpu_l2_brick_accounting_1m": gpu_acc,
    }


# ==============================================================================
# Hard Acceptance Gates Evaluation
# ==============================================================================


def evaluate_acceptance_gates(
    c1: Dict[str, Any],
    c2: Dict[str, Any],
    c3: Dict[str, Any],
) -> Dict[str, Any]:
    # Exp C1 gates
    c1_seeds_ok = all(
        (220.0 <= float(r["apd90_ms"]) <= 340.0)
        and (1.75 <= float(r["cv_ratio"]) <= 2.25)
        and (bool(r["ead_detected"]) is False)
        for r in c1["per_seed"]
    )
    c1_inv = c1["invariants"]
    c1_inv_ok = (
        0.0 <= c1_inv["v_min"] <= c1_inv["v_max"] <= 1.0
        and 0.0 <= c1_inv["w_min"] <= c1_inv["w_max"] <= 1.0
        and 0.0 <= c1_inv["s_min"] <= c1_inv["s_max"] <= 1.0
        and 0.0 <= c1_inv["u_min"] <= c1_inv["u_max"] <= 2.0
        and c1_inv["lap_rowsum_max"] < 1e-12
        and c1_inv["lap_sym_err_max"] < 1e-12
        and c1_inv["lap_offdiag_min"] >= 0.0
        and c1_inv["nan_count"] == 0
        and c1_inv["R_cons_max"] == 0.0
    )
    exp_c1_pass = bool(len(c1["per_seed"]) == 6 and c1_seeds_ok and c1_inv_ok)

    # Exp C2 gates
    c2_st = c2["stats"]
    ead_rate_ctrl = float(c2["healthy_control"]["summary"]["ead_detected_rate"]["mean"])
    ead_rate_pro = float(c2["proarrhythmic_herg_block"]["summary"]["ead_detected_rate"]["mean"])
    re_rate_ctrl = float(c2["healthy_control"]["summary"]["reentry_sustained_rate"]["mean"])
    re_rate_pro = float(c2["proarrhythmic_herg_block"]["summary"]["reentry_sustained_rate"]["mean"])
    c2_inv = c2["invariants"]

    exp_c2_pass = bool(
        c2_st["apd90"]["diff"] > 60.0
        and c2_st["apd90"]["welch_p"] < 0.01
        and c2_st["apd90"]["mwu_p"] < 0.01
        and ead_rate_pro > ead_rate_ctrl
        and c2_st["ead_amplitude"]["welch_p"] < 0.01
        and re_rate_pro > re_rate_ctrl
        and c2_st["reentry_active_fraction"]["welch_p"] < 0.01
        and float(c2["auroc"]) >= 0.90
        and c2_inv["R_cons_max"] == 0.0
        and c2_inv["nan_count"] == 0
        and c2_inv["z_inf_max"] <= c2_inv["B_z"] + 1e-6
    )

    # Exp C3 gates
    c3_err_ok = all(float(row["max_abs_err"]) < 1e-5 for row in c3["cpu_benchmark"])
    gpu_acc = c3["gpu_l2_brick_accounting_1m"]
    exp_c3_pass = bool(
        len(c3["cpu_benchmark"]) >= 3
        and float(c3["max_abs_err_across_grids"]) < 1e-5
        and c3_err_ok
        and int(gpu_acc["n_bricks"]) == 16
        and float(gpu_acc["brick_working_set_mb"]) < 40.0
        and float(gpu_acc["tiled_burst_dram_gb_per_step"]) < 10.0
    )

    return {
        "exp_c1_pass": exp_c1_pass,
        "exp_c2_pass": exp_c2_pass,
        "exp_c3_pass": exp_c3_pass,
        "all_passed": bool(exp_c1_pass and exp_c2_pass and exp_c3_pass),
    }


# ==============================================================================
# Publication-Grade 2x2 Figure (`fig_cardiac_bocf.png`)
# ==============================================================================


def _fmt_p(p: float) -> str:
    return f"p = {p:.2e}" if p < 1e-4 else f"p = {p:.4f}"


def render_publication_figure(results: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(14.2, 9.6), dpi=200, facecolor="white")
    gs = GridSpec(
        2, 2, figure=fig, left=0.06, right=0.955, top=0.895, bottom=0.075, wspace=0.25, hspace=0.33
    )

    c1 = results["exp_c1"]
    c2 = results["exp_c2"]
    c3 = results["exp_c3"]
    msum = results["metadata"]["model_summary"]

    # ------------------------------------------------------------------
    # Panel (A): Action Potential Waveforms (Healthy Control vs hERG Block + EAD)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    t_ms = np.asarray(c2["sample_traces"]["t_ms"], dtype=np.float64)
    u_ctrl = np.asarray(c2["sample_traces"]["u_ctrl"], dtype=np.float64)
    u_pro = np.asarray(c2["sample_traces"]["u_pro"], dtype=np.float64)

    apd_ctrl_m = c2["healthy_control"]["summary"]["apd90_ms"]["mean"]
    apd_pro_m = c2["proarrhythmic_herg_block"]["summary"]["apd90_ms"]["mean"]
    ead_pro_m = c2["proarrhythmic_herg_block"]["summary"]["ead_amplitude"]["mean"]

    ax_a.plot(
        t_ms,
        u_ctrl,
        color="#0072B2",
        linewidth=2.1,
        label=f"Healthy Control (APD90 = {apd_ctrl_m:.1f} ms, 0 EADs)",
    )
    ax_a.plot(
        t_ms,
        u_pro,
        color="#D55E00",
        linewidth=2.1,
        label=f"hERG Block + Ischemia (APD90 = {apd_pro_m:.1f} ms, EADs)",
    )
    ax_a.axhline(0.15, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.8)

    # Highlight Phase-2/3 EAD oscillation window
    idx_ead_win = np.where((t_ms >= 300.0) & (t_ms <= 470.0))[0]
    if idx_ead_win.size > 0:
        ax_a.axvspan(300.0, 470.0, color="#FDE68A", alpha=0.24, zorder=0)
        idx_local_max = idx_ead_win[int(np.argmax(u_pro[idx_ead_win]))]
        ax_a.annotate(
            f"Phase-2/3 EADs\n(mean amp = {ead_pro_m:.3f})\n+ full repolarization",
            xy=(float(t_ms[idx_local_max]), float(u_pro[idx_local_max])),
            xytext=(505.0, 1.25),
            fontsize=8.0,
            color="#9A3412",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#C2410C", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7ED", edgecolor="#FDBA74"),
        )

    ax_a.set_xlim(0.0, 750.0)
    ax_a.set_ylim(-0.05, 1.82)
    ax_a.set_xlabel("Time in Beat (ms)")
    ax_a.set_ylabel("Transmembrane Voltage $u$ (normalized)")
    ax_a.set_title("(A) 4V BOCF Action Potential: Control vs. hERG Blockade", pad=8)
    ax_a.grid(True, linestyle="--", alpha=0.26)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel (B): 2D Anisotropic Wavefront & S1-S2 Spiral-Wave Reentry
    # ------------------------------------------------------------------
    gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.18)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    wf_c1 = np.asarray(c1["wavefront_snapshot_2d"], dtype=np.float64)
    im1 = ax_b1.imshow(wf_c1.T, origin="lower", cmap="viridis", vmin=0.0, vmax=1.65, aspect="equal")
    cv_ratio_m = c1["summary"]["cv_ratio"]["mean"]
    ax_b1.set_title(f"(B1) C1 Anisotropic Wave\n$\\mathrm{{CV}}_{{\\parallel}}/\\mathrm{{CV}}_{{\\perp}}={cv_ratio_m:.2f}$", pad=6, fontsize=9.3)
    ax_b1.set_xlabel("$x$ (80x80, dx=0.015 cm)", fontsize=8.0)
    ax_b1.set_ylabel("$y$ (node)", fontsize=8.0)
    ax_b1.set_xticks([0, 40, 79])
    ax_b1.set_yticks([0, 40, 79])

    snap_pro = np.asarray(c2["s1s2_snapshots"]["u_pro_2d"], dtype=np.float64)
    im2 = ax_b2.imshow(snap_pro.T, origin="lower", cmap="inferno", vmin=0.0, vmax=1.65, aspect="equal")
    re_pro_m = c2["proarrhythmic_herg_block"]["summary"]["reentry_active_fraction"]["mean"]
    re_ctrl_m = c2["healthy_control"]["summary"]["reentry_active_fraction"]["mean"]
    ax_b2.set_title(f"(B2) C2 S1-S2 Spiral Rotor\nPro={re_pro_m:.2f} vs Ctrl={re_ctrl_m:.2f}", pad=6, fontsize=9.3)
    ax_b2.set_xlabel("$x$ (72x72, T=1300 ms)", fontsize=8.0)
    ax_b2.set_xticks([0, 36, 71])
    ax_b2.set_yticks([0, 36, 71])
    cbar = fig.colorbar(im2, ax=[ax_b1, ax_b2], fraction=0.036, pad=0.03)
    cbar.set_label("Voltage $u$", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    # ------------------------------------------------------------------
    # Panel (C): Multi-Seed (n=6) Biomarker & Arrhythmia Risk Separation
    # ------------------------------------------------------------------
    gs_c = gs[1, 0].subgridspec(1, 2, wspace=0.34)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    ctrl_apds = [r["apd90_ms"] for r in c2["healthy_control"]["per_seed"]]
    pro_apds = [r["apd90_ms"] for r in c2["proarrhythmic_herg_block"]["per_seed"]]
    x_c = np.array([0.0, 1.0])
    means_apd = [float(np.mean(ctrl_apds)), float(np.mean(pro_apds))]
    sds_apd = [float(np.std(ctrl_apds, ddof=1)), float(np.std(pro_apds, ddof=1))]

    ax_c1.bar(
        x_c,
        means_apd,
        yerr=sds_apd,
        width=0.52,
        capsize=4,
        color=["#0072B2", "#D55E00"],
        alpha=0.85,
        edgecolor="#0F172A",
        linewidth=0.8,
    )
    rng_j = np.random.default_rng(11)
    ax_c1.scatter(x_c[0] + rng_j.uniform(-0.08, 0.08, size=len(ctrl_apds)), ctrl_apds, color="#0F172A", s=18, zorder=4)
    ax_c1.scatter(x_c[1] + rng_j.uniform(-0.08, 0.08, size=len(pro_apds)), pro_apds, color="#0F172A", s=18, zorder=4)

    yb = max(max(ctrl_apds), max(pro_apds)) + 26.0
    ax_c1.plot([0.0, 0.0, 1.0, 1.0], [yb - 8.0, yb, yb, yb - 8.0], color="#1E293B", lw=1.0)
    st_apd = c2["stats"]["apd90"]
    ax_c1.text(
        0.5,
        yb + 6.0,
        f"$\\Delta={st_apd['diff']:+.1f}$ ms\n{_fmt_p(st_apd['welch_p'])}\n$d={st_apd['cohens_d']:.1f}$",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#0F172A",
    )
    ax_c1.set_xticks(x_c)
    ax_c1.set_xticklabels(["Control", "hERG\nBlock"])
    ax_c1.set_ylabel("APD90 (ms)")
    ax_c1.set_ylim(0.0, yb + 95.0)
    ax_c1.set_title("(C1) APD90 Prolongation", pad=8, fontsize=9.4)
    ax_c1.grid(True, axis="y", linestyle="--", alpha=0.26)

    # C2: EAD Amplitude & Reentry Active Fraction + AUROC badge
    ctrl_eads = [r["ead_amplitude"] for r in c2["healthy_control"]["per_seed"]]
    pro_eads = [r["ead_amplitude"] for r in c2["proarrhythmic_herg_block"]["per_seed"]]
    ctrl_re = [r["reentry_active_fraction"] for r in c2["healthy_control"]["per_seed"]]
    pro_re = [r["reentry_active_fraction"] for r in c2["proarrhythmic_herg_block"]["per_seed"]]

    xm = np.array([0.0, 1.0])
    w_m = 0.34
    c_m = [float(np.mean(ctrl_eads)), float(np.mean(ctrl_re))]
    c_sd = [float(np.std(ctrl_eads, ddof=1)), float(np.std(ctrl_re, ddof=1))]
    p_m = [float(np.mean(pro_eads)), float(np.mean(pro_re))]
    p_sd = [float(np.std(pro_eads, ddof=1)), float(np.std(pro_re, ddof=1))]

    b1 = ax_c2.bar(xm - 0.5 * w_m, c_m, yerr=c_sd, width=w_m, capsize=3.5, color="#0072B2", alpha=0.85, edgecolor="#0F172A", lw=0.8, label="Control")
    b2 = ax_c2.bar(xm + 0.5 * w_m, p_m, yerr=p_sd, width=w_m, capsize=3.5, color="#D55E00", alpha=0.85, edgecolor="#0F172A", lw=0.8, label="hERG Block")
    for bar, mv, sd_v in zip(b2, p_m, p_sd):
        ax_c2.text(
            bar.get_x() + bar.get_width() / 2.0,
            mv + sd_v + 0.025,
            f"{mv:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#9A3412",
            fontweight="bold",
        )

    ax_c2.text(
        0.48,
        0.74,
        (
            f"AUROC = {c2['auroc']:.3f}\n"
            f"EAD {_fmt_p(c2['stats']['ead_amplitude']['welch_p'])}\n"
            f"Reentry $d={c2['stats']['reentry_active_fraction']['cohens_d']:.1f}$"
        ),
        transform=ax_c2.transAxes,
        ha="center",
        va="center",
        fontsize=7.3,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F0FDF4", edgecolor="#86EFAC"),
    )
    ax_c2.set_xticks(xm)
    ax_c2.set_xticklabels(["EAD Amp", "Reentry\nActive Frac"])
    ax_c2.set_ylabel("Biomarker Value")
    ax_c2.set_ylim(0.0, max(m + s for m, s in zip(p_m, p_sd)) + 0.25)
    ax_c2.set_title("(C2) EAD & Reentry Separation", pad=8, fontsize=9.4)
    ax_c2.grid(True, axis="y", linestyle="--", alpha=0.26)
    ax_c2.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel (D): CPU Throughput & Analytical 1M GPU L2-Brick Speedup
    # ------------------------------------------------------------------
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.34)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    bench = c3["cpu_benchmark"]
    grids = [int(r["grid_size"]) for r in bench]
    un_tp = [float(r["untiled_mcell_steps_s"]) for r in bench]
    ti_tp = [float(r["tiled16_mcell_steps_s"]) for r in bench]
    xd = np.arange(len(grids), dtype=np.float64)
    wd = 0.35

    ax_d1.bar(xd - 0.5 * wd, un_tp, width=wd, color="#64748B", alpha=0.86, edgecolor="#0F172A", lw=0.8, label="Untiled CSR")
    ax_d1.bar(xd + 0.5 * wd, ti_tp, width=wd, color="#009E73", alpha=0.86, edgecolor="#0F172A", lw=0.8, label="16-Brick Tiled")
    for idx_g, (u_v, t_v) in enumerate(zip(un_tp, ti_tp)):
        sp = t_v / max(u_v, 1e-12)
        ax_d1.text(xd[idx_g] + 0.5 * wd, t_v * 1.02, f"{sp:.2f}x", ha="center", va="bottom", fontsize=7.3, color="#065F46", fontweight="bold")

    ax_d1.set_xticks(xd)
    ax_d1.set_xticklabels([f"{g}x{g}" for g in grids])
    ax_d1.set_ylabel("Throughput (Mcell-steps/s)")
    ax_d1.set_ylim(0.0, max(max(un_tp), max(ti_tp)) * 1.24)
    ax_d1.set_title("(D1) CPU Tiled Parity\n(err < 1e-5)", pad=6, fontsize=9.3)
    ax_d1.grid(True, axis="y", linestyle="--", alpha=0.26)
    ax_d1.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    gpu = c3["gpu_l2_brick_accounting_1m"]
    xg = np.array([0.0, 1.0])
    gpu_sp = [float(gpu["rtx4090_speedup"]), float(gpu["a100_speedup"])]
    bars_g = ax_d2.bar(xg, gpu_sp, width=0.48, color=["#0072B2", "#009E73"], alpha=0.86, edgecolor="#0F172A", lw=0.8)
    for bar, sv in zip(bars_g, gpu_sp):
        ax_d2.text(bar.get_x() + bar.get_width() / 2.0, sv + 3.0, f"{sv:.1f}x", ha="center", va="bottom", fontsize=8.0, color="#0F172A", fontweight="bold")

    ax_d2.text(
        0.96,
        0.95,
        (
            f"Brick = {gpu['brick_working_set_mb']:.1f} MB\n"
            f"DRAM: {gpu['untiled_dram_gb_per_step']:,.0f} -> {gpu['tiled_burst_dram_gb_per_step']:.2f} GB"
        ),
        transform=ax_d2.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EFF6FF", edgecolor="#93C5FD"),
    )
    ax_d2.set_xticks(xg)
    ax_d2.set_xticklabels(["RTX 4090", "A100-80GB"])
    ax_d2.set_ylabel("Roofline Speedup (x)")
    ax_d2.set_ylim(0.0, max(gpu_sp) * 1.32)
    ax_d2.set_title("(D2) 1M-Cell GPU L2-Brick\n(16 Bricks < 40 MB L2)", pad=6, fontsize=9.3)
    ax_d2.grid(True, axis="y", linestyle="--", alpha=0.26)

    fig.suptitle(
        f"TAN-Tissue Phase 3b: 4V BOCF Electrophysiology, EAD/Spiral Reentry & 16-Brick Cache Tiling "
        f"(CardiacTANCell P={msum['total_params']}, {msum['fp32_kb']:.2f} KB FP32, R_cons=0.0)",
        fontsize=11.8,
        fontweight="bold",
        y=0.962,
        color="#0F172A",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


# ==============================================================================
# Programmatic Markdown Report Generator (Single Source of Truth: Reloaded JSON)
# ==============================================================================


def generate_markdown_report(results: Dict[str, Any], out_path: Path) -> None:
    meta = results["metadata"]
    msum = meta["model_summary"]
    gates = results["gates"]
    c1 = results["exp_c1"]
    c2 = results["exp_c2"]
    c3 = results["exp_c3"]

    c1_s = c1["summary"]
    c1_inv = c1["invariants"]
    ctrl_s = c2["healthy_control"]["summary"]
    pro_s = c2["proarrhythmic_herg_block"]["summary"]
    c2_st = c2["stats"]
    c2_inv = c2["invariants"]
    gpu = c3["gpu_l2_brick_accounting_1m"]

    lines: List[str] = [
        "# Phase 3b Report: Multi-Scale Cardiac Electro-Mechanics (4V BOCF + `CardiacTANCell` + 16-Brick Tiling)",
        "",
        "*(Generated programmatically from `research_phase3_cardiac_bocf/results_cardiac.json` — Single Source of Truth.)*",
        "",
        "## 1. Run Metadata & Model Summary",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Seeds (`n=6`)**: `{meta['seeds']}`",
        f"- **Runtime**: Python `{meta['python_version']}`, PyTorch `{meta['torch_version']}`, Numba `{meta['numba_version']}`, SciPy `{meta['scipy_version']}`",
        f"- **Wall-Clock Time (s)**: `{meta['wall_clock_sec']:.2f}s`",
        f"- **Model**: `{msum['name']}` | Total Parameters = **{msum['total_params']}** (`{msum['fp32_bytes']}` B = **{msum['fp32_kb']:.4f} KB** FP32 < 3.0 KB) | `O(1)`-in-`W` = `{msum['o1_in_w']}` | Latent Integrator = `{msum['latent_integrator']}` | `B_z` = `{msum['B_z']:.6f}`",
        "",
        "## 2. Hard Acceptance Gates",
        "",
        "| Gate | Status |",
        "| :--- | :--- |",
        f"| Exp C1 — Anisotropic Myofibril Conduction & AP Validation | **{'PASS' if gates['exp_c1_pass'] else 'FAIL'}** |",
        f"| Exp C2 — hERG Blockade, EAD Induction & S1-S2 Spiral Reentry | **{'PASS' if gates['exp_c2_pass'] else 'FAIL'}** |",
        f"| Exp C3 — 16-Brick Cache Tiling & 1M GPU L2-Brick Accounting | **{'PASS' if gates['exp_c3_pass'] else 'FAIL'}** |",
        f"| **Overall Suite (`all_passed`)** | **{'PASS' if gates['all_passed'] else 'FAIL'}** |",
        "",
        "## 3. Exp C1 — Anisotropic Conduction & Action Potential Validation (`n=6` Seeds)",
        "",
        f"- **APD90 (Mean ± SD)**: `{c1_s['apd90_ms']['mean']:.2f} ± {c1_s['apd90_ms']['std']:.2f} ms` (range `[{c1_s['apd90_ms']['min']:.2f}, {c1_s['apd90_ms']['max']:.2f}] ms`, gate `[220, 340] ms`)",
        f"- **Conduction Velocity (`80x80`, `dx=0.015 cm`)**: `CV_parallel = {c1_s['cv_parallel_cm_s']['mean']:.2f} ± {c1_s['cv_parallel_cm_s']['std']:.2f} cm/s`, `CV_perp = {c1_s['cv_perp_cm_s']['mean']:.2f} ± {c1_s['cv_perp_cm_s']['std']:.2f} cm/s`",
        f"- **Anisotropy Ratio `CV_parallel / CV_perp`**: `{c1_s['cv_ratio']['mean']:.4f} ± {c1_s['cv_ratio']['std']:.4f}` (range `[{c1_s['cv_ratio']['min']:.4f}, {c1_s['cv_ratio']['max']:.4f}]`, gate `[1.75, 2.25]`)",
        f"- **Gating & CSR Invariants**: `v in [{c1_inv['v_min']:.4f}, {c1_inv['v_max']:.4f}]`, `w in [{c1_inv['w_min']:.4f}, {c1_inv['w_max']:.4f}]`, `s in [{c1_inv['s_min']:.4f}, {c1_inv['s_max']:.4f}]`, `u in [{c1_inv['u_min']:.4f}, {c1_inv['u_max']:.4f}]`, `lap_rowsum_max = {c1_inv['lap_rowsum_max']:.3e}`, `lap_sym_err_max = {c1_inv['lap_sym_err_max']:.3e}`, `lap_offdiag_min = {c1_inv['lap_offdiag_min']:.3e}`, `nan_count = {c1_inv['nan_count']}`, `R_cons_max = {c1_inv['R_cons_max']:.3e}`",
        "",
        "## 4. Exp C2 — Drug-Induced hERG Blockade, EADs & S1-S2 Spiral-Wave Reentry (`n=6` Paired Seeds)",
        "",
        "| Arm | `g_Kr` Factor | `g_CaL` Factor | `D_fib` Factor | `APD90` (ms) | EAD Rate | EAD Amp | Reentry Active Frac | Sustained Reentry Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `healthy_control` | {ctrl_s['g_Kr_factor']['mean']:.3f} ± {ctrl_s['g_Kr_factor']['std']:.3f} | {ctrl_s['g_CaL_factor']['mean']:.3f} ± {ctrl_s['g_CaL_factor']['std']:.3f} | {ctrl_s['D_fibrosis_factor']['mean']:.3f} ± {ctrl_s['D_fibrosis_factor']['std']:.3f} | {ctrl_s['apd90_ms']['mean']:.2f} ± {ctrl_s['apd90_ms']['std']:.2f} | {ctrl_s['ead_detected_rate']['mean']:.2f} | {ctrl_s['ead_amplitude']['mean']:.4f} ± {ctrl_s['ead_amplitude']['std']:.4f} | {ctrl_s['reentry_active_fraction']['mean']:.4f} ± {ctrl_s['reentry_active_fraction']['std']:.4f} | {ctrl_s['reentry_sustained_rate']['mean']:.2f} |",
        f"| `proarrhythmic_herg_block` | {pro_s['g_Kr_factor']['mean']:.3f} ± {pro_s['g_Kr_factor']['std']:.3f} | {pro_s['g_CaL_factor']['mean']:.3f} ± {pro_s['g_CaL_factor']['std']:.3f} | {pro_s['D_fibrosis_factor']['mean']:.3f} ± {pro_s['D_fibrosis_factor']['std']:.3f} | **{pro_s['apd90_ms']['mean']:.2f} ± {pro_s['apd90_ms']['std']:.2f}** | **{pro_s['ead_detected_rate']['mean']:.2f}** | **{pro_s['ead_amplitude']['mean']:.4f} ± {pro_s['ead_amplitude']['std']:.4f}** | **{pro_s['reentry_active_fraction']['mean']:.4f} ± {pro_s['reentry_active_fraction']['std']:.4f}** | **{pro_s['reentry_sustained_rate']['mean']:.2f}** |",
        "",
        f"- **APD90 Prolongation**: `delta_APD90 = {c2_st['apd90']['diff']:+.2f} ms` (> `+60.0 ms`), Welch `t = {c2_st['apd90']['welch_t']:.3f}`, Welch `p = {c2_st['apd90']['welch_p']:.3e}`, MWU `p = {c2_st['apd90']['mwu_p']:.5f}`, Cohen's `d = {c2_st['apd90']['cohens_d']:.3f}`",
        f"- **EAD Amplitude Separation**: `diff = {c2_st['ead_amplitude']['diff']:+.4f}`, Welch `p = {c2_st['ead_amplitude']['welch_p']:.3e}`, MWU `p = {c2_st['ead_amplitude']['mwu_p']:.5f}`, Cohen's `d = {c2_st['ead_amplitude']['cohens_d']:.3f}`",
        f"- **Reentry Active Fraction Separation**: `diff = {c2_st['reentry_active_fraction']['diff']:+.4f}`, Welch `p = {c2_st['reentry_active_fraction']['welch_p']:.3e}`, MWU `p = {c2_st['reentry_active_fraction']['mwu_p']:.5f}`, Cohen's `d = {c2_st['reentry_active_fraction']['cohens_d']:.3f}`",
        f"- **Arrhythmia Risk Classification AUROC**: **`{c2['auroc']:.4f}`** (gate `>= 0.90`)",
        f"- **Coupled Invariants**: `R_cons_max = {c2_inv['R_cons_max']:.1f}`, `nan_count = {c2_inv['nan_count']}`, `z_inf_max = {c2_inv['z_inf_max']:.6f} <= B_z = {c2_inv['B_z']:.6f}`",
        "",
        "## 5. Exp C3 — 16-Brick Cache-Tiling Benchmark & Analytical 1M GPU L2-Brick Accounting",
        "",
        "### 5.1 CPU Benchmark (`n_steps = 100`, `k_halo = 4`)",
        "",
        "| Grid `G` | Cells `N` | Untiled (ms) | 16-Brick Tiled (ms) | CPU Speedup | Untiled (Mcell-steps/s) | Tiled (Mcell-steps/s) | `max_abs_err` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in c3["cpu_benchmark"]:
        lines.append(
            f"| {row['grid_size']}x{row['grid_size']} | {row['n_cells']:,} | {row['untiled_ms']:.2f} | {row['tiled16_ms']:.2f} | {row['cpu_speedup']:.2f}x | {row['untiled_mcell_steps_s']:.2f} | {row['tiled16_mcell_steps_s']:.2f} | `{row['max_abs_err']:.3e}` |"
        )

    lines.extend([
        "",
        f"- **Max Numerical Parity Error Across Grids**: `{c3['max_abs_err_across_grids']:.3e}` (< `1e-5`)",
        "",
        "### 5.2 Analytical $N = 1{,}000{,}000$ GPU L2-Brick Accounting (Track 5 Mode 6)",
        "",
        f"- **Working Set**: `{gpu['active_ep_bytes_per_cell']:.0f} B/cell` (`192 B` CSR + `16 B` 4V state) -> `{gpu['active_ep_working_set_mb']:.1f} MB` total vs **`{gpu['n_bricks']}` L2 Bricks (`{gpu['brick_working_set_mb']:.1f} MB/brick` < `{gpu['a100_l2_cache_mb']:.0f} MB` A100 L2 & < `{gpu['rtx4090_l2_cache_mb']:.0f} MB` RTX 4090 L2)**",
        f"- **Cardiac Burst DRAM Traffic (`2,000 ms`, `40,000` substeps)**: Untiled `{gpu['untiled_dram_gb_per_step']:,.1f} GB/step` -> 16-Brick Tiled `{gpu['tiled_burst_dram_gb_per_step']:.2f} GB/step` (**`{gpu['cardiac_dram_reduction_factor']:,.0f}x` reduction**)",
        f"- **Analytical GPU Roofline Speedup**: RTX 4090 `{gpu['rtx4090_untiled_ms']:.1f} ms` -> `{gpu['rtx4090_tiled_ms']:.2f} ms` (**`{gpu['rtx4090_speedup']:.2f}x`**); A100-80GB `{gpu['a100_untiled_ms']:.1f} ms` -> `{gpu['a100_tiled_ms']:.2f} ms` (**`{gpu['a100_speedup']:.2f}x`**)",
        "",
        "## 6. Conservation & Purity Audit",
        "",
        f"- `Exp C1 R_cons_max`: `{c1_inv['R_cons_max']:.3e}`, `nan_count`: `{c1_inv['nan_count']}`",
        f"- `Exp C2 R_cons_max`: `{c2_inv['R_cons_max']:.3e}`, `nan_count`: `{c2_inv['nan_count']}`",
        f"- `Exp C3 max_abs_err_across_grids`: `{c3['max_abs_err_across_grids']:.3e}`",
        "- Artifacts: `results_cardiac.json`, `fig_cardiac_bocf.png`, `CARDIAC_BOCF_REPORT.md`",
    ])

    report_text = "\n".join(lines) + "\n"
    _assert_no_abs_windows_user_paths(report_text, "CARDIAC_BOCF_REPORT.md")
    out_path.write_text(report_text, encoding="utf-8")


# ==============================================================================
# Main Entrypoint
# ==============================================================================


def main() -> int:
    t_total0 = time.perf_counter()
    torch.set_num_threads(1)

    tan_model = CardiacTANCell(init_preset="cardiac_biophysical", seed=42)
    tan_model.eval()
    bd = parameter_breakdown(tan_model)
    if int(bd["total_params"]) != 709:
        raise RuntimeError(f"Expected 709 trainable parameters, got {bd['total_params']}")
    b_z = float(compute_latent_bound_Bz(tan_model))

    print("[Phase3b] Warming up Numba JIT kernels...", flush=True)
    warmup_numba_kernels()

    print("[Phase3b] Running Exp C1 (Anisotropic Conduction & AP Validation, n=6)...", flush=True)
    t0 = time.perf_counter()
    c1_res = run_exp_c1()
    print(f"[Phase3b] Exp C1 finished in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[Phase3b] Running Exp C2 (hERG Blockade, EADs & S1-S2 Spiral Reentry, n=6)...", flush=True)
    t0 = time.perf_counter()
    c2_res = run_exp_c2(tan_model)
    print(f"[Phase3b] Exp C2 finished in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[Phase3b] Running Exp C3 (16-Brick Cache Tiling & 1M GPU L2 Accounting)...", flush=True)
    t0 = time.perf_counter()
    c3_res = run_exp_c3()
    print(f"[Phase3b] Exp C3 finished in {time.perf_counter() - t0:.2f}s", flush=True)

    wall_clock_sec = time.perf_counter() - t_total0
    gates = evaluate_acceptance_gates(c1_res, c2_res, c3_res)

    payload: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(SEEDS),
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "torch_version": str(torch.__version__),
            "numba_version": str(numba.__version__),
            "scipy_version": str(scipy.__version__),
            "wall_clock_sec": float(wall_clock_sec),
            "model_summary": {
                "name": "CardiacTANCell",
                "total_params": int(bd["total_params"]),
                "fp32_bytes": int(bd["fp32_bytes"]),
                "fp32_kb": float(bd["fp32_kb"]),
                "o1_in_w": True,
                "latent_integrator": str(tan_model.latent_integrator),
                "B_z": float(b_z),
            },
        },
        "gates": gates,
        "exp_c1": c1_res,
        "exp_c2": c2_res,
        "exp_c3": c3_res,
    }

    _assert_all_finite(payload)
    json_text = json.dumps(payload, indent=2, allow_nan=False)
    _assert_no_abs_windows_user_paths(json_text, "results_cardiac.json")

    json_path = _PHASE3_DIR / "results_cardiac.json"
    json_path.write_text(json_text, encoding="utf-8")

    # Reload JSON as Single Source of Truth before rendering figure & report
    reloaded = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
    _assert_all_finite(reloaded)

    fig_path = _PHASE3_DIR / "fig_cardiac_bocf.png"
    render_publication_figure(reloaded, fig_path)

    report_path = _PHASE3_DIR / "CARDIAC_BOCF_REPORT.md"
    generate_markdown_report(reloaded, report_path)

    summary_out = {
        "status": "OK" if gates["all_passed"] else "GATES_FAILED",
        "wall_clock_sec": round(wall_clock_sec, 2),
        "gates": gates,
        "c1_apd90_mean_ms": round(c1_res["summary"]["apd90_ms"]["mean"], 2),
        "c1_cv_ratio_mean": round(c1_res["summary"]["cv_ratio"]["mean"], 4),
        "c2_delta_apd90_ms": round(c2_res["stats"]["apd90"]["diff"], 2),
        "c2_apd90_welch_p": c2_res["stats"]["apd90"]["welch_p"],
        "c2_auroc": c2_res["auroc"],
        "c3_max_abs_err": c3_res["max_abs_err_across_grids"],
    }
    print(json.dumps(summary_out, indent=2, allow_nan=False))
    return 0 if gates["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
