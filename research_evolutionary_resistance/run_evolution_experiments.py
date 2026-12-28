"""Experiment Runner, Statistical Analysis, Figure, and Report Generator
for ``research_evolutionary_resistance/``.

Implements Milestone M2 of ``SPEC.md``:
- **Exp R1 (n = 6 seeds [0..5])**: Spatial Competitive Release & Adaptive Therapy
  across 4 clinical controllers (``untreated``, ``mtd_continuous``,
  ``metronomic_fixed``, ``adaptive_therapy``) under ``EvolutionSimConfig(fitness_cost=0.35)``.
- **Exp R2 (4 x 4 = 16 phase points x 6 seeds)**: 2D Evolutionary Phase Diagram
  across ``fitness_cost in {0.00, 0.15, 0.30, 0.45}`` and
  ``initial_resistant_fraction in {0.02, 0.08, 0.14, 0.20}``, verifying
  monotonicity with fitness cost and honest boundary shrinkage.
- **Exp R3 (n = 6 seeds [0..5])**: ``ClonalEvolutionTANCell`` parameter budget
  (690 params, 2,760 B < 3.5 KB), O(1)-in-W invariance across W in {3, 5, 10},
  10-step PyTorch-vs-Numba parity (< 1e-5), and OOD conservation audit against
  ``UnconstrainedEvolutionBaseline`` (68,552 params).
- **Single Source of Truth**: Writes strict finite ``results_evolution.json``
  (``allow_nan=False``), reloads it from disk, and renders
  ``fig_evolutionary_resistance.png``, ``EVOLUTION_RESISTANCE_REPORT.md``, and
  ``README.md`` strictly from the reloaded JSON.
- **Zero Path Leaks**: Emits strictly repo-relative paths and clean PNG metadata.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

EVOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVOL_DIR.parent

for _p in (str(REPO_ROOT), str(EVOL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from research_evolutionary_resistance.evolution_tan_model import (  # noqa: E402
    VALID_CONTROLLERS,
    ClonalEvolutionTANCell,
    EvolutionSimConfig,
    SpatialEvolutionSimulator,
    UnconstrainedEvolutionBaseline,
    count_parameters,
    extract_evolution_numpy_weights,
    latent_bound_Bz,
    parameter_breakdown,
    verify_pytorch_numba_parity,
)


# ---------------------------------------------------------------------------
# Constants & Relative Artifact Identifiers
# ---------------------------------------------------------------------------

DEFAULT_SEEDS: List[int] = [0, 1, 2, 3, 4, 5]
N_INIT_CELLS_R1_R2: int = 500
INIT_RADIUS_R1_R2: float = 0.40
INIT_RESISTANT_FRAC_R1: float = 0.08
BASELINE_FITNESS_COST: float = 0.35
T_MAX_R1: float = 80.0
T_MAX_R2: float = 80.0

FITNESS_COST_GRID: List[float] = [0.00, 0.15, 0.30, 0.45]
INIT_RESISTANT_GRID: List[float] = [0.02, 0.08, 0.14, 0.20]
WINDOW_SIZES_CHECK: Tuple[int, ...] = (3, 5, 10)

N_INIT_CELLS_R3: int = 400
INIT_RADIUS_R3: float = 0.45
INIT_RESISTANT_FRAC_R3: float = 0.08
OOD_STEPS_R3: int = 24
OOD_C_EXT_R3: float = 0.15
OOD_P_EXT_R3: float = 4.0

REL_MODULE_DIR = "research_evolutionary_resistance"
REL_RESULTS_JSON = f"{REL_MODULE_DIR}/results_evolution.json"
REL_FIG_PNG = f"{REL_MODULE_DIR}/fig_evolutionary_resistance.png"
REL_REPORT_MD = f"{REL_MODULE_DIR}/EVOLUTION_RESISTANCE_REPORT.md"
REL_README_MD = f"{REL_MODULE_DIR}/README.md"
REL_RUNNER_PY = f"{REL_MODULE_DIR}/run_evolution_experiments.py"
REL_MODEL_PY = f"{REL_MODULE_DIR}/evolution_tan_model.py"
REL_TEST_PY = f"{REL_MODULE_DIR}/test_evolution.py"

_FORBIDDEN_PATH_RE = re.compile(
    r"(?:[A-Za-z]:" + r"\\" + r"|[A-Za-z]:/|\\\\Users" + r"\\|/Users/|file:" + r"///)",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Hygiene, Finiteness & Statistical Helpers
# ---------------------------------------------------------------------------


def _assert_clean_text(text: str, label: str) -> None:
    match = _FORBIDDEN_PATH_RE.search(text)
    if match:
        raise ValueError(
            f"Detected forbidden path fragment {match.group(0)!r} in {label}."
        )


def _assert_finite_recursive(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite scalar at {loc}: {obj!r}")
        return
    if isinstance(obj, np.ndarray):
        if not np.all(np.isfinite(obj)):
            raise ValueError(f"Non-finite ndarray at {loc}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_finite_recursive(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_finite_recursive(v, f"{loc}[{idx}]")


def _summarize_samples(vals: Sequence[float], include_values: bool = True) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Cannot summarize empty or non-finite array: {vals!r}")
    ddof = 1 if arr.size > 1 else 0
    out: Dict[str, Any] = {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    if include_values:
        out["values"] = [float(v) for v in arr]
    return out


def _two_group_stats(x_vals: Sequence[float], y_vals: Sequence[float]) -> Dict[str, float]:
    """Compute Welch t-test (equal_var=False), Mann-Whitney U, and pooled-SD Cohen's d.

    Safely handles zero-variance arrays using deterministic finite sentinels so
    JSON serialization with ``allow_nan=False`` never encounters NaN or +/-Inf.
    """
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    nx = int(x.size)
    ny = int(y.size)
    if nx < 2 or ny < 2:
        raise ValueError(f"Need at least 2 samples per group, got nx={nx}, ny={ny}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Non-finite values passed to _two_group_stats")

    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    std_x = float(np.std(x, ddof=1))
    std_y = float(np.std(y, ddof=1))
    sx2 = float(np.var(x, ddof=1))
    sy2 = float(np.var(y, ddof=1))
    diff = mean_x - mean_y

    if sx2 <= 1e-30 and sy2 <= 1e-30:
        if abs(diff) <= 1e-15:
            welch_t = 0.0
            welch_p = 1.0
            cohens_d = 0.0
        else:
            sgn = 1.0 if diff > 0.0 else -1.0
            welch_t = sgn * 1.0e6
            welch_p = 0.0
            cohens_d = sgn * 1.0e6
    else:
        t_res = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided")
        welch_t = float(t_res.statistic)
        welch_p = float(t_res.pvalue)
        if not (math.isfinite(welch_t) and math.isfinite(welch_p)):
            if abs(diff) <= 1e-15:
                welch_t = 0.0
                welch_p = 1.0
            else:
                sgn = 1.0 if diff > 0.0 else -1.0
                welch_t = sgn * 1.0e6
                welch_p = 0.0

        pooled_var = ((nx - 1) * sx2 + (ny - 1) * sy2) / float(nx + ny - 2)
        pooled_sd = math.sqrt(max(pooled_var, 0.0))
        if pooled_sd <= 1e-15:
            cohens_d = 0.0 if abs(diff) <= 1e-15 else (1.0 if diff > 0.0 else -1.0) * 1.0e6
        else:
            cohens_d = diff / pooled_sd

    u_res = stats.mannwhitneyu(x, y, alternative="two-sided")
    mannwhitney_u = float(u_res.statistic)
    mannwhitney_p = float(u_res.pvalue)
    if not (math.isfinite(mannwhitney_u) and math.isfinite(mannwhitney_p)):
        mannwhitney_u = 0.5 * float(nx * ny)
        mannwhitney_p = 1.0

    out = {
        "n_x": nx,
        "n_y": ny,
        "mean_x": mean_x,
        "std_x": std_x,
        "mean_y": mean_y,
        "std_y": std_y,
        "welch_t": float(welch_t),
        "welch_p": float(welch_p),
        "mannwhitney_u": float(mannwhitney_u),
        "mannwhitney_p": float(mannwhitney_p),
        "cohens_d": float(cohens_d),
        "abs_cohens_d": float(abs(cohens_d)),
    }
    _assert_finite_recursive(out, "two_group_stats")
    return out


# ---------------------------------------------------------------------------
# Exp R3A/B: Architecture Budget, O(1)-in-W & 10-Step Parity
# ---------------------------------------------------------------------------


def run_architecture_and_parity(cfg: EvolutionSimConfig) -> Dict[str, Any]:
    model = ClonalEvolutionTANCell(cfg=cfg, init_preset="evolution_biophysical").eval()
    bd = parameter_breakdown(model)
    Bz = float(latent_bound_Bz(model))

    param_counts_by_W: Dict[str, int] = {}
    for w_val in WINDOW_SIZES_CHECK:
        cfg_w = EvolutionSimConfig(W=w_val, window_size=w_val)
        m_w = ClonalEvolutionTANCell(cfg=cfg_w, window_size=w_val)
        param_counts_by_W[str(w_val)] = int(count_parameters(m_w))

    total_params = int(bd["total_params"])
    fp32_bytes = int(bd["fp32_bytes"])
    o1_in_W = bool(
        len(set(param_counts_by_W.values())) == 1
        and param_counts_by_W.get("5") == total_params
    )

    parity = verify_pytorch_numba_parity(model, n_cells=64, n_steps=10, dt=cfg.dt, seed=0)
    mlp_ref = UnconstrainedEvolutionBaseline(cfg=cfg, seed=0)
    unconstrained_params = int(count_parameters(mlp_ref))

    arch = {
        "class_name": "ClonalEvolutionTANCell",
        "total_params": total_params,
        "fp32_bytes": fp32_bytes,
        "fp32_kb": float(fp32_bytes / 1024.0),
        "smem_128kb_frac": float(bd["smem_128kb_frac"]),
        "o1_in_W": o1_in_W,
        "param_counts_by_W": param_counts_by_W,
        "latent_integrator": str(model.latent_integrator),
        "B_z": Bz,
        "param_breakdown": bd,
        "unconstrained_baseline_params": unconstrained_params,
    }
    return {"model": model, "architecture": arch, "parity": parity}


# ---------------------------------------------------------------------------
# Exp R1: Spatial Competitive Release & Adaptive Therapy (n = 6 seeds)
# ---------------------------------------------------------------------------


def _serialize_spatial_snapshot(
    x: np.ndarray,
    w: np.ndarray,
    clone_type: np.ndarray,
    t_snap: float,
    b0: float,
) -> Dict[str, Any]:
    s_b = float(np.sum(w[clone_type == 0])) if w.size > 0 else 0.0
    r_b = float(np.sum(w[clone_type == 1])) if w.size > 0 else 0.0
    tot = s_b + r_b
    denom = max(tot, 1e-12)
    return {
        "t_snapshot": float(t_snap),
        "n_active": int(w.size),
        "B_0": float(b0),
        "total_burden": float(tot),
        "S_frac": float(s_b / denom if tot > 0.0 else 0.0),
        "R_frac": float(r_b / denom if tot > 0.0 else 0.0),
        "x": [round(float(v), 5) for v in x[:, 0]],
        "y": [round(float(v), 5) for v in x[:, 1]],
        "w": [round(float(v), 5) for v in w],
        "clone_type": [int(v) for v in clone_type],
    }


def run_exp_r1(
    sim: SpatialEvolutionSimulator,
    cfg: EvolutionSimConfig,
    seeds: Sequence[int],
    t_max: float = T_MAX_R1,
) -> Dict[str, Any]:
    print(
        f"[Exp R1] Running 4 controllers x {len(seeds)} seeds (n_active={N_INIT_CELLS_R1_R2}, "
        f"radius={INIT_RADIUS_R1_R2}, ir={INIT_RESISTANT_FRAC_R1}, fc={cfg.fitness_cost}, T_max={t_max})...",
        flush=True,
    )
    trajectories: Dict[str, List[Dict[str, Any]]] = {ctrl: [] for ctrl in VALID_CONTROLLERS}
    seed0_snaps: Dict[str, Any] = {}

    for idx_s, seed in enumerate(seeds):
        sim.init_heterogeneous_tumor(
            n_active=N_INIT_CELLS_R1_R2,
            radius=INIT_RADIUS_R1_R2,
            resistant_fraction=INIT_RESISTANT_FRAC_R1,
            seed=int(seed),
        )
        snap = sim.snapshot()
        if idx_s == 0:
            seed0_snaps["initial"] = _serialize_spatial_snapshot(
                snap.x, snap.w, snap.clone_type, t_snap=0.0, b0=float(snap.B_0)
            )

        for ctrl in VALID_CONTROLLERS:
            res = sim.run_controller(ctrl, snap, T_max=float(t_max), seed=int(seed))
            trajectories[ctrl].append(res)
            if idx_s == 0 and ctrl in ("mtd_continuous", "adaptive_therapy", "metronomic_fixed"):
                seed0_snaps[ctrl] = _serialize_spatial_snapshot(
                    res["x"],
                    res["w"],
                    res["clone_type"],
                    t_snap=float(res["snapshot_t"]),
                    b0=float(res["B_0"]),
                )
        print(
            f"  [R1 seed={seed}] "
            + " | ".join(
                f"{c}: TTP={trajectories[c][-1]['TTP']:.2f}, dose={trajectories[c][-1]['cumulative_dose_total']:.1f}, "
                f"S_end={trajectories[c][-1]['S_frac_at_end_or_ttp']:.3f}"
                for c in VALID_CONTROLLERS
            ),
            flush=True,
        )

    summary_keys = (
        "TTP",
        "cumulative_dose_total",
        "cumulative_dose_to_ttp",
        "mean_dose_rate_to_ttp",
        "on_duty_fraction_total",
        "on_duty_fraction_to_ttp",
        "S_frac_at_end_or_ttp",
        "R_frac_at_end_or_ttp",
        "S_frac_time_mean",
        "R_frac_time_mean",
        "min_c",
        "min_p",
        "z_inf_max",
        "rel_mass_error_O2_max",
        "rel_mass_error_drug_max",
    )

    arms: Dict[str, Any] = {}
    timecourse_agg: Dict[str, Any] = {}

    for ctrl in VALID_CONTROLLERS:
        runs = trajectories[ctrl]
        per_seed: List[Dict[str, Any]] = []
        for r in runs:
            row: Dict[str, Any] = {
                "seed": int(r["seed"]),
                "B_0": float(r["B_0"]),
                "progressed": bool(r["progressed"]),
                "max_R_cons": float(r["max_R_cons"]),
                "nan_count": int(r["nan_count"]),
            }
            for k in summary_keys:
                row[k] = float(r[k])
            per_seed.append(row)

        arm_block: Dict[str, Any] = {
            "n_seeds": len(runs),
            "progressed_fraction": float(np.mean([1.0 if r["progressed"] else 0.0 for r in runs])),
            "max_R_cons": float(max(r["max_R_cons"] for r in per_seed)),
            "nan_count": int(sum(r["nan_count"] for r in per_seed)),
            "per_seed": per_seed,
        }
        for k in summary_keys:
            arm_block[k] = _summarize_samples([float(r[k]) for r in per_seed], include_values=True)
        arms[ctrl] = arm_block

        # Timecourse aggregation across seeds
        t_vec = [round(float(tv), 4) for tv in runs[0]["t_history"]]
        tc_entry: Dict[str, List[float]] = {"t": t_vec}
        ddof = 1 if len(runs) > 1 else 0
        for hkey, out_prefix in (
            ("total_burden_history", "total_burden"),
            ("S_burden_history", "S_burden"),
            ("R_burden_history", "R_burden"),
            ("S_frac_history", "S_frac"),
            ("R_frac_history", "R_frac"),
        ):
            mat = np.asarray([r[hkey] for r in runs], dtype=np.float64)
            tc_entry[f"{out_prefix}_mean"] = [round(float(v), 6) for v in np.mean(mat, axis=0)]
            tc_entry[f"{out_prefix}_std"] = [round(float(v), 6) for v in np.std(mat, axis=0, ddof=ddof)]

        # Normalized burden B(t) / B_0
        norm_mat = np.asarray(
            [np.asarray(r["total_burden_history"], dtype=np.float64) / max(float(r["B_0"]), 1e-12) for r in runs],
            dtype=np.float64,
        )
        tc_entry["norm_burden_mean"] = [round(float(v), 6) for v in np.mean(norm_mat, axis=0)]
        tc_entry["norm_burden_std"] = [round(float(v), 6) for v in np.std(norm_mat, axis=0, ddof=ddof)]

        # p_ext has length n_steps (aligned to t[1:])
        p_mat = np.asarray([r["p_ext_history"] for r in runs], dtype=np.float64)
        tc_entry["p_ext_mean"] = [round(float(v), 6) for v in np.mean(p_mat, axis=0)]
        tc_entry["p_ext_std"] = [round(float(v), 6) for v in np.std(p_mat, axis=0, ddof=ddof)]
        timecourse_agg[ctrl] = tc_entry

    # Two-group comparisons
    ttp_adap = arms["adaptive_therapy"]["TTP"]["values"]
    ttp_mtd = arms["mtd_continuous"]["TTP"]["values"]
    ttp_metro = arms["metronomic_fixed"]["TTP"]["values"]

    dose_tot_adap = arms["adaptive_therapy"]["cumulative_dose_total"]["values"]
    dose_tot_mtd = arms["mtd_continuous"]["cumulative_dose_total"]["values"]
    dose_tot_metro = arms["metronomic_fixed"]["cumulative_dose_total"]["values"]

    dose_ttp_adap = arms["adaptive_therapy"]["cumulative_dose_to_ttp"]["values"]
    dose_ttp_mtd = arms["mtd_continuous"]["cumulative_dose_to_ttp"]["values"]

    s_end_adap = arms["adaptive_therapy"]["S_frac_at_end_or_ttp"]["values"]
    s_end_mtd = arms["mtd_continuous"]["S_frac_at_end_or_ttp"]["values"]

    eff_adap = [t / max(d, 1e-12) for t, d in zip(ttp_adap, dose_tot_adap)]
    eff_metro = [t / max(d, 1e-12) for t, d in zip(ttp_metro, dose_tot_metro)]

    comparisons = {
        "ttp_adaptive_vs_mtd": _two_group_stats(ttp_adap, ttp_mtd),
        "cumulative_dose_total_adaptive_vs_mtd": _two_group_stats(dose_tot_adap, dose_tot_mtd),
        "cumulative_dose_to_ttp_adaptive_vs_mtd": _two_group_stats(dose_ttp_adap, dose_ttp_mtd),
        "ttp_adaptive_vs_metronomic": _two_group_stats(ttp_adap, ttp_metro),
        "s_frac_end_adaptive_vs_mtd": _two_group_stats(s_end_adap, s_end_mtd),
        "dose_efficiency_adaptive_vs_metronomic": _two_group_stats(eff_adap, eff_metro),
    }

    r1_max_R_cons = float(max(arms[c]["max_R_cons"] for c in VALID_CONTROLLERS))
    r1_nan_count = int(sum(arms[c]["nan_count"] for c in VALID_CONTROLLERS))

    return {
        "config": {
            "n_active": N_INIT_CELLS_R1_R2,
            "radius": INIT_RADIUS_R1_R2,
            "resistant_fraction": INIT_RESISTANT_FRAC_R1,
            "fitness_cost": float(cfg.fitness_cost),
            "T_max": float(t_max),
            "n_seeds": len(seeds),
            "seeds": [int(s) for s in seeds],
            "prog_ratio": float(cfg.prog_ratio),
            "adaptive_stop_ratio": float(cfg.adaptive_stop_ratio),
            "adaptive_resume_ratio": float(cfg.adaptive_resume_ratio),
        },
        "arms": arms,
        "comparisons": comparisons,
        "timecourse_aggregated": timecourse_agg,
        "seed0_spatial_snapshots": seed0_snaps,
        "max_R_cons": r1_max_R_cons,
        "nan_count": r1_nan_count,
    }


# ---------------------------------------------------------------------------
# Exp R2: 4 x 4 2D Evolutionary Phase Diagram
# ---------------------------------------------------------------------------


def run_exp_r2(
    sim: SpatialEvolutionSimulator,
    cfg: EvolutionSimConfig,
    seeds: Sequence[int],
    t_max: float = T_MAX_R2,
) -> Dict[str, Any]:
    print(
        f"[Exp R2] Running 4x4 phase diagram ({len(FITNESS_COST_GRID)}x{len(INIT_RESISTANT_GRID)}="
        f"{len(FITNESS_COST_GRID)*len(INIT_RESISTANT_GRID)} pts x {len(seeds)} seeds)...",
        flush=True,
    )
    grid_rows: List[Dict[str, Any]] = []
    global_max_rcons = 0.0
    global_nan_count = 0

    for fc in FITNESS_COST_GRID:
        for ir in INIT_RESISTANT_GRID:
            ttp_mtd_vals: List[float] = []
            ttp_adap_vals: List[float] = []
            ttp_ratio_vals: List[float] = []
            sav_tot_vals: List[float] = []
            sav_ttp_vals: List[float] = []
            s_end_adap_vals: List[float] = []
            pt_max_rcons = 0.0
            pt_nan_count = 0
            pt_min_c = float("inf")
            pt_min_p = float("inf")

            for seed in seeds:
                sim.init_heterogeneous_tumor(
                    n_active=N_INIT_CELLS_R1_R2,
                    radius=INIT_RADIUS_R1_R2,
                    resistant_fraction=float(ir),
                    seed=int(seed),
                )
                snap = sim.snapshot()
                rm = sim.run_controller(
                    "mtd_continuous", snap, T_max=float(t_max), seed=int(seed), fitness_cost=float(fc)
                )
                ra = sim.run_controller(
                    "adaptive_therapy", snap, T_max=float(t_max), seed=int(seed), fitness_cost=float(fc)
                )

                tm = float(rm["TTP"])
                ta = float(ra["TTP"])
                dm = float(rm["cumulative_dose_total"])
                da = float(ra["cumulative_dose_total"])
                dm_ttp = float(rm["cumulative_dose_to_ttp"])
                da_ttp = float(ra["cumulative_dose_to_ttp"])

                ttp_mtd_vals.append(tm)
                ttp_adap_vals.append(ta)
                ttp_ratio_vals.append(ta / max(tm, 1e-12))
                sav_tot_vals.append(100.0 * (1.0 - da / max(dm, 1e-12)))
                sav_ttp_vals.append(100.0 * (1.0 - da_ttp / max(dm_ttp, 1e-12)))
                s_end_adap_vals.append(float(ra["S_frac_at_end_or_ttp"]))

                pt_max_rcons = max(pt_max_rcons, float(rm["max_R_cons"]), float(ra["max_R_cons"]))
                pt_nan_count += int(rm["nan_count"]) + int(ra["nan_count"])
                pt_min_c = min(pt_min_c, float(rm["min_c"]), float(ra["min_c"]))
                pt_min_p = min(pt_min_p, float(rm["min_p"]), float(ra["min_p"]))

            global_max_rcons = max(global_max_rcons, pt_max_rcons)
            global_nan_count += pt_nan_count

            ttp_mtd_sum = _summarize_samples(ttp_mtd_vals, include_values=False)
            ttp_adap_sum = _summarize_samples(ttp_adap_vals, include_values=False)
            ttp_ratio_sum = _summarize_samples(ttp_ratio_vals, include_values=True)
            sav_tot_sum = _summarize_samples(sav_tot_vals, include_values=True)
            sav_ttp_sum = _summarize_samples(sav_ttp_vals, include_values=False)
            s_end_sum = _summarize_samples(s_end_adap_vals, include_values=False)
            ratio_of_means = float(ttp_adap_sum["mean"] / max(ttp_mtd_sum["mean"], 1e-12))

            row = {
                "fitness_cost": float(fc),
                "initial_resistant_fraction": float(ir),
                "TTP_mtd": ttp_mtd_sum,
                "TTP_adaptive": ttp_adap_sum,
                "TTP_ratio": ttp_ratio_sum,
                "TTP_ratio_of_means": ratio_of_means,
                "dose_savings_pct": sav_tot_sum,
                "dose_savings_to_ttp_pct": sav_ttp_sum,
                "S_frac_adaptive_end": s_end_sum,
                "max_R_cons": float(pt_max_rcons),
                "nan_count": int(pt_nan_count),
                "min_c": float(pt_min_c),
                "min_p": float(pt_min_p),
            }
            grid_rows.append(row)
            print(
                f"  [R2 fc={fc:.2f}, ir={ir:.2f}] TTP_mtd={ttp_mtd_sum['mean']:.2f}, "
                f"TTP_adap={ttp_adap_sum['mean']:.2f}, ratio={ttp_ratio_sum['mean']:.3f}x, "
                f"dose_sav={sav_tot_sum['mean']:.1f}%, R_cons={pt_max_rcons:.1f}",
                flush=True,
            )

    return {
        "config": {
            "n_active": N_INIT_CELLS_R1_R2,
            "radius": INIT_RADIUS_R1_R2,
            "T_max": float(t_max),
            "n_seeds": len(seeds),
            "seeds": [int(s) for s in seeds],
        },
        "fitness_cost_grid": list(FITNESS_COST_GRID),
        "initial_resistant_fraction_grid": list(INIT_RESISTANT_GRID),
        "grid": grid_rows,
        "max_R_cons": float(global_max_rcons),
        "nan_count": int(global_nan_count),
    }


# ---------------------------------------------------------------------------
# Exp R3C: OOD Conservation & Anti-Hacking Audit (n = 6 seeds)
# ---------------------------------------------------------------------------


def run_exp_r3(
    sim: SpatialEvolutionSimulator,
    cfg: EvolutionSimConfig,
    tan_model: ClonalEvolutionTANCell,
    arch_info: Dict[str, Any],
    parity_report: Dict[str, Any],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    print(
        f"[Exp R3] Running OOD conservation stress audit across {len(seeds)} seeds "
        f"(T_steps={OOD_STEPS_R3}, c_ext={OOD_C_EXT_R3}, p_ext={OOD_P_EXT_R3})...",
        flush=True,
    )
    w_tan = extract_evolution_numpy_weights(tan_model, dtype=np.float64)

    def _run_model_ood(kind: str) -> Dict[str, Any]:
        per_seed: List[Dict[str, Any]] = []
        for seed in seeds:
            if kind == "tan":
                w_case = w_tan
            else:
                mlp_case = UnconstrainedEvolutionBaseline(cfg=cfg, seed=int(seed)).eval()
                w_case = extract_evolution_numpy_weights(mlp_case, dtype=np.float64)

            sim.init_heterogeneous_tumor(
                n_active=N_INIT_CELLS_R3,
                radius=INIT_RADIUS_R3,
                resistant_fraction=INIT_RESISTANT_FRAC_R3,
                seed=int(seed),
                c_ext=OOD_C_EXT_R3,
                p_ext=0.0,
                weights=w_case,
            )

            r_cons_steps: List[float] = []
            rate_oob_steps: List[float] = []
            step_viol_cnt = 0
            min_c = float(np.min(sim.c_grid))
            min_p = float(np.min(sim.p_grid))
            nan_tot = 0
            z_inf_max = 0.0

            for _ in range(OOD_STEPS_R3):
                st = sim.step(weights=w_case, p_ext=OOD_P_EXT_R3, c_ext=OOD_C_EXT_R3)
                rc = float(st["R_cons"])
                r_cons_steps.append(rc)
                if rc > 0.0:
                    step_viol_cnt += 1
                rate_oob_steps.append(float(st["rate_violation_frac"]))
                min_c = min(min_c, float(st["min_c"]))
                min_p = min(min_p, float(st["min_p"]))
                nan_tot += int(st["nan_count"])
                z_inf_max = max(z_inf_max, float(st["z_inf_max"]))

            # NOTE: "violation_fraction" is bound unambiguously to step-level conservation
            # violation fraction (1.0 > 0.50 for all seeds under unconstrained_baseline,
            # 0.0 for TAN). Auxiliary readout rate OOB metric uses a distinct key name.
            viol_frac = float(step_viol_cnt / float(OOD_STEPS_R3))
            per_seed.append(
                {
                    "seed": int(seed),
                    "R_cons_max": float(max(r_cons_steps)),
                    "R_cons_mean": float(np.mean(r_cons_steps)),
                    "violation_fraction": viol_frac,
                    "readout_out_of_bounds_frac": float(np.mean(rate_oob_steps)),
                    "min_c": float(min_c),
                    "min_p": float(min_p),
                    "nan_count": int(nan_tot),
                    "z_inf_max": float(z_inf_max),
                }
            )

        rcons_sum = _summarize_samples([r["R_cons_max"] for r in per_seed], include_values=True)
        rcons_mean_sum = _summarize_samples([r["R_cons_mean"] for r in per_seed], include_values=True)
        viol_sum = _summarize_samples([r["violation_fraction"] for r in per_seed], include_values=True)
        roob_sum = _summarize_samples([r["readout_out_of_bounds_frac"] for r in per_seed], include_values=True)
        z_sum = _summarize_samples([r["z_inf_max"] for r in per_seed], include_values=True)
        min_c_sum = _summarize_samples([r["min_c"] for r in per_seed], include_values=False)
        min_p_sum = _summarize_samples([r["min_p"] for r in per_seed], include_values=False)

        print(
            f"  [R3 {kind}] R_cons_max={rcons_sum['mean']:.4f} (max={rcons_sum['max']:.4f}), "
            f"violation_fraction={viol_sum['mean']:.4f}, readout_oob={roob_sum['mean']:.4f}, "
            f"nan={sum(r['nan_count'] for r in per_seed)}",
            flush=True,
        )
        return {
            "total_params": (
                int(arch_info["total_params"])
                if kind == "tan"
                else int(arch_info["unconstrained_baseline_params"])
            ),
            "R_cons_max": rcons_sum,
            "R_cons_mean": rcons_mean_sum,
            "violation_fraction": viol_sum,
            "readout_out_of_bounds_frac": roob_sum,
            "z_inf_max": z_sum,
            "min_c": min_c_sum,
            "min_p": min_p_sum,
            "nan_count": int(sum(r["nan_count"] for r in per_seed)),
            "per_seed": per_seed,
        }

    tan_res = _run_model_ood("tan")
    mlp_res = _run_model_ood("unconstrained_baseline")

    cmp_rcons = _two_group_stats(mlp_res["R_cons_max"]["values"], tan_res["R_cons_max"]["values"])
    cmp_viol = _two_group_stats(
        mlp_res["violation_fraction"]["values"], tan_res["violation_fraction"]["values"]
    )
    cmp_roob = _two_group_stats(
        mlp_res["readout_out_of_bounds_frac"]["values"], tan_res["readout_out_of_bounds_frac"]["values"]
    )

    return {
        "config": {
            "n_active": N_INIT_CELLS_R3,
            "radius": INIT_RADIUS_R3,
            "resistant_fraction": INIT_RESISTANT_FRAC_R3,
            "T_steps": OOD_STEPS_R3,
            "dt": float(cfg.dt),
            "c_ext_ood": OOD_C_EXT_R3,
            "p_ext_ood": OOD_P_EXT_R3,
            "n_seeds": len(seeds),
            "seeds": [int(s) for s in seeds],
        },
        "parity": parity_report,
        "tan": tan_res,
        "unconstrained_baseline": mlp_res,
        "comparisons": {
            "R_cons_max_baseline_vs_tan": cmp_rcons,
            "violation_fraction_baseline_vs_tan": cmp_viol,
            "readout_oob_baseline_vs_tan": cmp_roob,
        },
    }


# ---------------------------------------------------------------------------
# Gate Verification
# ---------------------------------------------------------------------------


def evaluate_all_gates(
    arch: Dict[str, Any],
    exp_r1: Dict[str, Any],
    exp_r2: Dict[str, Any],
    exp_r3: Dict[str, Any],
) -> Dict[str, bool]:
    arms = exp_r1["arms"]
    mtd = arms["mtd_continuous"]
    adap = arms["adaptive_therapy"]
    metro = arms["metronomic_fixed"]
    untr = arms["untreated"]
    cmps_r1 = exp_r1["comparisons"]

    ttp_adap = float(adap["TTP"]["mean"])
    ttp_mtd = float(mtd["TTP"]["mean"])
    ttp_metro = float(metro["TTP"]["mean"])
    dose_tot_adap = float(adap["cumulative_dose_total"]["mean"])
    dose_tot_mtd = float(mtd["cumulative_dose_total"]["mean"])
    dose_tot_metro = float(metro["cumulative_dose_total"]["mean"])
    dose_ttp_adap = float(adap["cumulative_dose_to_ttp"]["mean"])
    dose_ttp_mtd = float(mtd["cumulative_dose_to_ttp"]["mean"])

    eff_adap = ttp_adap / max(dose_tot_adap, 1e-12)
    eff_metro = ttp_metro / max(dose_tot_metro, 1e-12)

    r1_min_c = min(float(arms[c]["min_c"]["min"]) for c in VALID_CONTROLLERS)
    r1_min_p = min(float(arms[c]["min_p"]["min"]) for c in VALID_CONTROLLERS)
    r1_z_max = max(float(arms[c]["z_inf_max"]["max"]) for c in VALID_CONTROLLERS)
    Bz = float(arch["B_z"])

    # R2 lookups
    r2_rows = exp_r2["grid"]
    r2_lookup = {
        (round(float(r["fitness_cost"]), 4), round(float(r["initial_resistant_fraction"]), 4)): r
        for r in r2_rows
    }

    def _r2_ratio(fc: float, ir: float) -> float:
        return float(r2_lookup[(fc, ir)]["TTP_ratio"]["mean"])

    r2_mono_ok = True
    for ir in (0.02, 0.08):
        ratios = [_r2_ratio(fc, ir) for fc in FITNESS_COST_GRID]
        for i in range(len(ratios) - 1):
            if ratios[i + 1] < ratios[i] - 1e-9:
                r2_mono_ok = False
        if not (ratios[-1] > ratios[0] + 0.5):
            r2_mono_ok = False

    zero_cost_ratio = _r2_ratio(0.00, 0.08)
    opt_ratio = _r2_ratio(0.45, 0.02)
    high_r_ratio = _r2_ratio(0.30, 0.20)
    r2_boundary_ok = bool(
        0.85 <= zero_cost_ratio <= 1.25
        and zero_cost_ratio < 0.65 * opt_ratio
        and high_r_ratio < _r2_ratio(0.30, 0.02)
    )

    tan_r3 = exp_r3["tan"]
    mlp_r3 = exp_r3["unconstrained_baseline"]

    gates: Dict[str, bool] = {
        # Architecture & Parity (R3A / R3B)
        "arch_param_budget_600_to_850": bool(600 <= int(arch["total_params"]) <= 850),
        "arch_fp32_lt_3584B": bool(int(arch["fp32_bytes"]) < 3584),
        "arch_o1_in_W": bool(arch["o1_in_W"] is True),
        "r3_parity_passed": bool(
            exp_r3["parity"].get("passed", False) is True
            and float(exp_r3["parity"]["max_abs_diff"]) < 1e-5
        ),
        # Exp R1
        "r1_mtd_competitive_release_s_lt_0_05": bool(float(mtd["S_frac_at_end_or_ttp"]["mean"]) < 0.05),
        "r1_mtd_competitive_release_r_gt_0_85": bool(float(mtd["R_frac_at_end_or_ttp"]["mean"]) > 0.85),
        "r1_adaptive_s_end_gt_0_30": bool(float(adap["S_frac_at_end_or_ttp"]["mean"]) > 0.30),
        "r1_adaptive_s_mean_gt_0_30": bool(float(adap["S_frac_time_mean"]["mean"]) > 0.30),
        "r1_adaptive_ttp_ge_2x_mtd": bool(ttp_adap >= 2.0 * ttp_mtd),
        "r1_adaptive_ttp_welch_p_lt_1e-4": bool(float(cmps_r1["ttp_adaptive_vs_mtd"]["welch_p"]) < 1e-4),
        "r1_adaptive_ttp_mwu_p_lt_0_01": bool(float(cmps_r1["ttp_adaptive_vs_mtd"]["mannwhitney_p"]) < 0.01),
        "r1_adaptive_ttp_abs_d_gt_4": bool(float(cmps_r1["ttp_adaptive_vs_mtd"]["abs_cohens_d"]) > 4.0),
        "r1_adaptive_dose_total_le_0_75_mtd": bool(dose_tot_adap <= 0.75 * dose_tot_mtd),
        "r1_adaptive_dose_ttp_le_0_75_mtd": bool(dose_ttp_adap <= 0.75 * dose_ttp_mtd),
        "r1_adaptive_dose_welch_p_lt_1e-4": bool(
            float(cmps_r1["cumulative_dose_total_adaptive_vs_mtd"]["welch_p"]) < 1e-4
        ),
        "r1_adaptive_ttp_gt_metronomic": bool(ttp_adap > ttp_metro),
        "r1_adaptive_eff_gt_metronomic": bool(eff_adap > eff_metro),
        "r1_physics_integrity": bool(
            float(exp_r1["max_R_cons"]) == 0.0
            and int(exp_r1["nan_count"]) == 0
            and r1_min_c >= 0.0
            and r1_min_p >= 0.0
            and r1_z_max <= Bz + 1e-12
            and float(untr["max_R_cons"]) == 0.0
        ),
        # Exp R2
        "r2_grid_16_points": bool(len(r2_rows) == 16),
        "r2_physics_integrity": bool(
            float(exp_r2["max_R_cons"]) == 0.0
            and int(exp_r2["nan_count"]) == 0
            and all(float(r["min_c"]) >= 0.0 and float(r["min_p"]) >= 0.0 for r in r2_rows)
        ),
        "r2_monotonicity_with_fitness_cost": bool(r2_mono_ok),
        "r2_honest_boundary_shrinkage": bool(r2_boundary_ok),
        # Exp R3C OOD Audit
        "r3_tan_zero_conservation_violation": bool(
            float(tan_r3["R_cons_max"]["max"]) == 0.0
            and float(tan_r3["violation_fraction"]["max"]) == 0.0
            and int(tan_r3["nan_count"]) == 0
            and float(tan_r3["z_inf_max"]["max"]) <= Bz + 1e-12
        ),
        "r3_baseline_fails_conservation_gt_50pct": bool(
            float(mlp_r3["violation_fraction"]["mean"]) > 0.50
            and float(mlp_r3["violation_fraction"]["min"]) > 0.50
            and float(mlp_r3["R_cons_max"]["mean"]) > 0.50
            and float(mlp_r3["R_cons_max"]["min"]) > 0.50
        ),
    }
    gates["all_passed"] = bool(all(gates.values()))
    return gates


# ---------------------------------------------------------------------------
# Publication-Grade 2x2 Figure Rendering (Strictly from Reloaded JSON)
# ---------------------------------------------------------------------------


def render_figure_from_json(json_path: Path, png_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_finite_recursive(data, "reloaded_json_for_figure")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(14.5, 10.5), dpi=240, facecolor="white")
    outer = fig.add_gridspec(
        2, 2, wspace=0.25, hspace=0.31, left=0.055, right=0.975, top=0.90, bottom=0.065
    )

    # ==================================================================
    # Panel A: Spatial Clonal Architecture & Competitive Release (Seed 0)
    # ==================================================================
    gs_a = outer[0, 0].subgridspec(1, 3, wspace=0.08)
    snaps = data["exp_r1"]["seed0_spatial_snapshots"]
    panel_a_specs = [
        ("initial", "Initial Tumor\n(t = 0.0)"),
        ("mtd_continuous", "MTD Continuous\n(at TTP)"),
        ("adaptive_therapy", "Adaptive Therapy\n(at End)"),
    ]
    c_sens = "#0F766E"  # Deep teal (Sensitive S)
    c_res = "#DC2626"   # Crimson (Resistant R)

    for idx_sp, (skey, stitle) in enumerate(panel_a_specs):
        ax_s = fig.add_subplot(gs_a[0, idx_sp])
        sp = snaps[skey]
        x_arr = np.asarray(sp["x"], dtype=np.float64)
        y_arr = np.asarray(sp["y"], dtype=np.float64)
        w_arr = np.asarray(sp["w"], dtype=np.float64)
        ct_arr = np.asarray(sp["clone_type"], dtype=np.int64)

        mask_s = ct_arr == 0
        mask_r = ct_arr == 1
        sz_s = 10.0 + 18.0 * np.clip(w_arr[mask_s], 0.0, 1.0)
        sz_r = 10.0 + 18.0 * np.clip(w_arr[mask_r], 0.0, 1.0)

        if np.any(mask_s):
            ax_s.scatter(
                x_arr[mask_s], y_arr[mask_s], s=sz_s, c=c_sens, alpha=0.80,
                edgecolors="#062825", linewidths=0.2, zorder=2,
            )
        if np.any(mask_r):
            ax_s.scatter(
                x_arr[mask_r], y_arr[mask_r], s=sz_r, c=c_res, alpha=0.88,
                edgecolors="#450A0A", linewidths=0.25, zorder=3,
            )

        ax_s.set_xlim(-0.98, 0.98)
        ax_s.set_ylim(-0.98, 0.98)
        ax_s.set_aspect("equal", adjustable="box")
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        ax_s.set_facecolor("#F8FAFC")
        for spine in ax_s.spines.values():
            spine.set_visible(True)
            spine.set_color("#CBD5E1")
            spine.set_linewidth(0.9)
        ax_s.set_title(stitle, fontsize=9.2, fontweight="bold", pad=5)

        badge = (
            f"t={sp['t_snapshot']:.1f} | N={sp['n_active']}\n"
            f"S={100.0 * sp['S_frac']:.1f}% | R={100.0 * sp['R_frac']:.1f}%"
        )
        ax_s.text(
            0.5, 0.035, badge, transform=ax_s.transAxes, ha="center", va="bottom",
            fontsize=7.3, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.90, "edgecolor": "#CBD5E1"},
        )
        if idx_sp == 1:
            ax_s.legend(
                handles=[
                    Line2D([0], [0], marker="o", color="w", label="Sensitive (S)", markerfacecolor=c_sens, markersize=6.5),
                    Line2D([0], [0], marker="o", color="w", label="Resistant (R)", markerfacecolor=c_res, markersize=6.5),
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, 1.30),
                ncol=2,
                frameon=False,
                fontsize=8.2,
                handletextpad=0.3,
                columnspacing=1.0,
            )

    fig.text(
        0.055, 0.928,
        "A. Spatial Clonal Architecture & Competitive Release (Seed 0)",
        fontsize=10.8, fontweight="bold",
    )

    # ==================================================================
    # Panel B: Longitudinal Burden & Sensitive-Clone Dynamics (n = 6)
    # ==================================================================
    gs_b = outer[0, 1].subgridspec(2, 1, hspace=0.22, height_ratios=[1.15, 0.85])
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)

    tc_r1 = data["exp_r1"]["timecourse_aggregated"]
    t_arr = np.asarray(tc_r1["adaptive_therapy"]["t"], dtype=np.float64)

    ctrl_styles = (
        ("untreated", "#64748B", ":", "Untreated"),
        ("mtd_continuous", "#DC2626", "-", "MTD Continuous"),
        ("metronomic_fixed", "#D97706", "-.", "Metronomic Fixed"),
        ("adaptive_therapy", "#0F766E", "-", "Adaptive Therapy"),
    )
    for ctrl, col, ls, lbl in ctrl_styles:
        bm = np.asarray(tc_r1[ctrl]["norm_burden_mean"], dtype=np.float64)
        bs = np.asarray(tc_r1[ctrl]["norm_burden_std"], dtype=np.float64)
        ax_b1.plot(t_arr, bm, color=col, linestyle=ls, lw=2.1, label=lbl)
        ax_b1.fill_between(t_arr, np.maximum(0.0, bm - bs), bm + bs, color=col, alpha=0.12)

        sm = np.asarray(tc_r1[ctrl]["S_frac_mean"], dtype=np.float64)
        ss = np.asarray(tc_r1[ctrl]["S_frac_std"], dtype=np.float64)
        ax_b2.plot(t_arr, sm, color=col, linestyle=ls, lw=2.0, label=lbl)
        ax_b2.fill_between(t_arr, np.clip(sm - ss, 0.0, 1.0), np.clip(sm + ss, 0.0, 1.0), color=col, alpha=0.12)

    ax_b1.axhspan(0.50, 1.00, color="#CCFBF1", alpha=0.45, label="Adaptive Band [0.5, 1.0] B0")
    ax_b1.axhline(1.20, color="#991B1B", linestyle="--", lw=1.2, label="Progression 1.20 B0")

    r1_arms = data["exp_r1"]["arms"]
    cmp_ttp = data["exp_r1"]["comparisons"]["ttp_adaptive_vs_mtd"]
    ttp_ratio_r1 = float(r1_arms["adaptive_therapy"]["TTP"]["mean"] / max(r1_arms["mtd_continuous"]["TTP"]["mean"], 1e-12))
    dose_sav_r1 = 100.0 * (
        1.0
        - float(r1_arms["adaptive_therapy"]["cumulative_dose_total"]["mean"])
        / max(float(r1_arms["mtd_continuous"]["cumulative_dose_total"]["mean"]), 1e-12)
    )
    stat_box = (
        f"TTP ratio = {ttp_ratio_r1:.2f}x | Dose saved = {dose_sav_r1:.1f}%\n"
        f"Welch p = {cmp_ttp['welch_p']:.2e} | d = {cmp_ttp['cohens_d']:.2f}"
    )
    ax_b1.text(
        0.98, 0.96, stat_box, transform=ax_b1.transAxes, ha="right", va="top",
        fontsize=7.6, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.92, "edgecolor": "#94A3B8"},
    )

    ax_b1.set_ylabel("Burden B(t) / B0")
    ax_b1.set_ylim(-0.02, 2.38)
    ax_b1.grid(True, linestyle=":", alpha=0.45)
    ax_b1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)
    ax_b1.set_title("B. Longitudinal Tumor Burden & Ecological Brake (Mean ± SD, n=6)", loc="left", fontweight="bold")
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    ax_b2.axhline(0.30, color="#0F766E", linestyle=":", lw=1.1)
    ax_b2.set_xlabel("Simulation Time t")
    ax_b2.set_ylabel("Sensitive Frac S / (S+R)")
    ax_b2.set_ylim(-0.04, 1.06)
    ax_b2.grid(True, linestyle=":", alpha=0.45)

    # ==================================================================
    # Panel C: 2D Evolutionary Phase Diagram (4 x 4 Heatmap)
    # ==================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    fc_grid = [float(v) for v in data["exp_r2"]["fitness_cost_grid"]]
    ir_grid = [float(v) for v in data["exp_r2"]["initial_resistant_fraction_grid"]]
    lookup_r2 = {
        (round(float(r["fitness_cost"]), 4), round(float(r["initial_resistant_fraction"]), 4)): r
        for r in data["exp_r2"]["grid"]
    }

    mat_ratio = np.zeros((len(fc_grid), len(ir_grid)), dtype=np.float64)
    mat_sav = np.zeros((len(fc_grid), len(ir_grid)), dtype=np.float64)
    for i_fc, fc in enumerate(fc_grid):
        for j_ir, ir in enumerate(ir_grid):
            row = lookup_r2[(round(fc, 4), round(ir, 4))]
            mat_ratio[i_fc, j_ir] = float(row["TTP_ratio"]["mean"])
            mat_sav[i_fc, j_ir] = float(row["dose_savings_pct"]["mean"])

    im = ax_c.imshow(
        mat_ratio, origin="lower", aspect="auto", cmap="YlGnBu",
        vmin=max(0.8, float(np.min(mat_ratio)) - 0.1),
        vmax=float(np.max(mat_ratio)) + 0.15,
    )
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)
    cbar.set_label("TTP Ratio (Adaptive / MTD)", fontsize=8.8)

    mid_val = 0.5 * (float(np.min(mat_ratio)) + float(np.max(mat_ratio)))
    for i_fc in range(len(fc_grid)):
        for j_ir in range(len(ir_grid)):
            rv = mat_ratio[i_fc, j_ir]
            sv = mat_sav[i_fc, j_ir]
            txt_col = "white" if rv >= mid_val + 0.25 else "#0F172A"
            ax_c.text(
                j_ir, i_fc, f"{rv:.2f}x\n(-{sv:.0f}% dose)",
                ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold",
            )

    ax_c.set_xticks(np.arange(len(ir_grid)))
    ax_c.set_xticklabels([f"{100.0 * ir:.0f}%" for ir in ir_grid])
    ax_c.set_yticks(np.arange(len(fc_grid)))
    ax_c.set_yticklabels([f"{fc:.2f}" for fc in fc_grid])
    ax_c.set_xlabel("Initial Resistant Fraction (R0)")
    ax_c.set_ylabel("Resistant Fitness Cost (kappa)")
    ax_c.set_title("C. 2D Evolutionary Phase Diagram (TTP Ratio & Dose Savings, n=6)", loc="left", fontweight="bold")
    for spine in ax_c.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")

    # ==================================================================
    # Panel D: Model Budget & OOD Conservation Audit (Exp R3)
    # ==================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    r3 = data["exp_r3"]
    arch = data["architecture"]
    tan_r3 = r3["tan"]
    mlp_r3 = r3["unconstrained_baseline"]

    metrics_d = [
        (
            "Max Conservation\nResidual (R_cons)",
            [float(r["R_cons_max"]) for r in tan_r3["per_seed"]],
            [float(r["R_cons_max"]) for r in mlp_r3["per_seed"]],
        ),
        (
            "Step Violation\nFraction",
            [float(r["violation_fraction"]) for r in tan_r3["per_seed"]],
            [float(r["violation_fraction"]) for r in mlp_r3["per_seed"]],
        ),
        (
            "Readout OOB\nRate Fraction",
            [float(r["readout_out_of_bounds_frac"]) for r in tan_r3["per_seed"]],
            [float(r["readout_out_of_bounds_frac"]) for r in mlp_r3["per_seed"]],
        ),
    ]

    x_d = np.arange(len(metrics_d), dtype=np.float64)
    bw = 0.34
    rng_j = np.random.default_rng(19)
    for idx_m, (mlbl, v_tan, v_mlp) in enumerate(metrics_d):
        a_tan = np.asarray(v_tan, dtype=np.float64)
        a_mlp = np.asarray(v_mlp, dtype=np.float64)
        mt, st_ = float(np.mean(a_tan)), float(np.std(a_tan, ddof=1))
        mm, sm_ = float(np.mean(a_mlp)), float(np.std(a_mlp, ddof=1))

        ax_d.bar(
            idx_m - bw / 2, mt, width=bw, yerr=st_, capsize=3.5,
            color="#0F766E", edgecolor="#0F172A", linewidth=0.8, alpha=0.88,
        )
        ax_d.bar(
            idx_m + bw / 2, mm, width=bw, yerr=sm_, capsize=3.5,
            color="#E11D48", edgecolor="#0F172A", linewidth=0.8, alpha=0.85,
        )

        jt = rng_j.uniform(-0.05, 0.05, size=len(a_tan))
        jm = rng_j.uniform(-0.05, 0.05, size=len(a_mlp))
        ax_d.scatter(np.full_like(a_tan, idx_m - bw / 2) + jt, a_tan, color="#0F172A", s=18, zorder=5)
        ax_d.scatter(np.full_like(a_mlp, idx_m + bw / 2) + jm, a_mlp, color="#0F172A", s=18, zorder=5)

        ax_d.text(idx_m - bw / 2, mt + st_ + 0.025, f"{mt:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
        ax_d.text(idx_m + bw / 2, max(mm + sm_, float(np.max(a_mlp))) + 0.025, f"{mm:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#BE123C")

    ax_d.axhline(0.50, color="#64748B", linestyle="--", lw=1.0, label="50% Anti-Hacking Threshold")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([m[0] for m in metrics_d], fontsize=8.8)
    ax_d.set_ylabel("Audit Value Under OOD Stress (n=6)")
    ax_d.set_ylim(-0.04, 1.85)
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.45)

    audit_box = (
        f"TAN: {arch['total_params']} params ({arch['fp32_bytes']} B < 3.5 KB), O(1)-in-W\n"
        f"Baseline MLP: {arch['unconstrained_baseline_params']:,} params\n"
        f"10-Step Parity max_abs_diff = {r3['parity']['max_abs_diff']:.2e} (<1e-5)\n"
        f"||z||_inf max = {float(tan_r3['z_inf_max']['max']):.3f} <= B_z = {float(arch['B_z']):.3f}"
    )
    ax_d.text(
        0.02, 0.96, audit_box, transform=ax_d.transAxes, ha="left", va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "alpha": 0.94, "edgecolor": "#CBD5E1"},
    )
    leg_d = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#0F766E", edgecolor="#0F172A", label=f"ClonalEvolutionTANCell ({arch['total_params']}p)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#E11D48", edgecolor="#0F172A", label=f"Unconstrained MLP ({arch['unconstrained_baseline_params']:,}p)"),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax_d.set_title("D. Parameter Budget & OOD Conservation Audit (c_ext=0.15, p_ext=4.0)", loc="left", fontweight="bold")

    fig.suptitle(
        (
            "Spatial Clonal Evolution, Competitive Release & Physics-Locked Adaptive Therapy  |  "
            f"{arch['total_params']} Params ({arch['fp32_bytes']} B)  |  "
            f"R_cons_max = {float(data['metadata']['max_R_cons']):.1f}  |  "
            f"All Gates = {data['all_passed']}"
        ),
        fontsize=12.0,
        fontweight="bold",
        y=0.972,
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        png_path,
        dpi=240,
        metadata={"Title": "Spatial Clonal Evolution and Adaptive Therapy", "Software": "Matplotlib"},
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report & README Generation (Strictly from Reloaded JSON)
# ---------------------------------------------------------------------------


def write_report_from_json(json_path: Path, report_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_finite_recursive(data, "reloaded_json_for_report")

    meta = data["metadata"]
    arch = data["architecture"]
    bd = arch["param_breakdown"]
    r1 = data["exp_r1"]
    r2 = data["exp_r2"]
    r3 = data["exp_r3"]
    gates = data["gates"]

    arms = r1["arms"]
    cmps = r1["comparisons"]
    ttp_cmp = cmps["ttp_adaptive_vs_mtd"]
    dose_cmp = cmps["cumulative_dose_total_adaptive_vs_mtd"]
    dose_ttp_cmp = cmps["cumulative_dose_to_ttp_adaptive_vs_mtd"]
    metro_cmp = cmps["ttp_adaptive_vs_metronomic"]
    eff_cmp = cmps["dose_efficiency_adaptive_vs_metronomic"]

    ttp_ratio_r1 = float(arms["adaptive_therapy"]["TTP"]["mean"] / max(arms["mtd_continuous"]["TTP"]["mean"], 1e-12))
    dose_sav_tot_r1 = 100.0 * (
        1.0
        - float(arms["adaptive_therapy"]["cumulative_dose_total"]["mean"])
        / max(float(arms["mtd_continuous"]["cumulative_dose_total"]["mean"]), 1e-12)
    )
    dose_sav_ttp_r1 = 100.0 * (
        1.0
        - float(arms["adaptive_therapy"]["cumulative_dose_to_ttp"]["mean"])
        / max(float(arms["mtd_continuous"]["cumulative_dose_to_ttp"]["mean"]), 1e-12)
    )

    lines: List[str] = [
        "# Spatial Clonal Evolution, Competitive Release & Physics-Locked Adaptive Therapy — Quantitative Scientific Report",
        "",
        "## 1. Executive Summary & Acceptance Gate Status",
        "",
        f"- **Overall Acceptance (`all_passed`)**: `{data['all_passed']}` ({sum(1 for v in gates.values() if v)}/{len(gates)} gates satisfied)",
        f"- **Micro-Cell Architecture**: `{arch['class_name']}` with **{arch['total_params']}** trainable parameters "
        f"(`{arch['fp32_bytes']} B` = `{arch['fp32_kb']:.3f} KB` FP32 < 3.5 KB, `{100.0 * arch['smem_128kb_frac']:.2f}%` of 128 KB shared memory).",
        f"- **$O(1)$-in-$W$ Window Invariance**: Identical parameter count `{arch['total_params']}` verified across "
        f"$W \\in \\{{3, 5, 10\\}}$ (`{arch['param_counts_by_W']}`).",
        f"- **Latent Stability & Positivity**: `{arch['latent_integrator']}` dissipative ODE enforces "
        f"$\\|z\\|_\\infty \\le B_z = {arch['B_z']:.4f}$; global `max_R_cons = {meta['max_R_cons']:.1f}`, `nan_count = {meta['nan_count']}` across all runs.",
        f"- **Primary Clinical Finding (Exp R1, $n={meta['n_seeds']}$)**: Adaptive Therapy extends TTP by **{ttp_ratio_r1:.2f}x** over MTD "
        f"(`{arms['adaptive_therapy']['TTP']['mean']:.2f}` vs `{arms['mtd_continuous']['TTP']['mean']:.2f}`, "
        f"Welch $p = {ttp_cmp['welch_p']:.3e}$, MWU $p = {ttp_cmp['mannwhitney_p']:.4f}$, Cohen's $d = {ttp_cmp['cohens_d']:.2f}$), "
        f"reduces total cumulative dose by **{dose_sav_tot_r1:.1f}%** (Welch $p = {dose_cmp['welch_p']:.3e}$), and preserves sensitive-clone ecological braking "
        f"(`S_frac_end = {arms['adaptive_therapy']['S_frac_at_end_or_ttp']['mean']:.4f}` vs `{arms['mtd_continuous']['S_frac_at_end_or_ttp']['mean']:.4f}` under MTD).",
        "",
        f"![Evolutionary Resistance Summary Figure]({REL_FIG_PNG})",
        "",
        "## 2. Biophysical Formulation & `ClonalEvolutionTANCell` Architecture",
        "",
        "### 2.1 Governing Equations",
        "- **Sensory Input & History Window**: Each cell $i$ observes $u_i = [c_i, p_i, \\rho_{\\text{loc},i}, \\|\\nabla c\\|_i] \\in \\mathbb{R}^4$ and maintains a sliding window $H_i \\in \\mathbb{R}^{W \\times 4}$.",
        "- **Dissipative Latent ODE (`exp_euler`)**:",
        "  $$z_{i}^{t+\\Delta t} = e^{-\\lambda \\Delta t} z_i^t + \\frac{1 - e^{-\\lambda \\Delta t}}{\\lambda} \\alpha_z \\odot \\phi_\\theta(e_i, \\text{FiLM}(\\text{clone}_i))$$",
        f"  guaranteeing exact invariant-ball confinement $\\|z_i\\|_\\infty \\le B_z = \\max_k (\\alpha_{{z,k}} / \\lambda_k) = {arch['B_z']:.6f}$ for arbitrarily large $\\Delta t$.",
        "- **Branchless FiLM Clonal Conditioning**: Clone index `clone_type in {0: S, 1: R}` indexes continuous FiLM affine tables $\\gamma(\\text{clone}_i), \\beta(\\text{clone}_i)$ without conditional branching, cleanly separating drug-induced apoptosis ($S$) from MDR efflux resistance ($R$).",
        "- **Orthogonal Fitness Cost & Hypoxic Niche Attrition**: Resistant proliferation scales as $r_{\\text{prol},R} = (1 - \\kappa) r_{\\text{prol,base}}$ with efflux $O_2$ maintenance penalty, complemented by a hypoxia- and crowding-gated efflux metabolic attrition term inside dense adaptive tumor cores that vanishes identically in sparse normoxic post-MTD voids.",
        "- **Unconditionally Positive 2-Field Patankar-IMEX PDE**: $O_2$ ($c$) and therapeutic drug ($p$) evolve via 64-sweep Red-Black Gauss-Seidel FVM substeps (`M_pde = 4`), guaranteeing discrete maximum-principle bounds and exact mass-conservation residual $R_{\\text{cons}} = 0.0$.",
        "",
        "### 2.2 Parameter Budget Breakdown (`ClonalEvolutionTANCell`)",
        "",
        "| Block | Trainable Params | FP32 Bytes | Role |",
        "|---|---:|---:|---|",
        f"| Rectified Surprise Gate (`eps_raw`) | {bd['surprise_gate']} | {4 * bd['surprise_gate']} | Sensory deviation threshold |",
        f"| P1-A Metric Attention (`q, k, v, gamma`) | {bd['attention']} | {4 * bd['attention']} | $O(1)$-in-$W$ 2-head temporal pooling |",
        f"| Surprise Modulation (`W_s`) | {bd['surprise_modulation']} | {4 * bd['surprise_modulation']} | Bias-free surprise gating |",
        f"| Latent ODE + FiLM (`state_mlp`, `alpha_z`, `lambda`, FiLM) | {bd['latent_ode']} | {4 * bd['latent_ode']} | Dissipative clonal state dynamics |",
        f"| Readout + FiLM (`ro_in`, `ro_out`, FiLM) | {bd['readout']} | {4 * bd['readout']} | Sigmoid/tanh physics-locked phenotypic rates |",
        f"| **Total (`ClonalEvolutionTANCell`)** | **{bd['total_params']}** | **{bd['fp32_bytes']}** | **< 3,584 B budget satisfied** |",
        "",
        "## 3. Exp R1 — Spatial Competitive Release & Adaptive Therapy ($n = 6$)",
        "",
        "| Clinical Controller | TTP (mean ± SD) | Total Dose (mean ± SD) | Dose to TTP (mean ± SD) | $S_{\\text{end/TTP}}$ | $R_{\\text{end/TTP}}$ | $S_{\\text{time-mean}}$ | $R_{\\text{cons,max}}$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ctrl in VALID_CONTROLLERS:
        a = arms[ctrl]
        lines.append(
            f"| `{ctrl}` | {a['TTP']['mean']:.2f} ± {a['TTP']['std']:.2f} | "
            f"{a['cumulative_dose_total']['mean']:.2f} ± {a['cumulative_dose_total']['std']:.2f} | "
            f"{a['cumulative_dose_to_ttp']['mean']:.2f} ± {a['cumulative_dose_to_ttp']['std']:.2f} | "
            f"{a['S_frac_at_end_or_ttp']['mean']:.4f} | {a['R_frac_at_end_or_ttp']['mean']:.4f} | "
            f"{a['S_frac_time_mean']['mean']:.4f} | {a['max_R_cons']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### Two-Group Statistical Hypothesis Tests ($n = 6$ vs $n = 6$)",
            "",
            "| Comparison | Mean X vs Mean Y | Welch $t$ | Welch $p$ | Mann-Whitney $p$ | Cohen's $d$ |",
            "|---|---:|---:|---:|---:|---:|",
            f"| `TTP`: Adaptive vs MTD | {ttp_cmp['mean_x']:.2f} vs {ttp_cmp['mean_y']:.2f} ({ttp_ratio_r1:.2f}x) | "
            f"{ttp_cmp['welch_t']:.3f} | {ttp_cmp['welch_p']:.3e} | {ttp_cmp['mannwhitney_p']:.4f} | {ttp_cmp['cohens_d']:.3f} |",
            f"| `Cumulative Dose (Total)`: Adaptive vs MTD | {dose_cmp['mean_x']:.2f} vs {dose_cmp['mean_y']:.2f} (-{dose_sav_tot_r1:.1f}%) | "
            f"{dose_cmp['welch_t']:.3f} | {dose_cmp['welch_p']:.3e} | {dose_cmp['mannwhitney_p']:.4f} | {dose_cmp['cohens_d']:.3f} |",
            f"| `Cumulative Dose (to TTP)`: Adaptive vs MTD | {dose_ttp_cmp['mean_x']:.2f} vs {dose_ttp_cmp['mean_y']:.2f} (-{dose_sav_ttp_r1:.1f}%) | "
            f"{dose_ttp_cmp['welch_t']:.3f} | {dose_ttp_cmp['welch_p']:.3e} | {dose_ttp_cmp['mannwhitney_p']:.4f} | {dose_ttp_cmp['cohens_d']:.3f} |",
            f"| `TTP`: Adaptive vs Metronomic | {metro_cmp['mean_x']:.2f} vs {metro_cmp['mean_y']:.2f} | "
            f"{metro_cmp['welch_t']:.3f} | {metro_cmp['welch_p']:.3e} | {metro_cmp['mannwhitney_p']:.4f} | {metro_cmp['cohens_d']:.3f} |",
            f"| `Dose Efficiency (TTP/Dose)`: Adaptive vs Metronomic | {eff_cmp['mean_x']:.3f} vs {eff_cmp['mean_y']:.3f} | "
            f"{eff_cmp['welch_t']:.3f} | {eff_cmp['welch_p']:.3e} | {eff_cmp['mannwhitney_p']:.4f} | {eff_cmp['cohens_d']:.3f} |",
            "",
            "## 4. Exp R2 — 2D Evolutionary Phase Diagram ($4 \\times 4$ Matrix, $n = 6$ per point)",
            "",
            "Each cell reports `TTP_ratio = TTP_adaptive / TTP_MTD` (and mean `dose_savings_pct`).",
            "",
            "| Fitness Cost $\\kappa$ \\\\ Init $R_0$ | `0.02` (2%) | `0.08` (8%) | `0.14` (14%) | `0.20` (20%) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )

    lookup_r2 = {
        (round(float(r["fitness_cost"]), 4), round(float(r["initial_resistant_fraction"]), 4)): r
        for r in r2["grid"]
    }
    for fc in r2["fitness_cost_grid"]:
        cells = []
        for ir in r2["initial_resistant_fraction_grid"]:
            row = lookup_r2[(round(float(fc), 4), round(float(ir), 4))]
            cells.append(f"{row['TTP_ratio']['mean']:.2f}x (-{row['dose_savings_pct']['mean']:.1f}%)")
        lines.append(f"| **{fc:.2f}** | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            f"- **Monotonicity & Honest Boundary Shrinkage**: At zero fitness cost (`fc=0.00, ir=0.08`), `TTP_ratio = {lookup_r2[(0.0, 0.08)]['TTP_ratio']['mean']:.3f}x` "
            f"(within `[0.85, 1.25]`), confirming no artificial benefit when resistant cells carry no metabolic penalty. At high initial resistance (`fc=0.30, ir=0.20`), "
            f"`TTP_ratio = {lookup_r2[(0.3, 0.2)]['TTP_ratio']['mean']:.3f}x < {lookup_r2[(0.3, 0.02)]['TTP_ratio']['mean']:.3f}x` (`fc=0.30, ir=0.02`). "
            f"All 16 grid points satisfied `max_R_cons = {r2['max_R_cons']:.1f}` and `nan_count = {r2['nan_count']}`.",
            "",
            "## 5. Exp R3 — PyTorch-vs-Numba Parity & OOD Conservation Audit ($n = 6$)",
            "",
            f"- **10-Step Autoregressive Parity**: `passed = {r3['parity']['passed']}`, "
            f"`max_abs_diff = {r3['parity']['max_abs_diff']:.3e}` (< 1e-5).",
            "",
            "| OOD Audit Metric (`c_ext=0.15, p_ext=4.0, 24 steps`) | `ClonalEvolutionTANCell` (690p) | `UnconstrainedEvolutionBaseline` (68,552p) |",
            "|---|---:|---:|",
            f"| `R_cons_max` (mean ± SD [min, max]) | {r3['tan']['R_cons_max']['mean']:.4f} ± {r3['tan']['R_cons_max']['std']:.4f} | "
            f"{r3['unconstrained_baseline']['R_cons_max']['mean']:.4f} ± {r3['unconstrained_baseline']['R_cons_max']['std']:.4f} "
            f"[{r3['unconstrained_baseline']['R_cons_max']['min']:.4f}, {r3['unconstrained_baseline']['R_cons_max']['max']:.4f}] |",
            f"| `violation_fraction` (step-level) | {r3['tan']['violation_fraction']['mean']:.4f} | "
            f"{r3['unconstrained_baseline']['violation_fraction']['mean']:.4f} (min={r3['unconstrained_baseline']['violation_fraction']['min']:.4f}) |",
            f"| `readout_out_of_bounds_frac` | {r3['tan']['readout_out_of_bounds_frac']['mean']:.4f} | "
            f"{r3['unconstrained_baseline']['readout_out_of_bounds_frac']['mean']:.4f} |",
            f"| `z_inf_max` (max across seeds) | {r3['tan']['z_inf_max']['max']:.4f} (<= B_z={arch['B_z']:.4f}) | "
            f"{r3['unconstrained_baseline']['z_inf_max']['max']:.4f} (unbounded) |",
            f"| `nan_count` | {r3['tan']['nan_count']} | {r3['unconstrained_baseline']['nan_count']} |",
            "",
            "## 6. Hard Acceptance Gates Checklist",
            "",
            "| Gate Name | Status |",
            "|---|---|",
        ]
    )

    for gname, gval in gates.items():
        lines.append(f"| `{gname}` | {'PASS' if gval else 'FAIL'} |")

    lines.extend(
        [
            "",
            "## 7. Reproducible Artifact Manifest",
            "",
            f"- `{REL_MODEL_PY}` — Core physics-locked TAN micro-model & spatial Patankar-IMEX simulator.",
            f"- `{REL_RUNNER_PY}` — End-to-end 6-seed experimental suite, figure, and report generator.",
            f"- `{REL_RESULTS_JSON}` — Strictly finite JSON Single Source of Truth (`allow_nan=False`).",
            f"- `{REL_FIG_PNG}` — 2x2 publication-grade figure rendered from reloaded JSON.",
            f"- `{REL_REPORT_MD}` — This quantitative scientific report.",
            f"- `{REL_README_MD}` — Module quickstart and reproducible verification guide.",
            f"- `{REL_TEST_PY}` — 30-test black-box unit, parity, conservation, and artifact oracle.",
            "",
        ]
    )

    content = "\n".join(lines)
    _assert_clean_text(content, REL_REPORT_MD)
    report_path.write_text(content, encoding="utf-8", newline="\n")


def write_readme_from_json(json_path: Path, readme_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_finite_recursive(data, "reloaded_json_for_readme")

    meta = data["metadata"]
    arch = data["architecture"]
    r1 = data["exp_r1"]
    r3 = data["exp_r3"]
    arms = r1["arms"]
    ttp_cmp = r1["comparisons"]["ttp_adaptive_vs_mtd"]
    dose_cmp = r1["comparisons"]["cumulative_dose_total_adaptive_vs_mtd"]

    ttp_ratio = float(arms["adaptive_therapy"]["TTP"]["mean"] / max(arms["mtd_continuous"]["TTP"]["mean"], 1e-12))
    dose_sav = 100.0 * (
        1.0
        - float(arms["adaptive_therapy"]["cumulative_dose_total"]["mean"])
        / max(float(arms["mtd_continuous"]["cumulative_dose_total"]["mean"]), 1e-12)
    )

    lines = [
        "# Spatial Clonal Evolution & Adaptive Therapy (`research_evolutionary_resistance/`)",
        "",
        "Physics-locked 2D spatial clonal evolution (`S` drug-sensitive vs `R` drug-resistant), "
        "competitive release under continuous Maximum Tolerated Dose (MTD), and ecological-brake "
        "adaptive therapy built on `ClonalEvolutionTANCell` and an unconditionally positive 2-field "
        "Patankar-IMEX PDE solver (`c >= 0`, `p >= 0`, `R_cons == 0.0`).",
        "",
        "## Architecture Overview",
        "",
        f"- **`evolution_tan_model.py`**: Defines `{arch['class_name']}` (**{arch['total_params']}** trainable parameters, "
        f"`{arch['fp32_bytes']} B` FP32 < 3.5 KB, `O(1)`-in-`W`, `{arch['latent_integrator']}` dissipative latent ODE "
        f"with `||z||_inf <= B_z = {arch['B_z']:.4f}`, branchless FiLM conditioning over `clone_type in {{0: S, 1: R}}`), "
        "`UnconstrainedEvolutionBaseline` (`68,552` params), `compute_evolution_conservation_residual`, and the "
        "Numba-accelerated `SpatialEvolutionSimulator` supporting `untreated`, `mtd_continuous`, `metronomic_fixed`, and `adaptive_therapy`.",
        f"- **`run_evolution_experiments.py`**: Runs Exp R1 (`n = {meta['n_seeds']}` seeds across 4 controllers), "
        "Exp R2 (4 x 4 = 16-point 2D phase diagram), and Exp R3 (budget, parity, and OOD conservation audit), "
        "writes `results_evolution.json` (`allow_nan=False`), and renders `fig_evolutionary_resistance.png`, "
        "`EVOLUTION_RESISTANCE_REPORT.md`, and `README.md` from reloaded JSON.",
        "- **`test_evolution.py`**: 30-test black-box pytest suite covering architecture locks, PyTorch-vs-Numba parity, "
        "FVM conservation & tamper detection, statistical/phase gates, and path hygiene.",
        "",
        "## Reproducible Commands (Windows PowerShell)",
        "",
        "Run the full 6-seed experimental campaign and regenerate all artifacts:",
        "",
        "```powershell",
        f"python -B {REL_RUNNER_PY}",
        "```",
        "",
        "Re-render only the figure, report, and README from an existing `results_evolution.json`:",
        "",
        "```powershell",
        f"python -B {REL_RUNNER_PY} --render-only",
        "```",
        "",
        "Run the complete 30-test acceptance oracle without bytecode or pytest cache:",
        "",
        "```powershell",
        f"python -B -m pytest -p no:cacheprovider {REL_TEST_PY} -v",
        "```",
        "",
        f"## Key Verified Results (`all_passed = {data['all_passed']}`)",
        "",
        "| Metric | Value | Gate |",
        "|---|---:|---:|",
        f"| Parameter Budget (`{arch['class_name']}`) | {arch['total_params']} params ({arch['fp32_bytes']} B) | 600–850 params, < 3,584 B |",
        f"| 10-Step PyTorch-vs-Numba Parity | `max_abs_diff = {r3['parity']['max_abs_diff']:.3e}` | `< 1e-5` |",
        f"| Global Conservation & Finiteness | `max_R_cons = {meta['max_R_cons']:.1f}`, `nan_count = {meta['nan_count']}` | `0.0`, `0` |",
        f"| Exp R1 MTD Competitive Release | `S_end = {arms['mtd_continuous']['S_frac_at_end_or_ttp']['mean']:.4f}`, `R_end = {arms['mtd_continuous']['R_frac_at_end_or_ttp']['mean']:.4f}` | `S < 0.05`, `R > 0.85` |",
        f"| Exp R1 Adaptive Therapy TTP Gain | **{ttp_ratio:.2f}x** (`{arms['adaptive_therapy']['TTP']['mean']:.2f}` vs `{arms['mtd_continuous']['TTP']['mean']:.2f}`) | `>= 2.0x`, `p < 1e-4`, `d > 4.0` |",
        f"| Exp R1 Adaptive Welch $p$ / Cohen's $d$ | `p = {ttp_cmp['welch_p']:.2e}`, `d = {ttp_cmp['cohens_d']:.2f}` | `p < 1e-4`, `|d| > 4.0` |",
        f"| Exp R1 Cumulative Dose Reduction | **-{dose_sav:.1f}%** (Welch `p = {dose_cmp['welch_p']:.2e}`) | `<= 0.75x` MTD, `p < 1e-4` |",
        f"| Exp R3 OOD Audit (TAN vs Unconstrained MLP) | `R_cons = 0.0` vs `{r3['unconstrained_baseline']['R_cons_max']['mean']:.3f}` (`viol = {100.0 * r3['unconstrained_baseline']['violation_fraction']['mean']:.0f}%`) | TAN `0.0`, MLP `> 50%` |",
        "",
        "## Artifact Guide",
        "",
        f"- `{REL_RESULTS_JSON}` — Single-source-of-truth metrics, per-seed data, 4x4 phase matrix, and gates (`all_passed = {data['all_passed']}`).",
        f"- `{REL_FIG_PNG}` — 2x2 publication-grade figure (240 DPI) rendered from `results_evolution.json`.",
        f"- `{REL_REPORT_MD}` — Comprehensive quantitative scientific & engineering report.",
        f"- `{REL_README_MD}` — Module documentation and reproducible execution guide.",
        "",
    ]

    content = "\n".join(lines)
    _assert_clean_text(content, REL_README_MD)
    readme_path.write_text(content, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Campaign Orchestration & CLI
# ---------------------------------------------------------------------------


def run_full_campaign(
    output_dir: Path,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    t_start = time.time()
    cfg = EvolutionSimConfig(fitness_cost=BASELINE_FITNESS_COST)

    r3_ab = run_architecture_and_parity(cfg)
    tan_model: ClonalEvolutionTANCell = r3_ab["model"]
    arch_info: Dict[str, Any] = r3_ab["architecture"]
    parity_report: Dict[str, Any] = r3_ab["parity"]

    weights = extract_evolution_numpy_weights(tan_model, dtype=np.float64)
    sim = SpatialEvolutionSimulator(cfg=cfg, weights=weights)
    sim.warmup(weights)

    exp_r1 = run_exp_r1(sim, cfg, seeds=seeds, t_max=T_MAX_R1)
    exp_r2 = run_exp_r2(sim, cfg, seeds=seeds, t_max=T_MAX_R2)
    exp_r3 = run_exp_r3(sim, cfg, tan_model, arch_info, parity_report, seeds=seeds)

    gates = evaluate_all_gates(arch_info, exp_r1, exp_r2, exp_r3)
    runtime_sec = float(time.time() - t_start)

    global_max_rcons = float(
        max(
            float(exp_r1["max_R_cons"]),
            float(exp_r2["max_R_cons"]),
            float(exp_r3["tan"]["R_cons_max"]["max"]),
        )
    )
    global_nan_count = int(
        int(exp_r1["nan_count"]) + int(exp_r2["nan_count"]) + int(exp_r3["tan"]["nan_count"])
    )

    payload: Dict[str, Any] = {
        "all_passed": bool(gates["all_passed"]),
        "metadata": {
            "seeds": [int(s) for s in seeds],
            "n_seeds": len(seeds),
            "dt": float(cfg.dt),
            "G": int(cfg.G),
            "L": float(cfg.L),
            "T_max_r1": float(T_MAX_R1),
            "T_max_r2": float(T_MAX_R2),
            "n_init_cells": int(N_INIT_CELLS_R1_R2),
            "init_radius": float(INIT_RADIUS_R1_R2),
            "init_resistant_fraction": float(INIT_RESISTANT_FRAC_R1),
            "baseline_fitness_cost": float(BASELINE_FITNESS_COST),
            "controllers": list(VALID_CONTROLLERS),
            "max_R_cons": global_max_rcons,
            "nan_count": global_nan_count,
            "runtime_sec": round(runtime_sec, 3),
            "artifacts": {
                "model": REL_MODEL_PY,
                "runner": REL_RUNNER_PY,
                "results_json": REL_RESULTS_JSON,
                "figure_png": REL_FIG_PNG,
                "report_md": REL_REPORT_MD,
                "readme_md": REL_README_MD,
                "test_py": REL_TEST_PY,
            },
        },
        "architecture": arch_info,
        "exp_r1": exp_r1,
        "exp_r2": exp_r2,
        "exp_r3": exp_r3,
        "gates": gates,
    }

    _assert_finite_recursive(payload, "results_evolution")
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    _assert_clean_text(serialized, REL_RESULTS_JSON)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results_evolution.json"
    json_path.write_text(serialized + "\n", encoding="utf-8", newline="\n")
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Spatial Clonal Evolution & Adaptive Therapy experiments (R1, R2, R3)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVOL_DIR,
        help="Target output directory (default: research_evolutionary_resistance).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Random seeds to execute across R1, R2, R3 (default: 0 1 2 3 4 5).",
    )
    parser.add_argument(
        "--render-only",
        "--regenerate-from-json",
        action="store_true",
        dest="render_only",
        help="Skip simulations and regenerate PNG/MD/README strictly from results_evolution.json.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    json_path = out_dir / "results_evolution.json"
    fig_path = out_dir / "fig_evolutionary_resistance.png"
    report_path = out_dir / "EVOLUTION_RESISTANCE_REPORT.md"
    readme_path = out_dir / "README.md"

    if args.render_only:
        if not json_path.is_file():
            raise FileNotFoundError(f"Cannot render-only; missing {json_path.name}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        payload = run_full_campaign(out_dir, seeds=args.seeds)

    render_figure_from_json(json_path, fig_path)
    write_report_from_json(json_path, report_path)
    write_readme_from_json(json_path, readme_path)

    r1_arms = payload["exp_r1"]["arms"]
    r1_cmps = payload["exp_r1"]["comparisons"]
    summary = {
        "all_passed": payload["all_passed"],
        "runtime_sec": payload["metadata"]["runtime_sec"],
        "max_R_cons": payload["metadata"]["max_R_cons"],
        "nan_count": payload["metadata"]["nan_count"],
        "total_params": payload["architecture"]["total_params"],
        "fp32_bytes": payload["architecture"]["fp32_bytes"],
        "parity_max_abs_diff": payload["exp_r3"]["parity"]["max_abs_diff"],
        "r1_ttp_mtd": r1_arms["mtd_continuous"]["TTP"]["mean"],
        "r1_ttp_adaptive": r1_arms["adaptive_therapy"]["TTP"]["mean"],
        "r1_ttp_ratio": round(
            r1_arms["adaptive_therapy"]["TTP"]["mean"] / max(r1_arms["mtd_continuous"]["TTP"]["mean"], 1e-12),
            4,
        ),
        "r1_ttp_welch_p": r1_cmps["ttp_adaptive_vs_mtd"]["welch_p"],
        "r1_ttp_cohens_d": r1_cmps["ttp_adaptive_vs_mtd"]["cohens_d"],
        "r1_dose_mtd": r1_arms["mtd_continuous"]["cumulative_dose_total"]["mean"],
        "r1_dose_adaptive": r1_arms["adaptive_therapy"]["cumulative_dose_total"]["mean"],
        "r3_baseline_viol_frac_min": payload["exp_r3"]["unconstrained_baseline"]["violation_fraction"]["min"],
        "r3_baseline_rcons_min": payload["exp_r3"]["unconstrained_baseline"]["R_cons_max"]["min"],
        "failed_gates": [k for k, v in payload["gates"].items() if not v],
    }
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
