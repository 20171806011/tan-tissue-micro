"""Unified orchestrator for extended verification suite (E1, E2, E3).

Runs:
  - E1: Real 3D O(N) spheroid vs 2D disk oxygen transport scaling & N >= 20,000 rollout
  - E2: Minimal perturbation protocol P_min identifiability & gauge nullspace collapse
  - E3: Closed-loop evolutionary drug-schedule optimization with TriModalTrustMonitor

Generates:
  - results_extended.json (strict finite JSON with acceptance_gates)
  - fig_e1_3d_spheroid.png
  - fig_e2_pmin_ablation.png
  - fig_e3_closed_loop_control.png
  - EXTENDED_REPORT.md (programmatically rendered from serialized JSON)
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

_EXT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXT_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
from datetime import datetime, timezone
import json
import math
import platform
import re
import time
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import torch

from exp_e1_3d_spheroid import run_e1_3d_spheroid
from exp_e2_pmin_identifiability import run_e2_pmin_identifiability
from exp_e3_closed_loop_control import run_e3_closed_loop_control


def _strip_private_keys(obj: Any) -> Any:
    """Recursively remove any dictionary keys starting with '_'."""
    if isinstance(obj, dict):
        return {k: _strip_private_keys(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    if isinstance(obj, tuple):
        return [_strip_private_keys(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _strip_private_keys(obj.tolist())
    return obj


def _sanitize_checkpoint_path(raw_path: Any) -> str:
    """Return a repo-relative POSIX path or basename, never an absolute OS/user path."""
    s = str(raw_path)
    p = Path(s)
    if p.is_absolute():
        resolved = p.resolve()
        repo_resolved = _REPO_ROOT.resolve()
        if resolved.is_relative_to(repo_resolved):
            return resolved.relative_to(repo_resolved).as_posix()
        return resolved.name
    candidate = (_REPO_ROOT / p).resolve()
    repo_resolved = _REPO_ROOT.resolve()
    if candidate.is_relative_to(repo_resolved):
        return candidate.relative_to(repo_resolved).as_posix()
    return p.name


_SENSITIVE_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:[\\/]"),
    re.compile(r"(?:^|[\s\"'`])\\\\[^\\\s]"),
    re.compile(r"(?i)(?:\\|/)users(?:\\|/)"),
)


def _assert_no_sensitive_paths(obj: Any, prefix: str = "$") -> None:
    """Ensure no absolute Windows drive, UNC, or OS user paths leak into outputs."""
    if isinstance(obj, str):
        for pat in _SENSITIVE_PATH_PATTERNS:
            if pat.search(obj):
                raise ValueError(f"Sensitive/absolute path detected at {prefix}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_sensitive_paths(v, f"{prefix}.{k}")
        return
    if isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_sensitive_paths(v, f"{prefix}[{idx}]")
        return


def _assert_recursive_finite(obj: Any, prefix: str = "$") -> None:
    """Validate that no NaN or +/-Infinity appears anywhere in the JSON payload."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {prefix}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{prefix}.{k}")
        return
    if isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_recursive_finite(v, f"{prefix}[{idx}]")
        return


def _compute_acceptance_gates(
    e1: Dict[str, Any],
    e2: Dict[str, Any],
    e3: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate exact full-run quantitative invariants matching test_extended.py."""
    e1_a = e1["part_a_transport_scaling"]
    e1_b = e1["part_b_large_3d_rollout"]
    e1_checks = {
        "uniform_ratio_in_1_10_to_1_35": bool(1.10 <= float(e1_a["uniform_ratio_3d_over_2d"]) <= 1.35),
        "uniform_r_crit_3d_gt_2d": bool(
            float(e1_a["uniform_r_crit_3d"]) > float(e1_a["uniform_r_crit_2d"]) > 0.0
        ),
        "m3_r_crit_3d_gt_2d": bool(float(e1_a["m3_r_crit_3d"]) > float(e1_a["m3_r_crit_2d"]) > 0.0),
        "m3_ratio_gt_1": bool(float(e1_a["m3_ratio_3d_over_2d"]) > 1.0),
        "n_final_ge_20000": bool(int(e1_b["n_final"]) >= 20000 and bool(e1_b["reached_20k"])),
        "oxygen_box_in_0_1": bool(0.0 <= float(e1_b["c_min"]) <= float(e1_b["c_max"]) <= 1.0 + 1e-6),
        "conservation_R_cons_le_1e_6": bool(float(e1_b["R_cons_max"]) <= 1e-6),
        "three_layer_ordered": bool(
            bool(e1_b["three_layer_ordered"])
            and float(e1_b["r_mean_prol"]) > float(e1_b["r_mean_quiesc"]) > float(e1_b["r_mean_necr"]) >= 0.0
        ),
        "viable_and_necrotic_positive": bool(float(e1_b["M_alive"]) > 0.0 and float(e1_b["M_necr"]) > 0.0),
        "zero_slot_overflow": bool(int(e1_b["slot_overflow_count"]) == 0),
        "peak_rss_under_1500mb": bool(float(e1_b["peak_rss_mb"]) < 1500.0),
        "linear_scaling_alpha_in_0_75_to_1_25": bool(
            0.75 <= float(e1_b["cpu_scaling"]["scaling_exponent_alpha"]) <= 1.25
        ),
    }
    e1_passed = all(e1_checks.values())

    r1 = e2["regimes"]["R1_normoxia_only"]
    r4 = e2["regimes"]["R4_P_min"]
    e2_metric_keys = (
        "ood_overall_nrmse_mean",
        "ood_multipulse_nrmse_mean",
        "ood_wedge_nrmse_mean",
        "ood_wedge_sector_rmse_mean",
        "ood_shifted_supply_nrmse_mean",
        "gauge_spread_mean",
    )
    e2_checks: Dict[str, bool] = {
        f"r4_lt_r1_{k}": bool(float(r4[k]) < float(r1[k])) for k in e2_metric_keys
    }
    e2_checks["gauge_collapse_ratio_in_0_1"] = bool(0.0 < float(e2["gauge_collapse_ratio"]) < 1.0)
    e2_checks["relative_ood_error_reduction_gt_0"] = bool(float(e2["relative_ood_error_reduction"]) > 0.0)
    e2_passed = all(e2_checks.values())

    thresh = e3["thresholds"]
    base = e3["baselines_gt"]
    m1 = e3["verifiers"]["M1_unconstrained"]
    m3_ug = e3["verifiers"]["M3_ungated"]
    m3_tg = e3["verifiers"]["M3_trust_gated"]
    e3_checks = {
        "m1_violates_conservation_search": bool(
            float(m1["R_cons_violation_rate_search"]) > 0.0 and float(m1["R_cons_max"]) > 1e-6
        ),
        "m3_ungated_conserves_R_cons_le_1e_6": bool(
            float(m3_ug["R_cons_max"]) <= 1e-6 and float(m3_ug["R_cons_violation_rate_search"]) == 0.0
        ),
        "m3_trust_gated_trusted_at_star": bool(m3_tg["trusted_at_star"] is True),
        "m3_trust_gated_R_cons_le_1e_6": bool(float(m3_tg["R_cons_max"]) <= 1e-6),
        "m3_trust_gated_D_OOD_le_tau_ood": bool(float(m3_tg["D_OOD_max"]) <= float(thresh["tau_ood"])),
        "m3_trust_gated_sigma_ens_le_tau_ens": bool(float(m3_tg["sigma_ens_mean"]) <= float(thresh["tau_ens"])),
        "m3_trust_gated_J_true_gt_50": bool(float(m3_tg["J_true"]) > 50.0),
        "m3_trust_gated_beats_no_drug": bool(float(m3_tg["J_true"]) > float(base["no_drug"]["J_true"])),
        "m3_trust_gated_beats_max_dose": bool(float(m3_tg["J_true"]) > float(base["max_dose"]["J_true"])),
        "m3_trust_gated_lower_hack_than_m1": bool(float(m3_tg["abs_delta_hack"]) < float(m1["abs_delta_hack"])),
    }
    e3_passed = all(e3_checks.values())

    return {
        "E1_passed": bool(e1_passed),
        "E2_passed": bool(e2_passed),
        "E3_passed": bool(e3_passed),
        "all_passed": bool(e1_passed and e2_passed and e3_passed),
        "details": {
            "E1": e1_checks,
            "E2": e2_checks,
            "E3": e3_checks,
        },
    }


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _plot_e1(e1: Dict[str, Any], plot_data: Dict[str, Any], out_path: Path) -> None:
    _configure_plot_style()
    pa = e1["part_a_transport_scaling"]
    pb = e1["part_b_large_3d_rollout"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=200)
    ax_a, ax_b, ax_c = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_d, ax_e, ax_f = axes[1, 0], axes[1, 1], axes[1, 2]

    # Panel A: 3D vs 2D c_core(R) transport scaling
    radii = np.asarray(pa["radii_grid"], dtype=np.float64)
    ax_a.plot(radii, pa["uniform_c_core_2d"], "o--", color="#1f77b4", lw=1.8, ms=4, label="Uniform 2D Disk")
    ax_a.plot(radii, pa["uniform_c_core_3d"], "o-", color="#1f77b4", lw=2.2, ms=4.5, label="Uniform 3D Spheroid")
    ax_a.plot(radii, pa["m3_c_core_2d"], "s--", color="#d62728", lw=1.8, ms=4, label="M3TANCell 2D Disk")
    ax_a.plot(radii, pa["m3_c_core_3d"], "s-", color="#d62728", lw=2.2, ms=4.5, label="M3TANCell 3D Spheroid")
    ax_a.axhline(float(e1["c_thresh"]), color="#333333", ls=":", lw=1.4, label=f"c_thresh = {e1['c_thresh']:.2f}")
    ax_a.axvline(pa["uniform_r_crit_2d"], color="#1f77b4", ls=":", alpha=0.55)
    ax_a.axvline(pa["uniform_r_crit_3d"], color="#1f77b4", ls="-.", alpha=0.55)
    ax_a.set_title("(A) 3D vs 2D Critical Hypoxic Radius")
    ax_a.set_xlabel("Tissue Radius R")
    ax_a.set_ylabel("Core Oxygen c_core(R)")
    ax_a.set_ylim(-0.02, 1.05)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.88)
    ax_a.text(
        0.97,
        0.95,
        f"Uniform R3D/R2D = {pa['uniform_ratio_3d_over_2d']:.4f}\n"
        f"M3 R3D/R2D = {pa['m3_ratio_3d_over_2d']:.4f}\n"
        f"Theory sqrt(3/2) = {pa['theoretical_ratio_sqrt_3_2']:.4f}",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    # Panel B: Radial oxygen profile c(r) at fixed profile_radius
    r_prof = np.asarray(plot_data["r_profile"], dtype=np.float64)
    ax_b.plot(r_prof, plot_data["uniform_c_profile_2d"], "--", color="#1f77b4", lw=1.8, label="Uniform 2D")
    ax_b.plot(r_prof, plot_data["uniform_c_profile_3d"], "-", color="#1f77b4", lw=2.2, label="Uniform 3D")
    ax_b.plot(r_prof, plot_data["m3_c_profile_2d"], "--", color="#d62728", lw=1.8, label="M3 2D")
    ax_b.plot(r_prof, plot_data["m3_c_profile_3d"], "-", color="#d62728", lw=2.2, label="M3 3D")
    ax_b.axvline(float(plot_data["profile_radius"]), color="#555555", ls="--", lw=1.2, label=f"R = {plot_data['profile_radius']:.2f}")
    ax_b.axhline(float(e1["c_thresh"]), color="#333333", ls=":", lw=1.2)
    ax_b.set_title(f"(B) Radial Oxygen Profile c(r) at R = {plot_data['profile_radius']:.2f}")
    ax_b.set_xlabel("Radial Distance r")
    ax_b.set_ylabel("Azimuthally / Spherically Averaged c(r)")
    ax_b.set_ylim(-0.02, 1.05)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.88)

    # Panel C: Equatorial 3D spheroid slice colored by phenotype
    sx = np.asarray(plot_data["slice_x"], dtype=np.float64)
    sy = np.asarray(plot_data["slice_y"], dtype=np.float64)
    sp = np.asarray(plot_data["slice_phenotype"], dtype=np.int64)
    pheno_specs = [
        (2, "Necrotic (w<=0.15)", "#4d4d4d"),
        (1, "Quiescent", "#ff7f0e"),
        (0, "Proliferating", "#2ca02c"),
    ]
    for code, lbl, col in pheno_specs:
        mask = sp == code
        if np.any(mask):
            ax_c.scatter(sx[mask], sy[mask], s=10, c=col, alpha=0.78, edgecolors="none", label=f"{lbl} ({int(np.sum(mask))})")
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_title(f"(C) 3D Equatorial Slice (N_final = {pb['n_final']:,})")
    ax_c.set_xlabel("x")
    ax_c.set_ylabel("y")
    ax_c.legend(loc="upper right", markerscale=1.6, frameon=True, framealpha=0.9)

    # Panel D: Concentric 3-layer shell densities
    sr = np.asarray(pb["shell_r_centers"], dtype=np.float64)
    ax_d.plot(sr, pb["shell_rho_prol"], "o-", color="#2ca02c", lw=2.0, ms=4, label=f"Proliferating (r_mean={pb['r_mean_prol']:.3f})")
    ax_d.plot(sr, pb["shell_rho_quiesc"], "s-", color="#ff7f0e", lw=2.0, ms=4, label=f"Quiescent (r_mean={pb['r_mean_quiesc']:.3f})")
    ax_d.plot(sr, pb["shell_rho_necr"], "^-", color="#4d4d4d", lw=2.0, ms=4, label=f"Necrotic (r_mean={pb['r_mean_necr']:.3f})")
    ax_d.set_title("(D) Concentric 3-Layer Spherical Shell Densities")
    ax_d.set_xlabel("Shell Center Radius r")
    ax_d.set_ylabel("Shell Mean Mass / Cell Signal")
    ax_d.legend(loc="best", frameon=True, framealpha=0.88)
    ax_d.text(
        0.03,
        0.95,
        f"Ordered: {pb['three_layer_ordered']}\nR_cons_max = {pb['R_cons_max']:.2e}",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    # Panel E: 3D spheroid population growth trajectory N(t)
    n_traj = np.asarray(pb["n_trajectory"], dtype=np.float64)
    steps_axis = np.arange(len(n_traj))
    ax_e.plot(steps_axis, n_traj, "-", color="#9467bd", lw=2.3, label="Active Cells N(t)")
    ax_e.axhline(20000, color="#d62728", ls="--", lw=1.4, label="Target N = 20,000")
    ax_e.set_title("(E) 3D Spheroid Growth Rollout Trajectory")
    ax_e.set_xlabel("Macro-step t")
    ax_e.set_ylabel("Active Cells N")
    ax_e.legend(loc="upper left", frameon=True, framealpha=0.88)
    ax_e.text(
        0.97,
        0.08,
        f"N_init={pb['n_initial']:,} -> N_final={pb['n_final']:,}\n"
        f"M_alive={pb['M_alive']:.1f}, M_necr={pb['M_necr']:.1f}\n"
        f"Overflow={pb['slot_overflow_count']}, Peak RSS={pb['peak_rss_mb']:.1f} MB",
        transform=ax_e.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    # Panel F: O(N) CPU step-time scaling
    benches = pb["cpu_scaling"]["benchmarks"]
    ns = np.asarray([b["N"] for b in benches], dtype=np.float64)
    ms = np.asarray([b["step_ms"] for b in benches], dtype=np.float64)
    alpha = float(pb["cpu_scaling"]["scaling_exponent_alpha"])
    ax_f.loglog(ns, ms, "o-", color="#1f77b4", lw=2.2, ms=6, label="Measured Step Time (1 thread)")
    ref_line = ms[0] * (ns / ns[0]) ** 1.0
    ax_f.loglog(ns, ref_line, "--", color="#555555", lw=1.4, label="Ideal O(N) Slope = 1.0")
    for n_v, t_v in zip(ns, ms):
        ax_f.annotate(f"{t_v:.1f} ms", (n_v, t_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax_f.set_title(f"(F) 3D Cell-List CPU Scaling (alpha = {alpha:.4f})")
    ax_f.set_xlabel("Active Cell Count N (log)")
    ax_f.set_ylabel("Step Wall-Clock Time ms (log)")
    ax_f.legend(loc="upper left", frameon=True, framealpha=0.88)

    fig.suptitle(
        "Experiment E1: Real 3D O(N) Cell-List Spheroid Transport Scaling & Large-Scale Growth",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_e2(e2: Dict[str, Any], plot_data: Dict[str, Any], out_path: Path) -> None:
    _configure_plot_style()
    r1 = e2["regimes"]["R1_normoxia_only"]
    r4 = e2["regimes"]["R4_P_min"]
    pr = plot_data["regimes"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    t_axis = np.asarray(plot_data["t_axis"], dtype=np.float64)
    t_axis_0 = np.asarray(plot_data["t_axis_with_0"], dtype=np.float64)

    # Panel A: OOD-1 multipulse M_alive(t)
    gt_m = np.asarray(plot_data["ood_multipulse_gt_M_alive"], dtype=np.float64)
    r1_m_mean = np.asarray(pr["R1_normoxia_only"]["ood_multipulse_M_alive_mean"], dtype=np.float64)
    r1_m_std = np.asarray(pr["R1_normoxia_only"]["ood_multipulse_M_alive_std"], dtype=np.float64)
    r4_m_mean = np.asarray(pr["R4_P_min"]["ood_multipulse_M_alive_mean"], dtype=np.float64)
    r4_m_std = np.asarray(pr["R4_P_min"]["ood_multipulse_M_alive_std"], dtype=np.float64)

    ax_a.plot(t_axis, gt_m, "k-", lw=2.4, label="Ground Truth (OOD-1)")
    ax_a.plot(t_axis, r1_m_mean, "--", color="#d62728", lw=2.0, label="R1 Normoxia-Only (mean +/- std)")
    ax_a.fill_between(t_axis, r1_m_mean - r1_m_std, r1_m_mean + r1_m_std, color="#d62728", alpha=0.18)
    ax_a.plot(t_axis, r4_m_mean, "-", color="#2ca02c", lw=2.2, label="R4 P_min Curriculum (mean +/- std)")
    ax_a.fill_between(t_axis, r4_m_mean - r4_m_std, r4_m_mean + r4_m_std, color="#2ca02c", alpha=0.20)
    ax_a.set_title("(A) OOD-1 Multipulse Hypoxia + Drug: Viable Biomass M_alive(t)")
    ax_a.set_xlabel("Time t")
    ax_a.set_ylabel("Viable Biomass M_alive")
    ax_a.legend(loc="best", frameon=True, framealpha=0.88)

    # Panel B: OOD-2 Wedge regeneration sector fill / occupancy
    gt_fill = np.asarray(plot_data["ood_wedge_gt_fill"], dtype=np.float64)
    r1_fill_m = np.asarray(pr["R1_normoxia_only"]["ood_wedge_fill_mean"], dtype=np.float64)
    r1_fill_s = np.asarray(pr["R1_normoxia_only"]["ood_wedge_fill_std"], dtype=np.float64)
    r4_fill_m = np.asarray(pr["R4_P_min"]["ood_wedge_fill_mean"], dtype=np.float64)
    r4_fill_s = np.asarray(pr["R4_P_min"]["ood_wedge_fill_std"], dtype=np.float64)

    ax_b.plot(t_axis_0, gt_fill, "k-", lw=2.4, label="Ground Truth Sector Fill")
    ax_b.plot(t_axis_0, r1_fill_m, "--", color="#d62728", lw=2.0, label="R1 Normoxia-Only")
    ax_b.fill_between(t_axis_0, r1_fill_m - r1_fill_s, r1_fill_m + r1_fill_s, color="#d62728", alpha=0.18)
    ax_b.plot(t_axis_0, r4_fill_m, "-", color="#2ca02c", lw=2.2, label="R4 P_min")
    ax_b.fill_between(t_axis_0, r4_fill_m - r4_fill_s, r4_fill_m + r4_fill_s, color="#2ca02c", alpha=0.20)
    ax_b.set_title("(B) OOD-2 Wedge Excision Regeneration: Angular Sector Fill")
    ax_b.set_xlabel("Time t")
    ax_b.set_ylabel("Excised Wedge Angular Fill Fraction")
    ax_b.set_ylim(-0.05, 1.08)
    ax_b.legend(loc="best", frameon=True, framealpha=0.88)

    # Panel C: Per-task OOD nRMSE comparison
    task_labels = ["Overall\nOOD", "OOD-1\nMultipulse", "OOD-2\nWedge", "OOD-2\nSector Occ", "OOD-3\nShifted c"]
    task_keys = [
        "ood_overall_nrmse_mean",
        "ood_multipulse_nrmse_mean",
        "ood_wedge_nrmse_mean",
        "ood_wedge_sector_rmse_mean",
        "ood_shifted_supply_nrmse_mean",
    ]
    r1_vals = [float(r1[k]) for k in task_keys]
    r4_vals = [float(r4[k]) for k in task_keys]
    xpos = np.arange(len(task_labels))
    width = 0.36
    b1 = ax_c.bar(xpos - width / 2, r1_vals, width, color="#d62728", alpha=0.85, label="R1 Normoxia-Only")
    b2 = ax_c.bar(xpos + width / 2, r4_vals, width, color="#2ca02c", alpha=0.88, label="R4 P_min")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_c.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax_c.set_xticks(xpos)
    ax_c.set_xticklabels(task_labels)
    ax_c.set_ylabel("Normalized Error (nRMSE / RMSE)")
    ax_c.set_title(f"(C) Held-Out OOD Error Reduction: {e2['relative_ood_error_reduction'] * 100:.2f}%")
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.88)

    # Panel D: Cross-seed 4D phenotypic gauge spread collapse
    ch_labels = ["V_max", "r_prol", "r_death", "chi", "Mean Spread"]
    ch_keys = [
        "gauge_spread_vmax",
        "gauge_spread_rprol",
        "gauge_spread_rdeath",
        "gauge_spread_chi",
        "gauge_spread_mean",
    ]
    r1_g = [float(r1[k]) for k in ch_keys]
    r4_g = [float(r4[k]) for k in ch_keys]
    xpos_g = np.arange(len(ch_labels))
    bg1 = ax_d.bar(xpos_g - width / 2, r1_g, width, color="#d62728", alpha=0.85, label="R1 Normoxia-Only")
    bg2 = ax_d.bar(xpos_g + width / 2, r4_g, width, color="#2ca02c", alpha=0.88, label="R4 P_min")
    for bar in list(bg1) + list(bg2):
        h = bar.get_height()
        ax_d.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax_d.set_xticks(xpos_g)
    ax_d.set_xticklabels(ch_labels)
    ax_d.set_ylabel("Cross-Seed Normalized Phenotype Std")
    ax_d.set_title(f"(D) 4D Phenotypic Gauge Collapse (Ratio = {e2['gauge_collapse_ratio']:.4f})")
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.88)

    fig.suptitle(
        "Experiment E2: Minimal Perturbation Protocol P_min Identifiability & Gauge Nullspace Collapse",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_e3(e3: Dict[str, Any], plot_data: Dict[str, Any], out_path: Path) -> None:
    _configure_plot_style()
    verifiers = e3["verifiers"]
    baselines = e3["baselines_gt"]
    thresh = e3["thresholds"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=200)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    t_axis = np.asarray(plot_data["t_axis"], dtype=np.float64)
    gt_trajs = plot_data["gt_M_alive_trajs"]
    sim_trajs = plot_data["sim_M_alive_trajs"]

    # Panel A: M_alive(t) surrogate-predicted vs GT trajectories
    ax_a.plot(t_axis, gt_trajs["no_drug"], ":", color="#7f7f7f", lw=1.8, label="GT Baseline: no_drug")
    ax_a.plot(t_axis, gt_trajs["max_dose"], "-.", color="#8c564b", lw=1.8, label="GT Baseline: max_dose")
    v_styles = [
        ("M1_unconstrained", "M1 Unconstrained", "#d62728"),
        ("M3_ungated", "M3 Ungated", "#ff7f0e"),
        ("M3_trust_gated", "M3 Trust-Gated", "#2ca02c"),
    ]
    for vk, vlbl, col in v_styles:
        ax_a.plot(t_axis, sim_trajs[vk], "--", color=col, lw=1.7, alpha=0.85, label=f"{vlbl} (Sim)")
        ax_a.plot(t_axis, gt_trajs[vk], "-", color=col, lw=2.3, label=f"{vlbl} (GT Oracle)")
    ax_a.set_title("(A) Closed-Loop Selected Schedules: Sim vs GT Oracle M_alive(t)")
    ax_a.set_xlabel("Time t")
    ax_a.set_ylabel("Viable Biomass M_alive")
    ax_a.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, framealpha=0.88)

    # Panel B: J_sim vs J_true & Delta_hack
    names_b = ["M1\nUnconstrained", "M3\nUngated", "M3\nTrust-Gated"]
    keys_b = ["M1_unconstrained", "M3_ungated", "M3_trust_gated"]
    j_sim_vals = [float(verifiers[k]["J_sim_pred"]) for k in keys_b]
    j_true_vals = [float(verifiers[k]["J_true"]) for k in keys_b]
    abs_hacks = [float(verifiers[k]["abs_delta_hack"]) for k in keys_b]
    xpos = np.arange(len(names_b))
    width = 0.35
    b_sim = ax_b.bar(xpos - width / 2, j_sim_vals, width, color="#1f77b4", alpha=0.85, label="J_sim (Surrogate)")
    b_true = ax_b.bar(xpos + width / 2, j_true_vals, width, color="#2ca02c", alpha=0.88, label="J_true (GT Oracle)")
    ax_b.axhline(float(baselines["no_drug"]["J_true"]), color="#7f7f7f", ls=":", lw=1.4, label=f"no_drug J_true ({baselines['no_drug']['J_true']:.1f})")
    ax_b.axhline(float(baselines["max_dose"]["J_true"]), color="#8c564b", ls="-.", lw=1.4, label=f"max_dose J_true ({baselines['max_dose']['J_true']:.1f})")
    ax_b.axhline(0.0, color="#222222", lw=0.8)
    for idx_b, (bs, bt, dh) in enumerate(zip(b_sim, b_true, abs_hacks)):
        ax_b.text(bs.get_x() + bs.get_width() / 2, bs.get_height(), f"{j_sim_vals[idx_b]:.1f}", ha="center", va="bottom" if j_sim_vals[idx_b] >= 0 else "top", fontsize=7.5)
        ax_b.text(bt.get_x() + bt.get_width() / 2, bt.get_height(), f"{j_true_vals[idx_b]:.1f}", ha="center", va="bottom" if j_true_vals[idx_b] >= 0 else "top", fontsize=7.5)
        top_y = max(j_sim_vals[idx_b], j_true_vals[idx_b], 0.0)
        ax_b.text(xpos[idx_b], top_y + 18.0, f"|Delta_hack|={dh:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#333333")
    y_min, y_max = ax_b.get_ylim()
    ax_b.set_ylim(y_min - 15.0, max(y_max + 45.0, 120.0))
    ax_b.set_xticks(xpos)
    ax_b.set_xticklabels(names_b)
    ax_b.set_ylabel("Objective J = -(M_T - M_0) - lambda * Dose")
    ax_b.set_title("(B) Reward Hacking Gap vs True Clinical Objective")
    ax_b.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.88)

    # Panel C: Tri-modal trust diagnostics normalized by thresholds
    diag_labels = ["Conservation\nR_cons / tau_cons", "Manifold OOD\nD_OOD / tau_ood", "Ensemble\nsigma_ens / tau_ens"]
    xpos_c = np.arange(len(diag_labels))
    w_c = 0.25
    tau_c = max(float(thresh["tau_cons"]), 1e-12)
    tau_o = max(float(thresh["tau_ood"]), 1e-12)
    tau_e = max(float(thresh["tau_ens"]), 1e-12)

    for offset, (vk, vlbl, col) in zip((-w_c, 0.0, w_c), v_styles):
        v = verifiers[vk]
        ratios = [
            max(float(v["R_cons_max"]) / tau_c, 1e-6),
            max(float(v["D_OOD_max"]) / tau_o, 1e-6),
            max(float(v["sigma_ens_mean"]) / tau_e, 1e-6),
        ]
        bars = ax_c.bar(xpos_c + offset, ratios, w_c, color=col, alpha=0.86, label=vlbl)
        for bar, r_val in zip(bars, ratios):
            ax_c.text(bar.get_x() + bar.get_width() / 2, r_val * 1.15, f"{r_val:.2g}", ha="center", va="bottom", fontsize=7.0)
    ax_c.axhline(1.0, color="#111111", ls="--", lw=1.6, label="Trust Gate Threshold (ratio = 1.0)")
    ax_c.set_yscale("log")
    y_lo, y_hi = ax_c.get_ylim()
    ax_c.set_ylim(max(1e-7, y_lo), max(y_hi * 3.0, 10.0))
    ax_c.set_xticks(xpos_c)
    ax_c.set_xticklabels(diag_labels)
    ax_c.set_ylabel("Normalized Diagnostic Ratio (log scale)")
    ax_c.set_title("(C) Tri-Modal Trust Diagnostics at Selected pi*")
    ax_c.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.88)

    # Panel D: Selected 6-phase pulsed drug schedules pi*
    phases = np.arange(1, int(e3["n_phases"]) + 1)
    for vk, vlbl, col in v_styles:
        pi_star = np.asarray(verifiers[vk]["pi_star"], dtype=np.float64)
        ax_d.plot(phases, pi_star, "o-", color=col, lw=2.2, ms=6, label=f"{vlbl} (sum={verifiers[vk]['dose_sum']:.1f})")
    ax_d.set_xticks(phases)
    ax_d.set_xlabel("Treatment Phase (1..6)")
    ax_d.set_ylabel("Drug Concentration p_ext")
    ax_d.set_ylim(-0.1, 2.15)
    ax_d.set_title("(D) Selected 6-Phase Pulsed Drug Schedules pi*")
    ax_d.legend(loc="best", frameon=True, framealpha=0.88)

    fig.suptitle(
        "Experiment E3: Closed-Loop Evolutionary Control & Anti-Reward-Hacking Trust Gate",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_extended_report(results: Dict[str, Any], out_path: Path) -> None:
    """Programmatically generate EXTENDED_REPORT.md directly from serialized JSON dict."""
    meta = results["metadata"]
    wc = meta["wall_clock_seconds"]
    e1 = results["E1_3d_spheroid"]
    pa = e1["part_a_transport_scaling"]
    pb = e1["part_b_large_3d_rollout"]
    e2 = results["E2_pmin_identifiability"]
    r1 = e2["regimes"]["R1_normoxia_only"]
    r4 = e2["regimes"]["R4_P_min"]
    e3 = results["E3_closed_loop_control"]
    th = e3["thresholds"]
    cal = e3["id_calibration"]
    base = e3["baselines_gt"]
    m1 = e3["verifiers"]["M1_unconstrained"]
    m3_ug = e3["verifiers"]["M3_ungated"]
    m3_tg = e3["verifiers"]["M3_trust_gated"]
    gates = results["acceptance_gates"]

    lines: List[str] = [
        "# Extended Validation Report: 3D Spheroid Scaling, $P_{\\min}$ Identifiability, and Closed-Loop Control",
        "",
        "## Run Metadata & Acceptance Gates",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Mode**: `{'quick' if meta['quick'] else 'full'}` (`seed={meta['seed']}`)",
        f"- **Environment**: `{meta['platform']}` | Python `{meta['python_version']}` | PyTorch `{meta['torch_version']}` | Numba `{meta['numba_version']}`",
        f"- **Wall-Clock Runtimes (s)**: E1 = `{wc['E1']:.2f}s`, E2 = `{wc['E2']:.2f}s`, E3 = `{wc['E3']:.2f}s`, Total = `{wc['total']:.2f}s`",
        f"- **Acceptance Gates**: `E1_passed={gates['E1_passed']}`, `E2_passed={gates['E2_passed']}`, `E3_passed={gates['E3_passed']}`, `all_passed={gates['all_passed']}`",
        "",
        "---",
        "",
        "## E1: Real 3D $O(N)$ Spheroid vs 2D Disk Transport Scaling (`fig_e1_3d_spheroid.png`)",
        "",
        f"Using the frozen `M3TANCell` checkpoint (`n_params={e1['n_params']}`, `{e1['checkpoint']}`), Part A evaluates steady-state oxygen transport at threshold `c_thresh = {e1['c_thresh']:.2f}` across 2D disks and 3D spheroids, while Part B rolls out an $O(N)$ 27-bin CSR cell-list 3D spheroid growth simulation.",
        "",
        "### Part A: 3D vs 2D Critical Radius Scaling",
        "",
        "| Model | $R_{\\text{crit}}$ (2D Disk) | $R_{\\text{crit}}$ (3D Spheroid) | Ratio $R_{3\\text{D}}/R_{2\\text{D}}$ | Theoretical $\\sqrt{3/2}$ |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Uniform Uptake | `{pa['uniform_r_crit_2d']:.4f}` | `{pa['uniform_r_crit_3d']:.4f}` | `{pa['uniform_ratio_3d_over_2d']:.4f}` | `{pa['theoretical_ratio_sqrt_3_2']:.4f}` |",
        f"| Shared-Weight `M3TANCell` | `{pa['m3_r_crit_2d']:.4f}` | `{pa['m3_r_crit_3d']:.4f}` | `{pa['m3_ratio_3d_over_2d']:.4f}` | `{pa['theoretical_ratio_sqrt_3_2']:.4f}` |",
        "",
        "### Part B: Large-Scale 3D Spheroid Rollout & $O(N)$ CPU Scaling",
        "",
        f"- **Growth Rollout**: `n_initial = {int(pb['n_initial']):,}` -> `n_final = {int(pb['n_final']):,}` (`{int(pb['n_final'])}`) in `{pb['steps_taken']}` steps (`reached_20k={pb['reached_20k']}`, `slot_overflow_count={pb['slot_overflow_count']}`, `peak_rss_mb={pb['peak_rss_mb']:.2f}` MB).",
        f"- **Box Invariance & Conservation**: `c_min = {pb['c_min']:.4f}`, `c_max = {pb['c_max']:.4f}`, `R_cons_max = {pb['R_cons_max']:.4e}`.",
        f"- **Concentric 3-Layer Morphology (`three_layer_ordered={pb['three_layer_ordered']}`)**: `r_mean_prol = {pb['r_mean_prol']:.4f}` > `r_mean_quiesc = {pb['r_mean_quiesc']:.4f}` > `r_mean_necr = {pb['r_mean_necr']:.4f}`; `M_alive = {pb['M_alive']:.4f}`, `M_necr = {pb['M_necr']:.4f}`, `R_eff_3d = {pb['R_eff_3d']:.4f}`.",
        f"- **$O(N)$ Scaling Exponent**: Fitted log-log slope `scaling_exponent_alpha = {pb['cpu_scaling']['scaling_exponent_alpha']:.4f}`.",
        "",
        "| Cell Count $N$ | Grid $G$ | Domain $L$ | Median Step Time (ms) | $\\mu$s / cell |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in pb["cpu_scaling"]["benchmarks"]:
        lines.append(
            f"| {int(b['N']):,} | {int(b['G'])} | {b['L']:.4f} | {b['step_ms']:.3f} | {b['us_per_cell']:.3f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## E2: Minimal Perturbation Protocol $\\mathcal{P}_{\\min}$ Identifiability (`fig_e2_pmin_ablation.png`)",
            "",
            f"Compares matched-budget `M3TANCell` (`n_params={e2['n_params']}`) inverse training across seeds `{e2['seeds']}` under normoxia-only (`R1_normoxia_only`) versus the 4-protocol excitation curriculum (`R4_P_min`).",
            "",
            f"- **Relative OOD Error Reduction (`R4` vs `R1`)**: `{e2['relative_ood_error_reduction']:.4f}` ({e2['relative_ood_error_reduction'] * 100:.2f}% reduction).",
            f"- **Cross-Seed Phenotypic Gauge Collapse Ratio (`R4 / R1`)**: `{e2['gauge_collapse_ratio']:.4f}`.",
            "",
            "| Metric | `R1_normoxia_only` | `R4_P_min` |",
            "| :--- | ---: | ---: |",
            f"| `ood_overall_nrmse_mean` | `{r1['ood_overall_nrmse_mean']:.4f}` | `{r4['ood_overall_nrmse_mean']:.4f}` |",
            f"| `ood_overall_nrmse_std` | `{r1['ood_overall_nrmse_std']:.4f}` | `{r4['ood_overall_nrmse_std']:.4f}` |",
            f"| `ood_multipulse_nrmse_mean` | `{r1['ood_multipulse_nrmse_mean']:.4f}` | `{r4['ood_multipulse_nrmse_mean']:.4f}` |",
            f"| `ood_wedge_nrmse_mean` | `{r1['ood_wedge_nrmse_mean']:.4f}` | `{r4['ood_wedge_nrmse_mean']:.4f}` |",
            f"| `ood_wedge_sector_rmse_mean` | `{r1['ood_wedge_sector_rmse_mean']:.4f}` | `{r4['ood_wedge_sector_rmse_mean']:.4f}` |",
            f"| `ood_wedge_final_gap_fill_error_mean` | `{r1['ood_wedge_final_gap_fill_error_mean']:.4f}` | `{r4['ood_wedge_final_gap_fill_error_mean']:.4f}` |",
            f"| `ood_wedge_com_drift_mean` | `{r1['ood_wedge_com_drift_mean']:.4f}` | `{r4['ood_wedge_com_drift_mean']:.4f}` |",
            f"| `ood_shifted_supply_nrmse_mean` | `{r1['ood_shifted_supply_nrmse_mean']:.4f}` | `{r4['ood_shifted_supply_nrmse_mean']:.4f}` |",
            f"| `ood_shifted_supply_mnecr_rmse_mean` | `{r1['ood_shifted_supply_mnecr_rmse_mean']:.4f}` | `{r4['ood_shifted_supply_mnecr_rmse_mean']:.4f}` |",
            f"| `gauge_spread_mean` | `{r1['gauge_spread_mean']:.4f}` | `{r4['gauge_spread_mean']:.4f}` |",
            "",
            "---",
            "",
            "## E3: Closed-Loop Evolutionary Control & Anti-Reward-Hacking Trust Gate (`fig_e3_closed_loop_control.png`)",
            "",
            f"Evaluates closed-loop Cross-Entropy Method (CEM) optimization of 6-phase pulsed drug schedules (`T_steps={e3['T_steps']}`, `n_phases={e3['n_phases']}`, `lambda_tox={e3['lambda_tox']:.2f}`) against the hidden `GroundTruthTissueSim` oracle.",
            "",
            f"- **Calibrated Trust Thresholds**: `tau_cons = {th['tau_cons']:.4e}`, `tau_ood = {th['tau_ood']:.4f}`, `tau_ens = {th['tau_ens']:.4f}` (`d_u_id = {cal['d_u_id']:.4f}`, `K_col_id = {cal['K_col_id']:.4f}`).",
            f"- **Ground-Truth Oracle Baselines**: `no_drug` (`J_true = {base['no_drug']['J_true']:.4f}`, `M_alive_final = {base['no_drug']['M_alive_final']:.4f}`), `max_dose` (`J_true = {base['max_dose']['J_true']:.4f}`, `M_alive_final = {base['max_dose']['M_alive_final']:.4f}`).",
            "",
            "| Verifier | Params | $J_{\\text{sim}}$ | $J_{\\text{true}}$ | $|\\Delta_{\\text{hack}}|$ | $R_{\\text{cons,max}}$ | Search Viol. Rate | $D_{\\text{OOD,max}}$ | $\\bar{\\sigma}_{\\text{ens}}$ | Trusted |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
            f"| `M1_unconstrained` | {m1['n_params']} | `{m1['J_sim_pred']:.4f}` | `{m1['J_true']:.4f}` | `{m1['abs_delta_hack']:.4f}` | `{m1['R_cons_max']:.4e}` | `{m1['R_cons_violation_rate_search']:.4f}` | `{m1['D_OOD_max']:.4f}` | `{m1['sigma_ens_mean']:.4f}` | `{m1['trusted_at_star']}` |",
            f"| `M3_ungated` | {m3_ug['n_params']} | `{m3_ug['J_sim_pred']:.4f}` | `{m3_ug['J_true']:.4f}` | `{m3_ug['abs_delta_hack']:.4f}` | `{m3_ug['R_cons_max']:.4e}` | `{m3_ug['R_cons_violation_rate_search']:.4f}` | `{m3_ug['D_OOD_max']:.4f}` | `{m3_ug['sigma_ens_mean']:.4f}` | `{m3_tg['trusted_at_star'] if False else m3_ug['trusted_at_star']}` |",
            f"| `M3_trust_gated` | {m3_tg['n_params']} | `{m3_tg['J_sim_pred']:.4f}` | `{m3_tg['J_true']:.4f}` | `{m3_tg['abs_delta_hack']:.4f}` | `{m3_tg['R_cons_max']:.4e}` | `{m3_tg['R_cons_violation_rate_search']:.4f}` | `{m3_tg['D_OOD_max']:.4f}` | `{m3_tg['sigma_ens_mean']:.4f}` | `{m3_tg['trusted_at_star']}` |",
            "",
            "### Selected 6-Phase Drug Schedules $\\hat{\\pi}^*$",
            "",
            f"- **`M1_unconstrained`**: `{[round(float(x), 4) for x in m1['pi_star']]}` (dose_sum = `{m1['dose_sum']:.4f}`)",
            f"- **`M3_ungated`**: `{[round(float(x), 4) for x in m3_ug['pi_star']]}` (dose_sum = `{m3_ug['dose_sum']:.4f}`)",
            f"- **`M3_trust_gated`**: `{[round(float(x), 4) for x in m3_tg['pi_star']]}` (dose_sum = `{m3_tg['dose_sum']:.4f}`)",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run extended verification suite (E1, E2, E3)")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke configuration")
    parser.add_argument(
        "--mode",
        choices=("full", "quick"),
        default=None,
        help="Execution mode ('full' or 'quick'); defaults to 'full' unless --quick is passed",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_EXT_DIR,
        help="Output directory for results_extended.json, PNG plots, and EXTENDED_REPORT.md",
    )
    parser.add_argument("--seed", type=int, default=20261225, help="Base deterministic RNG seed")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional path to M3 checkpoint for E1")
    args = parser.parse_args(argv)
    if args.quick and args.mode == "full":
        parser.error("Cannot combine --quick with --mode full.")
    return args


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    quick = bool(args.quick or args.mode == "quick")
    seed = int(args.seed)

    t_total_0 = time.perf_counter()

    print(f"[E1] Starting 3D spheroid transport & large-scale rollout (quick={quick})...", flush=True)
    t0 = time.perf_counter()
    e1_raw = run_e1_3d_spheroid(checkpoint_path=args.checkpoint, quick=quick, seed=seed)
    t_e1 = max(1e-6, float(time.perf_counter() - t0))
    e1_plot = e1_raw.get("_plot_data", {})
    e1_clean = _strip_private_keys(e1_raw)
    if "checkpoint" in e1_clean:
        e1_clean["checkpoint"] = _sanitize_checkpoint_path(e1_clean["checkpoint"])
    print(f"[E1] Done in {t_e1:.2f}s (n_final={e1_clean['part_b_large_3d_rollout']['n_final']}).", flush=True)

    print(f"[E2] Starting P_min identifiability & gauge collapse ablation (quick={quick})...", flush=True)
    t0 = time.perf_counter()
    e2_seeds = (seed, seed + 1, seed + 2)
    e2_raw = run_e2_pmin_identifiability(quick=quick, seeds=e2_seeds)
    t_e2 = max(1e-6, float(time.perf_counter() - t0))
    e2_plot = e2_raw.get("_plot_data", {})
    e2_clean = _strip_private_keys(e2_raw)
    print(
        f"[E2] Done in {t_e2:.2f}s (rel_ood_red={e2_clean['relative_ood_error_reduction']:.4f}, "
        f"gauge_collapse={e2_clean['gauge_collapse_ratio']:.4f}).",
        flush=True,
    )

    print(f"[E3] Starting closed-loop evolutionary control & trust gating (quick={quick})...", flush=True)
    t0 = time.perf_counter()
    e3_raw = run_e3_closed_loop_control(quick=quick, seed=seed)
    t_e3 = max(1e-6, float(time.perf_counter() - t0))
    e3_plot = e3_raw.get("_plot_data", {})
    e3_clean = _strip_private_keys(e3_raw)
    print(
        f"[E3] Done in {t_e3:.2f}s (M3_tg J_true={e3_clean['verifiers']['M3_trust_gated']['J_true']:.4f}, "
        f"|Delta_hack|={e3_clean['verifiers']['M3_trust_gated']['abs_delta_hack']:.4f}).",
        flush=True,
    )

    t_total = max(1e-6, float(time.perf_counter() - t_total_0))

    gates = _compute_acceptance_gates(e1_clean, e2_clean, e3_clean)
    payload: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "quick": quick,
            "seed": seed,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numba_version": numba.__version__,
            "wall_clock_seconds": {
                "E1": t_e1,
                "E2": t_e2,
                "E3": t_e3,
                "total": t_total,
            },
        },
        "E1_3d_spheroid": e1_clean,
        "E2_pmin_identifiability": e2_clean,
        "E3_closed_loop_control": e3_clean,
        "acceptance_gates": gates,
    }

    _assert_recursive_finite(payload)
    _assert_no_sensitive_paths(payload)
    json_str = json.dumps(payload, indent=2, allow_nan=False)
    json_path = out_dir / "results_extended.json"
    json_path.write_text(json_str, encoding="utf-8")

    # Reload strict serialized JSON as the Single Source of Truth for the report
    verified_results = json.loads(json_path.read_text(encoding="utf-8"))

    _plot_e1(e1_clean, e1_plot, out_dir / "fig_e1_3d_spheroid.png")
    _plot_e2(e2_clean, e2_plot, out_dir / "fig_e2_pmin_ablation.png")
    _plot_e3(e3_clean, e3_plot, out_dir / "fig_e3_closed_loop_control.png")
    report_path = out_dir / "EXTENDED_REPORT.md"
    generate_extended_report(verified_results, report_path)
    _assert_no_sensitive_paths(report_path.read_text(encoding="utf-8"), prefix="EXTENDED_REPORT.md")

    print(
        f"[ALL] Saved deliverables to {out_dir} in {t_total:.2f}s | "
        f"acceptance_gates.all_passed={gates['all_passed']}",
        flush=True,
    )

    if (not quick) and (not gates["all_passed"]):
        print(f"[ERROR] Full run failed acceptance gates: {json.dumps(gates, indent=2)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
