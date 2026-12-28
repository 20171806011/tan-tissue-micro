"""End-to-end Showcase, Statistical Benchmark & Publication Figure Generator
for the Heterogeneous 4-Cell-Type Tumor-Immune Microenvironment (iTME).

Executes all 3 immunological regimes (hot_inflamed, cold_excluded, intervention)
using ONE single shared 802-parameter FiLMTANCell across 6 seeds each, runs the
N = 1,000 -> 10,000 Numba CPU throughput benchmark, performs two-sided Welch's
t-test / Mann-Whitney U / Cohen's d separation tests, and outputs:
  - immune_tme_demo/results_tme.json        (strict JSON, zero NaN/Inf)
  - immune_tme_demo/fig_immune_tme_regimes.png  (2x3 publication figure >= 200 DPI)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

# Guard Windows OpenMP / Numba threading conflicts and set headless Matplotlib backend
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
SRC_DIR = REPO_ROOT / "src"

for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from scipy import stats

from immune_tme_demo.film_tan_model import (
    CAF,
    CD8_TCELL,
    MACROPHAGE,
    TUMOR,
    FiLMNumpyWeights,
    FiLMTANCell,
    extract_film_numpy_weights,
)
from immune_tme_demo.tme_sim import (
    LIVE_BIOMASS_THRESH,
    TMEState,
    benchmark_tme_throughput,
    get_regime_config,
    run_tme_regime,
)

REGIMES: Tuple[str, ...] = ("hot_inflamed", "cold_excluded", "intervention")
REGIME_LABELS: Dict[str, str] = {
    "hot_inflamed": "Regime A: Hot Inflamed",
    "cold_excluded": "Regime B: Cold Excluded",
    "intervention": "Regime C: Stroma Intervention",
}
REGIME_SHORT: Dict[str, str] = {
    "hot_inflamed": "Hot Inflamed",
    "cold_excluded": "Cold Excluded",
    "intervention": "Intervention",
}
REGIME_COLORS: Dict[str, str] = {
    "hot_inflamed": "#0072B2",   # vivid blue
    "cold_excluded": "#D55E00",  # vermilion / rust
    "intervention": "#009E73",   # teal green
}
SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)


def _cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute bias-uncorrected Cohen's d = (mean(a) - mean(b)) / s_pooled."""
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


def _two_group_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Compute mean diff, two-sided Welch's t-test p, Mann-Whitney U p, Cohen's d."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    welch = stats.ttest_ind(xa, xb, equal_var=False, alternative="two-sided")
    mwu = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    return {
        "diff": float(np.mean(xa) - np.mean(xb)),
        "welch_p": float(welch.pvalue),
        "mwu_p": float(mwu.pvalue),
        "cohens_d": _cohens_d(xa, xb),
    }


def _aggregate_regime_results(
    regime_name: str,
    seed_runs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-seed summaries, mean trajectory, final stats, and conservation."""
    metric_keys = list(seed_runs[0]["final_metrics"].keys())
    per_seed_list: List[Dict[str, Any]] = []
    for run in seed_runs:
        per_seed_list.append(
            {
                "seed": int(run["seed"]),
                "final_metrics": {k: float(v) for k, v in run["final_metrics"].items()},
                "max_R_cons": float(run["max_R_cons"]),
                "min_c": float(run["min_c"]),
                "max_c": float(run["max_c"]),
                "min_q": float(run["min_q"]),
                "max_z_abs": float(run["max_z_abs"]),
            }
        )

    final_stats: Dict[str, Dict[str, float]] = {}
    for k in metric_keys:
        vals = np.array([float(r["final_metrics"][k]) for r in seed_runs], dtype=np.float64)
        final_stats[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
        }

    n_traj = len(seed_runs[0]["trajectory"])
    mean_trajectory: List[Dict[str, float]] = []
    traj_track_keys = (
        "tumor_survival",
        "tumor_biomass",
        "tumor_count",
        "tcell_count",
        "core_tcell_infiltration",
        "mean_tcell_radius",
        "mean_c",
        "mean_q",
        "max_q",
    )
    for idx in range(n_traj):
        row: Dict[str, float] = {
            "step_idx": int(seed_runs[0]["trajectory"][idx]["step_idx"]),
            "t": float(seed_runs[0]["trajectory"][idx]["t"]),
        }
        for k in traj_track_keys:
            arr = np.array([float(r["trajectory"][idx][k]) for r in seed_runs], dtype=np.float64)
            row[f"{k}_mean"] = float(np.mean(arr))
            row[f"{k}_std"] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        mean_trajectory.append(row)

    cfg = get_regime_config(regime_name, seed=0)
    return {
        "regime": regime_name,
        "label": REGIME_LABELS[regime_name],
        "n_seeds": len(seed_runs),
        "n_steps": int(cfg.n_steps),
        "dt": float(cfg.dt),
        "intervention_step": cfg.intervention_step,
        "per_seed": per_seed_list,
        "mean_trajectory": mean_trajectory,
        "final_stats": final_stats,
        "max_R_cons": float(max(r["max_R_cons"] for r in seed_runs)),
        "min_c": float(min(r["min_c"] for r in seed_runs)),
        "max_c": float(max(r["max_c"] for r in seed_runs)),
        "min_q": float(min(r["min_q"] for r in seed_runs)),
        "max_z_abs": float(max(r["max_z_abs"] for r in seed_runs)),
    }


def _format_p(p: float) -> str:
    if p < 1e-4:
        return f"p = {p:.2e}"
    return f"p = {p:.4f}"


def _render_publication_figure(
    out_path: Path,
    snapshots: Dict[str, Dict[str, Any]],
    results: Dict[str, Any],
) -> None:
    """Render crisp 2x3 publication figure (DPI >= 200) without overlapping labels."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(16.5, 10.6), dpi=240, facecolor="white")
    gs = fig.add_gridspec(
        2,
        3,
        left=0.055,
        right=0.928,
        top=0.890,
        bottom=0.068,
        wspace=0.29,
        hspace=0.49,
    )

    # Global q_grid color scale & spatial bounds across seed=0 snapshots
    q_max_global = max(float(np.max(snapshots[r]["q_grid"])) for r in REGIMES)
    q_max_global = max(q_max_global, 1e-4)

    max_abs_coord = 0.65
    for r in REGIMES:
        snap = snapshots[r]
        live = snap["w"] >= LIVE_BIOMASS_THRESH
        if np.any(live):
            max_abs_coord = max(max_abs_coord, float(np.max(np.abs(snap["x"][live]))))
    view_lim = min(1.0, max(0.72, math.ceil((max_abs_coord + 0.08) * 20.0) / 20.0))

    # Okabe-Ito inspired cell-type styling (high contrast on light YlGnBu heatmap)
    cell_styles = [
        (TUMOR, "Tumor", "#D62728", "#641E16", "o", 20, 2.0, 0.85),
        (MACROPHAGE, "Macrophage", "#8E44AD", "#4A235A", "D", 22, 2.5, 0.88),
        (CAF, "CAF / Stroma", "#E69F00", "#6E4700", "^", 28, 3.0, 0.90),
        (CD8_TCELL, "CD8+ T-cell", "#009E73", "#004D38", "*", 48, 3.5, 0.95),
    ]

    # ------------------------------------------------------------------
    # Row 1: Spatial Snapshots (seed=0, final step t=10.0)
    # ------------------------------------------------------------------
    panel_tags = ["A", "B", "C"]
    im_ref = None
    ax_top_list = []
    for col_idx, regime in enumerate(REGIMES):
        ax = fig.add_subplot(gs[0, col_idx])
        ax_top_list.append(ax)
        snap = snapshots[regime]
        L_val = float(snap["L"])
        q_grid = snap["q_grid"]
        R_core = float(snap["R_core"])
        live = snap["w"] >= LIVE_BIOMASS_THRESH
        x_live = snap["x"][live]
        ct_live = snap["cell_type"][live]

        # Plot q_grid (transpose so axis 0 -> x, axis 1 -> y in extent=[-L,L,-L,L])
        im_ref = ax.imshow(
            q_grid.T,
            origin="lower",
            extent=[-L_val, L_val, -L_val, L_val],
            cmap="YlGnBu",
            vmin=0.0,
            vmax=q_max_global,
            alpha=0.62,
            interpolation="bilinear",
            zorder=0,
        )
        grid_coords = np.linspace(-L_val, L_val, q_grid.shape[0])
        if float(np.max(q_grid)) > 1e-6:
            levels = np.linspace(0.15 * q_max_global, 0.90 * q_max_global, 4)
            ax.contour(
                grid_coords,
                grid_coords,
                q_grid.T,
                levels=levels,
                colors="#1B4F72",
                linewidths=0.65,
                alpha=0.45,
                zorder=1,
            )

        # Core boundary circle
        core_circle = Circle(
            (0.0, 0.0),
            R_core,
            fill=False,
            linestyle="--",
            linewidth=1.35,
            edgecolor="#1F2937",
            alpha=0.85,
            zorder=4,
        )
        ax.add_patch(core_circle)

        # Scatter 4 cell types branchlessly by mask
        for ct_id, _, face_col, edge_col, marker, sz, zord, alp in cell_styles:
            mask = ct_live == ct_id
            if np.any(mask):
                ax.scatter(
                    x_live[mask, 0],
                    x_live[mask, 1],
                    c=face_col,
                    edgecolors=edge_col,
                    linewidths=0.45,
                    marker=marker,
                    s=sz,
                    alpha=alp,
                    zorder=zord,
                )

        ax.set_xlim(-view_lim, view_lim)
        ax.set_ylim(-view_lim, view_lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (mm norm.)")
        if col_idx == 0:
            ax.set_ylabel("y (mm norm.)")
        else:
            ax.set_yticklabels([])

        m_snap = snap["metrics"]
        ax.set_title(
            f"({panel_tags[col_idx]}) {REGIME_LABELS[regime]}\n"
            f"Surv: {m_snap['tumor_survival'] * 100:.1f}%  |  "
            f"Core T-cell: {m_snap['core_tcell_infiltration'] * 100:.1f}%",
            pad=7,
        )
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.spines["top"].set_color("#CBD5E1")
        ax.spines["right"].set_color("#CBD5E1")

    # Shared colorbar to the right of Panel C
    if im_ref is not None:
        pos_c = ax_top_list[-1].get_position()
        cax = fig.add_axes([0.940, pos_c.y0, 0.011, pos_c.height])
        cbar = fig.colorbar(im_ref, cax=cax)
        cbar.set_label("CXCL9/10 Chemokine q", fontsize=9.0, labelpad=6)
        cbar.ax.tick_params(labelsize=8.0)

    # Shared spatial legend centered cleanly in the gap between Row 1 and Row 2
    legend_handles = [
        Line2D(
            [0], [0], marker=marker, color="w", label=label,
            markerfacecolor=face_col, markeredgecolor=edge_col,
            markeredgewidth=0.5, markersize=8 if marker == "*" else 6.5,
        )
        for _, label, face_col, edge_col, marker, _, _, _ in cell_styles
    ]
    legend_handles.append(
        Line2D(
            [0], [0], color="#1F2937", linestyle="--", linewidth=1.35,
            label=f"Tumor Core (R={snapshots['hot_inflamed']['R_core']:.2f})",
        )
    )
    fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.492, 0.498),
        ncol=5,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        columnspacing=1.4,
        handletextpad=0.5,
    )

    # ------------------------------------------------------------------
    # Row 2, Panel D: Tumor Survival Trajectories (Mean +/- SD, n=6)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    max_traj_y = 1.2
    for regime in REGIMES:
        traj = results["regimes"][regime]["mean_trajectory"]
        t_arr = np.array([row["t"] for row in traj], dtype=np.float64)
        mean_arr = np.array([row["tumor_survival_mean"] for row in traj], dtype=np.float64)
        std_arr = np.array([row["tumor_survival_std"] for row in traj], dtype=np.float64)
        max_traj_y = max(max_traj_y, float(np.max(mean_arr + std_arr)))
        col = REGIME_COLORS[regime]
        ax_d.plot(t_arr, mean_arr, color=col, linewidth=2.1, label=REGIME_SHORT[regime])
        ax_d.fill_between(
            t_arr,
            np.clip(mean_arr - std_arr, 0.0, 3.0),
            mean_arr + std_arr,
            color=col,
            alpha=0.18,
        )

    int_step = results["regimes"]["intervention"]["intervention_step"]
    dt_val = float(results["regimes"]["intervention"]["dt"])
    if int_step is not None:
        t_int = float(int_step) * dt_val
        ax_d.axvline(t_int, color="#0F172A", linestyle=":", linewidth=1.4)
        ax_d.annotate(
            f"Intervention\n(step {int_step}, t={t_int:.1f})",
            xy=(t_int, 1.13),
            xytext=(t_int + 1.35, 0.72),
            fontsize=8.0,
            color="#0F172A",
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0, connectionstyle="arc3,rad=-0.15"),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        )

    ax_d.set_xlabel("Simulation Time t")
    ax_d.set_ylabel("Tumor Survival  M_tumor(t) / M_tumor(0)")
    ax_d.set_title("(D) Tumor Burden Trajectories (Mean ± SD, n=6)", pad=8)
    ax_d.set_ylim(0.0, max(1.98, max_traj_y * 1.12))
    ax_d.grid(True, linestyle="--", alpha=0.28)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # ------------------------------------------------------------------
    # Row 2, Panel E: Final Survival & Core T-Cell Infiltration + p-values
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(len(REGIMES), dtype=np.float64)
    width = 0.34

    surv_means = [results["regimes"][r]["final_stats"]["tumor_survival"]["mean"] for r in REGIMES]
    surv_stds = [results["regimes"][r]["final_stats"]["tumor_survival"]["std"] for r in REGIMES]
    infil_means = [results["regimes"][r]["final_stats"]["core_tcell_infiltration"]["mean"] for r in REGIMES]
    infil_stds = [results["regimes"][r]["final_stats"]["core_tcell_infiltration"]["std"] for r in REGIMES]

    bars_s = ax_e.bar(
        x_pos - width / 2.0,
        surv_means,
        width=width,
        yerr=surv_stds,
        capsize=3.5,
        color="#E11D48",
        alpha=0.82,
        edgecolor="#881337",
        linewidth=0.7,
        label="Final Tumor Survival",
        zorder=2,
    )
    bars_i = ax_e.bar(
        x_pos + width / 2.0,
        infil_means,
        width=width,
        yerr=infil_stds,
        capsize=3.5,
        color="#0284C7",
        alpha=0.82,
        edgecolor="#0C4A6E",
        linewidth=0.7,
        label="Core CD8+ T-cell Infiltration",
        zorder=2,
    )

    # Overlay individual seed dots (deterministic jitter)
    rng_plot = np.random.default_rng(7)
    for idx, r in enumerate(REGIMES):
        s_vals = [ps["final_metrics"]["tumor_survival"] for ps in results["regimes"][r]["per_seed"]]
        i_vals = [ps["final_metrics"]["core_tcell_infiltration"] for ps in results["regimes"][r]["per_seed"]]
        jit_s = rng_plot.uniform(-0.045, 0.045, size=len(s_vals))
        jit_i = rng_plot.uniform(-0.045, 0.045, size=len(i_vals))
        ax_e.scatter(
            np.full(len(s_vals), x_pos[idx] - width / 2.0) + jit_s,
            s_vals, color="#4C0519", s=12, zorder=4, alpha=0.85,
        )
        ax_e.scatter(
            np.full(len(i_vals), x_pos[idx] + width / 2.0) + jit_i,
            i_vals, color="#082F49", s=12, zorder=4, alpha=0.85,
        )

    # Value labels right above bars
    for bar, val in zip(bars_s, surv_means):
        ax_e.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.04,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#881337",
            fontweight="bold",
        )
    for bar, val in zip(bars_i, infil_means):
        ax_e.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.04,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#0C4A6E",
            fontweight="bold",
        )

    # Welch p-value significance brackets on survival (Cold vs Hot, Cold vs Intervention)
    sep = results["statistical_separation"]
    max_bar_top = max(
        max(m + s for m, s in zip(surv_means, surv_stds)),
        max(m + s for m, s in zip(infil_means, infil_stds)),
    )
    y_b1 = max_bar_top + 0.16
    x0_s = x_pos[0] - width / 2.0
    x1_s = x_pos[1] - width / 2.0
    x2_s = x_pos[2] - width / 2.0

    ax_e.plot([x0_s, x0_s, x1_s, x1_s], [y_b1 - 0.03, y_b1, y_b1, y_b1 - 0.03], color="#334155", lw=1.0)
    ax_e.text(
        0.5 * (x0_s + x1_s),
        y_b1 + 0.02,
        f"Welch {_format_p(sep['cold_vs_hot_welch_p'])}",
        ha="center", va="bottom", fontsize=7.8, color="#1E293B",
    )

    y_b2 = y_b1 + 0.17
    ax_e.plot([x1_s, x1_s, x2_s, x2_s], [y_b2 - 0.03, y_b2, y_b2, y_b2 - 0.03], color="#334155", lw=1.0)
    ax_e.text(
        0.5 * (x1_s + x2_s),
        y_b2 + 0.02,
        f"Welch {_format_p(sep['cold_vs_intervention_welch_p'])}",
        ha="center", va="bottom", fontsize=7.8, color="#1E293B",
    )

    ax_e.set_xticks(x_pos)
    ax_e.set_xticklabels(["Hot\nInflamed", "Cold\nExcluded", "Stroma\nIntervention"])
    ax_e.set_ylabel("Fraction (0–1+)")
    ax_e.set_ylim(0.0, y_b2 + 0.50)
    ax_e.set_title("(E) Final Survival vs. Core Infiltration (n=6)", pad=8)
    ax_e.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_e.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # ------------------------------------------------------------------
    # Row 2, Panel F: CPU Throughput Scaling (N = 1,000 -> 10,000)
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    bench = results["throughput_benchmark"]
    n_vals = np.array([int(r["N"]) for r in bench], dtype=np.int64)
    cps_vals = np.array([float(r["cells_per_sec"]) for r in bench], dtype=np.float64)
    ms_vals = np.array([float(r["ms_per_step"]) for r in bench], dtype=np.float64)
    x_idx = np.arange(len(n_vals), dtype=np.float64)

    bars_cps = ax_f.bar(
        x_idx,
        cps_vals / 1000.0,
        width=0.45,
        color="#0F766E",
        alpha=0.78,
        edgecolor="#134E4A",
        linewidth=0.8,
        label="Throughput (k cells/s)",
        zorder=2,
    )
    ax_f.set_xticks(x_idx)
    ax_f.set_xticklabels([f"N={n:,}" for n in n_vals])
    ax_f.set_ylabel("Throughput (k cells / sec)", color="#0F766E")
    ax_f.tick_params(axis="y", labelcolor="#0F766E")
    ax_f.set_ylim(0.0, max(cps_vals / 1000.0) * 1.32)
    ax_f.grid(True, axis="y", linestyle="--", alpha=0.25)

    for bar, cps in zip(bars_cps, cps_vals):
        ax_f.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(cps_vals / 1000.0) * 0.03,
            f"{cps / 1000.0:.1f}k/s",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#134E4A",
        )

    ax_f2 = ax_f.twinx()
    ax_f2.spines["top"].set_visible(False)
    ax_f2.plot(
        x_idx,
        ms_vals,
        color="#B45309",
        marker="o",
        markersize=6.5,
        linewidth=2.0,
        label="Latency (ms/step)",
        zorder=4,
    )
    ax_f2.set_ylabel("Step Latency (ms / step)", color="#B45309")
    ax_f2.tick_params(axis="y", labelcolor="#B45309")
    ax_f2.set_ylim(0.0, max(ms_vals) * 1.36)

    ms_offsets = [(0, -13, "top", "center"), (0, -13, "top", "center"), (0, 10, "bottom", "center")]
    for idx_pt, (xi, ms_v) in enumerate(zip(x_idx, ms_vals)):
        dx_pt, dy_pt, va_pt, ha_pt = ms_offsets[idx_pt] if idx_pt < len(ms_offsets) else (0, 9, "bottom", "center")
        ax_f2.annotate(
            f"{ms_v:.1f} ms",
            xy=(xi, ms_v),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha=ha_pt,
            va=va_pt,
            fontsize=8.0,
            color="#78350F",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.78),
        )

    # Combined legend inside Panel F
    h1, l1 = ax_f.get_legend_handles_labels()
    h2, l2 = ax_f2.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_f.set_title("(F) Numba CPU Scaling (G=64, 4 Cell Types)", pad=8)

    # Overall figure title
    mod_info = results["model"]
    fig.suptitle(
        f"Shared 802-Param Branchless FiLM-TAN Cell ({mod_info['fp32_bytes']:,} B FP32, "
        f"{mod_info['smem_128kb_pct']:.2f}% of 128 KB SMEM) Across 3 iTME Regimes",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
        color="#0F172A",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=240)
    plt.close(fig)


def main() -> None:
    # 1. Single shared 802-parameter FiLMTANCell model & frozen NumPy weights
    model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    model.eval()
    breakdown = model.parameter_breakdown()
    assert int(breakdown["total"]) == 802
    assert int(breakdown["shared_backbone"]) == 578
    assert int(breakdown["film_lut"]) == 224
    assert int(breakdown["fp32_bytes"]) == 3208

    weights: FiLMNumpyWeights = extract_film_numpy_weights(model, dtype=np.float64)

    # 2. Execute all 3 regimes x 6 seeds using the exact same 802-parameter weights
    regimes_out: Dict[str, Any] = {}
    snapshots: Dict[str, Dict[str, Any]] = {}
    surv_by_regime: Dict[str, List[float]] = {}
    infil_by_regime: Dict[str, List[float]] = {}

    for regime in REGIMES:
        seed_runs: List[Dict[str, Any]] = []
        for s in SEEDS:
            run_res = run_tme_regime(regime, weights, seed=s)
            seed_runs.append(run_res)
            if s == 0:
                st: TMEState = run_res["final_state"]
                cfg0 = get_regime_config(regime, seed=0)
                snapshots[regime] = {
                    "x": st.x.copy(),
                    "w": st.w.copy(),
                    "cell_type": st.cell_type.copy(),
                    "c_grid": st.c_grid.copy(),
                    "q_grid": st.q_grid.copy(),
                    "R_core": float(st.R_core),
                    "L": float(cfg0.L),
                    "metrics": dict(run_res["final_metrics"]),
                }

        regimes_out[regime] = _aggregate_regime_results(regime, seed_runs)
        surv_by_regime[regime] = [float(r["final_metrics"]["tumor_survival"]) for r in seed_runs]
        infil_by_regime[regime] = [float(r["final_metrics"]["core_tcell_infiltration"]) for r in seed_runs]

    # 3. Statistical separation (two-sided Welch's t-test, Mann-Whitney U, Cohen's d)
    surv_cold_vs_hot = _two_group_stats(surv_by_regime["cold_excluded"], surv_by_regime["hot_inflamed"])
    surv_cold_vs_int = _two_group_stats(surv_by_regime["cold_excluded"], surv_by_regime["intervention"])
    infil_hot_vs_cold = _two_group_stats(infil_by_regime["hot_inflamed"], infil_by_regime["cold_excluded"])
    infil_int_vs_cold = _two_group_stats(infil_by_regime["intervention"], infil_by_regime["cold_excluded"])

    statistical_separation = {
        "n_seeds": len(SEEDS),
        "cold_vs_hot_survival_diff": surv_cold_vs_hot["diff"],
        "cold_vs_hot_welch_p": surv_cold_vs_hot["welch_p"],
        "cold_vs_hot_mwu_p": surv_cold_vs_hot["mwu_p"],
        "cold_vs_hot_cohens_d": surv_cold_vs_hot["cohens_d"],
        "cold_vs_intervention_survival_diff": surv_cold_vs_int["diff"],
        "cold_vs_intervention_welch_p": surv_cold_vs_int["welch_p"],
        "cold_vs_intervention_mwu_p": surv_cold_vs_int["mwu_p"],
        "cold_vs_intervention_cohens_d": surv_cold_vs_int["cohens_d"],
        "hot_vs_cold_infiltration_diff": infil_hot_vs_cold["diff"],
        "hot_vs_cold_infiltration_welch_p": infil_hot_vs_cold["welch_p"],
        "hot_vs_cold_infiltration_mwu_p": infil_hot_vs_cold["mwu_p"],
        "hot_vs_cold_infiltration_cohens_d": infil_hot_vs_cold["cohens_d"],
        "intervention_vs_cold_infiltration_diff": infil_int_vs_cold["diff"],
        "intervention_vs_cold_infiltration_welch_p": infil_int_vs_cold["welch_p"],
        "intervention_vs_cold_infiltration_mwu_p": infil_int_vs_cold["mwu_p"],
        "intervention_vs_cold_infiltration_cohens_d": infil_int_vs_cold["cohens_d"],
    }

    # 4. End-to-end Numba CPU throughput benchmark (N = 1,000 -> 10,000, G = 64)
    throughput_rows = benchmark_tme_throughput(
        weights,
        ns=(1000, 5000, 10000),
        n_steps=5,
        G=64,
        seed=0,
    )

    # 5. Strict JSON output (zero NaN/Inf)
    results_payload = {
        "model": {
            "total_params": int(breakdown["total"]),
            "shared_backbone_params": int(breakdown["shared_backbone"]),
            "film_params": int(breakdown["film_lut"]),
            "fp32_bytes": int(breakdown["fp32_bytes"]),
            "smem_128kb_pct": float(breakdown["smem_128kb_pct"]),
            "init_preset": "tme_biophysical",
            "seed": 42,
            "branchless_invariant": "zero_warp_divergence_branchless_film",
        },
        "regimes": regimes_out,
        "statistical_separation": statistical_separation,
        "throughput_benchmark": throughput_rows,
    }

    json_path = DEMO_DIR / "results_tme.json"
    json_text = json.dumps(results_payload, indent=2, allow_nan=False)
    json_path.write_text(json_text, encoding="utf-8")

    # 6. Publication figure
    fig_path = DEMO_DIR / "fig_immune_tme_regimes.png"
    _render_publication_figure(fig_path, snapshots, results_payload)

    # Concise stdout summary
    print(f"[FiLM-TAN iTME] Model: {breakdown['total']} params ({breakdown['fp32_bytes']} B FP32, {breakdown['smem_128kb_pct']:.3f}% SMEM)")
    for r in REGIMES:
        fs = regimes_out[r]["final_stats"]
        print(
            f"  - {r:14s}: survival={fs['tumor_survival']['mean']:.4f}+/-{fs['tumor_survival']['std']:.4f}, "
            f"infil={fs['core_tcell_infiltration']['mean']:.4f}+/-{fs['core_tcell_infiltration']['std']:.4f}, "
            f"max_R_cons={regimes_out[r]['max_R_cons']:.1f}"
        )
    print(
        f"  - Separation: Cold-Hot surv diff={statistical_separation['cold_vs_hot_survival_diff']:.4f} "
        f"(Welch p={statistical_separation['cold_vs_hot_welch_p']:.3e}, MWU p={statistical_separation['cold_vs_hot_mwu_p']:.5f}); "
        f"Cold-Int surv diff={statistical_separation['cold_vs_intervention_survival_diff']:.4f} "
        f"(Welch p={statistical_separation['cold_vs_intervention_welch_p']:.3e})"
    )
    for row in throughput_rows:
        print(
            f"  - Benchmark N={row['N']:5d}, G={row['G']}: "
            f"{row['ms_per_step']:.2f} ms/step, {row['cells_per_sec']:.0f} cells/s, nan={row['nan_count']}"
        )


if __name__ == "__main__":
    main()
