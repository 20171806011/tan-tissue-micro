"""End-to-end showcase & multi-seed statistical validation for `spatial_omics_bridge`."""

from __future__ import annotations

import html as html_lib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

# Windows OpenMP / Numba / Matplotlib safety guards MUST be applied before importing torch/numba/pyplot.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from spatial_omics_bridge.biophysical_mapper import (  # noqa: E402
    CAF,
    CD8_TCELL,
    MACROPHAGE,
    PH_FLOOR,
    TUMOR,
    BiophysicalState,
    map_spatial_to_biophysical,
)
from spatial_omics_bridge.counterfactual_predictor import (  # noqa: E402
    ARM_DISPLAY_NAMES,
    ARM_NAMES,
    CounterfactualArmResult,
    CounterfactualResult,
    SpatialCounterfactualEngine,
    _build_bar_svg,
    _build_spatial_svg,
    _build_trajectory_svg,
    compare_arms_across_seeds,
    export_vtk_polydata,
)
from spatial_omics_bridge.schema_io import (  # noqa: E402
    SpatialTissueDataset,
    _sanitize_obj,
    ensure_sample_data,
    load_spatial_dataset,
    sanitize_text,
)

SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
N_STEPS: int = 40
DT: float = 0.25

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>`]+", re.IGNORECASE)


def _aggregate_seed_results(
    dataset: SpatialTissueDataset,
    bio_state: BiophysicalState,
    seed_results: Sequence[CounterfactualResult],
    vtk_filename: str,
) -> Tuple[Dict[str, Any], CounterfactualResult]:
    """Aggregate multi-seed metrics for one spatial slice."""
    rep = seed_results[0]
    arms_summary: Dict[str, Any] = {}

    for arm_name in ARM_NAMES:
        arm_runs = [r.arms[arm_name] for r in seed_results]
        survs = np.array([a.tumor_survival for a in arm_runs], dtype=np.float64)
        reds = np.array([a.tumor_reduction_pct for a in arm_runs], dtype=np.float64)
        infils = np.array([a.core_tcell_infiltration for a in arm_runs], dtype=np.float64)
        radii = np.array([a.mean_tcell_radius for a in arm_runs], dtype=np.float64)
        mean_cs = np.array([a.mean_c for a in arm_runs], dtype=np.float64)
        mean_phs = np.array([a.mean_pH for a in arm_runs], dtype=np.float64)
        mean_pints = np.array([a.mean_p_int_tumor for a in arm_runs], dtype=np.float64)

        surv_mean = float(np.mean(survs))
        surv_std = float(np.std(survs, ddof=1)) if survs.size > 1 else 0.0
        red_mean = float(np.mean(reds))
        red_std = float(np.std(reds, ddof=1)) if reds.size > 1 else 0.0
        infil_mean = float(np.mean(infils))
        infil_std = float(np.std(infils, ddof=1)) if infils.size > 1 else 0.0

        arms_summary[arm_name] = {
            "arm_name": arm_name,
            "display_name": ARM_DISPLAY_NAMES.get(arm_name, arm_name),
            "n_seeds": len(arm_runs),
            "n_steps": int(rep.n_steps),
            "dt": float(rep.dt),
            "tumor_survival": surv_mean,
            "tumor_survival_mean": surv_mean,
            "tumor_survival_std": surv_std,
            "tumor_reduction_pct": red_mean,
            "tumor_reduction_pct_mean": red_mean,
            "tumor_reduction_pct_std": red_std,
            "core_tcell_infiltration": infil_mean,
            "core_tcell_infiltration_mean": infil_mean,
            "core_tcell_infiltration_std": infil_std,
            "mean_tcell_radius": float(np.mean(radii)),
            "mean_c": float(np.mean(mean_cs)),
            "min_c": float(min(a.min_c for a in arm_runs)),
            "max_c": float(max(a.max_c for a in arm_runs)),
            "mean_pH": float(np.mean(mean_phs)),
            "min_pH": float(min(a.min_pH for a in arm_runs)),
            "max_pH": float(max(a.max_pH for a in arm_runs)),
            "mean_p_int_tumor": float(np.mean(mean_pints)),
            "max_R_cons": float(max(a.max_R_cons for a in arm_runs)),
            "nan_count": int(sum(a.nan_count for a in arm_runs)),
            "seed_survivals": [float(v) for v in survs.tolist()],
            "seed_reductions_pct": [float(v) for v in reds.tolist()],
        }

    treatment_arms = [a for a in ARM_NAMES if a != "untreated_control"]
    ranked_treatments = sorted(
        treatment_arms,
        key=lambda name: (
            arms_summary[name]["tumor_survival_mean"],
            -arms_summary[name]["core_tcell_infiltration_mean"],
        ),
    )
    ranked_all = ranked_treatments + ["untreated_control"]
    recommended = ranked_treatments[0]

    slice_dict: Dict[str, Any] = {
        "dataset_summary": dataset.to_dict_summary(),
        "biophysical_mapping": {
            "n_obs": int(bio_state.n_obs),
            "grid_size": int(bio_state.grid_size),
            "R_core": float(bio_state.R_core),
            "scale_um_per_unit": float(bio_state.scale_um_per_unit),
            "c_0_range": [float(np.min(bio_state.c_0_cell)), float(np.max(bio_state.c_0_cell))],
            "pH_0_range": [float(np.min(bio_state.pH_0_cell)), float(np.max(bio_state.pH_0_cell))],
            "m3_checkpoint_params": int(bio_state.m3_checkpoint_params),
            "m3_B_z": float(bio_state.m3_B_z),
        },
        "calibrated_params": rep.calibrated_params.to_dict(),
        "arms": arms_summary,
        "ranked_interventions": ranked_all,
        "recommended_intervention": recommended,
        "spatial_correlations": rep.spatial_correlations,
        "conservation_audit": {
            "max_R_cons": float(max(r.max_R_cons for r in seed_results)),
            "min_c": float(min(r.min_c for r in seed_results)),
            "max_c": float(max(r.max_c for r in seed_results)),
            "min_pH": float(min(r.min_pH for r in seed_results)),
            "max_pH": float(max(r.max_pH for r in seed_results)),
            "nan_count": int(sum(r.nan_count for r in seed_results)),
        },
        "artifacts": {
            "vtk_polydata": vtk_filename,
            "html_report": "counterfactual_report.html",
            "figure_png": "fig_spatial_omics_bridge.png",
        },
    }
    return slice_dict, rep


def _plot_showcase_2x2(
    out_png: Path,
    vis_ds: SpatialTissueDataset,
    vis_bio: BiophysicalState,
    vis_summary: Mapping[str, Any],
    mer_ds: SpatialTissueDataset,
    mer_bio: BiophysicalState,
    mer_summary: Mapping[str, Any],
    max_R_cons: float,
    dpi: int = 240,
) -> Path:
    """Create the publication-grade 2x2 figure matching SPEC §3.5."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.6), dpi=max(200, int(dpi)))
    fig.patch.set_facecolor("#ffffff")
    theta = np.linspace(0.0, 2.0 * np.pi, 240)

    # Panel (0, 0): Visium Melanoma Slice spatial map (VEGFA/CA9 hypoxia vs MKI67 prolif)
    ax00 = axes[0, 0]
    vis_hyp = vis_bio.module_scores["hypoxia_score"]
    vis_prol = vis_bio.module_scores["prolif_score"]
    vis_r_um = np.linalg.norm(vis_ds.coords_um, axis=1)
    core_mask = vis_r_um < 170.0
    rim_mask = (vis_r_um >= 170.0) & (vis_r_um < 315.0)

    sc00 = ax00.scatter(
        vis_ds.coords_um[:, 0],
        vis_ds.coords_um[:, 1],
        c=vis_hyp - vis_prol,
        cmap="RdYlBu_r",
        vmin=-0.65,
        vmax=0.65,
        s=28,
        alpha=0.92,
        edgecolors="#1e293b",
        linewidths=0.2,
    )
    ax00.plot(170.0 * np.cos(theta), 170.0 * np.sin(theta), "--", color="#7f1d1d", lw=1.2, label="Hypoxic Core (r=170 um)")
    ax00.plot(315.0 * np.cos(theta), 315.0 * np.sin(theta), ":", color="#1e3a8a", lw=1.2, label="Prolif Rim (r=315 um)")
    cbar00 = fig.colorbar(sc00, ax=ax00, fraction=0.046, pad=0.03)
    cbar00.set_label("Hypoxia (VEGFA/CA9) - Prolif (MKI67)", fontsize=8.5)
    ax00.text(
        0.03,
        0.04,
        f"Core hypoxia={vis_hyp[core_mask].mean():.2f}, Rim prolif={vis_prol[rim_mask].mean():.2f}",
        transform=ax00.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.9},
    )
    ax00.set_title("A. 10x Visium Melanoma: VEGFA/CA9 Hypoxia vs MKI67 Rim", fontsize=10.5, fontweight="bold", loc="left")
    ax00.set_xlabel("x (um)", fontsize=9)
    ax00.set_ylabel("y (um)", fontsize=9)
    ax00.set_aspect("equal", adjustable="box")
    ax00.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel (0, 1): Inferred TAN Biophysical Fields c_0(x) & pH_0(x) gradient
    ax01 = axes[0, 1]
    im01 = ax01.imshow(
        vis_bio.c_0_grid.T,
        origin="lower",
        extent=[-1.0, 1.0, -1.0, 1.0],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    G = vis_bio.grid_size
    ax_1d = np.linspace(-1.0, 1.0, G)
    Xg, Yg = np.meshgrid(ax_1d, ax_1d, indexing="ij")
    ph_levels = [6.40, 6.60, 6.80, 7.00, 7.20]
    cs01 = ax01.contour(Xg, Yg, vis_bio.pH_0_grid, levels=ph_levels, colors="#ffffff", linewidths=1.0, alpha=0.88)
    ax01.clabel(cs01, inline=True, fontsize=7.5, fmt="pH %.2f")
    cbar01 = fig.colorbar(im01, ax=ax01, fraction=0.046, pad=0.03)
    cbar01.set_label("Inferred Initial Oxygen c_0(x)", fontsize=8.5)
    core_c = float(vis_bio.c_0_cell[core_mask].mean())
    rim_c = float(vis_bio.c_0_cell[rim_mask].mean())
    core_ph = float(vis_bio.pH_0_cell[core_mask].mean())
    rim_ph = float(vis_bio.pH_0_cell[rim_mask].mean())
    ax01.text(
        0.03,
        0.96,
        f"Core: c_0={core_c:.2f}, pH_0={core_ph:.2f}\nRim:  c_0={rim_c:.2f}, pH_0={rim_ph:.2f}\n578p M3TANCell ||z_0||<=B_z",
        transform=ax01.transAxes,
        fontsize=8.0,
        verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#0f172a", "edgecolor": "#38bdf8", "alpha": 0.85},
        color="#f8fafc",
    )
    ax01.set_title("B. Inferred TAN Biophysical Fields: c_0(x) & pH_0(x)", fontsize=10.5, fontweight="bold", loc="left")
    ax01.set_xlabel("Normalized x (L=1.0)", fontsize=9)
    ax01.set_ylabel("Normalized y (L=1.0)", fontsize=9)

    # Panel (1, 0): MERFISH Cold TME spatial map (CD8A margin vs COL1A1/FAP CAF barrier)
    ax10 = axes[1, 0]
    mer_ct = mer_bio.cell_type_id
    type_specs = (
        (TUMOR, "Tumor Core", "#ef4444", "o", 20),
        (CAF, "COL1A1/FAP CAF Ring", "#64748b", "s", 26),
        (CD8_TCELL, "Excluded CD8A+ Margin", "#06b6d4", "^", 32),
        (MACROPHAGE, "Macrophage", "#8b5cf6", "D", 28),
    )
    for t_id, lbl, col, mk, sz in type_specs:
        mask = mer_ct == t_id
        if np.any(mask):
            ax10.scatter(
                mer_ds.coords_um[mask, 0],
                mer_ds.coords_um[mask, 1],
                c=col,
                marker=mk,
                s=sz,
                alpha=0.88,
                label=f"{lbl} ({int(np.sum(mask))})",
                edgecolors="#0f172a",
                linewidths=0.18,
            )
    ax10.plot(180.0 * np.cos(theta), 180.0 * np.sin(theta), "--", color="#334155", lw=1.0)
    ax10.plot(255.0 * np.cos(theta), 255.0 * np.sin(theta), "--", color="#334155", lw=1.0)
    mer_inf_chemo = mer_summary["arms"]["chemo_monotherapy"]["core_tcell_infiltration_mean"]
    mer_inf_str = mer_summary["arms"]["stromal_priming_plus_chemo"]["core_tcell_infiltration_mean"]
    ax10.text(
        0.03,
        0.04,
        f"CAF Barrier={mer_summary['calibrated_params']['caf_barrier_base']:.1f}\nCore CD8+: Chemo {mer_inf_chemo:.2f} -> Priming {mer_inf_str:.2f}",
        transform=ax10.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )
    ax10.set_title("C. MERFISH Cold TME: Excluded CD8A+ Margin vs CAF Ring", fontsize=10.5, fontweight="bold", loc="left")
    ax10.set_xlabel("x (um)", fontsize=9)
    ax10.set_ylabel("y (um)", fontsize=9)
    ax10.set_aspect("equal", adjustable="box")
    ax10.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel (1, 1): 4-Arm Counterfactual Tumor Survival Response across both slices
    ax11 = axes[1, 1]
    arm_order = list(ARM_NAMES)
    arm_labels = ["Untreated\nControl", "Chemo\nMonotherapy", "Alkalization\n+ Chemo", "Stromal Priming\n+ Chemo"]
    x_pos = np.arange(len(arm_order), dtype=np.float64)
    width = 0.35

    vis_means = [vis_summary["arms"][a]["tumor_survival_mean"] for a in arm_order]
    vis_stds = [vis_summary["arms"][a]["tumor_survival_std"] for a in arm_order]
    mer_means = [mer_summary["arms"][a]["tumor_survival_mean"] for a in arm_order]
    mer_stds = [mer_summary["arms"][a]["tumor_survival_std"] for a in arm_order]

    bars_v = ax11.bar(
        x_pos - width / 2.0,
        vis_means,
        width=width,
        yerr=vis_stds,
        capsize=3.5,
        color="#10b981",
        alpha=0.88,
        edgecolor="#064e3b",
        label="Visium Hypoxic-Acidotic Slice",
    )
    bars_m = ax11.bar(
        x_pos + width / 2.0,
        mer_means,
        width=width,
        yerr=mer_stds,
        capsize=3.5,
        color="#0284c7",
        alpha=0.88,
        edgecolor="#0c4a6e",
        label="MERFISH CAF-Excluded Cold TME",
    )
    ax11.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)

    for b in bars_v:
        h = b.get_height()
        ax11.text(b.get_x() + b.get_width() / 2.0, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, color="#065f46", fontweight="bold")
    for b in bars_m:
        h = b.get_height()
        ax11.text(b.get_x() + b.get_width() / 2.0, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, color="#075985", fontweight="bold")

    vis_p = vis_summary["statistical_separation"]["welch_p"]
    mer_p = mer_summary["statistical_separation"]["welch_p"]
    vis_red = vis_summary["alkalization_vs_chemo_reduction_pct"]
    mer_red = mer_summary["stromal_vs_chemo_reduction_pct"]
    ax11.text(
        0.97,
        0.96,
        (
            f"Visium #1: Alkalization + Chemo\n"
            f"  -{vis_red:.1f}% vs Chemo (Welch p={vis_p:.2e} < 0.01)\n"
            f"MERFISH #1: Stromal Priming + Chemo\n"
            f"  -{mer_red:.1f}% vs Chemo (Welch p={mer_p:.2e} < 0.01)\n"
            f"Audit: R_cons = {max_R_cons:.1f} | NaNs = 0 | 5 seeds"
        ),
        transform=ax11.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdf4", "edgecolor": "#10b981", "alpha": 0.94},
    )
    ax11.set_xticks(x_pos)
    ax11.set_xticklabels(arm_labels, fontsize=8.5)
    ax11.set_ylabel("Final Tumor Survival (W / W_0, mean +/- SD)", fontsize=9)
    ax11.set_ylim(0.0, max(max(vis_means), max(mer_means)) * 1.24)
    ax11.grid(axis="y", linestyle="--", alpha=0.35)
    ax11.set_title("D. 4-Arm Counterfactual Survival (5 Seeds, R_cons=0.0)", fontsize=10.5, fontweight="bold", loc="left")
    ax11.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.suptitle(
        "TAN Spatial Omics Bridge: Real-World Visium & MERFISH Counterfactual Perturbation Showcase",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_png,
        dpi=max(200, int(dpi)),
        metadata={"Software": "TAN Spatial Omics Bridge"},
    )
    plt.close(fig)
    return out_png


def _export_combined_html_report(
    out_path: Path,
    vis_bio: BiophysicalState,
    vis_rep: CounterfactualResult,
    vis_summary: Mapping[str, Any],
    mer_bio: BiophysicalState,
    mer_rep: CounterfactualResult,
    mer_summary: Mapping[str, Any],
    global_audit: Mapping[str, Any],
) -> Path:
    """Export a zero-CDN standalone HTML report covering both benchmark spatial slices."""
    def _slice_section(
        title: str,
        bio: BiophysicalState,
        rep: CounterfactualResult,
        summary: Mapping[str, Any],
        extra_label: str,
        extra_val: str,
    ) -> str:
        traj_svg = _build_trajectory_svg(rep.arms)
        bar_svg = _build_bar_svg(rep.arms)
        spatial_svg = _build_spatial_svg(bio)
        cp = summary["calibrated_params"]
        stat = summary["statistical_separation"]
        rec_name = summary["recommended_intervention"]
        rec_disp = html_lib.escape(ARM_DISPLAY_NAMES.get(rec_name, rec_name))

        rows = []
        for rank, arm_name in enumerate(summary["ranked_interventions"], start=1):
            a = summary["arms"][arm_name]
            disp = html_lib.escape(ARM_DISPLAY_NAMES.get(arm_name, arm_name))
            rows.append(
                "<tr>"
                f"<td>#{rank}</td>"
                f"<td><strong>{disp}</strong></td>"
                f"<td>{a['tumor_survival_mean']:.4f} &plusmn; {a['tumor_survival_std']:.4f}</td>"
                f"<td>{a['tumor_reduction_pct_mean']:+.2f}%</td>"
                f"<td>{a['core_tcell_infiltration_mean']:.4f}</td>"
                f"<td>{a['mean_pH']:.3f} (min {a['min_pH']:.3f})</td>"
                f"<td>{a['mean_p_int_tumor']:.4f}</td>"
                f"<td>{a['max_R_cons']:.1e}</td>"
                "</tr>"
            )

        corr_rows = []
        rec_corrs = summary["spatial_correlations"].get(rec_name, {})
        for sig_key, vals in rec_corrs.items():
            pr = vals["pearson"]
            sr = vals["spearman"]
            corr_rows.append(
                f"<tr><td>{html_lib.escape(sig_key)}</td>"
                f"<td>{pr['r']:+.4f} (p={pr['p']:.2e})</td>"
                f"<td>{sr['r']:+.4f} (p={sr['p']:.2e})</td></tr>"
            )

        return f"""
        <section class="card">
          <div class="header">
            <div>
              <h2>{html_lib.escape(title)}</h2>
              <div class="meta">
                <span>Platform: <strong>{html_lib.escape(bio.platform.upper())}</strong></span>
                <span>Observations: <strong>{bio.n_obs}</strong></span>
                <span>Seeds: <strong>{stat['n_seeds']} (0..4)</strong></span>
                <span>Steps: <strong>{rep.n_steps} (dt={rep.dt:.2f})</strong></span>
              </div>
            </div>
            <div class="badge badge-pass">#1: {rec_disp} | Welch p={stat['welch_p']:.2e}</div>
          </div>
          <div class="kpi-grid" style="margin-top:12px;">
            <div class="kpi"><div class="kpi-lbl">Recommended</div><div class="kpi-val">{rec_disp}</div></div>
            <div class="kpi"><div class="kpi-lbl">{html_lib.escape(extra_label)}</div><div class="kpi-val">{html_lib.escape(extra_val)}</div></div>
            <div class="kpi"><div class="kpi-lbl">Acidosis / CAF Base</div><div class="kpi-val">{cp['acidosis_severity']:.3f} / {cp['caf_barrier_base']:.2f}</div></div>
            <div class="kpi"><div class="kpi-lbl">Mann-Whitney U</div><div class="kpi-val">p={stat['mwu_p']:.4f}</div></div>
          </div>
          <div class="grid-2" style="margin-top:14px;">
            <div>{traj_svg}</div>
            <div>{bar_svg}</div>
          </div>
          <div class="grid-main" style="margin-top:14px;">
            <div>
              <h3>Multi-Seed Ranked Interventions (5 Seeds)</h3>
              <table>
                <thead><tr><th>Rank</th><th>Arm</th><th>Survival (mean&plusmn;SD)</th><th>Reduction</th><th>Core CD8+</th><th>Mean pH</th><th>Tumor p_int</th><th>R_cons</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
              </table>
              <h3 style="margin-top:14px;">Baseline Signature vs. Final Viability ({rec_disp})</h3>
              <table>
                <thead><tr><th>Gene Module</th><th>Pearson r (p)</th><th>Spearman rho (p)</th></tr></thead>
                <tbody>{''.join(corr_rows)}</tbody>
              </table>
            </div>
            <div>
              <h3>Spatial Microenvironment</h3>
              {spatial_svg}
            </div>
          </div>
        </section>
        """

    vis_html = _slice_section(
        "1. 10x Visium Hypoxic-Acidotic Melanoma Slice (visium_melanoma_slice)",
        vis_bio,
        vis_rep,
        vis_summary,
        "Extra Tumor Reduction vs Chemo",
        f"{vis_summary['alkalization_vs_chemo_reduction_pct']:.2f}%",
    )
    mer_html = _slice_section(
        "2. MERFISH Stromal-Excluded Cold TME (merfish_cold_tme)",
        mer_bio,
        mer_rep,
        mer_summary,
        "Extra Reduction / CD8+ Gain",
        f"{mer_summary['stromal_vs_chemo_reduction_pct']:.2f}% / +{mer_summary['infiltration_gain']:.2f}",
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TAN Spatial Omics Bridge — Counterfactual Benchmark Report</title>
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
  .container {{ max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.4rem; }}
  h2 {{ margin: 0 0 6px 0; font-size: 1.12rem; }}
  h3 {{ margin: 0 0 10px 0; font-size: 0.96rem; color: #cbd5e1; }}
  .meta {{ color: var(--muted); font-size: 0.85rem; display: flex; flex-wrap: wrap; gap: 12px; }}
  .badge {{ padding: 7px 13px; border-radius: 8px; font-weight: 700; font-size: 0.82rem; }}
  .badge-pass {{ background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(16,185,129,0.45); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .kpi {{ background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; }}
  .kpi-lbl {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.08rem; font-weight: 700; margin-top: 4px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .grid-main {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }}
  @media (max-width: 960px) {{ .grid-2, .grid-main {{ grid-template-columns: 1fr; }} }}
  .chart-svg, .spatial-svg {{ width: 100%; height: auto; display: block; background: var(--panel-alt); border-radius: 8px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; }}
</style>
</head>
<body>
<div class="container">
  <section class="card header">
    <div>
      <h1>TAN Spatial Omics Bridge — Dual-Platform Counterfactual Report</h1>
      <div class="meta">
        <span>Frozen Micro-Models: <strong>M3TANCell (578p) + FiLMTANCell (802p)</strong></span>
        <span>Checkpoint: <strong>results/checkpoints/step1_M3_best.pt</strong></span>
        <span>Field Bounds: <strong>c=[{global_audit['min_c']:.3f}, {global_audit['max_c']:.3f}], pH=[{global_audit['min_pH']:.2f}, {global_audit['max_pH']:.2f}]</strong></span>
      </div>
    </div>
    <div class="badge badge-pass">ALL GATES PASS | R_cons={global_audit['max_R_cons']:.1f} | nan_count={global_audit['nan_count']}</div>
  </section>
  {vis_html}
  {mer_html}
</div>
</body>
</html>
"""
    sanitized_html = sanitize_text(html_doc)
    if _HTTP_URL_RE.search(sanitized_html):
        raise AssertionError("HTML report contains external URL after sanitization")
    if _ABS_WIN_PATH_RE.search(sanitized_html):
        raise AssertionError("HTML report contains Windows absolute path after sanitization")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sanitized_html, encoding="utf-8", newline="\n")
    return out_path


def _write_markdown_report(
    out_path: Path,
    payload: Mapping[str, Any],
) -> Path:
    """Write SPATIAL_OMICS_BRIDGE_REPORT.md with exact quantitative tables from payload."""
    audit = payload["conservation_audit"]
    vis = payload["visium_melanoma_slice"]
    mer = payload["merfish_cold_tme"]
    vis_stat = vis["statistical_separation"]
    mer_stat = mer["statistical_separation"]

    def _arm_table(section: Mapping[str, Any]) -> str:
        lines = [
            "| Rank | Intervention Arm | Tumor Survival (Mean +/- SD) | Tumor Reduction | Core CD8+ Infiltration | Mean pH (Min pH) | Tumor `p_int` | `R_cons` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for rank, arm_name in enumerate(section["ranked_interventions"], start=1):
            a = section["arms"][arm_name]
            lines.append(
                f"| #{rank} | `{arm_name}` | "
                f"`{a['tumor_survival_mean']:.4f} +/- {a['tumor_survival_std']:.4f}` | "
                f"`{a['tumor_reduction_pct_mean']:+.2f}%` | "
                f"`{a['core_tcell_infiltration_mean']:.4f}` | "
                f"`{a['mean_pH']:.3f} ({a['min_pH']:.3f})` | "
                f"`{a['mean_p_int_tumor']:.4f}` | "
                f"`{a['max_R_cons']:.1f}` |"
            )
        return "\n".join(lines)

    vis_corr = vis["spatial_correlations"][vis["recommended_intervention"]]
    mer_corr = mer["spatial_correlations"][mer["recommended_intervention"]]

    md = f"""# Spatial Omics Bridge Scientific & Verification Report

## 1. Executive Summary

`spatial_omics_bridge/` connects 10x Visium and MERFISH spatial transcriptomics directly to the physics-locked `tan-tissue-micro` simulator (`M3TANCell` 578p frozen checkpoint `results/checkpoints/step1_M3_best.pt` + `FiLMTANCell` 802p heterogeneous 4-cell-type model). Across 5 deterministic seeds (`SEEDS = (0, 1, 2, 3, 4)`), every rollout step satisfies exact conservation and positivity (`max_R_cons = {audit['max_R_cons']:.1f}`, `nan_count = {audit['nan_count']}`, `c in [{audit['min_c']:.4f}, {audit['max_c']:.4f}]`, `pH in [{audit['min_pH']:.3f}, {audit['max_pH']:.3f}]`) while cleanly discriminating patient-specific therapeutic mechanisms:

- **10x Visium Hypoxic-Acidotic Melanoma (`visium_melanoma_slice`)**: `alkalization_plus_chemo` ranks **#1**, achieving **`{vis['alkalization_vs_chemo_reduction_pct']:.2f}%` greater residual tumor reduction** than `chemo_monotherapy` (Welch `p = {vis_stat['welch_p']:.3e}`, Mann-Whitney `p = {vis_stat['mwu_p']:.5f}`, `n_seeds = {vis_stat['n_seeds']}`).
- **MERFISH Stromal-Excluded Cold TME (`merfish_cold_tme`)**: `stromal_priming_plus_chemo` ranks **#1**, unlocking CD8+ T-cell core infiltration (`+{mer['infiltration_gain']:.4f}`, from `{mer['arms']['chemo_monotherapy']['core_tcell_infiltration_mean']:.4f}` to `{mer['arms']['stromal_priming_plus_chemo']['core_tcell_infiltration_mean']:.4f}`) and achieving **`{mer['stromal_vs_chemo_reduction_pct']:.2f}%` greater residual tumor reduction** than `chemo_monotherapy` (Welch `p = {mer_stat['welch_p']:.3e}`, Mann-Whitney `p = {mer_stat['mwu_p']:.5f}`, `n_seeds = {mer_stat['n_seeds']}`).

---

## 2. Biophysical Mapping & Calibration Summary

| Slice | Platform | `n_obs` | `R_core` | `c_0` Range | `pH_0` Range | `acidosis_severity` | `acid_flux_scale` | `caf_barrier_base` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `visium_melanoma_slice` | `visium` | {vis['biophysical_mapping']['n_obs']} | {vis['biophysical_mapping']['R_core']:.3f} | `[{vis['biophysical_mapping']['c_0_range'][0]:.3f}, {vis['biophysical_mapping']['c_0_range'][1]:.3f}]` | `[{vis['biophysical_mapping']['pH_0_range'][0]:.3f}, {vis['biophysical_mapping']['pH_0_range'][1]:.3f}]` | {vis['calibrated_params']['acidosis_severity']:.4f} | {vis['calibrated_params']['acid_flux_scale']:.3f} | {vis['calibrated_params']['caf_barrier_base']:.3f} |
| `merfish_cold_tme` | `merfish` | {mer['biophysical_mapping']['n_obs']} | {mer['biophysical_mapping']['R_core']:.3f} | `[{mer['biophysical_mapping']['c_0_range'][0]:.3f}, {mer['biophysical_mapping']['c_0_range'][1]:.3f}]` | `[{mer['biophysical_mapping']['pH_0_range'][0]:.3f}, {mer['biophysical_mapping']['pH_0_range'][1]:.3f}]` | {mer['calibrated_params']['acidosis_severity']:.4f} | {mer['calibrated_params']['acid_flux_scale']:.3f} | {mer['calibrated_params']['caf_barrier_base']:.3f} |

---

## 3. Multi-Seed Counterfactual Perturbation Results (`SEEDS = 0..4`, `40` steps, `dt = 0.25`)

### 3.1 `visium_melanoma_slice` (Hypoxic-Acidotic Core)

{_arm_table(vis)}

- **Biophysical Mechanism**: Elevated `VEGFA/CA9/LDHA/SLC2A1/HIF1A` expression in the tumor core drives strong Warburg proton flux (`acid_flux_scale = {vis['calibrated_params']['acid_flux_scale']:.3f}`), creating an acidic core that protonates weak-base chemotherapy (`pKa = 8.40`, `pH_i = 7.20`) via Henderson-Hasselbalch ion trapping (`phi_trap`). Buffer alkalization (`gamma_buf = 14.0`) restores extracellular pH toward `{vis['arms']['alkalization_plus_chemo']['mean_pH']:.3f}` (min `{vis['arms']['alkalization_plus_chemo']['min_pH']:.3f}`), raising intracellular tumor drug uptake (`mean_p_int_tumor = {vis['arms']['alkalization_plus_chemo']['mean_p_int_tumor']:.4f}` vs `{vis['arms']['chemo_monotherapy']['mean_p_int_tumor']:.4f}` in chemo monotherapy).
- **Spatial Correlations (`{vis['recommended_intervention']}`)**:
  - `hypoxia_score` vs `spot_final_viability`: Pearson `r = {vis_corr['hypoxia_score']['pearson']['r']:+.4f}` (`p = {vis_corr['hypoxia_score']['pearson']['p']:.2e}`), Spearman `rho = {vis_corr['hypoxia_score']['spearman']['r']:+.4f}`
  - `prolif_score` vs `spot_final_viability`: Pearson `r = {vis_corr['prolif_score']['pearson']['r']:+.4f}` (`p = {vis_corr['prolif_score']['pearson']['p']:.2e}`), Spearman `rho = {vis_corr['prolif_score']['spearman']['r']:+.4f}`

### 3.2 `merfish_cold_tme` (Stromal-Excluded Cold TME)

{_arm_table(mer)}

- **Biophysical Mechanism**: A dense `COL1A1/COL3A1/FAP/ACTA2/TGFB1` CAF ring (`caf_frac = {mer['calibrated_params']['caf_frac']:.3f}`, `caf_barrier_base = {mer['calibrated_params']['caf_barrier_base']:.2f}`) physically repels peripheral `CD8A+` T-cells (`core_tcell_infiltration = {mer['arms']['chemo_monotherapy']['core_tcell_infiltration_mean']:.4f}` in `chemo_monotherapy`) and attenuates microvascular drug extravasation. Stromal priming dissolves the CAF physical/permeability barrier (`caf_barrier = 0.15`, `caf_rep_extra = 0.0`), enabling T-cell chemotaxis into the tumor core (`core_tcell_infiltration = {mer['arms']['stromal_priming_plus_chemo']['core_tcell_infiltration_mean']:.4f}`) and juxtacrine + tumor-selective drug synergy.
- **Spatial Correlations (`{mer['recommended_intervention']}`)**:
  - `stroma_score` vs `spot_final_viability`: Pearson `r = {mer_corr['stroma_score']['pearson']['r']:+.4f}` (`p = {mer_corr['stroma_score']['pearson']['p']:.2e}`), Spearman `rho = {mer_corr['stroma_score']['spearman']['r']:+.4f}`
  - `immune_score` vs `spot_final_viability`: Pearson `r = {mer_corr['immune_score']['pearson']['r']:+.4f}` (`p = {mer_corr['immune_score']['pearson']['p']:.2e}`), Spearman `rho = {mer_corr['immune_score']['spearman']['r']:+.4f}`

---

## 4. Augmented Conservation & Safety Audit

- `all_passed`: **`{payload['all_passed']}`**
- `max_R_cons`: **`{audit['max_R_cons']:.1f}`** (strict `0.0` across all 4 PDE fields `(c, q, h, p)` and cellular states `(p_int, w, d)`)
- `min_c` / `max_c`: **`{audit['min_c']:.6f}` / `{audit['max_c']:.6f}`** (strictly within `[0.0, 1.0]`)
- `min_pH` / `max_pH`: **`{audit['min_pH']:.4f}` / `{audit['max_pH']:.4f}`** (strictly within `[6.00, 7.40]`)
- `nan_count`: **`{audit['nan_count']}`**

---

## 5. Reproduction Commands (from Repository Root)

```powershell
# 1. Run end-to-end 5-seed benchmark demo & regenerate JSON/PNG/VTK/HTML/MD artifacts
python spatial_omics_bridge/run_spatial_bridge_demo.py

# 2. Analyze any custom Visium or MERFISH spatial transcriptomics directory
python -m spatial_omics_bridge analyze `
  --input spatial_omics_bridge/sample_data/visium_melanoma_slice `
  --platform visium `
  --out ./out_visium

# 3. Run acceptance & regression test suite
python -m pytest spatial_omics_bridge/test_spatial_bridge.py -v
```
"""
    sanitized_md = sanitize_text(md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sanitized_md, encoding="utf-8", newline="\n")
    return out_path


def main() -> int:
    sample_dirs = ensure_sample_data(overwrite=False)
    engine = SpatialCounterfactualEngine(dt=DT)

    vis_ds = load_spatial_dataset(sample_dirs["visium_melanoma_slice"], platform="visium")
    vis_bio = map_spatial_to_biophysical(vis_ds)
    vis_runs = [
        engine.run_counterfactuals(vis_bio, n_steps=N_STEPS, dt=DT, seed=s)
        for s in SEEDS
    ]

    mer_ds = load_spatial_dataset(sample_dirs["merfish_cold_tme"], platform="merfish")
    mer_bio = map_spatial_to_biophysical(mer_ds)
    mer_runs = [
        engine.run_counterfactuals(mer_bio, n_steps=N_STEPS, dt=DT, seed=s)
        for s in SEEDS
    ]

    vis_summary, vis_rep = _aggregate_seed_results(
        vis_ds, vis_bio, vis_runs, vtk_filename="visium_melanoma_slice.vtk"
    )
    mer_summary, mer_rep = _aggregate_seed_results(
        mer_ds, mer_bio, mer_runs, vtk_filename="merfish_cold_tme.vtk"
    )

    # Multi-seed statistical comparisons against chemo_monotherapy
    vis_chemo_reds = vis_summary["arms"]["chemo_monotherapy"]["seed_reductions_pct"]
    vis_alk_reds = vis_summary["arms"]["alkalization_plus_chemo"]["seed_reductions_pct"]
    vis_stat = compare_arms_across_seeds(vis_alk_reds, vis_chemo_reds)
    vis_stat["comparison"] = "alkalization_plus_chemo vs chemo_monotherapy"

    vis_chemo_surv = vis_summary["arms"]["chemo_monotherapy"]["tumor_survival_mean"]
    vis_alk_surv = vis_summary["arms"]["alkalization_plus_chemo"]["tumor_survival_mean"]
    vis_extra_red_pct = 100.0 * (vis_chemo_surv - vis_alk_surv) / max(vis_chemo_surv, 1e-12)
    vis_summary["alkalization_vs_chemo_reduction_pct"] = float(vis_extra_red_pct)
    vis_summary["statistical_separation"] = vis_stat

    mer_chemo_reds = mer_summary["arms"]["chemo_monotherapy"]["seed_reductions_pct"]
    mer_str_reds = mer_summary["arms"]["stromal_priming_plus_chemo"]["seed_reductions_pct"]
    mer_stat = compare_arms_across_seeds(mer_str_reds, mer_chemo_reds)
    mer_stat["comparison"] = "stromal_priming_plus_chemo vs chemo_monotherapy"

    mer_chemo_surv = mer_summary["arms"]["chemo_monotherapy"]["tumor_survival_mean"]
    mer_str_surv = mer_summary["arms"]["stromal_priming_plus_chemo"]["tumor_survival_mean"]
    mer_extra_red_pct = 100.0 * (mer_chemo_surv - mer_str_surv) / max(mer_chemo_surv, 1e-12)
    mer_infil_gain = float(
        mer_summary["arms"]["stromal_priming_plus_chemo"]["core_tcell_infiltration_mean"]
        - mer_summary["arms"]["chemo_monotherapy"]["core_tcell_infiltration_mean"]
    )
    mer_summary["stromal_vs_chemo_reduction_pct"] = float(mer_extra_red_pct)
    mer_summary["infiltration_gain"] = mer_infil_gain
    mer_summary["statistical_separation"] = mer_stat

    global_audit = {
        "max_R_cons": float(max(vis_summary["conservation_audit"]["max_R_cons"], mer_summary["conservation_audit"]["max_R_cons"])),
        "min_c": float(min(vis_summary["conservation_audit"]["min_c"], mer_summary["conservation_audit"]["min_c"])),
        "max_c": float(max(vis_summary["conservation_audit"]["max_c"], mer_summary["conservation_audit"]["max_c"])),
        "min_pH": float(min(vis_summary["conservation_audit"]["min_pH"], mer_summary["conservation_audit"]["min_pH"])),
        "max_pH": float(max(vis_summary["conservation_audit"]["max_pH"], mer_summary["conservation_audit"]["max_pH"])),
        "nan_count": int(vis_summary["conservation_audit"]["nan_count"] + mer_summary["conservation_audit"]["nan_count"]),
    }

    # Hard acceptance gate assertions
    assert global_audit["max_R_cons"] == 0.0, f"Conservation violation: R_cons={global_audit['max_R_cons']}"
    assert global_audit["min_c"] >= 0.0 and global_audit["max_c"] <= 1.0 + 1e-6, f"Oxygen out of bounds: {global_audit}"
    assert global_audit["min_pH"] >= PH_FLOOR and global_audit["max_pH"] <= 7.5, f"pH out of bounds: {global_audit}"
    assert global_audit["nan_count"] == 0, f"Non-finite values detected: nan_count={global_audit['nan_count']}"

    assert vis_summary["recommended_intervention"] == "alkalization_plus_chemo", (
        f"Visium #1 expected alkalization_plus_chemo, got {vis_summary['recommended_intervention']}"
    )
    assert vis_extra_red_pct >= 20.0, f"Visium extra reduction {vis_extra_red_pct:.2f}% < 20%"
    assert vis_stat["welch_p"] < 0.01, f"Visium Welch p={vis_stat['welch_p']} >= 0.01"

    assert mer_summary["recommended_intervention"] == "stromal_priming_plus_chemo", (
        f"MERFISH #1 expected stromal_priming_plus_chemo, got {mer_summary['recommended_intervention']}"
    )
    assert mer_infil_gain > 0.50, f"MERFISH CD8+ infiltration gain too small: {mer_infil_gain:.4f}"
    assert mer_extra_red_pct >= 25.0, f"MERFISH extra reduction {mer_extra_red_pct:.2f}% < 25%"
    assert mer_stat["welch_p"] < 0.01, f"MERFISH Welch p={mer_stat['welch_p']} >= 0.01"

    results_payload: Dict[str, Any] = _sanitize_obj(
        {
            "all_passed": True,
            "models": {
                "m3_checkpoint": "results/checkpoints/step1_M3_best.pt",
                "m3_params": int(engine.m3_params),
                "film_params": int(engine.film_params),
            },
            "conservation_audit": global_audit,
            "visium_melanoma_slice": vis_summary,
            "merfish_cold_tme": mer_summary,
        }
    )

    json_out = _PKG_DIR / "results_spatial_bridge.json"
    with json_out.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(results_payload, fh, indent=2, allow_nan=False)
        fh.write("\n")

    export_vtk_polydata(_PKG_DIR / "visium_melanoma_slice.vtk", vis_bio, vis_rep)
    export_vtk_polydata(_PKG_DIR / "merfish_cold_tme.vtk", mer_bio, mer_rep)
    _export_combined_html_report(
        _PKG_DIR / "counterfactual_report.html",
        vis_bio,
        vis_rep,
        vis_summary,
        mer_bio,
        mer_rep,
        mer_summary,
        global_audit,
    )
    _plot_showcase_2x2(
        _PKG_DIR / "fig_spatial_omics_bridge.png",
        vis_ds,
        vis_bio,
        vis_summary,
        mer_ds,
        mer_bio,
        mer_summary,
        max_R_cons=global_audit["max_R_cons"],
        dpi=240,
    )
    _write_markdown_report(_PKG_DIR / "SPATIAL_OMICS_BRIDGE_REPORT.md", results_payload)

    print(
        f"[run_spatial_bridge_demo] ALL PASSED | max_R_cons={global_audit['max_R_cons']:.1f} "
        f"| min_pH={global_audit['min_pH']:.3f} | nan_count={global_audit['nan_count']}"
    )
    print(
        f"  Visium  #1={vis_summary['recommended_intervention']} "
        f"extra_red={vis_extra_red_pct:.2f}% welch_p={vis_stat['welch_p']:.3e}"
    )
    print(
        f"  MERFISH #1={mer_summary['recommended_intervention']} "
        f"extra_red={mer_extra_red_pct:.2f}% infil_gain=+{mer_infil_gain:.4f} welch_p={mer_stat['welch_p']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
