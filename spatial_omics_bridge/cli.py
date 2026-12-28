"""Command-line interface for `spatial_omics_bridge`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
    TUMOR,
    BiophysicalState,
    map_spatial_to_biophysical,
)
from spatial_omics_bridge.counterfactual_predictor import (  # noqa: E402
    ARM_DISPLAY_NAMES,
    ARM_NAMES,
    CounterfactualResult,
    SpatialCounterfactualEngine,
    export_html_report,
    export_vtk_polydata,
)
from spatial_omics_bridge.schema_io import (  # noqa: E402
    SpatialTissueDataset,
    _sanitize_obj,
    load_spatial_dataset,
    sanitize_text,
)

_ARM_COLORS: Dict[str, str] = {
    "untreated_control": "#64748b",
    "chemo_monotherapy": "#f59e0b",
    "alkalization_plus_chemo": "#10b981",
    "stromal_priming_plus_chemo": "#0284c7",
}

_ARM_SHORT_LABELS: Dict[str, str] = {
    "untreated_control": "Untreated",
    "chemo_monotherapy": "Chemo",
    "alkalization_plus_chemo": "Alkalization\n+ Chemo",
    "stromal_priming_plus_chemo": "Stromal Priming\n+ Chemo",
}


def _plot_single_slice_2x2(
    out_png: Path,
    dataset: SpatialTissueDataset,
    bio_state: BiophysicalState,
    result: CounterfactualResult,
    dpi: int = 220,
) -> Path:
    """Render a publication-grade 2x2 summary figure for any analyzed spatial slice."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.8), dpi=max(200, int(dpi)))
    fig.patch.set_facecolor("#ffffff")

    coords = bio_state.coords_norm
    hyp = bio_state.module_scores["hypoxia_score"]
    prol = bio_state.module_scores["prolif_score"]
    imm = bio_state.module_scores["immune_score"]
    stro = bio_state.module_scores["stroma_score"]
    ct = bio_state.cell_type_id

    # Panel (0, 0): Spatial Gene Signatures (Hypoxia vs Proliferation)
    ax00 = axes[0, 0]
    diff_hp = hyp - prol
    sc00 = ax00.scatter(
        coords[:, 0],
        coords[:, 1],
        c=diff_hp,
        cmap="coolwarm",
        vmin=-0.65,
        vmax=0.65,
        s=22 if bio_state.n_obs < 800 else 10,
        alpha=0.88,
        edgecolors="none",
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    ax00.plot(
        bio_state.R_core * np.cos(theta),
        bio_state.R_core * np.sin(theta),
        linestyle="--",
        color="#0f172a",
        linewidth=1.1,
        label=f"R_core={bio_state.R_core:.2f}",
    )
    cbar00 = fig.colorbar(sc00, ax=ax00, fraction=0.046, pad=0.03)
    cbar00.set_label("Hypoxia - Prolif Score", fontsize=8.5)
    ax00.set_title(
        f"A. Transcriptomic State ({sanitize_text(bio_state.platform).upper()}: {sanitize_text(bio_state.sample_id)})",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax00.set_xlabel("Normalized x (L=1.0)", fontsize=9)
    ax00.set_ylabel("Normalized y (L=1.0)", fontsize=9)
    ax00.set_xlim(-1.02, 1.02)
    ax00.set_ylim(-1.02, 1.02)
    ax00.set_aspect("equal", adjustable="box")
    ax00.legend(loc="upper right", fontsize=8, frameon=True)

    # Panel (0, 1): Inferred TAN Biophysical Fields c_0(x) and pH_0(x)
    ax01 = axes[0, 1]
    extent = [-1.0, 1.0, -1.0, 1.0]
    im01 = ax01.imshow(
        bio_state.c_0_grid.T,
        origin="lower",
        extent=extent,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    G = bio_state.grid_size
    ax_1d = np.linspace(-1.0, 1.0, G)
    X_g, Y_g = np.meshgrid(ax_1d, ax_1d, indexing="ij")
    ph_min = float(np.min(bio_state.pH_0_grid))
    ph_max = float(np.max(bio_state.pH_0_grid))
    ph_span = ph_max - ph_min
    if ph_span > 0.05:
        low = ph_min + 0.15 * ph_span
        high = ph_max - 0.15 * ph_span
        if high > low + 1e-4:
            levels = np.unique(np.linspace(low, high, 5))
            if levels.size > 0:
                cs = ax01.contour(
                    X_g,
                    Y_g,
                    bio_state.pH_0_grid,
                    levels=levels,
                    colors="#ffffff",
                    linewidths=0.9,
                    alpha=0.85,
                )
                if len(cs.levels) > 0:
                    ax01.clabel(cs, inline=True, fontsize=7.5, fmt="pH %.2f")
    cbar01 = fig.colorbar(im01, ax=ax01, fraction=0.046, pad=0.03)
    cbar01.set_label("Initial Oxygen c_0(x)", fontsize=8.5)
    ax01.set_title(
        f"B. Inferred TAN Fields (pH_0 [{bio_state.pH_0_cell.min():.2f}, {bio_state.pH_0_cell.max():.2f}])",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax01.set_xlabel("Normalized x", fontsize=9)
    ax01.set_ylabel("Normalized y", fontsize=9)

    # Panel (1, 0): Mapped TME Cell Types & Stromal/Immune Context
    ax10 = axes[1, 0]
    type_specs = (
        (TUMOR, "Tumor", "#ef4444", "o", 18),
        (CAF, "CAF Stroma", "#94a3b8", "s", 22),
        (CD8_TCELL, "CD8+ T-cell", "#06b6d4", "^", 28),
        (MACROPHAGE, "Macrophage", "#8b5cf6", "D", 24),
    )
    for t_id, t_lbl, col, marker, sz in type_specs:
        mask = ct == t_id
        if np.any(mask):
            ax10.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=col,
                marker=marker,
                s=sz if bio_state.n_obs < 800 else max(8, sz // 2),
                alpha=0.85,
                label=f"{t_lbl} (n={int(np.sum(mask))})",
                edgecolors="none",
            )
    ax10.plot(
        bio_state.R_core * np.cos(theta),
        bio_state.R_core * np.sin(theta),
        linestyle="--",
        color="#0f172a",
        linewidth=1.0,
    )
    ax10.set_title(
        f"C. TME Compartments (CAF={result.calibrated_params.caf_frac * 100:.1f}%, Imm={float(np.mean(imm)):.2f}, Str={float(np.mean(stro)):.2f})",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax10.set_xlabel("Normalized x", fontsize=9)
    ax10.set_ylabel("Normalized y", fontsize=9)
    ax10.set_xlim(-1.02, 1.02)
    ax10.set_ylim(-1.02, 1.02)
    ax10.set_aspect("equal", adjustable="box")
    ax10.legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel (1, 1): 4-Arm Counterfactual Tumor Survival Trajectories
    ax11 = axes[1, 1]
    for arm_name in ARM_NAMES:
        arm = result.arms[arm_name]
        t_vals = [pt["t"] for pt in arm.trajectory]
        s_vals = [pt["tumor_survival"] for pt in arm.trajectory]
        lw = 2.4 if arm_name == result.recommended_intervention else 1.8
        ax11.plot(
            t_vals,
            s_vals,
            color=_ARM_COLORS.get(arm_name, "#334155"),
            linewidth=lw,
            label=f"{ARM_DISPLAY_NAMES.get(arm_name, arm_name)} ({arm.tumor_survival:.3f})",
        )
    ax11.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    rec_disp = ARM_DISPLAY_NAMES.get(result.recommended_intervention, result.recommended_intervention)
    ax11.text(
        0.03,
        0.05,
        f"Recommended: {rec_disp}\nR_cons = {result.max_R_cons:.1f} | min pH = {result.min_pH:.2f} | NaNs = {result.nan_count}",
        transform=ax11.transAxes,
        fontsize=8.2,
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdf4", "edgecolor": "#10b981", "alpha": 0.92},
    )
    ax11.set_title(
        "D. 4-Arm Counterfactual Tumor Survival Rollout",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax11.set_xlabel("Simulation Time t", fontsize=9)
    ax11.set_ylabel("Normalized Tumor Survival (W / W_0)", fontsize=9)
    ax11.grid(True, linestyle="--", alpha=0.35)
    ax11.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle(
        f"TAN Spatial Omics Bridge — {sanitize_text(dataset.sample_id)} ({dataset.n_obs} obs, M3 {result.m3_params}p + FiLM {result.film_params}p)",
        fontsize=12.0,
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


def _build_analyze_summary_payload(
    dataset: SpatialTissueDataset,
    bio_state: BiophysicalState,
    result: CounterfactualResult,
) -> Dict[str, Any]:
    """Assemble sanitized counterfactual_summary.json payload without any OS paths."""
    res_dict = result.to_dict()
    chemo_surv = result.arms["chemo_monotherapy"].tumor_survival
    best_name = result.recommended_intervention
    best_surv = result.arms[best_name].tumor_survival
    extra_vs_chemo = (
        100.0 * (chemo_surv - best_surv) / max(chemo_surv, 1e-12)
        if chemo_surv > 1e-12
        else 0.0
    )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sanitize_text(dataset.sample_id),
        "platform": sanitize_text(dataset.platform),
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
        "models": res_dict["models"],
        "calibrated_params": res_dict["calibrated_params"],
        "arms": res_dict["arms"],
        "ranked_interventions": res_dict["ranked_interventions"],
        "recommended_intervention": res_dict["recommended_intervention"],
        "recommended_vs_chemo_reduction_pct": float(extra_vs_chemo),
        "spatial_correlations": res_dict["spatial_correlations"],
        "conservation_audit": res_dict["conservation_audit"],
        "artifacts": {
            "summary_json": "counterfactual_summary.json",
            "vtk_polydata": "spatial_bridge_state.vtk",
            "html_report": "counterfactual_report.html",
            "figure_png": "fig_spatial_analysis.png",
        },
    }
    return _sanitize_obj(payload)


def run_analyze(
    *,
    input_dir: str,
    platform: str,
    out_dir: str,
    steps: int = 40,
    dt: float = 0.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Execute end-to-end biopsy-to-counterfactual analysis on a single spatial directory."""
    in_path = Path(input_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset = load_spatial_dataset(in_path, platform=platform)  # type: ignore[arg-type]
    bio_state = map_spatial_to_biophysical(dataset)
    engine = SpatialCounterfactualEngine(dt=float(dt))
    result = engine.run_counterfactuals(
        bio_state,
        n_steps=int(steps),
        dt=float(dt),
        seed=int(seed),
    )

    summary_payload = _build_analyze_summary_payload(dataset, bio_state, result)
    summary_file = out_path / "counterfactual_summary.json"
    with summary_file.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary_payload, fh, indent=2, allow_nan=False)
        fh.write("\n")

    export_vtk_polydata(out_path / "spatial_bridge_state.vtk", bio_state, result)
    export_html_report(out_path / "counterfactual_report.html", bio_state, result)
    _plot_single_slice_2x2(
        out_path / "fig_spatial_analysis.png",
        dataset,
        bio_state,
        result,
        dpi=220,
    )
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spatial_omics_bridge",
        description="TAN Spatial Omics Bridge: 10x Visium / MERFISH counterfactual perturbation engine.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_p = subparsers.add_parser(
        "analyze",
        help="Analyze a 10x Visium or MERFISH spatial transcriptomics directory.",
    )
    analyze_p.add_argument(
        "--input",
        required=True,
        help="Input directory containing Visium, MERFISH, or JSON/NPZ bundle files.",
    )
    analyze_p.add_argument(
        "--platform",
        choices=("visium", "merfish", "auto"),
        default="auto",
        help="Spatial transcriptomics platform (default: auto).",
    )
    analyze_p.add_argument(
        "--out",
        required=True,
        help="Output directory for JSON, VTK, HTML, and PNG deliverables.",
    )
    analyze_p.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Number of counterfactual rollout steps (default: 40).",
    )
    analyze_p.add_argument(
        "--dt",
        type=float,
        default=0.25,
        help="Time step size dt (default: 0.25).",
    )
    analyze_p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic perturbation seed (default: 0).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        summary = run_analyze(
            input_dir=args.input,
            platform=args.platform,
            out_dir=args.out,
            steps=args.steps,
            dt=args.dt,
            seed=args.seed,
        )
        audit = summary["conservation_audit"]
        rec = summary["recommended_intervention"]
        rec_arm = summary["arms"][rec]
        print(
            f"[spatial_omics_bridge] sample={summary['sample_id']} "
            f"platform={summary['platform']} n_obs={summary['biophysical_mapping']['n_obs']} "
            f"recommended={rec} survival={rec_arm['tumor_survival']:.4f} "
            f"reduction={rec_arm['tumor_reduction_pct']:+.2f}% "
            f"R_cons={audit['max_R_cons']:.1f} min_pH={audit['min_pH']:.2f} "
            f"nan_count={audit['nan_count']}"
        )
        print(
            "  artifacts: counterfactual_summary.json, spatial_bridge_state.vtk, "
            "counterfactual_report.html, fig_spatial_analysis.png"
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
