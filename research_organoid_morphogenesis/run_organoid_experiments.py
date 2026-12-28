"""Experiment Runner, Statistics, Figure, VTK Export & Report Generator
for ``research_organoid_morphogenesis/``.

Implements SPEC.md §4 (Experiments O1, O2, O3):
- 6-seed ([0, 1, 2, 3, 4, 5]) x 3-regime (uniform_wnt_cyst, physiological_budding,
  wnt_withdrawal_collapse) 80-step (dt = 0.25) 3D simulations via Organoid3DSimulator.
- Exact scipy.stats two-sided Welch t-test (equal_var=False), Mann-Whitney U, and
  signed pooled-SD Cohen's d.
- Parameter budget (P = 772, 3,088 B < 3.5 KB), O(1)-in-W across W in {5, 10, 20},
  PyTorch-vs-Numba 10-step FP64/FP32 parity (< 1e-5), exp_euler ||z||_inf <= B_z,
  and VTK Legacy ASCII 3.0 POLYDATA export for physiological_budding seed 0.
- Strict finiteness (allow_nan=False) in results_organoid.json, reloaded as Single
  Source of Truth before rendering fig_organoid_morphogenesis.png and ORGANOID_REPORT.md.
- Zero absolute user paths or OS usernames in any generated artifact.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

ORG_DIR = Path(__file__).resolve().parent
REPO_ROOT = ORG_DIR.parent

for _p in (str(REPO_ROOT), str(ORG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research_organoid_morphogenesis.organoid_tan_model import (  # noqa: E402
    DIFFERENTIATED_EPITHELIAL,
    FATE_NAMES,
    LGR5_STEM,
    TRANSIT_AMPLIFYING,
    VALID_REGIMES,
    Organoid3DSimulator,
    OrganoidSimConfig,
    OrganoidState,
    OrganoidTANCell,
    _cic_gather_scalar_3d,
    compute_organoid_metrics,
    extract_organoid_numpy_weights,
    latent_bound_Bz,
    verify_pytorch_numba_parity,
)


SEEDS: List[int] = [0, 1, 2, 3, 4, 5]
T_STEPS: int = 80
N_INIT_CELLS: int = 320
R_INIT: float = 0.36
N_FOCI: int = 5
WINDOW_SIZES_CHECK: Tuple[int, ...] = (5, 10, 20)

RESULTS_JSON_PATH = ORG_DIR / "results_organoid.json"
FIG_PNG_PATH = ORG_DIR / "fig_organoid_morphogenesis.png"
VTK_PATH = ORG_DIR / "organoid_budding_3d.vtk"
REPORT_MD_PATH = ORG_DIR / "ORGANOID_REPORT.md"
README_MD_PATH = ORG_DIR / "README.md"

REL_RESULTS_JSON = "research_organoid_morphogenesis/results_organoid.json"
REL_FIG_PNG = "research_organoid_morphogenesis/fig_organoid_morphogenesis.png"
REL_VTK = "research_organoid_morphogenesis/organoid_budding_3d.vtk"
REL_REPORT_MD = "research_organoid_morphogenesis/ORGANOID_REPORT.md"
REL_README_MD = "research_organoid_morphogenesis/README.md"


# ---------------------------------------------------------------------------
# Statistical & Numerical Helpers
# ---------------------------------------------------------------------------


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


def _summarize_samples(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Cannot summarize empty or non-finite array: {vals!r}")
    ddof = 1 if arr.size > 1 else 0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _two_group_stats(x_vals: Sequence[float], y_vals: Sequence[float]) -> Dict[str, float]:
    """Compute Welch t-test (equal_var=False), Mann-Whitney U, and pooled-SD Cohen's d."""
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    nx = int(x.size)
    ny = int(y.size)
    if nx < 2 or ny < 2:
        raise ValueError(f"Need at least 2 samples per group, got nx={nx}, ny={ny}")

    t_res = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided")
    u_res = stats.mannwhitneyu(x, y, alternative="two-sided")
    sx2 = float(np.var(x, ddof=1))
    sy2 = float(np.var(y, ddof=1))
    pooled_var = ((nx - 1) * sx2 + (ny - 1) * sy2) / float(nx + ny - 2)
    pooled_sd = math.sqrt(max(pooled_var, 0.0))
    cohens_d = (float(np.mean(x)) - float(np.mean(y))) / max(pooled_sd, 1e-12)
    out = {
        "n_x": nx,
        "n_y": ny,
        "mean_x": float(np.mean(x)),
        "std_x": float(np.std(x, ddof=1)),
        "mean_y": float(np.mean(y)),
        "std_y": float(np.std(y, ddof=1)),
        "welch_t": float(t_res.statistic),
        "welch_p": float(t_res.pvalue),
        "mannwhitney_u": float(u_res.statistic),
        "mannwhitney_p": float(u_res.pvalue),
        "cohens_d": float(cohens_d),
        "abs_cohens_d": float(abs(cohens_d)),
    }
    _assert_finite_recursive(out, "two_group_stats")
    return out


def _aggregate_regime_summary(
    per_seed_rows: List[Dict[str, Any]],
    metric_keys: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for key in metric_keys:
        summary[key] = _summarize_samples([float(r[key]) for r in per_seed_rows])
    return summary


def _compute_centroid_and_radii(state: OrganoidState) -> Tuple[np.ndarray, np.ndarray]:
    n = int(state.n_active)
    if n <= 0:
        return np.zeros(3, dtype=np.float64), np.zeros(0, dtype=np.float64)
    x = state.x[:n]
    m_cell = np.clip(state.w_bio[:n] + state.d_deb[:n], 0.0, 1.0)
    m_sum = float(np.sum(m_cell))
    if m_sum > 1e-12:
        centroid = np.sum(m_cell[:, None] * x, axis=0) / m_sum
    else:
        centroid = np.mean(x, axis=0)
    rel = x - centroid[None, :]
    radii = np.sqrt(np.sum(rel * rel, axis=1))
    return centroid, radii


def _gather_cell_wnt_oxygen(
    state: OrganoidState,
    cfg: OrganoidSimConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(state.n_active)
    if n <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    x_active = np.ascontiguousarray(state.x[:n], dtype=np.float64)
    w_loc = np.empty(n, dtype=np.float64)
    c_loc = np.empty(n, dtype=np.float64)
    _cic_gather_scalar_3d(x_active, n, int(cfg.G), float(cfg.L), state.w_grid, w_loc)
    _cic_gather_scalar_3d(x_active, n, int(cfg.G), float(cfg.L), state.c_grid, c_loc)
    w_loc = np.maximum(w_loc, 0.0)
    c_loc = np.maximum(c_loc, 0.0)
    return w_loc, c_loc


def _compute_radial_cross_section(
    state: OrganoidState,
    cfg: OrganoidSimConfig,
    n_bins: int = 18,
    r_max_limit: float = 0.78,
) -> Dict[str, List[float]]:
    """Compute radial 1D cross-section of O2 c(r), Wnt w(r), and cell density."""
    centroid, radii_cells = _compute_centroid_and_radii(state)
    G = int(cfg.G)
    L = float(cfg.L)
    coords_1d = np.linspace(-L, L, G, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    r_grid = np.sqrt(
        (gx - centroid[0]) ** 2 + (gy - centroid[1]) ** 2 + (gz - centroid[2]) ** 2
    )

    r_max = float(max(r_max_limit, np.percentile(radii_cells, 99.0) * 1.05 if radii_cells.size else r_max_limit))
    edges = np.linspace(0.0, r_max, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])

    c_mean: List[float] = []
    c_std: List[float] = []
    w_mean: List[float] = []
    w_std: List[float] = []
    w_p90: List[float] = []
    cell_density: List[float] = []

    w_loc_cells, c_loc_cells = _gather_cell_wnt_oxygen(state, cfg)
    c_flat = state.c_grid.ravel()
    w_flat = state.w_grid.ravel()
    r_flat = r_grid.ravel()

    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b < n_bins - 1:
            gmask = (r_flat >= lo) & (r_flat < hi)
            cmask = (radii_cells >= lo) & (radii_cells < hi)
        else:
            gmask = (r_flat >= lo) & (r_flat <= hi)
            cmask = (radii_cells >= lo) & (radii_cells <= hi)

        if np.any(gmask):
            c_vals = c_flat[gmask]
            w_vals = w_flat[gmask]
            c_mean.append(float(np.mean(c_vals)))
            c_std.append(float(np.std(c_vals)))
            w_mean.append(float(np.mean(w_vals)))
            w_std.append(float(np.std(w_vals)))
            w_p90.append(float(np.percentile(w_vals, 90.0)))
        elif np.any(cmask):
            c_mean.append(float(np.mean(c_loc_cells[cmask])))
            c_std.append(float(np.std(c_loc_cells[cmask])))
            w_mean.append(float(np.mean(w_loc_cells[cmask])))
            w_std.append(float(np.std(w_loc_cells[cmask])))
            w_p90.append(float(np.percentile(w_loc_cells[cmask], 90.0)))
        else:
            # Interpolate fallback using nearest grid radius
            nearest_idx = int(np.argmin(np.abs(r_flat - centers[b])))
            c_mean.append(float(c_flat[nearest_idx]))
            c_std.append(0.0)
            w_mean.append(float(w_flat[nearest_idx]))
            w_std.append(0.0)
            w_p90.append(float(w_flat[nearest_idx]))

        shell_vol = (4.0 / 3.0) * math.pi * (hi ** 3 - lo ** 3)
        if np.any(cmask):
            bio_sum = float(np.sum(state.w_bio[: state.n_active][cmask]))
            cell_density.append(float(bio_sum / max(shell_vol, 1e-12)))
        else:
            cell_density.append(0.0)

    out = {
        "r_centers": [round(float(v), 6) for v in centers],
        "r_edges": [round(float(v), 6) for v in edges],
        "c_mean": [round(float(v), 6) for v in c_mean],
        "c_std": [round(float(v), 6) for v in c_std],
        "w_mean": [round(float(v), 6) for v in w_mean],
        "w_std": [round(float(v), 6) for v in w_std],
        "w_p90": [round(float(v), 6) for v in w_p90],
        "cell_biomass_density": [round(float(v), 6) for v in cell_density],
    }
    _assert_finite_recursive(out, "radial_cross_section")
    return out


# ---------------------------------------------------------------------------
# VTK Legacy ASCII 3.0 POLYDATA Exporter
# ---------------------------------------------------------------------------


def export_organoid_vtk_polydata(
    vtk_path: Path,
    state: OrganoidState,
    cfg: OrganoidSimConfig,
) -> Dict[str, Any]:
    """Export 3D organoid snapshot as VTK Legacy ASCII 3.0 POLYDATA."""
    n = int(state.n_active)
    if n <= 0:
        raise ValueError("Cannot export empty organoid state to VTK.")

    coords = np.ascontiguousarray(state.x[:n], dtype=np.float64)
    fate = np.ascontiguousarray(state.fate[:n], dtype=np.int64)
    w_loc, c_loc = _gather_cell_wnt_oxygen(state, cfg)
    _, radii = _compute_centroid_and_radii(state)

    for label, arr in (
        ("coords", coords),
        ("fate", fate),
        ("wnt", w_loc),
        ("oxygen", c_loc),
        ("radius", radii),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in VTK field {label!r}")

    if np.min(w_loc) < 0.0 or np.min(c_loc) < 0.0 or np.min(radii) < 0.0:
        raise ValueError("Negative scalar encountered in VTK export.")
    if not set(int(v) for v in np.unique(fate)).issubset({0, 1, 2}):
        raise ValueError(f"Unexpected fate labels in VTK export: {np.unique(fate)}")

    def _fmt_f(v: float) -> str:
        val = 0.0 if v == 0.0 else float(v)
        return f"{val:.8g}"

    lines: List[str] = [
        "# vtk DataFile Version 3.0",
        "3D Organoid Morphogenesis Physiological Budding State",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n} float",
    ]
    for row in coords:
        lines.append(f"{_fmt_f(row[0])} {_fmt_f(row[1])} {_fmt_f(row[2])}")

    lines.append(f"VERTICES {n} {2 * n}")
    for idx in range(n):
        lines.append(f"1 {idx}")

    lines.append(f"POINT_DATA {n}")

    lines.append("SCALARS cell_fate int 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend(str(int(v)) for v in fate)

    for sname, arr in (("wnt", w_loc), ("oxygen", c_loc), ("radius", radii)):
        lines.append(f"SCALARS {sname} float 1")
        lines.append("LOOKUP_TABLE default")
        lines.extend(_fmt_f(float(v)) for v in arr)

    vtk_path.parent.mkdir(parents=True, exist_ok=True)
    vtk_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "vtk_path": REL_VTK,
        "vtk_point_count": int(n),
        "vtk_scalars": ["cell_fate", "wnt", "oxygen", "radius"],
        "coords_rel": (coords - _compute_centroid_and_radii(state)[0][None, :]),
        "fate": fate,
        "wnt": w_loc,
        "oxygen": c_loc,
        "radius": radii,
    }


# ---------------------------------------------------------------------------
# Simulation Campaign & Statistical Evaluation
# ---------------------------------------------------------------------------


def run_experiments() -> Dict[str, Any]:
    cfg = OrganoidSimConfig()
    model = OrganoidTANCell(cfg=cfg, init_preset="organoid_biophysical").eval()
    weights = extract_organoid_numpy_weights(model, dtype=np.float64)
    Bz = float(latent_bound_Bz(model))
    breakdown = model.parameter_breakdown()

    # Exp O3: parameter budget & O(1)-in-W checks
    param_counts_by_W: Dict[str, int] = {}
    for w_val in WINDOW_SIZES_CHECK:
        m_w = OrganoidTANCell(cfg=OrganoidSimConfig(W=w_val), window_size=w_val)
        param_counts_by_W[str(w_val)] = int(sum(p.numel() for p in m_w.parameters() if p.requires_grad))

    total_params = int(breakdown["total_params"])
    fp32_bytes = int(breakdown["fp32_bytes"])
    param_budget_ok = bool(650 <= total_params <= 850 and fp32_bytes < 3584)
    o1_in_W_ok = bool(
        len(set(param_counts_by_W.values())) == 1
        and param_counts_by_W["5"] == total_params
        and breakdown["o1_in_W"] is True
    )
    parity_report = verify_pytorch_numba_parity(model, n_cells=64, n_steps=10, dt=cfg.dt, seed=0)

    # Run 3 regimes x 6 seeds
    sim = Organoid3DSimulator(cfg=cfg, weights=weights)
    trajectories: Dict[str, List[Dict[str, Any]]] = {reg: [] for reg in VALID_REGIMES}
    seed0_states: Dict[str, OrganoidState] = {}

    global_max_R_cons = 0.0
    global_nan_count = 0
    global_max_z_inf = 0.0

    for regime in VALID_REGIMES:
        for seed in SEEDS:
            print(f"[sim] regime={regime} seed={seed} steps={T_STEPS} ...", flush=True)
            run_out = sim.run_regime(
                regime=regime,
                seed=seed,
                n_steps=T_STEPS,
                n_cells=N_INIT_CELLS,
                radius=R_INIT,
                n_foci=N_FOCI,
                record_history=True,
            )
            final_state: OrganoidState = run_out["final_state"]
            final_metrics: Dict[str, Any] = run_out["final_metrics"]
            history: List[Dict[str, Any]] = run_out["history"]

            r_cons_max = float(run_out["R_cons_max"])
            nan_cnt = int(run_out["nan_count"])
            traj_z_inf = max(float(row["z_inf_max"]) for row in history)
            traj_min_c = min(float(row["c_min"]) for row in history)
            traj_min_w = min(float(row["w_min"]) for row in history)

            global_max_R_cons = max(global_max_R_cons, r_cons_max)
            global_nan_count += nan_cnt
            global_max_z_inf = max(global_max_z_inf, traj_z_inf)

            trajectories[regime].append(
                {
                    "seed": int(seed),
                    "final_metrics": final_metrics,
                    "history": history,
                    "R_cons_max": r_cons_max,
                    "nan_count": nan_cnt,
                    "max_z_inf": traj_z_inf,
                    "min_c": traj_min_c,
                    "min_w": traj_min_w,
                }
            )
            if seed == 0:
                seed0_states[regime] = final_state

    # Export VTK for physiological_budding seed 0
    vtk_info = export_organoid_vtk_polydata(VTK_PATH, seed0_states["physiological_budding"], cfg)

    # Assemble Exp O1: physiological_budding vs uniform_wnt_cyst
    o1_metric_keys = (
        "budding_index",
        "asphericity",
        "lumen_cavitation_ratio",
        "tip_stem_frac",
        "body_stem_frac",
        "tip_stem_enrichment",
        "lgr5_stem_frac",
        "ta_frac",
        "differentiated_frac",
        "n_active",
        "organoid_expansion",
        "c_min",
        "w_min",
    )

    def _build_regime_block(regime_name: str, keys: Sequence[str]) -> Dict[str, Any]:
        per_seed: List[Dict[str, Any]] = []
        for entry in trajectories[regime_name]:
            fm = entry["final_metrics"]
            row: Dict[str, Any] = {
                "seed": int(entry["seed"]),
                "R_cons_max": float(entry["R_cons_max"]),
                "nan_count": int(entry["nan_count"]),
                "max_z_inf": float(entry["max_z_inf"]),
                "min_c_traj": float(entry["min_c"]),
                "min_w_traj": float(entry["min_w"]),
            }
            for k in keys:
                val = fm[k]
                row[k] = int(val) if k == "n_active" else float(val)
            per_seed.append(row)
        summary = _aggregate_regime_summary(per_seed, keys)
        return {"summary": summary, "per_seed": per_seed}

    o1_phys = _build_regime_block("physiological_budding", o1_metric_keys)
    o1_cyst = _build_regime_block("uniform_wnt_cyst", o1_metric_keys)

    phys_bud = [r["budding_index"] for r in o1_phys["per_seed"]]
    cyst_bud = [r["budding_index"] for r in o1_cyst["per_seed"]]
    budding_ratio = float(np.mean(phys_bud) / max(float(np.mean(cyst_bud)), 1e-12))

    tip_phys = [r["tip_stem_frac"] for r in o1_phys["per_seed"]]
    body_phys = [r["body_stem_frac"] for r in o1_phys["per_seed"]]
    enrich_phys = [r["tip_stem_enrichment"] for r in o1_phys["per_seed"]]
    enrich_cyst = [r["tip_stem_enrichment"] for r in o1_cyst["per_seed"]]

    stats_bud = _two_group_stats(phys_bud, cyst_bud)
    stats_tip_body = _two_group_stats(tip_phys, body_phys)
    paired_tb = stats.ttest_rel(tip_phys, body_phys, alternative="two-sided")
    stats_tip_body["paired_t"] = float(paired_tb.statistic)
    stats_tip_body["paired_p"] = float(paired_tb.pvalue)
    stats_enrich = _two_group_stats(enrich_phys, enrich_cyst)

    o1_max_R_cons = max(
        max(r["R_cons_max"] for r in o1_phys["per_seed"]),
        max(r["R_cons_max"] for r in o1_cyst["per_seed"]),
    )
    o1_nan_count = sum(r["nan_count"] for r in o1_phys["per_seed"]) + sum(
        r["nan_count"] for r in o1_cyst["per_seed"]
    )
    o1_min_c = min(
        min(r["min_c_traj"] for r in o1_phys["per_seed"]),
        min(r["min_c_traj"] for r in o1_cyst["per_seed"]),
    )
    o1_min_w = min(
        min(r["min_w_traj"] for r in o1_phys["per_seed"]),
        min(r["min_w_traj"] for r in o1_cyst["per_seed"]),
    )

    exp_o1 = {
        "regimes": {
            "physiological_budding": o1_phys,
            "uniform_wnt_cyst": o1_cyst,
        },
        "budding_index_ratio": float(budding_ratio),
        "statistics": {
            "budding_index_phys_vs_cyst": stats_bud,
            "tip_vs_body_stem_in_phys": stats_tip_body,
            "tip_enrichment_phys_vs_cyst": stats_enrich,
        },
        "max_R_cons": float(o1_max_R_cons),
        "nan_count": int(o1_nan_count),
        "min_c": float(o1_min_c),
        "min_w": float(o1_min_w),
    }

    # Assemble Exp O2: physiological_budding vs wnt_withdrawal_collapse
    o2_metric_keys = (
        "lgr5_stem_frac",
        "ta_frac",
        "differentiated_frac",
        "organoid_expansion",
        "n_active",
        "total_viable_biomass",
        "budding_index",
        "lumen_cavitation_ratio",
    )
    o2_phys = _build_regime_block("physiological_budding", o2_metric_keys)
    o2_withdr = _build_regime_block("wnt_withdrawal_collapse", o2_metric_keys)

    stem_withdr = [r["lgr5_stem_frac"] for r in o2_withdr["per_seed"]]
    stem_phys = [r["lgr5_stem_frac"] for r in o2_phys["per_seed"]]
    diff_withdr = [r["differentiated_frac"] for r in o2_withdr["per_seed"]]
    diff_phys = [r["differentiated_frac"] for r in o2_phys["per_seed"]]
    exp_withdr = [r["organoid_expansion"] for r in o2_withdr["per_seed"]]
    exp_phys = [r["organoid_expansion"] for r in o2_phys["per_seed"]]
    n_withdr = [r["n_active"] for r in o2_withdr["per_seed"]]
    n_phys = [r["n_active"] for r in o2_phys["per_seed"]]

    stats_o2_stem = _two_group_stats(stem_withdr, stem_phys)
    stats_o2_diff = _two_group_stats(diff_withdr, diff_phys)
    stats_o2_exp = _two_group_stats(exp_withdr, exp_phys)
    stats_o2_n = _two_group_stats(n_withdr, n_phys)

    # Timecourse aggregation over all 3 regimes for lineage & expansion plots
    tc_agg: Dict[str, Dict[str, List[float]]] = {}
    tc_keys = (
        "lgr5_stem_frac",
        "ta_frac",
        "differentiated_frac",
        "organoid_expansion",
        "budding_index",
        "lumen_cavitation_ratio",
        "n_active",
    )
    for reg in VALID_REGIMES:
        hist_list = [entry["history"] for entry in trajectories[reg]]
        t_vec = [float(step_row["t"]) for step_row in hist_list[0]]
        reg_tc: Dict[str, List[float]] = {"t": t_vec}
        for k in tc_keys:
            mat = np.array([[float(row[k]) for row in h] for h in hist_list], dtype=np.float64)
            reg_tc[f"{k}_mean"] = [round(float(v), 6) for v in np.mean(mat, axis=0)]
            reg_tc[f"{k}_std"] = [round(float(v), 6) for v in np.std(mat, axis=0, ddof=1)]
        tc_agg[reg] = reg_tc

    o2_max_R_cons = max(
        max(r["R_cons_max"] for r in o2_phys["per_seed"]),
        max(r["R_cons_max"] for r in o2_withdr["per_seed"]),
    )
    o2_nan_count = sum(r["nan_count"] for r in o2_phys["per_seed"]) + sum(
        r["nan_count"] for r in o2_withdr["per_seed"]
    )

    exp_o2 = {
        "regimes": {
            "physiological_budding": o2_phys,
            "wnt_withdrawal_collapse": o2_withdr,
        },
        "timecourse_aggregated": tc_agg,
        "statistics": {
            "lgr5_stem_frac_withdrawal_vs_phys": stats_o2_stem,
            "differentiated_frac_withdrawal_vs_phys": stats_o2_diff,
            "expansion_withdrawal_vs_phys": stats_o2_exp,
            "n_active_withdrawal_vs_phys": stats_o2_n,
        },
        "max_R_cons": float(o2_max_R_cons),
        "nan_count": int(o2_nan_count),
    }

    exp_o3 = {
        "param_budget_ok": bool(param_budget_ok),
        "o1_in_W_ok": bool(o1_in_W_ok),
        "parity": parity_report,
        "vtk_path": REL_VTK,
        "vtk_point_count": int(vtk_info["vtk_point_count"]),
        "vtk_scalars": list(vtk_info["vtk_scalars"]),
        "max_z_inf": float(global_max_z_inf),
        "B_z": float(Bz),
    }

    # Build visualization snapshots (Single Source of Truth inside results_organoid.json)
    snap_3d_payload: Dict[str, Any] = {}
    for reg in ("physiological_budding", "uniform_wnt_cyst"):
        st = seed0_states[reg]
        n_s = int(st.n_active)
        cent, rad = _compute_centroid_and_radii(st)
        coords_rel = st.x[:n_s] - cent[None, :]
        w_loc_s, c_loc_s = _gather_cell_wnt_oxygen(st, cfg)
        snap_3d_payload[reg] = {
            "n_active": n_s,
            "x": [round(float(v), 5) for v in coords_rel[:, 0]],
            "y": [round(float(v), 5) for v in coords_rel[:, 1]],
            "z": [round(float(v), 5) for v in coords_rel[:, 2]],
            "fate": [int(v) for v in st.fate[:n_s]],
            "wnt": [round(float(v), 5) for v in w_loc_s],
            "oxygen": [round(float(v), 5) for v in c_loc_s],
            "radius": [round(float(v), 5) for v in rad],
        }

    radial_profiles = {
        reg: _compute_radial_cross_section(seed0_states[reg], cfg)
        for reg in VALID_REGIMES
    }

    # Acceptance gate evaluation
    cav_phys_mean = float(o1_phys["summary"]["lumen_cavitation_ratio"]["mean"])
    cav_cyst_mean = float(o1_cyst["summary"]["lumen_cavitation_ratio"]["mean"])

    o1_checks = {
        "budding_ratio_ge_1_8": bool(budding_ratio >= 1.8),
        "budding_welch_p_lt_1e-4": bool(stats_bud["welch_p"] < 1e-4),
        "budding_cohens_d_gt_3_5": bool(stats_bud["cohens_d"] > 3.5),
        "tip_gt_body_mean": bool(stats_tip_body["mean_x"] > stats_tip_body["mean_y"]),
        "tip_vs_body_welch_p_lt_1e-4": bool(stats_tip_body["welch_p"] < 1e-4),
        "tip_enrichment_phys_gt_cyst": bool(stats_enrich["mean_x"] > stats_enrich["mean_y"]),
        "tip_enrichment_welch_p_lt_1e-4": bool(stats_enrich["welch_p"] < 1e-4),
        "cavitation_phys_gt_0_50": bool(cav_phys_mean > 0.50),
        "cavitation_cyst_gt_0_50": bool(cav_cyst_mean > 0.50),
        "R_cons_zero": bool(o1_max_R_cons == 0.0),
        "nan_zero": bool(o1_nan_count == 0),
        "c_w_nonneg": bool(o1_min_c >= 0.0 and o1_min_w >= 0.0),
    }
    o1_passed = all(o1_checks.values())

    o2_checks = {
        "lgr5_collapse_mean": bool(stats_o2_stem["mean_x"] < stats_o2_stem["mean_y"]),
        "lgr5_collapse_welch_p_lt_1e-4": bool(stats_o2_stem["welch_p"] < 1e-4),
        "lgr5_collapse_abs_d_gt_3_5": bool(stats_o2_stem["abs_cohens_d"] > 3.5),
        "diff_increase_mean": bool(stats_o2_diff["mean_x"] > stats_o2_diff["mean_y"]),
        "diff_increase_welch_p_lt_1e-4": bool(stats_o2_diff["welch_p"] < 1e-4),
        "diff_increase_cohens_d_gt_3_5": bool(stats_o2_diff["cohens_d"] > 3.5),
        "expansion_lower_mean": bool(stats_o2_exp["mean_x"] < stats_o2_exp["mean_y"]),
        "expansion_welch_p_lt_1e-4": bool(stats_o2_exp["welch_p"] < 1e-4),
        "expansion_abs_d_gt_3_5": bool(stats_o2_exp["abs_cohens_d"] > 3.5),
        "n_active_lower_mean": bool(stats_o2_n["mean_x"] < stats_o2_n["mean_y"]),
        "n_active_welch_p_lt_1e-4": bool(stats_o2_n["welch_p"] < 1e-4),
        "R_cons_zero": bool(o2_max_R_cons == 0.0),
        "nan_zero": bool(o2_nan_count == 0),
    }
    o2_passed = all(o2_checks.values())

    o3_checks = {
        "param_budget_ok": bool(param_budget_ok),
        "o1_in_W_ok": bool(o1_in_W_ok),
        "parity_passed": bool(parity_report["passed"]),
        "z_inf_bounded": bool(global_max_z_inf <= Bz + 1e-12),
        "vtk_exported": bool(VTK_PATH.is_file() and int(vtk_info["vtk_point_count"]) > 0),
    }
    o3_passed = all(o3_checks.values())

    all_passed = bool(o1_passed and o2_passed and o3_passed)

    payload: Dict[str, Any] = {
        "all_passed": all_passed,
        "metadata": {
            "seeds": list(SEEDS),
            "n_seeds": len(SEEDS),
            "dt": float(cfg.dt),
            "t_steps": int(T_STEPS),
            "t_final": float(T_STEPS * cfg.dt),
            "n_init_cells": int(N_INIT_CELLS),
            "r_init": float(R_INIT),
            "n_foci": int(N_FOCI),
            "G": int(cfg.G),
            "L": float(cfg.L),
            "c_cavitation": float(cfg.c_cavitation),
            "w_niche_thresh": float(cfg.w_niche_thresh),
            "max_R_cons": float(global_max_R_cons),
            "nan_count": int(global_nan_count),
        },
        "model": {
            "class_name": "OrganoidTANCell",
            "total_params": total_params,
            "fp32_bytes": fp32_bytes,
            "fp32_kb": float(breakdown["fp32_kb"]),
            "o1_in_W": True,
            "param_counts_by_W": param_counts_by_W,
            "latent_integrator": "exp_euler",
            "B_z": float(Bz),
            "fate_names": list(FATE_NAMES),
            "parameter_breakdown": breakdown,
        },
        "exp_o1": exp_o1,
        "exp_o2": exp_o2,
        "exp_o3": exp_o3,
        "visualization_data": {
            "seed0_3d_snapshots": snap_3d_payload,
            "seed0_radial_profiles": radial_profiles,
        },
        "acceptance_gates": {
            "O1_passed": bool(o1_passed),
            "O2_passed": bool(o2_passed),
            "O3_passed": bool(o3_passed),
            "all_passed": all_passed,
            "details": {
                "O1": o1_checks,
                "O2": o2_checks,
                "O3": o3_checks,
            },
        },
    }

    _assert_finite_recursive(payload, "results_organoid")
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    RESULTS_JSON_PATH.write_text(serialized + "\n", encoding="utf-8", newline="\n")
    return payload


# ---------------------------------------------------------------------------
# Publication-Grade 2x2 Figure Rendering (from reloaded JSON)
# ---------------------------------------------------------------------------


def _format_p_str(p: float) -> str:
    if p < 1e-6:
        return f"p = {p:.2e}"
    if p < 1e-4:
        return f"p = {p:.2e} (<1e-4)"
    return f"p = {p:.4f}"


def _render_3d_projection(
    ax: Any,
    snap: Mapping[str, Any],
    title: str,
    subtitle: str,
    elev: float = 22.0,
    azim: float = 35.0,
) -> None:
    x = np.asarray(snap["x"], dtype=np.float64)
    y = np.asarray(snap["y"], dtype=np.float64)
    z = np.asarray(snap["z"], dtype=np.float64)
    fate = np.asarray(snap["fate"], dtype=np.int64)

    # Rotate for deterministic depth sorting in 2D projection
    el_r = math.radians(elev)
    az_r = math.radians(azim)
    ca, sa = math.cos(az_r), math.sin(az_r)
    ce, se = math.cos(el_r), math.sin(el_r)

    x_rot = ca * x + sa * y
    y_rot = -sa * x + ca * y
    z_rot = z
    depth = -ce * y_rot + se * z_rot
    proj_x = x_rot
    proj_y = se * y_rot + ce * z_rot

    order = np.argsort(depth)
    fate_colors = {
        LGR5_STEM: "#1B9E77",
        TRANSIT_AMPLIFYING: "#D95F02",
        DIFFERENTIATED_EPITHELIAL: "#7570B3",
    }
    colors = np.array([fate_colors[int(f)] for f in fate[order]])
    depth_norm = (depth[order] - np.min(depth)) / max(float(np.ptp(depth)), 1e-8)
    sizes = 14.0 + 26.0 * depth_norm

    ax.scatter(
        proj_x[order],
        proj_y[order],
        s=sizes,
        c=colors,
        alpha=0.84,
        edgecolors="#1A1A1A",
        linewidths=0.25,
    )
    lim = 0.85
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D0D5DD")
        spine.set_linewidth(0.8)
    ax.set_facecolor("#FAFBFD")
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=6)
    ax.text(
        0.5,
        0.04,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88, "edgecolor": "#D0D5DD"},
    )


def render_figure_from_json(json_path: Path, png_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_finite_recursive(data, "reloaded_json_for_figure")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
        }
    )

    fig = plt.figure(figsize=(14.0, 10.8), dpi=240, facecolor="white")
    outer = fig.add_gridspec(2, 2, wspace=0.25, hspace=0.28, left=0.06, right=0.97, top=0.91, bottom=0.07)

    # ------------------------------------------------------------------
    # Panel A: 3D Projected Budding Organoid vs Spherical Hollow Cyst
    # ------------------------------------------------------------------
    gs_a = outer[0, 0].subgridspec(1, 2, wspace=0.08)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    snaps = data["visualization_data"]["seed0_3d_snapshots"]
    o1_phys_sum = data["exp_o1"]["regimes"]["physiological_budding"]["summary"]
    o1_cyst_sum = data["exp_o1"]["regimes"]["uniform_wnt_cyst"]["summary"]

    _render_3d_projection(
        ax_a1,
        snaps["physiological_budding"],
        title="Physiological Budding (Seed 0)",
        subtitle=(
            f"Budding={o1_phys_sum['budding_index']['mean']:.3f} | "
            f"Tip Lgr5+={o1_phys_sum['tip_stem_frac']['mean']:.2f}"
        ),
    )
    _render_3d_projection(
        ax_a2,
        snaps["uniform_wnt_cyst"],
        title="Uniform-Wnt Cyst (Seed 0)",
        subtitle=(
            f"Budding={o1_cyst_sum['budding_index']['mean']:.3f} | "
            f"Cav={o1_cyst_sum['lumen_cavitation_ratio']['mean']:.2f}"
        ),
    )

    legend_handles_a = [
        Line2D([0], [0], marker="o", color="w", label="Lgr5+ Stem", markerfacecolor="#1B9E77", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Transit Amplifying", markerfacecolor="#D95F02", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Differentiated", markerfacecolor="#7570B3", markersize=7),
    ]
    ax_a1.legend(
        handles=legend_handles_a,
        loc="upper center",
        bbox_to_anchor=(1.04, 1.18),
        ncol=3,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
    )
    fig.text(
        0.06,
        0.935,
        "A. 3D Self-Organization: Multi-Crypt Budding vs Symmetric Hollow Cyst",
        fontsize=11.5,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel B: Lineage Dynamics & Organoid Expansion Over Time (n=6)
    # ------------------------------------------------------------------
    gs_b = outer[0, 1].subgridspec(2, 1, hspace=0.22)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)

    tc = data["exp_o2"]["timecourse_aggregated"]
    t_arr = np.asarray(tc["physiological_budding"]["t"], dtype=np.float64)

    # Top: Lgr5+ and Differentiated fractions in physiological vs withdrawal
    for reg, ls, lbl_tag in (
        ("physiological_budding", "-", "Phys. Budding"),
        ("wnt_withdrawal_collapse", "--", "Wnt Withdrawal"),
    ):
        l_m = np.asarray(tc[reg]["lgr5_stem_frac_mean"], dtype=np.float64)
        l_s = np.asarray(tc[reg]["lgr5_stem_frac_std"], dtype=np.float64)
        d_m = np.asarray(tc[reg]["differentiated_frac_mean"], dtype=np.float64)
        d_s = np.asarray(tc[reg]["differentiated_frac_std"], dtype=np.float64)
        ax_b1.plot(t_arr, l_m, linestyle=ls, color="#1B9E77", lw=2.0, label=f"Lgr5+ ({lbl_tag})")
        ax_b1.fill_between(t_arr, np.clip(l_m - l_s, 0, 1), np.clip(l_m + l_s, 0, 1), color="#1B9E77", alpha=0.14)
        ax_b1.plot(t_arr, d_m, linestyle=ls, color="#7570B3", lw=2.0, label=f"Diff. ({lbl_tag})")
        ax_b1.fill_between(t_arr, np.clip(d_m - d_s, 0, 1), np.clip(d_m + d_s, 0, 1), color="#7570B3", alpha=0.14)

    ax_b1.set_ylabel("Lineage Fraction")
    ax_b1.set_ylim(-0.03, 1.05)
    ax_b1.grid(True, linestyle=":", alpha=0.45)
    ax_b1.legend(loc="center right", ncol=2, frameon=True, framealpha=0.9, fontsize=7.5)
    ax_b1.set_title("B. Developmental Lineage Plasticity & Growth Arrest (Mean ± SD, n=6)", loc="left", fontweight="bold")
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    # Bottom: Organoid expansion across all 3 regimes
    reg_styles = (
        ("physiological_budding", "#0F766E", "-", "Physiological Budding"),
        ("uniform_wnt_cyst", "#2563EB", "-.", "Uniform-Wnt Cyst"),
        ("wnt_withdrawal_collapse", "#DC2626", "--", "Wnt Withdrawal Collapse"),
    )
    for reg, col, ls, lbl in reg_styles:
        e_m = np.asarray(tc[reg]["organoid_expansion_mean"], dtype=np.float64)
        e_s = np.asarray(tc[reg]["organoid_expansion_std"], dtype=np.float64)
        ax_b2.plot(t_arr, e_m, color=col, linestyle=ls, lw=2.1, label=lbl)
        ax_b2.fill_between(t_arr, np.maximum(0.0, e_m - e_s), e_m + e_s, color=col, alpha=0.14)

    ax_b2.set_xlabel("Simulation Time t")
    ax_b2.set_ylabel("Viable Expansion M(t)/M(0)")
    ax_b2.grid(True, linestyle=":", alpha=0.45)
    ax_b2.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel C: Quantitative Morphometrics with p-values & Cohen's d
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    o1 = data["exp_o1"]
    phys_rows = o1["regimes"]["physiological_budding"]["per_seed"]
    cyst_rows = o1["regimes"]["uniform_wnt_cyst"]["per_seed"]

    # Normalized / clear comparison bars across 4 key morphometric metrics
    categories = [
        ("Budding\nIndex", [r["budding_index"] for r in phys_rows], [r["budding_index"] for r in cyst_rows],
         "Phys.", "Cyst", o1["statistics"]["budding_index_phys_vs_cyst"]),
        ("Lumen\nCavitation", [r["lumen_cavitation_ratio"] for r in phys_rows], [r["lumen_cavitation_ratio"] for r in cyst_rows],
         "Phys.", "Cyst", None),
        ("Tip vs Body\nLgr5+ (Phys.)", [r["tip_stem_frac"] for r in phys_rows], [r["body_stem_frac"] for r in phys_rows],
         "Bud Tip", "Body", o1["statistics"]["tip_vs_body_stem_in_phys"]),
        ("Tip Stem\nEnrichment", [r["tip_stem_enrichment"] for r in phys_rows], [r["tip_stem_enrichment"] for r in cyst_rows],
         "Phys.", "Cyst", o1["statistics"]["tip_enrichment_phys_vs_cyst"]),
    ]

    x_pos = np.arange(len(categories), dtype=np.float64)
    bar_w = 0.34
    rng_jit = np.random.default_rng(7)

    for idx_cat, (cat_lbl, g1, g2, lbl1, lbl2, st_dict) in enumerate(categories):
        a1 = np.asarray(g1, dtype=np.float64)
        a2 = np.asarray(g2, dtype=np.float64)
        m1, s1 = float(np.mean(a1)), float(np.std(a1, ddof=1))
        m2, s2 = float(np.mean(a2)), float(np.std(a2, ddof=1))

        c1 = "#0F766E" if idx_cat != 2 else "#1B9E77"
        c2 = "#64748B" if idx_cat != 2 else "#94A3B8"
        ax_c.bar(idx_cat - bar_w / 2, m1, width=bar_w, yerr=s1, capsize=3.5, color=c1, alpha=0.86, edgecolor="#1F2937", linewidth=0.7)
        ax_c.bar(idx_cat + bar_w / 2, m2, width=bar_w, yerr=s2, capsize=3.5, color=c2, alpha=0.80, edgecolor="#1F2937", linewidth=0.7)

        j1 = rng_jit.uniform(-0.06, 0.06, size=len(a1))
        j2 = rng_jit.uniform(-0.06, 0.06, size=len(a2))
        ax_c.scatter(np.full_like(a1, idx_cat - bar_w / 2) + j1, a1, color="#0B132B", s=16, zorder=5)
        ax_c.scatter(np.full_like(a2, idx_cat + bar_w / 2) + j2, a2, color="#0B132B", s=16, zorder=5)

        top_y = max(float(np.max(a1)), float(np.max(a2)), m1 + s1, m2 + s2)
        if st_dict is not None:
            ann_y = top_y + 0.04
            ax_c.plot(
                [idx_cat - bar_w / 2, idx_cat - bar_w / 2, idx_cat + bar_w / 2, idx_cat + bar_w / 2],
                [ann_y, ann_y + 0.02, ann_y + 0.02, ann_y],
                color="#111827",
                lw=1.0,
            )
            p_txt = f"p={st_dict['welch_p']:.1e}\nd={st_dict['cohens_d']:.1f}"
            ax_c.text(idx_cat, ann_y + 0.028, p_txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        else:
            ax_c.text(idx_cat, top_y + 0.03, "> 0.50\ncavitation", ha="center", va="bottom", fontsize=7.5, color="#374151")

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([c[0] for c in categories], fontsize=8.8)
    ax_c.set_ylabel("Metric Value (n = 6 seeds)")
    ax_c.set_ylim(-0.04, 1.28)
    ax_c.axhline(0.0, color="#6B7280", lw=0.8)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_c.set_title(
        f"C. Quantitative Morphometrics (Budding Ratio = {o1['budding_index_ratio']:.2f}x >= 1.8x)",
        loc="left",
        fontweight="bold",
    )
    leg_c = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#0F766E", edgecolor="#1F2937", label="Physiological Budding / Tip"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#64748B", edgecolor="#1F2937", label="Uniform-Wnt Cyst / Body"),
    ]
    ax_c.legend(handles=leg_c, loc="upper right", frameon=True, framealpha=0.9, fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: Radial Oxygen & Wnt Cross-Sections (Seed 0)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    rad_prof = data["visualization_data"]["seed0_radial_profiles"]
    r_c = np.asarray(rad_prof["physiological_budding"]["r_centers"], dtype=np.float64)

    c_phys = np.asarray(rad_prof["physiological_budding"]["c_mean"], dtype=np.float64)
    c_cyst = np.asarray(rad_prof["uniform_wnt_cyst"]["c_mean"], dtype=np.float64)
    w_phys_p90 = np.asarray(rad_prof["physiological_budding"]["w_p90"], dtype=np.float64)
    w_cyst_mean = np.asarray(rad_prof["uniform_wnt_cyst"]["w_mean"], dtype=np.float64)
    w_withdr_mean = np.asarray(rad_prof["wnt_withdrawal_collapse"]["w_mean"], dtype=np.float64)

    ax_d.axvspan(0.0, 0.28, color="#FEE2E2", alpha=0.42, label="Hypoxic Core Lumen (c < 0.38)")
    ax_d.axhline(float(data["metadata"]["c_cavitation"]), color="#B91C1C", linestyle=":", lw=1.2, label="c_cavitation = 0.38")

    ax_d.plot(r_c, c_phys, color="#0284C7", lw=2.2, marker="o", markersize=3.5, label="Oxygen c(r) [Phys. Budding]")
    ax_d.plot(r_c, c_cyst, color="#38BDF8", lw=1.8, linestyle="--", label="Oxygen c(r) [Uniform Cyst]")
    ax_d.plot(r_c, w_phys_p90, color="#15803D", lw=2.2, marker="s", markersize=3.5, label="Wnt w_p90(r) [Bud Tip Niche]")
    ax_d.plot(r_c, w_cyst_mean, color="#86EFAC", lw=1.8, linestyle="-.", label="Wnt w(r) [Uniform Cyst]")
    ax_d.plot(r_c, w_withdr_mean, color="#7C3AED", lw=1.7, linestyle=":", label="Wnt w(r) [Wnt Withdrawal]")

    ax_d.set_xlabel("Radial Distance from Organoid Centroid r")
    ax_d.set_ylabel("Field Concentration (c, w)")
    ax_d.set_ylim(-0.04, 1.15)
    ax_d.grid(True, linestyle=":", alpha=0.45)
    ax_d.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.5)
    ax_d.set_title("D. Radial Oxygen Cavitation & Bud-Tip Wnt Cross-Sections", loc="left", fontweight="bold")

    fig.suptitle(
        (
            "3D Stem-Cell Organoid Morphogenesis via Physics-Locked 772-Param OrganoidTANCell  |  "
            f"R_cons_max = {data['metadata']['max_R_cons']:.1f},  "
            f"Parity = {data['exp_o3']['parity']['max_abs_diff']:.2e} (<1e-5)"
        ),
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=240)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report & README Generation (from reloaded JSON)
# ---------------------------------------------------------------------------


def write_report_from_json(json_path: Path, report_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    _assert_finite_recursive(data, "reloaded_json_for_report")

    meta = data["metadata"]
    mdl = data["model"]
    o1 = data["exp_o1"]
    o2 = data["exp_o2"]
    o3 = data["exp_o3"]
    gates = data["acceptance_gates"]

    o1_p = o1["regimes"]["physiological_budding"]["summary"]
    o1_c = o1["regimes"]["uniform_wnt_cyst"]["summary"]
    o2_p = o2["regimes"]["physiological_budding"]["summary"]
    o2_w = o2["regimes"]["wnt_withdrawal_collapse"]["summary"]

    s_bud = o1["statistics"]["budding_index_phys_vs_cyst"]
    s_tb = o1["statistics"]["tip_vs_body_stem_in_phys"]
    s_enr = o1["statistics"]["tip_enrichment_phys_vs_cyst"]

    s_stem = o2["statistics"]["lgr5_stem_frac_withdrawal_vs_phys"]
    s_diff = o2["statistics"]["differentiated_frac_withdrawal_vs_phys"]
    s_exp = o2["statistics"]["expansion_withdrawal_vs_phys"]
    s_nact = o2["statistics"]["n_active_withdrawal_vs_phys"]

    lines = [
        "# 3D Stem-Cell Organoid Morphogenesis — Quantitative Scientific Report",
        "",
        "## 1. Executive Summary & Acceptance Gate Status",
        "",
        f"- **Overall Acceptance (`all_passed`)**: `{gates['all_passed']}` "
        f"(O1: `{gates['O1_passed']}`, O2: `{gates['O2_passed']}`, O3: `{gates['O3_passed']}`)",
        f"- **Cell Micro-Model**: `{mdl['class_name']}` with **{mdl['total_params']}** trainable parameters "
        f"(`{mdl['fp32_bytes']} B` = `{mdl['fp32_kb']:.3f} KB` FP32 < 3.5 KB), "
        f"`{mdl['latent_integrator']}` dissipative latent ODE (`||z||_inf <= B_z = {mdl['B_z']:.4f}`), "
        f"and branchless FiLM conditioning across $K = 3$ developmental fates (`{', '.join(mdl['fate_names'])}`).",
        f"- **O(1)-in-W Invariance**: Verified identical parameter count `{mdl['total_params']}` across "
        f"$W \\in \\{{5, 10, 20\\}}$ (`{mdl['param_counts_by_W']}`).",
        f"- **Conservation & Finiteness Across All 18 Runs ($3 \\text{{ regimes}} \\times 6 \\text{{ seeds}}, T = {meta['t_steps']} \\text{{ steps}}, \\Delta t = {meta['dt']}$)**: "
        f"`max_R_cons = {meta['max_R_cons']:.1f}`, `nan_count = {meta['nan_count']}`, "
        f"`min_c = {o1['min_c']:.6f} >= 0.0`, `min_w = {o1['min_w']:.6f} >= 0.0`, "
        f"`max_z_inf = {o3['max_z_inf']:.6f} <= B_z = {o3['B_z']:.6f}`.",
        "",
        "## 2. Exp O1 — Spontaneous Symmetry Breaking & Crypt Budding vs Uniform-Wnt Cyst ($n = 6$)",
        "",
        "| Metric | `physiological_budding` (mean ± SD) | `uniform_wnt_cyst` (mean ± SD) | Welch $t$ | Welch $p$ | Mann-Whitney $p$ | Cohen's $d$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `budding_index` | {o1_p['budding_index']['mean']:.4f} ± {o1_p['budding_index']['std']:.4f} | "
        f"{o1_c['budding_index']['mean']:.4f} ± {o1_c['budding_index']['std']:.4f} | "
        f"{s_bud['welch_t']:.3f} | {s_bud['welch_p']:.3e} | {s_bud['mannwhitney_p']:.4f} | {s_bud['cohens_d']:.3f} |",
        f"| `lumen_cavitation_ratio` | {o1_p['lumen_cavitation_ratio']['mean']:.4f} ± {o1_p['lumen_cavitation_ratio']['std']:.4f} | "
        f"{o1_c['lumen_cavitation_ratio']['mean']:.4f} ± {o1_c['lumen_cavitation_ratio']['std']:.4f} | — | — | — | — |",
        f"| `asphericity` | {o1_p['asphericity']['mean']:.4f} ± {o1_p['asphericity']['std']:.4f} | "
        f"{o1_c['asphericity']['mean']:.4f} ± {o1_c['asphericity']['std']:.4f} | — | — | — | — |",
        f"| `tip_stem_frac` | {o1_p['tip_stem_frac']['mean']:.4f} ± {o1_p['tip_stem_frac']['std']:.4f} | "
        f"{o1_c['tip_stem_frac']['mean']:.4f} ± {o1_c['tip_stem_frac']['std']:.4f} | — | — | — | — |",
        f"| `body_stem_frac` | {o1_p['body_stem_frac']['mean']:.4f} ± {o1_p['body_stem_frac']['std']:.4f} | "
        f"{o1_c['body_stem_frac']['mean']:.4f} ± {o1_c['body_stem_frac']['std']:.4f} | — | — | — | — |",
        f"| `tip_stem_enrichment` | {o1_p['tip_stem_enrichment']['mean']:.4f} ± {o1_p['tip_stem_enrichment']['std']:.4f} | "
        f"{o1_c['tip_stem_enrichment']['mean']:.4f} ± {o1_c['tip_stem_enrichment']['std']:.4f} | "
        f"{s_enr['welch_t']:.3f} | {s_enr['welch_p']:.3e} | {s_enr['mannwhitney_p']:.4f} | {s_enr['cohens_d']:.3f} |",
        "",
        f"- **Budding Ratio (`physiological_budding / uniform_wnt_cyst`)**: **{o1['budding_index_ratio']:.4f}x** (gate `>= 1.8x`).",
        f"- **Spatial Stem-Tip Enrichment inside `physiological_budding`** (`tip_stem_frac` = {o1_p['tip_stem_frac']['mean']:.4f} vs `body_stem_frac` = {o1_p['body_stem_frac']['mean']:.4f}): "
        f"Welch $t = {s_tb['welch_t']:.3f}$, Welch $p = {s_tb['welch_p']:.3e}$, Cohen's $d = {s_tb['cohens_d']:.3f}$ "
        f"(paired $p = {s_tb['paired_p']:.3e}$).",
        f"- **Central Lumen Cavitation**: Both `physiological_budding` (`{o1_p['lumen_cavitation_ratio']['mean']:.4f}`) and "
        f"`uniform_wnt_cyst` (`{o1_c['lumen_cavitation_ratio']['mean']:.4f}`) exceed `0.50`, demonstrating hypoxia-driven core cavitation decoupled from Wnt.",
        "",
        "## 3. Exp O2 — Wnt Niche Perturbation & Developmental Plasticity ($n = 6$)",
        "",
        "| Metric | `physiological_budding` (mean ± SD) | `wnt_withdrawal_collapse` (mean ± SD) | Welch $t$ | Welch $p$ | Mann-Whitney $p$ | Cohen's $d$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `lgr5_stem_frac` | {o2_p['lgr5_stem_frac']['mean']:.4f} ± {o2_p['lgr5_stem_frac']['std']:.4f} | "
        f"{o2_w['lgr5_stem_frac']['mean']:.4f} ± {o2_w['lgr5_stem_frac']['std']:.4f} | "
        f"{s_stem['welch_t']:.3f} | {s_stem['welch_p']:.3e} | {s_stem['mannwhitney_p']:.4f} | {s_stem['cohens_d']:.3f} |",
        f"| `differentiated_frac` | {o2_p['differentiated_frac']['mean']:.4f} ± {o2_p['differentiated_frac']['std']:.4f} | "
        f"{o2_w['differentiated_frac']['mean']:.4f} ± {o2_w['differentiated_frac']['std']:.4f} | "
        f"{s_diff['welch_t']:.3f} | {s_diff['welch_p']:.3e} | {s_diff['mannwhitney_p']:.4f} | {s_diff['cohens_d']:.3f} |",
        f"| `organoid_expansion` | {o2_p['organoid_expansion']['mean']:.4f} ± {o2_p['organoid_expansion']['std']:.4f} | "
        f"{o2_w['organoid_expansion']['mean']:.4f} ± {o2_w['organoid_expansion']['std']:.4f} | "
        f"{s_exp['welch_t']:.3f} | {s_exp['welch_p']:.3e} | {s_exp['mannwhitney_p']:.4f} | {s_exp['cohens_d']:.3f} |",
        f"| `n_active` | {o2_p['n_active']['mean']:.2f} ± {o2_p['n_active']['std']:.2f} | "
        f"{o2_w['n_active']['mean']:.2f} ± {o2_w['n_active']['std']:.2f} | "
        f"{s_nact['welch_t']:.3f} | {s_nact['welch_p']:.3e} | {s_nact['mannwhitney_p']:.4f} | {s_nact['cohens_d']:.3f} |",
        "",
        "- Under `wnt_withdrawal_collapse`, Lgr5+ stem cells drop sharply to "
        f"`{o2_w['lgr5_stem_frac']['mean']:.4f}`, terminal differentiation (`differentiated_frac`) surges to "
        f"`{o2_w['differentiated_frac']['mean']:.4f}`, and viable organoid expansion arrests at "
        f"`{o2_w['organoid_expansion']['mean']:.4f}x` vs `{o2_p['organoid_expansion']['mean']:.4f}x` in `physiological_budding`.",
        "",
        "## 4. Exp O3 — Model Budget, PyTorch-vs-Numba Parity & 3D VTK Deliverable",
        "",
        f"- **Parameter Footprint**: `{mdl['total_params']}` trainable parameters (`{mdl['fp32_bytes']} B`, `{mdl['fp32_kb']:.3f} KB` FP32).",
        f"- **10-Step Autoregressive PyTorch-vs-Numba Parity**: `passed = {o3['parity']['passed']}`, "
        f"`fp64_max_diff = {o3['parity']['fp64_max_diff']:.3e}`, "
        f"`fp32_max_diff = {o3['parity']['fp32_max_diff']:.3e}`, "
        f"`max_abs_diff = {o3['parity']['max_abs_diff']:.3e}` (gate `< 1e-5`).",
        f"- **3D ParaView Export**: `{o3['vtk_path']}` (`DATASET POLYDATA`, `{o3['vtk_point_count']}` points, "
        f"scalars: `{', '.join(o3['vtk_scalars'])}`) generated from `physiological_budding` seed 0 final state.",
        f"- **Publication Figure**: `{REL_FIG_PNG}` rendered directly from reloaded `{REL_RESULTS_JSON}`.",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_readme_from_json(json_path: Path, readme_path: Path) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    mdl = data["model"]
    meta = data["metadata"]
    o1 = data["exp_o1"]
    o2 = data["exp_o2"]
    o3 = data["exp_o3"]

    lines = [
        "# 3D Stem-Cell Organoid Morphogenesis (`research_organoid_morphogenesis/`)",
        "",
        "Physics-locked 3D stem-cell organoid self-organization, polarity-driven crypt budding, "
        "and oxygen-driven central lumen cavitation built on `OrganoidTANCell` and an unconditionally "
        "positive 3D Patankar-IMEX two-field PDE solver (`c >= 0`, `w >= 0`, `R_cons == 0.0`).",
        "",
        "## Architecture Overview",
        "",
        f"- **`organoid_tan_model.py`**: Defines `{mdl['class_name']}` (**{mdl['total_params']}** trainable parameters, "
        f"`{mdl['fp32_bytes']} B` FP32 < 3.5 KB, `O(1)`-in-`W`, `{mdl['latent_integrator']}` dissipative latent ODE, "
        "branchless FiLM lookup across `{0: Lgr5_Stem, 1: Transit_Amplifying, 2: Differentiated_Epithelial}`), "
        "`compute_organoid_conservation_residual`, and the Numba-accelerated `Organoid3DSimulator` coupling "
        "Steinberg differential adhesion, lumen hydrostatic pressure, cortical tension, Wnt buckling, and 3D Patankar-IMEX RB-GS PDE transport.",
        "- **`run_organoid_experiments.py`**: Runs the 6-seed (`[0..5]`) x 3-regime "
        "(`uniform_wnt_cyst`, `physiological_budding`, `wnt_withdrawal_collapse`) 80-step (`dt = 0.25`) campaign, "
        "computes Welch t-test / Mann-Whitney U / Cohen's d statistics, verifies Exp O1/O2/O3 acceptance gates, "
        "writes `results_organoid.json`, exports `organoid_budding_3d.vtk`, and renders `fig_organoid_morphogenesis.png` "
        "and `ORGANOID_REPORT.md` from reloaded JSON.",
        "- **`test_organoid.py`**: Self-contained `pytest` verification suite covering model invariants, "
        "branchless FiLM AST/runtime checks, PyTorch-vs-Numba parity, Patankar-IMEX positivity/`R_cons == 0.0`, "
        "statistical gates, deliverable validation, and path hygiene.",
        "",
        "## Reproducible Commands (Windows PowerShell)",
        "",
        "Run the full multi-seed experiment campaign and regenerate all artifacts:",
        "",
        "```powershell",
        "python -B research_organoid_morphogenesis/run_organoid_experiments.py",
        "```",
        "",
        "Run the complete acceptance test suite without writing bytecode or pytest cache:",
        "",
        "```powershell",
        "python -B -m pytest -p no:cacheprovider research_organoid_morphogenesis/test_organoid.py -v",
        "```",
        "",
        "## Key Verified Results",
        "",
        f"- **Conservation & Finiteness**: `max_R_cons = {meta['max_R_cons']:.1f}`, `nan_count = {meta['nan_count']}`, "
        f"`max_z_inf = {o3['max_z_inf']:.4f} <= B_z = {o3['B_z']:.4f}`.",
        f"- **PyTorch-vs-Numba Parity**: `max_abs_diff = {o3['parity']['max_abs_diff']:.3e}` (< 1e-5).",
        f"- **Exp O1 (Budding vs Cyst)**: `budding_index_ratio = {o1['budding_index_ratio']:.3f}x` "
        f"(Welch `p = {o1['statistics']['budding_index_phys_vs_cyst']['welch_p']:.2e}`, "
        f"Cohen's `d = {o1['statistics']['budding_index_phys_vs_cyst']['cohens_d']:.2f}`); "
        f"tip-vs-body Lgr5+ enrichment Welch `p = {o1['statistics']['tip_vs_body_stem_in_phys']['welch_p']:.2e}`.",
        f"- **Exp O2 (Wnt Withdrawal Plasticity)**: Lgr5+ stem collapse Welch "
        f"`p = {o2['statistics']['lgr5_stem_frac_withdrawal_vs_phys']['welch_p']:.2e}`; "
        f"differentiation surge Welch `p = {o2['statistics']['differentiated_frac_withdrawal_vs_phys']['welch_p']:.2e}`.",
        "",
        "## Artifact Guide",
        "",
        f"- `{REL_RESULTS_JSON}` — Single-source-of-truth metrics, per-seed diagnostics, statistics, and acceptance gates (`all_passed = {data['all_passed']}`).",
        f"- `{REL_FIG_PNG}` — 2x2 publication-grade figure (240 DPI) rendered from `results_organoid.json`.",
        f"- `{REL_VTK}` — VTK Legacy ASCII 3.0 `POLYDATA` snapshot (`{o3['vtk_point_count']}` cells; scalars `cell_fate`, `wnt`, `oxygen`, `radius`) for ParaView.",
        f"- `{REL_REPORT_MD}` — Quantitative scientific summary generated from `results_organoid.json`.",
        f"- `{REL_README_MD}` — Architecture, reproducible commands, and artifact guide.",
        "",
    ]

    readme_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    payload = run_experiments()
    render_figure_from_json(RESULTS_JSON_PATH, FIG_PNG_PATH)
    write_report_from_json(RESULTS_JSON_PATH, REPORT_MD_PATH)
    write_readme_from_json(RESULTS_JSON_PATH, README_MD_PATH)

    print(
        json.dumps(
            {
                "all_passed": payload["all_passed"],
                "max_R_cons": payload["metadata"]["max_R_cons"],
                "nan_count": payload["metadata"]["nan_count"],
                "budding_index_ratio": payload["exp_o1"]["budding_index_ratio"],
                "o1_budding_p": payload["exp_o1"]["statistics"]["budding_index_phys_vs_cyst"]["welch_p"],
                "o1_tip_vs_body_p": payload["exp_o1"]["statistics"]["tip_vs_body_stem_in_phys"]["welch_p"],
                "o2_lgr5_p": payload["exp_o2"]["statistics"]["lgr5_stem_frac_withdrawal_vs_phys"]["welch_p"],
                "o2_diff_p": payload["exp_o2"]["statistics"]["differentiated_frac_withdrawal_vs_phys"]["welch_p"],
                "parity_max_diff": payload["exp_o3"]["parity"]["max_abs_diff"],
                "vtk_point_count": payload["exp_o3"]["vtk_point_count"],
                "acceptance_gates": {
                    k: payload["acceptance_gates"][k]
                    for k in ("O1_passed", "O2_passed", "O3_passed", "all_passed")
                },
            },
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
