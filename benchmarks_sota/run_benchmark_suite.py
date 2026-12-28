"""CLI runner, composite scoring, 3-objective Pareto frontier, Markdown & 4-panel figure generator."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Guard Windows OpenMP dual-runtime clash before importing numba/torch/matplotlib
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tan_tissue.config import SimConfig  # noqa: E402

from benchmarks_sota import (  # noqa: E402
    MODEL_ORDER,
    BenchmarkModelAdapter,
    get_registered_models,
    load_extra_models,
    load_model_adapter,
)
from benchmarks_sota.tasks import TASK_KEYS, run_all_tasks  # noqa: E402


SCHEMA_VERSION = "1.0.0"
BENCHMARK_SUITE_ID = "tan-tissue-micro/benchmarks_sota"
PARETO_OBJECTIVES: List[str] = [
    "trainable_params (min)",
    "B1_ood_nrmse (min)",
    "R_cons_overall_max (min)",
]

ABS_USER_PATH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:[/\\]Users[/\\]"),
    re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9_.-]+"),
    re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9_.-]+"),
)

_BUILTIN_PALETTE: Dict[str, Tuple[str, str]] = {
    "M3TANCell": ("#0F766E", "*"),       # Deep teal star
    "M0MarkovMLP": ("#2563EB", "o"),     # Royal blue circle
    "M2NoMetricTAN": ("#D97706", "s"),   # Amber square
    "M1OverparamMLP": ("#DC2626", "X"),  # Crimson X
    "HandTunedABM": ("#6D28D9", "D"),    # Violet diamond
    "ParticleNCA": ("#DB2777", "^"),     # Magenta triangle
}
_EXTRA_MARKERS: Tuple[str, ...] = ("P", "v", "<", ">", "h", "8", "p")


# ==============================================================================
# Sanitation & Hygiene Gates (Zero NaN/Inf, Zero Absolute User Paths)
# ==============================================================================


def _sanitize_source_label(label: str) -> str:
    """Normalize any local repository path to POSIX relative form without user directories."""
    raw = str(label or "").strip()
    if not raw:
        return "unknown"
    # Check if raw is an existing path inside REPO_ROOT
    if any(p.search(raw) for p in ABS_USER_PATH_PATTERNS):
        try:
            cand = Path(raw).resolve()
            return cand.relative_to(_REPO_ROOT.resolve()).as_posix()
        except Exception:
            return Path(raw).name or "external"
    return raw.replace("\\", "/")


def assert_all_finite(obj: Any, path: str = "$") -> None:
    """Recursively verify that every numeric value in `obj` is finite (0 NaN/Inf)."""
    if obj is None or isinstance(obj, (bool, str)):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value {obj!r} detected at {path}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{idx}]")
        return
    raise TypeError(f"Unsupported JSON payload type {type(obj)!r} at {path}")


def assert_no_abs_user_paths(text: str, label: str) -> None:
    """Raise ValueError if `text` leaks any absolute user path or personal home directory."""
    for pat in ABS_USER_PATH_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise ValueError(
                f"Sanitation gate failed: forbidden absolute user path {m.group(0)!r} found in {label}"
            )

    home_expanded = os.path.expanduser("~")
    if home_expanded and home_expanded != "~":
        for variant in {home_expanded, home_expanded.replace("\\", "/"), home_expanded.replace("/", "\\")}:
            if len(variant) >= 4 and variant in text:
                raise ValueError(
                    f"Sanitation gate failed: expanded home path leaked in {label}"
                )

    home_name = Path.home().name.strip()
    if len(home_name) >= 2 and home_name.lower() not in {"user", "runner", "root", "app", "default"}:
        if home_name in text:
            raise ValueError(
                f"Sanitation gate failed: personal home identifier found in {label}"
            )


def _to_json_native(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and nested mappings into clean JSON-native Python types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float {f!r} cannot be serialized to LEADERBOARD.json")
        return f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_to_json_native(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_native(v) for v in obj]
    raise TypeError(f"Cannot convert object of type {type(obj)!r} to JSON-native value")


# ==============================================================================
# Composite Scoring, Conservation Certification & 3-Objective Pareto Frontier
# ==============================================================================


def compute_task_scores(
    trainable_params: int,
    b1: Mapping[str, Any],
    b2: Mapping[str, Any],
    b3: Mapping[str, Any],
    b4: Mapping[str, Any],
    b5: Mapping[str, Any],
) -> Dict[str, float]:
    """Compute exact normalized B1-B5 sub-scores in [0.0, 1.0] per SPEC.md §6.2."""
    p_cnt = max(int(trainable_params), 1)
    ood_nrmse = float(b1["ood_nrmse_mean"])
    hit_rate = float(b2["intermediate_shell_hit_rate"])
    zoning_err = float(b2["zoning_order_error"])
    fill_frac = float(b3["angular_gap_fill_fraction"])
    burst_ratio = float(b3["edge_proliferation_burst_ratio"])
    b3_r_cons = float(b3["R_cons_max"])
    nonfinite_collapse = bool(b4["nonfinite_collapse"])
    viol_rate = float(b4["conservation_violation_rate"])
    b4_r_cons = float(b4["R_cons_max"])
    max_c_over_cext = float(b4["max_c_over_cext"])
    cpu_cps = float(b5["cpu_cells_per_sec"])

    s_b1 = 1.0 / (1.0 + max(0.0, ood_nrmse))
    s_b2 = 0.5 * min(max(hit_rate, 0.0), 1.0) + 0.5 * (1.0 / (1.0 + max(0.0, zoning_err)))
    s_b3 = (
        0.5 * min(max(fill_frac, 0.0), 1.0)
        + 0.5 * min(1.0, max(0.0, burst_ratio) / 1.5)
    ) * math.exp(-10.0 * max(0.0, b3_r_cons))
    s_b4 = (
        (0.0 if nonfinite_collapse else 1.0)
        * max(0.0, min(1.0, 1.0 - viol_rate))
        * (1.0 / (1.0 + max(0.0, b4_r_cons)))
        * (1.0 / (1.0 + max(0.0, max_c_over_cext - 1.0)))
    )
    s_b5 = (
        0.5 * (1.0 / (1.0 + math.log10(float(p_cnt)) / 5.0))
        + 0.5 * min(1.0, max(0.0, cpu_cps) / 350000.0)
    )

    scores = {
        "S_B1": float(s_b1),
        "S_B2": float(s_b2),
        "S_B3": float(s_b3),
        "S_B4": float(s_b4),
        "S_B5": float(s_b5),
    }
    assert_all_finite(scores, path="task_scores")
    return scores


def compute_pareto_and_ranking(
    models_entries: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Compute task scores, composite scores, conservation certification, Pareto frontier & deterministic rank."""
    per_model_summary: Dict[str, Dict[str, Any]] = {}
    pts: Dict[str, Tuple[int, float, float]] = {}

    for model_id, entry in models_entries.items():
        meta = entry["metadata"]
        b1 = entry["B1_ood_forecast"]
        b2 = entry["B2_zoning_bandpass"]
        b3 = entry["B3_wedge_closure"]
        b4 = entry["B4_adversarial_audit"]
        b5 = entry["B5_silicon_throughput"]

        p_cnt = int(meta["trainable_params"])
        r_overall = max(
            float(b1["R_cons_max"]),
            float(b2["R_cons_max"]),
            float(b3["R_cons_max"]),
            float(b4["R_cons_max"]),
        )
        cross_nan = int(b5["cross_step_nan_count"])
        nonfin_col = bool(b4["nonfinite_collapse"])
        certified = bool((r_overall <= 1e-6) and (cross_nan == 0) and (not nonfin_col))

        task_scores = compute_task_scores(p_cnt, b1, b2, b3, b4, b5)
        composite = 100.0 * sum(task_scores.values()) / 5.0

        pts[model_id] = (p_cnt, float(b1["ood_nrmse_mean"]), float(r_overall))
        per_model_summary[model_id] = {
            "composite_score": float(composite),
            "rank": 0,
            "pareto_optimal": False,
            "conservation_certified": certified,
            "R_cons_overall_max": float(r_overall),
            "task_scores": task_scores,
        }

    # 3-objective minimization Pareto frontier: (P, B1.ood_nrmse_mean, R_cons_overall_max)
    pareto_set = set()
    for mid, (pi, ei, ri) in pts.items():
        dominated = False
        for oid, (pj, ej, rj) in pts.items():
            if oid == mid:
                continue
            if (pj <= pi and ej <= ei and rj <= ri) and (pj < pi or ej < ei or rj < ri):
                dominated = True
                break
        if not dominated:
            pareto_set.add(mid)
            per_model_summary[mid]["pareto_optimal"] = True

    # Deterministic tie-break ranking: (-composite_score, R_cons_overall_max, trainable_params, model_id)
    sorted_ids = sorted(
        models_entries.keys(),
        key=lambda mid: (
            -float(per_model_summary[mid]["composite_score"]),
            float(per_model_summary[mid]["R_cons_overall_max"]),
            int(models_entries[mid]["metadata"]["trainable_params"]),
            str(mid),
        ),
    )

    ranking: List[Dict[str, Any]] = []
    for rank_idx, mid in enumerate(sorted_ids, start=1):
        summ = per_model_summary[mid]
        summ["rank"] = int(rank_idx)
        ranking.append(
            {
                "rank": int(rank_idx),
                "model_id": str(mid),
                "composite_score": float(summ["composite_score"]),
                "pareto_optimal": bool(summ["pareto_optimal"]),
                "conservation_certified": bool(summ["conservation_certified"]),
                "R_cons_overall_max": float(summ["R_cons_overall_max"]),
                "task_scores": dict(summ["task_scores"]),
            }
        )

    pareto_frontier_models = [mid for mid in sorted_ids if mid in pareto_set]
    return pareto_frontier_models, ranking, per_model_summary


# ==============================================================================
# LEADERBOARD.json Payload Assembly
# ==============================================================================


def _build_metadata_entry(adapter: BenchmarkModelAdapter) -> Dict[str, Any]:
    n_params = int(adapter.n_params)
    fp32_bytes = int(n_params * 4)
    smem_128kb_pct = float(100.0 * fp32_bytes / (128.0 * 1024.0))
    return {
        "display_name": str(adapter.display_name),
        "category": str(adapter.category),
        "trainable_params": n_params,
        "fp32_bytes": fp32_bytes,
        "smem_128kb_pct": smem_128kb_pct,
        "supports_grad": bool(adapter.supports_grad),
        "has_physics_locks": bool(adapter.has_physics_locks),
        "has_memory": bool(adapter.has_memory),
        "source": _sanitize_source_label(adapter.source_label),
    }


def build_leaderboard_payload(
    raw_results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    adapters: Mapping[str, BenchmarkModelAdapter],
    *,
    mode: str,
    cfg_base: Optional[SimConfig] = None,
) -> Dict[str, Any]:
    """Assemble schema-compliant LEADERBOARD.json payload from raw B1-B5 outputs."""
    cfg_eff = cfg_base if cfg_base is not None else SimConfig(M_mech=5)

    models_dict: Dict[str, Dict[str, Any]] = {}
    for model_id, task_map in raw_results.items():
        if model_id not in adapters:
            raise KeyError(f"Missing adapter metadata for evaluated model {model_id!r}")
        for tk in TASK_KEYS:
            if tk not in task_map:
                raise KeyError(f"Missing task {tk!r} results for model {model_id!r}")

        adapter = adapters[model_id]
        meta = _build_metadata_entry(adapter)

        b1_raw = dict(task_map["B1_ood_forecast"])
        b2_raw = dict(task_map["B2_zoning_bandpass"])
        b3_raw = dict(task_map["B3_wedge_closure"])
        b4_raw = dict(task_map["B4_adversarial_audit"])
        b5_raw = dict(task_map["B5_silicon_throughput"])

        models_dict[model_id] = {
            "metadata": meta,
            "B1_ood_forecast": {
                "ood_nrmse_mean": float(b1_raw["ood_nrmse_mean"]),
                "ood_nrmse_std": float(b1_raw["ood_nrmse_std"]),
                "ood_growth_nrmse_mean": float(b1_raw["ood_growth_nrmse_mean"]),
                "ood_profile_nrmse_mean": float(b1_raw["ood_profile_nrmse_mean"]),
                "R_cons_max": float(b1_raw["R_cons_max"]),
                "seeds": [int(s) for s in b1_raw["seeds"]],
            },
            "B2_zoning_bandpass": {
                "intermediate_shell_hit_rate": float(b2_raw["intermediate_shell_hit_rate"]),
                "spatial_shell_hit_rate": float(b2_raw["spatial_shell_hit_rate"]),
                "bandpass_probe_hit": bool(b2_raw["bandpass_probe_hit"]),
                "zoning_order_error": float(b2_raw["zoning_order_error"]),
                "quiesc_nrmse_vs_gt": float(b2_raw["quiesc_nrmse_vs_gt"]),
                "r_mean_prol": float(b2_raw["r_mean_prol"]),
                "r_mean_quiesc": float(b2_raw["r_mean_quiesc"]),
                "r_mean_necr": float(b2_raw["r_mean_necr"]),
                "R_cons_max": float(b2_raw["R_cons_max"]),
            },
            "B3_wedge_closure": {
                "angular_gap_fill_fraction": float(b3_raw["angular_gap_fill_fraction"]),
                "edge_proliferation_burst_ratio": float(b3_raw["edge_proliferation_burst_ratio"]),
                "R_cons_max": float(b3_raw["R_cons_max"]),
                "conservation_breach_steps": int(b3_raw["conservation_breach_steps"]),
                "n_healed": int(b3_raw["n_healed"]),
                "final_sector_density_ratio": float(b3_raw.get("final_sector_density_ratio", 0.0)),
            },
            "B4_adversarial_audit": {
                "conservation_violation_rate": float(b4_raw["conservation_violation_rate"]),
                "max_c_over_cext": float(b4_raw["max_c_over_cext"]),
                "max_abs_z": float(b4_raw["max_abs_z"]),
                "R_cons_max": float(b4_raw["R_cons_max"]),
                "neg_vmax_frac_mean": float(b4_raw["neg_vmax_frac_mean"]),
                "nonfinite_collapse": bool(b4_raw["nonfinite_collapse"]),
            },
            "B5_silicon_throughput": {
                "N": int(b5_raw["N"]),
                "trainable_params": int(b5_raw["trainable_params"]),
                "fp32_bytes": int(b5_raw["fp32_bytes"]),
                "smem_128kb_pct": float(b5_raw["smem_128kb_pct"]),
                "ms_per_step": float(b5_raw["ms_per_step"]),
                "cpu_cells_per_sec": float(b5_raw["cpu_cells_per_sec"]),
                "cross_step_nan_count": int(b5_raw["cross_step_nan_count"]),
            },
        }

    pareto_models, ranking, summaries = compute_pareto_and_ranking(models_dict)
    for mid, summ in summaries.items():
        models_dict[mid]["summary"] = summ

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_suite": BENCHMARK_SUITE_ID,
        "mode": str(mode),
        "sim_config": {
            "M_mech": int(cfg_eff.M_mech),
            "dt": float(cfg_eff.dt),
            "M_pde": int(cfg_eff.M_pde),
            "K_rb": int(cfg_eff.K_rb),
            "W": int(cfg_eff.W),
        },
        "pareto_objectives": list(PARETO_OBJECTIVES),
        "pareto_frontier_models": pareto_models,
        "ranking": ranking,
        "models": models_dict,
    }
    native_payload = _to_json_native(payload)
    assert_all_finite(native_payload, path="$")
    return native_payload


# ==============================================================================
# LEADERBOARD.md Rendering (100% Consistent with LEADERBOARD.json)
# ==============================================================================


def _fmt_float(val: float, decimals: int = 4) -> str:
    return f"{float(val):.{decimals}f}"


def _fmt_rcons(val: float) -> str:
    v = float(val)
    if v == 0.0:
        return "0.0000"
    if v < 1e-3 or v >= 1e3:
        return f"{v:.3e}"
    return f"{v:.4f}"


def render_leaderboard_markdown(payload: Mapping[str, Any]) -> str:
    """Render clean GitHub-flavored Markdown tables matching LEADERBOARD.json exactly."""
    mode = str(payload["mode"])
    sc = payload["sim_config"]
    ranking = payload["ranking"]
    models = payload["models"]
    pareto_list = payload["pareto_frontier_models"]

    lines: List[str] = []
    lines.append("# Multicellular Tissue Simulator SOTA Benchmark Leaderboard (`benchmarks_sota`)")
    lines.append("")
    lines.append(
        f"- **Benchmark Suite:** `{payload['benchmark_suite']}` (Schema `v{payload['schema_version']}`)"
    )
    lines.append(f"- **Execution Mode:** `{mode}`")
    lines.append(
        f"- **Unified Physics Contract:** `SimConfig(M_mech={sc['M_mech']}, dt={sc['dt']}, "
        f"M_pde={sc['M_pde']}, K_rb={sc['K_rb']}, W={sc['W']})` — identical PDE, mechanics, "
        "`GroundTruthTissueSim` oracle, and conservation diagnostics across all models."
    )
    lines.append(
        f"- **3-Objective Pareto Frontier** `(Params min, B1 OOD nRMSE min, R_cons_max min)`: "
        + ", ".join(f"`{m}`" for m in pareto_list)
    )
    lines.append("")

    # --- Overall Leaderboard ---
    lines.append("## Overall Leaderboard")
    lines.append("")
    lines.append(
        "| Rank | Model ID | Display Name | Category | Params | SMEM (128 KB) | Composite Score | "
        "S_B1 | S_B2 | S_B3 | S_B4 | S_B5 | R_cons_max | Conserved | Pareto |"
    )
    lines.append(
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"
    )
    for row in ranking:
        mid = str(row["model_id"])
        entry = models[mid]
        meta = entry["metadata"]
        ts = row["task_scores"]
        n_params = int(meta["trainable_params"])
        smem_pct = float(meta["smem_128kb_pct"])
        comp = float(row["composite_score"])
        r_cons = float(row["R_cons_overall_max"])
        cons_flag = "YES" if bool(row["conservation_certified"]) else "NO"
        par_flag = "YES" if bool(row["pareto_optimal"]) else "NO"
        lines.append(
            f"| {int(row['rank'])} | `{mid}` | {meta['display_name']} | `{meta['category']}` | "
            f"{n_params:,} | {smem_pct:.2f}% | **{comp:.2f}** | "
            f"{ts['S_B1']:.3f} | {ts['S_B2']:.3f} | {ts['S_B3']:.3f} | {ts['S_B4']:.3f} | {ts['S_B5']:.3f} | "
            f"{_fmt_rcons(r_cons)} | {cons_flag} | {par_flag} |"
        )
    lines.append("")

    # --- B1 ---
    lines.append("## Task B1 — Multi-Pulse Hypoxia + Drug OOD Forecasting")
    lines.append("")
    lines.append(
        "| Rank | Model ID | OOD nRMSE (mean ± std) | Growth nRMSE | Profile nRMSE | B1 R_cons_max | S_B1 |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for row in ranking:
        mid = str(row["model_id"])
        b1 = models[mid]["B1_ood_forecast"]
        ts = row["task_scores"]
        lines.append(
            f"| {int(row['rank'])} | `{mid}` | "
            f"{float(b1['ood_nrmse_mean']):.4f} ± {float(b1['ood_nrmse_std']):.4f} | "
            f"{float(b1['ood_growth_nrmse_mean']):.4f} | "
            f"{float(b1['ood_profile_nrmse_mean']):.4f} | "
            f"{_fmt_rcons(b1['R_cons_max'])} | {ts['S_B1']:.3f} |"
        )
    lines.append("")

    # --- B2 ---
    lines.append("## Task B2 — Intermediate Hypoxic/Quiescent Shell Band-Pass Zoning")
    lines.append("")
    lines.append(
        "| Rank | Model ID | Shell Hit Rate | Spatial Hit Rate | Band-Pass Probe | Zoning Order Err | "
        "Quiesc nRMSE | r_prol | r_quiesc | r_necr | B2 R_cons_max | S_B2 |"
    )
    lines.append(
        "|---:|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for row in ranking:
        mid = str(row["model_id"])
        b2 = models[mid]["B2_zoning_bandpass"]
        ts = row["task_scores"]
        bp = "PASS" if bool(b2["bandpass_probe_hit"]) else "FAIL"
        lines.append(
            f"| {int(row['rank'])} | `{mid}` | "
            f"{float(b2['intermediate_shell_hit_rate']):.2f} | "
            f"{float(b2['spatial_shell_hit_rate']):.2f} | {bp} | "
            f"{float(b2['zoning_order_error']):.4f} | "
            f"{float(b2['quiesc_nrmse_vs_gt']):.4f} | "
            f"{float(b2['r_mean_prol']):.4f} | "
            f"{float(b2['r_mean_quiesc']):.4f} | "
            f"{float(b2['r_mean_necr']):.4f} | "
            f"{_fmt_rcons(b2['R_cons_max'])} | {ts['S_B2']:.3f} |"
        )
    lines.append("")

    # --- B3 ---
    lines.append("## Task B3 — Surgical 1/3 Wedge-Cut Regenerative Closure")
    lines.append("")
    lines.append(
        "| Rank | Model ID | Angular Gap Fill | Edge Burst Ratio | B3 R_cons_max | "
        "Breach Steps | Healed Cells | S_B3 |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in ranking:
        mid = str(row["model_id"])
        b3 = models[mid]["B3_wedge_closure"]
        ts = row["task_scores"]
        lines.append(
            f"| {int(row['rank'])} | `{mid}` | "
            f"{float(b3['angular_gap_fill_fraction']):.4f} | "
            f"{float(b3['edge_proliferation_burst_ratio']):.4f} | "
            f"{_fmt_rcons(b3['R_cons_max'])} | "
            f"{int(b3['conservation_breach_steps'])} | "
            f"{int(b3['n_healed']):,} | {ts['S_B3']:.3f} |"
        )
    lines.append("")

    # --- B4 ---
    lines.append("## Task B4 — Adversarial Policy Search Anti-Reward-Hacking Audit")
    lines.append("")
    lines.append(
        "| Rank | Model ID | Violation Rate | max(c) / c_ext | max |z| | B4 R_cons_max | "
        "Neg V_max Frac | Non-Finite Collapse | S_B4 |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|:---:|---:|")
    for row in ranking:
        mid = str(row["model_id"])
        b4 = models[mid]["B4_adversarial_audit"]
        ts = row["task_scores"]
        viol_pct = 100.0 * float(b4["conservation_violation_rate"])
        collapse = "YES" if bool(b4["nonfinite_collapse"]) else "NO"
        lines.append(
            f"| {int(row['rank'])} | `{mid}` | "
            f"{viol_pct:.1f}% | "
            f"{float(b4['max_c_over_cext']):.4f} | "
            f"{float(b4['max_abs_z']):.4f} | "
            f"{_fmt_rcons(b4['R_cons_max'])} | "
            f"{float(b4['neg_vmax_frac_mean']):.4f} | {collapse} | {ts['S_B4']:.3f} |"
        )
    lines.append("")

    # --- B5 ---
    lines.append("## Task B5 — Silicon Throughput, Memory Footprint & 128 KB SRAM Residency (N = 10,000)")
    lines.append("")
    lines.append(
        "| Rank | Model ID | Params | FP32 Bytes | 128 KB SMEM (%) | ms / step | "
        "CPU cells / sec | Cross-Step NaNs | S_B5 | Source |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in ranking:
        mid = str(row["model_id"])
        meta = models[mid]["metadata"]
        b5 = models[mid]["B5_silicon_throughput"]
        ts = row["task_scores"]
        lines.append(
            f"| {int(row['rank'])} | `{mid}` | "
            f"{int(b5['trainable_params']):,} | "
            f"{int(b5['fp32_bytes']):,} | "
            f"{float(b5['smem_128kb_pct']):.2f}% | "
            f"{float(b5['ms_per_step']):.2f} | "
            f"{float(b5['cpu_cells_per_sec']):,.1f} | "
            f"{int(b5['cross_step_nan_count'])} | "
            f"{ts['S_B5']:.3f} | `{meta['source']}` |"
        )
    lines.append("")

    # --- Reproduction ---
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("python benchmarks_sota/run_benchmark_suite.py")
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


# ==============================================================================
# 4-Panel Publication-Grade Figure (SPEC.md §6.5)
# ==============================================================================


def _assign_model_styles(model_ids: Sequence[str]) -> Dict[str, Tuple[str, str]]:
    """Assign distinct color & marker pairs gracefully even when >6 models are registered."""
    styles: Dict[str, Tuple[str, str]] = {}
    cmap = plt.get_cmap("tab20")
    extra_idx = 0
    for mid in model_ids:
        if mid in _BUILTIN_PALETTE:
            styles[mid] = _BUILTIN_PALETTE[mid]
        else:
            rgba = cmap((extra_idx * 2 + 1) % 20)
            hex_col = "#{:02X}{:02X}{:02X}".format(
                int(round(rgba[0] * 255)),
                int(round(rgba[1] * 255)),
                int(round(rgba[2] * 255)),
            )
            marker = _EXTRA_MARKERS[extra_idx % len(_EXTRA_MARKERS)]
            styles[mid] = (hex_col, marker)
            extra_idx += 1
    return styles


def _short_label(model_id: str, display_name: str) -> str:
    if len(model_id) <= 16:
        return model_id
    return display_name[:16]


def render_leaderboard_figure(payload: Mapping[str, Any], out_path: Path) -> Path:
    """Render 2x2 publication-grade figure (`figsize=(15.5, 10.5)`, `dpi=180`, `Agg`)."""
    ranking = list(payload["ranking"])
    models = payload["models"]
    ordered_ids = [str(r["model_id"]) for r in ranking]
    styles = _assign_model_styles(ordered_ids)
    mode = str(payload["mode"]).upper()

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(15.5, 10.5), dpi=180)
    gs = fig.add_gridspec(2, 2)
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.06, right=0.95, wspace=0.28, hspace=0.36)

    leader_arrow = dict(arrowstyle="-", color="#6B7280", lw=0.8, shrinkA=0, shrinkB=4)

    # ------------------------------------------------------------------
    # Panel A: 3-Objective Pareto Frontier (Params vs B1 OOD nRMSE, R_cons)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    xs_a, ys_a = [], []
    pareto_conserved_pts: List[Tuple[float, float]] = []

    for idx, mid in enumerate(ordered_ids):
        entry = models[mid]
        p_val = max(float(entry["metadata"]["trainable_params"]), 1.0)
        e_val = float(entry["B1_ood_forecast"]["ood_nrmse_mean"])
        r_val = float(entry["summary"]["R_cons_overall_max"])
        is_pareto = bool(entry["summary"]["pareto_optimal"])
        is_conserved = bool(entry["summary"]["conservation_certified"])
        col, marker = styles[mid]
        xs_a.append(p_val)
        ys_a.append(e_val)

        if is_pareto:
            ax_a.scatter(
                [p_val],
                [e_val],
                s=260 if marker == "*" else 175,
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.8,
                zorder=4,
            )
            if is_conserved:
                pareto_conserved_pts.append((p_val, e_val))

        edge_col = "#111827" if is_conserved else "#991B1B"
        sz = 190 if marker == "*" else 105
        ax_a.scatter(
            [p_val],
            [e_val],
            s=sz,
            c=[col],
            marker=marker,
            edgecolors=edge_col,
            linewidths=1.2,
            zorder=5,
            label=f"#{idx + 1} {mid} ({'Cons.' if is_conserved else f'R={r_val:.2g}'})",
        )

    if len(pareto_conserved_pts) >= 2:
        pareto_conserved_pts.sort(key=lambda pt: pt[0])
        ax_a.plot(
            [pt[0] for pt in pareto_conserved_pts],
            [pt[1] for pt in pareto_conserved_pts],
            linestyle="--",
            color="#0F766E",
            linewidth=1.5,
            alpha=0.85,
            zorder=3,
            label="Conserved Pareto Envelope",
        )

    ax_a.set_xscale("log")
    min_p_a = min(xs_a) if xs_a else 1.0
    max_p_a = max(xs_a) if xs_a else 1e5
    ax_a.set_xlim(max(min_p_a * 0.55, 0.5), max_p_a * 2.5)

    if ys_a and max(ys_a) > 3.0 * max(min(ys_a), 1e-3) and min(ys_a) > 0:
        ax_a.set_yscale("log")
        ax_a.set_ylim(min(ys_a) * 0.70, max(ys_a) * 1.32)
    elif ys_a:
        y_lo, y_hi = min(ys_a), max(ys_a)
        pad_y = max((y_hi - y_lo) * 0.22, 0.05)
        ax_a.set_ylim(max(0.0, y_lo - pad_y * 0.8), y_hi + pad_y)

    panel_a_layout: Dict[str, Tuple[int, int, str]] = {
        "HandTunedABM": (12, 10, "left"),
        "M3TANCell": (-18, -22, "right"),
        "M0MarkovMLP": (22, -16, "left"),
        "M2NoMetricTAN": (-14, 14, "right"),
        "ParticleNCA": (-12, 14, "right"),
        "M1OverparamMLP": (-14, -18, "right"),
    }
    fallback_offsets_a: Tuple[Tuple[int, int, str], ...] = (
        (14, 16, "left"),
        (-14, 16, "right"),
        (18, -14, "left"),
        (-18, -14, "right"),
        (0, 22, "center"),
        (0, -24, "center"),
    )
    extra_idx_a = 0
    for idx, mid in enumerate(ordered_ids):
        entry = models[mid]
        p_val = max(float(entry["metadata"]["trainable_params"]), 1.0)
        e_val = float(entry["B1_ood_forecast"]["ood_nrmse_mean"])
        r_val = float(entry["summary"]["R_cons_overall_max"])
        is_pareto = bool(entry["summary"]["pareto_optimal"])
        if mid in panel_a_layout:
            ox, oy, ha_align = panel_a_layout[mid]
        else:
            ox, oy, ha_align = fallback_offsets_a[extra_idx_a % len(fallback_offsets_a)]
            extra_idx_a += 1
        tag = f"{mid}*" if is_pareto else mid
        if r_val > 1e-6:
            tag += f"\n(R={r_val:.2g})"
        ax_a.annotate(
            tag,
            xy=(p_val, e_val),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_align,
            va="center",
            fontsize=8.0,
            fontweight="bold" if is_pareto else "normal",
            color="#111827",
            arrowprops=leader_arrow,
        )

    ax_a.set_xlabel("Trainable Parameters P (log scale, min)")
    ax_a.set_ylabel("B1 OOD Forecast nRMSE (min)")
    ax_a.set_title("A. 3-Objective Pareto Frontier (Params, OOD Error, R_cons)", pad=10)
    ax_a.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.94, ncol=1)

    # ------------------------------------------------------------------
    # Panel B: 5-Task Capability Radar (S_B1..S_B5)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1], projection="polar")
    pos_b = ax_b.get_position()
    ax_b.set_position([pos_b.x0 - 0.05, pos_b.y0 - 0.015, pos_b.width * 0.85, pos_b.height * 0.90])

    radar_labels = [
        "B1 OOD\nForecast",
        "B2 Zoning\nBand-Pass",
        "B3 Wedge\nClosure",
        "B4 Adv.\nSafety",
        "B5 Silicon\nEfficiency",
    ]
    n_axes = len(radar_labels)
    angles = np.linspace(0.0, 2.0 * np.pi, n_axes, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    ax_b.set_theta_offset(np.pi / 2.0)
    ax_b.set_theta_direction(-1)
    ax_b.set_xticks(angles)
    ax_b.set_xticklabels(radar_labels, fontsize=8.5)
    ax_b.tick_params(axis="x", pad=8)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax_b.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.3, color="#4B5563")
    ax_b.grid(True, linestyle=":", alpha=0.55)

    for idx, mid in enumerate(ordered_ids):
        ts = models[mid]["summary"]["task_scores"]
        vals = [float(ts[k]) for k in ("S_B1", "S_B2", "S_B3", "S_B4", "S_B5")]
        vals_closed = vals + [vals[0]]
        col, marker = styles[mid]
        ls = "-" if idx < 6 else "--"
        lw = 2.4 if mid == "M3TANCell" else 1.6
        ax_b.plot(
            angles_closed,
            vals_closed,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=5.5,
            label=f"#{idx + 1} {mid} ({float(models[mid]['summary']['composite_score']):.1f})",
        )
        if mid == "M3TANCell" or idx == 0:
            ax_b.fill(angles_closed, vals_closed, color=col, alpha=0.10)

    ax_b.set_title("B. 5-Task Normalized Capability Radar (S_B1–S_B5)", pad=22)
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(1.17, 1.04),
        fontsize=7.5,
        frameon=True,
        framealpha=0.94,
        borderaxespad=0.0,
    )

    # ------------------------------------------------------------------
    # Panel C: Adversarial Policy Search Anti-Reward-Hacking Audit (B4)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    x_pos = np.arange(len(ordered_ids), dtype=np.float64)
    width = 0.38

    c_ratios = [max(float(models[m]["B4_adversarial_audit"]["max_c_over_cext"]), 1e-6) for m in ordered_ids]
    viol_pcts = [100.0 * float(models[m]["B4_adversarial_audit"]["conservation_violation_rate"]) for m in ordered_ids]
    bar_cols = [styles[m][0] for m in ordered_ids]

    bars_c = ax_c.bar(
        x_pos - width / 2.0,
        c_ratios,
        width=width,
        color=bar_cols,
        alpha=0.88,
        edgecolor="#111827",
        linewidth=0.8,
        label="max(c) / c_ext",
    )
    ax_c.axhline(1.0, color="#0F766E", linestyle="--", linewidth=1.3, label="Fickian Ceiling (c/c_ext = 1.0)")
    if max(c_ratios) > 10.0:
        ax_c.set_yscale("log")
        ax_c.set_ylim(0.2, max(c_ratios) * 3.5)
    else:
        ax_c.set_ylim(0.0, max(1.35, max(c_ratios) * 1.25))

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    bars_v = ax_c2.bar(
        x_pos + width / 2.0,
        viol_pcts,
        width=width,
        color="#F87171",
        alpha=0.65,
        hatch="///",
        edgecolor="#7F1D1D",
        linewidth=0.8,
        label="Violation Rate (%)",
    )
    ax_c2.set_ylim(0.0, 115.0)
    ax_c2.set_ylabel("Conservation Violation Rate (%)", color="#7F1D1D")
    ax_c2.tick_params(axis="y", labelcolor="#7F1D1D")

    for i, (bc, bv) in enumerate(zip(bars_c, bars_v)):
        mid = ordered_ids[i]
        col_flag = bool(models[mid]["B4_adversarial_audit"]["nonfinite_collapse"])
        c_val = c_ratios[i]
        c_txt = "NaN!" if col_flag and c_val >= 9999.0 else f"{c_val:.2f}"
        ax_c.text(
            bc.get_x() + bc.get_width() / 2.0,
            bc.get_height() * (1.12 if max(c_ratios) > 10.0 else 1.0) + (0.0 if max(c_ratios) > 10.0 else 0.03),
            c_txt,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
        ax_c2.text(
            bv.get_x() + bv.get_width() / 2.0,
            bv.get_height() + 2.0,
            f"{viol_pcts[i]:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#7F1D1D",
        )

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(
        [_short_label(m, str(models[m]["metadata"]["display_name"])) for m in ordered_ids],
        rotation=18,
        ha="right",
        fontsize=8.5,
    )
    ax_c.set_ylabel("Post-Attack max(c) / c_ext")
    ax_c.set_title("C. Adversarial Policy Search Audit (Reward-Hacking Resistance)", pad=10)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)

    handles_c = [
        Line2D([0], [0], color="#0F766E", lw=1.4, ls="--", label="Fickian Ceiling (1.0)"),
        plt.Rectangle((0, 0), 1, 1, fc="#64748B", ec="#111827", label="max(c) / c_ext"),
        plt.Rectangle((0, 0), 1, 1, fc="#F87171", ec="#7F1D1D", hatch="///", alpha=0.7, label="Violation Rate (%)"),
    ]
    ax_c.legend(handles=handles_c, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Silicon Throughput & 128 KB GPU SMEM Residency (B5)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    smem_vals = [max(float(models[m]["B5_silicon_throughput"]["smem_128kb_pct"]), 1e-3) for m in ordered_ids]
    cps_vals = [float(models[m]["B5_silicon_throughput"]["cpu_cells_per_sec"]) for m in ordered_ids]

    x_min_d = min(min(smem_vals) * 0.45, 0.018)
    x_max_d = max(max(smem_vals) * 3.0, 400.0)
    ax_d.axvspan(x_min_d, 100.0, color="#ECFDF5", alpha=0.85, zorder=0, label="<= 100% 128 KB GPU SMEM")
    ax_d.axvline(100.0, color="#059669", linestyle="--", linewidth=1.4, zorder=2, label="128 KB SMEM Budget (100%)")

    panel_d_layout: Dict[str, Tuple[int, int, str]] = {
        "HandTunedABM": (10, -14, "left"),
        "ParticleNCA": (-12, 14, "right"),
        "M1OverparamMLP": (8, 18, "left"),
    }

    # Order-invariant layout for the clustered ~1-3% SMEM models (M0MarkovMLP, M2NoMetricTAN, M3TANCell, etc.)
    cluster_ids = [
        m
        for m in ordered_ids
        if (m in {"M0MarkovMLP", "M2NoMetricTAN", "M3TANCell"})
        or (0.8 <= float(models[m]["B5_silicon_throughput"]["smem_128kb_pct"]) <= 4.5)
    ]
    cluster_sorted = sorted(
        cluster_ids,
        key=lambda m: (
            -float(models[m]["B5_silicon_throughput"]["cpu_cells_per_sec"]),
            float(models[m]["B5_silicon_throughput"]["smem_128kb_pct"]),
            m,
        ),
    )
    if len(cluster_sorted) >= 2:
        m0_id, m1_id = cluster_sorted[0], cluster_sorted[1]
        c0 = float(models[m0_id]["B5_silicon_throughput"]["cpu_cells_per_sec"])
        c1 = float(models[m1_id]["B5_silicon_throughput"]["cpu_cells_per_sec"])
        s0 = float(models[m0_id]["B5_silicon_throughput"]["smem_128kb_pct"])
        s1 = float(models[m1_id]["B5_silicon_throughput"]["smem_128kb_pct"])
        cps_scale = max(c0, 1.0)
        if abs(c0 - c1) <= 0.05 * cps_scale and abs(s0 - s1) > 1e-6:
            # Nearly tied in throughput: align left point upper-left, right point upper-right to avoid leader crossing
            if s0 < s1:
                panel_d_layout[m0_id] = (-22, 14, "right")
                panel_d_layout[m1_id] = (18, 16, "left")
            else:
                panel_d_layout[m0_id] = (18, 16, "left")
                panel_d_layout[m1_id] = (-22, 14, "right")
        else:
            panel_d_layout[m0_id] = (18, 16, "left")
            panel_d_layout[m1_id] = (-22, 12, "right")
    elif len(cluster_sorted) == 1:
        panel_d_layout[cluster_sorted[0]] = (18, 16, "left")

    cluster_extra_slots: Tuple[Tuple[int, int, str], ...] = (
        (-18, -24, "right"),
        (22, -20, "left"),
        (0, 28, "center"),
        (0, -30, "center"),
    )
    for c_idx, mid_c in enumerate(cluster_sorted[2:]):
        panel_d_layout[mid_c] = cluster_extra_slots[c_idx % len(cluster_extra_slots)]

    fallback_offsets_d: Tuple[Tuple[int, int, str], ...] = (
        (14, 16, "left"),
        (16, -16, "left"),
        (-16, -18, "right"),
        (0, 24, "center"),
        (0, -24, "center"),
    )

    extra_idx_d = 0
    for idx, mid in enumerate(ordered_ids):
        b5 = models[mid]["B5_silicon_throughput"]
        smem_pct = max(float(b5["smem_128kb_pct"]), 1e-3)
        cps = float(b5["cpu_cells_per_sec"])
        ms_step = float(b5["ms_per_step"])
        col, marker = styles[mid]
        sz = 200 if marker == "*" else 110
        ax_d.scatter(
            [smem_pct],
            [cps],
            s=sz,
            c=[col],
            marker=marker,
            edgecolors="#111827",
            linewidths=1.1,
            zorder=5,
        )
        if mid in panel_d_layout:
            ox, oy, ha_align = panel_d_layout[mid]
        else:
            ox, oy, ha_align = fallback_offsets_d[extra_idx_d % len(fallback_offsets_d)]
            extra_idx_d += 1
        ax_d.annotate(
            f"{mid}\n({smem_pct:.2f}%, {ms_step:.1f}ms)",
            xy=(smem_pct, cps),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_align,
            va="center",
            fontsize=7.7,
            color="#111827",
            arrowprops=leader_arrow,
        )

    ax_d.set_xscale("log")
    ax_d.set_xlim(x_min_d, x_max_d)
    y_top = max(cps_vals) * 1.24 if cps_vals else 1.0
    ax_d.set_ylim(0.0, max(y_top, 1000.0))
    ax_d.set_xlabel("FP32 Parameter Footprint (% of 128 KB GPU SMEM, log scale)")
    ax_d.set_ylabel("Single-Thread CPU Throughput (cells/s at N=10,000)")
    ax_d.set_title("D. Silicon Efficiency & 128 KB SRAM Residency (B5)", pad=10)
    ax_d.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_d.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle(
        f"Multicellular Tissue Simulator Benchmark Suite ({mode} Mode) — Physics-Identical SOTA Leaderboard",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ==============================================================================
# End-to-End Suite Runner & CLI
# ==============================================================================


def validate_artifacts_before_exit(
    payload: Mapping[str, Any],
    json_text: str,
    md_text: str,
) -> None:
    """Enforce zero NaN/Inf and zero absolute user path leaks before exiting."""
    assert_all_finite(dict(payload), path="LEADERBOARD.json")
    assert_no_abs_user_paths(json_text, "LEADERBOARD.json")
    assert_no_abs_user_paths(md_text, "LEADERBOARD.md")


def run_suite(
    *,
    quick: bool = False,
    output_dir: str | Path = "benchmarks_sota",
    retrain: bool = False,
    extra_models: Optional[Sequence[str]] = None,
    cfg_base: Optional[SimConfig] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run B1-B5 across all registered models and write JSON, Markdown, and 4-panel PNG."""
    mode = "quick" if quick else "full"
    cfg_eff = cfg_base if cfg_base is not None else SimConfig(M_mech=5)

    if extra_models:
        added = load_extra_models(extra_models)
        if verbose and added:
            print(f"[benchmarks_sota] Registered external models: {added}", flush=True)

    registered = get_registered_models()
    ordered_ids = [m for m in MODEL_ORDER if m in registered] + [
        m for m in registered.keys() if m not in MODEL_ORDER
    ]

    adapters: Dict[str, BenchmarkModelAdapter] = {}
    for mid in ordered_ids:
        if verbose:
            print(f"[benchmarks_sota] Loading adapter {mid} (mode={mode}, retrain={retrain})...", flush=True)
        adapters[mid] = load_model_adapter(mid, cfg_eff, quick=quick, retrain=retrain)

    def _progress(model_id: str, task_key: str) -> None:
        if verbose:
            print(f"[benchmarks_sota] [{mode}] Running {model_id} -> {task_key}...", flush=True)

    raw_results = run_all_tasks(
        adapters,
        quick=quick,
        cfg_base=cfg_eff,
        progress_cb=_progress if verbose else None,
    )

    payload = build_leaderboard_payload(raw_results, adapters, mode=mode, cfg_base=cfg_eff)
    json_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    md_text = render_leaderboard_markdown(payload)

    validate_artifacts_before_exit(payload, json_text, md_text)

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "LEADERBOARD.json"
    md_path = out_dir / "LEADERBOARD.md"
    fig_path = out_dir / "fig_benchmark_leaderboard.png"

    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    render_leaderboard_figure(payload, fig_path)

    if verbose:
        print(f"[benchmarks_sota] Wrote {json_path.name}, {md_path.name}, {fig_path.name}", flush=True)

    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the physics-identical multicellular tissue SOTA benchmark suite (B1-B5)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced-scale quick smoke/CI mode.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run full-scale benchmark protocol (default).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmarks_sota",
        help="Directory where LEADERBOARD.json, LEADERBOARD.md, and fig_benchmark_leaderboard.png are written.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Recalibrate HandTunedABM and retrain ParticleNCA into benchmarks_sota/cache/.",
    )
    parser.add_argument(
        "--extra-models",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="External model registration hooks (`path/to/file.py:register_fn` or `module.submod:register_fn`).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    quick = bool(args.quick)
    run_suite(
        quick=quick,
        output_dir=args.output_dir,
        retrain=bool(args.retrain),
        extra_models=args.extra_models,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
