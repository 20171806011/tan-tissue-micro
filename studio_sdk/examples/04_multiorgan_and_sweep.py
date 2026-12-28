"""Tutorial 04: Multi-Organ Backends, Million-Cell SoA & Declarative Parameter Sweep.

Demonstrates how to:
  1. Run the `cardiac_herg_proarrhythmia` v2 preset (`cardiac_bocf` backend) and
     export `cells.vtk`, `voltage_field.vtk`, and `report.html`.
  2. Run the `million_cell_soa_fast` v2 preset (`million_cell_soa` Float32 SoA backend)
     and export subsampled `cells.vtk`, `oxygen_field.vtk`, and `report.html`.
  3. Execute a declarative 2D parameter sweep (`run_sweep`) on
     `warburg_acidosis_alkalization` over `drug_dose=[0.0, 0.5, 1.0]` and
     `alkalization=[0, 1]`, writing `sweep_results.csv`, `sweep_summary.json`,
     and `sweep_report.html` into `<out>/warburg_sweep`.
  4. Verify `R_cons == 0.0`, `physics_lock_passed`, and zero NaN/Inf across every run,
     then summarize the Pareto-optimal operating point.

Usage:
  python studio_sdk/examples/04_multiorgan_and_sweep.py
  python studio_sdk/examples/04_multiorgan_and_sweep.py --out ./my_v2_run
"""

from __future__ import annotations

import os

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    try:
        import studio_sdk  # noqa: F401
    except ModuleNotFoundError:
        sys.path.insert(0, str(_REPO_ROOT))

from studio_sdk import (
    export_html_report,
    export_run_vtk,
    load_preset,
    run_scenario,
    run_sweep,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-organ & scalable SoA v2 demonstration + Warburg parameter sweep."
    )
    parser.add_argument(
        "--out",
        default="_example_out/04_multiorgan_and_sweep",
        help="Output directory (default: ./_example_out/04_multiorgan_and_sweep)",
    )
    return parser.parse_args(argv)


def _assert_finite_metrics(metrics: Mapping[str, Any], label: str) -> None:
    for key, val in metrics.items():
        if isinstance(val, bool) or val is None or isinstance(val, str):
            continue
        if isinstance(val, (int, float)):
            if not math.isfinite(float(val)):
                raise AssertionError(f"Non-finite metric {label}.{key}={val!r}")


def _verify_run_invariants(result: Any, label: str) -> None:
    guardrails = result.summary.get("guardrails", {})
    if result.max_R_cons != 0.0:
        raise AssertionError(f"{label}: expected R_cons == 0.0, got {result.max_R_cons!r}")
    if not result.physics_lock_passed:
        raise AssertionError(f"{label}: physics_lock_passed is False")
    if not bool(guardrails.get("zero_nan_inf", False)):
        raise AssertionError(f"{label}: zero_nan_inf guardrail failed")
    _assert_finite_metrics(result.summary.get("final_metrics", {}), label)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cardiac BOCF Electrophysiology-Mechanics Coupled Rollout
    cardiac_dir = out_dir / "cardiac_herg"
    cardiac_cfg = load_preset("cardiac_herg_proarrhythmia")
    cardiac_res = run_scenario(cardiac_cfg, cardiac_dir, fast_mode=True)
    _verify_run_invariants(cardiac_res, "cardiac_herg_proarrhythmia")

    cardiac_vtks = export_run_vtk(cardiac_res, cardiac_dir, config=cardiac_cfg)
    cardiac_html = export_html_report(cardiac_res, cardiac_dir / "report.html")
    if "voltage_field.vtk" not in cardiac_vtks or not (cardiac_dir / "voltage_field.vtk").is_file():
        raise AssertionError("Expected voltage_field.vtk for cardiac_bocf run")
    if not cardiac_html.is_file():
        raise AssertionError("Expected report.html for cardiac_bocf run")

    cardiac_fm = cardiac_res.summary["final_metrics"]
    print(f"[04_v2_demo] 1/3 cardiac_bocf: scenario={cardiac_res.scenario_name}")
    print(
        f"  steps={cardiac_res.n_steps} apd90_ms={cardiac_fm['apd90_ms']:.2f} "
        f"ead={cardiac_fm['ead_detected']} risk_score={cardiac_fm['risk_score']:.4f}"
    )
    print(
        f"  R_cons={cardiac_res.max_R_cons:.1e} physics_lock_passed={cardiac_res.physics_lock_passed} "
        f"artifacts={', '.join(cardiac_vtks + [cardiac_html.name])}"
    )

    # 2. High-Scale Float32 Structure-of-Arrays (SoA) Rollout
    soa_dir = out_dir / "million_cell_soa"
    soa_cfg = load_preset("million_cell_soa_fast")
    soa_res = run_scenario(soa_cfg, soa_dir, fast_mode=True)
    _verify_run_invariants(soa_res, "million_cell_soa_fast")

    soa_vtks = export_run_vtk(soa_res, soa_dir, config=soa_cfg)
    soa_html = export_html_report(soa_res, soa_dir / "report.html")
    if "cells.vtk" not in soa_vtks or not (soa_dir / "cells.vtk").is_file():
        raise AssertionError("Expected subsampled cells.vtk for million_cell_soa run")
    if not soa_html.is_file():
        raise AssertionError("Expected report.html for million_cell_soa run")

    soa_fm = soa_res.summary["final_metrics"]
    if len(soa_res.final_coords_3d) != int(soa_fm["exported_cells_sample"]):
        raise AssertionError("Subsampled coordinate count mismatch in million_cell_soa")

    print(f"[04_v2_demo] 2/3 million_cell_soa: scenario={soa_res.scenario_name}")
    print(
        f"  steps={soa_res.n_steps} n_active={soa_fm['n_active']} "
        f"exported_sample={soa_fm['exported_cells_sample']} "
        f"M_alive={soa_fm['M_alive']:.2f} R_eff={soa_fm['R_eff']:.4f}"
    )
    print(
        f"  R_cons={soa_res.max_R_cons:.1e} physics_lock_passed={soa_res.physics_lock_passed} "
        f"artifacts={', '.join(soa_vtks + [soa_html.name])}"
    )

    # 3. Declarative Batch Parameter Sweep on Warburg Acidosis & Alkalization
    sweep_dir = out_dir / "warburg_sweep"
    sweep_summary = run_sweep(
        preset="warburg_acidosis_alkalization",
        params={"drug_dose": [0.0, 0.5, 1.0], "alkalization": [0, 1]},
        out_dir=sweep_dir,
        fast_mode=True,
    )

    for fname in ("sweep_results.csv", "sweep_summary.json", "sweep_report.html"):
        if not (sweep_dir / fname).is_file():
            raise AssertionError(f"Expected sweep artifact missing: {fname}")

    if float(sweep_summary["max_R_cons"]) != 0.0:
        raise AssertionError(
            f"Sweep max_R_cons expected 0.0, got {sweep_summary['max_R_cons']!r}"
        )
    if not bool(sweep_summary["all_physics_lock_passed"]):
        raise AssertionError("Sweep all_physics_lock_passed is False")
    for rec in sweep_summary["runs"]:
        if float(rec["max_R_cons"]) != 0.0 or not bool(rec["physics_lock_passed"]):
            raise AssertionError(f"Run {rec['run_id']} failed conservation or physics lock")
        _assert_finite_metrics(rec["metrics"], rec["run_id"])

    opt = sweep_summary.get("optimal_point")
    if not isinstance(opt, dict):
        raise AssertionError("Sweep did not identify a Pareto optimal_point")

    opt_params = ", ".join(f"{k}={v}" for k, v in opt["params"].items())
    opt_m = opt["metrics"]
    print(f"[04_v2_demo] 3/3 warburg_sweep: n_runs={sweep_summary['n_runs']}")
    print(
        f"  feasible={sweep_summary['n_feasible']}/{sweep_summary['n_runs']} "
        f"pareto_frontier={len(sweep_summary['pareto_frontier'])} "
        f"max_R_cons={sweep_summary['max_R_cons']:.1e} "
        f"all_physics_lock_passed={sweep_summary['all_physics_lock_passed']}"
    )
    print(
        f"  optimal_point={opt['run_id']} ({opt_params}) "
        f"survival_ratio={opt_m['survival_ratio']:.4f} "
        f"p_int_core_mean={opt_m['p_int_core_mean']:.4f} "
        f"pH_core_mean={opt_m['pH_core_mean']:.4f}"
    )
    print("  sweep_artifacts=sweep_results.csv, sweep_summary.json, sweep_report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
