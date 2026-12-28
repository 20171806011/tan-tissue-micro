"""Tutorial 02: Immune TME Cold-to-Hot Reprogramming Experiment.

Demonstrates how to:
  1. Load the `immune_tme_cold_to_hot` preset (4-cell-type FiLMTANCell).
  2. Construct a matched cold baseline scenario (same parameters, no stromal intervention).
  3. Run both simulations with `fast_mode=True` and compare `core_tcell_infiltration`
     and `tumor_survival` improvements.
  4. Export interactive HTML reports (`report.html` and `cold_baseline/report.html`).

Usage:
  python studio_sdk/examples/02_immune_cold_to_hot_experiment.py
  python studio_sdk/examples/02_immune_cold_to_hot_experiment.py --out ./my_tme_run
"""

from __future__ import annotations

import os

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    try:
        import studio_sdk  # noqa: F401
    except ModuleNotFoundError:
        sys.path.insert(0, str(_REPO_ROOT))

from studio_sdk import ScenarioConfig, export_html_report, load_preset, run_scenario


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare cold baseline vs stromal-intervention cold-to-hot immune TME."
    )
    parser.add_argument(
        "--out",
        default="_example_out/02_immune_cold_to_hot_experiment",
        help="Output directory (default: ./_example_out/02_immune_cold_to_hot_experiment)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)

    # 1. Load turnkey cold-to-hot preset (with stromal intervention at step=4)
    hot_cfg = load_preset("immune_tme_cold_to_hot")

    # 2. Construct matched cold baseline without stromal intervention
    cold_dict = hot_cfg.to_dict()
    cold_dict["name"] = "immune_tme_cold_baseline"
    cold_dict["description"] = "Matched 4-cell-type cold immune-excluded baseline without intervention."
    cold_dict["events"] = []
    cold_cfg = ScenarioConfig.from_dict(cold_dict)

    cold_dir = out_dir / "cold_baseline"
    hot_dir = out_dir / "cold_to_hot_intervention"

    cold_res = run_scenario(cold_cfg, cold_dir, fast_mode=True)
    hot_res = run_scenario(hot_cfg, hot_dir, fast_mode=True)

    export_html_report(cold_res, cold_dir / "report.html")
    export_html_report(hot_res, hot_dir / "report.html")
    report_path = export_html_report(hot_res, out_dir / "report.html")

    cold_fm = cold_res.summary["final_metrics"]
    hot_fm = hot_res.summary["final_metrics"]

    cold_inf = float(cold_fm["core_tcell_infiltration"])
    hot_inf = float(hot_fm["core_tcell_infiltration"])
    cold_surv = float(cold_fm["tumor_survival"])
    hot_surv = float(hot_fm["tumor_survival"])

    inf_delta = hot_inf - cold_inf
    surv_drop = cold_surv - hot_surv

    print("[02_immune_tme] Cold Baseline vs Stromal-Intervention Cold-to-Hot")
    print(
        f"  Cold Baseline : core_tcell_infiltration={cold_inf:.4f}, "
        f"tumor_survival={cold_surv:.4f}, max_R_cons={cold_res.max_R_cons:.3e}, "
        f"trusted={cold_res.trusted}"
    )
    print(
        f"  Cold-to-Hot   : core_tcell_infiltration={hot_inf:.4f}, "
        f"tumor_survival={hot_surv:.4f}, max_R_cons={hot_res.max_R_cons:.3e}, "
        f"trusted={hot_res.trusted}"
    )
    print(
        f"  Improvement   : delta_core_tcell_infiltration={inf_delta:+.4f}, "
        f"tumor_survival_reduction={surv_drop:+.4f}"
    )
    print(f"  report={report_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
