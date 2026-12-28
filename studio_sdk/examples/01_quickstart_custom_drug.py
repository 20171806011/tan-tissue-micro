"""Tutorial 01: Quickstart — Custom Drug Pulse & Hypoxia Challenge with Guardrails.

Demonstrates how to:
  1. Construct a declarative `ScenarioConfig` in Python with `ScheduledEvent` perturbations
     (`drug_pulse` and `hypoxia_step`).
  2. Enforce physical guardrails via `config.validate()`.
  3. Execute the rollout via `run_scenario(..., fast_mode=True)` with `TriModalTrustMonitor`.
  4. Export a standalone interactive HTML report (`report.html`) and inspect `R_cons` / `trusted`.

Usage:
  python studio_sdk/examples/01_quickstart_custom_drug.py
  python studio_sdk/examples/01_quickstart_custom_drug.py --out ./my_run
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

from studio_sdk import ScenarioConfig, ScheduledEvent, export_html_report, run_scenario


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quickstart example: custom drug pulse + hypoxia challenge."
    )
    parser.add_argument(
        "--out",
        default="_example_out/01_quickstart_custom_drug",
        help="Output directory (default: ./_example_out/01_quickstart_custom_drug)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)

    config = ScenarioConfig(
        name="quickstart_custom_drug_hypoxia",
        description=(
            "2D tumor spheroid challenged with a timed chemotherapy drug pulse "
            "followed by a transient hypoxia step under TriModalTrustMonitor."
        ),
        backend="2d_m3",
        init_mode="disk",
        L=1.0,
        G=64,
        dt=0.25,
        M_pde=4,
        K_rb=12,
        M_mech=5,
        latent_integrator="exp_euler",
        lambda_max=4.0,
        n_steps=28,
        seed=20261226,
        c_ext=1.0,
        p_ext=0.0,
        rho_seal=120.0,
        n_cells=240,
        init_radius=0.25,
        max_cells=2048,
        model_name="M3",
        checkpoint_path="results/checkpoints/step1_M3_best.pt",
        enable_trust_monitor=True,
        events=[
            ScheduledEvent(
                step=4,
                event_type="drug_pulse",
                params={"p_ext": 1.05, "duration_steps": 4},
            ),
            ScheduledEvent(
                step=14,
                event_type="hypoxia_step",
                params={"c_ext": 0.42, "duration_steps": 5},
            ),
        ],
    )

    # Explicitly validate physical guardrails (M_mech >= 5, exp_euler, finite bounds)
    config.validate()

    result = run_scenario(config, out_dir, fast_mode=True)
    report_path = export_html_report(result, out_dir / "report.html")

    fm = result.summary["final_metrics"]
    inv = result.summary["invariants"]
    print(f"[01_quickstart] scenario={result.scenario_name} backend={result.backend}")
    print(
        f"  steps={result.n_steps} checkpoint={result.checkpoint_source} "
        f"n_active={fm['n_active']} M_alive={fm['M_alive']:.4f} M_necr={fm['M_necr']:.4f}"
    )
    print(
        f"  R_cons(max)={result.max_R_cons:.3e} trusted={result.trusted} "
        f"max_D_OOD={inv['max_D_OOD']:.4f} max_z_inf={inv['max_z_inf']:.4f} "
        f"B_z={inv['B_z']:.4f}"
    )
    print(f"  physics_lock_passed={result.physics_lock_passed} report={report_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
