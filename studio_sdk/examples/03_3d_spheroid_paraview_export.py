"""Tutorial 03: 3D Compact Spheroid & ParaView Legacy VTK / HTML Export.

Demonstrates how to:
  1. Load the `spheroid_3d_compact` preset (`3d_m3` backend with 27-bin CSR mechanics
     and 7-point 3D Patankar-IMEX oxygen/drug diffusion).
  2. Run the 3D rollout with `fast_mode=True`.
  3. Export ParaView-ready VTK Legacy ASCII 3.0 files:
       - `cells.vtk` (`DATASET POLYDATA`)
       - `oxygen_field.vtk` (`DATASET STRUCTURED_POINTS`)
     and an interactive equatorial-slice HTML report (`report.html`).

Usage:
  python studio_sdk/examples/03_3d_spheroid_paraview_export.py
  python studio_sdk/examples/03_3d_spheroid_paraview_export.py --out ./my_3d_run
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

from studio_sdk import (
    export_cells_vtk,
    export_field_vtk,
    export_html_report,
    load_preset,
    run_scenario,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3D spheroid preset and export ParaView VTK + HTML report."
    )
    parser.add_argument(
        "--out",
        default="_example_out/03_3d_spheroid_paraview_export",
        help="Output directory (default: ./_example_out/03_3d_spheroid_paraview_export)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out)

    cfg = load_preset("spheroid_3d_compact")
    result = run_scenario(cfg, out_dir, fast_mode=True)

    cells_vtk = export_cells_vtk(
        out_dir / "cells.vtk",
        result.final_coords_3d,
        result.final_point_scalars,
    )
    oxygen_vtk = export_field_vtk(
        out_dir / "oxygen_field.vtk",
        result.final_c_grid,
        result.domain_L,
        field_name="oxygen",
    )
    report_html = export_html_report(result, out_dir / "report.html")

    fm = result.summary["final_metrics"]
    print(f"[03_3d_spheroid] scenario={result.scenario_name} backend={result.backend}")
    print(
        f"  steps={result.n_steps} n_active={fm['n_active']} "
        f"M_alive={fm['M_alive']:.4f} M_necr={fm['M_necr']:.4f} R_eff={fm['R_eff']:.4f}"
    )
    print(
        f"  c_min={fm['c_min']:.4f} c_max={fm['c_max']:.4f} "
        f"R_cons(max)={result.max_R_cons:.3e} physics_lock_passed={result.physics_lock_passed}"
    )
    print(
        f"  exports: {cells_vtk.name}, {oxygen_vtk.name}, {report_html.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
