#!/usr/bin/env python3
"""Studio SDK Declarative 3D Preset Rollout & ParaView VTK + HTML Export Demo.

Loads the `spheroid_3d_compact` preset with compact fast-demo dimensions, runs
a guarded simulation inside a temporary directory, exports Legacy ASCII 3.0
`.vtk` particle/field files and a standalone HTML report, and verifies all outputs.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True

import dataclasses
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _path in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from studio_sdk import (
    export_cells_vtk,
    export_field_vtk,
    export_html_report,
    load_preset,
    run_scenario,
)


def main() -> None:
    t0 = time.perf_counter()

    base_cfg = load_preset("spheroid_3d_compact")
    cfg = dataclasses.replace(base_cfg, n_steps=6, n_cells=320, G=24)

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        result = run_scenario(cfg, out_dir, fast_mode=True)

        cells_vtk = export_cells_vtk(
            out_dir / "cells.vtk",
            result.final_coords_3d,
            result.final_point_scalars,
        )
        field_vtk = export_field_vtk(
            out_dir / "oxygen_field.vtk",
            result.final_c_grid,
            result.domain_L,
            field_name="oxygen",
        )
        html_report = export_html_report(result, out_dir / "report.html")

        expected_files = [
            out_dir / "summary.json",
            out_dir / "timeseries.csv",
            out_dir / "final_cells.csv",
            out_dir / "snapshots.npz",
            cells_vtk,
            field_vtk,
            html_report,
        ]
        sizes = {}
        for fpath in expected_files:
            assert fpath.is_file(), f"Missing expected artifact: {fpath.name}"
            size_b = fpath.stat().st_size
            assert size_b > 0, f"Empty artifact generated: {fpath.name}"
            sizes[fpath.name] = size_b

        for vtk_path in (cells_vtk, field_vtk):
            first_line = vtk_path.read_text(encoding="utf-8").splitlines()[0].strip()
            assert first_line == "# vtk DataFile Version 3.0", (
                f"Unexpected VTK header in {vtk_path.name}: {first_line!r}"
            )

        assert result.max_R_cons == 0.0, f"Expected R_cons == 0.0, got {result.max_R_cons}"
        assert result.physics_lock_passed, "Physics lock failed"

    elapsed = time.perf_counter() - t0
    metrics = result.summary["final_metrics"]
    print("=== TAN-Cell 02: Studio SDK & ParaView VTK Export ===")
    print(f"Scenario      : {result.scenario_name} (backend={result.backend}, fast_mode={result.fast_mode})")
    print(f"Steps / Cells : {result.n_steps} steps | final n_active={metrics['n_active']}")
    print(f"Physics lock  : passed={result.physics_lock_passed} | R_cons={result.max_R_cons:.1f} | trusted={result.trusted}")
    print("Verified artifacts:")
    for name, size_b in sizes.items():
        tag = " [VTK 3.0]" if name.endswith(".vtk") else ""
        print(f"  - {name:<18} {size_b:>8} B{tag}")
    print(f"Elapsed       : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
