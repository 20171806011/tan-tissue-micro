#!/usr/bin/env python3
"""1M-Cell SoA Engine Smoke (N=50,000) & Studio SDK Warburg Parameter Sweep.

Runs two fast (< 10s total) verification demos:
  1. Instantiates `research_million_cell_scale.soa_m3_engine.MillionCellTissueEngine`
     at `n_cells=50000`, warms up Numba kernels, runs 4 coupled macro-steps,
     reports throughput (`M cells/s`) and array footprint (`MiB`), and asserts
     `R_cons == 0.0`.
  2. Executes a 2-point `studio_sdk.run_sweep` over `warburg_acidosis_alkalization`
     (`alkalization=[0, 1]`, `fast_mode=True`) inside a `TemporaryDirectory`,
     verifying `sweep_results.csv`, `sweep_summary.json`, `sweep_report.html`,
     `max_R_cons == 0.0`, and `all_physics_lock_passed is True`.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True

import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _path in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from research_million_cell_scale.soa_m3_engine import MillionCellTissueEngine
import studio_sdk


def main() -> None:
    t0 = time.perf_counter()

    # 1. Fast live smoke of the float32 SoA Numba tissue engine (N = 50,000 cells)
    n_cells = 50000
    n_steps = 4
    engine = MillionCellTissueEngine(n_cells=n_cells)
    engine.warmup()
    engine.init_spheroid(seed=0)

    t_sim0 = time.perf_counter()
    for _ in range(n_steps):
        engine.step(c_ext=1.0, p_ext=0.0)
    t_sim = max(time.perf_counter() - t_sim0, 1e-9)

    cons = engine.compute_conservation_residual()
    r_cons = float(cons["R_cons"])
    assert r_cons == 0.0, f"Expected R_cons == 0.0, got {r_cons}"

    array_mib = engine.get_array_memory_mb()
    throughput_m_cells_s = (n_cells * n_steps) / (t_sim * 1_000_000.0)

    # 2. Fast 2-point Studio SDK Warburg parameter sweep in an isolated temp directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        sweep_summary = studio_sdk.run_sweep(
            preset="warburg_acidosis_alkalization",
            params={"alkalization": [0, 1]},
            out_dir=out_dir,
            fast_mode=True,
        )

        required_files = [
            out_dir / "sweep_results.csv",
            out_dir / "sweep_summary.json",
            out_dir / "sweep_report.html",
        ]
        sizes = {}
        for fpath in required_files:
            assert fpath.is_file(), f"Missing expected sweep artifact: {fpath.name}"
            size_b = fpath.stat().st_size
            assert size_b > 0, f"Empty sweep artifact: {fpath.name}"
            sizes[fpath.name] = size_b

        max_sweep_r_cons = float(sweep_summary["max_R_cons"])
        assert max_sweep_r_cons == 0.0, f"Sweep R_cons breached: {max_sweep_r_cons}"
        assert sweep_summary["all_physics_lock_passed"] is True, (
            "Expected all_physics_lock_passed is True"
        )
        n_runs = int(sweep_summary["n_runs"])
        n_feasible = int(sweep_summary["n_feasible"])

    elapsed = time.perf_counter() - t0
    print("=== TAN-Cell 05: 1M-Cell SoA Smoke & Warburg Parameter Sweep ===")
    print(
        f"SoA Engine    : n_cells={n_cells}, steps={n_steps}, "
        f"throughput={throughput_m_cells_s:.2f} M cells/s, "
        f"array_mem={array_mib:.2f} MiB, R_cons={r_cons:.1f}"
    )
    print(
        f"Warburg Sweep : preset=warburg_acidosis_alkalization, runs={n_feasible}/{n_runs}, "
        f"all_physics_lock_passed=True, R_cons={max_sweep_r_cons:.1f}"
    )
    print(
        f"Sweep Outputs : sweep_results.csv ({sizes['sweep_results.csv']} B), "
        f"sweep_summary.json ({sizes['sweep_summary.json']} B), "
        f"sweep_report.html ({sizes['sweep_report.html']} B)"
    )
    print(f"Elapsed       : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
