"""studio_sdk — Declarative Scenario Engine, Guards & ParaView/HTML Exporters."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_repo_paths() -> None:
    try:
        import tan_tissue  # noqa: F401
    except ModuleNotFoundError:
        src_dir = str(_REPO_ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
    try:
        import immune_tme_demo  # noqa: F401
    except ModuleNotFoundError:
        root_dir = str(_REPO_ROOT)
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)


_bootstrap_repo_paths()

__version__ = "2.0.0"

from .exporters import export_cells_vtk, export_field_vtk, export_html_report, export_run_vtk
from .presets import PRESET_NAMES, get_preset_path, list_presets, load_preset
from .runner import RunResult, run_scenario
from .scenario import (
    ScenarioConfig,
    ScheduledEvent,
    load_scenario,
    parse_yaml_subset,
    save_scenario,
)
from .sweep import load_sweep_spec, parse_param_overrides, run_sweep

__all__ = [
    "__version__",
    "PRESET_NAMES",
    "ScenarioConfig",
    "ScheduledEvent",
    "load_scenario",
    "save_scenario",
    "parse_yaml_subset",
    "list_presets",
    "load_preset",
    "get_preset_path",
    "RunResult",
    "run_scenario",
    "export_cells_vtk",
    "export_field_vtk",
    "export_html_report",
    "export_run_vtk",
    "run_sweep",
    "load_sweep_spec",
    "parse_param_overrides",
]
