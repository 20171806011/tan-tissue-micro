"""Heterogeneous 4-Cell-Type Tumor-Immune Microenvironment (iTME) Prototype."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _ensure_tan_tissue_importable() -> None:
    try:
        import tan_tissue  # noqa: F401
    except ModuleNotFoundError:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)


_ensure_tan_tissue_importable()

from .film_tan_model import (
    CAF,
    CD8_TCELL,
    CELL_TYPE_NAMES,
    DEFAULT_R_KILL_CAP,
    FILM_DIM,
    MACROPHAGE,
    NUM_CELL_TYPES,
    TUMOR,
    CellType,
    FiLMNumpyWeights,
    FiLMTANCell,
    extract_film_numpy_weights,
    film_tan_step_into,
    film_tan_step_numba,
)

# Milestone 2 exports (gracefully deferred until tme_sim.py is created)
try:
    from .tme_sim import (
        TMERegimeConfig,
        TMESimulator,
        TMEState,
        benchmark_tme_throughput,
        compute_tme_conservation,
        compute_tme_metrics,
        get_regime_config,
        run_tme_regime,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ("immune_tme_demo.tme_sim", "tme_sim"):
        raise


__all__ = [
    "TUMOR",
    "CD8_TCELL",
    "MACROPHAGE",
    "CAF",
    "NUM_CELL_TYPES",
    "FILM_DIM",
    "CELL_TYPE_NAMES",
    "DEFAULT_R_KILL_CAP",
    "CellType",
    "FiLMTANCell",
    "FiLMNumpyWeights",
    "extract_film_numpy_weights",
    "film_tan_step_into",
    "film_tan_step_numba",
    "TMERegimeConfig",
    "TMEState",
    "TMESimulator",
    "get_regime_config",
    "run_tme_regime",
    "compute_tme_metrics",
    "compute_tme_conservation",
    "benchmark_tme_throughput",
]
