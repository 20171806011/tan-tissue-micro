"""Spatial transcriptomics bridge for 10x Visium and MERFISH workflows."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

# Windows OpenMP / Numba safety guards MUST be applied before importing torch/numba.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"

for _path in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from .schema_io import (  # noqa: E402
    CANONICAL_GENES,
    GENE_PANELS,
    SpatialTissueDataset,
    _sanitize_text,
    ensure_sample_data,
    export_spatial_dataset,
    from_anndata,
    generate_benchmark_merfish_tme,
    generate_benchmark_visium_slice,
    load_bundle_dir,
    load_merfish_dir,
    load_spatial_dataset,
    load_visium_dir,
    sanitize_text,
)

_LAZY_SUBMODULES: Dict[str, Tuple[str, str]] = {
    # M2: biophysical_mapper
    "BiophysicalState": ("biophysical_mapper", "BiophysicalState"),
    "compute_module_scores": ("biophysical_mapper", "compute_module_scores"),
    "map_spatial_to_biophysical": ("biophysical_mapper", "map_spatial_to_biophysical"),
    # M3: counterfactual_predictor
    "ARM_NAMES": ("counterfactual_predictor", "ARM_NAMES"),
    "CalibratedSliceParams": ("counterfactual_predictor", "CalibratedSliceParams"),
    "CounterfactualArmResult": ("counterfactual_predictor", "CounterfactualArmResult"),
    "CounterfactualResult": ("counterfactual_predictor", "CounterfactualResult"),
    "SpatialCounterfactualEngine": ("counterfactual_predictor", "SpatialCounterfactualEngine"),
    "calibrate_biophysical_params": ("counterfactual_predictor", "calibrate_biophysical_params"),
    "export_html_report": ("counterfactual_predictor", "export_html_report"),
    "export_vtk_polydata": ("counterfactual_predictor", "export_vtk_polydata"),
}

_EAGER_EXPORTS = [
    "CANONICAL_GENES",
    "GENE_PANELS",
    "SpatialTissueDataset",
    "_sanitize_text",
    "sanitize_text",
    "ensure_sample_data",
    "export_spatial_dataset",
    "from_anndata",
    "generate_benchmark_merfish_tme",
    "generate_benchmark_visium_slice",
    "load_bundle_dir",
    "load_merfish_dir",
    "load_spatial_dataset",
    "load_visium_dir",
]

__all__ = [*_EAGER_EXPORTS, *_LAZY_SUBMODULES.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module_name, attr_name = _LAZY_SUBMODULES[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
