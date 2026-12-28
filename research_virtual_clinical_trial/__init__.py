"""Capstone In-Silico Virtual Clinical Trial Package (`research_virtual_clinical_trial/`).

Exports cohort generation, physics-locked multi-organ digital twin simulator,
conservation residual auditing, < 3 KB cell model footprint accounting, and
unconstrained surrogate comparison baseline.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from .cohort_generator import (
    VirtualPatient,
    generate_virtual_cohort,
    load_cohort_manifest,
    save_cohort_manifest,
)
from .digital_twin_engine import (
    ARM_A,
    ARM_B,
    ARM_C,
    DEFAULT_TWIN_PH_FLOOR,
    TRIAL_ARMS,
    DigitalTwinOutcome,
    PhysicsLockedDigitalTwin,
    TreatmentProtocol,
    UnconstrainedSurrogatePlanner,
    compute_twin_conservation_residual,
    get_cell_model_footprint_bytes,
)

__all__ = [
    "VirtualPatient",
    "generate_virtual_cohort",
    "save_cohort_manifest",
    "load_cohort_manifest",
    "ARM_A",
    "ARM_B",
    "ARM_C",
    "TRIAL_ARMS",
    "DEFAULT_TWIN_PH_FLOOR",
    "TreatmentProtocol",
    "DigitalTwinOutcome",
    "PhysicsLockedDigitalTwin",
    "UnconstrainedSurrogatePlanner",
    "compute_twin_conservation_residual",
    "get_cell_model_footprint_bytes",
]
