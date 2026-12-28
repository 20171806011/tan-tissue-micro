"""1,000,000-cell physics-locked TAN tissue engine & GPU kernel suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .soa_m3_engine import (  # noqa: E402
    WEIGHT_LAYOUT,
    FrozenM3Weights,
    MillionCellTissueEngine,
    build_cell_list_numba,
    cic_splat_numba,
    compute_crowding_and_forces_numba,
    compute_grad_c_numba,
    extract_frozen_m3_weights,
    step_m3_coupled_soa_numba,
    step_m3_soa_numba,
    step_pde_patankar_imex_numba,
    update_biomass_debris_numba,
    update_positions_numba,
    verify_pytorch_parity,
)

__all__ = [
    "WEIGHT_LAYOUT",
    "FrozenM3Weights",
    "MillionCellTissueEngine",
    "build_cell_list_numba",
    "cic_splat_numba",
    "compute_crowding_and_forces_numba",
    "compute_grad_c_numba",
    "extract_frozen_m3_weights",
    "step_m3_coupled_soa_numba",
    "step_m3_soa_numba",
    "step_pde_patankar_imex_numba",
    "update_biomass_debris_numba",
    "update_positions_numba",
    "verify_pytorch_parity",
]
