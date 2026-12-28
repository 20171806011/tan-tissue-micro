"""Phase 2 / Phase 3a isolated package for 3D Nematic ECM Q-Tensor & High-Peclet Advection."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_PKG_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ecm_q_tensor import (
    DEFAULT_ALPHA_GUID_CAP,
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_ECM_DEP_CAP,
    DEFAULT_R_MMP_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_MAX_CAP,
    ECMVascularTANCell,
    compare_naive_vector_vs_q_tensor,
    compute_mobility_tensor,
    compute_order_and_director,
    compute_phase2_conservation_residual,
    gather_ecm_q_tensor_3d,
    q5_to_matrix,
    splat_ecm_q_tensor_3d,
    unit_vec_to_q5,
)

__all__ = [
    "DEFAULT_V_MAX_CAP",
    "DEFAULT_R_PROL_CAP",
    "DEFAULT_R_DEATH_CAP",
    "DEFAULT_CHI_CAP",
    "DEFAULT_ALPHA_GUID_CAP",
    "DEFAULT_R_MMP_CAP",
    "DEFAULT_R_ECM_DEP_CAP",
    "unit_vec_to_q5",
    "q5_to_matrix",
    "compute_order_and_director",
    "compute_mobility_tensor",
    "splat_ecm_q_tensor_3d",
    "gather_ecm_q_tensor_3d",
    "compare_naive_vector_vs_q_tensor",
    "ECMVascularTANCell",
    "compute_phase2_conservation_residual",
]
