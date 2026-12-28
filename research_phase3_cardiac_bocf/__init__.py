"""Phase 3b isolated package for Multi-Scale Cardiac Electro-Mechanics (4V BOCF + CardiacTANCell)."""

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
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from bocf_ep_solver import (
    AnisotropicCSRGraph,
    BOCFParams,
    BrickTiledCSR,
    DEFAULT_BOCF_PARAMS,
    bocf_ionic_step_scalar,
    build_16_brick_csr,
    build_anisotropic_myofibril_csr,
    compute_apd90,
    compute_apd90_with_status,
    compute_cardiac_l2_brick_accounting,
    compute_n_diff_sub,
    compute_reentry_metrics,
    detect_ead,
    measure_anisotropic_cv,
    resolve_tile_k_halo,
    run_bocf_0d_burst,
    run_bocf_0d_pacing,
    run_tiled16_bocf_csr,
    run_untiled_bocf_csr,
    verify_laplacian_invariants,
)

__all__ = [
    "BOCFParams",
    "DEFAULT_BOCF_PARAMS",
    "bocf_ionic_step_scalar",
    "run_bocf_0d_pacing",
    "run_bocf_0d_burst",
    "AnisotropicCSRGraph",
    "build_anisotropic_myofibril_csr",
    "verify_laplacian_invariants",
    "compute_n_diff_sub",
    "resolve_tile_k_halo",
    "run_untiled_bocf_csr",
    "BrickTiledCSR",
    "build_16_brick_csr",
    "run_tiled16_bocf_csr",
    "compute_cardiac_l2_brick_accounting",
    "compute_apd90_with_status",
    "compute_apd90",
    "detect_ead",
    "measure_anisotropic_cv",
    "compute_reentry_metrics",
]

try:
    from cardiac_tan_model import (
        CardiacTANCell,
        CoupledCardiacSimulator,
        compute_cardiac_conservation_residual,
        run_coupled_macro_micro_rollout,
    )

    __all__.extend(
        [
            "CardiacTANCell",
            "CoupledCardiacSimulator",
            "compute_cardiac_conservation_residual",
            "run_coupled_macro_micro_rollout",
        ]
    )
except ImportError:
    pass
