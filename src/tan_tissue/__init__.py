"""TAN-Cell multicellular tissue simulation package."""

from __future__ import annotations

import os

# Avoid Windows OpenMP dual-runtime clash (libiomp5md.dll) between PyTorch and Numba
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "1.0.0"

from tan_tissue.accounting import (
    A100_80GB_SPEC,
    RTX_4090_SPEC,
    HardwareSpec,
    compute_1m_accounting,
)
from tan_tissue.config import SimConfig
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    M3NumpyWeights,
    extract_m3_numpy_weights,
    hard_tan_step,
)
from tan_tissue.mechanics import compute_soft_forces, init_spheroid_disk
from tan_tissue.models import (
    M0MarkovMLP,
    M1OverparamMLP,
    M2NoMetricTAN,
    M3TANCell,
    build_model,
    count_parameters,
)
from tan_tissue.pde import ReactionDiffusionPDE2D, cic_gather, cic_gradient, cic_splat
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.trust_diagnostics import (
    SensoryManifoldReference,
    TriModalTrustMonitor,
    TrustReport,
    compute_collision_jacobian,
    compute_conservation_residual,
    compute_ensemble_disagreement,
    compute_latent_bound_Bz,
    compute_ood_diagnostics,
    compute_sensory_mahalanobis,
    fit_sensory_manifold,
)

__all__ = [
    "__version__",
    "SimConfig",
    "ReactionDiffusionPDE2D",
    "cic_gather",
    "cic_gradient",
    "cic_splat",
    "compute_soft_forces",
    "init_spheroid_disk",
    "SoftState",
    "SoftTissueSimulator",
    "M3TANCell",
    "M2NoMetricTAN",
    "M0MarkovMLP",
    "M1OverparamMLP",
    "build_model",
    "count_parameters",
    "HardDiscreteSimulator",
    "M3NumpyWeights",
    "extract_m3_numpy_weights",
    "hard_tan_step",
    "HardwareSpec",
    "A100_80GB_SPEC",
    "RTX_4090_SPEC",
    "compute_1m_accounting",
    "TrustReport",
    "TriModalTrustMonitor",
    "SensoryManifoldReference",
    "compute_conservation_residual",
    "compute_latent_bound_Bz",
    "fit_sensory_manifold",
    "compute_sensory_mahalanobis",
    "compute_collision_jacobian",
    "compute_ood_diagnostics",
    "compute_ensemble_disagreement",
]
