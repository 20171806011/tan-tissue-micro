"""Spatial Clonal Evolution, Competitive Release & Physics-Locked Adaptive Therapy.

Exports the public API of ``research_evolutionary_resistance.evolution_tan_model``.
"""

from .evolution_tan_model import (
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_O2_CAP,
    DEFAULT_WINDOW_SIZE,
    VALID_CONTROLLERS,
    ClonalEvolutionTANCell,
    EvolutionNumpyWeights,
    EvolutionSimConfig,
    EvolutionTissueState,
    SpatialEvolutionSimulator,
    UnconstrainedEvolutionBaseline,
    compute_evolution_conservation_residual,
    count_parameters,
    extract_evolution_numpy_weights,
    forward_step_numpy,
    latent_bound_Bz,
    parameter_breakdown,
    verify_pytorch_numba_parity,
)

__all__ = [
    "DEFAULT_V_O2_CAP",
    "DEFAULT_R_PROL_CAP",
    "DEFAULT_R_DEATH_CAP",
    "DEFAULT_CHI_CAP",
    "DEFAULT_WINDOW_SIZE",
    "VALID_CONTROLLERS",
    "EvolutionSimConfig",
    "ClonalEvolutionTANCell",
    "UnconstrainedEvolutionBaseline",
    "EvolutionNumpyWeights",
    "EvolutionTissueState",
    "SpatialEvolutionSimulator",
    "count_parameters",
    "parameter_breakdown",
    "latent_bound_Bz",
    "extract_evolution_numpy_weights",
    "forward_step_numpy",
    "verify_pytorch_numba_parity",
    "compute_evolution_conservation_residual",
]
