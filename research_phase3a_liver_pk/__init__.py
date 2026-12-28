"""Frontier Research Phase 3a: Hepatic Lobule 3-Zone Metabolic Zonation & Systemic PBPK."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from research_phase3a_liver_pk.lobule_multiorgan_sim import (
    ADRSolveResult,
    HexagonalLobuleSim,
    LobuleConfig,
    LobuleGeometry,
    MultiOrganConfig,
    MultiOrganLiverPKSimulator,
    assemble_masked_adr_m_matrix,
    assign_zones_from_xi,
    check_m_matrix_properties,
    cic_gather_masked,
    cic_gradient_norm_masked,
    cic_splat_masked,
    compute_darcy_potential_and_velocity,
    compute_lobule_geometry,
    compute_local_crowding,
    compute_porto_central_xi,
    is_inside_hexagon,
    patankar_biomass_step,
    seed_hepatocytes_in_hexagon,
    solve_masked_adr_m_matrix,
)
from research_phase3a_liver_pk.pbpk_liver_model import (
    DEFAULT_E_CYP_CAP,
    DEFAULT_E_Z1_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_O2_CAP,
    DEFAULT_WINDOW_SIZE,
    PBPK_PARAM_SPECS,
    HepatocyteConfig,
    HepatocyteTANCell,
    MemorylessHepatocyteMLP,
    MonotonicDotTAN,
    PBPKConfig,
    SystemicPBPK,
    build_hepatocyte_model,
    compute_phase3a_conservation_residual,
    count_parameters,
    latent_bound_Bz,
    model_fp32_bytes,
    parameter_breakdown,
)

__all__ = [
    "DEFAULT_V_O2_CAP",
    "DEFAULT_E_Z1_CAP",
    "DEFAULT_E_CYP_CAP",
    "DEFAULT_R_DEATH_CAP",
    "DEFAULT_R_PROL_CAP",
    "DEFAULT_WINDOW_SIZE",
    "PBPK_PARAM_SPECS",
    "PBPKConfig",
    "SystemicPBPK",
    "HepatocyteConfig",
    "HepatocyteTANCell",
    "MonotonicDotTAN",
    "MemorylessHepatocyteMLP",
    "build_hepatocyte_model",
    "count_parameters",
    "model_fp32_bytes",
    "latent_bound_Bz",
    "parameter_breakdown",
    "compute_phase3a_conservation_residual",
    "LobuleConfig",
    "LobuleGeometry",
    "ADRSolveResult",
    "MultiOrganConfig",
    "is_inside_hexagon",
    "compute_porto_central_xi",
    "assign_zones_from_xi",
    "compute_darcy_potential_and_velocity",
    "compute_lobule_geometry",
    "check_m_matrix_properties",
    "assemble_masked_adr_m_matrix",
    "solve_masked_adr_m_matrix",
    "cic_gather_masked",
    "cic_gradient_norm_masked",
    "cic_splat_masked",
    "compute_local_crowding",
    "patankar_biomass_step",
    "seed_hepatocytes_in_hexagon",
    "HexagonalLobuleSim",
    "MultiOrganLiverPKSimulator",
]
