"""Foundation-Model Teacher -> Physics-Locked TAN-Cell Student Distillation & Tri-Modal Active Learning."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")

from .distill_models import (
    DEFAULT_SCALE_FLOORS,
    MACRO_KEYS,
    BiopsyCohortOracle,
    BiopsyPatient,
    ColdStartM3,
    FMTeacherToTANStudent,
    PatientGroundTruthMicroModel,
    StaticFMDirectPredictor,
    compute_channel_scales,
    compute_phys_viol_gap,
    compute_trajectory_nrmse,
    evaluate_tan_model_on_patient,
    fit_static_fm_predictor,
    make_sim_config,
    train_cold_start_m3,
    train_fm_distilled_student,
    verify_teacher_distillation_physics_locks,
)
from .active_learning_loop import (
    STRATEGIES,
    compare_two_groups,
    run_active_learning_benchmark,
    summarize_array,
)

__all__ = [
    "MACRO_KEYS",
    "DEFAULT_SCALE_FLOORS",
    "STRATEGIES",
    "BiopsyPatient",
    "PatientGroundTruthMicroModel",
    "BiopsyCohortOracle",
    "StaticFMDirectPredictor",
    "FMTeacherToTANStudent",
    "ColdStartM3",
    "make_sim_config",
    "compute_channel_scales",
    "compute_trajectory_nrmse",
    "compute_phys_viol_gap",
    "fit_static_fm_predictor",
    "train_fm_distilled_student",
    "train_cold_start_m3",
    "evaluate_tan_model_on_patient",
    "verify_teacher_distillation_physics_locks",
    "compare_two_groups",
    "summarize_array",
    "run_active_learning_benchmark",
]
