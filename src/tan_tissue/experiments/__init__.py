"""Verification matrix experiment runners for TAN-Cell (Steps 1–4)."""

from __future__ import annotations

from .step1_ablation import run_step1_ablation
from .step2_generalization import run_step2_generalization

__all__ = [
    "run_step1_ablation",
    "run_step2_generalization",
]

try:
    from .step3_wetlab import run_step3_wetlab

    __all__.append("run_step3_wetlab")
except ImportError:
    pass

try:
    from .step4_scaling import run_step4_scaling

    __all__.append("run_step4_scaling")
except ImportError:
    pass
