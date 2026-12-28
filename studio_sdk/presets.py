"""Built-in biophysical scenario presets for studio_sdk."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from .scenario import ScenarioConfig, load_scenario

PRESET_NAMES: Tuple[str, ...] = (
    "spheroid_2d_healing",
    "spheroid_3d_compact",
    "immune_tme_cold_to_hot",
    "pulsed_chemo_trust_gated",
    "monolayer_scratch_pc3",
    "immune_tme_intervention",
    "warburg_acidosis_alkalization",
    "cardiac_herg_proarrhythmia",
    "million_cell_soa_fast",
)

_PRESETS_DIR = Path(__file__).resolve().parent / "presets"


def get_preset_path(name: str) -> Path:
    """Return the path to a built-in preset JSON file, or raise ValueError if unknown."""
    if not isinstance(name, str) or name not in PRESET_NAMES:
        raise ValueError(f"Unknown preset {name!r}; available presets: {', '.join(PRESET_NAMES)}")
    return _PRESETS_DIR / f"{name}.json"


def load_preset(name: str) -> ScenarioConfig:
    """Load and validate a built-in preset by name."""
    return load_scenario(get_preset_path(name))


def list_presets() -> List[Dict[str, Any]]:
    """Return metadata for all built-in presets using relative repository paths."""
    entries: List[Dict[str, Any]] = []
    for name in PRESET_NAMES:
        cfg = load_preset(name)
        entries.append(
            {
                "name": cfg.name,
                "backend": cfg.backend,
                "description": cfg.description,
                "file": f"studio_sdk/presets/{name}.json",
            }
        )
    return entries
