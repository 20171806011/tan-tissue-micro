"""Declarative scenario configuration, guardrail validation, and JSON/YAML I/O."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

DEFAULT_CHECKPOINT_REL = "results/checkpoints/step1_M3_best.pt"
_REPO_ROOT = Path(__file__).resolve().parents[1]
_UNSET: Any = object()

VALID_BACKENDS: Tuple[str, ...] = (
    "2d_m3",
    "3d_m3",
    "immune_tme_4type",
    "immune_tme",
    "warburg_metabolism",
    "cardiac_bocf",
    "million_cell_soa",
)
VALID_INIT_MODES: Tuple[str, ...] = (
    "disk",
    "spheroid_3d",
    "scratch",
    "tme_4type",
    "immune_tme",
    "warburg_spheroid",
    "cardiac_tissue",
    "soa_disk",
)
VALID_MODEL_NAMES: Tuple[str, ...] = (
    "M3",
    "FiLMTAN",
    "MetabolicPKTAN",
    "CardiacTAN",
)
VALID_EVENT_TYPES: Tuple[str, ...] = (
    "drug_pulse",
    "hypoxia_step",
    "wedge_cut",
    "stromal_intervention",
    "alkalization_note",
)

_V2_MODE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "immune_tme": {
        "init_mode": "tme_4type",
        "model_name": "FiLMTAN",
        "checkpoint_path": None,
    },
    "warburg_metabolism": {
        "init_mode": "warburg_spheroid",
        "model_name": "MetabolicPKTAN",
        "checkpoint_path": None,
    },
    "cardiac_bocf": {
        "init_mode": "cardiac_tissue",
        "model_name": "CardiacTAN",
        "checkpoint_path": None,
    },
    "million_cell_soa": {
        "init_mode": "soa_disk",
        "model_name": "M3",
        "checkpoint_path": DEFAULT_CHECKPOINT_REL,
    },
}

_TME_VALID_REGIMES = {
    "hot_tme",
    "hot_inflamed",
    "cold_tme",
    "cold_excluded",
    "stromal_intervention",
    "intervention",
}

_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_YAML_ALT_NUM_RE = re.compile(
    r"^[+-]?(?:0[xXbBoO][0-9A-Fa-f_]+|(?:[0-9][0-9_]*\.[0-9_]*|\.[0-9_]+|[0-9][0-9_]*)(?:[eE][+-]?[0-9_]+)?)$"
)
_YAML_SPECIAL_LITERALS = {
    "true",
    "false",
    "null",
    "~",
    "yes",
    "no",
    "on",
    "off",
    ".nan",
    ".inf",
    "+.inf",
    "-.inf",
}
_YAML_SPECIAL_CHARS = set(":#{}[],&*?|->=<!%@`\"'\n\r\t\\")


def _require_int(
    value: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (bool is not allowed), got {value!r}")
    ival = int(value)
    if min_val is not None and ival < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {ival}")
    if max_val is not None and ival > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {ival}")
    return ival


def _require_float(
    value: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    inclusive_min: bool = True,
    max_val: Optional[float] = None,
    inclusive_max: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number (bool is not allowed), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if inclusive_min and fval < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {fval}")
        if not inclusive_min and fval <= min_val:
            raise ValueError(f"{name} must be > {min_val}, got {fval}")
    if max_val is not None:
        if inclusive_max and fval > max_val:
            raise ValueError(f"{name} must be <= {max_val}, got {fval}")
        if not inclusive_max and fval >= max_val:
            raise ValueError(f"{name} must be < {max_val}, got {fval}")
    return fval


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return bool(value)


def sanitize_rel_path(path_value: Optional[Union[str, Path]]) -> Optional[str]:
    """Return a clean relative POSIX path without drive letters or user home directories."""
    if path_value is None:
        return None
    raw = str(path_value).strip()
    if not raw:
        return "."
    norm = raw.replace("\\", "/")
    if norm == DEFAULT_CHECKPOINT_REL or norm.endswith("/" + DEFAULT_CHECKPOINT_REL):
        return DEFAULT_CHECKPOINT_REL
    if re.match(r"^[A-Za-z]:/", norm) or norm.startswith("/"):
        return Path(norm).name or "."
    return norm


def locate_checkpoint_file(raw_path: str) -> Optional[Path]:
    """Locate a checkpoint file relative to CWD first, then repository root."""
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    if not cand.is_absolute():
        repo_cand = _REPO_ROOT / cand
        if repo_cand.is_file():
            return repo_cand
    return None


@dataclass
class ScheduledEvent:
    """Timed perturbation or annotation applied during simulation rollout."""

    step: int
    event_type: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.params is None:
            self.params = {}
        if not isinstance(self.params, dict):
            raise ValueError(f"ScheduledEvent.params must be a dict, got {type(self.params).__name__}")

    def validate(self, *, backend: str, n_steps: int) -> None:
        step = _require_int(self.step, "ScheduledEvent.step", min_val=0)
        if step >= n_steps:
            raise ValueError(
                f"ScheduledEvent.step={step} is out of range for n_steps={n_steps} (must satisfy 0 <= step < n_steps)"
            )
        if not isinstance(self.event_type, str) or self.event_type not in VALID_EVENT_TYPES:
            raise ValueError(
                f"Unknown event_type {self.event_type!r}; expected one of {VALID_EVENT_TYPES}"
            )
        if not isinstance(self.params, dict):
            raise ValueError("ScheduledEvent.params must be a dict")

        p = self.params
        etype = self.event_type

        if etype == "drug_pulse":
            if backend not in {"2d_m3", "3d_m3", "million_cell_soa"}:
                raise ValueError(
                    f"Event 'drug_pulse' is incompatible with backend {backend!r}; allowed on {{'2d_m3', '3d_m3', 'million_cell_soa'}}"
                )
            if "p_ext" not in p:
                raise ValueError("Event 'drug_pulse' requires 'p_ext' in params")
            _require_float(p["p_ext"], "drug_pulse.params['p_ext']", min_val=0.0, inclusive_min=True)
            if "c_ext" in p:
                _require_float(p["c_ext"], "drug_pulse.params['c_ext']", min_val=0.0, inclusive_min=True)
            if "duration_steps" in p:
                _require_int(p["duration_steps"], "drug_pulse.params['duration_steps']", min_val=1)

        elif etype == "hypoxia_step":
            if backend == "cardiac_bocf":
                raise ValueError(
                    f"Event 'hypoxia_step' is incompatible with backend {backend!r}"
                )
            if "c_ext" not in p:
                raise ValueError("Event 'hypoxia_step' requires 'c_ext' in params")
            _require_float(p["c_ext"], "hypoxia_step.params['c_ext']", min_val=0.0, inclusive_min=True)
            if "duration_steps" in p:
                _require_int(p["duration_steps"], "hypoxia_step.params['duration_steps']", min_val=1)

        elif etype == "wedge_cut":
            if backend not in {"2d_m3", "3d_m3"}:
                raise ValueError(
                    f"Event 'wedge_cut' is incompatible with backend {backend!r}; allowed on {{'2d_m3', '3d_m3'}}"
                )
            if "theta_min" in p:
                _require_float(
                    p["theta_min"],
                    "wedge_cut.params['theta_min']",
                    min_val=-math.pi,
                    inclusive_min=True,
                    max_val=math.pi,
                    inclusive_max=True,
                )
            if "theta_max" in p:
                _require_float(
                    p["theta_max"],
                    "wedge_cut.params['theta_max']",
                    min_val=-math.pi,
                    inclusive_min=True,
                    max_val=math.pi,
                    inclusive_max=True,
                )

        elif etype == "stromal_intervention":
            if backend not in {"immune_tme_4type", "immune_tme"}:
                raise ValueError(
                    f"Event 'stromal_intervention' is only valid on immune TME backends, got {backend!r}"
                )
            for key in (
                "chemokine_secretion_scale",
                "caf_barrier_strength",
                "caf_rep_extra",
                "killing_boost",
            ):
                if key in p:
                    _require_float(p[key], f"stromal_intervention.params[{key!r}]", min_val=0.0, inclusive_min=True)

        elif etype == "alkalization_note":
            if "note" in p and not isinstance(p["note"], str):
                raise ValueError("alkalization_note.params['note'] must be a string")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "event_type": str(self.event_type),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScheduledEvent:
        if not isinstance(data, Mapping):
            raise ValueError(f"ScheduledEvent entry must be a mapping, got {type(data).__name__}")
        if "step" not in data or "event_type" not in data:
            raise ValueError("ScheduledEvent entry must define 'step' and 'event_type'")
        raw_params = data.get("params", {})
        if raw_params is None:
            raw_params = {}
        if not isinstance(raw_params, Mapping):
            raise ValueError("ScheduledEvent 'params' must be a mapping")
        return cls(
            step=data["step"],
            event_type=data["event_type"],
            params=dict(raw_params),
        )


@dataclass(init=False)
class ScenarioConfig:
    """Declarative tissue simulation scenario configuration with physical guardrails."""

    name: str = "custom_scenario"
    description: str = ""
    backend: str = "2d_m3"
    mode: Optional[str] = None
    L: float = 1.2
    G: int = 64
    dt: float = 0.25
    M_pde: int = 4
    K_rb: int = 12
    M_mech: int = 5
    latent_integrator: str = "exp_euler"
    lambda_max: Optional[float] = 4.0
    n_steps: int = 30
    seed: int = 20261226
    c_ext: float = 1.0
    p_ext: float = 0.0
    rho_seal: float = 120.0
    r_eq: float = 0.035
    r_cut: float = 0.055
    w_init: float = 0.65
    l0_um: float = 550.0
    init_mode: str = "disk"
    n_cells: int = 256
    init_radius: float = 0.35
    max_cells: int = 8192
    model_name: str = "M3"
    checkpoint_path: Optional[str] = DEFAULT_CHECKPOINT_REL
    enable_trust_monitor: bool = True
    tau_cons: float = 1e-6
    tau_ood: float = 3.0
    tau_ens: float = 0.25
    tme_params: Dict[str, Any] = field(default_factory=dict)
    scratch_params: Dict[str, Any] = field(default_factory=dict)
    metabolism_params: Dict[str, Any] = field(default_factory=dict)
    cardiac_params: Dict[str, Any] = field(default_factory=dict)
    soa_params: Dict[str, Any] = field(default_factory=dict)
    events: List[ScheduledEvent] = field(default_factory=list)

    def __init__(
        self,
        name: str = "custom_scenario",
        description: str = "",
        backend: Any = _UNSET,
        mode: Optional[str] = None,
        L: float = 1.2,
        G: int = 64,
        dt: float = 0.25,
        M_pde: int = 4,
        K_rb: int = 12,
        M_mech: int = 5,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = 4.0,
        n_steps: int = 30,
        seed: int = 20261226,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        rho_seal: float = 120.0,
        r_eq: float = 0.035,
        r_cut: float = 0.055,
        w_init: float = 0.65,
        l0_um: float = 550.0,
        init_mode: Any = _UNSET,
        n_cells: int = 256,
        init_radius: float = 0.35,
        max_cells: int = 8192,
        model_name: Any = _UNSET,
        checkpoint_path: Any = _UNSET,
        enable_trust_monitor: bool = True,
        tau_cons: float = 1e-6,
        tau_ood: float = 3.0,
        tau_ens: float = 0.25,
        tme_params: Optional[Dict[str, Any]] = None,
        scratch_params: Optional[Dict[str, Any]] = None,
        metabolism_params: Optional[Dict[str, Any]] = None,
        cardiac_params: Optional[Dict[str, Any]] = None,
        soa_params: Optional[Dict[str, Any]] = None,
        events: Optional[List[Any]] = None,
    ) -> None:
        if mode is not None:
            if not isinstance(mode, str):
                raise ValueError(f"ScenarioConfig.mode must be a string or None, got {mode!r}")
            if backend is _UNSET:
                resolved_backend = mode
            elif backend != mode:
                raise ValueError(
                    f"Conflicting backend ({backend!r}) and mode ({mode!r}); omit one or make them equal"
                )
            else:
                resolved_backend = backend
        else:
            resolved_backend = "2d_m3" if backend is _UNSET else backend

        mode_defaults = _V2_MODE_DEFAULTS.get(resolved_backend) if isinstance(resolved_backend, str) else None
        if mode_defaults is not None:
            resolved_init_mode = mode_defaults["init_mode"] if init_mode is _UNSET else init_mode
            resolved_model_name = mode_defaults["model_name"] if model_name is _UNSET else model_name
            resolved_checkpoint_path = (
                mode_defaults["checkpoint_path"] if checkpoint_path is _UNSET else checkpoint_path
            )
        else:
            resolved_init_mode = "disk" if init_mode is _UNSET else init_mode
            resolved_model_name = "M3" if model_name is _UNSET else model_name
            resolved_checkpoint_path = (
                DEFAULT_CHECKPOINT_REL if checkpoint_path is _UNSET else checkpoint_path
            )

        self.name = name
        self.description = description
        self.backend = resolved_backend
        self.mode = mode
        self.L = L
        self.G = G
        self.dt = dt
        self.M_pde = M_pde
        self.K_rb = K_rb
        self.M_mech = M_mech
        self.latent_integrator = latent_integrator
        self.lambda_max = lambda_max
        self.n_steps = n_steps
        self.seed = seed
        self.c_ext = c_ext
        self.p_ext = p_ext
        self.rho_seal = rho_seal
        self.r_eq = r_eq
        self.r_cut = r_cut
        self.w_init = w_init
        self.l0_um = l0_um
        self.init_mode = resolved_init_mode
        self.n_cells = n_cells
        self.init_radius = init_radius
        self.max_cells = max_cells
        self.model_name = resolved_model_name
        self.checkpoint_path = resolved_checkpoint_path
        self.enable_trust_monitor = enable_trust_monitor
        self.tau_cons = tau_cons
        self.tau_ood = tau_ood
        self.tau_ens = tau_ens
        self.tme_params = {} if tme_params is None else tme_params
        self.scratch_params = {} if scratch_params is None else scratch_params
        self.metabolism_params = {} if metabolism_params is None else metabolism_params
        self.cardiac_params = {} if cardiac_params is None else cardiac_params
        self.soa_params = {} if soa_params is None else soa_params
        self.events = [] if events is None else events
        self.__post_init__()

    def __post_init__(self) -> None:
        if self.tme_params is None:
            self.tme_params = {}
        if self.scratch_params is None:
            self.scratch_params = {}
        if self.metabolism_params is None:
            self.metabolism_params = {}
        if self.cardiac_params is None:
            self.cardiac_params = {}
        if self.soa_params is None:
            self.soa_params = {}
        if self.events is None:
            self.events = []
        if not isinstance(self.events, list):
            raise ValueError(f"events must be a list, got {type(self.events).__name__}")
        normalized_events: List[ScheduledEvent] = []
        for ev in self.events:
            if isinstance(ev, ScheduledEvent):
                normalized_events.append(ev)
            elif isinstance(ev, Mapping):
                normalized_events.append(ScheduledEvent.from_dict(ev))
            else:
                raise ValueError(f"Each event must be ScheduledEvent or mapping, got {type(ev).__name__}")
        self.events = normalized_events
        self.validate()

    def validate(self) -> None:
        """Enforce all biophysical, numerical, and structural guardrails."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ScenarioConfig.name must be a non-empty string")
        if not isinstance(self.description, str):
            raise ValueError("ScenarioConfig.description must be a string")

        if self.mode is not None:
            if not isinstance(self.mode, str) or self.mode not in VALID_BACKENDS:
                raise ValueError(f"Unknown mode {self.mode!r}; expected one of {VALID_BACKENDS}")
            if self.mode != self.backend:
                raise ValueError(f"Conflicting mode ({self.mode!r}) and backend ({self.backend!r})")

        if not isinstance(self.backend, str) or self.backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend {self.backend!r}; expected one of {VALID_BACKENDS}")
        if not isinstance(self.init_mode, str) or self.init_mode not in VALID_INIT_MODES:
            raise ValueError(f"Unknown init_mode {self.init_mode!r}; expected one of {VALID_INIT_MODES}")

        if self.backend == "3d_m3" and self.init_mode != "spheroid_3d":
            raise ValueError("Backend '3d_m3' requires init_mode == 'spheroid_3d'")
        if self.backend == "immune_tme_4type" and self.init_mode != "tme_4type":
            raise ValueError("Backend 'immune_tme_4type' requires init_mode == 'tme_4type'")
        if self.backend == "2d_m3" and self.init_mode not in {"disk", "scratch"}:
            raise ValueError("Backend '2d_m3' requires init_mode in {'disk', 'scratch'}")
        if self.backend == "immune_tme" and self.init_mode not in {"tme_4type", "immune_tme"}:
            raise ValueError("Backend 'immune_tme' requires init_mode in {'tme_4type', 'immune_tme'}")
        if self.backend == "warburg_metabolism" and self.init_mode not in {"disk", "warburg_spheroid"}:
            raise ValueError("Backend 'warburg_metabolism' requires init_mode in {'disk', 'warburg_spheroid'}")
        if self.backend == "cardiac_bocf" and self.init_mode not in {"cardiac_tissue", "disk"}:
            raise ValueError("Backend 'cardiac_bocf' requires init_mode in {'cardiac_tissue', 'disk'}")
        if self.backend == "million_cell_soa" and self.init_mode not in {"disk", "soa_disk"}:
            raise ValueError("Backend 'million_cell_soa' requires init_mode in {'disk', 'soa_disk'}")

        if not isinstance(self.model_name, str) or self.model_name not in VALID_MODEL_NAMES:
            raise ValueError(f"Unknown model_name {self.model_name!r}; expected one of {VALID_MODEL_NAMES}")

        if self.backend == "immune_tme" and self.model_name != "FiLMTAN":
            raise ValueError(f"Backend 'immune_tme' requires model_name == 'FiLMTAN', got {self.model_name!r}")
        if self.backend == "warburg_metabolism" and self.model_name != "MetabolicPKTAN":
            raise ValueError(
                f"Backend 'warburg_metabolism' requires model_name == 'MetabolicPKTAN', got {self.model_name!r}"
            )
        if self.backend == "cardiac_bocf" and self.model_name != "CardiacTAN":
            raise ValueError(
                f"Backend 'cardiac_bocf' requires model_name == 'CardiacTAN', got {self.model_name!r}"
            )
        if self.backend == "million_cell_soa" and self.model_name != "M3":
            raise ValueError(f"Backend 'million_cell_soa' requires model_name == 'M3', got {self.model_name!r}")

        # Guardrail G1: overdamped mechanical sub-stepping
        if isinstance(self.M_mech, bool) or not isinstance(self.M_mech, (int, np.integer)):
            raise ValueError(f"Guardrail G1 violation: M_mech must be an integer >= 5 (not bool), got {self.M_mech!r}")
        if int(self.M_mech) < 5:
            raise ValueError(f"Guardrail G1 violation: M_mech must be >= 5, got {self.M_mech}")

        # Guardrail G2: exact exponential Euler latent integrator
        if not isinstance(self.latent_integrator, str) or self.latent_integrator != "exp_euler":
            raise ValueError(
                f"Guardrail G2 violation: latent_integrator must be 'exp_euler', got {self.latent_integrator!r}"
            )

        if self.lambda_max is not None:
            _require_float(self.lambda_max, "lambda_max", min_val=0.10, inclusive_min=True)

        L = _require_float(self.L, "L", min_val=0.0, inclusive_min=False)
        _require_int(self.G, "G", min_val=8)
        _require_float(self.dt, "dt", min_val=0.0, inclusive_min=False)
        _require_int(self.M_pde, "M_pde", min_val=1)
        _require_int(self.K_rb, "K_rb", min_val=1)
        n_steps = _require_int(self.n_steps, "n_steps", min_val=1)
        _require_int(self.seed, "seed", min_val=0)

        _require_float(self.c_ext, "c_ext", min_val=0.0, inclusive_min=True)
        _require_float(self.p_ext, "p_ext", min_val=0.0, inclusive_min=True)
        _require_float(self.rho_seal, "rho_seal", min_val=0.0, inclusive_min=False)
        r_eq = _require_float(self.r_eq, "r_eq", min_val=0.0, inclusive_min=False)
        r_cut = _require_float(self.r_cut, "r_cut", min_val=0.0, inclusive_min=False)
        if r_cut <= r_eq:
            raise ValueError(f"r_cut ({r_cut}) must be strictly greater than r_eq ({r_eq})")
        _require_float(self.w_init, "w_init", min_val=0.0, inclusive_min=False, max_val=1.0, inclusive_max=True)
        _require_float(self.l0_um, "l0_um", min_val=0.0, inclusive_min=False)

        if self.backend == "million_cell_soa":
            max_cells = _require_int(self.max_cells, "max_cells", min_val=1, max_val=1_000_000)
            _require_int(self.n_cells, "n_cells", min_val=1, max_val=max_cells)
        else:
            max_cells = _require_int(self.max_cells, "max_cells", min_val=1)
            _require_int(self.n_cells, "n_cells", min_val=0, max_val=max_cells)
        _require_float(self.init_radius, "init_radius", min_val=0.0, inclusive_min=True, max_val=L, inclusive_max=False)

        if self.checkpoint_path is not None:
            if not isinstance(self.checkpoint_path, str) or not self.checkpoint_path.strip():
                raise ValueError("checkpoint_path must be None or a non-empty string")
        elif self.backend == "million_cell_soa":
            raise ValueError("Backend 'million_cell_soa' requires a non-None checkpoint_path")

        _require_bool(self.enable_trust_monitor, "enable_trust_monitor")
        _require_float(self.tau_cons, "tau_cons", min_val=0.0, inclusive_min=True)
        _require_float(self.tau_ood, "tau_ood", min_val=0.0, inclusive_min=False)
        _require_float(self.tau_ens, "tau_ens", min_val=0.0, inclusive_min=False)

        if not isinstance(self.scratch_params, dict):
            raise ValueError("scratch_params must be a dict")
        if self.init_mode == "scratch" or len(self.scratch_params) > 0:
            sp = self.scratch_params
            default_gap = min(0.28, 0.25 * L)
            default_y = min(0.95, L)
            default_x = min(0.75, L)
            gap_hw = _require_float(
                sp["gap_half_width"] if "gap_half_width" in sp else default_gap,
                "scratch_params['gap_half_width']",
                min_val=0.0,
                inclusive_min=True,
            )
            _require_float(
                sp["y_limit"] if "y_limit" in sp else default_y,
                "scratch_params['y_limit']",
                min_val=gap_hw,
                inclusive_min=False,
                max_val=L,
                inclusive_max=True,
            )
            _require_float(
                sp["x_fov_limit"] if "x_fov_limit" in sp else default_x,
                "scratch_params['x_fov_limit']",
                min_val=0.0,
                inclusive_min=False,
                max_val=L,
                inclusive_max=True,
            )
            w_min = _require_float(
                sp["w_min"] if "w_min" in sp else 0.425,
                "scratch_params['w_min']",
                min_val=0.0,
                inclusive_min=False,
                max_val=1.0,
                inclusive_max=False,
            )
            _require_float(
                sp["w_max"] if "w_max" in sp else 0.85,
                "scratch_params['w_max']",
                min_val=w_min,
                inclusive_min=False,
                max_val=1.0,
                inclusive_max=True,
            )

        if not isinstance(self.tme_params, dict):
            raise ValueError("tme_params must be a dict")
        is_tme_backend = self.backend in {"immune_tme_4type", "immune_tme"}
        if is_tme_backend or len(self.tme_params) > 0:
            tp = self.tme_params
            if "regime" in tp:
                reg = tp["regime"]
                if not isinstance(reg, str) or reg.strip().lower() not in _TME_VALID_REGIMES:
                    raise ValueError(
                        f"tme_params['regime'] must be one of {sorted(_TME_VALID_REGIMES)}, got {reg!r}"
                    )
            if "intervention_step" in tp and tp["intervention_step"] is not None:
                _require_int(tp["intervention_step"], "tme_params['intervention_step']", min_val=0)
            if self.backend == "immune_tme":
                reg_key = str(tp.get("regime", "stromal_intervention")).strip().lower()
                n_caf_def = 16 if reg_key in {"hot_tme", "hot_inflamed"} else 140
                default_counts = {"n_tumor": 260, "n_tcell": 140, "n_macrophage": 45, "n_caf": n_caf_def}
            elif self.backend == "immune_tme_4type":
                default_counts = {"n_tumor": 260, "n_tcell": 140, "n_macrophage": 45, "n_caf": 16}
            else:
                default_counts = {"n_tumor": 0, "n_tcell": 0, "n_macrophage": 0, "n_caf": 0}
            total_tme = 0
            for k, dflt in default_counts.items():
                if k in tp or is_tme_backend:
                    total_tme += _require_int(tp[k] if k in tp else dflt, f"tme_params[{k!r}]", min_val=0)
            if total_tme > max_cells:
                raise ValueError(
                    f"Sum of tme_params cell counts ({total_tme}) exceeds max_cells ({max_cells})"
                )
            if "R_tumor" in tp or is_tme_backend:
                default_r_tumor = min(0.25, 0.5 * L)
                _require_float(
                    tp["R_tumor"] if "R_tumor" in tp else default_r_tumor,
                    "tme_params['R_tumor']",
                    min_val=0.0,
                    inclusive_min=False,
                    max_val=L,
                    inclusive_max=False,
                )
            for k in ("chemokine_secretion_scale", "caf_barrier_strength", "caf_rep_extra", "killing_boost"):
                if k in tp:
                    _require_float(tp[k], f"tme_params[{k!r}]", min_val=0.0, inclusive_min=True)

        if not isinstance(self.metabolism_params, dict):
            raise ValueError("metabolism_params must be a dict")
        if self.backend == "warburg_metabolism" or len(self.metabolism_params) > 0:
            mp = self.metabolism_params
            if "drug_type" in mp:
                dt_val = mp["drug_type"]
                if not isinstance(dt_val, str) or dt_val not in {"weak_base", "neutral", "weak_acid"}:
                    raise ValueError(
                        f"metabolism_params['drug_type'] must be 'weak_base', 'neutral', or 'weak_acid', got {dt_val!r}"
                    )
            if "pKa" in mp:
                _require_float(
                    mp["pKa"],
                    "metabolism_params['pKa']",
                    min_val=2.0,
                    inclusive_min=True,
                    max_val=12.0,
                    inclusive_max=True,
                )
            if "alkalization" in mp:
                alk = mp["alkalization"]
                if isinstance(alk, (bool, np.bool_)):
                    pass
                elif isinstance(alk, (int, np.integer)) and int(alk) in (0, 1):
                    pass
                else:
                    raise ValueError(
                        f"metabolism_params['alkalization'] must be a bool or integer in {{0, 1}}, got {alk!r}"
                    )
            if "gamma_buf" in mp:
                _require_float(
                    mp["gamma_buf"],
                    "metabolism_params['gamma_buf']",
                    min_val=0.0,
                    inclusive_min=False,
                )
            for k in ("drug_dose", "g_ext", "h_ext"):
                if k in mp:
                    _require_float(mp[k], f"metabolism_params[{k!r}]", min_val=0.0, inclusive_min=True)
            if "t_pre" in mp:
                _require_int(mp["t_pre"], "metabolism_params['t_pre']", min_val=0)
            if "pH_i" in mp:
                _require_float(
                    mp["pH_i"],
                    "metabolism_params['pH_i']",
                    min_val=5.0,
                    inclusive_min=True,
                    max_val=8.5,
                    inclusive_max=True,
                )

        if not isinstance(self.cardiac_params, dict):
            raise ValueError("cardiac_params must be a dict")
        if self.backend == "cardiac_bocf" or len(self.cardiac_params) > 0:
            cp = self.cardiac_params
            if "regime" in cp:
                creg = cp["regime"]
                if not isinstance(creg, str) or creg not in {
                    "healthy_control",
                    "proarrhythmic_herg_block",
                    "custom",
                }:
                    raise ValueError(
                        "cardiac_params['regime'] must be 'healthy_control', 'proarrhythmic_herg_block', or 'custom', "
                        f"got {creg!r}"
                    )
            if "c_O2" in cp:
                _require_float(
                    cp["c_O2"],
                    "cardiac_params['c_O2']",
                    min_val=0.0,
                    inclusive_min=False,
                    max_val=2.0,
                    inclusive_max=True,
                )
            for k in ("b_hERG", "stretch"):
                if k in cp:
                    _require_float(
                        cp[k],
                        f"cardiac_params[{k!r}]",
                        min_val=0.0,
                        inclusive_min=True,
                        max_val=1.0,
                        inclusive_max=True,
                    )
            for k in ("n_macro_steps", "n_beats"):
                if k in cp:
                    _require_int(cp[k], f"cardiac_params[{k!r}]", min_val=1)
            for k in ("Nx", "Ny"):
                if k in cp:
                    _require_int(cp[k], f"cardiac_params[{k!r}]", min_val=16)
            for k in ("bcl_ms", "dt_ep", "dx"):
                if k in cp:
                    _require_float(cp[k], f"cardiac_params[{k!r}]", min_val=0.0, inclusive_min=False)
            for k in ("D_par", "D_perp"):
                if k in cp:
                    _require_float(cp[k], f"cardiac_params[{k!r}]", min_val=0.0, inclusive_min=True)
            for k in ("run_2d_s1s2", "use_tiled16"):
                if k in cp:
                    _require_bool(cp[k], f"cardiac_params[{k!r}]")

        if not isinstance(self.soa_params, dict):
            raise ValueError("soa_params must be a dict")
        if self.backend == "million_cell_soa" or len(self.soa_params) > 0:
            sp_soa = self.soa_params
            if "n_threads" in sp_soa:
                _require_int(sp_soa["n_threads"], "soa_params['n_threads']", min_val=1, max_val=4)
            if "vtk_subsample" in sp_soa:
                _require_int(sp_soa["vtk_subsample"], "soa_params['vtk_subsample']", min_val=1, max_val=100000)
            if "drug_dose" in sp_soa:
                _require_float(sp_soa["drug_dose"], "soa_params['drug_dose']", min_val=0.0, inclusive_min=True)

        for ev in self.events:
            if not isinstance(ev, ScheduledEvent):
                raise ValueError(f"Event must be a ScheduledEvent, got {type(ev).__name__}")
            ev.validate(backend=self.backend, n_steps=n_steps)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain JSON/YAML-compatible dictionary."""
        data = asdict(self)
        data["events"] = [ev.to_dict() for ev in self.events]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScenarioConfig:
        """Construct and validate a ScenarioConfig from a dictionary."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Scenario configuration must be a mapping, got {type(data).__name__}")
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown ScenarioConfig fields: {unknown}")

        kwargs: Dict[str, Any] = dict(data)
        if "events" in kwargs:
            raw_events = kwargs["events"]
            if raw_events is None:
                raw_events = []
            if not isinstance(raw_events, list):
                raise ValueError("ScenarioConfig 'events' must be a list")
            kwargs["events"] = [
                ev if isinstance(ev, ScheduledEvent) else ScheduledEvent.from_dict(ev)
                for ev in raw_events
            ]
        return cls(**kwargs)


# ==============================================================================
# Pure-Python YAML-Subset Parser & Serializer
# ==============================================================================


@dataclass
class _YamlLine:
    line_no: int
    indent: int
    content: str


def _strip_yaml_comment(raw_line: str) -> str:
    """Strip '#' comments only when outside single or double quotes."""
    in_single = False
    in_double = False
    i = 0
    n = len(raw_line)
    while i < n:
        ch = raw_line[i]
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < n and raw_line[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#":
                return raw_line[:i]
        i += 1
    if in_single or in_double:
        raise ValueError("Unterminated string literal in YAML")
    return raw_line


def _tokenize_yaml_lines(text: str) -> List[_YamlLine]:
    if not isinstance(text, str):
        raise ValueError("YAML input must be a string")
    tokens: List[_YamlLine] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        leading = len(raw) - len(raw.lstrip(" \t"))
        if "\t" in raw[:leading]:
            raise ValueError(f"Tab indentation is not allowed in YAML subset (line {line_no})")
        stripped_comment = _strip_yaml_comment(raw).rstrip()
        if not stripped_comment.strip():
            continue
        indent = len(stripped_comment) - len(stripped_comment.lstrip(" "))
        content = stripped_comment[indent:]
        if content == "---":
            continue
        if content == "...":
            break
        tokens.append(_YamlLine(line_no=line_no, indent=indent, content=content))
    if not tokens:
        raise ValueError("Empty or comment-only YAML document")
    return tokens


def _unquote_double(s: str) -> str:
    out: List[str] = []
    i = 1
    n = len(s)
    if n < 2 or s[0] != '"' or s[-1] != '"':
        raise ValueError(f"Invalid double-quoted string: {s!r}")
    end = n - 1
    while i < end:
        ch = s[i]
        if ch == "\\":
            i += 1
            if i >= end:
                raise ValueError(f"Dangling escape in string: {s!r}")
            esc = s[i]
            if esc == '"':
                out.append('"')
            elif esc == "\\":
                out.append("\\")
            elif esc == "/":
                out.append("/")
            elif esc == "b":
                out.append("\b")
            elif esc == "f":
                out.append("\f")
            elif esc == "n":
                out.append("\n")
            elif esc == "r":
                out.append("\r")
            elif esc == "t":
                out.append("\t")
            elif esc == "u":
                if i + 4 >= end:
                    raise ValueError(f"Invalid \\u escape in string: {s!r}")
                hex_part = s[i + 1 : i + 5]
                try:
                    out.append(chr(int(hex_part, 16)))
                except ValueError as exc:
                    raise ValueError(f"Invalid \\u escape in string: {s!r}") from exc
                i += 4
            else:
                raise ValueError(f"Unsupported escape \\{esc} in string: {s!r}")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _unquote_single(s: str) -> str:
    if len(s) < 2 or s[0] != "'" or s[-1] != "'":
        raise ValueError(f"Invalid single-quoted string: {s!r}")
    return s[1:-1].replace("''", "'")


def _find_closing_quote(s: str, start: int) -> int:
    quote = s[start]
    i = start + 1
    n = len(s)
    if quote == '"':
        while i < n:
            if s[i] == "\\":
                i += 2
                continue
            if s[i] == '"':
                return i
            i += 1
    else:
        while i < n:
            if s[i] == "'":
                if i + 1 < n and s[i + 1] == "'":
                    i += 2
                    continue
                return i
            i += 1
    raise ValueError(f"Unterminated quoted string in YAML: {s!r}")


def _split_key_value(s: str) -> Optional[Tuple[str, str]]:
    in_single = False
    in_double = False
    brace_depth = 0
    bracket_depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < n and s[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif ch == ":" and brace_depth == 0 and bracket_depth == 0:
                if i + 1 == n or s[i + 1] in (" ", "\t"):
                    key_raw = s[:i].strip()
                    val_raw = s[i + 1 :].strip()
                    if not key_raw:
                        raise ValueError(f"Empty mapping key in YAML line: {s!r}")
                    key_parsed = _parse_inline_key(key_raw)
                    return key_parsed, val_raw
        i += 1
    return None


def _parse_inline_key(key_raw: str) -> str:
    if key_raw.startswith('"'):
        end = _find_closing_quote(key_raw, 0)
        if end != len(key_raw) - 1:
            raise ValueError(f"Unexpected trailing characters in key: {key_raw!r}")
        return _unquote_double(key_raw)
    if key_raw.startswith("'"):
        end = _find_closing_quote(key_raw, 0)
        if end != len(key_raw) - 1:
            raise ValueError(f"Unexpected trailing characters in key: {key_raw!r}")
        return _unquote_single(key_raw)
    return key_raw


def _split_top_level_comma(inner: str) -> List[str]:
    parts: List[str] = []
    in_single = False
    in_double = False
    brace_depth = 0
    bracket_depth = 0
    start = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < n and inner[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    raise ValueError(f"Unmatched '}}' in YAML inline collection: {inner!r}")
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
                if bracket_depth < 0:
                    raise ValueError(f"Unmatched ']' in YAML inline collection: {inner!r}")
            elif ch == "," and brace_depth == 0 and bracket_depth == 0:
                item = inner[start:i].strip()
                if not item:
                    raise ValueError(f"Empty element in YAML inline collection: {inner!r}")
                parts.append(item)
                start = i + 1
        i += 1
    if in_single or in_double or brace_depth != 0 or bracket_depth != 0:
        raise ValueError(f"Unclosed delimiter in YAML inline collection: {inner!r}")
    tail = inner[start:].strip()
    if not tail:
        raise ValueError(f"Trailing comma in YAML inline collection: {inner!r}")
    parts.append(tail)
    return parts


def _parse_inline_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return None
    if s[0] == '"':
        end = _find_closing_quote(s, 0)
        if end != len(s) - 1:
            raise ValueError(f"Unexpected trailing tokens after quoted string: {s!r}")
        return _unquote_double(s)
    if s[0] == "'":
        end = _find_closing_quote(s, 0)
        if end != len(s) - 1:
            raise ValueError(f"Unexpected trailing tokens after quoted string: {s!r}")
        return _unquote_single(s)
    if s.startswith("["):
        if not s.endswith("]"):
            raise ValueError(f"Unclosed inline list: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_inline_value(item) for item in _split_top_level_comma(inner)]
    if s.startswith("{"):
        if not s.endswith("}"):
            raise ValueError(f"Unclosed inline mapping: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: Dict[str, Any] = {}
        for entry in _split_top_level_comma(inner):
            kv = _split_key_value(entry)
            if kv is None:
                raise ValueError(f"Invalid key-value entry in inline mapping: {entry!r}")
            k, v_str = kv
            out[k] = _parse_inline_value(v_str) if v_str != "" else None
        return out

    lowered = s.lower()
    if lowered in ("null", "~"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float literal in YAML: {s!r}")
        return val
    return s


def _is_seq_line(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def _parse_block(lines: List[_YamlLine], idx: int) -> Tuple[Any, int]:
    first = lines[idx]
    indent0 = first.indent

    if _is_seq_line(first.content):
        seq: List[Any] = []
        while idx < len(lines) and lines[idx].indent == indent0 and _is_seq_line(lines[idx].content):
            cur = lines[idx]
            after_dash = cur.content[1:]
            if after_dash.startswith("\t"):
                raise ValueError(f"Tab after '-' is not allowed in YAML subset (line {cur.line_no})")
            leading_after_dash = len(after_dash) - len(after_dash.lstrip(" "))
            rest = after_dash[leading_after_dash:]
            idx += 1

            if rest == "":
                if idx < len(lines) and lines[idx].indent > indent0:
                    val, idx = _parse_block(lines, idx)
                    seq.append(val)
                else:
                    seq.append(None)
                continue

            kv = _split_key_value(rest)
            if kv is not None:
                key_col = indent0 + 1 + leading_after_dash
                item_dict: Dict[str, Any] = {}
                k, v_str = kv
                if v_str == "":
                    if idx < len(lines) and (
                        lines[idx].indent > key_col
                        or (lines[idx].indent == key_col and _is_seq_line(lines[idx].content))
                    ):
                        val, idx = _parse_block(lines, idx)
                    else:
                        val = None
                else:
                    val = _parse_inline_value(v_str)
                item_dict[k] = val

                while (
                    idx < len(lines)
                    and lines[idx].indent == key_col
                    and not _is_seq_line(lines[idx].content)
                ):
                    sib = lines[idx]
                    kv2 = _split_key_value(sib.content)
                    if kv2 is None:
                        raise ValueError(f"Expected 'key: value' at line {sib.line_no}: {sib.content!r}")
                    idx += 1
                    k2, v_str2 = kv2
                    if v_str2 == "":
                        if idx < len(lines) and (
                            lines[idx].indent > key_col
                            or (lines[idx].indent == key_col and _is_seq_line(lines[idx].content))
                        ):
                            val2, idx = _parse_block(lines, idx)
                        else:
                            val2 = None
                    else:
                        val2 = _parse_inline_value(v_str2)
                    item_dict[k2] = val2

                if idx < len(lines) and indent0 < lines[idx].indent:
                    raise ValueError(f"Unexpected indentation at line {lines[idx].line_no}")
                seq.append(item_dict)
            else:
                seq.append(_parse_inline_value(rest))
                if idx < len(lines) and lines[idx].indent > indent0:
                    raise ValueError(f"Unexpected indentation after sequence item at line {lines[idx].line_no}")
        return seq, idx

    # Mapping block
    kv0 = _split_key_value(first.content)
    if kv0 is None:
        # Scalar or inline collection at this block level
        val0 = _parse_inline_value(first.content)
        idx += 1
        if idx < len(lines) and lines[idx].indent > indent0:
            raise ValueError(f"Unexpected indentation at line {lines[idx].line_no}")
        return val0, idx

    mapping: Dict[str, Any] = {}
    while idx < len(lines) and lines[idx].indent == indent0 and not _is_seq_line(lines[idx].content):
        cur = lines[idx]
        kv = _split_key_value(cur.content)
        if kv is None:
            raise ValueError(f"Expected 'key: value' at line {cur.line_no}: {cur.content!r}")
        idx += 1
        k, v_str = kv
        if v_str == "":
            if idx < len(lines) and (
                lines[idx].indent > indent0
                or (lines[idx].indent == indent0 and _is_seq_line(lines[idx].content))
            ):
                val, idx = _parse_block(lines, idx)
            else:
                val = None
        else:
            val = _parse_inline_value(v_str)
        mapping[k] = val
    return mapping, idx


def parse_yaml_subset(text: str) -> Dict[str, Any]:
    """Parse a clean, indentation-based YAML subset into a Python dictionary."""
    lines = _tokenize_yaml_lines(text)
    if lines[0].indent != 0:
        raise ValueError(f"Root YAML element must start at column 0 (line {lines[0].line_no})")
    if _is_seq_line(lines[0].content):
        raise ValueError("YAML root must be a mapping (dict), got a sequence")
    parsed, next_idx = _parse_block(lines, 0)
    if next_idx != len(lines):
        raise ValueError(
            f"Unexpected indentation or trailing content at line {lines[next_idx].line_no}: {lines[next_idx].content!r}"
        )
    if not isinstance(parsed, dict):
        raise ValueError(f"YAML root must be a mapping (dict), got {type(parsed).__name__}")
    return parsed


def _needs_yaml_quotes(s: str) -> bool:
    if s == "":
        return True
    if s[0].isspace() or s[-1].isspace():
        return True
    if s.lower() in _YAML_SPECIAL_LITERALS:
        return True
    if _INT_RE.match(s) or _FLOAT_RE.match(s) or _YAML_ALT_NUM_RE.match(s):
        return True
    if any(ch in _YAML_SPECIAL_CHARS for ch in s):
        return True
    return False


def _format_yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, (bool, np.bool_)):
        return "true" if bool(val) else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Cannot serialize non-finite float {val!r} to YAML")
        s = repr(f)
        if "e" in s or "E" in s:
            sep = "e" if "e" in s else "E"
            mantissa, _, exp = s.partition(sep)
            if "." not in mantissa:
                s = f"{mantissa}.0{sep}{exp}"
        elif "." not in s:
            s = f"{s}.0"
        return s
    if isinstance(val, str):
        if _needs_yaml_quotes(val):
            return json.dumps(val, ensure_ascii=False)
        return val
    raise ValueError(f"Unsupported YAML scalar type: {type(val).__name__}")


def _format_yaml_key(key: str) -> str:
    if not isinstance(key, str):
        raise ValueError(f"YAML mapping key must be a string, got {type(key).__name__}")
    if _needs_yaml_quotes(key):
        return json.dumps(key, ensure_ascii=False)
    return key


def _dump_yaml_lines(value: Any, indent: int, out: List[str]) -> None:
    prefix = " " * indent
    if isinstance(value, Mapping):
        for k, v in value.items():
            fk = _format_yaml_key(k)
            if isinstance(v, Mapping):
                if len(v) == 0:
                    out.append(f"{prefix}{fk}: {{}}")
                else:
                    out.append(f"{prefix}{fk}:")
                    _dump_yaml_lines(v, indent + 2, out)
            elif isinstance(v, list):
                if len(v) == 0:
                    out.append(f"{prefix}{fk}: []")
                else:
                    out.append(f"{prefix}{fk}:")
                    _dump_yaml_lines(v, indent + 2, out)
            else:
                out.append(f"{prefix}{fk}: {_format_yaml_scalar(v)}")
        return

    if isinstance(value, list):
        for item in value:
            if isinstance(item, Mapping):
                if len(item) == 0:
                    out.append(f"{prefix}- {{}}")
                else:
                    items = list(item.items())
                    first_k, first_v = items[0]
                    fk0 = _format_yaml_key(first_k)
                    if isinstance(first_v, Mapping):
                        if len(first_v) == 0:
                            out.append(f"{prefix}- {fk0}: {{}}")
                        else:
                            out.append(f"{prefix}- {fk0}:")
                            _dump_yaml_lines(first_v, indent + 4, out)
                    elif isinstance(first_v, list):
                        if len(first_v) == 0:
                            out.append(f"{prefix}- {fk0}: []")
                        else:
                            out.append(f"{prefix}- {fk0}:")
                            _dump_yaml_lines(first_v, indent + 4, out)
                    else:
                        out.append(f"{prefix}- {fk0}: {_format_yaml_scalar(first_v)}")

                    sub_prefix = " " * (indent + 2)
                    for k, v in items[1:]:
                        fk = _format_yaml_key(k)
                        if isinstance(v, Mapping):
                            if len(v) == 0:
                                out.append(f"{sub_prefix}{fk}: {{}}")
                            else:
                                out.append(f"{sub_prefix}{fk}:")
                                _dump_yaml_lines(v, indent + 4, out)
                        elif isinstance(v, list):
                            if len(v) == 0:
                                out.append(f"{sub_prefix}{fk}: []")
                            else:
                                out.append(f"{sub_prefix}{fk}:")
                                _dump_yaml_lines(v, indent + 4, out)
                        else:
                            out.append(f"{sub_prefix}{fk}: {_format_yaml_scalar(v)}")
            elif isinstance(item, list):
                if len(item) == 0:
                    out.append(f"{prefix}- []")
                else:
                    out.append(f"{prefix}-")
                    _dump_yaml_lines(item, indent + 2, out)
            else:
                out.append(f"{prefix}- {_format_yaml_scalar(item)}")
        return

    raise ValueError(f"Expected mapping or list for YAML block dump, got {type(value).__name__}")


def _dump_yaml_subset(data: Mapping[str, Any]) -> str:
    if not isinstance(data, Mapping) or len(data) == 0:
        raise ValueError("Cannot serialize empty or non-mapping root to YAML")
    lines: List[str] = []
    _dump_yaml_lines(data, 0, lines)
    return "\n".join(lines)


def load_scenario(path: Union[str, Path]) -> ScenarioConfig:
    """Load and validate a ScenarioConfig from a .json, .yaml, or .yml file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scenario file not found: {p.name}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    if suffix == ".json":
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {p.name}: {exc}") from exc
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError:
            raw = parse_yaml_subset(text)
        else:
            try:
                raw = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {p.name}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported scenario extension {suffix!r}; expected .json, .yaml, or .yml")

    if not isinstance(raw, dict):
        raise ValueError(f"Scenario root in {p.name} must be a mapping (dict), got {type(raw).__name__}")
    return ScenarioConfig.from_dict(raw)


def save_scenario(config: ScenarioConfig, path: Union[str, Path]) -> Path:
    """Validate and save a ScenarioConfig to .json, .yaml, or .yml."""
    config.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = config.to_dict()
    suffix = p.suffix.lower()

    if suffix == ".json":
        p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif suffix in {".yaml", ".yml"}:
        p.write_text(_dump_yaml_subset(payload) + "\n", encoding="utf-8")
    else:
        raise ValueError(f"Unsupported scenario extension {suffix!r}; expected .json, .yaml, or .yml")
    return p
