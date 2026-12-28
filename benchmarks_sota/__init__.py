"""Unified SOTA Benchmark Suite package for multicellular tissue micro-models."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Sequence

# Guard against Windows OpenMP dual-runtime clash (libiomp5md.dll) before importing numba/torch
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tan_tissue.config import SimConfig  # noqa: E402

from benchmarks_sota.baselines import (  # noqa: E402
    BenchmarkModelAdapter,
    HandTunedABM,
    ParticleNCA,
    load_checkpoint_adapter,
    load_or_calibrate_hand_tuned_abm,
    load_or_train_particle_nca,
)
from benchmarks_sota.sim_adapter import (  # noqa: E402
    GenericHardTissueRollout,
    _excise_soft_state_wedge,
    make_simulator,
    soft_state_wedge_metrics,
)

ModelFactory = Callable[..., BenchmarkModelAdapter]

MODEL_ORDER: tuple[str, ...] = (
    "M3TANCell",
    "M0MarkovMLP",
    "M2NoMetricTAN",
    "M1OverparamMLP",
    "HandTunedABM",
    "ParticleNCA",
)

_MODEL_REGISTRY: Dict[str, ModelFactory] = {}


def _register_builtin_models() -> None:
    _MODEL_REGISTRY["M3TANCell"] = lambda cfg, quick=False: load_checkpoint_adapter(
        "M3TANCell", cfg=cfg, quick=quick
    )
    _MODEL_REGISTRY["M0MarkovMLP"] = lambda cfg, quick=False: load_checkpoint_adapter(
        "M0MarkovMLP", cfg=cfg, quick=quick
    )
    _MODEL_REGISTRY["M2NoMetricTAN"] = lambda cfg, quick=False: load_checkpoint_adapter(
        "M2NoMetricTAN", cfg=cfg, quick=quick
    )
    _MODEL_REGISTRY["M1OverparamMLP"] = lambda cfg, quick=False: load_checkpoint_adapter(
        "M1OverparamMLP", cfg=cfg, quick=quick
    )
    _MODEL_REGISTRY["HandTunedABM"] = lambda cfg, quick=False, retrain=False: load_or_calibrate_hand_tuned_abm(
        cfg=cfg, quick=quick, retrain=retrain
    )
    _MODEL_REGISTRY["ParticleNCA"] = lambda cfg, quick=False, retrain=False: load_or_train_particle_nca(
        cfg=cfg, quick=quick, retrain=retrain
    )


_register_builtin_models()


def register_model(
    model_id: str,
    factory: Callable[[SimConfig, bool], BenchmarkModelAdapter],
    *,
    overwrite: bool = False,
) -> None:
    """Register a benchmark model factory under `model_id`."""
    key = str(model_id).strip()
    if not key:
        raise ValueError("model_id must be a non-empty string.")
    if not callable(factory):
        raise TypeError(f"factory for {key!r} must be callable.")
    if (key in _MODEL_REGISTRY) and (not overwrite):
        raise ValueError(
            f"Model {key!r} is already registered; pass overwrite=True to replace it."
        )
    _MODEL_REGISTRY[key] = factory


def unregister_model(model_id: str) -> None:
    """Remove `model_id` from the benchmark model registry."""
    key = str(model_id).strip()
    if key not in _MODEL_REGISTRY:
        raise KeyError(f"Model {key!r} is not registered.")
    del _MODEL_REGISTRY[key]


def get_registered_models() -> Dict[str, Callable[[SimConfig, bool], BenchmarkModelAdapter]]:
    """Return a shallow copy of the registered model factories mapping."""
    return dict(_MODEL_REGISTRY)


def load_model_adapter(
    model_id: str,
    cfg: Optional[SimConfig] = None,
    *,
    quick: bool = False,
    retrain: bool = False,
) -> BenchmarkModelAdapter:
    """Instantiate a BenchmarkModelAdapter for `model_id` from the registry."""
    key = str(model_id).strip()
    if key not in _MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model_id={key!r}. Registered models: {list(_MODEL_REGISTRY.keys())}"
        )
    cfg_eff = cfg if cfg is not None else SimConfig(M_mech=5)
    factory = _MODEL_REGISTRY[key]

    sig = inspect.signature(factory)
    params = sig.parameters
    accepts_retrain = ("retrain" in params) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_retrain:
        adapter = factory(cfg_eff, bool(quick), retrain=bool(retrain))
    else:
        adapter = factory(cfg_eff, bool(quick))

    if not isinstance(adapter, BenchmarkModelAdapter):
        raise TypeError(
            f"Factory for {key!r} must return BenchmarkModelAdapter, got {type(adapter)!r}."
        )
    return adapter


def load_extra_model_spec(spec: str) -> List[str]:
    """Load an external registration hook `path/to/file.py:fn` or `module.submod:fn`."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid --extra-models spec {spec!r}; expected 'path/to/file.py:fn' or 'module.submod:fn'."
        )
    target_str, fn_name = spec.rsplit(":", 1)
    target_str = target_str.strip()
    fn_name = fn_name.strip()
    if not target_str or not fn_name:
        raise ValueError(f"Invalid --extra-models spec {spec!r}.")

    before = set(_MODEL_REGISTRY.keys())

    cand_path = Path(target_str)
    if not cand_path.is_file():
        repo_cand = _REPO_ROOT / target_str
        if repo_cand.is_file():
            cand_path = repo_cand

    if target_str.endswith(".py") or cand_path.is_file():
        if not cand_path.is_file():
            raise FileNotFoundError(f"Extra model module file not found: {target_str!r}")
        mod_name = f"_benchmarks_extra_{cand_path.stem}_{abs(hash(str(cand_path.resolve())))}"
        mod_spec = importlib.util.spec_from_file_location(mod_name, str(cand_path.resolve()))
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load module from {cand_path!r}")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_name] = module
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target_str)

    fn = getattr(module, fn_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Registration hook {fn_name!r} not found or not callable in {target_str!r}.")

    res = fn()
    if isinstance(res, BenchmarkModelAdapter) and res.model_id not in _MODEL_REGISTRY:
        adapter_ret = res
        register_model(adapter_ret.model_id, lambda cfg, quick=False, _a=adapter_ret: _a)

    after = set(_MODEL_REGISTRY.keys())
    return [k for k in _MODEL_REGISTRY.keys() if k in (after - before)]


def load_extra_models(specs: Optional[Sequence[str]]) -> List[str]:
    """Load all `--extra-models` specifications and return newly registered model IDs."""
    added: List[str] = []
    if not specs:
        return added
    for spec in specs:
        added.extend(load_extra_model_spec(spec))
    return added


__all__ = [
    "MODEL_ORDER",
    "BenchmarkModelAdapter",
    "HandTunedABM",
    "ParticleNCA",
    "GenericHardTissueRollout",
    "make_simulator",
    "_excise_soft_state_wedge",
    "soft_state_wedge_metrics",
    "register_model",
    "unregister_model",
    "get_registered_models",
    "load_model_adapter",
    "load_extra_model_spec",
    "load_extra_models",
]
