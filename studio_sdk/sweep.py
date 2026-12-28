"""Declarative batch parameter sweep engine, Pareto optimizer & zero-CDN HTML reporter."""

from __future__ import annotations

import copy
import csv
import getpass
import html as html_lib
import itertools
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .exporters import export_run_vtk
from .presets import load_preset
from .runner import RunResult, run_scenario
from .scenario import (
    ScenarioConfig,
    load_scenario,
    parse_yaml_subset,
    sanitize_rel_path,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_WIN_DRIVE_ANY_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[/\\]")
_ABS_UNIX_HOME_RE = re.compile("/(?:" + "Users|home" + ")/[^\\s\"'<>`,;)}\\]]+")
_UNIX_HOME_ANY_RE = re.compile("/(?:" + "Users|home" + ")/")
_HTTP_URL_RE = re.compile("ht" + "tps?://[^\\s\"'<>`]+", re.IGNORECASE)

_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?$")

_METABOLISM_FLAT_KEYS = {
    "alkalization",
    "gamma_buf",
    "drug_type",
    "pKa",
    "g_ext",
    "h_ext",
    "t_pre",
    "pH_i",
}
_CARDIAC_FLAT_KEYS = {
    "b_hERG",
    "c_O2",
    "stretch",
    "bcl_ms",
    "n_beats",
    "n_macro_steps",
    "dt_ep",
    "Nx",
    "Ny",
    "dx",
    "D_par",
    "D_perp",
    "run_2d_s1s2",
    "use_tiled16",
}
_TME_FLAT_KEYS = {
    "caf_barrier_strength",
    "chemokine_secretion_scale",
    "killing_boost",
    "caf_rep_extra",
    "n_tumor",
    "n_tcell",
    "n_macrophage",
    "n_caf",
    "R_tumor",
    "intervention_step",
}
_SOA_FLAT_KEYS = {"n_threads", "vtk_subsample"}

_CARDIAC_REGIME_DEFAULTS: Dict[str, Dict[str, float]] = {
    "healthy_control": {"c_O2": 0.96, "b_hERG": 0.02, "stretch": 0.10},
    "proarrhythmic_herg_block": {"c_O2": 0.40, "b_hERG": 0.82, "stretch": 0.62},
    "custom": {"c_O2": 0.40, "b_hERG": 0.82, "stretch": 0.62},
}

_NESTED_DICT_FIELDS = {
    "tme_params",
    "scratch_params",
    "metabolism_params",
    "cardiac_params",
    "soa_params",
}


def _local_usernames() -> List[str]:
    generic_ci_names = {
        "runner", "root", "ubuntu", "user", "admin", "administrator",
        "runneradmin", "github", "actions", "ci", "docker", "vscode",
    }
    names = set()
    for env_key in ("USERNAME", "USER"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 2 and val.lower() not in generic_ci_names:
            names.add(val)
    try:
        gp_user = getpass.getuser().strip()
        if len(gp_user) >= 2 and gp_user.lower() not in generic_ci_names:
            names.add(gp_user)
    except Exception:
        pass
    home_name = Path.home().name.strip()
    if len(home_name) >= 2 and home_name.lower() not in generic_ci_names:
        names.add(home_name)
    return sorted(names, key=len, reverse=True)


def _sanitize_text_strict(text: str, *, strip_username: bool = True) -> str:
    out = str(text)
    home_str = str(Path.home())
    for candidate in (home_str, home_str.replace("\\", "/"), home_str.replace("/", "\\")):
        if candidate and len(candidate) >= 3:
            out = out.replace(candidate, "~")

    cwd_str = os.getcwd()
    for candidate in (cwd_str, cwd_str.replace("\\", "/"), cwd_str.replace("/", "\\")):
        if candidate and len(candidate) >= 3:
            out = out.replace(candidate, ".")

    def _replace_win_path(match: re.Match[str]) -> str:
        raw = match.group(0).replace("\\", "/").rstrip("/")
        return raw.rsplit("/", 1)[-1] or "."

    def _replace_unix_home(match: re.Match[str]) -> str:
        raw = match.group(0).rstrip("/")
        return raw.rsplit("/", 1)[-1] or "~"

    out = _HTTP_URL_RE.sub("[external-url-removed]", out)
    out = _ABS_WIN_PATH_RE.sub(_replace_win_path, out)
    out = _ABS_UNIX_HOME_RE.sub(_replace_unix_home, out)

    if strip_username:
        for uname in _local_usernames():
            if uname in out:
                out = out.replace(uname, "user")
    return out


def _sanitize_payload(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_text_strict(obj)
    if isinstance(obj, Path):
        return _sanitize_text_strict(str(obj))
    if isinstance(obj, Mapping):
        return {str(_sanitize_text_strict(str(k))): _sanitize_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_payload(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite floating-point value encountered in sweep payload: {obj!r}")
        return fval
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _assert_no_leaks(text: str, label: str, *, check_username: bool = True) -> None:
    if _HTTP_URL_RE.search(text):
        raise ValueError(f"Sanitization check failed: external URL detected in {label}")
    if _WIN_DRIVE_ANY_RE.search(text):
        raise ValueError(f"Sanitization check failed: Windows drive path detected in {label}")
    if _UNIX_HOME_ANY_RE.search(text):
        raise ValueError(f"Sanitization check failed: Unix home path detected in {label}")
    if check_username:
        for uname in _local_usernames():
            if uname in text:
                raise ValueError(f"Sanitization check failed: local OS username detected in {label}")


def _parse_scalar_token(raw_token: str) -> Any:
    s = raw_token.strip()
    if not s:
        raise ValueError("Empty value token in parameter override")
    if (len(s) >= 2) and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", ".nan", ".inf", "+.inf", "-.inf"):
        raise ValueError(f"Non-finite numeric value {raw_token!r} is not allowed in parameter sweep")
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float value {raw_token!r} is not allowed")
        return val
    return s


def parse_param_overrides(param_args: Sequence[str]) -> Dict[str, List[Any]]:
    """Parse repeatable CLI `--param key=v1,v2,...` arguments with strict validation."""
    if param_args is None:
        return {}
    parsed: Dict[str, List[Any]] = {}
    for raw_item in param_args:
        if not isinstance(raw_item, str) or "=" not in raw_item:
            raise ValueError(f"Malformed --param {raw_item!r}; expected 'key=v1,v2,...'")
        key_raw, val_raw = raw_item.split("=", 1)
        key = key_raw.strip()
        if not key:
            raise ValueError(f"Empty parameter key in --param {raw_item!r}")
        if key in parsed:
            raise ValueError(f"Duplicate parameter key {key!r} in --param arguments")
        if not val_raw.strip():
            raise ValueError(f"Empty value list for parameter {key!r} in --param {raw_item!r}")
        parts = val_raw.split(",")
        vals: List[Any] = []
        for part in parts:
            if not part.strip():
                raise ValueError(f"Empty value element in --param {raw_item!r}")
            vals.append(_parse_scalar_token(part))
        parsed[key] = vals
    return parsed


def _normalize_objectives(raw_obj: Any) -> Optional[List[Dict[str, str]]]:
    if raw_obj is None:
        return None
    normalized: List[Dict[str, str]] = []
    if isinstance(raw_obj, Mapping):
        allowed_keys = {"minimize", "maximize"}
        unknown = set(raw_obj.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"Unknown keys in sweep objectives mapping: {sorted(unknown)}")
        for direction, key_name in (("min", "minimize"), ("max", "maximize")):
            if key_name in raw_obj:
                items = raw_obj[key_name]
                if not isinstance(items, list):
                    raise ValueError(f"objectives['{key_name}'] must be a list of metric names")
                for m in items:
                    if not isinstance(m, str) or not m.strip():
                        raise ValueError(f"Invalid metric name in objectives['{key_name}']: {m!r}")
                    normalized.append({"metric": m.strip(), "direction": direction})
    elif isinstance(raw_obj, list):
        for entry in raw_obj:
            if not isinstance(entry, Mapping):
                raise ValueError(f"Objective entry must be a mapping, got {type(entry).__name__}")
            metric = entry.get("metric")
            direction = entry.get("direction")
            if not isinstance(metric, str) or not metric.strip():
                raise ValueError(f"Objective 'metric' must be a non-empty string, got {metric!r}")
            if direction not in ("min", "max"):
                raise ValueError(f"Objective 'direction' must be 'min' or 'max', got {direction!r}")
            normalized.append({"metric": metric.strip(), "direction": str(direction)})
    else:
        raise ValueError(f"Sweep 'objectives' must be a list or dict, got {type(raw_obj).__name__}")

    if not normalized:
        raise ValueError("Sweep 'objectives' must not be empty when specified")
    return normalized


def load_sweep_spec(spec_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate a declarative JSON or YAML sweep specification file."""
    p = Path(spec_path)
    if not p.exists():
        raise FileNotFoundError(f"Sweep spec file not found: {p.name}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    if suffix == ".json":
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in sweep spec {p.name}: {exc}") from exc
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError:
            raw = parse_yaml_subset(text)
        else:
            try:
                raw = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in sweep spec {p.name}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported sweep spec extension {suffix!r}; expected .json, .yaml, or .yml")

    if not isinstance(raw, dict):
        raise ValueError(f"Sweep spec root in {p.name} must be a mapping, got {type(raw).__name__}")

    allowed_root = {"preset", "config", "scenario", "params", "name", "fast_mode", "export_vtk", "objectives"}
    unknown = sorted(set(raw.keys()) - allowed_root)
    if unknown:
        raise ValueError(f"Unknown keys in sweep spec {p.name}: {unknown}")

    sources = [k for k in ("preset", "config", "scenario") if raw.get(k) is not None]
    if len(sources) != 1:
        raise ValueError(
            "Sweep spec must define exactly one of 'preset', 'config', or 'scenario'"
        )
    if raw.get("preset") is not None and (not isinstance(raw["preset"], str) or not raw["preset"].strip()):
        raise ValueError("Sweep spec 'preset' must be a non-empty string")
    if raw.get("config") is not None and (not isinstance(raw["config"], str) or not raw["config"].strip()):
        raise ValueError("Sweep spec 'config' must be a non-empty path string")
    if raw.get("scenario") is not None and not isinstance(raw["scenario"], dict):
        raise ValueError("Sweep spec 'scenario' must be an inline scenario mapping")

    raw_params = raw.get("params")
    if not isinstance(raw_params, dict) or len(raw_params) == 0:
        raise ValueError("Sweep spec 'params' must be a non-empty mapping of parameter -> list of values")
    clean_params: Dict[str, List[Any]] = {}
    for k, v in raw_params.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"Sweep parameter key must be a non-empty string, got {k!r}")
        if not isinstance(v, list) or len(v) == 0:
            raise ValueError(f"Sweep parameter {k!r} values must be a non-empty list, got {v!r}")
        for item in v:
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError(f"Non-finite value in sweep parameter {k!r}: {item!r}")
        clean_params[k.strip()] = list(v)

    if "name" in raw and raw["name"] is not None and not isinstance(raw["name"], str):
        raise ValueError("Sweep spec 'name' must be a string")
    if "fast_mode" in raw and not isinstance(raw["fast_mode"], bool):
        raise ValueError("Sweep spec 'fast_mode' must be a boolean")
    if "export_vtk" in raw and not isinstance(raw["export_vtk"], bool):
        raise ValueError("Sweep spec 'export_vtk' must be a boolean")

    objectives = _normalize_objectives(raw.get("objectives"))

    return {
        "preset": raw.get("preset"),
        "config": raw.get("config"),
        "scenario": raw.get("scenario"),
        "params": clean_params,
        "name": raw.get("name"),
        "fast_mode": bool(raw.get("fast_mode", False)),
        "export_vtk": bool(raw.get("export_vtk", False)),
        "objectives": objectives,
    }


def _resolve_config_path(raw_path: Union[str, Path]) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    if not p.is_absolute():
        cand = _REPO_ROOT / p
        if cand.exists():
            return cand
    return p


def _apply_param_override(cfg_dict: Dict[str, Any], key: str, val: Any) -> None:
    backend = str(cfg_dict.get("backend") or cfg_dict.get("mode") or "2d_m3")

    if "." in key:
        parts = [p.strip() for p in key.split(".")]
        if any(not p for p in parts):
            raise ValueError(f"Invalid dotted parameter path {key!r}")
        root_key = parts[0]
        if root_key not in _NESTED_DICT_FIELDS:
            raise ValueError(
                f"Unsupported dotted parameter root {root_key!r}; expected one of {sorted(_NESTED_DICT_FIELDS)}"
            )
        cur = cfg_dict.setdefault(root_key, {})
        if not isinstance(cur, dict):
            raise ValueError(f"Field {root_key!r} is not a mapping")
        for seg in parts[1:-1]:
            nxt = cur.get(seg)
            if nxt is None:
                nxt = {}
                cur[seg] = nxt
            elif not isinstance(nxt, dict):
                raise ValueError(f"Nested path segment {seg!r} in {key!r} is not a mapping")
            cur = nxt
        cur[parts[-1]] = val
        return

    if key == "drug_dose":
        cfg_dict["p_ext"] = val
        if backend == "warburg_metabolism":
            cfg_dict.setdefault("metabolism_params", {})["drug_dose"] = val
        elif backend == "million_cell_soa":
            cfg_dict.setdefault("soa_params", {})["drug_dose"] = val
        return

    if key == "regime":
        if backend == "cardiac_bocf":
            cfg_dict.setdefault("cardiac_params", {})["regime"] = val
            return
        if backend in ("immune_tme", "immune_tme_4type"):
            cfg_dict.setdefault("tme_params", {})["regime"] = val
            return
        raise ValueError(f"Flat parameter 'regime' is not supported for backend {backend!r}")

    if key in ScenarioConfig.__dataclass_fields__ and key not in _NESTED_DICT_FIELDS and key != "events":
        cfg_dict[key] = val
        return

    if key in _METABOLISM_FLAT_KEYS:
        cfg_dict.setdefault("metabolism_params", {})[key] = val
        return
    if key in _CARDIAC_FLAT_KEYS:
        cfg_dict.setdefault("cardiac_params", {})[key] = val
        return
    if key in _TME_FLAT_KEYS:
        cfg_dict.setdefault("tme_params", {})[key] = val
        return
    if key in _SOA_FLAT_KEYS:
        cfg_dict.setdefault("soa_params", {})[key] = val
        return

    raise ValueError(f"Unknown sweep parameter key {key!r}")


def _expand_sweep_grid(
    base_cfg: ScenarioConfig,
    params: Mapping[str, Sequence[Any]],
) -> List[Tuple[Dict[str, Any], ScenarioConfig]]:
    if not params:
        raise ValueError("Sweep parameter grid must contain at least one parameter")

    param_keys = list(params.keys())
    value_lists: List[List[Any]] = []
    for k in param_keys:
        vals = list(params[k])
        if not vals:
            raise ValueError(f"Sweep parameter {k!r} has an empty value list")
        value_lists.append(vals)

    base_dict = base_cfg.to_dict()
    backend = str(base_cfg.backend)
    sweep_key_set = set(param_keys)

    # Precedence Rule 1 (warburg_metabolism): alkalization vs gamma_buf
    strip_gamma_buf = (
        backend == "warburg_metabolism"
        and bool({"alkalization", "metabolism_params.alkalization"} & sweep_key_set)
        and not bool({"gamma_buf", "metabolism_params.gamma_buf"} & sweep_key_set)
    )

    # Precedence Rule 2 (cardiac_bocf): regime vs c_O2 / b_hERG / stretch
    reset_cardiac_regime_fields = (
        backend == "cardiac_bocf"
        and bool({"regime", "cardiac_params.regime"} & sweep_key_set)
    )

    expanded: List[Tuple[Dict[str, Any], ScenarioConfig]] = []
    for idx, combo in enumerate(itertools.product(*value_lists)):
        d = copy.deepcopy(base_dict)
        combo_dict: Dict[str, Any] = {}
        for k, v in zip(param_keys, combo):
            combo_dict[k] = v
            _apply_param_override(d, k, v)

        if strip_gamma_buf:
            d.setdefault("metabolism_params", {}).pop("gamma_buf", None)

        if reset_cardiac_regime_fields:
            cp = d.setdefault("cardiac_params", {})
            reg_val = str(cp.get("regime", "")).strip()
            if reg_val in _CARDIAC_REGIME_DEFAULTS:
                reg_defaults = _CARDIAC_REGIME_DEFAULTS[reg_val]
                for ckey in ("c_O2", "b_hERG", "stretch"):
                    if ckey not in sweep_key_set and f"cardiac_params.{ckey}" not in sweep_key_set:
                        cp[ckey] = reg_defaults[ckey]

        d["name"] = f"{base_cfg.name}_run_{idx:03d}"
        cfg = ScenarioConfig.from_dict(d)
        cfg.validate()
        expanded.append((combo_dict, cfg))

    return expanded


def _default_objectives(backend: str, configs: Sequence[ScenarioConfig]) -> List[Dict[str, str]]:
    if backend == "warburg_metabolism":
        return [
            {"metric": "survival_ratio", "direction": "min"},
            {"metric": "p_int_core_mean", "direction": "max"},
        ]
    if backend == "cardiac_bocf":
        return [
            {"metric": "risk_score", "direction": "min"},
            {"metric": "apd90_ms", "direction": "min"},
        ]
    if backend in ("immune_tme", "immune_tme_4type"):
        return [
            {"metric": "core_tcell_infiltration", "direction": "max"},
            {"metric": "tumor_survival", "direction": "min"},
        ]
    any_drug = any(
        float(c.p_ext) > 0.0
        or float((c.soa_params or {}).get("drug_dose", 0.0)) > 0.0
        for c in configs
    )
    return [
        {"metric": "M_alive", "direction": "min" if any_drug else "max"},
        {"metric": "c_min", "direction": "max"},
    ]


def _extract_run_metrics(result: RunResult) -> Dict[str, Any]:
    fm = dict(result.summary.get("final_metrics", {}))
    inv = dict(result.summary.get("invariants", {}))
    metrics: Dict[str, Any] = {}
    for k, v in fm.items():
        if isinstance(v, bool):
            metrics[k] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fval = float(v)
            if math.isfinite(fval):
                metrics[k] = int(v) if isinstance(v, (int, np.integer)) else fval
        elif isinstance(v, str) or v is None:
            metrics[k] = v

    for extra_k in ("max_R_cons", "max_z_inf", "B_z", "max_D_OOD", "max_sigma_ens"):
        if extra_k not in metrics and extra_k in inv:
            val = inv[extra_k]
            if isinstance(val, (int, float, np.integer, np.floating)) and math.isfinite(float(val)):
                metrics[extra_k] = float(val)
    metrics.setdefault("max_R_cons", float(result.max_R_cons))
    return metrics


def _get_finite_objective_value(run_rec: Mapping[str, Any], metric: str) -> Optional[float]:
    val = run_rec["metrics"].get(metric)
    if val is None or isinstance(val, bool):
        return None
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _compute_pareto_and_optimal(
    run_records: List[Dict[str, Any]],
    objectives: Sequence[Dict[str, str]],
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    feasible: List[Tuple[Dict[str, Any], List[float]]] = []
    for rec in run_records:
        if not rec.get("physics_lock_passed", False):
            continue
        vec: List[float] = []
        ok = True
        for obj in objectives:
            v = _get_finite_objective_value(rec, obj["metric"])
            if v is None:
                ok = False
                break
            vec.append(v)
        if ok:
            feasible.append((rec, vec))

    if not feasible:
        return [], None

    n_obj = len(objectives)
    dirs = [obj["direction"] for obj in objectives]

    def _dominates(vec_a: Sequence[float], vec_b: Sequence[float]) -> bool:
        strictly_better = False
        for j in range(n_obj):
            if dirs[j] == "min":
                if vec_a[j] > vec_b[j]:
                    return False
                if vec_a[j] < vec_b[j]:
                    strictly_better = True
            else:
                if vec_a[j] < vec_b[j]:
                    return False
                if vec_a[j] > vec_b[j]:
                    strictly_better = True
        return strictly_better

    pareto_items: List[Tuple[Dict[str, Any], List[float]]] = []
    for i, (rec_i, vec_i) in enumerate(feasible):
        dominated = False
        for j, (_, vec_j) in enumerate(feasible):
            if i != j and _dominates(vec_j, vec_i):
                dominated = True
                break
        if not dominated:
            rec_i["is_pareto"] = True
            pareto_items.append((rec_i, vec_i))

    # Ideal & anti-ideal across feasible runs
    ideal: List[float] = []
    spans: List[float] = []
    for j in range(n_obj):
        col_vals = [vec[j] for _, vec in feasible]
        lo, hi = min(col_vals), max(col_vals)
        span = hi - lo
        ideal.append(lo if dirs[j] == "min" else hi)
        spans.append(span)

    best_rec: Optional[Dict[str, Any]] = None
    best_dist = float("inf")
    best_run_idx = 10**9

    for rec, vec in feasible:
        sq_sum = 0.0
        for j in range(n_obj):
            if spans[j] < 1e-12:
                norm_err = 0.0
            else:
                norm_err = abs(vec[j] - ideal[j]) / spans[j]
            sq_sum += norm_err * norm_err
        dist = math.sqrt(sq_sum)
        rec["pareto_distance"] = dist

        if rec["is_pareto"]:
            r_idx = int(rec["run_index"])
            if (dist < best_dist - 1e-15) or (abs(dist - best_dist) <= 1e-15 and r_idx < best_run_idx):
                best_dist = dist
                best_run_idx = r_idx
                best_rec = rec

    pareto_ids = [rec["run_id"] for rec, _ in pareto_items]
    optimal_point: Optional[Dict[str, Any]] = None
    if best_rec is not None:
        best_rec["is_optimal"] = True
        optimal_point = {
            "run_id": best_rec["run_id"],
            "run_index": int(best_rec["run_index"]),
            "run_dir": best_rec["run_dir"],
            "params": dict(best_rec["params"]),
            "metrics": dict(best_rec["metrics"]),
            "pareto_distance": float(best_rec["pareto_distance"]),
        }

    return pareto_ids, optimal_point


def _svg_escape(text: Any) -> str:
    return html_lib.escape(str(text), quote=True)


def _choose_response_axes(
    param_keys: Sequence[str],
    run_records: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    preferred_x = (
        "drug_dose",
        "p_ext",
        "b_hERG",
        "c_O2",
        "stretch",
        "pKa",
        "c_ext",
        "caf_barrier_strength",
        "n_cells",
    )
    numeric_keys: List[str] = []
    for k in param_keys:
        vals = [rec["params"].get(k) for rec in run_records]
        distinct = {repr(v) for v in vals}
        if len(distinct) >= 2 and all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            for v in vals
        ):
            numeric_keys.append(k)

    x_key: Optional[str] = None
    for cand in preferred_x:
        if cand in numeric_keys:
            x_key = cand
            break
    if x_key is None and numeric_keys:
        x_key = numeric_keys[0]

    series_key: Optional[str] = None
    for k in param_keys:
        if k == x_key:
            continue
        distinct = {repr(rec["params"].get(k)) for rec in run_records}
        if 2 <= len(distinct) <= 8:
            series_key = k
            break

    return x_key, series_key


def _render_dose_response_svg(
    param_keys: Sequence[str],
    run_records: Sequence[Dict[str, Any]],
    objectives: Sequence[Dict[str, str]],
) -> str:
    W, H = 640, 260
    padL, padR, padT, padB = 62, 20, 28, 42
    pw, ph = W - padL - padR, H - padT - padB

    y_metric = objectives[0]["metric"]
    x_key, series_key = _choose_response_axes(param_keys, run_records)
    x_label = x_key if x_key is not None else "run_index"

    points: List[Tuple[float, float, str, Dict[str, Any]]] = []
    for rec in run_records:
        yv = _get_finite_objective_value(rec, y_metric)
        if yv is None:
            continue
        xv = float(rec["params"][x_key]) if x_key is not None else float(rec["run_index"])
        sval = str(rec["params"][series_key]) if series_key is not None else "All"
        points.append((xv, yv, sval, rec))

    elems: List[str] = [
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="8" fill="#0f172a"/>',
    ]
    if not points:
        elems.append(
            f'<text x="{W/2:.1f}" y="{H/2:.1f}" fill="#94a3b8" text-anchor="middle" font-size="13">'
            "No finite points for Dose-Response chart</text>"
        )
        return (
            f'<svg id="svg-dose-response" class="chart-svg" viewBox="0 0 {W} {H}">'
            f'{"".join(elems)}</svg>'
        )

    x_vals = [p[0] for p in points]
    y_vals = [p[1] for p in points]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    if abs(x_max - x_min) < 1e-12:
        x_min -= 0.5
        x_max += 0.5
    if abs(y_max - y_min) < 1e-12:
        pad_y = max(abs(y_min) * 0.1, 1e-3)
        y_min -= pad_y
        y_max += pad_y
    else:
        pad_y = 0.10 * (y_max - y_min)
        y_min -= pad_y
        y_max += pad_y

    def x_px(xv: float) -> float:
        return padL + ((xv - x_min) / (x_max - x_min)) * pw

    def y_px(yv: float) -> float:
        return padT + ph - ((yv - y_min) / (y_max - y_min)) * ph

    # Grid & Y ticks
    for g in range(5):
        frac = g / 4.0
        yv = y_min + frac * (y_max - y_min)
        yy = y_px(yv)
        elems.append(f'<line x1="{padL}" y1="{yy:.2f}" x2="{W - padR}" y2="{yy:.2f}" stroke="#1e293b" stroke-width="1"/>')
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and abs(yv) < 1e-2) else f"{yv:.3f}"
        elems.append(
            f'<text x="{padL - 8}" y="{yy + 4:.2f}" fill="#94a3b8" text-anchor="end" font-size="10">{_svg_escape(lbl)}</text>'
        )

    # X ticks
    unique_xs = sorted({p[0] for p in points})
    if len(unique_xs) <= 7:
        x_ticks = unique_xs
    else:
        x_ticks = [x_min + (g / 4.0) * (x_max - x_min) for g in range(5)]
    for xv in x_ticks:
        xx = x_px(xv)
        elems.append(f'<line x1="{xx:.2f}" y1="{padT}" x2="{xx:.2f}" y2="{H - padB}" stroke="#1e293b" stroke-width="1" opacity="0.6"/>')
        lbl = f"{int(xv)}" if abs(xv - round(xv)) < 1e-9 else f"{xv:.3g}"
        elems.append(
            f'<text x="{xx:.2f}" y="{H - padB + 15}" fill="#94a3b8" text-anchor="middle" font-size="10">{_svg_escape(lbl)}</text>'
        )

    # Axes & labels
    elems.append(f'<line x1="{padL}" y1="{padT}" x2="{padL}" y2="{H - padB}" stroke="#475569" stroke-width="1.2"/>')
    elems.append(f'<line x1="{padL}" y1="{H - padB}" x2="{W - padR}" y2="{H - padB}" stroke="#475569" stroke-width="1.2"/>')
    elems.append(
        f'<text x="{padL + pw / 2:.1f}" y="{H - 8}" fill="#cbd5e1" text-anchor="middle" font-size="11">'
        f"{_svg_escape(x_label)}</text>"
    )
    elems.append(
        f'<text x="14" y="{padT + ph / 2:.1f}" fill="#cbd5e1" text-anchor="middle" font-size="11" '
        f'transform="rotate(-90 14 {padT + ph / 2:.1f})">{_svg_escape(y_metric)}</text>'
    )

    palette = ("#38bdf8", "#f59e0b", "#10b981", "#c084fc", "#f43f5e", "#22d3ee", "#a3e635", "#fb923c")
    grouped: Dict[str, List[Tuple[float, float, Dict[str, Any]]]] = {}
    for xv, yv, sname, rec in points:
        grouped.setdefault(sname, []).append((xv, yv, rec))

    leg_x = padL + 8
    for s_idx, (sname, pts) in enumerate(grouped.items()):
        color = palette[s_idx % len(palette)]
        pts_sorted = sorted(pts, key=lambda it: (it[0], it[2]["run_index"]))
        if len(pts_sorted) >= 2:
            d_path = " ".join(
                f"{'M' if i == 0 else 'L'}{x_px(pxv):.2f},{y_px(pyv):.2f}"
                for i, (pxv, pyv, _) in enumerate(pts_sorted)
            )
            elems.append(f'<path d="{d_path}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for pxv, pyv, rec in pts_sorted:
            cx, cy = x_px(pxv), y_px(pyv)
            is_opt = bool(rec.get("is_optimal"))
            is_par = bool(rec.get("is_pareto"))
            r = 5.8 if is_opt else (4.6 if is_par else 3.6)
            stroke = "#fde047" if is_opt else ("#ffffff" if is_par else "#0f172a")
            sw = "2.2" if is_opt else "1.2"
            tip = f"{rec['run_id']}: {x_label}={pxv:g}, {y_metric}={pyv:.4g}"
            elems.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="{sw}">'
                f"<title>{_svg_escape(tip)}</title></circle>"
            )
        leg_lbl = f"{series_key}={sname}" if series_key is not None else y_metric
        elems.append(f'<rect x="{leg_x}" y="9" width="12" height="4" rx="2" fill="{color}"/>')
        elems.append(f'<text x="{leg_x + 16}" y="14" fill="#cbd5e1" font-size="10">{_svg_escape(leg_lbl)}</text>')
        leg_x += max(90, len(leg_lbl) * 6.4 + 28)

    return (
        f'<svg id="svg-dose-response" class="chart-svg" viewBox="0 0 {W} {H}">'
        f'{"".join(elems)}</svg>'
    )


def _render_pareto_tradeoff_svg(
    run_records: Sequence[Dict[str, Any]],
    objectives: Sequence[Dict[str, str]],
) -> str:
    W, H = 640, 260
    padL, padR, padT, padB = 64, 24, 28, 42
    pw, ph = W - padL - padR, H - padT - padB

    obj_x = objectives[0]
    obj_y = objectives[1] if len(objectives) >= 2 else None
    x_name = obj_x["metric"]
    y_name = obj_y["metric"] if obj_y is not None else obj_x["metric"]
    x_dir = obj_x["direction"]
    y_dir = obj_y["direction"] if obj_y is not None else obj_x["direction"]

    pts: List[Tuple[float, float, Dict[str, Any]]] = []
    for rec in run_records:
        if obj_y is not None:
            xv = _get_finite_objective_value(rec, x_name)
            yv = _get_finite_objective_value(rec, y_name)
        else:
            xv = float(rec["run_index"])
            yv = _get_finite_objective_value(rec, y_name)
        if xv is not None and yv is not None:
            pts.append((xv, yv, rec))

    elems: List[str] = [
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="8" fill="#0f172a"/>',
    ]
    if not pts:
        elems.append(
            f'<text x="{W/2:.1f}" y="{H/2:.1f}" fill="#94a3b8" text-anchor="middle" font-size="13">'
            "No feasible points for Pareto Trade-off chart</text>"
        )
        return (
            f'<svg id="svg-pareto-tradeoff" class="chart-svg" viewBox="0 0 {W} {H}">'
            f'{"".join(elems)}</svg>'
        )

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if abs(x_max - x_min) < 1e-12:
        px_pad = max(abs(x_min) * 0.1, 1e-3)
        x_min -= px_pad
        x_max += px_pad
    else:
        px_pad = 0.10 * (x_max - x_min)
        x_min -= px_pad
        x_max += px_pad
    if abs(y_max - y_min) < 1e-12:
        py_pad = max(abs(y_min) * 0.1, 1e-3)
        y_min -= py_pad
        y_max += py_pad
    else:
        py_pad = 0.10 * (y_max - y_min)
        y_min -= py_pad
        y_max += py_pad

    def x_px(xv: float) -> float:
        return padL + ((xv - x_min) / (x_max - x_min)) * pw

    def y_px(yv: float) -> float:
        return padT + ph - ((yv - y_min) / (y_max - y_min)) * ph

    for g in range(5):
        frac = g / 4.0
        yv = y_min + frac * (y_max - y_min)
        yy = y_px(yv)
        elems.append(f'<line x1="{padL}" y1="{yy:.2f}" x2="{W - padR}" y2="{yy:.2f}" stroke="#1e293b" stroke-width="1"/>')
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and abs(yv) < 1e-2) else f"{yv:.3f}"
        elems.append(
            f'<text x="{padL - 8}" y="{yy + 4:.2f}" fill="#94a3b8" text-anchor="end" font-size="10">{_svg_escape(lbl)}</text>'
        )

        xv = x_min + frac * (x_max - x_min)
        xx = x_px(xv)
        elems.append(f'<line x1="{xx:.2f}" y1="{padT}" x2="{xx:.2f}" y2="{H - padB}" stroke="#1e293b" stroke-width="1" opacity="0.6"/>')
        xlbl = f"{xv:.2e}" if (abs(xv) > 0 and abs(xv) < 1e-2) else f"{xv:.3f}"
        elems.append(
            f'<text x="{xx:.2f}" y="{H - padB + 15}" fill="#94a3b8" text-anchor="middle" font-size="10">{_svg_escape(xlbl)}</text>'
        )

    elems.append(f'<line x1="{padL}" y1="{padT}" x2="{padL}" y2="{H - padB}" stroke="#475569" stroke-width="1.2"/>')
    elems.append(f'<line x1="{padL}" y1="{H - padB}" x2="{W - padR}" y2="{H - padB}" stroke="#475569" stroke-width="1.2"/>')

    x_title = f"{x_name} ({x_dir})" if obj_y is not None else "run_index"
    y_title = f"{y_name} ({y_dir})"
    elems.append(
        f'<text x="{padL + pw / 2:.1f}" y="{H - 8}" fill="#cbd5e1" text-anchor="middle" font-size="11">{_svg_escape(x_title)}</text>'
    )
    elems.append(
        f'<text x="14" y="{padT + ph / 2:.1f}" fill="#cbd5e1" text-anchor="middle" font-size="11" '
        f'transform="rotate(-90 14 {padT + ph / 2:.1f})">{_svg_escape(y_title)}</text>'
    )

    pareto_pts = sorted([p for p in pts if p[2].get("is_pareto")], key=lambda it: it[0])
    if len(pareto_pts) >= 2:
        p_path = " ".join(
            f"{'M' if i == 0 else 'L'}{x_px(xv):.2f},{y_px(yv):.2f}"
            for i, (xv, yv, _) in enumerate(pareto_pts)
        )
        elems.append(f'<path d="{p_path}" fill="none" stroke="#10b981" stroke-width="2" stroke-dasharray="5,3"/>')

    for xv, yv, rec in pts:
        cx, cy = x_px(xv), y_px(yv)
        is_opt = bool(rec.get("is_optimal"))
        is_par = bool(rec.get("is_pareto"))
        lock_ok = bool(rec.get("physics_lock_passed"))
        if not lock_ok:
            fill = "#f43f5e"
            stroke = "#fecdd3"
            r = 4.0
        elif is_opt:
            fill = "#fde047"
            stroke = "#ffffff"
            r = 7.0
        elif is_par:
            fill = "#10b981"
            stroke = "#d1fae5"
            r = 5.2
        else:
            fill = "#38bdf8"
            stroke = "#0f172a"
            r = 3.8
        tip = f"{rec['run_id']}: {x_title}={xv:.4g}, {y_title}={yv:.4g}"
        if is_opt:
            elems.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="10.5" fill="none" stroke="#fde047" stroke-width="1.5" opacity="0.7"/>')
        elems.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.4">'
            f"<title>{_svg_escape(tip)}</title></circle>"
        )

    # Legend
    elems.append(f'<circle cx="{padL + 12}" cy="13" r="4" fill="#38bdf8"/><text x="{padL + 20}" y="16" fill="#cbd5e1" font-size="10">Feasible</text>')
    elems.append(f'<circle cx="{padL + 84}" cy="13" r="4.5" fill="#10b981"/><text x="{padL + 93}" y="16" fill="#cbd5e1" font-size="10">Pareto Frontier</text>')
    elems.append(f'<circle cx="{padL + 188}" cy="13" r="5" fill="#fde047"/><text x="{padL + 197}" y="16" fill="#fde047" font-size="10" font-weight="bold">Optimal Point</text>')

    return (
        f'<svg id="svg-pareto-tradeoff" class="chart-svg" viewBox="0 0 {W} {H}">'
        f'{"".join(elems)}</svg>'
    )


def _render_sweep_html(summary: Dict[str, Any]) -> str:
    sweep_name_esc = html_lib.escape(str(summary["sweep_name"]))
    backend_esc = html_lib.escape(str(summary["backend"]))
    source_esc = html_lib.escape(str(summary["source"]))
    all_passed = bool(summary["all_physics_lock_passed"])
    badge_cls = "badge-pass" if all_passed else "badge-fail"
    badge_txt = "ALL RUNS PHYSICS-LOCK PASS" if all_passed else "PHYSICS-LOCK VIOLATION DETECTED"

    opt = summary.get("optimal_point")
    param_keys: List[str] = list(summary["param_keys"])
    objectives: List[Dict[str, str]] = list(summary["objectives"])
    runs: List[Dict[str, Any]] = list(summary["runs"])

    svg_dose = _render_dose_response_svg(param_keys, runs, objectives)
    svg_pareto = _render_pareto_tradeoff_svg(runs, objectives)

    if opt is not None:
        opt_params_str = ", ".join(f"{k}={opt['params'][k]}" for k in param_keys)
        opt_metrics_cards = "".join(
            f'<div class="kpi-card"><div class="kpi-label">{html_lib.escape(obj["metric"])} ({html_lib.escape(obj["direction"])})</div>'
            f'<div class="kpi-value">{float(opt["metrics"][obj["metric"]]):.4f}</div></div>'
            for obj in objectives
            if opt["metrics"].get(obj["metric"]) is not None
        )
        opt_banner = (
            f'<div class="kpi-card kpi-opt"><div class="kpi-label">Optimal Operating Point</div>'
            f'<div class="kpi-value">{html_lib.escape(opt["run_id"])}</div>'
            f'<div class="kpi-sub">{html_lib.escape(opt_params_str)}</div></div>'
        )
    else:
        opt_metrics_cards = ""
        opt_banner = (
            '<div class="kpi-card"><div class="kpi-label">Optimal Operating Point</div>'
            '<div class="kpi-value">None (0 feasible)</div></div>'
        )

    json_blob = json.dumps(summary, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")

    # Build table columns: run_id + params + objectives + physics_lock + pareto
    obj_cols = [obj["metric"] for obj in objectives]
    for extra in ("max_R_cons", "n_active"):
        if extra not in obj_cols:
            obj_cols.append(extra)

    header_cells = ["<th>Run ID</th>"]
    for pk in param_keys:
        header_cells.append(f"<th>{html_lib.escape(pk)}</th>")
    for oc in obj_cols:
        header_cells.append(f"<th>{html_lib.escape(oc)}</th>")
    header_cells.append("<th>Physics Lock</th><th>Pareto</th>")

    body_rows: List[str] = []
    for rec in runs:
        row_cls = "row-opt" if rec.get("is_optimal") else ("row-pareto" if rec.get("is_pareto") else "")
        cells = [f'<td><code>{html_lib.escape(rec["run_id"])}</code></td>']
        for pk in param_keys:
            cells.append(f'<td>{html_lib.escape(str(rec["params"].get(pk, "")))}</td>')
        for oc in obj_cols:
            v = rec["metrics"].get(oc)
            if v is None:
                v_str = "N/A"
            elif isinstance(v, int) and not isinstance(v, bool):
                v_str = str(v)
            elif isinstance(v, float):
                v_str = f"{v:.2e}" if (abs(v) > 0 and abs(v) < 1e-3) else f"{v:.4f}"
            else:
                v_str = str(v)
            cells.append(f"<td>{html_lib.escape(v_str)}</td>")
        lock_tag = '<span class="pill pill-ok">PASS</span>' if rec["physics_lock_passed"] else '<span class="pill pill-bad">FAIL</span>'
        if rec.get("is_optimal"):
            par_tag = '<span class="pill pill-opt">OPTIMAL</span>'
        elif rec.get("is_pareto"):
            par_tag = '<span class="pill pill-ok">PARETO</span>'
        else:
            par_tag = '<span class="muted">-</span>'
        cells.append(f"<td>{lock_tag}</td><td>{par_tag}</td>")
        body_rows.append(
            f'<tr class="{row_cls}" data-pareto="{"1" if rec.get("is_pareto") else "0"}">{"".join(cells)}</tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TAN-Cell Parameter Sweep Report — {sweep_name_esc}</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #0f172a;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #10b981;
    --ok-bg: rgba(16, 185, 129, 0.14);
    --bad: #f43f5e;
    --bad-bg: rgba(244, 63, 94, 0.14);
    --opt: #fde047;
    --opt-bg: rgba(253, 224, 71, 0.14);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .header {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }}
  .title-block h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
  .meta-row {{ margin-top: 8px; display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.82rem; color: var(--muted); }}
  .meta-chip {{ background: var(--panel-alt); border: 1px solid var(--border); padding: 3px 9px; border-radius: 6px; }}
  .badge {{ padding: 7px 14px; border-radius: 8px; font-weight: 700; font-size: 0.86rem; letter-spacing: 0.04em; }}
  .badge-pass {{ background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(16, 185, 129, 0.45); }}
  .badge-fail {{ background: var(--bad-bg); color: var(--bad); border: 1px solid rgba(244, 63, 94, 0.45); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; }}
  .kpi-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi-opt {{ border-color: rgba(253, 224, 71, 0.5); background: linear-gradient(180deg, rgba(253, 224, 71, 0.06), var(--panel)); }}
  .kpi-label {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-value {{ font-size: 1.28rem; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--opt); margin-top: 4px; font-family: ui-monospace, monospace; }}
  .charts-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  @media (max-width: 980px) {{ .charts-grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .card-title {{ font-size: 1rem; font-weight: 600; margin: 0; }}
  .card-sub {{ font-size: 0.8rem; color: var(--muted); }}
  .chart-svg {{ width: 100%; height: auto; display: block; border-radius: 8px; border: 1px solid var(--border); }}
  .controls {{ display: flex; gap: 12px; align-items: center; font-size: 0.84rem; }}
  .controls button {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    cursor: pointer;
    font-size: 0.8rem;
  }}
  .controls button.active {{ border-color: var(--accent); color: var(--accent); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; background: var(--panel-alt); }}
  tr.row-opt {{ background: rgba(253, 224, 71, 0.08); }}
  tr.row-pareto {{ background: rgba(16, 185, 129, 0.06); }}
  .pill {{ font-size: 0.72rem; padding: 2px 7px; border-radius: 999px; font-weight: 600; }}
  .pill-ok {{ background: var(--ok-bg); color: var(--ok); }}
  .pill-bad {{ background: var(--bad-bg); color: var(--bad); }}
  .pill-opt {{ background: var(--opt-bg); color: var(--opt); border: 1px solid rgba(253, 224, 71, 0.45); }}
  .muted {{ color: var(--muted); }}
</style>
</head>
<body>
<div class="container">
  <header class="header">
    <div class="title-block">
      <h1>Parameter Sweep Explorer — {sweep_name_esc}</h1>
      <div class="meta-row">
        <span class="meta-chip">Backend: <strong>{backend_esc}</strong></span>
        <span class="meta-chip">Source: <strong>{source_esc}</strong></span>
        <span class="meta-chip">Grid Runs: <strong>{summary["n_runs"]}</strong></span>
        <span class="meta-chip">Pareto Frontier: <strong>{len(summary["pareto_frontier"])}</strong></span>
        <span class="meta-chip">Mode: <strong>{"fast" if summary["fast_mode"] else "full"}</strong></span>
      </div>
    </div>
    <div class="badge {badge_cls}">{badge_txt}</div>
  </header>

  <section class="kpi-grid">
    {opt_banner}
    {opt_metrics_cards}
    <div class="kpi-card"><div class="kpi-label">Feasible / Total Runs</div><div class="kpi-value">{summary["n_feasible"]} / {summary["n_runs"]}</div></div>
    <div class="kpi-card"><div class="kpi-label">Max R_cons (Sweep)</div><div class="kpi-value">{float(summary["max_R_cons"]):.2e}</div></div>
  </section>

  <section class="charts-grid">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Dose-Response &amp; Parameter Sensitivity</h2>
        <span class="card-sub">Gold ring = optimal operating point</span>
      </div>
      {svg_dose}
    </div>
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Pareto Trade-off Frontier</h2>
        <span class="card-sub">Dashed curve = non-dominated Pareto set</span>
      </div>
      {svg_pareto}
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2 class="card-title">Sweep Grid Results</h2>
      <div class="controls">
        <button id="btn-all" class="active" type="button">All Runs ({summary["n_runs"]})</button>
        <button id="btn-pareto" type="button">Pareto Only ({len(summary["pareto_frontier"])})</button>
      </div>
    </div>
    <div class="table-wrap">
      <table id="sweep-table">
        <thead><tr>{"".join(header_cells)}</tr></thead>
        <tbody>{"".join(body_rows)}</tbody>
      </table>
    </div>
  </section>
</div>

<script id="sweep-data" type="application/json">{json_blob}</script>
<script>
(function() {{
  const btnAll = document.getElementById("btn-all");
  const btnPareto = document.getElementById("btn-pareto");
  const rows = Array.from(document.querySelectorAll("#sweep-table tbody tr"));
  function setFilter(onlyPareto) {{
    btnAll.classList.toggle("active", !onlyPareto);
    btnPareto.classList.toggle("active", onlyPareto);
    for (const tr of rows) {{
      tr.style.display = (!onlyPareto || tr.dataset.pareto === "1") ? "" : "none";
    }}
  }}
  btnAll.addEventListener("click", () => setFilter(false));
  btnPareto.addEventListener("click", () => setFilter(true));
}})();
</script>
</body>
</html>
"""


def run_sweep(
    *,
    preset: Optional[str] = None,
    config_path: Optional[Union[str, Path]] = None,
    scenario: Optional[Union[ScenarioConfig, Mapping[str, Any]]] = None,
    spec_path: Optional[Union[str, Path]] = None,
    params: Optional[Union[Mapping[str, Sequence[Any]], Sequence[str]]] = None,
    out_dir: Union[str, Path],
    fast_mode: bool = False,
    export_vtk: bool = False,
    objectives: Optional[Any] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a declarative parameter sweep and write CSV, JSON, and standalone HTML artifacts."""
    spec_data: Optional[Dict[str, Any]] = None
    if spec_path is not None:
        if preset is not None or config_path is not None or scenario is not None:
            raise ValueError("Cannot combine --spec with --preset, --config, or inline scenario")
        spec_data = load_sweep_spec(spec_path)
        preset = spec_data["preset"]
        config_path = spec_data["config"]
        scenario = spec_data["scenario"]
        eff_fast = bool(fast_mode or spec_data["fast_mode"])
        eff_vtk = bool(export_vtk or spec_data["export_vtk"])
        if objectives is None:
            objectives = spec_data["objectives"]
        if name is None:
            name = spec_data["name"]
    else:
        eff_fast = bool(fast_mode)
        eff_vtk = bool(export_vtk)

    n_sources = sum(x is not None for x in (preset, config_path, scenario))
    if n_sources != 1:
        raise ValueError("Must specify exactly one of preset, config_path, scenario, or spec_path")

    if preset is not None:
        base_cfg = load_preset(preset)
        source_label = f"preset:{preset}"
    elif config_path is not None:
        resolved_cfg_path = _resolve_config_path(config_path)
        base_cfg = load_scenario(resolved_cfg_path)
        source_label = f"config:{sanitize_rel_path(resolved_cfg_path)}"
    else:
        if isinstance(scenario, ScenarioConfig):
            base_cfg = scenario
        else:
            assert isinstance(scenario, Mapping)
            base_cfg = ScenarioConfig.from_dict(scenario)
        source_label = f"inline:{base_cfg.name}"

    base_cfg.validate()

    # Merge spec params with CLI --param overrides
    merged_params: Dict[str, List[Any]] = {}
    if spec_data is not None:
        for k, v in spec_data["params"].items():
            merged_params[k] = list(v)

    if params is not None:
        if isinstance(params, Mapping):
            for k, v in params.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError(f"Sweep parameter key must be a non-empty string, got {k!r}")
                if isinstance(v, (str, bytes)) or not isinstance(v, Sequence) or len(v) == 0:
                    raise ValueError(f"Sweep parameter {k!r} values must be a non-empty sequence")
                merged_params[k.strip()] = list(v)
        else:
            cli_parsed = parse_param_overrides(list(params))
            for k, v in cli_parsed.items():
                merged_params[k] = v

    if not merged_params:
        raise ValueError("No sweep parameters provided; pass --param key=v1,v2,... or a --spec file")

    expanded = _expand_sweep_grid(base_cfg, merged_params)
    expanded_configs = [cfg for _, cfg in expanded]

    norm_objectives = _normalize_objectives(objectives)
    if norm_objectives is None:
        norm_objectives = _default_objectives(base_cfg.backend, expanded_configs)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runs_root = out_path / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    run_records: List[Dict[str, Any]] = []
    max_r_cons_sweep = 0.0
    all_physics_lock_passed = True

    for idx, (combo_params, cfg) in enumerate(expanded):
        run_id = f"run_{idx:03d}"
        run_dir = runs_root / run_id
        run_dir_rel = f"runs/{run_id}"

        res = run_scenario(cfg, run_dir, fast_mode=eff_fast)
        if eff_vtk:
            export_run_vtk(res, run_dir, config=cfg)

        metrics = _extract_run_metrics(res)
        r_cons_val = float(res.max_R_cons)
        if math.isfinite(r_cons_val):
            max_r_cons_sweep = max(max_r_cons_sweep, r_cons_val)
        else:
            max_r_cons_sweep = float("inf")
        if not res.physics_lock_passed or r_cons_val != 0.0:
            all_physics_lock_passed = False

        run_records.append(
            {
                "run_index": idx,
                "run_id": run_id,
                "run_dir": run_dir_rel,
                "params": dict(combo_params),
                "n_steps": int(res.n_steps),
                "trusted": bool(res.trusted),
                "max_R_cons": r_cons_val,
                "physics_lock_passed": bool(res.physics_lock_passed and r_cons_val == 0.0),
                "metrics": metrics,
                "is_pareto": False,
                "is_optimal": False,
                "pareto_distance": None,
            }
        )

    pareto_ids, optimal_point = _compute_pareto_and_optimal(run_records, norm_objectives)
    n_feasible = sum(1 for r in run_records if r["physics_lock_passed"])
    sweep_name = name.strip() if isinstance(name, str) and name.strip() else f"{base_cfg.name}_sweep"

    summary_raw: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "sweep_name": sweep_name,
        "backend": str(base_cfg.backend),
        "source": source_label,
        "fast_mode": bool(eff_fast),
        "export_vtk": bool(eff_vtk),
        "n_runs": len(run_records),
        "n_feasible": n_feasible,
        "all_physics_lock_passed": bool(all_physics_lock_passed),
        "max_R_cons": float(max_r_cons_sweep),
        "param_keys": list(merged_params.keys()),
        "param_grid": {k: list(v) for k, v in merged_params.items()},
        "objectives": list(norm_objectives),
        "pareto_frontier": pareto_ids,
        "optimal_point": optimal_point,
        "runs": run_records,
    }
    summary = _sanitize_payload(summary_raw)
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    _assert_no_leaks(summary_text, "sweep_summary.json")
    (out_path / "sweep_summary.json").write_text(summary_text, encoding="utf-8")

    # Write sweep_results.csv
    param_keys = list(summary["param_keys"])
    metric_keys_ordered: List[str] = []
    seen_m = set()
    for obj in summary["objectives"]:
        mk = obj["metric"]
        if mk not in seen_m:
            seen_m.add(mk)
            metric_keys_ordered.append(mk)
    for rec in summary["runs"]:
        for mk, mv in rec["metrics"].items():
            if mk not in seen_m and mv is not None:
                seen_m.add(mk)
                metric_keys_ordered.append(mk)

    csv_fields = (
        ["run_index", "run_id", "run_dir"]
        + [f"param_{pk}" for pk in param_keys]
        + ["n_steps", "trusted", "max_R_cons", "physics_lock_passed", "is_pareto", "is_optimal", "pareto_distance"]
        + metric_keys_ordered
    )
    csv_path = out_path / "sweep_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for rec in summary["runs"]:
            csv_row: Dict[str, Any] = {
                "run_index": rec["run_index"],
                "run_id": rec["run_id"],
                "run_dir": rec["run_dir"],
                "n_steps": rec["n_steps"],
                "trusted": rec["trusted"],
                "max_R_cons": rec["max_R_cons"],
                "physics_lock_passed": rec["physics_lock_passed"],
                "is_pareto": rec["is_pareto"],
                "is_optimal": rec["is_optimal"],
                "pareto_distance": "" if rec["pareto_distance"] is None else rec["pareto_distance"],
            }
            for pk in param_keys:
                csv_row[f"param_{pk}"] = rec["params"].get(pk, "")
            for mk in metric_keys_ordered:
                val = rec["metrics"].get(mk)
                csv_row[mk] = "" if val is None else val
            writer.writerow(csv_row)
    _assert_no_leaks(csv_path.read_text(encoding="utf-8"), "sweep_results.csv")

    # Write zero-CDN standalone sweep_report.html
    html_text = _render_sweep_html(summary)
    html_text = _sanitize_text_strict(html_text, strip_username=False)
    _assert_no_leaks(html_text, "sweep_report.html", check_username=True)
    (out_path / "sweep_report.html").write_text(html_text, encoding="utf-8", newline="\n")

    return summary


__all__ = [
    "load_sweep_spec",
    "parse_param_overrides",
    "run_sweep",
]
