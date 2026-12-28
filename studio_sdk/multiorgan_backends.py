"""Unified multi-organ & million-cell SoA backend adapters for studio_sdk v2."""

from __future__ import annotations

import os

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import getpass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_repo_paths() -> None:
    src_dir = str(_REPO_ROOT / "src")
    root_dir = str(_REPO_ROOT)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)


_bootstrap_repo_paths()

from immune_tme_demo.film_tan_model import (
    FiLMNumpyWeights,
    FiLMTANCell,
    extract_film_numpy_weights,
    film_tan_step_into,
)
from immune_tme_demo.tme_sim import (
    ACTIVE_MASS_THRESH,
    TMERegimeConfig,
    TMESimulator,
    compute_tme_conservation,
    compute_tme_metrics,
    get_regime_config,
)
from research_million_cell_scale.soa_m3_engine import (
    MillionCellTissueEngine,
    extract_frozen_m3_weights,
)
from research_phase1b_metabolism.metabolic_pk_model import (
    MetabolicPKTANCell,
    MetabolicSimConfig,
    extract_metabolic_numpy_weights,
    ion_trapping_factor_np,
    latent_bound_Bz as metabolic_latent_bound_Bz,
)
from research_phase1b_metabolism.multifield_pde_sim import (
    MultiFieldTissueSimulator,
    _build_cell_list_seq as _met_build_cell_list_seq,
    _cic_gather_4field_par as _met_cic_gather_par,
    _cic_gather_4field_seq as _met_cic_gather_seq,
    _compute_forces_and_rho_loc_par as _met_forces_par,
    _compute_forces_and_rho_loc_seq as _met_forces_seq,
    _compute_grid_grad_par as _met_grad_par,
    _compute_grid_grad_seq as _met_grad_seq,
    _eval_micro_model_nb as _met_eval_micro,
    _grid_acid_to_pH,
)
from research_phase3_cardiac_bocf.bocf_ep_solver import (
    DEFAULT_BOCF_PARAMS,
    build_anisotropic_myofibril_csr,
    measure_anisotropic_cv,
    run_untiled_bocf_csr,
    verify_laplacian_invariants,
)
from research_phase3_cardiac_bocf.cardiac_tan_model import (
    CardiacTANCell,
    CoupledCardiacSimulator,
    compute_cardiac_conservation_residual,
    compute_latent_bound_Bz as cardiac_latent_bound_Bz,
)
from tan_tissue.config import SimConfig
from tan_tissue.observables import compute_macro_observables
from tan_tissue.trust_diagnostics import (
    TriModalTrustMonitor,
    compute_latent_bound_Bz,
)

from .runner import (
    _FINAL_CELLS_COLUMNS,
    _TIMESERIES_COLUMNS,
    RunResult,
    _calibrate_trust_monitor,
    _classify_phenotype_strings,
    _scale_duration,
    _scale_step_index,
)
from .scenario import (
    DEFAULT_CHECKPOINT_REL,
    ScenarioConfig,
    ScheduledEvent,
    locate_checkpoint_file,
    sanitize_rel_path,
)

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_WIN_DRIVE_ANY_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[/\\]")
_ABS_UNIX_HOME_RE = re.compile("/(?:" + "Users|home" + ")/[^\\s\"'<>`,;)}\\]]+")
_UNIX_HOME_ANY_RE = re.compile("/(?:" + "Users|home" + ")/")
_HTTP_URL_RE = re.compile("ht" + "tps?://[^\\s\"'<>`]+", re.IGNORECASE)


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


def _sanitize_text_strict(text: str) -> str:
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
            raise ValueError(f"Non-finite floating-point value encountered in summary payload: {obj!r}")
        return fval
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _assert_no_private_paths(payload_str: str) -> None:
    if _WIN_DRIVE_ANY_RE.search(payload_str):
        raise ValueError("Sanitization check failed: Windows drive path detected in artifact payload")
    if _UNIX_HOME_ANY_RE.search(payload_str):
        raise ValueError("Sanitization check failed: Unix home path detected in artifact payload")
    for uname in _local_usernames():
        if uname in payload_str:
            raise ValueError("Sanitization check failed: local OS username detected in artifact payload")


def _sanitize_output_dir(output_dir: Union[str, Path]) -> str:
    p = Path(output_dir)
    try:
        rel = p.resolve().relative_to(_REPO_ROOT.resolve())
        rel_str = rel.as_posix()
        if rel_str and rel_str != ".":
            return _sanitize_text_strict(rel_str)
    except Exception:
        pass
    if not p.is_absolute():
        norm = p.as_posix().strip()
        if norm and not _WIN_DRIVE_ANY_RE.search(norm) and not norm.startswith("/"):
            return _sanitize_text_strict(norm)
    return _sanitize_text_strict(p.name or ".")


def _sanitize_checkpoint_source(raw_path: str, resolved_file: Optional[Path]) -> str:
    norm = raw_path.strip().replace("\\", "/")
    if norm == DEFAULT_CHECKPOINT_REL or norm.endswith("/" + DEFAULT_CHECKPOINT_REL):
        return DEFAULT_CHECKPOINT_REL
    if resolved_file is not None:
        try:
            rel = resolved_file.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
            if not _WIN_DRIVE_ANY_RE.search(rel) and not rel.startswith("/"):
                return _sanitize_text_strict(rel)
        except Exception:
            pass
    san = sanitize_rel_path(raw_path)
    return _sanitize_text_strict(san if san is not None else Path(norm).name)


def _make_run_result(
    *,
    scenario_name: str,
    backend: str,
    output_dir: str,
    checkpoint_source: str,
    n_steps: int,
    fast_mode: bool,
    trusted: bool,
    max_R_cons: float,
    physics_lock_passed: bool,
    summary: Dict[str, Any],
    timeseries: List[Dict[str, Any]],
    artifacts: Dict[str, str],
    final_coords_3d: np.ndarray,
    final_point_scalars: Dict[str, np.ndarray],
    final_c_grid: np.ndarray,
    final_p_grid: np.ndarray,
    domain_L: float,
    final_cell_type: np.ndarray,
    extra_fields: Dict[str, Any],
) -> RunResult:
    kwargs: Dict[str, Any] = {
        "scenario_name": str(scenario_name),
        "backend": str(backend),
        "output_dir": str(output_dir),
        "checkpoint_source": str(checkpoint_source),
        "n_steps": int(n_steps),
        "fast_mode": bool(fast_mode),
        "trusted": bool(trusted),
        "max_R_cons": float(max_R_cons),
        "physics_lock_passed": bool(physics_lock_passed),
        "summary": summary,
        "timeseries": timeseries,
        "artifacts": artifacts,
        "final_coords_3d": final_coords_3d,
        "final_point_scalars": final_point_scalars,
        "final_c_grid": final_c_grid,
        "final_p_grid": final_p_grid,
        "domain_L": float(domain_L),
        "final_cell_type": final_cell_type,
    }
    if "extra_fields" in getattr(RunResult, "__dataclass_fields__", {}):
        kwargs["extra_fields"] = dict(extra_fields)
        return RunResult(**kwargs)
    res = RunResult(**kwargs)
    setattr(res, "extra_fields", dict(extra_fields))
    return res


def _write_canonical_artifacts(
    *,
    out_path: Path,
    summary_raw: Dict[str, Any],
    timeseries: List[Dict[str, Any]],
    coords_3d: np.ndarray,
    w_fin: np.ndarray,
    d_fin: np.ndarray,
    ct_fin: np.ndarray,
    vmax_fin: np.ndarray,
    rp_fin: np.ndarray,
    rd_fin: np.ndarray,
    chi_fin: np.ndarray,
    c_grid_fin: np.ndarray,
    p_grid_fin: np.ndarray,
    domain_L: float,
    t_fin: float,
    n_steps_eff: int,
    history_t: List[float],
    history_M_alive: List[float],
    history_M_necr: List[float],
    history_c_min: List[float],
    history_R_cons: List[float],
    extra_npz_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    summary = _sanitize_payload(summary_raw)
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    _assert_no_private_paths(summary_text)
    (out_path / "summary.json").write_text(summary_text, encoding="utf-8")

    with (out_path / "timeseries.csv").open("w", encoding="utf-8", newline="") as f_ts:
        writer = csv.DictWriter(f_ts, fieldnames=list(_TIMESERIES_COLUMNS))
        writer.writeheader()
        for row in timeseries:
            writer.writerow({k: row[k] for k in _TIMESERIES_COLUMNS})

    n_fin = int(coords_3d.shape[0])
    phenotypes = _classify_phenotype_strings(w_fin, rp_fin, rd_fin)
    with (out_path / "final_cells.csv").open("w", encoding="utf-8", newline="") as f_cells:
        writer = csv.DictWriter(f_cells, fieldnames=list(_FINAL_CELLS_COLUMNS))
        writer.writeheader()
        for cid in range(n_fin):
            writer.writerow(
                {
                    "cell_id": cid,
                    "x": float(coords_3d[cid, 0]),
                    "y": float(coords_3d[cid, 1]),
                    "z": float(coords_3d[cid, 2]),
                    "w": float(w_fin[cid]),
                    "d": float(d_fin[cid]),
                    "cell_type": int(ct_fin[cid]),
                    "V_max": float(vmax_fin[cid]),
                    "r_prol": float(rp_fin[cid]),
                    "r_death": float(rd_fin[cid]),
                    "chi": float(chi_fin[cid]),
                    "phenotype": phenotypes[cid],
                }
            )

    npz_payload: Dict[str, Any] = {
        "coords_3d": coords_3d,
        "w": w_fin,
        "d": d_fin,
        "cell_type": ct_fin,
        "V_max": vmax_fin,
        "r_prol": rp_fin,
        "r_death": rd_fin,
        "chi": chi_fin,
        "c_grid": c_grid_fin,
        "p_grid": p_grid_fin,
        "domain_L": np.asarray(float(domain_L), dtype=np.float64),
        "t": np.asarray(float(t_fin), dtype=np.float64),
        "step": np.asarray(int(n_steps_eff), dtype=np.int64),
        "history_t": np.asarray(history_t, dtype=np.float64),
        "history_M_alive": np.asarray(history_M_alive, dtype=np.float64),
        "history_M_necr": np.asarray(history_M_necr, dtype=np.float64),
        "history_c_min": np.asarray(history_c_min, dtype=np.float64),
        "history_R_cons": np.asarray(history_R_cons, dtype=np.float64),
    }
    if extra_npz_arrays:
        for k, v in extra_npz_arrays.items():
            npz_payload[k] = np.asarray(v)
    np.savez_compressed(out_path / "snapshots.npz", **npz_payload)
    return summary


# ==============================================================================
# Mode 1: immune_tme (immune_tme_demo)
# ==============================================================================


_IMMUNE_REGIME_ALIAS: Dict[str, str] = {
    "hot_tme": "hot_inflamed",
    "hot_inflamed": "hot_inflamed",
    "cold_tme": "cold_excluded",
    "cold_excluded": "cold_excluded",
    "stromal_intervention": "intervention",
    "intervention": "intervention",
}


def _run_immune_tme(
    config: ScenarioConfig,
    out_path: Path,
    out_dir_rel: str,
    fast_mode: bool,
) -> RunResult:
    orig_n_steps = int(config.n_steps)
    n_steps_eff = min(orig_n_steps, max(10, orig_n_steps // 3)) if fast_mode else orig_n_steps
    G_eff = min(int(config.G), 48) if fast_mode else int(config.G)

    sim_cfg = SimConfig(
        L=float(config.L),
        G=int(G_eff),
        dt=float(config.dt),
        l0_um=float(config.l0_um),
        M_pde=int(config.M_pde),
        K_rb=int(config.K_rb),
        c_ext_norm=float(config.c_ext),
        rho_seal=float(config.rho_seal),
        M_mech=int(config.M_mech),
        r_eq=float(config.r_eq),
        r_cut=float(config.r_cut),
    )

    model = FiLMTANCell(
        sim_cfg,
        latent_integrator="exp_euler",
        lambda_max=config.lambda_max,
        init_preset="tme_biophysical",
        seed=42,
    )
    ckpt_spec = config.checkpoint_path
    if ckpt_spec is None:
        model.eval()
        weights: FiLMNumpyWeights = extract_film_numpy_weights(model, dtype=np.float64)
        checkpoint_source = "tme_biophysical"
    else:
        ckpt_file = locate_checkpoint_file(ckpt_spec)
        if ckpt_file is None:
            raise FileNotFoundError(f"Checkpoint not found: {sanitize_rel_path(ckpt_spec)}")
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_name" in payload:
            ckpt_model_name = str(payload["model_name"]).strip().upper()
            if ckpt_model_name not in ("FILMTAN", "FILM_TAN", "FILM"):
                raise ValueError(
                    f"Checkpoint model_name={payload['model_name']!r} is incompatible with immune_tme FiLMTAN backend"
                )
        if not isinstance(payload, dict) or "state_dict" not in payload:
            state_dict = payload
        else:
            state_dict = payload["state_dict"]
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        weights = extract_film_numpy_weights(model, dtype=np.float64)
        checkpoint_source = _sanitize_checkpoint_source(ckpt_spec, ckpt_file)

    trust_weights = weights.backbone
    W = int(trust_weights.window_size)

    tp = config.tme_params
    raw_regime = str(tp.get("regime", "stromal_intervention")).strip().lower()
    canon_regime = _IMMUNE_REGIME_ALIAS.get(raw_regime, "intervention")
    base_cfg = get_regime_config(canon_regime, seed=int(config.seed))

    raw_tumor = int(tp.get("n_tumor", base_cfg.n_tumor))
    raw_tcell = int(tp.get("n_tcell", base_cfg.n_tcell))
    raw_mac = int(tp.get("n_macrophage", base_cfg.n_macrophage))
    raw_caf = int(tp.get("n_caf", base_cfg.n_caf))
    if fast_mode:
        n_tumor = min(raw_tumor, max(8, int(round(raw_tumor * 0.45)))) if raw_tumor > 0 else 0
        n_tcell = min(raw_tcell, max(8, int(round(raw_tcell * 0.45)))) if raw_tcell > 0 else 0
        n_mac = min(raw_mac, max(8, int(round(raw_mac * 0.45)))) if raw_mac > 0 else 0
        n_caf = min(raw_caf, max(8, int(round(raw_caf * 0.45)))) if raw_caf > 0 else 0
    else:
        n_tumor, n_tcell, n_mac, n_caf = raw_tumor, raw_tcell, raw_mac, raw_caf

    has_intervention_event = any(ev.event_type == "stromal_intervention" for ev in config.events)
    if has_intervention_event:
        eff_intervention_step: Optional[int] = None
    else:
        raw_int_step = tp.get("intervention_step", base_cfg.intervention_step)
        if raw_int_step is not None:
            eff_intervention_step = (
                _scale_step_index(int(raw_int_step), orig_n_steps, n_steps_eff)
                if fast_mode
                else int(raw_int_step)
            )
        else:
            eff_intervention_step = None

    tme_cfg = TMERegimeConfig(
        L=float(config.L),
        G=int(G_eff),
        dt=float(config.dt),
        M_pde=int(config.M_pde),
        K_rb=int(config.K_rb),
        M_mech=int(config.M_mech),
        c_ext=float(config.c_ext),
        rho_seal=float(config.rho_seal),
        r_eq=float(config.r_eq),
        r_cut=float(config.r_cut),
        w_init=float(config.w_init),
        W=W,
        name=str(canon_regime),
        n_tumor=n_tumor,
        n_tcell=n_tcell,
        n_macrophage=n_mac,
        n_caf=n_caf,
        max_cells=max(int(config.max_cells), n_tumor + n_tcell + n_mac + n_caf),
        chemokine_secretion_scale=float(
            tp.get("chemokine_secretion_scale", base_cfg.chemokine_secretion_scale)
        ),
        caf_barrier_strength=float(tp.get("caf_barrier_strength", base_cfg.caf_barrier_strength)),
        caf_rep_extra=float(tp.get("caf_rep_extra", base_cfg.caf_rep_extra)),
        killing_boost=float(tp.get("killing_boost", base_cfg.killing_boost)),
        intervention_step=eff_intervention_step,
        post_chemokine_secretion_scale=base_cfg.post_chemokine_secretion_scale,
        post_caf_barrier_strength=base_cfg.post_caf_barrier_strength,
        post_caf_rep_extra=base_cfg.post_caf_rep_extra,
        post_killing_boost=base_cfg.post_killing_boost,
        n_steps=int(n_steps_eff),
        R_tumor=float(tp.get("R_tumor", min(0.25, 0.5 * float(config.L)))),
    )

    tme_sim = TMESimulator(tme_cfg, weights, use_numba=True)
    tme_state = tme_sim.init_state(seed=int(config.seed))

    m_init = np.clip(tme_state.w + tme_state.d, 0.0, 1.0)
    act_init = m_init >= ACTIVE_MASS_THRESH
    u0 = (
        tme_state.H[act_init, -1, :].copy()
        if np.any(act_init)
        else np.zeros((0, 4), dtype=np.float64)
    )

    monitor = TriModalTrustMonitor(
        tau_cons=float(config.tau_cons),
        tau_ood=float(config.tau_ood),
        tau_ens=float(config.tau_ens),
    )
    if config.enable_trust_monitor:
        _calibrate_trust_monitor(monitor, u0, config, trust_weights, W)

    b_z_opt = compute_latent_bound_Bz(trust_weights)
    b_z_val = float(b_z_opt) if b_z_opt is not None else 0.0

    events_by_step: Dict[int, List[Tuple[int, int, ScheduledEvent]]] = {}
    for ev in config.events:
        s_step = _scale_step_index(int(ev.step), orig_n_steps, n_steps_eff) if fast_mode else int(ev.step)
        events_by_step.setdefault(s_step, []).append((s_step, int(ev.step), ev))

    c_base = float(config.c_ext)
    c_running_max = max(c_base, 0.0)
    c_overrides: List[Tuple[Optional[int], float]] = []

    events_applied: List[Dict[str, Any]] = []
    timeseries: List[Dict[str, Any]] = []
    history_t: List[float] = []
    history_M_alive: List[float] = []
    history_M_necr: List[float] = []
    history_c_min: List[float] = []
    history_R_cons: List[float] = []

    max_R_cons = 0.0
    max_d_ood = 0.0
    max_sigma_ens = 0.0
    max_z_inf = 0.0
    all_trusted = True
    zero_nan_inf = True

    for step_idx in range(n_steps_eff):
        c_overrides = [(exp, val) for (exp, val) in c_overrides if exp is None or step_idx < exp]

        for s_step, orig_step, ev in events_by_step.get(step_idx, ()):
            ev_rec: Dict[str, Any] = {
                "step": int(s_step),
                "original_step": int(orig_step),
                "event_type": str(ev.event_type),
                "params": dict(ev.params),
            }
            if ev.event_type == "hypoxia_step":
                if "duration_steps" in ev.params:
                    dur_raw = int(ev.params["duration_steps"])
                    dur_eff = _scale_duration(dur_raw, orig_n_steps, n_steps_eff) if fast_mode else dur_raw
                    exp_step: Optional[int] = step_idx + dur_eff
                    ev_rec["duration_steps_effective"] = int(dur_eff)
                else:
                    exp_step = None
                c_overrides.append((exp_step, float(ev.params["c_ext"])))
            elif ev.event_type == "stromal_intervention":
                if "chemokine_secretion_scale" in ev.params:
                    tme_sim.cfg.chemokine_secretion_scale = float(ev.params["chemokine_secretion_scale"])
                if "caf_barrier_strength" in ev.params:
                    tme_sim.cfg.caf_barrier_strength = float(ev.params["caf_barrier_strength"])
                if "caf_rep_extra" in ev.params:
                    tme_sim.cfg.caf_rep_extra = float(ev.params["caf_rep_extra"])
                if "killing_boost" in ev.params:
                    tme_sim.cfg.killing_boost = float(ev.params["killing_boost"])
            events_applied.append(ev_rec)

        c_ext_cur = c_overrides[-1][1] if c_overrides else c_base
        c_running_max = max(c_running_max, c_ext_cur)

        tme_sim.cfg.c_ext = float(c_ext_cur)
        tme_state, aux = tme_sim.step(tme_state)
        t_cur = float(tme_state.t)

        m_all = np.clip(tme_state.w + tme_state.d, 0.0, 1.0)
        active_mask = m_all >= ACTIVE_MASS_THRESH
        n_act = int(np.sum(active_mask))
        xy_act = tme_state.x[active_mask]
        z_act = tme_state.z[active_mask]
        H_act = tme_state.H[active_mask]
        u_act = H_act[:, -1, :] if n_act > 0 else np.zeros((0, 4), dtype=np.float64)
        w_act = tme_state.w[active_mask]
        d_act = tme_state.d[active_mask]
        v_max_arr = aux["V_max"]
        r_prol_arr = aux["r_prol"]
        r_death_arr = aux["r_death"]
        c_grid = tme_state.c_grid
        q_grid = tme_state.q_grid
        n_divisions = int(aux["n_divisions"])

        if n_act > 0:
            obs = compute_macro_observables(
                xy_act,
                w_act,
                d_act,
                np.zeros((n_act,), dtype=np.float64),
                np.zeros((n_act,), dtype=np.float64),
                L=float(config.L),
                r_eq=float(config.r_eq),
                hard_mode=True,
            )
            m_alive = float(obs["M_alive"])
            m_necr = float(obs["M_necr"])
            m_tot = float(obs["M_tot"])
            r_eff = float(obs["R_eff"])
        else:
            m_alive, m_necr, m_tot, r_eff = 0.0, 0.0, 0.0, 0.0

        tme_m = compute_tme_metrics(tme_state)
        core_tcell_val = float(tme_m["core_tcell_infiltration"])
        tumor_surv_val = float(tme_m["tumor_survival"])

        cons_tme = compute_tme_conservation(
            v_max_arr,
            r_prol_arr,
            r_death_arr,
            c_grid,
            q_grid,
            c_ext=float(c_running_max),
        )
        r_cons = float(cons_tme["R_cons"])

        if config.enable_trust_monitor:
            report = monitor.evaluate_step(
                V_max=v_max_arr,
                r_prol=r_prol_arr,
                r_death=r_death_arr,
                c_grid=c_grid,
                p_grid=q_grid,
                c_max_bound=float(c_running_max),
                p_max_bound=None,
                u=u_act,
                z=z_act,
                H=H_act,
                model_or_weights=trust_weights,
                dt=float(config.dt),
            )
            r_cons = max(r_cons, float(report.R_cons))
            d_ood = float(report.D_OOD)
            sigma_ens = float(report.sigma_ens)
            step_trusted = bool(report.trusted and r_cons <= float(config.tau_cons))
            if report.B_z is not None:
                b_z_val = float(report.B_z)
        else:
            d_ood = 0.0
            sigma_ens = 0.0
            step_trusted = bool(math.isfinite(r_cons) and r_cons <= float(config.tau_cons))

        z_inf_max = (
            float(np.max(np.abs(z_act)))
            if z_act.size > 0 and np.all(np.isfinite(z_act))
            else (0.0 if z_act.size == 0 else float("inf"))
        )
        c_min = float(np.min(c_grid)) if c_grid.size > 0 else 0.0
        c_max = float(np.max(c_grid)) if c_grid.size > 0 else 0.0
        q_min = float(np.min(q_grid)) if q_grid.size > 0 else 0.0
        q_max = float(np.max(q_grid)) if q_grid.size > 0 else 0.0

        step_scalars = (
            t_cur,
            m_alive,
            m_necr,
            m_tot,
            r_eff,
            c_min,
            c_max,
            q_min,
            q_max,
            z_inf_max,
            b_z_val,
            r_cons,
            d_ood,
            sigma_ens,
            core_tcell_val,
            tumor_surv_val,
        )
        if not all(math.isfinite(v) for v in step_scalars):
            zero_nan_inf = False

        max_R_cons = max(max_R_cons, r_cons) if math.isfinite(r_cons) else float("inf")
        max_d_ood = max(max_d_ood, d_ood) if math.isfinite(d_ood) else max_d_ood
        max_sigma_ens = max(max_sigma_ens, sigma_ens) if math.isfinite(sigma_ens) else max_sigma_ens
        max_z_inf = max(max_z_inf, z_inf_max) if math.isfinite(z_inf_max) else max_z_inf
        if not step_trusted:
            all_trusted = False

        row: Dict[str, Any] = {
            "step": int(step_idx + 1),
            "t": t_cur,
            "n_active": int(n_act),
            "M_alive": m_alive,
            "M_necr": m_necr,
            "M_tot": m_tot,
            "R_eff": r_eff,
            "c_min": c_min,
            "c_max": c_max,
            "p_min": q_min,
            "p_max": q_max,
            "z_inf_max": z_inf_max,
            "B_z": b_z_val,
            "R_cons": r_cons,
            "D_OOD": d_ood,
            "sigma_ens": sigma_ens,
            "trusted": bool(step_trusted),
            "c_ext": float(c_ext_cur),
            "p_ext": float(config.p_ext),
            "n_divisions": int(n_divisions),
            "core_tcell_infiltration": core_tcell_val,
            "tumor_survival": tumor_surv_val,
            "angular_gap_fill": 0.0,
            "scratch_gap_um": 0.0,
        }
        timeseries.append(row)
        history_t.append(t_cur)
        history_M_alive.append(m_alive)
        history_M_necr.append(m_necr)
        history_c_min.append(c_min)
        history_R_cons.append(r_cons)

    t_fin = float(tme_state.t)
    m_all_fin = np.clip(tme_state.w + tme_state.d, 0.0, 1.0)
    act_mask = m_all_fin >= ACTIVE_MASS_THRESH
    n_fin = int(np.sum(act_mask))
    coords_3d = np.zeros((n_fin, 3), dtype=np.float64)
    if n_fin > 0:
        coords_3d[:, :2] = tme_state.x[act_mask]
    w_fin = tme_state.w[act_mask].copy()
    d_fin = tme_state.d[act_mask].copy()
    ct_fin = tme_state.cell_type[act_mask].astype(np.uint8, copy=True)

    if n_fin > 0:
        H_act_fin = tme_state.H[act_mask]
        z_act_fin = tme_state.z[act_mask]
        u_act_fin = H_act_fin[:, -1, :]
        zn_tmp = np.zeros_like(z_act_fin)
        Hn_tmp = np.zeros_like(H_act_fin)
        vmax_fin = np.zeros((n_fin,), dtype=np.float64)
        rp_fin = np.zeros((n_fin,), dtype=np.float64)
        rd_fin = np.zeros((n_fin,), dtype=np.float64)
        chi_fin = np.zeros((n_fin,), dtype=np.float64)
        rkill_tmp = np.zeros((n_fin,), dtype=np.float64)
        film_tan_step_into(
            np.ascontiguousarray(u_act_fin, dtype=np.float64),
            np.ascontiguousarray(z_act_fin, dtype=np.float64),
            np.ascontiguousarray(H_act_fin, dtype=np.float64),
            np.ascontiguousarray(ct_fin, dtype=np.uint8),
            n_fin,
            weights,
            float(config.dt),
            zn_tmp,
            Hn_tmp,
            vmax_fin,
            rp_fin,
            rd_fin,
            chi_fin,
            rkill_tmp,
        )
    else:
        vmax_fin = np.zeros((0,), dtype=np.float64)
        rp_fin = np.zeros((0,), dtype=np.float64)
        rd_fin = np.zeros((0,), dtype=np.float64)
        chi_fin = np.zeros((0,), dtype=np.float64)

    c_grid_fin = tme_state.c_grid.copy()
    q_grid_fin = tme_state.q_grid.copy()
    final_tme_m = compute_tme_metrics(tme_state)

    for arr in (coords_3d, w_fin, d_fin, vmax_fin, rp_fin, rd_fin, chi_fin, c_grid_fin, q_grid_fin):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            zero_nan_inf = False

    m_mech_ok = bool(int(config.M_mech) >= 5)
    exp_euler_ok = bool(config.latent_integrator == "exp_euler")
    r_cons_zero = bool(math.isfinite(max_R_cons) and max_R_cons == 0.0)
    physics_lock_passed = bool(m_mech_ok and exp_euler_ok and r_cons_zero and zero_nan_inf)

    last_row = timeseries[-1]
    final_metrics: Dict[str, Any] = {
        "n_active": int(last_row["n_active"]),
        "M_alive": float(last_row["M_alive"]),
        "M_necr": float(last_row["M_necr"]),
        "M_tot": float(last_row["M_tot"]),
        "R_eff": float(last_row["R_eff"]),
        "c_min": float(last_row["c_min"]),
        "c_max": float(last_row["c_max"]),
        "p_min": float(last_row["p_min"]),
        "p_max": float(last_row["p_max"]),
        "core_tcell_infiltration": float(final_tme_m["core_tcell_infiltration"]),
        "tumor_survival": float(final_tme_m["tumor_survival"]),
        "tumor_count": float(final_tme_m["tumor_count"]),
        "tcell_count": float(final_tme_m["tcell_count"]),
        "macrophage_count": float(final_tme_m["macrophage_count"]),
        "caf_count": float(final_tme_m["caf_count"]),
        "mean_q": float(final_tme_m["mean_q"]),
        "max_q": float(final_tme_m["max_q"]),
        "regime": str(canon_regime),
        "angular_gap_fill": None,
        "scratch_gap_um": None,
    }

    artifacts: Dict[str, str] = {
        "summary": "summary.json",
        "timeseries": "timeseries.csv",
        "final_cells": "final_cells.csv",
        "snapshots": "snapshots.npz",
    }

    summary_raw: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "scenario_name": str(config.name),
        "description": str(config.description),
        "backend": str(config.backend),
        "mode": str(config.mode or config.backend),
        "regime": str(canon_regime),
        "fast_mode": bool(fast_mode),
        "checkpoint_source": str(checkpoint_source),
        "seed": int(config.seed),
        "domain": {
            "L": float(config.L),
            "G": int(G_eff),
            "dt": float(config.dt),
            "M_mech": int(config.M_mech),
            "latent_integrator": str(config.latent_integrator),
            "rho_seal": float(config.rho_seal),
        },
        "guardrails": {
            "M_mech_ok": m_mech_ok,
            "exp_euler_ok": exp_euler_ok,
            "R_cons_zero": r_cons_zero,
            "zero_nan_inf": zero_nan_inf,
            "all_passed": physics_lock_passed,
        },
        "invariants": {
            "max_R_cons": float(max_R_cons),
            "max_D_OOD": float(max_d_ood),
            "max_sigma_ens": float(max_sigma_ens),
            "max_z_inf": float(max_z_inf),
            "B_z": float(b_z_val),
            "slot_overflow_count": 0,
            "all_trusted": bool(all_trusted),
        },
        "final_metrics": final_metrics,
        "events_applied": events_applied,
        "artifacts": dict(artifacts),
    }

    summary = _write_canonical_artifacts(
        out_path=out_path,
        summary_raw=summary_raw,
        timeseries=timeseries,
        coords_3d=coords_3d,
        w_fin=w_fin,
        d_fin=d_fin,
        ct_fin=ct_fin,
        vmax_fin=vmax_fin,
        rp_fin=rp_fin,
        rd_fin=rd_fin,
        chi_fin=chi_fin,
        c_grid_fin=c_grid_fin,
        p_grid_fin=q_grid_fin,
        domain_L=float(config.L),
        t_fin=t_fin,
        n_steps_eff=n_steps_eff,
        history_t=history_t,
        history_M_alive=history_M_alive,
        history_M_necr=history_M_necr,
        history_c_min=history_c_min,
        history_R_cons=history_R_cons,
        extra_npz_arrays={"q_grid": q_grid_fin},
    )

    final_point_scalars: Dict[str, np.ndarray] = {
        "w": w_fin,
        "d": d_fin,
        "cell_type": ct_fin.astype(np.float64),
        "V_max": vmax_fin,
        "r_prol": rp_fin,
        "r_death": rd_fin,
        "chi": chi_fin,
    }
    return _make_run_result(
        scenario_name=str(config.name),
        backend=str(config.backend),
        output_dir=out_dir_rel,
        checkpoint_source=str(checkpoint_source),
        n_steps=int(n_steps_eff),
        fast_mode=bool(fast_mode),
        trusted=bool(all_trusted),
        max_R_cons=float(max_R_cons),
        physics_lock_passed=bool(physics_lock_passed),
        summary=summary,
        timeseries=timeseries,
        artifacts=artifacts,
        final_coords_3d=coords_3d,
        final_point_scalars=final_point_scalars,
        final_c_grid=c_grid_fin,
        final_p_grid=q_grid_fin,
        domain_L=float(config.L),
        final_cell_type=ct_fin,
        extra_fields={"field_kind": "chemokine", "chemokine_grid": q_grid_fin.copy()},
    )


# ==============================================================================
# Mode 2: warburg_metabolism (research_phase1b_metabolism)
# ==============================================================================


def _run_warburg_metabolism(
    config: ScenarioConfig,
    out_path: Path,
    out_dir_rel: str,
    fast_mode: bool,
) -> RunResult:
    mp = config.metabolism_params
    p_ext_eff = float(mp.get("drug_dose", config.p_ext))
    drug_type = str(mp.get("drug_type", "weak_base"))
    alkalization = bool(int(mp.get("alkalization", 0)))
    gamma_buf = float(mp.get("gamma_buf", 10.0 if alkalization else 1.0))
    g_ext = float(mp.get("g_ext", 1.0))
    h_ext = float(mp.get("h_ext", 0.0))
    pH_i = float(mp.get("pH_i", 7.2))
    pKa_opt: Optional[float] = float(mp["pKa"]) if "pKa" in mp else None
    t_pre_raw = int(mp.get("t_pre", 24))
    t_pre_eff = min(t_pre_raw, 6) if fast_mode else t_pre_raw

    orig_n_steps = int(config.n_steps)
    n_steps_eff = min(orig_n_steps, max(10, orig_n_steps // 3)) if fast_mode else orig_n_steps
    G_eff = min(int(config.G), 48) if fast_mode else int(config.G)
    if fast_mode:
        n_cells_eff = min(int(config.n_cells), 200)
        init_radius_eff = float(config.init_radius) * math.sqrt(
            n_cells_eff / max(1, int(config.n_cells))
        )
    else:
        n_cells_eff = int(config.n_cells)
        init_radius_eff = float(config.init_radius)

    met_cfg_kwargs: Dict[str, Any] = {
        "L": float(config.L),
        "G": int(G_eff),
        "dt": float(config.dt),
        "l0_um": float(config.l0_um),
        "M_pde": int(config.M_pde),
        "K_rb": int(config.K_rb),
        "M_mech": int(config.M_mech),
        "r_eq": float(config.r_eq),
        "r_cut": float(config.r_cut),
        "rho_seal": float(config.rho_seal),
        "c_ext": float(config.c_ext),
        "g_ext": g_ext,
        "h_ext": h_ext,
        "p_ext": p_ext_eff,
        "gamma_buf": gamma_buf,
        "pH_i": pH_i,
        "drug_type": drug_type,
        "lambda_max": config.lambda_max,
    }
    if pKa_opt is not None:
        if drug_type == "weak_base":
            met_cfg_kwargs["pka_weak_base"] = pKa_opt
        elif drug_type == "weak_acid":
            met_cfg_kwargs["pka_weak_acid"] = pKa_opt
    met_cfg = MetabolicSimConfig(**met_cfg_kwargs)

    model = MetabolicPKTANCell(
        met_cfg,
        latent_integrator="exp_euler",
        lambda_max=config.lambda_max,
        init_preset="warburg_pk_biophysical",
    )
    if config.checkpoint_path is None:
        model.eval()
        checkpoint_source = "warburg_pk_biophysical"
    else:
        ckpt_file = locate_checkpoint_file(config.checkpoint_path)
        if ckpt_file is None:
            raise FileNotFoundError(f"Checkpoint not found: {sanitize_rel_path(config.checkpoint_path)}")
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_name" in payload:
            cm = str(payload["model_name"]).strip().upper()
            if cm != "METABOLIC_TAN":
                raise ValueError(
                    f"Checkpoint model_name={payload['model_name']!r} is incompatible with warburg_metabolism"
                )
            sd = payload.get("state_dict", payload)
        else:
            raise ValueError("warburg_metabolism requires checkpoint_path=None or a METABOLIC_TAN checkpoint")
        model.load_state_dict(sd, strict=True)
        model.eval()
        checkpoint_source = _sanitize_checkpoint_source(config.checkpoint_path, ckpt_file)

    weights = extract_metabolic_numpy_weights(model, dtype=np.float64)
    b_z_val = float(metabolic_latent_bound_Bz(model))

    sim_cap = max(int(config.max_cells), n_cells_eff * 2, 1024)
    sim = MultiFieldTissueSimulator(met_cfg, weights, max_cells=sim_cap)
    sim.warmup(weights)
    sim.init_spheroid(
        n_active=n_cells_eff,
        radius=init_radius_eff,
        c_ext=float(config.c_ext),
        g_ext=g_ext,
        h_ext=h_ext,
        p_ext=0.0,
        seed=int(config.seed),
        w_init=float(config.w_init),
        weights=weights,
    )

    max_R_cons = 0.0
    max_z_inf = 0.0
    zero_nan_inf = True

    for _ in range(t_pre_eff):
        st_pre = sim.step(
            weights=weights,
            c_ext=float(config.c_ext),
            g_ext=g_ext,
            h_ext=h_ext,
            p_ext=0.0,
            gamma_buf=1.0,
            drug_type=drug_type,
        )
        r_pre = float(st_pre["R_cons"])
        z_pre = float(st_pre["z_inf_max"])
        if not math.isfinite(r_pre) or not math.isfinite(z_pre):
            zero_nan_inf = False
        max_R_cons = max(max_R_cons, r_pre) if math.isfinite(r_pre) else float("inf")
        max_z_inf = max(max_z_inf, z_pre) if math.isfinite(z_pre) else max_z_inf

    M_pre = float(np.sum(sim.w[: sim.n_active])) if sim.n_active > 0 else 0.0
    diag_pre = sim._compute_diagnostics(
        n=sim.n_active,
        c_ext=float(config.c_ext),
        g_ext=g_ext,
        p_ext=0.0,
        k_div=0,
        delta_w_mit=0.0,
        delta_m_drug_mit=0.0,
        has_rates=False,
    )
    pre_equilibration_info: Dict[str, Any] = {
        "t_pre_steps": int(t_pre_eff),
        "M_pre": float(M_pre),
        "n_active_pre": int(sim.n_active),
        "pH_core_mean": float(diag_pre["pH_core_mean"]),
        "pH_rim_mean": float(diag_pre["pH_rim_mean"]),
    }

    events_by_step: Dict[int, List[Tuple[int, int, ScheduledEvent]]] = {}
    for ev in config.events:
        s_step = _scale_step_index(int(ev.step), orig_n_steps, n_steps_eff) if fast_mode else int(ev.step)
        events_by_step.setdefault(s_step, []).append((s_step, int(ev.step), ev))

    c_base = float(config.c_ext)
    c_running_max = max(c_base, 0.0)
    p_running_max = max(p_ext_eff, 0.0)
    c_overrides: List[Tuple[Optional[int], float]] = []

    events_applied: List[Dict[str, Any]] = []
    timeseries: List[Dict[str, Any]] = []
    history_t: List[float] = []
    history_M_alive: List[float] = []
    history_M_necr: List[float] = []
    history_c_min: List[float] = []
    history_R_cons: List[float] = []

    st_last: Dict[str, Any] = diag_pre
    for step_idx in range(n_steps_eff):
        c_overrides = [(exp, val) for (exp, val) in c_overrides if exp is None or step_idx < exp]

        for s_step, orig_step, ev in events_by_step.get(step_idx, ()):
            ev_rec: Dict[str, Any] = {
                "step": int(s_step),
                "original_step": int(orig_step),
                "event_type": str(ev.event_type),
                "params": dict(ev.params),
            }
            if ev.event_type == "hypoxia_step":
                if "duration_steps" in ev.params:
                    dur_raw = int(ev.params["duration_steps"])
                    dur_eff = _scale_duration(dur_raw, orig_n_steps, n_steps_eff) if fast_mode else dur_raw
                    exp_step: Optional[int] = step_idx + dur_eff
                    ev_rec["duration_steps_effective"] = int(dur_eff)
                else:
                    exp_step = None
                c_overrides.append((exp_step, float(ev.params["c_ext"])))
            events_applied.append(ev_rec)

        c_ext_cur = c_overrides[-1][1] if c_overrides else c_base
        c_running_max = max(c_running_max, c_ext_cur)

        n_pre_step = int(sim.n_active)
        st_last = sim.step(
            weights=weights,
            c_ext=float(c_ext_cur),
            g_ext=g_ext,
            h_ext=h_ext,
            p_ext=p_ext_eff,
            gamma_buf=gamma_buf,
            drug_type=drug_type,
        )
        n_act = int(sim.n_active)
        t_cur = float(sim.t)

        r_cons_env, _ = sim._compute_conservation_R_cons(
            n_pre=n_pre_step,
            n_post=n_act,
            c_ext=float(c_running_max),
            g_ext=g_ext,
            p_ext=float(p_running_max),
            delta_w_mit=0.0,
            delta_m_drug_mit=0.0,
            has_rates=(n_pre_step > 0),
        )
        r_cons = float(r_cons_env)

        if n_act > 0:
            obs = compute_macro_observables(
                sim.x[:n_act],
                sim.w[:n_act],
                sim.d[:n_act],
                np.zeros((n_act,), dtype=np.float64),
                np.zeros((n_act,), dtype=np.float64),
                L=float(config.L),
                r_eq=float(config.r_eq),
                hard_mode=True,
            )
            m_alive = float(obs["M_alive"])
            m_necr = float(obs["M_necr"])
            m_tot = float(obs["M_tot"])
            r_eff = float(obs["R_eff"])
            z_inf_max = float(np.max(np.abs(sim.z[:n_act])))
        else:
            m_alive, m_necr, m_tot, r_eff, z_inf_max = 0.0, 0.0, 0.0, 0.0, 0.0

        c_min = float(np.min(sim.c_grid))
        c_max = float(np.max(sim.c_grid))
        p_min = float(np.min(sim.p_grid))
        p_max = float(np.max(sim.p_grid))
        step_trusted = bool(math.isfinite(r_cons) and r_cons <= float(config.tau_cons))

        step_scalars = (
            t_cur,
            m_alive,
            m_necr,
            m_tot,
            r_eff,
            c_min,
            c_max,
            p_min,
            p_max,
            z_inf_max,
            b_z_val,
            r_cons,
        )
        if not all(math.isfinite(v) for v in step_scalars):
            zero_nan_inf = False

        max_R_cons = max(max_R_cons, r_cons) if math.isfinite(r_cons) else float("inf")
        max_z_inf = max(max_z_inf, z_inf_max) if math.isfinite(z_inf_max) else max_z_inf

        row: Dict[str, Any] = {
            "step": int(step_idx + 1),
            "t": t_cur,
            "n_active": n_act,
            "M_alive": m_alive,
            "M_necr": m_necr,
            "M_tot": m_tot,
            "R_eff": r_eff,
            "c_min": c_min,
            "c_max": c_max,
            "p_min": p_min,
            "p_max": p_max,
            "z_inf_max": z_inf_max,
            "B_z": b_z_val,
            "R_cons": r_cons,
            "D_OOD": 0.0,
            "sigma_ens": 0.0,
            "trusted": bool(step_trusted),
            "c_ext": float(c_ext_cur),
            "p_ext": float(p_ext_eff),
            "n_divisions": int(st_last.get("n_divisions", 0)),
            "core_tcell_infiltration": 0.0,
            "tumor_survival": float(m_alive / max(M_pre, 1e-12)),
            "angular_gap_fill": 0.0,
            "scratch_gap_um": 0.0,
        }
        timeseries.append(row)
        history_t.append(t_cur)
        history_M_alive.append(m_alive)
        history_M_necr.append(m_necr)
        history_c_min.append(c_min)
        history_R_cons.append(r_cons)

    n_fin = int(sim.n_active)
    t_fin = float(sim.t)
    coords_3d = np.zeros((n_fin, 3), dtype=np.float64)
    if n_fin > 0:
        coords_3d[:, :2] = sim.x[:n_fin]
        # Re-evaluate micro rates across all n_fin active cells (handles post-mitosis daughters)
        np.clip(sim.w[:n_fin] + sim.d[:n_fin], 0.0, 1.0, out=sim._m_buf[:n_fin])
        _met_build_cell_list_seq(
            sim.x,
            n_fin,
            met_cfg.L,
            1.0 / sim._h_bin,
            sim._n_bins_x,
            sim._cell_bin,
            sim._bin_counts,
            sim._bin_offsets,
            sim._bin_cursor,
            sim._sorted_idx,
        )
        forces_fn = _met_forces_seq if n_fin <= 2048 else _met_forces_par
        forces_fn(
            sim.x,
            sim._m_buf,
            n_fin,
            sim._n_bins_x,
            sim._cell_bin,
            sim._bin_offsets,
            sim._sorted_idx,
            met_cfg.r_eq,
            met_cfg.r_cut,
            met_cfg.k_rep,
            met_cfg.k_adh,
            sim._F_mech_buf,
            sim._rho_loc_buf,
        )
        grad_fn = _met_grad_seq if G_eff <= 160 else _met_grad_par
        grad_fn(sim.c_grid, G_eff, met_cfg.dx, sim._grad_x_grid, sim._grad_y_grid)
        gather_fn = _met_cic_gather_seq if n_fin <= 2048 else _met_cic_gather_par
        gather_fn(
            sim.x,
            n_fin,
            G_eff,
            met_cfg.L,
            sim.c_grid,
            sim.g_grid,
            sim.h_grid,
            sim.p_grid,
            sim._grad_x_grid,
            sim._grad_y_grid,
            sim._rho_loc_buf,
            sim.p_int,
            met_cfg.pH_bath,
            met_cfg.beta_pH,
            met_cfg.h_scale,
            met_cfg.pH_floor,
            sim._u_buf,
            sim._grad_c_buf,
            sim._pH_e_buf,
        )
        zn_tmp = np.zeros((n_fin, met_cfg.d_z), dtype=np.float64)
        Hn_tmp = np.zeros((n_fin, weights.window_size, met_cfg.d_u), dtype=np.float64)
        vmax_fin = np.zeros((n_fin,), dtype=np.float64)
        vglc_tmp = np.zeros((n_fin,), dtype=np.float64)
        rp_fin = np.zeros((n_fin,), dtype=np.float64)
        rd_fin = np.zeros((n_fin,), dtype=np.float64)
        chi_fin = np.zeros((n_fin,), dtype=np.float64)
        kin_tmp = np.zeros((n_fin,), dtype=np.float64)
        keff_tmp = np.zeros((n_fin,), dtype=np.float64)
        _met_eval_micro(
            sim._u_buf[:n_fin],
            sim.z[:n_fin],
            sim.H[:n_fin],
            n_fin,
            float(config.dt),
            weights,
            zn_tmp,
            Hn_tmp,
            vmax_fin,
            vglc_tmp,
            rp_fin,
            rd_fin,
            chi_fin,
            kin_tmp,
            keff_tmp,
        )
    else:
        vmax_fin = np.zeros((0,), dtype=np.float64)
        rp_fin = np.zeros((0,), dtype=np.float64)
        rd_fin = np.zeros((0,), dtype=np.float64)
        chi_fin = np.zeros((0,), dtype=np.float64)

    w_fin = sim.w[:n_fin].copy()
    d_fin = sim.d[:n_fin].copy()
    ct_fin = np.zeros((n_fin,), dtype=np.uint8)
    c_grid_fin = sim.c_grid.copy()
    g_grid_fin = sim.g_grid.copy()
    h_grid_fin = sim.h_grid.copy()
    p_grid_fin = sim.p_grid.copy()
    pH_grid = _grid_acid_to_pH(h_grid_fin, met_cfg)

    for arr in (
        coords_3d,
        w_fin,
        d_fin,
        vmax_fin,
        rp_fin,
        rd_fin,
        chi_fin,
        c_grid_fin,
        g_grid_fin,
        h_grid_fin,
        p_grid_fin,
        pH_grid,
    ):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            zero_nan_inf = False

    pH_core_mean = float(st_last["pH_core_mean"])
    pH_rim_mean = float(st_last["pH_rim_mean"])
    pH_min = float(st_last["pH_min"])
    p_int_core_mean = float(st_last["p_int_core_mean"])
    p_int_rim_mean = float(st_last["p_int_rim_mean"])
    g_min = float(np.min(g_grid_fin))
    phi_trap_core = float(
        ion_trapping_factor_np(pH_core_mean, drug_type=drug_type, pH_i=pH_i, pKa=pKa_opt)
    )

    last_row = timeseries[-1]
    survival_ratio = float(last_row["M_alive"] / max(M_pre, 1e-12))

    m_mech_ok = bool(int(config.M_mech) >= 5)
    exp_euler_ok = bool(config.latent_integrator == "exp_euler")
    r_cons_zero = bool(math.isfinite(max_R_cons) and max_R_cons == 0.0)
    physics_lock_passed = bool(m_mech_ok and exp_euler_ok and r_cons_zero and zero_nan_inf)
    all_trusted = bool(all(r["trusted"] for r in timeseries))

    final_metrics: Dict[str, Any] = {
        "n_active": int(last_row["n_active"]),
        "M_alive": float(last_row["M_alive"]),
        "M_necr": float(last_row["M_necr"]),
        "M_tot": float(last_row["M_tot"]),
        "R_eff": float(last_row["R_eff"]),
        "c_min": float(last_row["c_min"]),
        "c_max": float(last_row["c_max"]),
        "p_min": float(last_row["p_min"]),
        "p_max": float(last_row["p_max"]),
        "pH_core_mean": pH_core_mean,
        "pH_rim_mean": pH_rim_mean,
        "pH_min": pH_min,
        "p_int_core_mean": p_int_core_mean,
        "p_int_rim_mean": p_int_rim_mean,
        "survival_ratio": survival_ratio,
        "g_min": g_min,
        "phi_trap_core": phi_trap_core,
        "gamma_buf": float(gamma_buf),
        "alkalization": bool(alkalization),
        "drug_type": str(drug_type),
        "core_tcell_infiltration": None,
        "tumor_survival": survival_ratio,
        "angular_gap_fill": None,
        "scratch_gap_um": None,
    }

    artifacts: Dict[str, str] = {
        "summary": "summary.json",
        "timeseries": "timeseries.csv",
        "final_cells": "final_cells.csv",
        "snapshots": "snapshots.npz",
    }

    summary_raw: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "scenario_name": str(config.name),
        "description": str(config.description),
        "backend": str(config.backend),
        "mode": str(config.mode or config.backend),
        "fast_mode": bool(fast_mode),
        "checkpoint_source": str(checkpoint_source),
        "seed": int(config.seed),
        "domain": {
            "L": float(config.L),
            "G": int(G_eff),
            "dt": float(config.dt),
            "M_mech": int(config.M_mech),
            "latent_integrator": str(config.latent_integrator),
            "rho_seal": float(config.rho_seal),
        },
        "pre_equilibration": pre_equilibration_info,
        "guardrails": {
            "M_mech_ok": m_mech_ok,
            "exp_euler_ok": exp_euler_ok,
            "R_cons_zero": r_cons_zero,
            "zero_nan_inf": zero_nan_inf,
            "all_passed": physics_lock_passed,
        },
        "invariants": {
            "max_R_cons": float(max_R_cons),
            "max_D_OOD": 0.0,
            "max_sigma_ens": 0.0,
            "max_z_inf": float(max_z_inf),
            "B_z": float(b_z_val),
            "slot_overflow_count": int(sim.slot_overflow_count),
            "all_trusted": bool(all_trusted),
        },
        "final_metrics": final_metrics,
        "events_applied": events_applied,
        "artifacts": dict(artifacts),
    }

    summary = _write_canonical_artifacts(
        out_path=out_path,
        summary_raw=summary_raw,
        timeseries=timeseries,
        coords_3d=coords_3d,
        w_fin=w_fin,
        d_fin=d_fin,
        ct_fin=ct_fin,
        vmax_fin=vmax_fin,
        rp_fin=rp_fin,
        rd_fin=rd_fin,
        chi_fin=chi_fin,
        c_grid_fin=c_grid_fin,
        p_grid_fin=p_grid_fin,
        domain_L=float(config.L),
        t_fin=t_fin,
        n_steps_eff=n_steps_eff,
        history_t=history_t,
        history_M_alive=history_M_alive,
        history_M_necr=history_M_necr,
        history_c_min=history_c_min,
        history_R_cons=history_R_cons,
        extra_npz_arrays={
            "pH_grid": pH_grid,
            "g_grid": g_grid_fin,
            "h_grid": h_grid_fin,
            "p_int": sim.p_int[:n_fin].copy(),
        },
    )

    final_point_scalars: Dict[str, np.ndarray] = {
        "w": w_fin,
        "d": d_fin,
        "cell_type": ct_fin.astype(np.float64),
        "V_max": vmax_fin,
        "r_prol": rp_fin,
        "r_death": rd_fin,
        "chi": chi_fin,
    }
    return _make_run_result(
        scenario_name=str(config.name),
        backend=str(config.backend),
        output_dir=out_dir_rel,
        checkpoint_source=str(checkpoint_source),
        n_steps=int(n_steps_eff),
        fast_mode=bool(fast_mode),
        trusted=bool(all_trusted),
        max_R_cons=float(max_R_cons),
        physics_lock_passed=bool(physics_lock_passed),
        summary=summary,
        timeseries=timeseries,
        artifacts=artifacts,
        final_coords_3d=coords_3d,
        final_point_scalars=final_point_scalars,
        final_c_grid=c_grid_fin,
        final_p_grid=p_grid_fin,
        domain_L=float(config.L),
        final_cell_type=ct_fin,
        extra_fields={"ph_grid": pH_grid, "glucose_grid": g_grid_fin},
    )


# ==============================================================================
# Mode 3: cardiac_bocf (research_phase3_cardiac_bocf)
# ==============================================================================


_CARDIAC_REGIME_DEFAULTS: Dict[str, Tuple[float, float, float]] = {
    "healthy_control": (0.96, 0.02, 0.10),
    "proarrhythmic_herg_block": (0.40, 0.82, 0.62),
    "custom": (0.40, 0.82, 0.62),
}


def _run_cardiac_bocf(
    config: ScenarioConfig,
    out_path: Path,
    out_dir_rel: str,
    fast_mode: bool,
) -> RunResult:
    cp = config.cardiac_params
    regime = str(cp.get("regime", "proarrhythmic_herg_block")).strip().lower()
    def_o2, def_herg, def_stretch = _CARDIAC_REGIME_DEFAULTS.get(
        regime, _CARDIAC_REGIME_DEFAULTS["proarrhythmic_herg_block"]
    )
    c_O2 = float(cp.get("c_O2", def_o2))
    b_hERG = float(cp.get("b_hERG", def_herg))
    stretch = float(cp.get("stretch", def_stretch))

    n_macro_raw = int(cp.get("n_macro_steps", config.n_steps))
    n_beats_raw = int(cp.get("n_beats", 3))
    n_macro_steps_eff = min(n_macro_raw, 4) if fast_mode else n_macro_raw
    n_beats_eff = min(n_beats_raw, 2) if fast_mode else n_beats_raw
    bcl_ms = float(cp.get("bcl_ms", 1000.0))
    dt_ep = float(cp.get("dt_ep", 0.05))
    Nx_cfg = int(cp.get("Nx", config.G))
    Ny_cfg = int(cp.get("Ny", config.G))
    dx_cfg = float(cp.get("dx", 0.052))
    D_par = float(cp.get("D_par", 0.0016))
    D_perp = float(cp.get("D_perp", 0.0004))
    run_2d_s1s2 = bool(cp.get("run_2d_s1s2", True))
    use_tiled16 = bool(cp.get("use_tiled16", True))

    tan_model = CardiacTANCell(
        latent_integrator="exp_euler",
        lambda_max=config.lambda_max,
        init_preset="cardiac_biophysical",
        seed=int(config.seed),
    )
    if config.checkpoint_path is None:
        tan_model.eval()
        checkpoint_source = "cardiac_biophysical"
    else:
        ckpt_file = locate_checkpoint_file(config.checkpoint_path)
        if ckpt_file is None:
            raise FileNotFoundError(f"Checkpoint not found: {sanitize_rel_path(config.checkpoint_path)}")
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_name" in payload:
            cm = str(payload["model_name"]).strip().upper()
            if cm != "CARDIAC_TAN":
                raise ValueError(
                    f"Checkpoint model_name={payload['model_name']!r} is incompatible with cardiac_bocf"
                )
            sd = payload.get("state_dict", payload)
        else:
            raise ValueError("cardiac_bocf requires checkpoint_path=None or a CARDIAC_TAN checkpoint")
        tan_model.load_state_dict(sd, strict=True)
        tan_model.eval()
        checkpoint_source = _sanitize_checkpoint_source(config.checkpoint_path, ckpt_file)

    sim = CoupledCardiacSimulator(
        tan_model=tan_model,
        bocf_params=DEFAULT_BOCF_PARAMS,
        dt_ep=dt_ep,
        dt_macro=float(config.dt),
        bcl_ms=bcl_ms,
    )

    # Step 1: Macro-Micro Coupled Rollout
    roll = sim.run_rollout(
        c_O2=c_O2,
        b_hERG=b_hERG,
        stretch=stretch,
        n_macro_steps=n_macro_steps_eff,
        n_beats=n_beats_eff,
        bcl_ms=bcl_ms,
        dt_ep=dt_ep,
        dt_macro=float(config.dt),
        run_2d_s1s2=False,
    )

    max_R_cons = float(roll["R_cons_max"])
    max_z_inf = float(roll["z_inf_max"])
    b_z_val = float(roll["B_z"])
    zero_nan_inf = int(roll["nan_count"]) == 0

    v_o2_val = float(roll["final_V_o2"])
    g_kr_val = float(roll["final_g_Kr_factor"])
    g_cal_val = float(roll["final_g_CaL_factor"])
    d_fib_val = float(roll["final_D_fibrosis_factor"])
    apd90_ms = float(roll["final_apd90_ms"])
    di_ms = float(roll["final_di_ms"])
    ead_detected = bool(roll["final_ead_detected"])
    ead_amplitude = float(roll["final_ead_amplitude"])

    # Step 2: 2D Anisotropic CV Assay
    Nx_cv = 48 if fast_mode else 64
    Ny_cv = Nx_cv
    dx_cv = 0.015
    T_track = 75.0 if fast_mode else 90.0
    total_steps_cv = max(1, int(round(T_track / dt_ep)))
    stim_steps_cv = max(1, int(round(2.0 / dt_ep)))
    snap_step_cv = max(1, int(round(6.5 / dt_ep)))

    csr_cv = build_anisotropic_myofibril_csr(
        Nx=Nx_cv,
        Ny=Ny_cv,
        dx=dx_cv,
        theta=0.0,
        D_par=D_par,
        D_perp=D_perp,
        D_fib=d_fib_val,
        dt_ep=dt_ep,
    )
    inv_cv = verify_laplacian_invariants(csr_cv)
    if not inv_cv["passed"]:
        max_R_cons = max(max_R_cons, float(inv_cv["rowsum_max"] + inv_cv["sym_err_max"]))

    N_cv = Nx_cv * Ny_cv
    cx_cv, cy_cv = Nx_cv // 2, Ny_cv // 2
    ix_g, iy_g = np.meshgrid(np.arange(Nx_cv), np.arange(Ny_cv), indexing="ij")
    stim_mask_cv = (((ix_g - cx_cv) ** 2 + (iy_g - cy_cv) ** 2) <= 9).ravel()
    istim_cv = np.where(stim_mask_cv, 1.2, 0.0)

    u_cv = np.zeros(N_cv, dtype=np.float64)
    v_cv = np.ones(N_cv, dtype=np.float64)
    w_cv = np.ones(N_cv, dtype=np.float64)
    s_cv = np.zeros(N_cv, dtype=np.float64)
    t_act_cv = np.full(N_cv, -1.0, dtype=np.float64)
    snap_cv_2d: Optional[np.ndarray] = None

    for st_i in range(1, total_steps_cv + 1):
        cur_stim = istim_cv if st_i <= stim_steps_cv else 0.0
        run_untiled_bocf_csr(csr_cv, u_cv, v_cv, w_cv, s_cv, g_kr_val, g_cal_val, cur_stim, dt_ep, 1)
        newly = (t_act_cv < 0.0) & (u_cv >= 0.5)
        if np.any(newly):
            t_act_cv[newly] = st_i * dt_ep
        if st_i == snap_step_cv:
            snap_cv_2d = u_cv.reshape(Nx_cv, Ny_cv).copy()

    if snap_cv_2d is None:
        snap_cv_2d = u_cv.reshape(Nx_cv, Ny_cv).copy()

    cons_cv = compute_cardiac_conservation_residual(
        u_cv,
        v_cv,
        w_cv,
        s_cv,
        v_o2_val,
        g_kr_val,
        g_cal_val,
        d_fib_val,
        u_max_cap=float(DEFAULT_BOCF_PARAMS.u_max_cap),
        V_o2_cap=float(tan_model.V_o2_cap),
        csr_graph=csr_cv,
    )
    max_R_cons = max(max_R_cons, float(cons_cv["R_cons"]))
    for arr_c in (u_cv, v_cv, w_cv, s_cv, snap_cv_2d):
        if not np.all(np.isfinite(arr_c)):
            zero_nan_inf = False

    t_act_2d = t_act_cv.reshape(Nx_cv, Ny_cv)
    r_hi_primary = min(20, Nx_cv // 2 - 4)
    try:
        cv_par, cv_perp, cv_ratio = measure_anisotropic_cv(
            t_act_2d, dx=dx_cv, theta=0.0, r_lo=6, r_hi=r_hi_primary
        )
    except ValueError:
        try:
            cv_par, cv_perp, cv_ratio = measure_anisotropic_cv(
                t_act_2d, dx=dx_cv, theta=0.0, r_lo=3, r_hi=10
            )
        except ValueError:
            cv_par, cv_perp, cv_ratio = 0.0, 0.0, 1.0

    # Step 3: 2D Spatial Field (S1-S2 reentry or CV wavefront fallback)
    s1s2_r_cons = 0.0
    if run_2d_s1s2:
        if fast_mode:
            Nx_eff, Ny_eff, dx_eff = 40, 40, 0.065
            t_s2_eff, T_end_eff = 420.0, 850.0
        else:
            Nx_eff, Ny_eff, dx_eff = Nx_cfg, Ny_cfg, dx_cfg
            t_s2_eff, T_end_eff = 495.0, 1300.0
        s1s2 = sim._run_2d_s1s2_protocol(
            g_Kr_mean=g_kr_val,
            g_CaL_mean=g_cal_val,
            D_fib_mean=d_fib_val,
            V_o2_val=v_o2_val,
            dt_ep=dt_ep,
            Nx=Nx_eff,
            Ny=Ny_eff,
            dx=dx_eff,
            D_par=D_par,
            D_perp=D_perp,
            t_s1_dur=2.0,
            t_s2=t_s2_eff,
            t_s2_dur=3.0,
            T_end=T_end_eff,
            use_tiled16=use_tiled16,
            k_halo=4,
        )
        final_u_2d = np.asarray(s1s2["final_u_2d"], dtype=np.float64)
        reentry_active_fraction = float(s1s2["reentry_active_fraction"])
        reentry_sustained = bool(s1s2["reentry_sustained"])
        final_spatial_span = float(s1s2["final_spatial_span"])
        s1s2_r_cons = float(s1s2["s1s2_R_cons"])
        max_R_cons = max(max_R_cons, s1s2_r_cons)
        if int(s1s2["s1s2_nan_count"]) > 0 or not np.all(np.isfinite(final_u_2d)):
            zero_nan_inf = False
    else:
        Nx_eff, Ny_eff, dx_eff = Nx_cv, Ny_cv, dx_cv
        final_u_2d = snap_cv_2d
        reentry_active_fraction = 0.0
        reentry_sustained = False
        final_spatial_span = float(np.max(final_u_2d) - np.min(final_u_2d))

    # Step 4: Spatial mapping & canonical outputs
    domain_L = 0.5 * float(Nx_eff - 1) * float(dx_eff)
    xs = np.linspace(-domain_L, domain_L, Nx_eff, dtype=np.float64)
    ys = np.linspace(-domain_L, domain_L, Ny_eff, dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    coords_all = np.column_stack([XX.ravel(), YY.ravel(), np.zeros(Nx_eff * Ny_eff, dtype=np.float64)])
    u_flat = final_u_2d.ravel()

    n_grid_pts = int(coords_all.shape[0])
    if n_grid_pts > 2500:
        stride_idx = np.unique(np.linspace(0, n_grid_pts - 1, 2500, dtype=int))
    else:
        stride_idx = np.arange(n_grid_pts, dtype=int)

    coords_3d = coords_all[stride_idx]
    u_pts = u_flat[stride_idx]
    n_fin = int(coords_3d.shape[0])

    w_fin = np.clip(u_pts / 2.0, 0.0, 1.0)
    d_fin = np.zeros((n_fin,), dtype=np.float64)
    ct_fin = np.zeros((n_fin,), dtype=np.uint8)
    vmax_fin = np.full((n_fin,), v_o2_val, dtype=np.float64)
    rp_fin = np.full((n_fin,), g_kr_val, dtype=np.float64)
    rd_fin = np.full((n_fin,), g_cal_val, dtype=np.float64)
    chi_fin = u_pts.copy()

    c_grid_fin = final_u_2d.copy()
    p_grid_fin = np.zeros_like(final_u_2d, dtype=np.float64)

    risk_score = (
        max(0.0, (apd90_ms - 280.0) / 150.0)
        + 10.0 * ead_amplitude
        + 5.0 * reentry_active_fraction
    )

    events_applied: List[Dict[str, Any]] = [
        {
            "step": int(ev.step),
            "original_step": int(ev.step),
            "event_type": str(ev.event_type),
            "params": dict(ev.params),
        }
        for ev in config.events
        if int(ev.step) < n_macro_steps_eff
    ]

    timeseries: List[Dict[str, Any]] = []
    history_t: List[float] = []
    history_M_alive: List[float] = []
    history_M_necr: List[float] = []
    history_c_min: List[float] = []
    history_R_cons: List[float] = []

    macro_hist = roll["macro_history"]
    for idx_step, rec in enumerate(macro_hist):
        t_cur = float(idx_step + 1) * float(config.dt)
        r_cons_row = float(rec["R_cons"])
        if idx_step == len(macro_hist) - 1:
            r_cons_row = max(r_cons_row, float(cons_cv["R_cons"]), s1s2_r_cons)
        row_trusted = bool(math.isfinite(r_cons_row) and r_cons_row <= float(config.tau_cons))
        m_alive_row = float(rec["g_Kr_factor"])
        m_necr_row = float(rec["ead_amplitude"])
        c_min_row = float(rec["V_o2"]) / 0.004
        c_max_row = float(rec["apd90_ms"]) / 1000.0
        p_max_row = float(rec["g_CaL_factor"])

        row: Dict[str, Any] = {
            "step": int(idx_step + 1),
            "t": t_cur,
            "n_active": n_fin,
            "M_alive": m_alive_row,
            "M_necr": m_necr_row,
            "M_tot": m_alive_row + m_necr_row,
            "R_eff": float(rec["D_fibrosis_factor"]),
            "c_min": c_min_row,
            "c_max": c_max_row,
            "p_min": 0.0,
            "p_max": p_max_row,
            "z_inf_max": float(rec["z_inf"]),
            "B_z": float(rec["B_z"]),
            "R_cons": r_cons_row,
            "D_OOD": 0.0,
            "sigma_ens": 0.0,
            "trusted": bool(row_trusted),
            "c_ext": float(c_O2),
            "p_ext": float(b_hERG),
            "n_divisions": 0,
            "core_tcell_infiltration": 0.0,
            "tumor_survival": 0.0,
            "angular_gap_fill": 0.0,
            "scratch_gap_um": 0.0,
        }
        timeseries.append(row)
        history_t.append(t_cur)
        history_M_alive.append(m_alive_row)
        history_M_necr.append(m_necr_row)
        history_c_min.append(c_min_row)
        history_R_cons.append(r_cons_row)

    for arr in (coords_3d, w_fin, d_fin, vmax_fin, rp_fin, rd_fin, chi_fin, c_grid_fin, p_grid_fin):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            zero_nan_inf = False

    for val_check in (
        apd90_ms,
        di_ms,
        ead_amplitude,
        cv_par,
        cv_perp,
        cv_ratio,
        reentry_active_fraction,
        final_spatial_span,
        risk_score,
        max_R_cons,
    ):
        if not math.isfinite(val_check):
            zero_nan_inf = False

    m_mech_ok = bool(int(config.M_mech) >= 5)
    exp_euler_ok = bool(config.latent_integrator == "exp_euler")
    r_cons_zero = bool(math.isfinite(max_R_cons) and max_R_cons == 0.0)
    physics_lock_passed = bool(m_mech_ok and exp_euler_ok and r_cons_zero and zero_nan_inf)
    all_trusted = bool(all(r["trusted"] for r in timeseries))

    final_metrics: Dict[str, Any] = {
        "n_active": n_fin,
        "M_alive": float(g_kr_val),
        "M_necr": float(ead_amplitude),
        "M_tot": float(g_kr_val + ead_amplitude),
        "R_eff": float(d_fib_val),
        "c_min": float(np.min(c_grid_fin)),
        "c_max": float(np.max(c_grid_fin)),
        "p_min": 0.0,
        "p_max": float(g_cal_val),
        "apd90_ms": float(apd90_ms),
        "di_ms": float(di_ms),
        "ead_detected": bool(ead_detected),
        "ead_amplitude": float(ead_amplitude),
        "g_Kr_factor": float(g_kr_val),
        "g_CaL_factor": float(g_cal_val),
        "D_fibrosis_factor": float(d_fib_val),
        "V_o2": float(v_o2_val),
        "cv_parallel_cm_s": float(cv_par),
        "cv_perp_cm_s": float(cv_perp),
        "cv_ratio": float(cv_ratio),
        "reentry_active_fraction": float(reentry_active_fraction),
        "reentry_sustained": bool(reentry_sustained),
        "final_spatial_span": float(final_spatial_span),
        "risk_score": float(risk_score),
        "regime": str(regime),
        "core_tcell_infiltration": None,
        "tumor_survival": None,
        "angular_gap_fill": None,
        "scratch_gap_um": None,
    }

    artifacts: Dict[str, str] = {
        "summary": "summary.json",
        "timeseries": "timeseries.csv",
        "final_cells": "final_cells.csv",
        "snapshots": "snapshots.npz",
    }

    t_fin = float(n_macro_steps_eff) * float(config.dt)
    summary_raw: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "scenario_name": str(config.name),
        "description": str(config.description),
        "backend": str(config.backend),
        "mode": str(config.mode or config.backend),
        "regime": str(regime),
        "fast_mode": bool(fast_mode),
        "checkpoint_source": str(checkpoint_source),
        "seed": int(config.seed),
        "domain": {
            "L": float(domain_L),
            "G": int(Nx_eff),
            "Nx": int(Nx_eff),
            "Ny": int(Ny_eff),
            "dx": float(dx_eff),
            "dt": float(config.dt),
            "M_mech": int(config.M_mech),
            "latent_integrator": str(config.latent_integrator),
            "rho_seal": float(config.rho_seal),
        },
        "guardrails": {
            "M_mech_ok": m_mech_ok,
            "exp_euler_ok": exp_euler_ok,
            "R_cons_zero": r_cons_zero,
            "zero_nan_inf": zero_nan_inf,
            "all_passed": physics_lock_passed,
        },
        "invariants": {
            "max_R_cons": float(max_R_cons),
            "max_D_OOD": 0.0,
            "max_sigma_ens": 0.0,
            "max_z_inf": float(max_z_inf),
            "B_z": float(b_z_val),
            "slot_overflow_count": 0,
            "all_trusted": bool(all_trusted),
        },
        "macro_history": macro_hist,
        "final_metrics": final_metrics,
        "events_applied": events_applied,
        "artifacts": dict(artifacts),
    }

    summary = _write_canonical_artifacts(
        out_path=out_path,
        summary_raw=summary_raw,
        timeseries=timeseries,
        coords_3d=coords_3d,
        w_fin=w_fin,
        d_fin=d_fin,
        ct_fin=ct_fin,
        vmax_fin=vmax_fin,
        rp_fin=rp_fin,
        rd_fin=rd_fin,
        chi_fin=chi_fin,
        c_grid_fin=c_grid_fin,
        p_grid_fin=p_grid_fin,
        domain_L=float(domain_L),
        t_fin=t_fin,
        n_steps_eff=n_macro_steps_eff,
        history_t=history_t,
        history_M_alive=history_M_alive,
        history_M_necr=history_M_necr,
        history_c_min=history_c_min,
        history_R_cons=history_R_cons,
        extra_npz_arrays={"voltage_grid": final_u_2d},
    )

    final_point_scalars: Dict[str, np.ndarray] = {
        "w": w_fin,
        "d": d_fin,
        "cell_type": ct_fin.astype(np.float64),
        "V_max": vmax_fin,
        "r_prol": rp_fin,
        "r_death": rd_fin,
        "chi": chi_fin,
    }
    return _make_run_result(
        scenario_name=str(config.name),
        backend=str(config.backend),
        output_dir=out_dir_rel,
        checkpoint_source=str(checkpoint_source),
        n_steps=int(n_macro_steps_eff),
        fast_mode=bool(fast_mode),
        trusted=bool(all_trusted),
        max_R_cons=float(max_R_cons),
        physics_lock_passed=bool(physics_lock_passed),
        summary=summary,
        timeseries=timeseries,
        artifacts=artifacts,
        final_coords_3d=coords_3d,
        final_point_scalars=final_point_scalars,
        final_c_grid=c_grid_fin,
        final_p_grid=p_grid_fin,
        domain_L=float(domain_L),
        final_cell_type=ct_fin,
        extra_fields={"field_kind": "voltage", "voltage_grid": final_u_2d.copy()},
    )


# ==============================================================================
# Mode 4: million_cell_soa (research_million_cell_scale.soa_m3_engine)
# ==============================================================================


def _bilinear_sample_grid(grid: np.ndarray, px: np.ndarray, py: np.ndarray, L: float) -> np.ndarray:
    G = int(grid.shape[0])
    dx = 2.0 * float(L) / float(G - 1)
    inv_dx = 1.0 / dx
    gx = np.clip((px.astype(np.float64) + L) * inv_dx, 0.0, float(G - 1))
    gy = np.clip((py.astype(np.float64) + L) * inv_dx, 0.0, float(G - 1))
    i0 = np.minimum(np.floor(gx).astype(np.int64), G - 2)
    j0 = np.minimum(np.floor(gy).astype(np.int64), G - 2)
    fx = gx - i0
    fy = gy - j0
    omx = 1.0 - fx
    omy = 1.0 - fy
    return (
        (omx * omy) * grid[i0, j0]
        + (fx * omy) * grid[i0 + 1, j0]
        + (omx * fy) * grid[i0, j0 + 1]
        + (fx * fy) * grid[i0 + 1, j0 + 1]
    )


def _run_million_cell_soa(
    config: ScenarioConfig,
    out_path: Path,
    out_dir_rel: str,
    fast_mode: bool,
) -> RunResult:
    if config.checkpoint_path is None:
        raise ValueError("Backend 'million_cell_soa' requires a non-None checkpoint_path")
    ckpt_file = locate_checkpoint_file(config.checkpoint_path)
    if ckpt_file is None:
        raise FileNotFoundError(f"Checkpoint not found: {sanitize_rel_path(config.checkpoint_path)}")

    sp = config.soa_params
    n_threads_cfg = int(sp.get("n_threads", 4))
    eff_threads = max(1, min(n_threads_cfg, os.cpu_count() or 1))
    vtk_subsample = int(sp.get("vtk_subsample", 4000))
    p_ext_eff = float(sp.get("drug_dose", config.p_ext))

    orig_n_cells = int(config.n_cells)
    orig_n_steps = int(config.n_steps)
    n_cells_eff = min(orig_n_cells, 20_000) if fast_mode else orig_n_cells
    n_steps_eff = min(orig_n_steps, max(5, orig_n_steps // 3)) if fast_mode else orig_n_steps

    L_eff = float(config.L) if n_cells_eff == orig_n_cells else math.sqrt(n_cells_eff / 1000.0)
    init_radius_eff = min(float(config.init_radius) * (L_eff / float(config.L)), 0.57 * L_eff)
    G_eff = max(32, min(176, int(round(0.176 * math.sqrt(n_cells_eff)))))

    sim_cfg = SimConfig(
        L=float(L_eff),
        G=int(G_eff),
        dt=float(config.dt),
        l0_um=float(config.l0_um),
        M_pde=int(config.M_pde),
        K_rb=int(config.K_rb),
        c_ext_norm=float(config.c_ext),
        rho_seal=float(config.rho_seal),
        M_mech=int(config.M_mech),
        r_eq=float(config.r_eq),
        r_cut=float(config.r_cut),
    )

    weights = extract_frozen_m3_weights(
        checkpoint_path=ckpt_file,
        latent_integrator="exp_euler",
        lambda_max=config.lambda_max,
        cfg=sim_cfg,
    )
    checkpoint_source = _sanitize_checkpoint_source(config.checkpoint_path, ckpt_file)
    alpha_z_arr = np.asarray(weights.flat_weights[6:10], dtype=np.float64)
    lam_arr = np.asarray(weights.flat_weights[10:14], dtype=np.float64)
    b_z_val = float(np.max(alpha_z_arr / np.maximum(lam_arr, 1e-12)))

    engine = MillionCellTissueEngine(
        n_cells=n_cells_eff,
        weights=weights,
        latent_integrator="exp_euler",
        lambda_max=config.lambda_max,
        cfg=sim_cfg,
        L=L_eff,
        G=G_eff,
        n_threads=eff_threads,
    )
    engine.warmup()
    engine.init_spheroid(
        radius=init_radius_eff,
        c_ext=float(config.c_ext),
        p_ext=p_ext_eff,
        seed=int(config.seed),
        w_init=float(config.w_init),
    )

    events_by_step: Dict[int, List[Tuple[int, int, ScheduledEvent]]] = {}
    for ev in config.events:
        s_step = _scale_step_index(int(ev.step), orig_n_steps, n_steps_eff) if fast_mode else int(ev.step)
        events_by_step.setdefault(s_step, []).append((s_step, int(ev.step), ev))

    c_base = float(config.c_ext)
    p_base = float(p_ext_eff)
    c_running_max = max(c_base, 0.0)
    p_running_max = max(p_base, 0.0)
    c_overrides: List[Tuple[Optional[int], float]] = []
    p_overrides: List[Tuple[Optional[int], float]] = []

    events_applied: List[Dict[str, Any]] = []
    timeseries: List[Dict[str, Any]] = []
    history_t: List[float] = []
    history_M_alive: List[float] = []
    history_M_necr: List[float] = []
    history_c_min: List[float] = []
    history_R_cons: List[float] = []

    max_R_cons = 0.0
    max_z_inf = 0.0
    zero_nan_inf = True

    for step_idx in range(n_steps_eff):
        c_overrides = [(exp, val) for (exp, val) in c_overrides if exp is None or step_idx < exp]
        p_overrides = [(exp, val) for (exp, val) in p_overrides if exp is None or step_idx < exp]

        for s_step, orig_step, ev in events_by_step.get(step_idx, ()):
            ev_rec: Dict[str, Any] = {
                "step": int(s_step),
                "original_step": int(orig_step),
                "event_type": str(ev.event_type),
                "params": dict(ev.params),
            }
            if ev.event_type == "drug_pulse":
                if "duration_steps" in ev.params:
                    dur_raw = int(ev.params["duration_steps"])
                    dur_eff = _scale_duration(dur_raw, orig_n_steps, n_steps_eff) if fast_mode else dur_raw
                    exp_step: Optional[int] = step_idx + dur_eff
                    ev_rec["duration_steps_effective"] = int(dur_eff)
                else:
                    exp_step = None
                p_overrides.append((exp_step, float(ev.params["p_ext"])))
                if "c_ext" in ev.params:
                    c_overrides.append((exp_step, float(ev.params["c_ext"])))
            elif ev.event_type == "hypoxia_step":
                if "duration_steps" in ev.params:
                    dur_raw = int(ev.params["duration_steps"])
                    dur_eff = _scale_duration(dur_raw, orig_n_steps, n_steps_eff) if fast_mode else dur_raw
                    exp_step = step_idx + dur_eff
                    ev_rec["duration_steps_effective"] = int(dur_eff)
                else:
                    exp_step = None
                c_overrides.append((exp_step, float(ev.params["c_ext"])))
            events_applied.append(ev_rec)

        c_ext_cur = c_overrides[-1][1] if c_overrides else c_base
        p_ext_cur = p_overrides[-1][1] if p_overrides else p_base
        c_running_max = max(c_running_max, c_ext_cur)
        p_running_max = max(p_running_max, p_ext_cur)

        engine.step(c_ext=float(c_ext_cur), p_ext=float(p_ext_cur), dt=float(config.dt))
        t_cur = float(engine.t)

        cons = engine.compute_conservation_residual(
            c_max_bound=float(c_running_max),
            p_max_bound=float(p_running_max),
        )
        r_cons = float(cons["R_cons"])

        w_f64 = engine.w.astype(np.float64)
        d_f64 = engine.d.astype(np.float64)
        m_alive = float(np.sum(w_f64))
        m_necr = float(np.sum(d_f64))
        m_tot = m_alive + m_necr

        m_clip = np.clip(w_f64 + d_f64, 0.0, 1.0)
        m_sum = float(np.sum(m_clip))
        px64 = engine.pos_x.astype(np.float64)
        py64 = engine.pos_y.astype(np.float64)
        if m_sum > 1e-12:
            com_x = float(np.sum(m_clip * px64) / m_sum)
            com_y = float(np.sum(m_clip * py64) / m_sum)
            r2_mean = float(np.sum(m_clip * ((px64 - com_x) ** 2 + (py64 - com_y) ** 2)) / m_sum)
        else:
            com_x = float(np.mean(px64))
            com_y = float(np.mean(py64))
            r2_mean = float(np.mean((px64 - com_x) ** 2 + (py64 - com_y) ** 2))
        r_eff = math.sqrt(max(0.0, 2.0 * r2_mean))

        c_min = float(np.min(engine.c_grid))
        c_max = float(np.max(engine.c_grid))
        p_min = float(np.min(engine.p_grid))
        p_max = float(np.max(engine.p_grid))
        z_inf_max = float(np.max(np.abs(engine.z)))
        step_trusted = bool(math.isfinite(r_cons) and r_cons <= float(config.tau_cons))

        step_scalars = (
            t_cur,
            m_alive,
            m_necr,
            m_tot,
            r_eff,
            c_min,
            c_max,
            p_min,
            p_max,
            z_inf_max,
            b_z_val,
            r_cons,
        )
        if not all(math.isfinite(v) for v in step_scalars):
            zero_nan_inf = False

        max_R_cons = max(max_R_cons, r_cons) if math.isfinite(r_cons) else float("inf")
        max_z_inf = max(max_z_inf, z_inf_max) if math.isfinite(z_inf_max) else max_z_inf

        row: Dict[str, Any] = {
            "step": int(step_idx + 1),
            "t": t_cur,
            "n_active": int(n_cells_eff),
            "M_alive": m_alive,
            "M_necr": m_necr,
            "M_tot": m_tot,
            "R_eff": r_eff,
            "c_min": c_min,
            "c_max": c_max,
            "p_min": p_min,
            "p_max": p_max,
            "z_inf_max": z_inf_max,
            "B_z": b_z_val,
            "R_cons": r_cons,
            "D_OOD": 0.0,
            "sigma_ens": 0.0,
            "trusted": bool(step_trusted),
            "c_ext": float(c_ext_cur),
            "p_ext": float(p_ext_cur),
            "n_divisions": 0,
            "core_tcell_infiltration": 0.0,
            "tumor_survival": 0.0,
            "angular_gap_fill": 0.0,
            "scratch_gap_um": 0.0,
        }
        timeseries.append(row)
        history_t.append(t_cur)
        history_M_alive.append(m_alive)
        history_M_necr.append(m_necr)
        history_c_min.append(c_min)
        history_R_cons.append(r_cons)

    # Full-scale radial core/rim zoning stats
    c_grid_fin = engine.c_grid.astype(np.float64)
    p_grid_fin = engine.p_grid.astype(np.float64)
    px_all = engine.pos_x.astype(np.float64)
    py_all = engine.pos_y.astype(np.float64)
    w_all = engine.w.astype(np.float64)
    d_all = engine.d.astype(np.float64)
    m_all = np.clip(w_all + d_all, 0.0, 1.0)
    m_tot_all = float(np.sum(m_all))
    if m_tot_all > 1e-12:
        cx_fin = float(np.sum(m_all * px_all) / m_tot_all)
        cy_fin = float(np.sum(m_all * py_all) / m_tot_all)
    else:
        cx_fin = float(np.mean(px_all))
        cy_fin = float(np.mean(py_all))
    r_all = np.hypot(px_all - cx_fin, py_all - cy_fin)
    r_sph = float(np.quantile(r_all, 0.95))
    core_mask = r_all <= 0.40 * r_sph
    rim_mask = r_all >= 0.70 * r_sph
    if not np.any(core_mask):
        core_mask[int(np.argmin(r_all))] = True
    if not np.any(rim_mask):
        rim_mask[int(np.argmax(r_all))] = True

    c_at_cells = _bilinear_sample_grid(c_grid_fin, px_all, py_all, L_eff)
    c_core = float(np.mean(c_at_cells[core_mask]))
    c_rim = float(np.mean(c_at_cells[rim_mask]))
    w_core = float(np.mean(w_all[core_mask]))
    w_rim = float(np.mean(w_all[rim_mask]))
    c_boundary = float(
        0.25
        * (
            np.mean(c_grid_fin[0, :])
            + np.mean(c_grid_fin[-1, :])
            + np.mean(c_grid_fin[:, 0])
            + np.mean(c_grid_fin[:, -1])
        )
    )

    array_memory_bytes = int(engine.get_array_memory_bytes())
    array_memory_mb = float(engine.get_array_memory_mb())

    # Deterministic subsample for point exports
    idx = np.unique(np.linspace(0, n_cells_eff - 1, min(n_cells_eff, vtk_subsample), dtype=int))
    n_sub = int(idx.size)
    coords_3d = np.zeros((n_sub, 3), dtype=np.float64)
    coords_3d[:, 0] = px_all[idx]
    coords_3d[:, 1] = py_all[idx]
    w_fin = w_all[idx].copy()
    d_fin = d_all[idx].copy()
    ct_fin = np.zeros((n_sub,), dtype=np.uint8)
    vmax_fin = engine.V_max[idx].astype(np.float64, copy=True)
    rp_fin = engine.r_prol[idx].astype(np.float64, copy=True)
    rd_fin = engine.r_death[idx].astype(np.float64, copy=True)
    chi_fin = engine.rho_loc_or_chi[idx].astype(np.float64, copy=True)

    for arr in (coords_3d, w_fin, d_fin, vmax_fin, rp_fin, rd_fin, chi_fin, c_grid_fin, p_grid_fin):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            zero_nan_inf = False

    m_mech_ok = bool(int(config.M_mech) >= 5)
    exp_euler_ok = bool(config.latent_integrator == "exp_euler")
    r_cons_zero = bool(math.isfinite(max_R_cons) and max_R_cons == 0.0)
    physics_lock_passed = bool(m_mech_ok and exp_euler_ok and r_cons_zero and zero_nan_inf)
    all_trusted = bool(all(r["trusted"] for r in timeseries))

    last_row = timeseries[-1]
    final_metrics: Dict[str, Any] = {
        "n_active": int(n_cells_eff),
        "exported_cells_sample": int(n_sub),
        "M_alive": float(last_row["M_alive"]),
        "M_necr": float(last_row["M_necr"]),
        "M_tot": float(last_row["M_tot"]),
        "R_eff": float(last_row["R_eff"]),
        "c_min": float(last_row["c_min"]),
        "c_max": float(last_row["c_max"]),
        "p_min": float(last_row["p_min"]),
        "p_max": float(last_row["p_max"]),
        "c_core": c_core,
        "c_rim": c_rim,
        "c_boundary": c_boundary,
        "w_core": w_core,
        "w_rim": w_rim,
        "array_memory_bytes": array_memory_bytes,
        "array_memory_mb": array_memory_mb,
        "n_threads_used": int(eff_threads),
        "core_tcell_infiltration": None,
        "tumor_survival": None,
        "angular_gap_fill": None,
        "scratch_gap_um": None,
    }

    artifacts: Dict[str, str] = {
        "summary": "summary.json",
        "timeseries": "timeseries.csv",
        "final_cells": "final_cells.csv",
        "snapshots": "snapshots.npz",
    }

    t_fin = float(engine.t)
    summary_raw: Dict[str, Any] = {
        "schema_version": "2.0.0",
        "scenario_name": str(config.name),
        "description": str(config.description),
        "backend": str(config.backend),
        "mode": str(config.mode or config.backend),
        "fast_mode": bool(fast_mode),
        "checkpoint_source": str(checkpoint_source),
        "seed": int(config.seed),
        "domain": {
            "L": float(L_eff),
            "G": int(G_eff),
            "dt": float(config.dt),
            "M_mech": int(config.M_mech),
            "latent_integrator": str(config.latent_integrator),
            "rho_seal": float(config.rho_seal),
            "n_threads": int(eff_threads),
            "vtk_subsample": int(vtk_subsample),
        },
        "guardrails": {
            "M_mech_ok": m_mech_ok,
            "exp_euler_ok": exp_euler_ok,
            "R_cons_zero": r_cons_zero,
            "zero_nan_inf": zero_nan_inf,
            "all_passed": physics_lock_passed,
        },
        "invariants": {
            "max_R_cons": float(max_R_cons),
            "max_D_OOD": 0.0,
            "max_sigma_ens": 0.0,
            "max_z_inf": float(max_z_inf),
            "B_z": float(b_z_val),
            "slot_overflow_count": 0,
            "all_trusted": bool(all_trusted),
        },
        "final_metrics": final_metrics,
        "events_applied": events_applied,
        "artifacts": dict(artifacts),
    }

    summary = _write_canonical_artifacts(
        out_path=out_path,
        summary_raw=summary_raw,
        timeseries=timeseries,
        coords_3d=coords_3d,
        w_fin=w_fin,
        d_fin=d_fin,
        ct_fin=ct_fin,
        vmax_fin=vmax_fin,
        rp_fin=rp_fin,
        rd_fin=rd_fin,
        chi_fin=chi_fin,
        c_grid_fin=c_grid_fin,
        p_grid_fin=p_grid_fin,
        domain_L=float(L_eff),
        t_fin=t_fin,
        n_steps_eff=n_steps_eff,
        history_t=history_t,
        history_M_alive=history_M_alive,
        history_M_necr=history_M_necr,
        history_c_min=history_c_min,
        history_R_cons=history_R_cons,
    )

    final_point_scalars: Dict[str, np.ndarray] = {
        "w": w_fin,
        "d": d_fin,
        "cell_type": ct_fin.astype(np.float64),
        "V_max": vmax_fin,
        "r_prol": rp_fin,
        "r_death": rd_fin,
        "chi": chi_fin,
    }
    return _make_run_result(
        scenario_name=str(config.name),
        backend=str(config.backend),
        output_dir=out_dir_rel,
        checkpoint_source=str(checkpoint_source),
        n_steps=int(n_steps_eff),
        fast_mode=bool(fast_mode),
        trusted=bool(all_trusted),
        max_R_cons=float(max_R_cons),
        physics_lock_passed=bool(physics_lock_passed),
        summary=summary,
        timeseries=timeseries,
        artifacts=artifacts,
        final_coords_3d=coords_3d,
        final_point_scalars=final_point_scalars,
        final_c_grid=c_grid_fin,
        final_p_grid=p_grid_fin,
        domain_L=float(L_eff),
        final_cell_type=ct_fin,
        extra_fields={
            "n_threads": eff_threads,
            "vtk_subsample": vtk_subsample,
            "exported_cells_sample": int(n_sub),
        },
    )


# ==============================================================================
# Public Dispatcher
# ==============================================================================


def run_multiorgan_scenario(
    config: ScenarioConfig,
    output_dir: Union[str, Path],
    fast_mode: bool = False,
) -> RunResult:
    """Execute a validated v2 multi-organ or million-cell SoA ScenarioConfig."""
    config.validate()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_dir_rel = _sanitize_output_dir(out_path)

    if config.backend == "immune_tme":
        return _run_immune_tme(config, out_path, out_dir_rel, fast_mode=bool(fast_mode))
    if config.backend == "warburg_metabolism":
        return _run_warburg_metabolism(config, out_path, out_dir_rel, fast_mode=bool(fast_mode))
    if config.backend == "cardiac_bocf":
        return _run_cardiac_bocf(config, out_path, out_dir_rel, fast_mode=bool(fast_mode))
    if config.backend == "million_cell_soa":
        return _run_million_cell_soa(config, out_path, out_dir_rel, fast_mode=bool(fast_mode))

    raise ValueError(
        f"Unsupported multi-organ backend {config.backend!r}; expected one of "
        "('immune_tme', 'warburg_metabolism', 'cardiac_bocf', 'million_cell_soa')"
    )
