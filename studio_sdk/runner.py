"""Unified multi-backend rollout runner, trust monitor integration & artifact writer."""

from __future__ import annotations

import os

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_repo_paths() -> None:
    try:
        import tan_tissue  # noqa: F401
    except ModuleNotFoundError:
        src_dir = str(_REPO_ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
    try:
        import immune_tme_demo  # noqa: F401
    except ModuleNotFoundError:
        root_dir = str(_REPO_ROOT)
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)


_bootstrap_repo_paths()

from immune_tme_demo.film_tan_model import (
    FiLMNumpyWeights,
    FiLMTANCell,
    extract_film_numpy_weights,
)
from immune_tme_demo.tme_sim import (
    ACTIVE_MASS_THRESH,
    TMERegimeConfig,
    TMESimulator,
    compute_tme_metrics,
)
from tan_tissue.config import SimConfig
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    M3NumpyWeights,
    _build_cell_list_seq,
    _cic_gather_stage1_seq,
    _compute_forces_and_rho_loc_seq,
    _compute_grid_grad_seq,
    extract_m3_numpy_weights,
)
from tan_tissue.models import M3TANCell
from tan_tissue.observables import compute_macro_observables
from tan_tissue.trust_diagnostics import (
    TriModalTrustMonitor,
    compute_conservation_residual,
    compute_latent_bound_Bz,
)

from .backend_3d import HardDiscreteSimulator3D, compute_macro_observables_3d
from .scenario import (
    DEFAULT_CHECKPOINT_REL,
    ScenarioConfig,
    ScheduledEvent,
    sanitize_rel_path,
)

_WINDOWS_ABS_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[/\\]")
_HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>`]+", re.IGNORECASE)

_TIMESERIES_COLUMNS: Tuple[str, ...] = (
    "step",
    "t",
    "n_active",
    "M_alive",
    "M_necr",
    "M_tot",
    "R_eff",
    "c_min",
    "c_max",
    "p_min",
    "p_max",
    "z_inf_max",
    "B_z",
    "R_cons",
    "D_OOD",
    "sigma_ens",
    "trusted",
    "c_ext",
    "p_ext",
    "n_divisions",
    "core_tcell_infiltration",
    "tumor_survival",
    "angular_gap_fill",
    "scratch_gap_um",
)

_FINAL_CELLS_COLUMNS: Tuple[str, ...] = (
    "cell_id",
    "x",
    "y",
    "z",
    "w",
    "d",
    "cell_type",
    "V_max",
    "r_prol",
    "r_death",
    "chi",
    "phenotype",
)


@dataclass
class RunResult:
    """Structured rollout result, summary metrics, and in-memory final snapshot."""

    scenario_name: str
    backend: str
    output_dir: str
    checkpoint_source: str
    n_steps: int
    fast_mode: bool
    trusted: bool
    max_R_cons: float
    physics_lock_passed: bool
    summary: Dict[str, Any]
    timeseries: List[Dict[str, Any]]
    artifacts: Dict[str, str]
    final_coords_3d: np.ndarray
    final_point_scalars: Dict[str, np.ndarray]
    final_c_grid: np.ndarray
    final_p_grid: np.ndarray
    domain_L: float
    final_cell_type: np.ndarray
    extra_fields: Dict[str, Any] = field(default_factory=dict)


def _sanitize_output_dir(output_dir: Union[str, Path]) -> str:
    """Return a clean relative path label with zero drive letters or usernames."""
    p = Path(output_dir)
    try:
        rel = p.resolve().relative_to(_REPO_ROOT.resolve())
        rel_str = rel.as_posix()
        if rel_str and rel_str != ".":
            return rel_str
    except Exception:
        pass
    if not p.is_absolute():
        norm = p.as_posix().strip()
        if norm and not _WINDOWS_ABS_RE.search(norm) and not norm.startswith("/"):
            return norm
    return p.name or "."


def _is_default_checkpoint_spec(raw_path: str) -> bool:
    norm = raw_path.strip().replace("\\", "/")
    return norm in (DEFAULT_CHECKPOINT_REL, "step1_M3_best.pt")


def _locate_checkpoint_file(raw_path: str) -> Optional[Path]:
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    if not cand.is_absolute():
        repo_cand = _REPO_ROOT / cand
        if repo_cand.is_file():
            return repo_cand
    return None


def _sanitize_checkpoint_source(raw_path: str, resolved_file: Optional[Path]) -> str:
    norm = raw_path.strip().replace("\\", "/")
    if norm == DEFAULT_CHECKPOINT_REL or norm.endswith("/" + DEFAULT_CHECKPOINT_REL):
        return DEFAULT_CHECKPOINT_REL
    if resolved_file is not None:
        try:
            rel = resolved_file.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
            if not _WINDOWS_ABS_RE.search(rel) and not rel.startswith("/"):
                return rel
        except Exception:
            pass
    san = sanitize_rel_path(raw_path)
    return san if san is not None else Path(norm).name


def _resolve_and_load_model(
    config: ScenarioConfig,
    sim_cfg: SimConfig,
) -> Tuple[Any, Union[M3NumpyWeights, FiLMNumpyWeights], str]:
    """Resolve checkpoint or canonical deterministic initialization with strict validation."""
    if config.backend in ("2d_m3", "3d_m3"):
        if config.model_name != "M3":
            raise ValueError(
                f"Backend {config.backend!r} requires model_name == 'M3', got {config.model_name!r}"
            )
        model = M3TANCell(
            sim_cfg,
            latent_integrator="exp_euler",
            lambda_max=config.lambda_max,
        )
        ckpt_spec = config.checkpoint_path
        if ckpt_spec is None:
            with torch.no_grad():
                model.readout_mlp[2].bias.copy_(
                    torch.tensor([0.85, 0.25, -1.10, 0.15], dtype=model.readout_mlp[2].bias.dtype)
                )
            model.eval()
            weights = extract_m3_numpy_weights(model, dtype=np.float64)
            return model, weights, "in_memory_calibrated_fallback"

        ckpt_file = _locate_checkpoint_file(ckpt_spec)
        if ckpt_file is None:
            if _is_default_checkpoint_spec(ckpt_spec):
                with torch.no_grad():
                    model.readout_mlp[2].bias.copy_(
                        torch.tensor([0.85, 0.25, -1.10, 0.15], dtype=model.readout_mlp[2].bias.dtype)
                    )
                model.eval()
                weights = extract_m3_numpy_weights(model, dtype=np.float64)
                return model, weights, "in_memory_calibrated_fallback"
            raise FileNotFoundError(
                f"Checkpoint not found: {sanitize_rel_path(ckpt_spec)}"
            )

        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_name" in payload:
            ckpt_model_name = str(payload["model_name"]).strip()
            if ckpt_model_name.upper() != "M3":
                raise ValueError(
                    f"Checkpoint model_name={ckpt_model_name!r} is incompatible with M3 backend"
                )
        state_dict = (
            payload["state_dict"]
            if isinstance(payload, dict) and "state_dict" in payload
            else payload
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        weights = extract_m3_numpy_weights(model, dtype=np.float64)
        source = _sanitize_checkpoint_source(ckpt_spec, ckpt_file)
        return model, weights, source

    if config.backend == "immune_tme_4type":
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
            weights = extract_film_numpy_weights(model, dtype=np.float64)
            return model, weights, "tme_biophysical"

        ckpt_file = _locate_checkpoint_file(ckpt_spec)
        if ckpt_file is None:
            raise FileNotFoundError(
                f"Checkpoint not found: {sanitize_rel_path(ckpt_spec)}"
            )
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_name" in payload:
            ckpt_model_name = str(payload["model_name"]).strip()
            if ckpt_model_name.upper() not in ("FILMTAN", "FILM_TAN", "FILM"):
                raise ValueError(
                    f"Checkpoint model_name={ckpt_model_name!r} is incompatible with FiLMTAN backend"
                )
        state_dict = (
            payload["state_dict"]
            if isinstance(payload, dict) and "state_dict" in payload
            else payload
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        weights = extract_film_numpy_weights(model, dtype=np.float64)
        source = _sanitize_checkpoint_source(ckpt_spec, ckpt_file)
        return model, weights, source

    raise ValueError(f"Unsupported backend: {config.backend!r}")


def _scale_step_index(step: int, orig_n_steps: int, eff_n_steps: int) -> int:
    if step == 0:
        return 0
    return min(eff_n_steps - 1, max(1, round(step * eff_n_steps / orig_n_steps)))


def _scale_duration(duration: int, orig_n_steps: int, eff_n_steps: int) -> int:
    return max(1, round(duration * eff_n_steps / orig_n_steps))


def _sector_fill_fraction_exact(
    xy: np.ndarray,
    w: np.ndarray,
    com: np.ndarray,
    r_ref: float,
    theta_min: float = -math.pi / 3.0,
    theta_max: float = math.pi / 3.0,
    n_ang_bins: int = 16,
) -> float:
    """Compute angular sector fill fraction matching tan_tissue.cli._sector_fill_fraction."""
    if xy.shape[0] == 0:
        return 0.0
    dx = xy[:, 0] - float(com[0])
    dy = xy[:, 1] - float(com[1])
    r_cell = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    viable = w > 0.15
    r_min_heal = 0.30 * max(float(r_ref), 1e-6)

    if theta_min <= theta_max:
        edges = np.linspace(theta_min, theta_max, n_ang_bins + 1)
        theta_eval = theta
    else:
        # Support wraparound sectors across +/-pi by unwrapping into [theta_min, theta_min + 2*pi)
        theta_max_eff = theta_max + 2.0 * math.pi
        edges = np.linspace(theta_min, theta_max_eff, n_ang_bins + 1)
        theta_eval = np.where(theta < theta_min, theta + 2.0 * math.pi, theta)

    filled = 0
    for b in range(n_ang_bins):
        in_bin = (
            viable
            & (r_cell >= r_min_heal)
            & (theta_eval >= edges[b])
            & (theta_eval < edges[b + 1])
        )
        if np.any(in_bin):
            filled += 1
    return float(filled / n_ang_bins)


def _compute_scratch_gap_um_exact(
    xy: np.ndarray,
    w: np.ndarray,
    l0_um: float,
) -> float:
    """Compute wound gap (um) matching wetlab_extra.scratch_observables.compute_wound_gap_from_profile."""
    n_bins = 20
    dy_norm = 2.0 / float(n_bins)
    dy_um = 2.0 * float(l0_um) / float(n_bins)
    sigma_norm = 0.05
    a_bin = 0.1368

    if xy.shape[0] == 0:
        rho_y = np.zeros((n_bins,), dtype=np.float64)
    else:
        alive = w > 0.15
        if not np.any(alive):
            rho_y = np.zeros((n_bins,), dtype=np.float64)
        else:
            y_alive = np.asarray(xy[alive, 1], dtype=np.float64).reshape(-1)
            y_centers = -1.0 + (np.arange(n_bins, dtype=np.float64) + 0.5) * dy_norm
            diff = (y_alive[:, None] - y_centers[None, :]) / sigma_norm
            kern_raw = np.exp(-0.5 * diff * diff)
            kern = kern_raw / (np.sum(kern_raw, axis=1, keepdims=True) + 1e-12)
            rho_y = np.sum(kern, axis=0) / a_bin

    rho_flank = float(np.mean(rho_y[[0, 1, 2, 17, 18, 19]]))
    denom = max(rho_flank, 1e-6)
    deficit = np.maximum(0.0, 1.0 - rho_y[3:17] / denom)
    return float(dy_um * np.sum(deficit))


def _init_scratch_simulator(
    sim: HardDiscreteSimulator,
    config: ScenarioConfig,
    n_cells_eff: int,
) -> None:
    """Initialize 2D monolayer with a central |y| < gap_half_width scratch band."""
    sp = config.scratch_params
    L = float(sim.cfg.L)
    gap_hw = float(sp.get("gap_half_width", min(0.28, 0.25 * L)))
    y_limit = float(sp.get("y_limit", min(0.95, L)))
    x_fov_limit = float(sp.get("x_fov_limit", min(0.75, L)))
    w_min = float(sp.get("w_min", 0.425))
    w_max = float(sp.get("w_max", 0.85))

    n = int(n_cells_eff)
    W = int(sim.weights.window_size)
    G = int(sim.cfg.G)

    rng = np.random.default_rng(int(config.seed))
    x0 = np.zeros((n, 2), dtype=np.float64)
    if n > 0:
        bound = L - float(sim.cfg.r_eq)
        x_lim = min(x_fov_limit, bound)
        y_lim = min(y_limit, bound)
        gap_eff = min(gap_hw, max(0.0, y_lim - 1e-6))
        x0[:, 0] = rng.uniform(-x_lim, x_lim, size=(n,))
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n,))
        y_abs = rng.uniform(gap_eff, y_lim, size=(n,))
        x0[:, 1] = np.clip(signs * y_abs, -bound, bound)
        w0 = rng.uniform(w_min, w_max, size=(n,))
    else:
        w0 = np.zeros((0,), dtype=np.float64)

    z0 = np.zeros((n, sim.cfg.d_z), dtype=np.float64)
    H0 = np.zeros((n, W, sim.cfg.d_u), dtype=np.float64)
    d0 = np.zeros((n,), dtype=np.float64)
    c_grid0 = np.full((G, G), float(config.c_ext), dtype=np.float64)
    p_grid0 = np.full((G, G), float(config.p_ext), dtype=np.float64)

    sim.initialize_state(
        x=x0,
        z=z0,
        H=H0,
        w=w0,
        d=d0,
        c_grid=c_grid0,
        p_grid=p_grid0,
        t=0.0,
    )

    if n > 0:
        np.clip(sim.w[:n] + sim.d[:n], 0.0, 1.0, out=sim._m_buf[:n])
        _build_cell_list_seq(
            sim.x,
            n,
            L,
            1.0 / sim._h_bin,
            sim._n_bins_x,
            sim._cell_bin,
            sim._bin_counts,
            sim._bin_offsets,
            sim._bin_cursor,
            sim._sorted_idx,
        )
        _compute_forces_and_rho_loc_seq(
            sim.x,
            sim._m_buf,
            n,
            L,
            1.0 / sim._h_bin,
            sim._n_bins_x,
            sim._cell_bin,
            sim._bin_offsets,
            sim._sorted_idx,
            sim.cfg.r_eq,
            sim.cfg.r_cut,
            sim.cfg.k_rep,
            sim.cfg.k_adh,
            sim._F_mech_buf,
            sim._rho_loc_buf,
        )
        _compute_grid_grad_seq(
            sim.c_grid,
            G,
            sim.cfg.dx,
            sim._grad_x_grid,
            sim._grad_y_grid,
        )
        _cic_gather_stage1_seq(
            sim.x,
            n,
            G,
            L,
            sim.c_grid,
            sim.p_grid,
            sim._grad_x_grid,
            sim._grad_y_grid,
            sim._rho_loc_buf,
            sim._u_buf,
            sim._grad_c_buf,
        )
        for tau in range(W):
            sim.H[:n, tau, :] = sim._u_buf[:n]


def _calibrate_trust_monitor(
    monitor: TriModalTrustMonitor,
    u0: np.ndarray,
    config: ScenarioConfig,
    trust_weights: M3NumpyWeights,
    W: int,
) -> None:
    """Calibrate TriModalTrustMonitor on an augmented physiological reference cloud."""
    c_candidates = [float(config.c_ext), 1.0]
    p_candidates = [float(config.p_ext), 0.25]
    if config.backend == "immune_tme_4type":
        # Endogenous CXCL9/10 chemokine q accumulates locally above baseline bath q_ext=0
        p_candidates.append(3.5)
    for ev in config.events:
        if "c_ext" in ev.params:
            c_candidates.append(float(ev.params["c_ext"]))
        if "p_ext" in ev.params:
            p_candidates.append(float(ev.params["p_ext"]))

    c_env_max = max(c_candidates)
    p_env_max = max(p_candidates)
    rho_env_max = max(float(np.max(u0[:, 2])) if len(u0) > 0 else 1.0, 1.5)
    grad_env_max = max(
        float(np.max(u0[:, 3])) if len(u0) > 0 else 1.0,
        2.0,
        6.0 * c_env_max,
    )

    c_lo = min(0.05, 0.5 * c_env_max) if c_env_max > 0.0 else 0.0
    if c_env_max <= c_lo:
        c_env_max = c_lo + 0.15

    n_synth = 48
    rng_cal = np.random.default_rng(int(config.seed) + 104729)
    # Stratified Latin-Hypercube style deterministic sample across physiological bounds
    u_synth = np.empty((n_synth, 4), dtype=np.float64)
    bounds = (
        (c_lo, c_env_max),
        (0.0, p_env_max),
        (0.0, rho_env_max),
        (0.0, grad_env_max),
    )
    for col, (lo, hi) in enumerate(bounds):
        perm = rng_cal.permutation(n_synth)
        strata = (perm + rng_cal.uniform(0.0, 1.0, size=n_synth)) / float(n_synth)
        u_synth[:, col] = lo + strata * (hi - lo)

    if len(u0) > 0:
        u0_np = np.asarray(u0, dtype=np.float64)
        if len(u0_np) > 32:
            idx = np.linspace(0, len(u0_np) - 1, 32, dtype=int)
            u0_sub = u0_np[idx]
        else:
            u0_sub = u0_np
        u_ref = np.vstack([u0_sub, u_synth])
    else:
        u_ref = u_synth

    z_ref = np.zeros((len(u_ref), 4), dtype=np.float64)
    H_ref = np.repeat(u_ref[:, None, :], W, axis=1)
    monitor.fit_reference(
        u_ref,
        model_or_weights=trust_weights,
        z=z_ref,
        H=H_ref,
        dt=float(config.dt),
        reg=1e-4,
    )


def _classify_phenotype_strings(
    w: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
) -> List[str]:
    out: List[str] = []
    for wi, rpi, rdi in zip(w, r_prol, r_death):
        if wi <= 0.15:
            out.append("necrotic")
        elif (rpi - rdi) > 0.08:
            out.append("proliferating")
        else:
            out.append("quiescent")
    return out


def _assert_no_private_paths(payload_str: str) -> None:
    if _WINDOWS_ABS_RE.search(payload_str):
        raise ValueError("Sanitization check failed: Windows drive path detected in artifact payload")


def _sanitize_summary_urls(obj: Any) -> Any:
    if isinstance(obj, str):
        return _HTTP_URL_RE.sub("[external-url-removed]", obj)
    if isinstance(obj, list):
        return [_sanitize_summary_urls(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_summary_urls(v) for k, v in obj.items()}
    return obj


def run_scenario(
    config: ScenarioConfig,
    output_dir: Union[str, Path],
    fast_mode: bool = False,
) -> RunResult:
    """Execute a validated ScenarioConfig across v1 and v2 multi-organ/SoA backends."""
    config.validate()
    if config.backend in (
        "immune_tme",
        "warburg_metabolism",
        "cardiac_bocf",
        "million_cell_soa",
    ):
        from .multiorgan_backends import run_multiorgan_scenario

        return run_multiorgan_scenario(config, output_dir, fast_mode=fast_mode)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_dir_rel = _sanitize_output_dir(out_path)

    orig_n_steps = int(config.n_steps)
    n_steps_eff = (
        min(orig_n_steps, max(10, orig_n_steps // 3))
        if fast_mode
        else orig_n_steps
    )

    if fast_mode:
        G_eff = min(int(config.G), 40) if config.backend == "3d_m3" else min(int(config.G), 48)
    else:
        G_eff = int(config.G)

    if config.backend == "3d_m3":
        if fast_mode:
            n_cells_eff = min(int(config.n_cells), 650)
            init_radius_eff = float(config.init_radius) * (
                (n_cells_eff / max(1, int(config.n_cells))) ** (1.0 / 3.0)
            )
        else:
            n_cells_eff = int(config.n_cells)
            init_radius_eff = float(config.init_radius)
    elif config.backend == "2d_m3":
        if config.init_mode == "scratch":
            n_cells_eff = min(int(config.n_cells), 320) if fast_mode else int(config.n_cells)
            init_radius_eff = float(config.init_radius)
        else:
            if fast_mode:
                n_cells_eff = min(int(config.n_cells), 220)
                init_radius_eff = float(config.init_radius) * math.sqrt(
                    n_cells_eff / max(1, int(config.n_cells))
                )
            else:
                n_cells_eff = int(config.n_cells)
                init_radius_eff = float(config.init_radius)
    else:
        n_cells_eff = int(config.n_cells)
        init_radius_eff = float(config.init_radius)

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

    _, weights, checkpoint_source = _resolve_and_load_model(config, sim_cfg)
    trust_weights: M3NumpyWeights = (
        weights.backbone if isinstance(weights, FiLMNumpyWeights) else weights
    )
    W = int(trust_weights.window_size)

    # Scale scheduled events deterministically
    scaled_events: List[Tuple[int, int, ScheduledEvent]] = []
    for ev in config.events:
        s_step = (
            _scale_step_index(int(ev.step), orig_n_steps, n_steps_eff)
            if fast_mode
            else int(ev.step)
        )
        scaled_events.append((s_step, int(ev.step), ev))
    events_by_step: Dict[int, List[Tuple[int, int, ScheduledEvent]]] = {}
    for item in scaled_events:
        events_by_step.setdefault(item[0], []).append(item)

    # Instantiate backend simulator & initialize state
    sim_2d: Optional[HardDiscreteSimulator] = None
    sim_3d: Optional[HardDiscreteSimulator3D] = None
    tme_sim: Optional[TMESimulator] = None
    tme_state: Any = None

    if config.backend == "2d_m3":
        assert isinstance(weights, M3NumpyWeights)
        sim_2d = HardDiscreteSimulator(sim_cfg, weights, max_cells=int(config.max_cells))
        sim_2d.warmup()
        if config.init_mode == "scratch":
            _init_scratch_simulator(sim_2d, config, n_cells_eff)
        else:
            sim_2d.init_disk(
                n_cells=n_cells_eff,
                radius=init_radius_eff,
                seed=int(config.seed),
                w0=float(config.w_init),
                c_ext=float(config.c_ext),
                p_ext=float(config.p_ext),
            )
        u0 = (
            sim_2d.H[: sim_2d.n_active, -1, :].copy()
            if sim_2d.n_active > 0
            else np.zeros((0, 4), dtype=np.float64)
        )
    elif config.backend == "3d_m3":
        assert isinstance(weights, M3NumpyWeights)
        sim_3d = HardDiscreteSimulator3D(sim_cfg, weights, max_cells=int(config.max_cells))
        sim_3d.warmup()
        sim_3d.init_spheroid(
            n_cells=n_cells_eff,
            radius=init_radius_eff,
            seed=int(config.seed),
            w0=float(config.w_init),
            c_ext=float(config.c_ext),
            p_ext=float(config.p_ext),
        )
        u0 = (
            sim_3d.H[: sim_3d.n_active, -1, :].copy()
            if sim_3d.n_active > 0
            else np.zeros((0, 4), dtype=np.float64)
        )
    else:
        assert isinstance(weights, FiLMNumpyWeights)
        tp = config.tme_params
        raw_tumor = int(tp.get("n_tumor", 260))
        raw_tcell = int(tp.get("n_tcell", 140))
        raw_mac = int(tp.get("n_macrophage", 45))
        raw_caf = int(tp.get("n_caf", 16))
        if fast_mode:
            n_tumor = min(raw_tumor, max(8, int(round(raw_tumor * 0.45)))) if raw_tumor > 0 else 0
            n_tcell = min(raw_tcell, max(8, int(round(raw_tcell * 0.45)))) if raw_tcell > 0 else 0
            n_mac = min(raw_mac, max(8, int(round(raw_mac * 0.45)))) if raw_mac > 0 else 0
            n_caf = min(raw_caf, max(8, int(round(raw_caf * 0.45)))) if raw_caf > 0 else 0
        else:
            n_tumor, n_tcell, n_mac, n_caf = raw_tumor, raw_tcell, raw_mac, raw_caf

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
            name=str(config.name),
            n_tumor=n_tumor,
            n_tcell=n_tcell,
            n_macrophage=n_mac,
            n_caf=n_caf,
            max_cells=max(int(config.max_cells), n_tumor + n_tcell + n_mac + n_caf),
            chemokine_secretion_scale=float(tp.get("chemokine_secretion_scale", 1.6)),
            caf_barrier_strength=float(tp.get("caf_barrier_strength", 0.15)),
            caf_rep_extra=float(tp.get("caf_rep_extra", 0.0)),
            killing_boost=float(tp.get("killing_boost", 1.45)),
            intervention_step=None,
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

    # Event & PDE bound state
    c_base = float(config.c_ext)
    p_base = float(config.p_ext)
    c_running_max = max(c_base, 0.0)
    p_running_max = max(p_base, 0.0)
    # List of (expire_step, value); expire_step is None for permanent overrides
    c_overrides: List[Tuple[Optional[int], float]] = []
    p_overrides: List[Tuple[Optional[int], float]] = []

    wedge_cut_occurred = False
    com_ref = np.zeros((2,), dtype=np.float64)
    r_ref = float(init_radius_eff)
    theta_min_ref = -math.pi / 3.0
    theta_max_ref = math.pi / 3.0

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
    slot_overflow_count = 0

    # Rollout loop
    for step_idx in range(n_steps_eff):
        # Expire finished pulses before evaluating active overrides for step_idx
        c_overrides = [(exp, val) for (exp, val) in c_overrides if exp is None or step_idx < exp]
        p_overrides = [(exp, val) for (exp, val) in p_overrides if exp is None or step_idx < exp]

        # Apply events scheduled for step_idx
        for s_step, orig_step, ev in events_by_step.get(step_idx, ()):
            ev_rec: Dict[str, Any] = {
                "step": int(s_step),
                "original_step": int(orig_step),
                "event_type": str(ev.event_type),
                "params": dict(ev.params),
            }
            if ev.event_type == "drug_pulse":
                dur_eff: Optional[int] = None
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

            elif ev.event_type == "wedge_cut":
                theta_min_ref = float(ev.params.get("theta_min", -math.pi / 3.0))
                theta_max_ref = float(ev.params.get("theta_max", math.pi / 3.0))
                if sim_2d is not None:
                    n_pre = sim_2d.n_active
                    if n_pre > 0:
                        m_pre = np.clip(sim_2d.w[:n_pre] + sim_2d.d[:n_pre], 0.0, 1.0)
                        m_sum = float(np.sum(m_pre))
                        if m_sum > 1e-12:
                            com_ref = np.sum(m_pre[:, None] * sim_2d.x[:n_pre], axis=0) / m_sum
                        else:
                            com_ref = np.mean(sim_2d.x[:n_pre], axis=0)
                        r_vals = np.sqrt(np.sum((sim_2d.x[:n_pre] - com_ref[None, :]) ** 2, axis=-1))
                        r_ref = float(np.percentile(r_vals, 90))
                    else:
                        com_ref = np.zeros((2,), dtype=np.float64)
                        r_ref = 0.0
                    cells_excised = int(sim_2d.excise_wedge(theta_min_ref, theta_max_ref))
                elif sim_3d is not None:
                    n_pre = sim_3d.n_active
                    if n_pre > 0:
                        m_pre = np.clip(sim_3d.w[:n_pre] + sim_3d.d[:n_pre], 0.0, 1.0)
                        m_sum = float(np.sum(m_pre))
                        if m_sum > 1e-12:
                            com_3 = np.sum(m_pre[:, None] * sim_3d.x[:n_pre], axis=0) / m_sum
                        else:
                            com_3 = np.mean(sim_3d.x[:n_pre], axis=0)
                        com_ref = com_3[:2].copy()
                        r_vals = np.sqrt(np.sum((sim_3d.x[:n_pre, :2] - com_ref[None, :]) ** 2, axis=-1))
                        r_ref = float(np.percentile(r_vals, 90))
                    else:
                        com_ref = np.zeros((2,), dtype=np.float64)
                        r_ref = 0.0
                    cells_excised = int(sim_3d.excise_wedge(theta_min_ref, theta_max_ref))
                else:
                    cells_excised = 0
                wedge_cut_occurred = True
                ev_rec["cells_excised"] = int(cells_excised)

            elif ev.event_type == "stromal_intervention":
                assert tme_sim is not None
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
        p_ext_cur = p_overrides[-1][1] if p_overrides else p_base
        c_running_max = max(c_running_max, c_ext_cur)
        p_running_max = max(p_running_max, p_ext_cur)

        # Advance simulator one macro-step and gather canonical step arrays
        if sim_2d is not None:
            stats = sim_2d.step(c_ext=c_ext_cur, p_ext=p_ext_cur, dt=float(config.dt))
            n_act = int(sim_2d.n_active)
            t_cur = float(sim_2d.t)
            xy_act = sim_2d.x[:n_act]
            z_act = sim_2d.z[:n_act]
            H_act = sim_2d.H[:n_act]
            u_act = H_act[:, -1, :] if n_act > 0 else np.zeros((0, 4), dtype=np.float64)
            w_act = sim_2d.w[:n_act]
            d_act = sim_2d.d[:n_act]
            v_max_arr = stats["V_max"]
            r_prol_arr = stats["r_prol"]
            r_death_arr = stats["r_death"]
            chi_arr = stats["chi"]
            c_grid = sim_2d.c_grid
            p_grid = sim_2d.p_grid
            p_bound_eval: Optional[float] = p_running_max
            n_divisions = int(stats["n_divisions"])
            slot_overflow_count = int(stats.get("slot_overflow_count", 0))

            if n_act > 0:
                obs = compute_macro_observables(
                    xy_act, w_act, d_act, r_prol_arr, r_death_arr,
                    L=float(config.L), r_eq=float(config.r_eq), hard_mode=True,
                )
                m_alive = float(obs["M_alive"])
                m_necr = float(obs["M_necr"])
                m_tot = float(obs["M_tot"])
                r_eff = float(obs["R_eff"])
            else:
                m_alive = 0.0
                m_necr = 0.0
                m_tot = 0.0
                r_eff = 0.0

            core_tcell_val: Optional[float] = None
            tumor_surv_val: Optional[float] = None
            angular_fill_val: Optional[float] = (
                _sector_fill_fraction_exact(
                    xy_act, w_act, com_ref, r_ref, theta_min_ref, theta_max_ref
                )
                if wedge_cut_occurred
                else None
            )
            scratch_gap_val: Optional[float] = (
                _compute_scratch_gap_um_exact(xy_act, w_act, float(config.l0_um))
                if config.init_mode == "scratch"
                else None
            )

        elif sim_3d is not None:
            stats = sim_3d.step(c_ext=c_ext_cur, p_ext=p_ext_cur, dt=float(config.dt))
            n_act = int(sim_3d.n_active)
            t_cur = float(sim_3d.t)
            xyz_act = sim_3d.x[:n_act]
            xy_act = xyz_act[:, :2]
            z_act = sim_3d.z[:n_act]
            H_act = sim_3d.H[:n_act]
            u_act = H_act[:, -1, :] if n_act > 0 else np.zeros((0, 4), dtype=np.float64)
            w_act = sim_3d.w[:n_act]
            d_act = sim_3d.d[:n_act]
            v_max_arr = stats["V_max"]
            r_prol_arr = stats["r_prol"]
            r_death_arr = stats["r_death"]
            chi_arr = stats["chi"]
            c_grid = sim_3d.c_grid
            p_grid = sim_3d.p_grid
            p_bound_eval = p_running_max
            n_divisions = int(stats["n_divisions"])
            slot_overflow_count = int(stats.get("slot_overflow_count", 0))

            if n_act > 0:
                obs3 = compute_macro_observables_3d(
                    xyz_act, w_act, d_act, r_prol_arr, r_death_arr,
                    L=float(config.L), r_eq=float(config.r_eq), hard_mode=True,
                )
                m_alive = float(obs3["M_alive"])
                m_necr = float(obs3["M_necr"])
                m_tot = float(obs3["M_tot"])
                r_eff = float(obs3["R_eff_3d"])
            else:
                m_alive = 0.0
                m_necr = 0.0
                m_tot = 0.0
                r_eff = 0.0

            core_tcell_val = None
            tumor_surv_val = None
            angular_fill_val = (
                _sector_fill_fraction_exact(
                    xy_act, w_act, com_ref, r_ref, theta_min_ref, theta_max_ref
                )
                if wedge_cut_occurred
                else None
            )
            scratch_gap_val = None

        else:
            assert tme_sim is not None and tme_state is not None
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
            chi_arr = aux["chi"]
            c_grid = tme_state.c_grid
            p_grid = tme_state.q_grid
            p_bound_eval = None
            n_divisions = int(aux["n_divisions"])
            # Track capacity overflow if parents >= w_div exceeded vacant slots
            slot_overflow_count = 0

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
                m_alive = 0.0
                m_necr = 0.0
                m_tot = 0.0
                r_eff = 0.0

            tme_m = compute_tme_metrics(tme_state)
            core_tcell_val = float(tme_m["core_tcell_infiltration"])
            tumor_surv_val = float(tme_m["tumor_survival"])
            angular_fill_val = None
            scratch_gap_val = None

        # Canonical conservation & TriModalTrustMonitor evaluation
        if config.enable_trust_monitor:
            report = monitor.evaluate_step(
                V_max=v_max_arr,
                r_prol=r_prol_arr,
                r_death=r_death_arr,
                c_grid=c_grid,
                p_grid=p_grid,
                c_max_bound=float(c_running_max),
                p_max_bound=p_bound_eval,
                u=u_act,
                z=z_act,
                H=H_act,
                model_or_weights=trust_weights,
                dt=float(config.dt),
            )
            r_cons = float(report.R_cons)
            d_ood = float(report.D_OOD)
            sigma_ens = float(report.sigma_ens)
            step_trusted = bool(report.trusted)
            if report.B_z is not None:
                b_z_val = float(report.B_z)
        else:
            cons = compute_conservation_residual(
                V_max=v_max_arr,
                r_prol=r_prol_arr,
                r_death=r_death_arr,
                c_grid=c_grid,
                p_grid=p_grid,
                c_max_bound=float(c_running_max),
                p_max_bound=p_bound_eval,
            )
            r_cons = float(cons["R_cons"])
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
        p_min = float(np.min(p_grid)) if p_grid.size > 0 else 0.0
        p_max = float(np.max(p_grid)) if p_grid.size > 0 else 0.0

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
            d_ood,
            sigma_ens,
        )
        if not all(math.isfinite(v) for v in step_scalars):
            zero_nan_inf = False

        if math.isfinite(r_cons):
            max_R_cons = max(max_R_cons, r_cons)
        else:
            max_R_cons = float("inf")
        if math.isfinite(d_ood):
            max_d_ood = max(max_d_ood, d_ood)
        if math.isfinite(sigma_ens):
            max_sigma_ens = max(max_sigma_ens, sigma_ens)
        if math.isfinite(z_inf_max):
            max_z_inf = max(max_z_inf, z_inf_max)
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
            "p_min": p_min,
            "p_max": p_max,
            "z_inf_max": z_inf_max,
            "B_z": b_z_val,
            "R_cons": r_cons,
            "D_OOD": d_ood,
            "sigma_ens": sigma_ens,
            "trusted": bool(step_trusted),
            "c_ext": float(c_ext_cur),
            "p_ext": float(p_ext_cur),
            "n_divisions": int(n_divisions),
            "core_tcell_infiltration": 0.0 if core_tcell_val is None else float(core_tcell_val),
            "tumor_survival": 0.0 if tumor_surv_val is None else float(tumor_surv_val),
            "angular_gap_fill": 0.0 if angular_fill_val is None else float(angular_fill_val),
            "scratch_gap_um": 0.0 if scratch_gap_val is None else float(scratch_gap_val),
        }
        timeseries.append(row)

        history_t.append(t_cur)
        history_M_alive.append(m_alive)
        history_M_necr.append(m_necr)
        history_c_min.append(c_min)
        history_R_cons.append(r_cons)

    # Extract final snapshot arrays uniformly across all 3 backends
    if sim_2d is not None:
        n_fin = int(sim_2d.n_active)
        t_fin = float(sim_2d.t)
        coords_3d = np.zeros((n_fin, 3), dtype=np.float64)
        if n_fin > 0:
            coords_3d[:, :2] = sim_2d.x[:n_fin]
        w_fin = sim_2d.w[:n_fin].copy()
        d_fin = sim_2d.d[:n_fin].copy()
        ct_fin = np.zeros((n_fin,), dtype=np.uint8)
        vmax_fin = np.asarray(sim_2d.last_stats["V_max"], dtype=np.float64)[:n_fin].copy()
        rp_fin = np.asarray(sim_2d.last_stats["r_prol"], dtype=np.float64)[:n_fin].copy()
        rd_fin = np.asarray(sim_2d.last_stats["r_death"], dtype=np.float64)[:n_fin].copy()
        chi_fin = np.asarray(sim_2d.last_stats["chi"], dtype=np.float64)[:n_fin].copy()
        c_grid_fin = sim_2d.c_grid.copy()
        p_grid_fin = sim_2d.p_grid.copy()
    elif sim_3d is not None:
        n_fin = int(sim_3d.n_active)
        t_fin = float(sim_3d.t)
        coords_3d = sim_3d.x[:n_fin].copy()
        w_fin = sim_3d.w[:n_fin].copy()
        d_fin = sim_3d.d[:n_fin].copy()
        ct_fin = np.zeros((n_fin,), dtype=np.uint8)
        vmax_fin = np.asarray(sim_3d.last_stats["V_max"], dtype=np.float64)[:n_fin].copy()
        rp_fin = np.asarray(sim_3d.last_stats["r_prol"], dtype=np.float64)[:n_fin].copy()
        rd_fin = np.asarray(sim_3d.last_stats["r_death"], dtype=np.float64)[:n_fin].copy()
        chi_fin = np.asarray(sim_3d.last_stats["chi"], dtype=np.float64)[:n_fin].copy()
        c_grid_fin = sim_3d.c_grid.copy()
        p_grid_fin = sim_3d.p_grid.copy()
    else:
        assert tme_sim is not None and tme_state is not None
        t_fin = float(tme_state.t)
        m_all = np.clip(tme_state.w + tme_state.d, 0.0, 1.0)
        act_mask = m_all >= ACTIVE_MASS_THRESH
        n_fin = int(np.sum(act_mask))
        coords_3d = np.zeros((n_fin, 3), dtype=np.float64)
        if n_fin > 0:
            coords_3d[:, :2] = tme_state.x[act_mask]
        w_fin = tme_state.w[act_mask].copy()
        d_fin = tme_state.d[act_mask].copy()
        ct_fin = tme_state.cell_type[act_mask].astype(np.uint8, copy=True)

        # Evaluate FiLM-TAN rates on the final post-mitosis active state so lengths match n_fin
        if n_fin > 0:
            H_act_fin = tme_state.H[act_mask]
            z_act_fin = tme_state.z[act_mask]
            u_act_fin = H_act_fin[:, -1, :]
            out_rates = tme_sim.model if tme_sim.model is not None else None
            if out_rates is not None:
                p_first = next(out_rates.parameters(), None)
                dtype_t = p_first.dtype if p_first is not None else torch.float32
                dev_t = p_first.device if p_first is not None else torch.device("cpu")
                with torch.no_grad():
                    _, _, r_dict = out_rates.forward_step(
                        torch.as_tensor(u_act_fin, dtype=dtype_t, device=dev_t),
                        torch.as_tensor(z_act_fin, dtype=dtype_t, device=dev_t),
                        torch.as_tensor(H_act_fin, dtype=dtype_t, device=dev_t),
                        torch.as_tensor(ct_fin, dtype=torch.long, device=dev_t),
                        float(config.dt),
                    )
                vmax_fin = r_dict["V_max"].detach().cpu().numpy().astype(np.float64)
                rp_fin = r_dict["r_prol"].detach().cpu().numpy().astype(np.float64)
                rd_fin = r_dict["r_death"].detach().cpu().numpy().astype(np.float64)
                chi_fin = r_dict["chi"].detach().cpu().numpy().astype(np.float64)
            else:
                from immune_tme_demo.film_tan_model import film_tan_step_into

                zn_tmp = np.zeros_like(z_act_fin)
                Hn_tmp = np.zeros_like(H_act_fin)
                vmax_fin = np.zeros((n_fin,), dtype=np.float64)
                rp_fin = np.zeros((n_fin,), dtype=np.float64)
                rd_fin = np.zeros((n_fin,), dtype=np.float64)
                chi_fin = np.zeros((n_fin,), dtype=np.float64)
                rkill_tmp = np.zeros((n_fin,), dtype=np.float64)
                assert tme_sim.weights is not None
                film_tan_step_into(
                    np.ascontiguousarray(u_act_fin, dtype=np.float64),
                    np.ascontiguousarray(z_act_fin, dtype=np.float64),
                    np.ascontiguousarray(H_act_fin, dtype=np.float64),
                    np.ascontiguousarray(ct_fin, dtype=np.uint8),
                    n_fin,
                    tme_sim.weights,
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
        p_grid_fin = tme_state.q_grid.copy()

    # Final finiteness check across all arrays
    for arr in (coords_3d, w_fin, d_fin, vmax_fin, rp_fin, rd_fin, chi_fin, c_grid_fin, p_grid_fin):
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
        "core_tcell_infiltration": core_tcell_val if config.backend == "immune_tme_4type" else None,
        "tumor_survival": tumor_surv_val if config.backend == "immune_tme_4type" else None,
        "angular_gap_fill": angular_fill_val if wedge_cut_occurred else None,
        "scratch_gap_um": scratch_gap_val if config.init_mode == "scratch" else None,
    }

    artifacts: Dict[str, str] = {
        "summary": "summary.json",
        "timeseries": "timeseries.csv",
        "final_cells": "final_cells.csv",
        "snapshots": "snapshots.npz",
    }

    summary: Dict[str, Any] = _sanitize_summary_urls(
        {
            "schema_version": "1.0.0",
            "scenario_name": str(config.name),
            "description": str(config.description),
            "backend": str(config.backend),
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
                "slot_overflow_count": int(slot_overflow_count),
                "all_trusted": bool(all_trusted),
            },
            "final_metrics": final_metrics,
            "events_applied": events_applied,
            "artifacts": dict(artifacts),
        }
    )

    # 1. Write summary.json
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    _assert_no_private_paths(summary_text)
    (out_path / "summary.json").write_text(summary_text, encoding="utf-8")

    # 2. Write timeseries.csv
    with (out_path / "timeseries.csv").open("w", encoding="utf-8", newline="") as f_ts:
        writer = csv.DictWriter(f_ts, fieldnames=list(_TIMESERIES_COLUMNS))
        writer.writeheader()
        for row in timeseries:
            writer.writerow({k: row[k] for k in _TIMESERIES_COLUMNS})

    # 3. Write final_cells.csv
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

    # 4. Write snapshots.npz
    np.savez_compressed(
        out_path / "snapshots.npz",
        coords_3d=coords_3d,
        w=w_fin,
        d=d_fin,
        cell_type=ct_fin,
        V_max=vmax_fin,
        r_prol=rp_fin,
        r_death=rd_fin,
        chi=chi_fin,
        c_grid=c_grid_fin,
        p_grid=p_grid_fin,
        domain_L=np.asarray(float(config.L), dtype=np.float64),
        t=np.asarray(t_fin, dtype=np.float64),
        step=np.asarray(n_steps_eff, dtype=np.int64),
        history_t=np.asarray(history_t, dtype=np.float64),
        history_M_alive=np.asarray(history_M_alive, dtype=np.float64),
        history_M_necr=np.asarray(history_M_necr, dtype=np.float64),
        history_c_min=np.asarray(history_c_min, dtype=np.float64),
        history_R_cons=np.asarray(history_R_cons, dtype=np.float64),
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

    return RunResult(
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
    )
