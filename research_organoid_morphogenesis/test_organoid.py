"""Black-box acceptance, regression, conservation, parity, and hygiene tests
for ``research_organoid_morphogenesis/``.

Covers SPEC.md §5 requirements:
1. Model & Budget Invariants:
   - 650 <= total_params <= 850, FP32 footprint < 3584 B (< 3.5 KB),
     O(1)-in-W across W in {5, 10, 20}.
   - Branchless FiLM AST/source audit on OrganoidTANCell.forward_step,
     _organoid_micro_step_nb, and eval_organoid_micro_nb, plus runtime
     consistency across fates {0, 1, 2}.
   - Physics locks on extreme/OOD inputs and exp_euler ||z||_inf <= B_z.
2. PyTorch-vs-Numba Parity:
   - verify_pytorch_numba_parity in both FP64 and FP32 (< 1e-5 over 10 steps)
     and independent multi-step autoregressive verification across fates {0, 1, 2}.
3. 3D Patankar-IMEX Positivity & R_cons == 0.0:
   - Stress test with large dt_sub (1.5) and strong sinks/sources confirming
     c_grid >= 0.0, w_grid >= 0.0, and R_cons == 0.0.
   - Negative-control tamper tests on compute_organoid_conservation_residual.
   - Short 3D simulation check across all 3 regimes.
4. Exp O1 / O2 / O3 Statistical & Deliverable Gates:
   - Reload results_organoid.json with strict finiteness, all_passed is True,
     independent re-verification of Exp O1 and Exp O2 Welch/Cohen's d gates,
     Exp O3 parity/budget gates, valid PNG (>= 1000x800, DPI >= 200),
     valid VTK Legacy ASCII 3.0 POLYDATA, and report/README metric alignment.
5. Path Sanitization & Workspace Hygiene:
   - Zero forbidden Windows/user paths or OS usernames in workspace files.
   - Zero __pycache__ directories inside research_organoid_morphogenesis/.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import ast
import getpass
import inspect
import json
import math
from pathlib import Path
import re
import textwrap
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
from scipy import stats
import torch

ORG_DIR = Path(__file__).resolve().parent
REPO_ROOT = ORG_DIR.parent

for _p in (str(REPO_ROOT), str(ORG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import research_organoid_morphogenesis.organoid_tan_model as otm  # noqa: E402
from research_organoid_morphogenesis.organoid_tan_model import (  # noqa: E402
    DEFAULT_CHI_CAP,
    DEFAULT_GAMMA_01_CAP,
    DEFAULT_GAMMA_12_CAP,
    DEFAULT_R_APOP_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_O2_CAP,
    DEFAULT_WINDOW_SIZE,
    DIFFERENTIATED_EPITHELIAL,
    FATE_NAMES,
    LGR5_STEM,
    NUM_FATES,
    TRANSIT_AMPLIFYING,
    VALID_REGIMES,
    Organoid3DSimulator,
    OrganoidNumpyWeights,
    OrganoidSimConfig,
    OrganoidState,
    OrganoidTANCell,
    compute_organoid_conservation_residual,
    compute_organoid_metrics,
    eval_organoid_micro_nb,
    extract_organoid_numpy_weights,
    latent_bound_Bz,
    verify_pytorch_numba_parity,
)


READOUT_KEYS: Tuple[str, ...] = (
    "V_O2",
    "r_prol",
    "r_apop",
    "gamma_01",
    "gamma_12",
    "chi",
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _build_forbidden_path_patterns() -> Tuple[re.Pattern[str], ...]:
    """Construct path-leak regexes dynamically so this file never self-matches."""
    colon = chr(58)
    bslash = chr(92)
    users_tok = "Us" + "ers"
    file_scheme = "fi" + "le" + colon + "/" * 3
    drive_prefix = "(?<![A-Za-z0-9_])[A-Za-z]" + colon
    patterns: List[re.Pattern[str]] = [
        re.compile(f"{drive_prefix}{bslash}{bslash}"),
        re.compile(f"{drive_prefix}/"),
        re.compile(f"{bslash}{bslash}{users_tok}{bslash}{bslash}", re.IGNORECASE),
        re.compile(f"/{users_tok}/", re.IGNORECASE),
        re.compile(re.escape(file_scheme), re.IGNORECASE),
    ]
    return tuple(patterns)


def _active_usernames() -> Tuple[str, ...]:
    names = set()
    for candidate in (os.environ.get("USERNAME"), getpass.getuser()):
        if isinstance(candidate, str):
            stripped = candidate.strip()
            if len(stripped) >= 2:
                names.add(stripped)
    return tuple(sorted(names))


def _assert_no_forbidden_paths_or_usernames(text: str, label: str) -> None:
    for pat in _build_forbidden_path_patterns():
        m = pat.search(text)
        assert m is None, (
            f"Forbidden path pattern {pat.pattern!r} found in {label}: "
            f"{text[max(0, m.start() - 16):m.end() + 32]!r}"
        )
    for uname in _active_usernames():
        idx = text.find(uname)
        assert idx == -1, (
            f"Forbidden OS username token found in {label} at offset {idx}"
        )


def _assert_recursive_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite scalar at {loc}: {obj!r}"
        return
    if isinstance(obj, np.ndarray):
        assert np.all(np.isfinite(obj)), f"Non-finite ndarray at {loc}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_recursive_finite(v, f"{loc}[{idx}]")


def _load_results_json() -> Dict[str, Any]:
    json_path = ORG_DIR / "results_organoid.json"
    assert json_path.is_file() and json_path.stat().st_size > 100, (
        f"Missing or empty results JSON: {json_path.name}"
    )
    raw = json_path.read_text(encoding="utf-8")

    def _reject_nonfinite(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    data = json.loads(raw, parse_constant=_reject_nonfinite)
    json.dumps(data, allow_nan=False)
    _assert_recursive_finite(data, loc="results_organoid")
    return data


def _make_micro_inputs(
    n: int,
    W: int,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    u_np = np.column_stack(
        [
            rng.uniform(0.0, 1.5, size=n),   # w_loc
            rng.uniform(0.05, 1.0, size=n),  # c_loc
            rng.uniform(0.0, 1.5, size=n),   # rho_loc
            rng.uniform(0.0, 2.5, size=n),   # ||grad_w||_2
        ]
    )
    H_np = rng.uniform(0.0, 1.2, size=(n, W, 4))
    z_np = rng.uniform(-0.5, 0.5, size=(n, 4))
    fates_np = (np.arange(n) % NUM_FATES).astype(np.int64)
    return (
        torch.tensor(u_np, dtype=dtype),
        torch.tensor(z_np, dtype=dtype),
        torch.tensor(H_np, dtype=dtype),
        torch.tensor(fates_np, dtype=torch.long),
    )


def _create_simulator(
    cfg: OrganoidSimConfig,
    model: Optional[OrganoidTANCell] = None,
) -> Organoid3DSimulator:
    if model is None:
        model = OrganoidTANCell(cfg=cfg, init_preset="organoid_biophysical")
    weights = extract_organoid_numpy_weights(model, dtype=np.float64)
    sig = inspect.signature(Organoid3DSimulator)
    kwargs: Dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if name in ("cfg", "config"):
            kwargs[name] = cfg
        elif name in ("model", "cell_model"):
            kwargs[name] = model
        elif name in ("weights", "cell_weights"):
            kwargs[name] = weights
        elif param.default is inspect.Parameter.empty:
            raise AssertionError(
                f"Unmapped required parameter {name!r} in Organoid3DSimulator{sig}"
            )
    return Organoid3DSimulator(**kwargs)


def _init_simulator(
    sim: Organoid3DSimulator,
    regime: str,
    seed: int = 0,
) -> OrganoidState:
    if hasattr(sim, "init_organoid"):
        ret = sim.init_organoid(regime=regime, seed=seed)
        if isinstance(ret, OrganoidState):
            return ret
        if hasattr(sim, "state"):
            return sim.state
    if hasattr(otm, "init_organoid"):
        ret = otm.init_organoid(sim, regime=regime, seed=seed)
        if isinstance(ret, OrganoidState):
            return ret
    assert hasattr(sim, "state") and isinstance(sim.state, OrganoidState)
    return sim.state


def _get_sim_state(sim: Organoid3DSimulator) -> OrganoidState:
    if hasattr(sim, "state") and isinstance(sim.state, OrganoidState):
        return sim.state
    raise AssertionError("Organoid3DSimulator must expose .state as OrganoidState")


def _extract_summary_mean(regime_obj: Dict[str, Any], key: str) -> float:
    summary = regime_obj.get("summary", regime_obj)
    assert key in summary, f"Missing summary metric {key!r} in keys={list(summary.keys())}"
    val = summary[key]
    if isinstance(val, dict) and "mean" in val:
        return float(val["mean"])
    return float(val)


def _extract_per_seed_array(regime_obj: Dict[str, Any], key: str) -> np.ndarray:
    per_seed = regime_obj["per_seed"]
    assert isinstance(per_seed, list) and len(per_seed) > 0
    vals = [float(row[key]) for row in per_seed]
    arr = np.asarray(vals, dtype=np.float64)
    assert np.all(np.isfinite(arr))
    return arr


def _independent_two_sample_stats(
    x: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """Independent Welch t-test, Mann-Whitney U, and pooled-SD Cohen's d."""
    nx = len(x)
    ny = len(y)
    assert nx >= 2 and ny >= 2
    t_res = stats.ttest_ind(x, y, equal_var=False, alternative="two-sided")
    u_res = stats.mannwhitneyu(x, y, alternative="two-sided")
    sx2 = float(np.var(x, ddof=1))
    sy2 = float(np.var(y, ddof=1))
    pooled_sd = math.sqrt(((nx - 1) * sx2 + (ny - 1) * sy2) / float(nx + ny - 2))
    cohens_d = (float(np.mean(x)) - float(np.mean(y))) / max(pooled_sd, 1e-12)
    return {
        "welch_t": float(t_res.statistic),
        "welch_p": float(t_res.pvalue),
        "mannwhitney_u": float(u_res.statistic),
        "mannwhitney_p": float(u_res.pvalue),
        "cohens_d": float(cohens_d),
        "abs_cohens_d": float(abs(cohens_d)),
    }


def _extract_source_for_ast(fn: Any) -> str:
    raw = inspect.getsource(fn)
    return textwrap.dedent(raw)


def _assert_no_fate_branching_in_ast(fn: Any, fn_label: str) -> None:
    src = _extract_source_for_ast(fn)
    tree = ast.parse(src)
    fate_tokens = {
        "cell_fate",
        "fate",
        "tau",
        "ct",
        "lgr5_stem",
        "transit_amplifying",
        "differentiated_epithelial",
    }

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            test_src = ast.unparse(node.test).lower() if hasattr(ast, "unparse") else ""
            for tok in fate_tokens:
                assert re.search(rf"\b{re.escape(tok)}\b", test_src) is None, (
                    f"Conditional branching on {tok!r} detected in {fn_label}: {test_src}"
                )
        elif isinstance(node, ast.Call):
            func_src = ast.unparse(node.func).lower() if hasattr(ast, "unparse") else ""
            if func_src.endswith(".where") or func_src in ("where", "np.where", "torch.where"):
                args_src = " ".join(
                    ast.unparse(a).lower() for a in node.args
                ) if hasattr(ast, "unparse") else ""
                for tok in fate_tokens:
                    assert re.search(rf"\b{re.escape(tok)}\b", args_src) is None, (
                        f"Masked where-branching on {tok!r} detected in {fn_label}: {args_src}"
                    )


# ---------------------------------------------------------------------------
# 1. Model & Budget Invariants
# ---------------------------------------------------------------------------


class TestModelBudgetAndInvariants:
    def test_constants_and_config_validation(self) -> None:
        assert LGR5_STEM == 0
        assert TRANSIT_AMPLIFYING == 1
        assert DIFFERENTIATED_EPITHELIAL == 2
        assert NUM_FATES == 3
        assert tuple(FATE_NAMES) == (
            "Lgr5_Stem",
            "Transit_Amplifying",
            "Differentiated_Epithelial",
        )
        assert tuple(VALID_REGIMES) == (
            "uniform_wnt_cyst",
            "physiological_budding",
            "wnt_withdrawal_collapse",
        )

        assert DEFAULT_V_O2_CAP == pytest.approx(0.0045)
        assert DEFAULT_R_PROL_CAP == pytest.approx(0.70)
        assert DEFAULT_R_APOP_CAP == pytest.approx(0.50)
        assert DEFAULT_GAMMA_01_CAP == pytest.approx(0.40)
        assert DEFAULT_GAMMA_12_CAP == pytest.approx(0.45)
        assert DEFAULT_CHI_CAP == pytest.approx(0.15)
        assert DEFAULT_WINDOW_SIZE == 5

        cfg = OrganoidSimConfig()
        assert cfg.G == 32
        assert cfg.L == pytest.approx(1.0)
        assert cfg.dt == pytest.approx(0.25)
        assert cfg.M_pde == 4
        assert cfg.W == 5

        invalid_kwargs_list = [
            {"G": 4},
            {"M_pde": 0},
            {"M_mech": 0},
            {"K_rb": 4},
            {"K_rb": 32, "K_rb_max": 16},
            {"rb_tol": 0.0},
            {"max_cells": 8},
            {"W": 0},
            {"lambda_max": 0.05},
        ]
        for bad_kw in invalid_kwargs_list:
            with pytest.raises(ValueError):
                OrganoidSimConfig(**bad_kw)

    def test_parameter_budget_and_fp32_footprint(self) -> None:
        model = OrganoidTANCell()
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert 650 <= total_params <= 850, f"Expected 650 <= P <= 850, got {total_params}"
        assert total_params == 772, f"Expected exact P = 772 per SPEC, got {total_params}"

        fp32_bytes = total_params * 4
        assert fp32_bytes < 3584, f"FP32 footprint {fp32_bytes} B >= 3584 B (3.5 KB)"

        bd = model.parameter_breakdown()
        assert isinstance(bd, dict)
        assert int(bd["total_params"]) == total_params
        assert int(bd["fp32_bytes"]) == fp32_bytes
        assert float(bd["fp32_kb"]) == pytest.approx(fp32_bytes / 1024.0, rel=1e-6)
        assert bd["o1_in_W"] is True

    @pytest.mark.parametrize("W", [5, 10, 20])
    def test_o1_in_window_size_invariance(self, W: int) -> None:
        cfg = OrganoidSimConfig(W=W)
        model_w = OrganoidTANCell(cfg=cfg, window_size=W)
        p_w = sum(p.numel() for p in model_w.parameters() if p.requires_grad)
        p_ref = sum(p.numel() for p in OrganoidTANCell().parameters() if p.requires_grad)
        assert 650 <= p_w <= 850
        assert p_w == p_ref, f"Parameter count varied with W={W}: {p_w} != {p_ref}"

        u, z, H, cell_fate = _make_micro_inputs(n=15, W=W, seed=10 + W, dtype=torch.float32)
        with torch.no_grad():
            z_next, H_next, out = model_w.forward_step(u, z, H, cell_fate, dt=0.25)

        assert z_next.shape == (15, 4)
        assert H_next.shape == (15, W, 4)
        for key in READOUT_KEYS:
            assert key in out and out[key].shape == (15,)
            assert torch.all(torch.isfinite(out[key]))

    def test_branchless_film_ast_audit_and_runtime_consistency(self) -> None:
        # 1) Static AST inspection on PyTorch forward_step and Numba micro kernels
        _assert_no_fate_branching_in_ast(
            OrganoidTANCell.forward_step,
            "OrganoidTANCell.forward_step",
        )
        _assert_no_fate_branching_in_ast(
            eval_organoid_micro_nb,
            "eval_organoid_micro_nb",
        )
        micro_nb = getattr(otm, "_organoid_micro_step_nb", None)
        assert micro_nb is not None, "Missing _organoid_micro_step_nb kernel"
        target_nb = getattr(micro_nb, "py_func", micro_nb)
        _assert_no_fate_branching_in_ast(target_nb, "_organoid_micro_step_nb")

        # 2) Runtime consistency: mixed-fate batch == sliced pure-fate batches
        model = OrganoidTANCell(init_preset="organoid_biophysical").double().eval()
        weights = extract_organoid_numpy_weights(model, dtype=np.float64)
        u, z, H, _ = _make_micro_inputs(n=18, W=5, seed=77, dtype=torch.float64)
        fate_mixed = torch.tensor([i % NUM_FATES for i in range(18)], dtype=torch.long)

        with torch.no_grad():
            zm, Hm, om = model.forward_step(u, z, H, fate_mixed, dt=0.25)
            for f_idx in range(NUM_FATES):
                f_pure = torch.full((18,), f_idx, dtype=torch.long)
                zp, Hp, op = model.forward_step(u, z, H, f_pure, dt=0.25)
                mask = fate_mixed == f_idx
                assert torch.allclose(zm[mask], zp[mask], atol=1e-12)
                assert torch.allclose(Hm[mask], Hp[mask], atol=1e-12)
                for key in READOUT_KEYS:
                    assert torch.allclose(om[key][mask], op[key][mask], atol=1e-12)

        # Verify Numba kernel mixed-fate consistency as well
        u_np = u.numpy()
        z_np = z.numpy()
        H_np = H.numpy()
        fm_np = fate_mixed.numpy()
        z_nb_m, H_nb_m, o_nb_m = eval_organoid_micro_nb(u_np, z_np, H_np, fm_np, weights, 0.25)
        for f_idx in range(NUM_FATES):
            fp_np = np.full(18, f_idx, dtype=np.int64)
            z_nb_p, H_nb_p, o_nb_p = eval_organoid_micro_nb(u_np, z_np, H_np, fp_np, weights, 0.25)
            mask_np = fm_np == f_idx
            assert np.allclose(z_nb_m[mask_np], z_nb_p[mask_np], atol=1e-12)
            assert np.allclose(H_nb_m[mask_np], H_nb_p[mask_np], atol=1e-12)
            for key in READOUT_KEYS:
                assert np.allclose(o_nb_m[key][mask_np], o_nb_p[key][mask_np], atol=1e-12)

        # 3) Distinct fates produce genuinely distinct FiLM readouts
        with torch.no_grad():
            _, _, out_stem = model.forward_step(u, z, H, torch.zeros(18, dtype=torch.long), dt=0.25)
            _, _, out_ta = model.forward_step(u, z, H, torch.ones(18, dtype=torch.long), dt=0.25)
            _, _, out_diff = model.forward_step(u, z, H, torch.full((18,), 2, dtype=torch.long), dt=0.25)
        assert float(torch.mean(out_stem["r_prol"]).item()) > float(torch.mean(out_diff["r_prol"]).item()) + 1e-3
        assert float(torch.max(torch.abs(out_ta["gamma_12"] - out_stem["gamma_12"])).item()) > 1e-4

    @pytest.mark.parametrize("dt", [1e-9, 0.25, 5.0, 50.0, 200.0])
    def test_physics_locks_extreme_ood_and_exp_euler_bound(self, dt: float) -> None:
        cfg = OrganoidSimConfig()
        model = OrganoidTANCell(
            cfg=cfg,
            latent_integrator="exp_euler",
            init_preset="organoid_biophysical",
        ).double().eval()
        weights = extract_organoid_numpy_weights(model, dtype=np.float64)

        Bz = float(latent_bound_Bz(model))
        Bz_w = float(latent_bound_Bz(weights))
        assert math.isfinite(Bz) and Bz > 0.0
        assert Bz == pytest.approx(Bz_w, rel=1e-12, abs=1e-12)

        rng = np.random.default_rng(2026)
        n = 60
        z_np = rng.uniform(-Bz, Bz, size=(n, 4))
        z_np[0, :] = Bz
        z_np[1, :] = -Bz
        z_np[2, :] = 0.0
        fate_np = np.array([i % NUM_FATES for i in range(n)], dtype=np.int64)

        # Extreme / OOD inputs covering w in [0, 1e3], c in [0, 1e3], large rho_loc, large grad_w
        u_cases = np.zeros((n, 4), dtype=np.float64)
        u_cases[:, 0] = rng.choice([0.0, 1e-6, 0.5, 1.0, 50.0, 1000.0], size=n)
        u_cases[:, 1] = rng.choice([0.0, 1e-6, 0.2, 1.0, 50.0, 1000.0], size=n)
        u_cases[:, 2] = rng.choice([0.0, 0.5, 5.0, 100.0, 1000.0], size=n)
        u_cases[:, 3] = rng.choice([0.0, 1.0, 25.0, 500.0, 1000.0], size=n)
        u_cases[0] = [0.0, 0.0, 0.0, 0.0]
        u_cases[1] = [1000.0, 1000.0, 1000.0, 1000.0]
        u_cases[2] = [1000.0, 0.0, 1000.0, 0.0]
        u_cases[3] = [0.0, 1000.0, 0.0, 1000.0]

        H_np = rng.uniform(0.0, 1000.0, size=(n, cfg.W, 4))
        z_t = torch.tensor(z_np, dtype=torch.float64)
        H_t = torch.tensor(H_np, dtype=torch.float64)
        fate_t = torch.tensor(fate_np, dtype=torch.long)

        z_nb = z_np.copy()
        H_nb = H_np.copy()

        with torch.no_grad():
            for step_i in range(5):
                u_step = u_cases if step_i == 0 else rng.uniform(0.0, 1000.0, size=(n, 4))
                u_t = torch.tensor(u_step, dtype=torch.float64)
                z_t, H_t, out_t = model.forward_step(u_t, z_t, H_t, fate_t, dt=dt)
                z_nb, H_nb, out_nb = eval_organoid_micro_nb(u_step, z_nb, H_nb, fate_np, weights, dt)

                assert torch.all(torch.isfinite(z_t))
                assert torch.all(torch.isfinite(H_t))
                assert np.all(np.isfinite(z_nb))
                assert np.all(np.isfinite(H_nb))

                z_inf_t = float(torch.max(torch.abs(z_t)).item())
                z_inf_nb = float(np.max(np.abs(z_nb)))
                assert z_inf_t <= Bz + 1e-12, f"PyTorch ||z||_inf={z_inf_t} > B_z={Bz} at dt={dt}"
                assert z_inf_nb <= Bz + 1e-12, f"Numba ||z||_inf={z_inf_nb} > B_z={Bz} at dt={dt}"

                for out_dict, is_torch in ((out_t, True), (out_nb, False)):
                    vals = {
                        k: (out_dict[k].numpy() if is_torch else np.asarray(out_dict[k]))
                        for k in READOUT_KEYS
                    }
                    for k, arr in vals.items():
                        assert np.all(np.isfinite(arr)), f"Non-finite {k} at dt={dt}"
                    assert np.all((vals["V_O2"] >= 0.0) & (vals["V_O2"] <= cfg.V_O2_cap + 1e-15))
                    assert np.all((vals["r_prol"] >= 0.0) & (vals["r_prol"] <= 0.70 + 1e-15))
                    assert np.all((vals["r_apop"] >= 0.0) & (vals["r_apop"] <= 0.50 + 1e-15))
                    assert np.all((vals["gamma_01"] >= 0.0) & (vals["gamma_01"] <= cfg.gamma_01_cap + 1e-15))
                    assert np.all((vals["gamma_12"] >= 0.0) & (vals["gamma_12"] <= cfg.gamma_12_cap + 1e-15))
                    assert np.all(np.abs(vals["chi"]) <= cfg.chi_cap + 1e-15)

    def test_biophysical_preset_decoupled_wnt_hypoxia_cues(self) -> None:
        cfg = OrganoidSimConfig()
        model = OrganoidTANCell(cfg=cfg, init_preset="organoid_biophysical").double().eval()

        def _eval_single(w_val: float, c_val: float, rho_val: float, fate_val: int) -> Dict[str, float]:
            u = torch.tensor([[w_val, c_val, rho_val, 0.0]], dtype=torch.float64)
            H = u.unsqueeze(1).repeat(1, cfg.W, 1)
            z = torch.zeros((1, 4), dtype=torch.float64)
            f = torch.tensor([fate_val], dtype=torch.long)
            with torch.no_grad():
                for _ in range(4):
                    z, H, out = model.forward_step(u, z, H, f, dt=cfg.dt)
            return {k: float(out[k].item()) for k in READOUT_KEYS}

        # Hypoxic dense core retains apoptosis even under high uniform Wnt
        core_hypoxic_high_wnt = _eval_single(w_val=1.0, c_val=0.10, rho_val=1.0, fate_val=LGR5_STEM)
        shell_normoxic_high_wnt = _eval_single(w_val=1.0, c_val=0.80, rho_val=0.25, fate_val=LGR5_STEM)
        assert core_hypoxic_high_wnt["r_apop"] > shell_normoxic_high_wnt["r_apop"] + 0.05

        # Normoxic Wnt withdrawal raises differentiation and curbs proliferation without mass normoxic apoptosis
        shell_normoxic_no_wnt = _eval_single(w_val=0.0, c_val=0.80, rho_val=0.25, fate_val=LGR5_STEM)
        assert shell_normoxic_high_wnt["r_prol"] > 2.5 * shell_normoxic_no_wnt["r_prol"]
        assert shell_normoxic_high_wnt["r_prol"] > shell_normoxic_no_wnt["r_prol"] + 0.01
        assert shell_normoxic_no_wnt["gamma_01"] > shell_normoxic_high_wnt["gamma_01"] + 0.05
        assert shell_normoxic_no_wnt["r_apop"] < core_hypoxic_high_wnt["r_apop"]


# ---------------------------------------------------------------------------
# 2. PyTorch-vs-Numba Parity
# ---------------------------------------------------------------------------


class TestPyTorchNumbaParity:
    def test_verify_pytorch_numba_parity_schema_and_pass(self) -> None:
        model = OrganoidTANCell(init_preset="organoid_biophysical").eval()
        report = verify_pytorch_numba_parity(model, n_cells=64, n_steps=10, dt=0.25, seed=0)
        assert isinstance(report, dict)

        required_keys = (
            "passed",
            "n_cells",
            "n_steps",
            "dt",
            "max_abs_diff",
            "fp64_max_diff",
            "fp32_max_diff",
            "fp64_detail",
            "fp32_detail",
        )
        for key in required_keys:
            assert key in report, f"Missing key {key!r} in verify_pytorch_numba_parity report"

        _assert_recursive_finite(report, loc="parity_report")
        assert int(report["n_cells"]) == 64
        assert int(report["n_steps"]) == 10
        assert float(report["dt"]) == pytest.approx(0.25)
        assert report["passed"] is True
        assert float(report["fp64_max_diff"]) < 1e-5
        assert float(report["fp32_max_diff"]) < 1e-5
        assert float(report["max_abs_diff"]) < 1e-5
        assert isinstance(report["fp64_detail"], dict) and len(report["fp64_detail"]) > 0
        assert isinstance(report["fp32_detail"], dict) and len(report["fp32_detail"]) > 0

    def test_independent_10_step_autoregressive_parity_mixed_fates(self) -> None:
        W = 5
        n_cells = 48
        n_steps = 10
        dt = 0.25

        model_f32 = OrganoidTANCell(init_preset="organoid_biophysical", window_size=W).float().eval()
        model_f64 = OrganoidTANCell(init_preset="organoid_biophysical", window_size=W).double().eval()

        w_f32 = extract_organoid_numpy_weights(model_f32, dtype=np.float32)
        w_f64 = extract_organoid_numpy_weights(model_f64, dtype=np.float64)
        assert isinstance(w_f32, OrganoidNumpyWeights)
        assert isinstance(w_f64, OrganoidNumpyWeights)

        rng = np.random.default_rng(123)
        z0 = rng.uniform(-0.4, 0.4, size=(n_cells, 4))
        H0 = rng.uniform(0.0, 1.0, size=(n_cells, W, 4))
        fate_np = np.array([i % NUM_FATES for i in range(n_cells)], dtype=np.int64)
        fate_t = torch.tensor(fate_np, dtype=torch.long)

        u_seq = [
            np.column_stack(
                [
                    rng.uniform(0.0, 1.5, size=n_cells),
                    rng.uniform(0.05, 1.0, size=n_cells),
                    rng.uniform(0.0, 1.5, size=n_cells),
                    rng.uniform(0.0, 2.0, size=n_cells),
                ]
            )
            for _ in range(n_steps)
        ]

        z_t32 = torch.tensor(z0, dtype=torch.float32)
        H_t32 = torch.tensor(H0, dtype=torch.float32)
        z_t64 = torch.tensor(z0, dtype=torch.float64)
        H_t64 = torch.tensor(H0, dtype=torch.float64)

        z_n32 = z0.astype(np.float32).copy()
        H_n32 = H0.astype(np.float32).copy()
        z_n64 = z0.astype(np.float64).copy()
        H_n64 = H0.astype(np.float64).copy()

        max_err_f32 = 0.0
        max_err_f64 = 0.0
        with torch.no_grad():
            for t in range(n_steps):
                u32_np = u_seq[t].astype(np.float32)
                u64_np = u_seq[t].astype(np.float64)

                z_t32, H_t32, out_t32 = model_f32.forward_step(
                    torch.tensor(u32_np, dtype=torch.float32),
                    z_t32,
                    H_t32,
                    fate_t,
                    dt=dt,
                )
                z_n32, H_n32, out_n32 = eval_organoid_micro_nb(
                    u32_np, z_n32, H_n32, fate_np, w_f32, dt
                )

                z_t64, H_t64, out_t64 = model_f64.forward_step(
                    torch.tensor(u64_np, dtype=torch.float64),
                    z_t64,
                    H_t64,
                    fate_t,
                    dt=dt,
                )
                z_n64, H_n64, out_n64 = eval_organoid_micro_nb(
                    u64_np, z_n64, H_n64, fate_np, w_f64, dt
                )

                max_err_f32 = max(
                    max_err_f32,
                    float(np.max(np.abs(z_t32.numpy() - z_n32))),
                    float(np.max(np.abs(H_t32.numpy() - H_n32))),
                )
                max_err_f64 = max(
                    max_err_f64,
                    float(np.max(np.abs(z_t64.numpy() - z_n64))),
                    float(np.max(np.abs(H_t64.numpy() - H_n64))),
                )
                for key in READOUT_KEYS:
                    max_err_f32 = max(
                        max_err_f32,
                        float(np.max(np.abs(out_t32[key].numpy() - out_n32[key]))),
                    )
                    max_err_f64 = max(
                        max_err_f64,
                        float(np.max(np.abs(out_t64[key].numpy() - out_n64[key]))),
                    )

        assert max_err_f32 < 1e-5, f"FP32 10-step mixed-fate parity error={max_err_f32} >= 1e-5"
        assert max_err_f64 < 1e-5, f"FP64 10-step mixed-fate parity error={max_err_f64} >= 1e-5"


# ---------------------------------------------------------------------------
# 3. 3D Patankar-IMEX Positivity, Conservation & Short Regime Checks
# ---------------------------------------------------------------------------


class TestPatankarPositivityAndConservation:
    def test_conservation_residual_clean_and_negative_controls(self) -> None:
        cfg = OrganoidSimConfig(G=12)
        G = cfg.G
        n_cells = 16
        dx = 2.0 * cfg.L / float(G - 1)
        dt_sub = cfg.dt / float(cfg.M_pde)

        c_clean = np.full((G, G, G), cfg.c_ext, dtype=np.float64)
        w_clean = np.full((G, G, G), 0.04, dtype=np.float64)
        zeros_grid = np.zeros((G, G, G), dtype=np.float64)

        V_O2 = np.full(n_cells, 0.002, dtype=np.float64)
        r_prol = np.full(n_cells, 0.25, dtype=np.float64)
        r_apop = np.full(n_cells, 0.05, dtype=np.float64)
        gamma_01 = np.full(n_cells, 0.10, dtype=np.float64)
        gamma_12 = np.full(n_cells, 0.12, dtype=np.float64)
        chi = np.zeros(n_cells, dtype=np.float64)

        base_kw: Dict[str, Any] = dict(
            c_prev=c_clean.copy(),
            c_new=c_clean.copy(),
            w_prev=w_clean.copy(),
            w_new=w_clean.copy(),
            V_O2=V_O2.copy(),
            r_prol=r_prol.copy(),
            r_apop=r_apop.copy(),
            gamma_01=gamma_01.copy(),
            gamma_12=gamma_12.copy(),
            chi=chi.copy(),
            gamma_bath=zeros_grid.copy(),
            kappa_c=zeros_grid.copy(),
            s_c_minus=zeros_grid.copy(),
            kappa_w=zeros_grid.copy(),
            s_w_plus=zeros_grid.copy(),
            c_ext=cfg.c_ext,
            w_ext=0.04,
            D_c=cfg.D_c,
            D_w=cfg.D_w,
            lambda_w=0.0,
            dx=dx,
            L=cfg.L,
            dt_sub=dt_sub,
            delta_w_mit=0.0,
        )

        # 0) Exact zero-flux steady state -> R_cons == 0.0
        res_clean = compute_organoid_conservation_residual(**base_kw)
        expected_keys = (
            "R_cons",
            "mass_violation",
            "positivity_violation",
            "dmp_violation",
            "rate_violation",
            "mitosis_violation",
            "nonfinite_violation",
            "rel_err_c",
            "rel_err_w",
        )
        for key in expected_keys:
            assert key in res_clean, f"Missing key {key!r} in conservation residual"
        assert res_clean["R_cons"] == 0.0

        mid = G // 2

        # 1) Negative concentration injection (oxygen & wnt) -> R_cons > 0.0
        c_neg = c_clean.copy()
        c_neg[mid, mid, mid] = -0.05
        res_c_neg = compute_organoid_conservation_residual(**{**base_kw, "c_new": c_neg})
        assert res_c_neg["positivity_violation"] > 0.0
        assert res_c_neg["R_cons"] > 0.0

        w_neg = w_clean.copy()
        w_neg[mid, mid, mid] = -0.02
        res_w_neg = compute_organoid_conservation_residual(**{**base_kw, "w_new": w_neg})
        assert res_w_neg["positivity_violation"] > 0.0
        assert res_w_neg["R_cons"] > 0.0

        # 2) Positive mass imbalance & DMP violation -> R_cons > 0.0
        c_imb = c_clean.copy()
        c_imb[mid, mid, mid] += 0.25
        res_c_imb = compute_organoid_conservation_residual(**{**base_kw, "c_new": c_imb})
        assert res_c_imb["mass_violation"] > 0.0
        assert res_c_imb["dmp_violation"] > 0.0
        assert res_c_imb["R_cons"] > 0.0

        w_imb = w_clean.copy()
        w_imb[mid, mid, mid] += 0.25
        res_w_imb = compute_organoid_conservation_residual(**{**base_kw, "w_new": w_imb})
        assert res_w_imb["mass_violation"] > 0.0
        assert res_w_imb["R_cons"] > 0.0

        # 3) Physics-locked rate bound violations -> R_cons > 0.0
        for field_name, bad_val in (
            ("V_O2", -1e-4),
            ("r_prol", DEFAULT_R_PROL_CAP + 0.05),
            ("r_apop", DEFAULT_R_APOP_CAP + 0.05),
            ("gamma_01", -0.01),
            ("gamma_12", DEFAULT_GAMMA_12_CAP + 0.05),
            ("chi", -(DEFAULT_CHI_CAP + 0.02)),
        ):
            arr = base_kw[field_name].copy()
            arr[0] = bad_val
            res_rate = compute_organoid_conservation_residual(**{**base_kw, field_name: arr})
            assert res_rate["rate_violation"] > 0.0, f"{field_name}={bad_val} undetected"
            assert res_rate["R_cons"] > 0.0, f"{field_name}={bad_val} yielded R_cons == 0.0"

        # 4) Mitosis mass imbalance -> R_cons > 0.0
        res_mit = compute_organoid_conservation_residual(**{**base_kw, "delta_w_mit": 1e-3})
        assert res_mit["mitosis_violation"] > 0.0
        assert res_mit["R_cons"] > 0.0

        # 5) Non-finite value injection -> R_cons > 0.0
        c_nan = c_clean.copy()
        c_nan[mid, mid, mid] = float("nan")
        res_nan = compute_organoid_conservation_residual(**{**base_kw, "c_new": c_nan})
        assert res_nan["nonfinite_violation"] > 0.0
        assert res_nan["R_cons"] > 0.0

    def test_large_dt_sub_patankar_imex_stress(self) -> None:
        # dt = 6.0 with M_pde = 4 gives dt_sub = 1.5 (24x default substep)
        # combined with amplified sinks/sources to stress positivity and adaptive RB-GS.
        cfg = OrganoidSimConfig(
            G=16,
            dt=6.0,
            M_pde=4,
            K_rb=32,
            K_rb_max=512,
            rb_tol=1e-10,
            gamma_0=80.0,
            V_w_uptake=0.025,
            s_w_niche=0.12,
            M_mech=2,
        )
        assert cfg.dt / float(cfg.M_pde) == pytest.approx(1.5)

        sim = _create_simulator(cfg)
        state = _init_simulator(sim, regime="physiological_budding", seed=0)

        for _ in range(4):
            sim.step()
            state = _get_sim_state(sim)
            assert state.nan_count == 0
            assert np.all(np.isfinite(state.c_grid))
            assert np.all(np.isfinite(state.w_grid))
            assert np.all(state.c_grid >= 0.0), f"Negative c_grid under dt_sub=1.5: {state.c_grid.min()}"
            assert np.all(state.w_grid >= 0.0), f"Negative w_grid under dt_sub=1.5: {state.w_grid.min()}"
            assert float(state.max_R_cons) == 0.0, (
                f"Non-zero max_R_cons={state.max_R_cons} under dt_sub=1.5 stress"
            )

    @pytest.mark.parametrize("regime", VALID_REGIMES)
    def test_short_3d_simulation_all_regimes(self, regime: str) -> None:
        cfg = OrganoidSimConfig(G=24, dt=0.25, M_pde=4, M_mech=2)
        model = OrganoidTANCell(cfg=cfg, init_preset="organoid_biophysical")
        Bz = float(latent_bound_Bz(model))

        sim = _create_simulator(cfg, model=model)
        _init_simulator(sim, regime=regime, seed=0)

        for _ in range(8):
            sim.step()

        state = _get_sim_state(sim)
        assert state.regime == regime
        assert state.nan_count == 0
        assert float(state.max_R_cons) == 0.0
        assert state.n_active > 0
        assert np.all(state.c_grid >= 0.0)
        assert np.all(state.w_grid >= 0.0)
        assert np.all(np.isfinite(state.x[: state.n_active]))
        assert np.all(np.abs(state.x[: state.n_active]) <= cfg.L + 1e-12)

        metrics = compute_organoid_metrics(state)
        _assert_recursive_finite(metrics, loc=f"metrics[{regime}]")
        expected_metric_keys = (
            "budding_index",
            "asphericity",
            "lumen_cavitation_ratio",
            "tip_stem_frac",
            "body_stem_frac",
            "lgr5_stem_frac",
            "ta_frac",
            "differentiated_frac",
            "n_active",
            "total_viable_biomass",
            "organoid_expansion",
            "c_min",
            "c_max",
            "w_min",
            "w_max",
            "z_inf_max",
            "R_cons",
        )
        for key in expected_metric_keys:
            assert key in metrics, f"Missing metric {key!r} for regime={regime}"

        assert float(metrics["R_cons"]) == 0.0
        assert float(metrics["c_min"]) >= 0.0
        assert float(metrics["w_min"]) >= 0.0
        assert float(metrics["z_inf_max"]) <= Bz + 1e-12
        fate_sum = (
            float(metrics["lgr5_stem_frac"])
            + float(metrics["ta_frac"])
            + float(metrics["differentiated_frac"])
        )
        assert fate_sum == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Exp O1 / O2 / O3 Statistical & Deliverable Gates
# ---------------------------------------------------------------------------


class TestDeliverablesAndAcceptanceGates:
    def test_results_json_schema_finiteness_and_all_passed(self) -> None:
        data = _load_results_json()

        for top_key in (
            "all_passed",
            "metadata",
            "model",
            "exp_o1",
            "exp_o2",
            "exp_o3",
            "acceptance_gates",
        ):
            assert top_key in data, f"Missing top-level key {top_key!r} in results_organoid.json"

        assert data["all_passed"] is True
        gates = data["acceptance_gates"]
        assert gates["O1_passed"] is True
        assert gates["O2_passed"] is True
        assert gates["O3_passed"] is True
        assert gates["all_passed"] is True

        meta = data["metadata"]
        assert meta["seeds"] == [0, 1, 2, 3, 4, 5]
        assert int(meta["n_seeds"]) == 6
        assert float(meta["max_R_cons"]) == 0.0
        assert int(meta["nan_count"]) == 0

        model_info = data["model"]
        assert model_info["class_name"] == "OrganoidTANCell"
        assert 650 <= int(model_info["total_params"]) <= 850
        assert int(model_info["fp32_bytes"]) < 3584
        assert model_info["o1_in_W"] is True
        by_w = model_info["param_counts_by_W"]
        assert int(by_w["5"]) == int(by_w["10"]) == int(by_w["20"]) == int(model_info["total_params"])

    def test_exp_o1_independent_statistical_gates(self) -> None:
        data = _load_results_json()
        exp_o1 = data["exp_o1"]

        assert float(exp_o1["max_R_cons"]) == 0.0
        assert int(exp_o1["nan_count"]) == 0
        assert float(exp_o1["min_c"]) >= 0.0
        assert float(exp_o1["min_w"]) >= 0.0

        phys = exp_o1["regimes"]["physiological_budding"]
        cyst = exp_o1["regimes"]["uniform_wnt_cyst"]

        phys_bud = _extract_per_seed_array(phys, "budding_index")
        cyst_bud = _extract_per_seed_array(cyst, "budding_index")
        assert len(phys_bud) == 6 and len(cyst_bud) == 6

        bud_ratio = float(np.mean(phys_bud) / np.mean(cyst_bud))
        assert bud_ratio >= 1.8, f"budding_ratio={bud_ratio:.4f} < 1.8"
        assert float(exp_o1["budding_index_ratio"]) == pytest.approx(bud_ratio, rel=1e-6, abs=1e-9)

        bud_stats = _independent_two_sample_stats(phys_bud, cyst_bud)
        assert bud_stats["welch_p"] < 1e-4, f"budding welch_p={bud_stats['welch_p']} >= 1e-4"
        assert bud_stats["cohens_d"] > 3.5, f"budding cohens_d={bud_stats['cohens_d']} <= 3.5"

        rec_bud_stats = exp_o1["statistics"]["budding_index_phys_vs_cyst"]
        assert float(rec_bud_stats["welch_p"]) == pytest.approx(bud_stats["welch_p"], rel=1e-4, abs=1e-12)
        assert float(rec_bud_stats["cohens_d"]) == pytest.approx(bud_stats["cohens_d"], rel=1e-4, abs=1e-9)

        # Tip-vs-body Lgr5+ stem enrichment inside physiological_budding
        tip_phys = _extract_per_seed_array(phys, "tip_stem_frac")
        body_phys = _extract_per_seed_array(phys, "body_stem_frac")
        assert float(np.mean(tip_phys)) > float(np.mean(body_phys))
        tip_body_stats = _independent_two_sample_stats(tip_phys, body_phys)
        assert tip_body_stats["welch_p"] < 1e-4, (
            f"tip_vs_body welch_p={tip_body_stats['welch_p']} >= 1e-4"
        )
        rec_tb = exp_o1["statistics"]["tip_vs_body_stem_in_phys"]
        assert float(rec_tb["welch_p"]) == pytest.approx(tip_body_stats["welch_p"], rel=1e-4, abs=1e-12)

        # Tip enrichment phys vs cyst
        enrich_phys = tip_phys - body_phys
        enrich_cyst = (
            _extract_per_seed_array(cyst, "tip_stem_frac")
            - _extract_per_seed_array(cyst, "body_stem_frac")
        )
        enrich_stats = _independent_two_sample_stats(enrich_phys, enrich_cyst)
        assert float(np.mean(enrich_phys)) > float(np.mean(enrich_cyst))
        assert enrich_stats["welch_p"] < 1e-4
        rec_enrich = exp_o1["statistics"]["tip_enrichment_phys_vs_cyst"]
        assert float(rec_enrich["welch_p"]) == pytest.approx(enrich_stats["welch_p"], rel=1e-4, abs=1e-12)

        # Central lumen cavitation in both hollow cyst & budding organoid
        cav_phys = _extract_per_seed_array(phys, "lumen_cavitation_ratio")
        cav_cyst = _extract_per_seed_array(cyst, "lumen_cavitation_ratio")
        assert float(np.mean(cav_phys)) > 0.50
        assert float(np.mean(cav_cyst)) > 0.50

        for r_obj in (phys, cyst):
            for row in r_obj["per_seed"]:
                assert float(row["R_cons_max"]) == 0.0
                assert int(row["nan_count"]) == 0

    def test_exp_o2_independent_statistical_gates(self) -> None:
        data = _load_results_json()
        exp_o2 = data["exp_o2"]

        assert float(exp_o2["max_R_cons"]) == 0.0
        assert int(exp_o2["nan_count"]) == 0

        phys = exp_o2["regimes"]["physiological_budding"]
        withdr = exp_o2["regimes"]["wnt_withdrawal_collapse"]

        # 1) Lgr5+ stem pool collapse
        stem_phys = _extract_per_seed_array(phys, "lgr5_stem_frac")
        stem_withdr = _extract_per_seed_array(withdr, "lgr5_stem_frac")
        assert float(np.mean(stem_withdr)) < float(np.mean(stem_phys))
        stem_stats = _independent_two_sample_stats(stem_withdr, stem_phys)
        assert stem_stats["welch_p"] < 1e-4
        assert stem_stats["abs_cohens_d"] > 3.5
        rec_stem = exp_o2["statistics"]["lgr5_stem_frac_withdrawal_vs_phys"]
        assert float(rec_stem["welch_p"]) == pytest.approx(stem_stats["welch_p"], rel=1e-4, abs=1e-12)

        # 2) Terminal differentiation shift
        diff_phys = _extract_per_seed_array(phys, "differentiated_frac")
        diff_withdr = _extract_per_seed_array(withdr, "differentiated_frac")
        assert float(np.mean(diff_withdr)) > float(np.mean(diff_phys))
        diff_stats = _independent_two_sample_stats(diff_withdr, diff_phys)
        assert diff_stats["welch_p"] < 1e-4
        assert diff_stats["cohens_d"] > 3.5
        rec_diff = exp_o2["statistics"]["differentiated_frac_withdrawal_vs_phys"]
        assert float(rec_diff["welch_p"]) == pytest.approx(diff_stats["welch_p"], rel=1e-4, abs=1e-12)

        # 3) Growth arrest (organoid_expansion & n_active)
        exp_phys = _extract_per_seed_array(phys, "organoid_expansion")
        exp_withdr = _extract_per_seed_array(withdr, "organoid_expansion")
        assert float(np.mean(exp_withdr)) < float(np.mean(exp_phys))
        exp_stats = _independent_two_sample_stats(exp_withdr, exp_phys)
        assert exp_stats["welch_p"] < 1e-4
        assert exp_stats["abs_cohens_d"] > 3.5
        rec_exp = exp_o2["statistics"]["expansion_withdrawal_vs_phys"]
        assert float(rec_exp["welch_p"]) == pytest.approx(exp_stats["welch_p"], rel=1e-4, abs=1e-12)

        n_phys = _extract_per_seed_array(phys, "n_active")
        n_withdr = _extract_per_seed_array(withdr, "n_active")
        assert float(np.mean(n_withdr)) < float(np.mean(n_phys))
        n_stats = _independent_two_sample_stats(n_withdr, n_phys)
        assert n_stats["welch_p"] < 1e-4

        tc = exp_o2["timecourse_aggregated"]
        assert isinstance(tc, dict) and len(tc) > 0

        for r_obj in (phys, withdr):
            for row in r_obj["per_seed"]:
                assert float(row["R_cons_max"]) == 0.0
                assert int(row["nan_count"]) == 0

    def test_exp_o3_gates_in_json(self) -> None:
        data = _load_results_json()
        exp_o3 = data["exp_o3"]

        assert exp_o3["param_budget_ok"] is True
        assert exp_o3["o1_in_W_ok"] is True
        parity = exp_o3["parity"]
        assert parity["passed"] is True
        assert float(parity["fp64_max_diff"]) < 1e-5
        assert float(parity["fp32_max_diff"]) < 1e-5
        assert float(parity["max_abs_diff"]) < 1e-5
        assert exp_o3["vtk_path"] == "research_organoid_morphogenesis/organoid_budding_3d.vtk"
        assert int(exp_o3["vtk_point_count"]) > 0
        assert exp_o3["vtk_scalars"] == ["cell_fate", "wnt", "oxygen", "radius"]
        assert float(exp_o3["max_z_inf"]) <= float(data["model"]["B_z"]) + 1e-12

    def test_figure_png_valid_resolution_and_dpi(self) -> None:
        fig_path = ORG_DIR / "fig_organoid_morphogenesis.png"
        assert fig_path.is_file() and fig_path.stat().st_size > 10_000, (
            "Missing or unexpectedly small fig_organoid_morphogenesis.png"
        )
        with fig_path.open("rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header"

        with Image.open(fig_path) as im:
            im.verify()
        with Image.open(fig_path) as im:
            width, height = im.size
            assert width >= 1000 and height >= 800, (
                f"Figure resolution {width}x{height} below minimum 1000x800"
            )
            dpi = im.info.get("dpi")
            assert dpi is not None and len(dpi) == 2, f"Missing PNG DPI metadata: {im.info}"
            assert float(dpi[0]) >= 199.9 and float(dpi[1]) >= 199.9, (
                f"Figure DPI {dpi} < 200"
            )

    def test_vtk_legacy_ascii_3d_polydata_valid(self) -> None:
        data = _load_results_json()
        expected_n = int(data["exp_o3"]["vtk_point_count"])

        vtk_path = ORG_DIR / "organoid_budding_3d.vtk"
        assert vtk_path.is_file() and vtk_path.stat().st_size > 200
        lines = [ln.strip() for ln in vtk_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 10
        assert lines[0].startswith("# vtk DataFile Version 3.0"), f"Bad VTK header: {lines[0]!r}"
        assert "ASCII" in lines[:4]
        assert "DATASET POLYDATA" in lines[:6]

        points_idx = next(i for i, ln in enumerate(lines) if ln.startswith("POINTS "))
        pts_parts = lines[points_idx].split()
        assert len(pts_parts) == 3 and pts_parts[2].lower() in ("float", "double")
        n_pts = int(pts_parts[1])
        assert n_pts > 0 and n_pts == expected_n

        # Parse N_pts * 3 coordinates before VERTICES
        verts_idx = next(i for i, ln in enumerate(lines) if ln.startswith("VERTICES "))
        coord_tokens: List[float] = []
        for ln in lines[points_idx + 1 : verts_idx]:
            coord_tokens.extend(float(tok) for tok in ln.split())
        assert len(coord_tokens) == 3 * n_pts
        assert all(math.isfinite(v) for v in coord_tokens)

        verts_parts = lines[verts_idx].split()
        assert len(verts_parts) == 3
        assert int(verts_parts[1]) == n_pts
        assert int(verts_parts[2]) == 2 * n_pts

        pdata_idx = next(i for i, ln in enumerate(lines) if ln.startswith("POINT_DATA "))
        assert int(lines[pdata_idx].split()[1]) == n_pts

        # Parse each SCALARS block
        scalar_blocks: Dict[str, List[float]] = {}
        i = pdata_idx + 1
        while i < len(lines):
            if lines[i].startswith("SCALARS "):
                parts = lines[i].split()
                sname = parts[1]
                assert i + 1 < len(lines) and lines[i + 1].startswith("LOOKUP_TABLE")
                vals: List[float] = []
                j = i + 2
                while j < len(lines) and not lines[j].startswith("SCALARS "):
                    vals.extend(float(tok) for tok in lines[j].split())
                    j += 1
                scalar_blocks[sname] = vals
                i = j
            else:
                i += 1

        for req_scalar in ("cell_fate", "wnt", "oxygen", "radius"):
            assert req_scalar in scalar_blocks, f"Missing VTK SCALARS {req_scalar!r}"
            vals = scalar_blocks[req_scalar]
            assert len(vals) == n_pts, f"Scalar {req_scalar!r} count {len(vals)} != {n_pts}"
            assert all(math.isfinite(v) for v in vals), f"Non-finite values in VTK {req_scalar!r}"

        assert set(int(round(v)) for v in scalar_blocks["cell_fate"]).issubset({0, 1, 2})
        assert min(scalar_blocks["wnt"]) >= 0.0
        assert min(scalar_blocks["oxygen"]) >= 0.0
        assert min(scalar_blocks["radius"]) >= 0.0

    def test_markdown_reports_exist_and_cite_json_metrics(self) -> None:
        data = _load_results_json()
        report_path = ORG_DIR / "ORGANOID_REPORT.md"
        readme_path = ORG_DIR / "README.md"
        assert report_path.is_file() and report_path.stat().st_size > 400
        assert readme_path.is_file() and readme_path.stat().st_size > 200

        report_txt = report_path.read_text(encoding="utf-8")
        readme_txt = readme_path.read_text(encoding="utf-8")

        # Required regime & model citations in report
        total_params = int(data["model"]["total_params"])
        assert str(total_params) in report_txt
        for token in (
            "physiological_budding",
            "uniform_wnt_cyst",
            "wnt_withdrawal_collapse",
            "organoid_budding_3d.vtk",
        ):
            assert token in report_txt, f"ORGANOID_REPORT.md missing {token!r}"

        # Key quantitative metrics from results_organoid.json must appear formatted in report
        bud_ratio = float(data["exp_o1"]["budding_index_ratio"])
        cav_phys = _extract_summary_mean(
            data["exp_o1"]["regimes"]["physiological_budding"],
            "lumen_cavitation_ratio",
        )
        stem_withdr = _extract_summary_mean(
            data["exp_o2"]["regimes"]["wnt_withdrawal_collapse"],
            "lgr5_stem_frac",
        )
        diff_withdr = _extract_summary_mean(
            data["exp_o2"]["regimes"]["wnt_withdrawal_collapse"],
            "differentiated_frac",
        )
        for val_name, val in (
            ("budding_index_ratio", bud_ratio),
            ("lumen_cavitation_ratio_phys", cav_phys),
            ("lgr5_stem_frac_withdrawal", stem_withdr),
            ("differentiated_frac_withdrawal", diff_withdr),
        ):
            candidates = {f"{val:.1f}", f"{val:.2f}", f"{val:.3f}", f"{val:.4f}"}
            assert any(c in report_txt for c in candidates), (
                f"ORGANOID_REPORT.md does not cite {val_name}={val:.4f} (checked {sorted(candidates)})"
            )

        # README must document usage, reproducibility, and deliverable names
        for token in (
            "run_organoid_experiments.py",
            "test_organoid.py",
            "results_organoid.json",
            "fig_organoid_morphogenesis.png",
            "organoid_budding_3d.vtk",
            "ORGANOID_REPORT.md",
        ):
            assert token in readme_txt, f"README.md missing reference to {token!r}"


# ---------------------------------------------------------------------------
# 5. Path Sanitization & Workspace Hygiene
# ---------------------------------------------------------------------------


class TestPathSanitizationAndHygiene:
    def test_zero_forbidden_paths_and_usernames_in_all_files(self) -> None:
        expected_files = (
            "__init__.py",
            "organoid_tan_model.py",
            "run_organoid_experiments.py",
            "test_organoid.py",
            "results_organoid.json",
            "organoid_budding_3d.vtk",
            "ORGANOID_REPORT.md",
            "README.md",
        )
        for fname in expected_files:
            assert (ORG_DIR / fname).is_file(), f"Missing deliverable/source file: {fname}"

        text_suffixes = {".py", ".json", ".md", ".vtk", ".txt", ".csv"}
        for p in sorted(ORG_DIR.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in text_suffixes:
                content = p.read_text(encoding="utf-8")
                _assert_no_forbidden_paths_or_usernames(content, p.name)
            elif p.suffix.lower() == ".png":
                import struct
                import zlib

                raw_bytes = p.read_bytes()
                assert raw_bytes[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {p.name}"
                pos = 8
                meta_parts = []
                while pos + 8 <= len(raw_bytes):
                    chunk_len = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
                    chunk_type = raw_bytes[pos + 4 : pos + 8]
                    chunk_data = raw_bytes[pos + 8 : pos + 8 + chunk_len]
                    pos += 12 + chunk_len
                    if chunk_type in (b"tEXt", b"iTXt"):
                        meta_parts.append(chunk_data.decode("utf-8", errors="ignore"))
                    elif chunk_type == b"zTXt":
                        sep = chunk_data.find(b"\x00")
                        if sep != -1 and sep + 2 <= len(chunk_data):
                            meta_parts.append(chunk_data[:sep].decode("latin-1", errors="ignore"))
                            try:
                                meta_parts.append(
                                    zlib.decompress(chunk_data[sep + 2 :]).decode("utf-8", errors="ignore")
                                )
                            except zlib.error:
                                pass
                _assert_no_forbidden_paths_or_usernames("\n".join(meta_parts), p.name)

    def test_zero_pycache_inside_workspace(self) -> None:
        pycache_dirs = [p for p in ORG_DIR.rglob("__pycache__") if p.is_dir()]
        pyc_files = [p for p in ORG_DIR.rglob("*.pyc") if p.is_file()]
        assert not pycache_dirs, f"Found forbidden __pycache__ directories: {pycache_dirs}"
        assert not pyc_files, f"Found forbidden .pyc files: {pyc_files}"
