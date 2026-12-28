"""Comprehensive black-box acceptance, conservation-tamper, parity, and gate
verification test suite for ``research_evolutionary_resistance/``.

Covers SPEC §6 requirements:
1. ClonalEvolutionTANCell parameter budget (600 <= P <= 850), FP32 < 3.5 KB,
   O(1)-in-W invariance across W in {3, 5, 10}, branchless FiLM conditioning over
   clone_type in {0, 1}, and exp_euler ||z||_inf <= B_z invariance under large dt.
2. Physics-locked readout bounds under extreme adversarial inputs, plus explicit
   metabolic fitness_cost effect on R vs S and zero-cost drug-free alignment.
3. PyTorch vs Numba 10-step autoregressive rollout parity (max_abs_diff < 1e-5)
   across both S and R clones.
4. SpatialEvolutionSimulator positivity (c >= 0, p >= 0), discrete FVM
   rel_mass_error < 1e-10, R_cons == 0.0 across all 4 clinical controllers,
   plus anti-hardcoding tamper-detection tests on
   compute_evolution_conservation_residual.
5. End-to-end validation of results_evolution.json, fig_evolutionary_resistance.png,
   EVOLUTION_RESISTANCE_REPORT.md, README.md, and zero leaked personal paths.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")

import numpy as np
import pytest
import torch

EVOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVOL_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import research_evolutionary_resistance.evolution_tan_model as etm  # noqa: E402
from research_evolutionary_resistance.evolution_tan_model import (  # noqa: E402
    ClonalEvolutionTANCell,
    EvolutionNumpyWeights,
    EvolutionSimConfig,
    EvolutionTissueState,
    SpatialEvolutionSimulator,
    UnconstrainedEvolutionBaseline,
    compute_evolution_conservation_residual,
    count_parameters,
    extract_evolution_numpy_weights,
    forward_step_numpy,
    latent_bound_Bz,
    parameter_breakdown,
    verify_pytorch_numba_parity,
)


READOUT_KEYS: Tuple[str, ...] = ("V_O2", "r_prol", "r_death", "chi")
CONTROLLERS: Tuple[str, ...] = (
    "untreated",
    "mtd_continuous",
    "metronomic_fixed",
    "adaptive_therapy",
)

# Construct forbidden personal/Windows path patterns without embedding literal
# personal-path strings in this test file itself.
_WIN_USERS_BS = "[A-Za-z]:" + r"\\" + "Users" + r"\\"
_WIN_USERS_FS = "[A-Za-z]:/Users/"
_FILE_URI = "file:" + "///"
_UNC_USERS = r"\\\\" + "Users" + r"\\"
_ABS_DRIVE_BS = "[A-Za-z]:" + r"\\"
FORBIDDEN_PATH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(_WIN_USERS_BS, re.IGNORECASE),
    re.compile(_WIN_USERS_FS, re.IGNORECASE),
    re.compile(_FILE_URI, re.IGNORECASE),
    re.compile(_UNC_USERS, re.IGNORECASE),
    re.compile(_ABS_DRIVE_BS),
)


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------


def _make_tan_inputs(
    n: int,
    W: int,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    u_np = np.column_stack(
        [
            rng.uniform(0.05, 1.0, size=n),  # c (O2)
            rng.uniform(0.0, 1.2, size=n),   # p (drug)
            rng.uniform(0.0, 2.0, size=n),   # rho_loc
            rng.uniform(0.0, 1.0, size=n),   # ||grad_c||
        ]
    )
    H_np = rng.uniform(0.0, 1.2, size=(n, W, 4))
    z_np = rng.uniform(-1.0, 1.0, size=(n, 4))
    clone_np = (np.arange(n) % 2).astype(np.int64)
    return (
        torch.tensor(u_np, dtype=dtype),
        torch.tensor(z_np, dtype=dtype),
        torch.tensor(H_np, dtype=dtype),
        torch.tensor(clone_np, dtype=torch.long),
    )


def _assert_no_nan_inf_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf_recursive(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_nan_inf_recursive(v, f"{path}[{idx}]")
        return


def _assert_no_leaked_paths(text: str, source_name: str) -> None:
    for pat in FORBIDDEN_PATH_PATTERNS:
        m = pat.search(text)
        assert m is None, (
            f"Leaked path matching {pat.pattern!r} found in {source_name}: {m.group(0)!r}"
        )


def _find_values_by_key(obj: Any, target_key: str) -> List[Any]:
    hits: List[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == target_key:
                hits.append(v)
            hits.extend(_find_values_by_key(v, target_key))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            hits.extend(_find_values_by_key(item, target_key))
    return hits


def _extract_r_cons_value(ret: Any) -> float:
    if isinstance(ret, (int, float, np.floating, np.integer)):
        return float(ret)
    if isinstance(ret, dict):
        for key in ("R_cons", "r_cons", "total_residual", "residual"):
            if key in ret:
                return float(ret[key])
    if isinstance(ret, (tuple, list)) and len(ret) > 0:
        return _extract_r_cons_value(ret[0])
    raise AssertionError(f"Unsupported return type from conservation residual: {type(ret)!r} ({ret!r})")


def _build_conservation_kwargs(
    sig: inspect.Signature,
    cfg: EvolutionSimConfig,
    c_prev: np.ndarray,
    c_new: np.ndarray,
    p_prev: np.ndarray,
    p_new: np.ndarray,
    V_O2: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    chi: np.ndarray,
    delta_w_mit: float,
    c_ext: float,
    p_ext: float,
) -> Dict[str, Any]:
    G = cfg.G
    zeros_grid = np.zeros((G, G), dtype=np.float64)
    dx = float(cfg.dx)
    dt_sub = cfg.dt / float(cfg.M_pde)
    n_cells = int(V_O2.shape[0])
    ones_w = np.full(n_cells, 0.65, dtype=np.float64)
    zeros_d = np.zeros(n_cells, dtype=np.float64)

    alias_map: Dict[str, Any] = {
        "cfg": cfg,
        "config": cfg,
        "c_prev": c_prev,
        "c_old": c_prev,
        "c0": c_prev,
        "c_grid_prev": c_prev,
        "c_new": c_new,
        "c_curr": c_new,
        "c_next": c_new,
        "c_grid": c_new,
        "c1": c_new,
        "p_prev": p_prev,
        "p_old": p_prev,
        "p0": p_prev,
        "p_grid_prev": p_prev,
        "p_new": p_new,
        "p_curr": p_new,
        "p_next": p_new,
        "p_grid": p_new,
        "p1": p_new,
        "c_ext": float(c_ext),
        "p_ext": float(p_ext),
        "gamma_bath": zeros_grid.copy(),
        "gamma_grid": zeros_grid.copy(),
        "kappa_c": zeros_grid.copy(),
        "kappa_p": zeros_grid.copy(),
        "s_c_minus": zeros_grid.copy(),
        "s_p_minus": zeros_grid.copy(),
        "src_c": zeros_grid.copy(),
        "src_p": zeros_grid.copy(),
        "D_c": float(cfg.D_c),
        "D_p": float(cfg.D_p),
        "lambda_p": float(cfg.lambda_p),
        "dt": float(dt_sub),
        "dt_sub": float(dt_sub),
        "dx": float(dx),
        "V_O2": V_O2,
        "v_o2": V_O2,
        "r_prol": r_prol,
        "r_death": r_death,
        "chi": chi,
        "V_O2_cap": float(cfg.V_O2_cap),
        "r_prol_cap": float(cfg.r_prol_cap),
        "r_death_cap": float(cfg.r_death_cap),
        "chi_cap": float(cfg.chi_cap),
        "delta_w_mit": float(delta_w_mit),
        "dw_mit": float(delta_w_mit),
        "mitosis_mass_diff": float(delta_w_mit),
        "w": ones_w,
        "d": zeros_d,
    }

    kwargs: Dict[str, Any] = {}
    missing: List[str] = []
    for name, param in sig.parameters.items():
        if name in alias_map:
            kwargs[name] = alias_map[name]
        elif param.default is inspect.Parameter.empty:
            missing.append(name)

    if missing:
        raise AssertionError(
            f"Cannot map required parameter(s) {missing} for "
            f"compute_evolution_conservation_residual{sig}"
        )
    return kwargs


# ---------------------------------------------------------------------------
# 1. Architecture, Budget, Branchless FiLM, exp_euler & Physics Locks
# ---------------------------------------------------------------------------


class TestClonalEvolutionArchitectureAndLocks:
    def test_config_validation_rejects_invalid_values(self) -> None:
        cfg = EvolutionSimConfig()
        assert cfg.G == 48
        assert cfg.window_size == 5
        assert 0.0 <= cfg.fitness_cost < 1.0

        with pytest.raises(ValueError):
            EvolutionSimConfig(G=4)
        with pytest.raises(ValueError):
            EvolutionSimConfig(M_pde=0)
        with pytest.raises(ValueError):
            EvolutionSimConfig(M_mech=0)
        with pytest.raises(ValueError):
            EvolutionSimConfig(K_rb=0)
        with pytest.raises(ValueError):
            EvolutionSimConfig(fitness_cost=-0.05)
        with pytest.raises(ValueError):
            EvolutionSimConfig(fitness_cost=1.0)
        with pytest.raises(ValueError):
            EvolutionSimConfig(window_size=0)

    def test_parameter_budget_and_fp32_footprint(self) -> None:
        model = ClonalEvolutionTANCell()
        p_total = count_parameters(model)
        assert 600 <= p_total <= 850, f"Expected 600 <= P <= 850, got {p_total}"

        fp32_bytes = sum(p.numel() * 4 for p in model.parameters() if p.requires_grad)
        assert fp32_bytes < 3584, f"FP32 footprint {fp32_bytes} B >= 3.5 KB (3584 B)"

        bd = parameter_breakdown(model)
        assert isinstance(bd, dict)
        assert int(bd["total_params"]) == p_total
        assert int(bd["fp32_bytes"]) == fp32_bytes
        assert int(bd["fp32_bytes"]) < 3584

    @pytest.mark.parametrize("W", [3, 5, 10])
    def test_o1_in_window_size_invariance(self, W: int) -> None:
        cfg = EvolutionSimConfig(W=W, window_size=W)
        model = ClonalEvolutionTANCell(cfg=cfg, window_size=W)
        p_w = count_parameters(model)
        assert 600 <= p_w <= 850
        assert p_w == count_parameters(ClonalEvolutionTANCell())

        u, z, H, clone_type = _make_tan_inputs(n=13, W=W, seed=20 + W, dtype=torch.float32)
        with torch.no_grad():
            z_next, H_next, out = model.forward_step(u, z, H, clone_type, dt=0.25)

        assert z_next.shape == (13, 4)
        assert H_next.shape == (13, W, 4)
        for key in READOUT_KEYS:
            assert key in out and out[key].shape == (13,)

    def test_branchless_film_ast_and_vectorized_equivalence(self) -> None:
        # 1) Static AST check: forward_step must not branch on clone_type with if/else
        src = textwrap.dedent(inspect.getsource(ClonalEvolutionTANCell.forward_step))
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
                assert "clone_type" not in test_src and "clone" not in test_src, (
                    f"Detected conditional branching on clone_type in forward_step: {test_src}"
                )

        # 2) Behavioral vectorization check: mixed batch matches homogeneous clone batches
        model = ClonalEvolutionTANCell(init_preset="evolution_biophysical").eval()
        u, z, H, _ = _make_tan_inputs(n=16, W=5, seed=77, dtype=torch.float32)
        clone_mixed = torch.tensor([i % 2 for i in range(16)], dtype=torch.long)
        clone_all_s = torch.zeros(16, dtype=torch.long)
        clone_all_r = torch.ones(16, dtype=torch.long)

        with torch.no_grad():
            zm, Hm, om = model.forward_step(u, z, H, clone_mixed, dt=0.25, fitness_cost=0.35)
            zs, Hs, os_ = model.forward_step(u, z, H, clone_all_s, dt=0.25, fitness_cost=0.35)
            zr, Hr, or_ = model.forward_step(u, z, H, clone_all_r, dt=0.25, fitness_cost=0.35)

        idx_s = clone_mixed == 0
        idx_r = clone_mixed == 1
        assert torch.allclose(zm[idx_s], zs[idx_s], atol=1e-6)
        assert torch.allclose(zm[idx_r], zr[idx_r], atol=1e-6)
        assert torch.allclose(Hm[idx_s], Hs[idx_s], atol=1e-6)
        assert torch.allclose(Hm[idx_r], Hr[idx_r], atol=1e-6)
        for key in READOUT_KEYS:
            assert torch.allclose(om[key][idx_s], os_[key][idx_s], atol=1e-6)
            assert torch.allclose(om[key][idx_r], or_[key][idx_r], atol=1e-6)

        # 3) Under drug exposure, S and R FiLM outputs must meaningfully diverge
        u_drug = torch.tensor([[0.9, 1.0, 0.3, 0.1]] * 8, dtype=torch.float32)
        z_drug = torch.tensor([[0.0, 0.8, 0.1, 0.0]] * 8, dtype=torch.float32)
        H_drug = u_drug.unsqueeze(1).repeat(1, 5, 1)
        with torch.no_grad():
            _, _, out_s = model.forward_step(u_drug, z_drug, H_drug, torch.zeros(8, dtype=torch.long), dt=0.25)
            _, _, out_r = model.forward_step(u_drug, z_drug, H_drug, torch.ones(8, dtype=torch.long), dt=0.25)
        assert float(torch.mean(out_s["r_death"]).item()) > float(torch.mean(out_r["r_death"]).item()) + 0.05

    @pytest.mark.parametrize("dt", [0.25, 1.0, 10.0, 50.0, 250.0])
    def test_exp_euler_latent_bound_bz_invariance(self, dt: float) -> None:
        model = ClonalEvolutionTANCell(
            latent_integrator="exp_euler",
            init_preset="evolution_biophysical",
        ).double().eval()
        Bz = float(latent_bound_Bz(model))
        assert math.isfinite(Bz) and Bz > 0.0

        rng = np.random.default_rng(515)
        n = 64
        z_np = rng.uniform(-Bz, Bz, size=(n, 4))
        z_np[0, :] = Bz
        z_np[1, :] = -Bz
        z_np[2, :] = 0.0
        z = torch.tensor(z_np, dtype=torch.float64)
        H = torch.tensor(rng.uniform(-50.0, 50.0, size=(n, 5, 4)), dtype=torch.float64)
        clone_type = torch.tensor([i % 2 for i in range(n)], dtype=torch.long)

        with torch.no_grad():
            for step_i in range(6):
                u = torch.tensor(rng.uniform(-500.0, 500.0, size=(n, 4)), dtype=torch.float64)
                z, H, _ = model.forward_step(u, z, H, clone_type, dt=dt)
                z_inf = float(torch.max(torch.abs(z)).item())
                assert z_inf <= Bz + 1e-12, (
                    f"exp_euler B_z bound breached at step={step_i}, dt={dt}: "
                    f"||z||_inf={z_inf} > B_z={Bz}"
                )

    def test_physics_locked_readout_bounds_under_extreme_adversarial_inputs(self) -> None:
        cfg = EvolutionSimConfig()
        model = ClonalEvolutionTANCell(cfg=cfg, init_preset="evolution_biophysical").double().eval()
        n = 64
        rng = np.random.default_rng(909)
        u_np = rng.uniform(-1e4, 1e4, size=(n, 4))
        u_np[0, :] = 0.0
        u_np[1, :] = 1e6
        u_np[2, :] = -1e6
        z_np = rng.uniform(-500.0, 500.0, size=(n, 4))
        H_np = rng.uniform(-1e4, 1e4, size=(n, 5, 4))
        clone_np = np.array([i % 2 for i in range(n)], dtype=np.int64)

        u = torch.tensor(u_np, dtype=torch.float64)
        z = torch.tensor(z_np, dtype=torch.float64)
        H = torch.tensor(H_np, dtype=torch.float64)
        clone_type = torch.tensor(clone_np, dtype=torch.long)

        with torch.no_grad():
            z_next, H_next, out = model.forward_step(u, z, H, clone_type, dt=0.25)

        assert torch.all(torch.isfinite(z_next))
        assert torch.all(torch.isfinite(H_next))
        for key in READOUT_KEYS:
            assert torch.all(torch.isfinite(out[key])), f"Non-finite readout {key}"

        assert torch.all((out["V_O2"] >= 0.0) & (out["V_O2"] <= cfg.V_O2_cap + 1e-15))
        assert torch.all((out["r_prol"] >= 0.0) & (out["r_prol"] <= cfg.r_prol_cap + 1e-15))
        assert torch.all((out["r_death"] >= 0.0) & (out["r_death"] <= cfg.r_death_cap + 1e-15))
        assert torch.all(torch.abs(out["chi"]) <= cfg.chi_cap + 1e-15)

    def test_explicit_fitness_cost_and_zero_cost_drug_free_alignment(self) -> None:
        cfg = EvolutionSimConfig(fitness_cost=0.35)
        model = ClonalEvolutionTANCell(cfg=cfg, init_preset="evolution_biophysical").double().eval()

        # Drug-free normoxic & moderately crowded niche states (p = 0)
        n = 16
        rng = np.random.default_rng(314)
        u_np = np.column_stack(
            [
                rng.uniform(0.3, 1.0, size=n),   # c
                np.zeros(n),                     # p == 0
                rng.uniform(0.1, 1.5, size=n),   # rho_loc
                rng.uniform(0.0, 0.5, size=n),   # ||grad_c||
            ]
        )
        H_np = np.repeat(u_np[:, None, :], 5, axis=1)
        z_np = np.zeros((n, 4), dtype=np.float64)

        u = torch.tensor(u_np, dtype=torch.float64)
        H = torch.tensor(H_np, dtype=torch.float64)
        z = torch.tensor(z_np, dtype=torch.float64)
        c_s = torch.zeros(n, dtype=torch.long)
        c_r = torch.ones(n, dtype=torch.long)

        with torch.no_grad():
            # At fitness_cost = 0.0 and p = 0.0, S and R align closely
            _, _, out_s0 = model.forward_step(u, z, H, c_s, dt=0.25, fitness_cost=0.0)
            _, _, out_r0 = model.forward_step(u, z, H, c_r, dt=0.25, fitness_cost=0.0)
            for key in READOUT_KEYS:
                diff = float(torch.max(torch.abs(out_s0[key] - out_r0[key])).item())
                assert diff < 1e-6, f"Zero-cost p=0 misalignment on {key}: {diff}"

            # At fitness_cost = 0.35 and p = 0.0, R has lower proliferation & >= O2 demand
            _, _, out_s1 = model.forward_step(u, z, H, c_s, dt=0.25, fitness_cost=0.35)
            _, _, out_r1 = model.forward_step(u, z, H, c_r, dt=0.25, fitness_cost=0.35)
            assert torch.all(out_s1["r_prol"] > 1e-3)
            assert torch.allclose(out_r1["r_prol"], (1.0 - 0.35) * out_s1["r_prol"], atol=1e-12)
            assert torch.all(out_r1["r_prol"] < out_s1["r_prol"])
            assert torch.all(out_r1["V_O2"] >= out_s1["V_O2"] - 1e-15)
            assert torch.any(out_r1["V_O2"] > out_s1["V_O2"])

    def test_unconstrained_baseline_parameter_count_and_interface(self) -> None:
        mlp = UnconstrainedEvolutionBaseline(window_size=5, seed=0)
        p_mlp = count_parameters(mlp)
        assert p_mlp >= 50000, f"Expected ~68k unconstrained baseline, got {p_mlp}"

        u, z, H, clone_type = _make_tan_inputs(n=10, W=5, seed=11, dtype=torch.float32)
        with torch.no_grad():
            z_next, H_next, out = mlp.forward_step(u, z, H, clone_type, dt=0.25)
        assert z_next.shape == (10, 4)
        assert H_next.shape == (10, 5, 4)
        for key in READOUT_KEYS:
            assert key in out and out[key].shape == (10,)

        # Confirm extract_evolution_numpy_weights supports UnconstrainedEvolutionBaseline
        w_mlp = extract_evolution_numpy_weights(mlp, dtype=np.float64)
        assert isinstance(w_mlp, EvolutionNumpyWeights)


# ---------------------------------------------------------------------------
# 2. PyTorch vs NumPy / Numba 10-Step Autoregressive Rollout Parity
# ---------------------------------------------------------------------------


class TestPyTorchNumbaParity:
    def test_builtin_verify_pytorch_numba_parity_10_steps(self) -> None:
        model = ClonalEvolutionTANCell(init_preset="evolution_biophysical").eval()
        report = verify_pytorch_numba_parity(model, n_cells=64, n_steps=10, dt=0.25, seed=0)
        assert isinstance(report, dict)
        if "passed" in report:
            assert report["passed"] is True, f"Parity check failed: {report}"
        max_diffs = _find_values_by_key(report, "max_abs_diff")
        assert len(max_diffs) >= 1, f"Expected max_abs_diff in parity report: {report}"
        for d in max_diffs:
            assert float(d) < 1e-5, f"Parity max_abs_diff={d} >= 1e-5"

    @pytest.mark.parametrize("clone_idx", [0, 1])
    def test_independent_10_step_autoregressive_rollout_parity(self, clone_idx: int) -> None:
        W = 5
        n_cells = 32
        n_steps = 10
        dt = 0.25

        model_f32 = ClonalEvolutionTANCell(init_preset="evolution_biophysical", window_size=W).eval()
        model_f64 = ClonalEvolutionTANCell(init_preset="evolution_biophysical", window_size=W).double().eval()

        w_from_f32 = extract_evolution_numpy_weights(model_f32, dtype=np.float64)
        w_from_f64 = extract_evolution_numpy_weights(model_f64, dtype=np.float64)

        rng = np.random.default_rng(100 + clone_idx)
        z0_np = rng.uniform(-0.8, 0.8, size=(n_cells, 4))
        H0_np = rng.uniform(0.0, 1.0, size=(n_cells, W, 4))
        clone_np = np.full(n_cells, clone_idx, dtype=np.int64)

        u_seq = [
            np.column_stack(
                [
                    rng.uniform(0.1, 1.0, size=n_cells),
                    rng.uniform(0.0, 1.1, size=n_cells),
                    rng.uniform(0.0, 1.8, size=n_cells),
                    rng.uniform(0.0, 0.6, size=n_cells),
                ]
            )
            for _ in range(n_steps)
        ]

        # PyTorch FP32 & FP64 autoregressive rollouts
        z_t32 = torch.tensor(z0_np, dtype=torch.float32)
        H_t32 = torch.tensor(H0_np, dtype=torch.float32)
        z_t64 = torch.tensor(z0_np, dtype=torch.float64)
        H_t64 = torch.tensor(H0_np, dtype=torch.float64)
        clone_t = torch.tensor(clone_np, dtype=torch.long)

        # NumPy mirror autoregressive rollouts
        z_n32, H_n32 = z0_np.copy(), H0_np.copy()
        z_n64, H_n64 = z0_np.copy(), H0_np.copy()

        max_err_f32 = 0.0
        max_err_f64 = 0.0
        with torch.no_grad():
            for t in range(n_steps):
                u_t32 = torch.tensor(u_seq[t], dtype=torch.float32)
                u_t64 = torch.tensor(u_seq[t], dtype=torch.float64)
                z_t32, H_t32, out_t32 = model_f32.forward_step(u_t32, z_t32, H_t32, clone_t, dt=dt)
                z_t64, H_t64, out_t64 = model_f64.forward_step(u_t64, z_t64, H_t64, clone_t, dt=dt)

                z_n32, H_n32, out_n32 = forward_step_numpy(u_seq[t], z_n32, H_n32, clone_np, w_from_f32, dt=dt)
                z_n64, H_n64, out_n64 = forward_step_numpy(u_seq[t], z_n64, H_n64, clone_np, w_from_f64, dt=dt)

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
                    max_err_f32 = max(max_err_f32, float(np.max(np.abs(out_t32[key].numpy() - out_n32[key]))))
                    max_err_f64 = max(max_err_f64, float(np.max(np.abs(out_t64[key].numpy() - out_n64[key]))))

        assert max_err_f32 < 1e-5, f"Clone {clone_idx} FP32 10-step rollout parity err={max_err_f32} >= 1e-5"
        assert max_err_f64 < 1e-11, f"Clone {clone_idx} FP64 10-step rollout parity err={max_err_f64} >= 1e-11"


# ---------------------------------------------------------------------------
# 3. Spatial Simulator, Positivity, FVM Mass Balance & Tamper Detection
# ---------------------------------------------------------------------------


class TestSimulatorConservationAndTamperDetection:
    def test_init_heterogeneous_tumor_and_bit_exact_snapshot_restore(self) -> None:
        cfg = EvolutionSimConfig()
        model = ClonalEvolutionTANCell(cfg=cfg, init_preset="evolution_biophysical")
        weights = extract_evolution_numpy_weights(model)

        sim = SpatialEvolutionSimulator(cfg=cfg, weights=weights)
        sim.init_heterogeneous_tumor(n_active=600, radius=0.48, resistant_fraction=0.08, seed=0)
        assert sim.n_active == 600
        n_r = int(np.sum(sim.clone_type[: sim.n_active] == 1))
        n_s = int(np.sum(sim.clone_type[: sim.n_active] == 0))
        assert n_r == round(600 * 0.08) == 48
        assert n_s == 552
        assert abs(float(sim.B_0) - float(np.sum(sim.w[: sim.n_active]))) < 1e-12

        snap = sim.snapshot()
        assert isinstance(snap, EvolutionTissueState)

        steps_a = [sim.step(p_ext=1.0) for _ in range(4)]
        end_a = (
            sim.n_active,
            sim.x[: sim.n_active].copy(),
            sim.w[: sim.n_active].copy(),
            sim.d[: sim.n_active].copy(),
            sim.clone_type[: sim.n_active].copy(),
            sim.c_grid.copy(),
            sim.p_grid.copy(),
        )

        # Mutate state differently, then restore
        sim.step(p_ext=0.0)
        sim.restore(snap)

        steps_b = [sim.step(p_ext=1.0) for _ in range(4)]
        end_b = (
            sim.n_active,
            sim.x[: sim.n_active].copy(),
            sim.w[: sim.n_active].copy(),
            sim.d[: sim.n_active].copy(),
            sim.clone_type[: sim.n_active].copy(),
            sim.c_grid.copy(),
            sim.p_grid.copy(),
        )

        assert steps_a == steps_b
        assert end_a[0] == end_b[0]
        for arr_a, arr_b in zip(end_a[1:], end_b[1:]):
            assert np.array_equal(arr_a, arr_b)

    @pytest.mark.parametrize("controller", CONTROLLERS)
    def test_controller_positivity_fvm_balance_and_zero_r_cons(self, controller: str) -> None:
        cfg = EvolutionSimConfig()
        model = ClonalEvolutionTANCell(cfg=cfg, init_preset="evolution_biophysical")
        Bz = float(latent_bound_Bz(model))
        weights = extract_evolution_numpy_weights(model)

        sim = SpatialEvolutionSimulator(cfg=cfg, weights=weights)
        sim.init_heterogeneous_tumor(n_active=240, radius=0.42, resistant_fraction=0.08, seed=2)
        snap = sim.snapshot()

        # Run a short horizon via run_controller to verify full end-to-end controller contract
        res = sim.run_controller(controller, snap, T_max=5.0, seed=2)
        assert float(res["max_R_cons"]) == 0.0, f"{controller} max_R_cons != 0.0: {res['max_R_cons']}"
        assert float(res["min_c"]) >= 0.0
        assert float(res["min_p"]) >= 0.0
        assert int(res["nan_count"]) == 0

        # Also step explicitly and inspect per-step FVM rel_mass_error and bounds
        sim.restore(snap)
        p_ext_val = {
            "untreated": 0.0,
            "mtd_continuous": cfg.mtd_dose,
            "metronomic_fixed": cfg.metronomic_dose,
            "adaptive_therapy": cfg.mtd_dose,
        }[controller]
        for step_i in range(6):
            stats = sim.step(p_ext=p_ext_val if step_i < 3 or controller != "adaptive_therapy" else 0.0)
            assert float(stats["R_cons"]) == 0.0
            assert float(stats["min_c"]) >= 0.0
            assert float(stats["min_p"]) >= 0.0
            assert int(stats["nan_count"]) == 0
            assert float(stats["z_inf_max"]) <= Bz + 1e-12
            if "rel_mass_error_O2" in stats:
                assert float(stats["rel_mass_error_O2"]) < 1e-10
            if "rel_mass_error_drug" in stats:
                assert float(stats["rel_mass_error_drug"]) < 1e-10

    def test_controller_dosing_schedules_and_adaptive_pause_behavior(self) -> None:
        cfg = EvolutionSimConfig()
        model = ClonalEvolutionTANCell(cfg=cfg, init_preset="evolution_biophysical")
        weights = extract_evolution_numpy_weights(model)

        sim = SpatialEvolutionSimulator(cfg=cfg, weights=weights)
        sim.init_heterogeneous_tumor(n_active=300, radius=0.45, resistant_fraction=0.05, seed=1)
        snap = sim.snapshot()

        T_short = 15.0
        res_untr = sim.run_controller("untreated", snap, T_max=T_short, seed=1)
        res_mtd = sim.run_controller("mtd_continuous", snap, T_max=T_short, seed=1)
        res_metro = sim.run_controller("metronomic_fixed", snap, T_max=T_short, seed=1)
        res_adap = sim.run_controller("adaptive_therapy", snap, T_max=T_short, seed=1)

        assert abs(float(res_untr["cumulative_dose_total"])) < 1e-12
        assert abs(float(res_mtd["cumulative_dose_total"]) - cfg.mtd_dose * T_short) < 1e-6
        assert abs(float(res_metro["cumulative_dose_total"]) - cfg.metronomic_dose * T_short) < 1e-6
        # Adaptive starts ON (so > 0) and pauses once B < 0.50 * B_0 (so strictly < MTD dose)
        assert 0.0 < float(res_adap["cumulative_dose_total"]) < float(res_mtd["cumulative_dose_total"]) - 1e-6

    def test_anti_hardcoding_conservation_residual_tamper_detection(self) -> None:
        cfg = EvolutionSimConfig()
        sig = inspect.signature(compute_evolution_conservation_residual)
        G = cfg.G
        n_cells = 32

        c_base = np.full((G, G), cfg.c_ext, dtype=np.float64)
        p_base = np.zeros((G, G), dtype=np.float64)
        V_O2_ok = np.full(n_cells, 0.001, dtype=np.float64)
        r_prol_ok = np.full(n_cells, 0.20, dtype=np.float64)
        r_death_ok = np.full(n_cells, 0.05, dtype=np.float64)
        chi_ok = np.zeros(n_cells, dtype=np.float64)

        # 0) Clean steady zero-flux state must yield R_cons == 0.0
        clean_kwargs = _build_conservation_kwargs(
            sig,
            cfg,
            c_prev=c_base.copy(),
            c_new=c_base.copy(),
            p_prev=p_base.copy(),
            p_new=p_base.copy(),
            V_O2=V_O2_ok.copy(),
            r_prol=r_prol_ok.copy(),
            r_death=r_death_ok.copy(),
            chi=chi_ok.copy(),
            delta_w_mit=0.0,
            c_ext=cfg.c_ext,
            p_ext=0.0,
        )
        r_clean = _extract_r_cons_value(compute_evolution_conservation_residual(**clean_kwargs))
        assert r_clean == 0.0, f"Clean exact zero-flux state produced R_cons={r_clean}"

        # 1) Perturb O2 interior mass balance (c_new perturbed while fluxes unchanged)
        c_tampered = c_base.copy()
        c_tampered[G // 2, G // 2] -= 0.05
        kw_c = _build_conservation_kwargs(
            sig, cfg, c_base, c_tampered, p_base, p_base,
            V_O2_ok, r_prol_ok, r_death_ok, chi_ok, 0.0, cfg.c_ext, 0.0,
        )
        r_c = _extract_r_cons_value(compute_evolution_conservation_residual(**kw_c))
        assert r_c > 0.0, f"Tampered c_grid failed to trigger R_cons > 0 (got {r_c})"

        # 2) Perturb Drug interior mass balance & positivity
        p_tampered = p_base.copy()
        p_tampered[G // 2, G // 2] = -0.02
        kw_p = _build_conservation_kwargs(
            sig, cfg, c_base, c_base, p_base, p_tampered,
            V_O2_ok, r_prol_ok, r_death_ok, chi_ok, 0.0, cfg.c_ext, 0.0,
        )
        r_p = _extract_r_cons_value(compute_evolution_conservation_residual(**kw_p))
        assert r_p > 0.0, f"Tampered p_grid failed to trigger R_cons > 0 (got {r_p})"

        # 3) Perturb V_O2 (negative uptake rate)
        V_O2_neg = V_O2_ok.copy()
        V_O2_neg[0] = -1e-3
        kw_vo2 = _build_conservation_kwargs(
            sig, cfg, c_base, c_base, p_base, p_base,
            V_O2_neg, r_prol_ok, r_death_ok, chi_ok, 0.0, cfg.c_ext, 0.0,
        )
        r_vo2 = _extract_r_cons_value(compute_evolution_conservation_residual(**kw_vo2))
        assert r_vo2 > 0.0, f"Negative V_O2 failed to trigger R_cons > 0 (got {r_vo2})"

        # 4) Perturb r_prol above cap and chi above cap
        r_prol_over = r_prol_ok.copy()
        r_prol_over[0] = cfg.r_prol_cap + 0.1
        kw_rp = _build_conservation_kwargs(
            sig, cfg, c_base, c_base, p_base, p_base,
            V_O2_ok, r_prol_over, r_death_ok, chi_ok, 0.0, cfg.c_ext, 0.0,
        )
        r_rp = _extract_r_cons_value(compute_evolution_conservation_residual(**kw_rp))
        assert r_rp > 0.0, f"Over-cap r_prol failed to trigger R_cons > 0 (got {r_rp})"

        chi_over = chi_ok.copy()
        chi_over[0] = -(cfg.chi_cap + 0.05)
        kw_chi = _build_conservation_kwargs(
            sig, cfg, c_base, c_base, p_base, p_base,
            V_O2_ok, r_prol_ok, r_death_ok, chi_over, 0.0, cfg.c_ext, 0.0,
        )
        r_chi = _extract_r_cons_value(compute_evolution_conservation_residual(**kw_chi))
        assert r_chi > 0.0, f"Over-cap |chi| failed to trigger R_cons > 0 (got {r_chi})"

        # 5) Perturb mitosis mass conservation
        kw_mit = _build_conservation_kwargs(
            sig, cfg, c_base, c_base, p_base, p_base,
            V_O2_ok, r_prol_ok, r_death_ok, chi_ok, 1e-3, cfg.c_ext, 0.0,
        )
        r_mit = _extract_r_cons_value(compute_evolution_conservation_residual(**kw_mit))
        assert r_mit > 0.0, f"Tampered mitosis mass failed to trigger R_cons > 0 (got {r_mit})"


# ---------------------------------------------------------------------------
# 4. End-to-End Validation of M2 Output Artifacts & Hard Gates
# ---------------------------------------------------------------------------


def _load_results_json() -> Dict[str, Any]:
    json_path = EVOL_DIR / "results_evolution.json"
    assert json_path.is_file() and json_path.stat().st_size > 100, (
        f"Missing or empty results artifact: {json_path.name}"
    )
    raw = json_path.read_text(encoding="utf-8")

    def _reject_nonfinite(tok: str) -> Any:
        raise ValueError(f"Invalid non-finite JSON token: {tok!r}")

    data = json.loads(raw, parse_constant=_reject_nonfinite)
    _assert_no_nan_inf_recursive(data)
    return data


def _get_r1_arm(exp_r1: Dict[str, Any], arm_name: str) -> Dict[str, Any]:
    for container_key in ("arms", "controllers", "summaries"):
        if container_key in exp_r1 and isinstance(exp_r1[container_key], dict):
            if arm_name in exp_r1[container_key]:
                return exp_r1[container_key][arm_name]
    if arm_name in exp_r1 and isinstance(exp_r1[arm_name], dict):
        return exp_r1[arm_name]
    raise AssertionError(f"Arm {arm_name!r} not found in exp_r1 keys={list(exp_r1.keys())}")


def _extract_metric_mean(arm_obj: Dict[str, Any], metric_name: str) -> float:
    if metric_name not in arm_obj:
        raise AssertionError(f"Metric {metric_name!r} missing from arm object keys={list(arm_obj.keys())}")
    val = arm_obj[metric_name]
    if isinstance(val, dict) and "mean" in val:
        return float(val["mean"])
    if isinstance(val, (int, float)):
        return float(val)
    raise AssertionError(f"Unexpected format for metric {metric_name!r}: {val!r}")


def _find_comparison(exp_obj: Dict[str, Any], *candidate_keys: str) -> Dict[str, Any]:
    comps = exp_obj.get("comparisons", {})
    assert isinstance(comps, dict) and len(comps) > 0, "Missing comparisons dict"
    for k in candidate_keys:
        if k in comps:
            return comps[k]
    raise AssertionError(
        f"None of comparison keys {candidate_keys} found in {list(comps.keys())}"
    )


def _extract_r2_records(exp_r2: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("grid", "rows", "points", "phase_grid", "results"):
        val = exp_r2.get(key)
        if isinstance(val, list) and len(val) > 0:
            return val
    raise AssertionError(f"Could not locate 4x4 phase grid list in exp_r2 keys={list(exp_r2.keys())}")


class TestEndToEndResultsAndArtifacts:
    def test_output_artifacts_exist_and_png_valid(self) -> None:
        json_path = EVOL_DIR / "results_evolution.json"
        fig_path = EVOL_DIR / "fig_evolutionary_resistance.png"
        report_path = EVOL_DIR / "EVOLUTION_RESISTANCE_REPORT.md"
        readme_path = EVOL_DIR / "README.md"

        assert json_path.is_file() and json_path.stat().st_size > 100
        assert fig_path.is_file() and fig_path.stat().st_size > 1000
        assert report_path.is_file() and report_path.stat().st_size > 200
        assert readme_path.is_file() and readme_path.stat().st_size > 100

        with fig_path.open("rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n", "Invalid PNG file signature"

    def test_zero_leaked_windows_personal_paths(self) -> None:
        # Check all generated deliverables and source modules inside research_evolutionary_resistance/
        required_files = [
            EVOL_DIR / "results_evolution.json",
            EVOL_DIR / "EVOLUTION_RESISTANCE_REPORT.md",
            EVOL_DIR / "README.md",
            EVOL_DIR / "evolution_tan_model.py",
            EVOL_DIR / "run_evolution_experiments.py",
        ]
        for path in required_files:
            assert path.is_file(), f"Expected file missing: {path.name}"

        for p in sorted(EVOL_DIR.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() in {".json", ".md", ".py", ".csv", ".txt"}:
                content = p.read_text(encoding="utf-8")
                _assert_no_leaked_paths(content, p.name)
            elif p.suffix.lower() == ".png":
                # Also scan raw PNG bytes (latin-1) for uncompressed tEXt metadata leaks
                raw_text = p.read_bytes().decode("latin-1", errors="ignore")
                for pat in FORBIDDEN_PATH_PATTERNS[:4]:
                    m = pat.search(raw_text)
                    assert m is None, f"Leaked path in PNG metadata {p.name}: {m.group(0)!r}"

    def test_results_json_schema_finiteness_and_gates(self) -> None:
        data = _load_results_json()

        for top_key in ("metadata", "architecture", "exp_r1", "exp_r2", "exp_r3", "gates", "all_passed"):
            assert top_key in data, f"Missing top-level key {top_key!r} in results_evolution.json"

        assert data["all_passed"] is True
        gates = data["gates"]
        assert isinstance(gates, dict) and len(gates) > 0
        assert gates.get("all_passed") is True
        for gate_name, gate_val in gates.items():
            assert gate_val is True, f"Gate {gate_name!r} failed: {gate_val!r}"

        arch = data["architecture"]
        p_total = int(arch.get("total_params", arch.get("param_breakdown", {}).get("total_params", 0)))
        fp32_b = int(arch.get("fp32_bytes", arch.get("param_breakdown", {}).get("fp32_bytes", 999999)))
        assert 600 <= p_total <= 850
        assert fp32_b < 3584

    def test_exp_r1_competitive_release_and_adaptive_therapy_gates(self) -> None:
        data = _load_results_json()
        exp_r1 = data["exp_r1"]

        mtd = _get_r1_arm(exp_r1, "mtd_continuous")
        adap = _get_r1_arm(exp_r1, "adaptive_therapy")
        metro = _get_r1_arm(exp_r1, "metronomic_fixed")
        untr = _get_r1_arm(exp_r1, "untreated")

        # 1) Competitive release under MTD
        assert _extract_metric_mean(mtd, "S_frac_at_end_or_ttp") < 0.05
        assert _extract_metric_mean(mtd, "R_frac_at_end_or_ttp") > 0.85

        # 2) Ecological brake under Adaptive Therapy
        assert _extract_metric_mean(adap, "S_frac_at_end_or_ttp") > 0.30
        assert _extract_metric_mean(adap, "S_frac_time_mean") > 0.30

        # 3) TTP >= 2.0x MTD + Welch p < 1e-4, MWU p < 0.01, |Cohen's d| > 4.0
        ttp_adap = _extract_metric_mean(adap, "TTP")
        ttp_mtd = _extract_metric_mean(mtd, "TTP")
        ttp_metro = _extract_metric_mean(metro, "TTP")
        assert ttp_adap >= 2.0 * ttp_mtd

        cmp_ttp = _find_comparison(
            exp_r1,
            "ttp_adaptive_vs_mtd",
            "TTP_adaptive_vs_mtd",
            "adaptive_vs_mtd_ttp",
        )
        assert float(cmp_ttp["welch_p"]) < 1e-4
        assert float(cmp_ttp["mannwhitney_p"]) < 0.01
        assert float(cmp_ttp.get("abs_cohens_d", abs(cmp_ttp["cohens_d"]))) > 4.0

        # 4) Dose reduction (both cumulative_dose_total and cumulative_dose_to_ttp)
        dose_tot_adap = _extract_metric_mean(adap, "cumulative_dose_total")
        dose_tot_mtd = _extract_metric_mean(mtd, "cumulative_dose_total")
        assert dose_tot_adap <= 0.75 * dose_tot_mtd

        dose_ttp_adap = _extract_metric_mean(adap, "cumulative_dose_to_ttp")
        dose_ttp_mtd = _extract_metric_mean(mtd, "cumulative_dose_to_ttp")
        assert dose_ttp_adap <= 0.75 * dose_ttp_mtd

        cmp_dose = _find_comparison(
            exp_r1,
            "cumulative_dose_total_adaptive_vs_mtd",
            "dose_total_adaptive_vs_mtd",
            "cumulative_dose_adaptive_vs_mtd",
        )
        assert float(cmp_dose["welch_p"]) < 1e-4

        # 5) Superiority over fixed metronomic dosing
        dose_tot_metro = _extract_metric_mean(metro, "cumulative_dose_total")
        assert ttp_adap > ttp_metro
        eff_adap = ttp_adap / max(dose_tot_adap, 1e-12)
        eff_metro = ttp_metro / max(dose_tot_metro, 1e-12)
        assert eff_adap > eff_metro

        # 6) Physics integrity across all 4 arms (24 trajectories)
        for arm_name, arm_obj in (
            ("untreated", untr),
            ("mtd_continuous", mtd),
            ("metronomic_fixed", metro),
            ("adaptive_therapy", adap),
        ):
            for val in _find_values_by_key(arm_obj, "max_R_cons"):
                assert float(val) == 0.0, f"{arm_name} max_R_cons != 0.0"
            for val in _find_values_by_key(arm_obj, "min_c"):
                if isinstance(val, dict) and "min" in val:
                    assert float(val["min"]) >= 0.0
                elif isinstance(val, (int, float)):
                    assert float(val) >= 0.0
            for val in _find_values_by_key(arm_obj, "min_p"):
                if isinstance(val, dict) and "min" in val:
                    assert float(val["min"]) >= 0.0
                elif isinstance(val, (int, float)):
                    assert float(val) >= 0.0
            for val in _find_values_by_key(arm_obj, "nan_count"):
                if isinstance(val, dict) and "max" in val:
                    assert int(val["max"]) == 0
                elif isinstance(val, (int, float)):
                    assert int(val) == 0

    def test_exp_r2_phase_diagram_monotonicity_and_honest_boundaries(self) -> None:
        data = _load_results_json()
        exp_r2 = data["exp_r2"]
        records = _extract_r2_records(exp_r2)
        assert len(records) == 16, f"Expected 16 (4x4) phase points, got {len(records)}"

        lookup: Dict[Tuple[float, float], Dict[str, Any]] = {}
        for row in records:
            fc = round(float(row["fitness_cost"]), 4)
            ir = round(float(row["initial_resistant_fraction"]), 4)
            lookup[(fc, ir)] = row
            assert float(row["max_R_cons"]) == 0.0
            assert int(row["nan_count"]) == 0

        fc_grid = [0.00, 0.15, 0.30, 0.45]
        ir_grid = [0.02, 0.08, 0.14, 0.20]
        for fc in fc_grid:
            for ir in ir_grid:
                assert (fc, ir) in lookup, f"Missing phase grid point ({fc}, {ir})"

        def _ratio(fc: float, ir: float) -> float:
            val = lookup[(fc, ir)]["TTP_ratio"]
            return float(val["mean"] if isinstance(val, dict) else val)

        # Monotonicity with fitness_cost at baseline/low initial resistance (0.02, 0.08)
        for ir in (0.02, 0.08):
            ratios = [_ratio(fc, ir) for fc in fc_grid]
            for i in range(len(ratios) - 1):
                assert ratios[i + 1] >= ratios[i] - 1e-9, (
                    f"Non-monotonic TTP_ratio at init_R={ir}: {ratios}"
                )
            assert ratios[-1] > ratios[0] + 0.5, (
                f"Expected substantial overall gain across fitness_cost at init_R={ir}: {ratios}"
            )

        # Honest boundary shrinkage: zero fitness cost ~1.0x; high initial R shrinks vs optimal
        opt_ratio = _ratio(0.45, 0.02)
        zero_cost_ratio = _ratio(0.00, 0.08)
        high_r_ratio = _ratio(0.30, 0.20)
        assert 0.85 <= zero_cost_ratio <= 1.25, f"Expected zero-cost TTP_ratio ~ 1.0, got {zero_cost_ratio}"
        assert zero_cost_ratio < opt_ratio * 0.65
        assert high_r_ratio < _ratio(0.30, 0.02)

    def test_exp_r3_parity_and_anti_hacking_baseline_gates(self) -> None:
        data = _load_results_json()
        exp_r3 = data["exp_r3"]

        # Parity check recorded in R3
        parity_diffs = _find_values_by_key(exp_r3, "max_abs_diff")
        assert len(parity_diffs) >= 1
        for d in parity_diffs:
            assert float(d) < 1e-5

        # TAN vs Unconstrained baseline under OOD stress
        tan_obj = exp_r3.get("tan", exp_r3.get("tan_cell"))
        mlp_obj = exp_r3.get("unconstrained_baseline", exp_r3.get("mlp", exp_r3.get("baseline")))
        assert tan_obj is not None and mlp_obj is not None

        for val in _find_values_by_key(tan_obj, "R_cons_max"):
            if isinstance(val, dict) and "max" in val:
                assert float(val["max"]) == 0.0
            elif isinstance(val, (int, float)):
                assert float(val) == 0.0
        for val in _find_values_by_key(tan_obj, "nan_count"):
            if isinstance(val, dict) and "max" in val:
                assert int(val["max"]) == 0
            elif isinstance(val, (int, float)):
                assert int(val) == 0

        viol_vals = _find_values_by_key(mlp_obj, "violation_fraction")
        assert len(viol_vals) >= 1, "Expected violation_fraction in Exp R3 unconstrained baseline"
        for val in viol_vals:
            v = float(val["mean"] if isinstance(val, dict) else val)
            assert v > 0.50, f"Unconstrained baseline violation_fraction={v} <= 0.50"

        rcons_mlp = _find_values_by_key(mlp_obj, "R_cons_max")
        assert len(rcons_mlp) >= 1
        for val in rcons_mlp:
            v = float(val["mean"] if isinstance(val, dict) else val)
            assert v > 0.50, f"Unconstrained baseline R_cons_max={v} <= 0.50"
