"""Black-box acceptance, equivalence, conservation, and scaling tests
for the Heterogeneous 4-Cell-Type Tumor-Immune Microenvironment (iTME) prototype.

Covers all verification gates in SPEC.md §5:
  - M1: Exact 802-param SRAM budget, non-trainable buffer verification,
        static AST branchless invariant, identity preset parity with M3TANCell,
        biophysical preset ordering & cue-responsiveness, Exponential Euler
        unconditional boundedness, and PyTorch-vs-Numba equivalence (< 1e-5).
  - M2: 2-field Patankar-IMEX conservation (R_cons == 0), Regime B vs C identical
        initial conditions & post-intervention divergence, PyTorch vs Numba
        rollout consistency, 6-seed statistical separation (Welch & MWU p < 0.01),
        and N=10,000+ CPU throughput scaling.
  - M3: Showcase JSON (strict zero NaN/Inf), publication PNG, and Markdown report.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable, Set

# Guard Windows OpenMP / Numba threading conflicts before importing torch/numba
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest
import torch
from scipy import stats

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
SRC_DIR = REPO_ROOT / "src"

for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tan_tissue.models import M3TANCell, count_parameters
from tan_tissue.trust_diagnostics import compute_latent_bound_Bz

from immune_tme_demo.film_tan_model import (
    CAF,
    CD8_TCELL,
    CELL_TYPE_NAMES,
    DEFAULT_R_KILL_CAP,
    FILM_DIM,
    MACROPHAGE,
    NUM_CELL_TYPES,
    TUMOR,
    CellType,
    FiLMNumpyWeights,
    FiLMTANCell,
    _film_tan_step_par,
    _film_tan_step_seq,
    extract_film_numpy_weights,
    film_tan_step_numba,
)


# ==============================================================================
# AST Helpers
# ==============================================================================


def _collect_identifier_names(node: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def _assert_no_branch_on_vars(fn: object, forbidden_vars: Iterable[str], label: str) -> None:
    src = inspect.getsource(fn)
    # Dedent in case fn is a class method
    import textwrap

    tree = ast.parse(textwrap.dedent(src))
    forbidden = set(forbidden_vars)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            test_names = _collect_identifier_names(node.test)
            hit = test_names & forbidden
            if hit:
                violations.append((getattr(node, "lineno", "?"), sorted(hit), ast.unparse(node.test)))
    assert not violations, f"{label} contains conditional branches on {forbidden}: {violations}"


# ==============================================================================
# Milestone 1 Tests: Shared-Backbone Branchless FiLMTANCell
# ==============================================================================


def test_film_parameter_budget_and_non_trainable_buffers():
    model = FiLMTANCell()
    breakdown = model.parameter_breakdown()

    assert breakdown["shared_backbone"] == 578
    assert breakdown["film_lut"] == 224
    assert breakdown["total"] == 802
    assert breakdown["fp32_bytes"] == 3208
    assert breakdown["smem_128kb_pct"] < 2.5

    # Verify via independent count_parameters utility
    assert count_parameters(model) == 802
    assert count_parameters(model.backbone) == 578

    # Verify exact FP32 trainable byte size
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    assert trainable_bytes == 3208

    # Verify kill_type_mask is a persistent non-trainable buffer, not a trainable parameter
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    assert "kill_type_mask" not in trainable_names
    assert "film_gamma" in trainable_names
    assert "film_beta" in trainable_names
    buffer_names = {name for name, _ in model.named_buffers()}
    assert "kill_type_mask" in buffer_names
    np.testing.assert_allclose(
        model.kill_type_mask.detach().cpu().numpy(),
        np.array([0.0, 1.0, 0.15, 0.0], dtype=np.float32),
        atol=1e-7,
    )

    # Validation guards
    with pytest.raises(ValueError):
        FiLMTANCell(num_cell_types=0)
    with pytest.raises(ValueError):
        FiLMTANCell(init_preset="unknown_preset")
    with pytest.raises(ValueError):
        FiLMTANCell(r_kill_cap=-0.1)


def test_film_branchless_ast_invariant():
    forbidden = ("cell_type", "tau", "ct_idx", "cell_types")
    _assert_no_branch_on_vars(FiLMTANCell.forward_step, forbidden, "FiLMTANCell.forward_step")
    _assert_no_branch_on_vars(_film_tan_step_seq, forbidden, "_film_tan_step_seq")
    _assert_no_branch_on_vars(_film_tan_step_par, forbidden, "_film_tan_step_par")

    # Sanity check enum & constants consistency
    assert NUM_CELL_TYPES == 4
    assert FILM_DIM == 28
    assert len(CELL_TYPE_NAMES) == 4
    assert int(CellType.TUMOR) == TUMOR == 0
    assert int(CellType.CD8_TCELL) == CD8_TCELL == 1
    assert int(CellType.MACROPHAGE) == MACROPHAGE == 2
    assert int(CellType.CAF) == CAF == 3


def test_film_identity_preset_parity_with_m3():
    torch.manual_seed(7)
    m3 = M3TANCell(latent_integrator="exp_euler")
    film = FiLMTANCell(latent_integrator="exp_euler", init_preset="identity")
    film.backbone.load_state_dict(m3.state_dict())

    assert torch.allclose(film.film_gamma, torch.ones((4, 28)))
    assert torch.allclose(film.film_beta, torch.zeros((4, 28)))

    m3.eval()
    film.eval()

    N, W = 32, 5
    u = torch.rand((N, 4), dtype=torch.float32)
    z = torch.randn((N, 4), dtype=torch.float32) * 0.2
    H = torch.rand((N, W, 4), dtype=torch.float32)
    cell_type = torch.arange(N, dtype=torch.int64) % 4

    with torch.no_grad():
        z_m3, H_m3, out_m3 = m3.forward_step(u, z, H, dt=0.25)
        z_film, H_film, out_film = film.forward_step(u, z, H, cell_type, dt=0.25)

    assert torch.allclose(z_film, z_m3, atol=1e-6, rtol=1e-6)
    assert torch.allclose(H_film, H_m3, atol=1e-6, rtol=1e-6)
    for key in ("V_max", "r_prol", "r_death", "chi"):
        assert torch.allclose(out_film[key], out_m3[key], atol=1e-6, rtol=1e-6)

    # r_kill must obey kill_type_mask gating cleanly
    r_kill = out_film["r_kill"]
    assert torch.all(r_kill >= 0.0)
    assert torch.all(r_kill <= DEFAULT_R_KILL_CAP + 1e-6)
    assert torch.allclose(r_kill[cell_type == TUMOR], torch.zeros_like(r_kill[cell_type == TUMOR]), atol=1e-7)
    assert torch.allclose(r_kill[cell_type == CAF], torch.zeros_like(r_kill[cell_type == CAF]), atol=1e-7)
    assert torch.all(r_kill[cell_type == CD8_TCELL] > 0.0)


def test_film_biophysical_preset_ordering_and_cue_responsiveness():
    m_a = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    m_b = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    for p_a, p_b in zip(m_a.parameters(), m_b.parameters()):
        assert torch.equal(p_a, p_b)

    m_a.eval()
    W = 5
    # Representative microenvironment: normoxic, moderate chemokine, moderate crowding, nonzero gradient
    u_base = torch.tensor([[0.85, 0.35, 0.25, 0.40]] * 4, dtype=torch.float32)
    z0 = torch.zeros((4, 4), dtype=torch.float32)
    H0 = u_base.unsqueeze(1).repeat(1, W, 1)
    ct = torch.tensor([TUMOR, CD8_TCELL, MACROPHAGE, CAF], dtype=torch.long)

    with torch.no_grad():
        _, _, out = m_a.forward_step(u_base, z0, H0, ct, dt=0.25)

    # Exact physics caps
    assert torch.all((out["V_max"] >= 0.0) & (out["V_max"] <= 0.0040 + 1e-7))
    assert torch.all((out["r_prol"] >= 0.0) & (out["r_prol"] <= 0.60 + 1e-7))
    assert torch.all((out["r_death"] >= 0.0) & (out["r_death"] <= 0.80 + 1e-7))
    assert torch.all((out["chi"] >= -0.15 - 1e-7) & (out["chi"] <= 0.15 + 1e-7))
    assert torch.all((out["r_kill"] >= 0.0) & (out["r_kill"] <= DEFAULT_R_KILL_CAP + 1e-7))

    # Biophysical ordering across the 4 cell types
    assert out["chi"][CD8_TCELL].item() > 0.04
    assert out["r_kill"][CD8_TCELL].item() > 0.30
    assert out["r_kill"][TUMOR].item() == pytest.approx(0.0, abs=1e-7)
    assert out["r_kill"][CAF].item() == pytest.approx(0.0, abs=1e-7)
    assert out["r_kill"][CD8_TCELL].item() > out["r_kill"][MACROPHAGE].item() > 0.0
    assert out["chi"][CD8_TCELL].item() > out["chi"][TUMOR].item()
    assert out["chi"][CD8_TCELL].item() > abs(out["chi"][CAF].item())
    assert out["r_prol"][TUMOR].item() > out["r_prol"][CAF].item()
    assert out["V_max"][TUMOR].item() > out["V_max"][CAF].item()

    # Cue responsiveness (non-saturated tanh): hypoxia increases tumor r_death; chemokine boosts T-cell chi
    u_hyp = torch.tensor([[0.05, 0.35, 0.25, 0.40]] * 4, dtype=torch.float32)
    u_high_q = torch.tensor([[0.85, 1.20, 0.25, 1.50]] * 4, dtype=torch.float32)
    with torch.no_grad():
        _, _, out_hyp = m_a.forward_step(u_hyp, z0, H0, ct, dt=0.25)
        _, _, out_high_q = m_a.forward_step(u_high_q, z0, H0, ct, dt=0.25)

    assert out_hyp["r_death"][TUMOR].item() > out["r_death"][TUMOR].item() + 1e-3
    assert out_hyp["r_prol"][TUMOR].item() < out["r_prol"][TUMOR].item() - 1e-3
    assert out_high_q["chi"][CD8_TCELL].item() > out["chi"][CD8_TCELL].item() + 1e-3


@pytest.mark.parametrize("init_z_val", [10.0, -10.0])
@pytest.mark.parametrize("extreme_u_val", [100.0, -100.0])
def test_film_exp_euler_unconditional_boundedness(init_z_val: float, extreme_u_val: float):
    model = FiLMTANCell(latent_integrator="exp_euler", init_preset="tme_biophysical", seed=42)
    model.eval()
    B_z = compute_latent_bound_Bz(model.backbone)
    assert B_z is not None and math.isfinite(B_z) and B_z > 0.0

    N, W = 16, 5
    z = torch.full((N, 4), init_z_val, dtype=torch.float32)
    u = torch.full((N, 4), extreme_u_val, dtype=torch.float32)
    H = torch.full((N, W, 4), extreme_u_val, dtype=torch.float32)
    ct = torch.arange(N, dtype=torch.long) % 4

    initial_max_z = float(z.abs().max().item())
    with torch.no_grad():
        for _ in range(100):
            z, H, out = model.forward_step(u, z, H, ct, dt=10.0)
            assert torch.isfinite(z).all()
            assert torch.isfinite(H).all()
            for v in out.values():
                assert torch.isfinite(v).all()

    final_max_z = float(z.abs().max().item())
    assert final_max_z < initial_max_z
    assert final_max_z <= B_z + 1e-5

    # Also verify Numba kernel matches this extreme bounded contraction
    weights = extract_film_numpy_weights(model, dtype=np.float64)
    z_np = np.full((N, 4), init_z_val, dtype=np.float64)
    u_np = np.full((N, 4), extreme_u_val, dtype=np.float64)
    H_np = np.full((N, W, 4), extreme_u_val, dtype=np.float64)
    ct_np = (np.arange(N, dtype=np.uint8) % 4)
    for _ in range(100):
        z_np, H_np, out_np = film_tan_step_numba(u_np, z_np, H_np, ct_np, weights, dt=10.0)
        assert np.all(np.isfinite(z_np))
    assert float(np.max(np.abs(z_np))) <= B_z + 1e-5
    np.testing.assert_allclose(z_np, z.numpy().astype(np.float64), atol=1e-5)


@pytest.mark.parametrize("n_cells", [0, 64, 512, 2560])
@pytest.mark.parametrize("input_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ct_dtype", [np.uint8, np.int32, np.int64])
def test_film_pytorch_vs_numba_equivalence(n_cells: int, input_dtype, ct_dtype):
    model = FiLMTANCell(init_preset="tme_biophysical", seed=123)
    model.eval()
    weights: FiLMNumpyWeights = extract_film_numpy_weights(model, dtype=np.float64)

    rng = np.random.default_rng(2026 + n_cells)
    W = 5
    u_np = rng.uniform(0.0, 1.5, size=(n_cells, 4)).astype(input_dtype)
    z_np = rng.normal(0.0, 0.35, size=(n_cells, 4)).astype(input_dtype)
    H_np = rng.uniform(0.0, 1.5, size=(n_cells, W, 4)).astype(input_dtype)

    if n_cells > 0:
        ct_raw = rng.integers(0, 4, size=(n_cells,), dtype=np.int64)
        # Include out-of-range cell types to verify branchless clamping equivalence
        if ct_dtype is not np.uint8:
            ct_raw[0] = -3
        ct_raw[-1] = 99
        ct_np = ct_raw.astype(ct_dtype)
    else:
        ct_np = np.empty((0,), dtype=ct_dtype)

    with torch.no_grad():
        z_pt, H_pt, out_pt = model.forward_step(
            torch.from_numpy(u_np),
            torch.from_numpy(z_np),
            torch.from_numpy(H_np),
            torch.from_numpy(ct_np),
            dt=0.25,
        )

    z_nb, H_nb, out_nb = film_tan_step_numba(u_np, z_np, H_np, ct_np, weights, dt=0.25)

    assert z_nb.shape == (n_cells, 4)
    assert H_nb.shape == (n_cells, W, 4)
    for k in ("V_max", "r_prol", "r_death", "chi", "r_kill"):
        assert out_nb[k].shape == (n_cells,)

    if n_cells == 0:
        assert z_pt.shape == (0, 4)
        assert H_pt.shape == (0, W, 4)
        return

    tol = 1e-5
    assert float(np.max(np.abs(z_nb - z_pt.numpy()))) < tol
    assert float(np.max(np.abs(H_nb - H_pt.numpy()))) < tol
    for k in ("V_max", "r_prol", "r_death", "chi", "r_kill"):
        diff = float(np.max(np.abs(out_nb[k] - out_pt[k].numpy())))
        assert diff < tol, f"Equivalence violation for {k}: max_abs_diff={diff}"


# ==============================================================================
# Milestone 2 Tests: 2-Field Patankar-IMEX & Contact-Dependent iTME Simulator
# ==============================================================================


def _import_m2():
    from immune_tme_demo import tme_sim

    return tme_sim


def test_tme_sim_zero_divergence_ast_audit():
    tme_sim = _import_m2()
    forbidden = ("cell_type", "tau", "ct_idx", "cell_types")
    # Inspect all @njit / helper functions inside tme_sim for cell_type branching
    tree = ast.parse(Path(tme_sim.__file__).read_text(encoding="utf-8"))
    violations = []
    for fn_node in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        # Ignore config/init setup functions; enforce strictly on step/kernel functions
        if any(tok in fn_node.name for tok in ("step", "kernel", "force", "mech", "splat", "gather", "biology")):
            for sub in ast.walk(fn_node):
                if isinstance(sub, (ast.If, ast.IfExp)):
                    names = _collect_identifier_names(sub.test)
                    hit = names & set(forbidden)
                    if hit:
                        violations.append((fn_node.name, sub.lineno, sorted(hit), ast.unparse(sub.test)))
    assert not violations, f"tme_sim step/kernel functions branch on cell_type: {violations}"


@pytest.mark.parametrize("regime_name", ["hot_inflamed", "cold_excluded", "intervention"])
def test_tme_sim_conservation_and_positivity(regime_name: str):
    tme_sim = _import_m2()
    model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    model.eval()
    cfg = tme_sim.get_regime_config(regime_name, seed=0)

    res = tme_sim.run_tme_regime(regime_name, model, seed=0, n_steps=cfg.n_steps)
    assert res["regime"] == regime_name
    assert res["max_R_cons"] == pytest.approx(0.0, abs=0.0)
    assert res["min_c"] >= 0.0
    assert res["max_c"] <= cfg.c_ext + 1e-6
    assert res["min_q"] >= 0.0
    assert math.isfinite(res["max_z_abs"])

    st = res["final_state"]
    assert np.all(np.isfinite(st.c_grid))
    assert np.all(np.isfinite(st.q_grid))
    assert np.all((st.c_grid >= 0.0) & (st.c_grid <= cfg.c_ext + 1e-6))
    assert np.all(st.q_grid >= 0.0)
    assert float(np.max(st.q_grid)) > 0.0  # chemokine CXCL9/10 was secreted and diffused

    # Direct conservation helper sanity check
    cons = tme_sim.compute_tme_conservation(
        np.array([0.001, 0.002]),
        np.array([0.1, 0.2]),
        np.array([0.05, 0.1]),
        st.c_grid,
        st.q_grid,
        c_ext=cfg.c_ext,
    )
    assert cons["R_cons"] == 0.0


def test_tme_sim_regime_b_vs_c_identical_init_and_divergence():
    tme_sim = _import_m2()
    model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    model.eval()

    cfg_b = tme_sim.get_regime_config("cold_excluded", seed=3)
    cfg_c = tme_sim.get_regime_config("intervention", seed=3)
    assert cfg_c.intervention_step is not None and cfg_c.intervention_step >= 1

    sim_b = tme_sim.TMESimulator(cfg_b, model)
    sim_c = tme_sim.TMESimulator(cfg_c, model)

    st_b = sim_b.init_state(seed=3)
    st_c = sim_c.init_state(seed=3)

    # Exact identical initial conditions across Regime B and Regime C
    np.testing.assert_array_equal(st_b.x, st_c.x)
    np.testing.assert_array_equal(st_b.cell_type, st_c.cell_type)
    np.testing.assert_array_equal(st_b.w, st_c.w)
    np.testing.assert_array_equal(st_b.d, st_c.d)
    np.testing.assert_array_equal(st_b.c_grid, st_c.c_grid)
    np.testing.assert_array_equal(st_b.q_grid, st_c.q_grid)

    # Before intervention_step, trajectories match identically
    for _ in range(cfg_c.intervention_step):
        st_b, _ = sim_b.step(st_b)
        st_c, _ = sim_c.step(st_c)
        np.testing.assert_allclose(st_b.x, st_c.x, atol=1e-12)
        np.testing.assert_allclose(st_b.w, st_c.w, atol=1e-12)
        np.testing.assert_allclose(st_b.q_grid, st_c.q_grid, atol=1e-12)

    # After intervention_step, Regime C diverges sharply from Regime B
    for _ in range(cfg_b.n_steps - cfg_c.intervention_step):
        st_b, _ = sim_b.step(st_b)
        st_c, _ = sim_c.step(st_c)

    m_b = tme_sim.compute_tme_metrics(st_b)
    m_c = tme_sim.compute_tme_metrics(st_c)
    assert m_b["tumor_survival"] > m_c["tumor_survival"] + 0.15
    assert m_c["core_tcell_infiltration"] > m_b["core_tcell_infiltration"] + 0.15


def test_tme_sim_pytorch_vs_numba_consistency():
    tme_sim = _import_m2()
    model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    model.eval()

    cfg = tme_sim.get_regime_config("hot_inflamed", seed=1)
    sim_nb = tme_sim.TMESimulator(cfg, model, use_numba=True)
    sim_pt = tme_sim.TMESimulator(cfg, model, use_numba=False)

    st_nb = sim_nb.init_state(seed=1)
    st_pt = sim_pt.init_state(seed=1)

    for _ in range(5):
        st_nb, aux_nb = sim_nb.step(st_nb)
        st_pt, aux_pt = sim_pt.step(st_pt)
        assert aux_nb["R_cons"] == 0.0
        assert aux_pt["R_cons"] == 0.0

    np.testing.assert_allclose(st_nb.c_grid, st_pt.c_grid, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(st_nb.q_grid, st_pt.q_grid, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(st_nb.x, st_pt.x, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(st_nb.w, st_pt.w, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(st_nb.z, st_pt.z, atol=1e-4, rtol=1e-4)


def test_tme_sim_shared_802_regimes_statistical_separation():
    tme_sim = _import_m2()
    # Single shared 802-parameter FiLMTANCell evaluated across all 3 regimes
    shared_model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    shared_model.eval()
    assert count_parameters(shared_model) == 802

    seeds = [0, 1, 2, 3, 4, 5]
    surv = {r: [] for r in ("hot_inflamed", "cold_excluded", "intervention")}
    infil = {r: [] for r in ("hot_inflamed", "cold_excluded", "intervention")}

    for regime in surv:
        for s in seeds:
            res = tme_sim.run_tme_regime(regime, shared_model, seed=s)
            assert res["max_R_cons"] == 0.0
            assert res["min_c"] >= 0.0
            assert res["max_c"] <= 1.0 + 1e-6
            assert res["min_q"] >= 0.0
            surv[regime].append(float(res["final_metrics"]["tumor_survival"]))
            infil[regime].append(float(res["final_metrics"]["core_tcell_infiltration"]))

    # Effect sizes
    mean_s_hot = float(np.mean(surv["hot_inflamed"]))
    mean_s_cold = float(np.mean(surv["cold_excluded"]))
    mean_s_int = float(np.mean(surv["intervention"]))
    assert mean_s_cold > mean_s_hot + 0.25
    assert mean_s_cold > mean_s_int + 0.20

    mean_i_hot = float(np.mean(infil["hot_inflamed"]))
    mean_i_cold = float(np.mean(infil["cold_excluded"]))
    mean_i_int = float(np.mean(infil["intervention"]))
    assert mean_i_hot > mean_i_cold + 0.15
    assert mean_i_int > mean_i_cold + 0.15

    # Two-sided Welch's t-test and Mann-Whitney U test (p < 0.01)
    pairs = [
        (surv["cold_excluded"], surv["hot_inflamed"], "survival cold vs hot"),
        (surv["cold_excluded"], surv["intervention"], "survival cold vs intervention"),
        (infil["hot_inflamed"], infil["cold_excluded"], "infiltration hot vs cold"),
        (infil["intervention"], infil["cold_excluded"], "infiltration intervention vs cold"),
    ]
    for a, b, desc in pairs:
        welch_p = float(stats.ttest_ind(a, b, equal_var=False, alternative="two-sided").pvalue)
        mwu_p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        assert welch_p < 0.01, f"{desc} Welch p={welch_p}"
        assert mwu_p < 0.01, f"{desc} MWU p={mwu_p}"


def test_tme_sim_throughput_scaling():
    tme_sim = _import_m2()
    model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    model.eval()

    rows = tme_sim.benchmark_tme_throughput(model, ns=(1000, 5000, 10000), n_steps=5, G=64, seed=0)
    assert len(rows) == 3
    by_n = {int(r["N"]): r for r in rows}
    assert set(by_n.keys()) == {1000, 5000, 10000}

    for n_val, r in by_n.items():
        assert int(r["G"]) == 64
        assert r["ms_per_step"] > 0.0 and math.isfinite(r["ms_per_step"])
        assert r["cells_per_sec"] > 0.0 and math.isfinite(r["cells_per_sec"])
        assert r["max_R_cons"] == 0.0
        assert int(r["nan_count"]) == 0

    # Near-linear scaling check: 10k ms/step should be < 25x of 1k ms/step
    ratio = by_n[10000]["ms_per_step"] / max(by_n[1000]["ms_per_step"], 1e-6)
    assert ratio < 25.0


# ==============================================================================
# Milestone 3 Tests: Showcase Outputs (JSON, Figure, Report)
# ==============================================================================


def _reject_nonfinite_json_constant(val: str) -> None:
    raise ValueError(f"Non-standard JSON constant disallowed: {val!r}")


def test_m3_showcase_artifacts_and_strict_json():
    results_path = DEMO_DIR / "results_tme.json"
    fig_path = DEMO_DIR / "fig_immune_tme_regimes.png"
    report_path = DEMO_DIR / "IMMUNE_TME_REPORT.md"

    assert results_path.is_file(), f"Missing M3 artifact: {results_path}"
    assert fig_path.is_file(), f"Missing M3 artifact: {fig_path}"
    assert report_path.is_file(), f"Missing M3 artifact: {report_path}"

    raw_text = results_path.read_text(encoding="utf-8")
    data = json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)

    for key in ("model", "regimes", "statistical_separation", "throughput_benchmark"):
        assert key in data, f"Missing top-level JSON key: {key}"

    assert data["model"]["total_params"] == 802
    assert data["model"]["shared_backbone_params"] == 578
    assert data["model"]["film_params"] == 224
    assert data["model"]["fp32_bytes"] == 3208
    assert data["model"]["smem_128kb_pct"] < 2.5

    for regime in ("hot_inflamed", "cold_excluded", "intervention"):
        assert regime in data["regimes"]
        reg = data["regimes"][regime]
        assert reg["max_R_cons"] == 0.0
        assert reg["min_c"] >= 0.0
        assert reg["max_c"] <= 1.0 + 1e-6
        assert reg["min_q"] >= 0.0
        assert math.isfinite(reg["max_z_abs"])

    sep = data["statistical_separation"]
    assert sep["n_seeds"] == 6
    assert sep["cold_vs_hot_survival_diff"] > 0.25
    assert sep["cold_vs_hot_welch_p"] < 0.01
    assert sep["cold_vs_hot_mwu_p"] < 0.01
    assert sep["cold_vs_intervention_survival_diff"] > 0.20
    assert sep["cold_vs_intervention_welch_p"] < 0.01
    assert sep["cold_vs_intervention_mwu_p"] < 0.01
    assert sep["hot_vs_cold_infiltration_welch_p"] < 0.01
    assert sep["hot_vs_cold_infiltration_mwu_p"] < 0.01
    assert sep["intervention_vs_cold_infiltration_welch_p"] < 0.01
    assert sep["intervention_vs_cold_infiltration_mwu_p"] < 0.01

    bench_rows = data["throughput_benchmark"]
    bench_ns = {int(r["N"]) for r in bench_rows}
    assert 10000 in bench_ns
    for r in bench_rows:
        assert r["max_R_cons"] == 0.0
        assert int(r["nan_count"]) == 0

    # Verify non-empty valid PNG figure
    png_bytes = fig_path.read_bytes()
    assert len(png_bytes) > 10_000
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # Verify non-empty Markdown report covering all 3 regimes and parameter count
    report_text = report_path.read_text(encoding="utf-8")
    assert len(report_text) > 500
    assert "802" in report_text
    for token in ("hot_inflamed", "cold_excluded", "intervention"):
        assert token in report_text or token.replace("_", " ") in report_text.lower()
