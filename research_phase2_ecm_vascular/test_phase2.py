"""Black-box acceptance and regression tests for `research_phase2_ecm_vascular`.

Covers all four validation pillars from SPEC.md §5.4 and ORIGINAL_REQUEST.md:
  1. 3D 5-component Nematic Q-Tensor math, CIC splat/gather, and Lean 4
     `nematic_q_tensor_*` theorem witnesses.
  2. `ECMVascularTANCell` parameter budget (`692` params, `< 3.0 KB` FP32),
     strict `O(1)`-in-`W`, `exp_euler` unconditional `B_z` boundedness, physics
     locks, and `compute_phase2_conservation_residual` (`R_cons == 0.0`).
  3. 2D/3D Implicit Upwind ADR Patankar M-matrix solver, Lean 4
     `explicit_advection_cfl_breakdown` (`-80999.0` at `CFL = 81000.0`) and
     `implicit_upwind_advection_unconditional_positivity`, Zero-RHS fast path,
     Krylov/LU convergence vs RB-GS stall across `(Pe, CFL)`.
  4. Phase 2 deliverables (`results_phase2.json`, `fig_phase2_ecm_vascular.png`,
     `PHASE2_ECM_VASCULAR_REPORT.md`), statistical separation gates, zero
     absolute Windows user paths, bytecode isolation, and git workspace audit.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch

PHASE2_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE2_DIR.parent
SRC_DIR = REPO_ROOT / "src"

for _p in (str(PHASE2_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from advection_solver import (
    AdvectionSolveResult,
    assemble_adr_m_matrix,
    benchmark_peclet_cfl_sweep,
    demonstrate_explicit_cfl_breakdown,
    explicit_upwind_1d_step,
    run_explicit_upwind_rollout,
    solve_adr_implicit_upwind,
    verify_m_matrix_properties,
)
from ecm_q_tensor import (
    DEFAULT_ALPHA_GUID_CAP,
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_ECM_DEP_CAP,
    DEFAULT_R_MMP_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_MAX_CAP,
    ECMVascularTANCell,
    compare_naive_vector_vs_q_tensor,
    compute_mobility_tensor,
    compute_order_and_director,
    compute_phase2_conservation_residual,
    gather_ecm_q_tensor_3d,
    q5_to_matrix,
    splat_ecm_q_tensor_3d,
    unit_vec_to_q5,
)
from tan_tissue.trust_diagnostics import compute_latent_bound_Bz

RESULTS_JSON = PHASE2_DIR / "results_phase2.json"
FIGURE_PNG = PHASE2_DIR / "fig_phase2_ecm_vascular.png"
REPORT_MD = PHASE2_DIR / "PHASE2_ECM_VASCULAR_REPORT.md"
RUN_SCRIPT = PHASE2_DIR / "run_phase2_experiments.py"

# Pre-existing repository dirty baseline outside `research_phase2_ecm_vascular/`
# captured prior to Phase 2 test execution so workspace isolation catches any new
# or unintended external modifications without false positives.
PRE_EXISTING_DIRTY_PATHS = frozenset(
    {
        "CHANGELOG.md",
        "LICENSE",
        "README.md",
        "assets/hero_overview.png",
        "assets/spheroid_healing_demo.gif",
        "demo_web/export_weights.py",
        "demo_web/index.html",
        "demo_web/ref_step_fixture.json",
        "demo_web/tan_engine.js",
        "demo_web/test_web_equivalence.py",
        "demo_web/weights_m3_578.json",
        "experiments_extended/EXTENDED_REPORT.md",
        "experiments_extended/exp_e1_3d_spheroid.py",
        "experiments_extended/exp_e2_pmin_identifiability.py",
        "experiments_extended/exp_e3_closed_loop_control.py",
        "experiments_extended/fig_e1_3d_spheroid.png",
        "experiments_extended/fig_e2_pmin_ablation.png",
        "experiments_extended/fig_e3_closed_loop_control.png",
        "experiments_extended/results_extended.json",
        "experiments_extended/run_all_extended.py",
        "experiments_extended/test_extended.py",
        "formal_lean4/AllTheorems.lean",
        "formal_lean4/AntiRewardHacking.lean",
        "formal_lean4/BiologicalControlAnd3D.lean",
        "formal_lean4/CoupledAndScaling.lean",
        "formal_lean4/DynamicsStability.lean",
        "formal_lean4/Expressivity.lean",
        "formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json",
        "formal_lean4/Identifiability.lean",
        "formal_lean4/MoriZwanzig.lean",
        "formal_lean4/NumericalRefinement.lean",
        "formal_lean4/PDESolver.lean",
        "formal_lean4/README.md",
        "formal_lean4/verify_all_lean.ps1",
        "immune_tme_demo/IMMUNE_TME_REPORT.md",
        "immune_tme_demo/__init__.py",
        "immune_tme_demo/fig_immune_tme_regimes.png",
        "immune_tme_demo/film_tan_model.py",
        "immune_tme_demo/results_tme.json",
        "immune_tme_demo/run_tme_showcase.py",
        "immune_tme_demo/test_immune_tme.py",
        "immune_tme_demo/tme_sim.py",
        "paper/build_pdf.ps1",
        "paper/figures/fig01_architecture_and_mz.pdf",
        "paper/figures/fig01_architecture_and_mz.png",
        "paper/figures/fig02_step1_ablation.pdf",
        "paper/figures/fig02_step1_ablation.png",
        "paper/figures/fig03_step2_generalization.pdf",
        "paper/figures/fig03_step2_generalization.png",
        "paper/figures/fig04_step3_browning.pdf",
        "paper/figures/fig04_step3_browning.png",
        "paper/figures/fig05_theory_stability_w1.pdf",
        "paper/figures/fig05_theory_stability_w1.png",
        "paper/figures/fig06_scaling_roofline_roadmap.pdf",
        "paper/figures/fig06_scaling_roofline_roadmap.png",
        "paper/generate_paper_figures.py",
        "paper/main.aux",
        "paper/main.bbl",
        "paper/main.blg",
        "paper/main.log",
        "paper/main.out",
        "paper/main.pdf",
        "paper/main.tex",
        "paper/qa_paper.py",
        "paper/references.bib",
        "paper/sections/00_abstract.tex",
        "paper/sections/01_intro.tex",
        "paper/sections/02_formulation.tex",
        "paper/sections/03_theory_lean4.tex",
        "paper/sections/04_experiments.tex",
        "paper/sections/05_redteam_limitations.tex",
        "paper/sections/06_conclusion.tex",
        "paper/sections/appendix.tex",
        "pyproject.toml",
        "release_bundle/CITATION.cff",
        "release_bundle/CONTRIBUTING.md",
        "release_bundle/RELEASE_AUDIT_MANIFEST.json",
        "release_bundle/RELEASE_CHECKLIST.md",
        "release_bundle/REPRODUCIBILITY.md",
        "release_bundle/audit_release_integrity.py",
        "release_bundle/ci.yml",
        "release_bundle/zenodo_metadata.json",
        "research_phase1b_metabolism/__init__.py",
        "research_phase1b_metabolism/metabolic_pk_model.py",
        "src/tan_tissue/__init__.py",
        "src/tan_tissue/cli.py",
        "src/tan_tissue/config.py",
        "src/tan_tissue/gpu_kernels.py",
        "src/tan_tissue/hard_rollout.py",
        "src/tan_tissue/models.py",
        "src/tan_tissue/soft_sim.py",
        "src/tan_tissue/trust_diagnostics.py",
        "studio_sdk/__init__.py",
        "studio_sdk/backend_3d.py",
        "studio_sdk/exporters.py",
        "studio_sdk/presets.py",
        "studio_sdk/presets/immune_tme_cold_to_hot.json",
        "studio_sdk/presets/monolayer_scratch_pc3.json",
        "studio_sdk/presets/pulsed_chemo_trust_gated.json",
        "studio_sdk/presets/spheroid_2d_healing.json",
        "studio_sdk/presets/spheroid_3d_compact.json",
        "studio_sdk/scenario.py",
        "tests/test_cli_and_diagnostics.py",
        "tests/test_formal_conformance.py",
        "wave2_pipeline/prompts/r1_lane2_phase2_ecm_vascular.txt",
        "wave2_pipeline/prompts/r1_lane3_studio_sdk.txt",
        "wave2_pipeline/prompts/r1_lane4_phase1b_metabolism.txt",
        "wave2_pipeline/prompts/r1_lane5_web_lab.txt",
        "wave2_pipeline/prompts/w1_t1_lean_expr_mz.txt",
        "wave2_pipeline/prompts/w1_t2_lean_pde.txt",
        "wave2_pipeline/prompts/w1_t3_lean_stability.txt",
        "wave2_pipeline/prompts/w1_t4_lean_id_arh.txt",
        "wave2_pipeline/prompts/w1_t5_opensource_sim.txt",
        "wave2_pipeline/prompts/w1_t6_paper_latex.txt",
        "wave2_pipeline/prompts/w2_t1_lean_coupled_scaling.txt",
        "wave2_pipeline/prompts/w2_t2_lean_control_3d.txt",
        "wave2_pipeline/prompts/w2_t3_extended_3d_pmin_rl.txt",
        "wave2_pipeline/prompts/w2_t4_interactive_web_demo.txt",
        "wave2_pipeline/prompts/w2_t5_heterogeneous_immune_tme.txt",
        "wave2_pipeline/prompts/w2_t6_wetlab_multi_benchmark.txt",
        "wave2_pipeline/prompts/w3_resume_ext.txt",
        "wave2_pipeline/prompts/w3_resume_release.txt",
        "wave2_pipeline/prompts/w3_resume_wetlab.txt",
        "wave2_pipeline/prompts/w3_t1_lean_numerical_refinement.txt",
        "wave2_pipeline/prompts/w3_t2_lean_unified_build.txt",
        "wave2_pipeline/prompts/w3_t3_release_governance.txt",
        "web_lab/README.md",
        "web_lab/export_all_weights.py",
        "web_lab/ref_fixtures.json",
        "web_lab/tan_lab_engine.js",
        "web_lab/test_web_lab.py",
        "web_lab/weights_bundle.json",
        "wetlab_extra/WETLAB_EXTRA_REPORT.md",
        "wetlab_extra/data_real/Data/10000_A2/PC3_10000_A2_12h.csv",
        "wetlab_extra/data_real/Data/10000_A2/PC3_10000_A2_30h.csv",
        "wetlab_extra/data_real/Data/10000_A2/PC3_10000_A2_48h.csv",
        "wetlab_extra/data_real/Data/10000_H1/PC3_10000_H1_12h.csv",
        "wetlab_extra/data_real/Data/10000_H1/PC3_10000_H1_30h.csv",
        "wetlab_extra/data_real/Data/10000_H1/PC3_10000_H1_48h.csv",
        "wetlab_extra/data_real/Data/10000_H2/PC3_10000_H2_12h.csv",
        "wetlab_extra/data_real/Data/10000_H2/PC3_10000_H2_30h.csv",
        "wetlab_extra/data_real/Data/10000_H2/PC3_10000_H2_48h.csv",
        "wetlab_extra/data_real/Data/12000_D2/PC3_12000_D2_12h.csv",
        "wetlab_extra/data_real/Data/12000_D2/PC3_12000_D2_30h.csv",
        "wetlab_extra/data_real/Data/12000_D2/PC3_12000_D2_48h.csv",
        "wetlab_extra/data_real/Data/12000_F3/PC3_12000_F3_12h.csv",
        "wetlab_extra/data_real/Data/12000_F3/PC3_12000_F3_30h.csv",
        "wetlab_extra/data_real/Data/12000_F3/PC3_12000_F3_48h.csv",
        "wetlab_extra/data_real/Data/12000_H3/PC3_12000_H3_12h.csv",
        "wetlab_extra/data_real/Data/12000_H3/PC3_12000_H3_30h.csv",
        "wetlab_extra/data_real/Data/12000_H3/PC3_12000_H3_48h.csv",
        "wetlab_extra/data_real/Data/8000_E2/PC3_8000_E2_12h.csv",
        "wetlab_extra/data_real/Data/8000_E2/PC3_8000_E2_30h.csv",
        "wetlab_extra/data_real/Data/8000_E2/PC3_8000_E2_48h.csv",
        "wetlab_extra/data_real/Data/8000_F2/PC3_8000_F2_12h.csv",
        "wetlab_extra/data_real/Data/8000_F2/PC3_8000_F2_30h.csv",
        "wetlab_extra/data_real/Data/8000_F2/PC3_8000_F2_48h.csv",
        "wetlab_extra/data_real/Data/8000_G2/PC3_8000_G2_12h.csv",
        "wetlab_extra/data_real/Data/8000_G2/PC3_8000_G2_30h.csv",
        "wetlab_extra/data_real/Data/8000_G2/PC3_8000_G2_48h.csv",
        "wetlab_extra/data_real/README.md",
        "wetlab_extra/data_real/manifest.json",
        "wetlab_extra/fast_soft_sim.py",
        "wetlab_extra/fig_wetlab_scratch.png",
        "wetlab_extra/load_scratch_data.py",
        "wetlab_extra/results_wetlab_extra.json",
        "wetlab_extra/run_wetlab_scratch.py",
        "wetlab_extra/scratch_observables.py",
        "wetlab_extra/test_wetlab_extra.py",
    }
)

READONLY_SOURCE_SHA256_PREFIXES = {
    "src/tan_tissue/models.py": "fda798597bf8562c",
    "src/tan_tissue/trust_diagnostics.py": "6216d56d94820101",
    "src/tan_tissue/__init__.py": "1406a0fb62cec27a",
    "formal_lean4/BiologicalControlAnd3D.lean": "572102c1bca4dabd",
    "formal_lean4/PDESolver.lean": "673d48d902f73ba7",
    "pyproject.toml": "78b4ee15328d3f45",
}


def _load_strict_json(path: Path) -> Any:
    assert path.exists(), f"Missing JSON file: {path}"
    raw_text = path.read_text(encoding="utf-8")

    def _reject_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    data = json.loads(raw_text, parse_constant=_reject_nonfinite)
    # Re-serialize with allow_nan=False and check recursive finiteness
    json.dumps(data, allow_nan=False)
    _assert_recursive_finite(data, loc="root")
    return data


def _assert_recursive_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite numeric value at {loc}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_recursive_finite(v, f"{loc}[{idx}]")


def _assert_has_keys(mapping: dict[str, Any], keys: tuple[str, ...], loc: str) -> None:
    missing = [k for k in keys if k not in mapping]
    assert not missing, f"Missing keys at {loc}: {missing}"


def _assert_no_abs_windows_user_paths(text: str, label: str) -> None:
    abs_patterns = (
        re.compile(r"[A-Za-z]:\\"),
        re.compile(r"[A-Za-z]:/"),
        re.compile(r"(?:^|[\s\"'(\[])\\\\Users\\\\", re.IGNORECASE),
        re.compile(r"\\Users\\", re.IGNORECASE),
        re.compile(r"/Users/", re.IGNORECASE),
    )
    for pat in abs_patterns:
        match = pat.search(text)
        assert match is None, (
            f"Forbidden absolute/user path pattern {pat.pattern!r} found in {label}: "
            f"{text[max(0, match.start() - 20):match.end() + 40]!r}"
        )


# ==============================================================================
# Section 1: 3D Nematic Q-Tensor Unit & Lean 4 Theorem Witness Tests
# ==============================================================================


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
def test_q_tensor_symmetry_tracelessness_and_antiparallel_invariance(
    backend: str, dtype_name: str
) -> None:
    rng = np.random.default_rng(123)
    vecs = rng.normal(size=(24, 3))
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    # Include canonical basis directions explicitly
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    vecs = np.vstack([basis, vecs])

    np_dtype = np.float64 if dtype_name == "float64" else np.float32
    tr_tol = 1e-12 if dtype_name == "float64" else 1e-6

    if backend == "numpy":
        n_pos = vecs.astype(np_dtype)
        n_neg = (-vecs).astype(np_dtype)
        q5_pos = unit_vec_to_q5(n_pos)
        q5_neg = unit_vec_to_q5(n_neg)
        assert isinstance(q5_pos, np.ndarray) and q5_pos.dtype == np_dtype
        assert q5_pos.shape == (vecs.shape[0], 5)
        np.testing.assert_allclose(q5_pos, q5_neg, atol=tr_tol, rtol=0.0)

        Q_pos = q5_to_matrix(q5_pos)
        Q_neg = q5_to_matrix(q5_neg)
        assert isinstance(Q_pos, np.ndarray) and Q_pos.dtype == np_dtype
        assert Q_pos.shape == (vecs.shape[0], 3, 3)

        # Symmetry Q = Q^T
        np.testing.assert_allclose(Q_pos, np.swapaxes(Q_pos, -1, -2), atol=0.0, rtol=0.0)
        # Tracelessness |Tr(Q)| < tol
        traces = np.abs(Q_pos[:, 0, 0] + Q_pos[:, 1, 1] + Q_pos[:, 2, 2])
        assert float(np.max(traces)) < tr_tol
        # Antiparallel invariance Q(-n) = Q(n) and Q(n) != 0 for unit n
        np.testing.assert_allclose(Q_pos, Q_neg, atol=tr_tol, rtol=0.0)
        norms = np.linalg.norm(Q_pos, axis=(-2, -1))
        assert float(np.min(norms)) > 0.5
    else:
        t_dtype = torch.float64 if dtype_name == "float64" else torch.float32
        n_pos = torch.tensor(vecs, dtype=t_dtype)
        n_neg = -n_pos
        q5_pos = unit_vec_to_q5(n_pos)
        q5_neg = unit_vec_to_q5(n_neg)
        assert isinstance(q5_pos, torch.Tensor) and q5_pos.dtype == t_dtype
        assert q5_pos.shape == (vecs.shape[0], 5)
        torch.testing.assert_close(q5_pos, q5_neg, atol=tr_tol, rtol=0.0)

        Q_pos = q5_to_matrix(q5_pos)
        Q_neg = q5_to_matrix(q5_neg)
        assert isinstance(Q_pos, torch.Tensor) and Q_pos.dtype == t_dtype
        assert Q_pos.shape == (vecs.shape[0], 3, 3)
        torch.testing.assert_close(Q_pos, Q_pos.transpose(-1, -2), atol=0.0, rtol=0.0)
        traces = torch.abs(Q_pos[:, 0, 0] + Q_pos[:, 1, 1] + Q_pos[:, 2, 2])
        assert float(torch.max(traces)) < tr_tol
        torch.testing.assert_close(Q_pos, Q_neg, atol=tr_tol, rtol=0.0)
        norms = torch.linalg.matrix_norm(Q_pos)
        assert float(torch.min(norms)) > 0.5


def test_q_tensor_five_component_uniqueness_and_order_director() -> None:
    """Matches Lean 4 `nematic_q_tensor_five_independent_components` and eigensystem."""
    rng = np.random.default_rng(7)
    q5_a = rng.normal(scale=0.3, size=(16, 5)).astype(np.float64)
    Q_a = q5_to_matrix(q5_a)
    # Re-extract the 5 components from Q_a and verify round-trip uniqueness
    q5_roundtrip = np.stack(
        [Q_a[:, 0, 0], Q_a[:, 1, 1], Q_a[:, 0, 1], Q_a[:, 0, 2], Q_a[:, 1, 2]],
        axis=-1,
    )
    np.testing.assert_allclose(q5_roundtrip, q5_a, atol=1e-14, rtol=0.0)
    # Distinct q5 tuples produce distinct 3x3 matrices
    q5_b = q5_a.copy()
    q5_b[:, 4] += 1e-4
    Q_b = q5_to_matrix(q5_b)
    assert float(np.min(np.linalg.norm(Q_a - Q_b, axis=(-2, -1)))) > 1e-4

    # Aligned axis director & order recovery on both numpy and torch
    axis = np.array([[0.3, -0.4, math.sqrt(1.0 - 0.09 - 0.16)]], dtype=np.float64)
    q5_u = unit_vec_to_q5(axis)
    s_np, e_np = compute_order_and_director(q5_u)
    assert float(s_np[0]) == pytest.approx(1.0, abs=1e-12)
    assert abs(float(e_np[0] @ axis[0])) == pytest.approx(1.0, abs=1e-12)

    s_t, e_t = compute_order_and_director(torch.tensor(q5_u, dtype=torch.float64))
    assert float(s_t[0]) == pytest.approx(1.0, abs=1e-12)
    assert abs(float(e_t[0].numpy() @ axis[0])) == pytest.approx(1.0, abs=1e-12)

    # Zero / isotropic tensor gives S_ecm == 0 and unit-norm fallback director
    q5_zero = np.zeros((3, 5), dtype=np.float64)
    s_zero, e_zero = compute_order_and_director(q5_zero)
    np.testing.assert_allclose(s_zero, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(e_zero, axis=-1), 1.0, atol=1e-12)


def test_naive_vector_cancellation_vs_q_tensor_exact_recovery() -> None:
    """Proves antiparallel bundles cancel under naive vectors (< 1e-12) but recover S=1 in Q."""
    rng = np.random.default_rng(2026)
    M = 200
    base_pos = rng.uniform(-0.7, 0.7, size=(M, 3))
    fiber_pos = np.vstack([base_pos, base_pos])
    ref_axis = np.array([1.0, 2.0, -1.5], dtype=np.float64)
    ref_axis /= np.linalg.norm(ref_axis)
    fiber_dir = np.vstack(
        [np.tile(ref_axis, (M, 1)), np.tile(-ref_axis, (M, 1))]
    )
    fiber_rho = np.ones(2 * M, dtype=np.float64) * 2.5

    stats = compare_naive_vector_vs_q_tensor(
        fiber_pos=fiber_pos,
        fiber_dir=fiber_dir,
        fiber_rho=fiber_rho,
        G=16,
        L=1.0,
        ref_axis=ref_axis,
    )
    assert stats["occupied_voxels"] > 0
    assert stats["naive_vector_norm_max"] < 1e-12
    assert stats["naive_vector_norm_mean"] < 1e-12
    assert stats["q_tensor_S_ecm_mean"] == pytest.approx(1.0, abs=1e-12)
    assert stats["q_tensor_S_ecm_max"] == pytest.approx(1.0, abs=1e-12)
    assert stats["director_alignment"] >= 1.0 - 1e-12
    assert stats["q_tensor_trace_abs_max"] < 1e-12


def test_cic_3d_splat_gather_mass_conservation_and_spd_mobility() -> None:
    rng = np.random.default_rng(99)
    G = 14
    L = 1.0
    dx = (2.0 * L) / (G - 1)
    dV = dx**3

    M = 300
    fiber_pos = rng.uniform(-0.9, 0.9, size=(M, 3))
    fiber_dir = rng.normal(size=(M, 3))
    fiber_dir /= np.linalg.norm(fiber_dir, axis=-1, keepdims=True)
    fiber_rho = rng.uniform(0.5, 4.0, size=(M,))

    rho_ecm, q5_grid = splat_ecm_q_tensor_3d(fiber_pos, fiber_dir, fiber_rho, G=G, L=L)
    assert rho_ecm.shape == (G, G, G)
    assert q5_grid.shape == (5, G, G, G)
    assert float(np.min(rho_ecm)) >= 0.0

    # Exact mass conservation: sum(rho_ecm * dV) == sum(fiber_rho)
    total_splatted_mass = float(np.sum(rho_ecm) * dV)
    total_input_mass = float(np.sum(fiber_rho))
    assert total_splatted_mass == pytest.approx(total_input_mass, rel=1e-12, abs=1e-12)

    # Gather round-trip shapes and bounds
    cell_pos = rng.uniform(-0.8, 0.8, size=(40, 3))
    rho_cell, q5_cell, S_cell, e_cell = gather_ecm_q_tensor_3d(cell_pos, rho_ecm, q5_grid, L=L)
    assert rho_cell.shape == (40,)
    assert q5_cell.shape == (40, 5)
    assert S_cell.shape == (40,)
    assert e_cell.shape == (40, 3)
    assert np.all(rho_cell >= 0.0)
    assert np.all((S_cell >= 0.0) & (S_cell <= 1.0 + 1e-12))
    np.testing.assert_allclose(np.linalg.norm(e_cell, axis=-1), 1.0, atol=1e-12)

    # Mobility tensor M_guid = I + alpha_guid * Q is strictly SPD for alpha_guid in [0, 2.0]
    alphas = np.linspace(0.0, DEFAULT_ALPHA_GUID_CAP, 40)
    M_np = compute_mobility_tensor(q5_cell, alphas)
    assert isinstance(M_np, np.ndarray) and M_np.shape == (40, 3, 3)
    np.testing.assert_allclose(M_np, np.swapaxes(M_np, -1, -2), atol=1e-12)
    evals = np.linalg.eigvalsh(M_np)
    assert float(np.min(evals)) > 1.0 / 3.0 - 1e-6

    # Torch compatibility and cap clamping / invalid cap rejection
    M_t = compute_mobility_tensor(
        torch.tensor(q5_cell, dtype=torch.float64),
        torch.full((40,), 5.0, dtype=torch.float64),
    )
    assert isinstance(M_t, torch.Tensor)
    assert float(torch.min(torch.linalg.eigvalsh(M_t))) >= 1.0 / 3.0 - 1e-6

    with pytest.raises(ValueError):
        compute_mobility_tensor(q5_cell, 1.0, alpha_guid_cap=3.0)


# ==============================================================================
# Section 2: ECMVascularTANCell Architecture, Parameter Budget & Conservation
# ==============================================================================


def test_ecm_vascular_tan_cell_parameter_budget_and_o1_in_w() -> None:
    model = ECMVascularTANCell()
    breakdown = model.parameter_breakdown()
    assert breakdown["total"] == 692
    assert 600 <= breakdown["total"] <= 750
    assert breakdown["fp32_bytes"] == 692 * 4
    assert breakdown["fp32_bytes"] < 3072
    assert breakdown["fp32_kb"] < 3.0
    assert (
        breakdown["eps_raw"]
        + breakdown["temporal_attention"]
        + breakdown["surprise_W_s"]
        + breakdown["latent_ode"]
        + breakdown["readout_head"]
        == 692
    )

    # Strict O(1)-in-W across W in {2, 5, 12}
    class _Cfg:
        def __init__(self, W: int) -> None:
            self.W = W

    models_by_w = {W: ECMVascularTANCell(cfg=_Cfg(W), seed=42) for W in (2, 5, 12)}
    ref_sd = models_by_w[5].state_dict()
    for W, m in models_by_w.items():
        assert m.parameter_breakdown()["total"] == 692
        sd = m.state_dict()
        assert list(sd.keys()) == list(ref_sd.keys())
        for k in ref_sd:
            assert sd[k].shape == ref_sd[k].shape

        # Forward execution with matching window size W
        u = torch.full((6, 7), 0.5, dtype=torch.float32)
        z = torch.zeros((6, 4), dtype=torch.float32)
        H = torch.full((6, W, 7), 0.4, dtype=torch.float32)
        z_next, H_next, out = m(u, z, H, dt=0.25)
        assert z_next.shape == (6, 4)
        assert H_next.shape == (6, W, 7)
        assert set(out.keys()) == {
            "V_max",
            "r_prol",
            "r_death",
            "chi",
            "alpha_guid",
            "r_mmp",
            "r_ecm_dep",
        }
        for v in out.values():
            assert v.shape == (6,)
            assert torch.all(torch.isfinite(v))


def test_ecm_vascular_tan_cell_exp_euler_boundedness_and_physics_locks() -> None:
    model = ECMVascularTANCell(latent_integrator="exp_euler", seed=42)
    bz_model = model.compute_latent_bound_Bz()
    bz_diag = compute_latent_bound_Bz(model)
    assert bz_diag is not None
    assert bz_model == pytest.approx(float(bz_diag), rel=1e-12, abs=1e-12)
    assert bz_model > 0.0

    # Extreme sensory inputs and large dt=10.0 still keep ||z||_inf <= B_z
    N = 16
    z = torch.zeros((N, 4), dtype=torch.float32)
    H = torch.zeros((N, 5, 7), dtype=torch.float32)
    with torch.no_grad():
        for step in range(25):
            sign = 1.0 if step % 2 == 0 else -1.0
            u = torch.full((N, 7), 100.0 * sign, dtype=torch.float32)
            z, H, out = model.forward_step(u, z, H, dt=10.0)
            assert torch.all(torch.isfinite(z))
            assert float(torch.max(torch.abs(z))) <= bz_model + 1e-6

            # Physics locks on all 7 outputs
            assert float(torch.min(out["V_max"])) >= 0.0
            assert float(torch.max(out["V_max"])) <= DEFAULT_V_MAX_CAP + 1e-7
            assert float(torch.min(out["r_prol"])) >= 0.0
            assert float(torch.max(out["r_prol"])) <= DEFAULT_R_PROL_CAP + 1e-7
            assert float(torch.min(out["r_death"])) >= 0.0
            assert float(torch.max(out["r_death"])) <= DEFAULT_R_DEATH_CAP + 1e-7
            assert float(torch.max(torch.abs(out["chi"]))) <= DEFAULT_CHI_CAP + 1e-7
            assert float(torch.min(out["alpha_guid"])) >= 0.0
            assert float(torch.max(out["alpha_guid"])) <= DEFAULT_ALPHA_GUID_CAP + 1e-7
            assert float(torch.min(out["r_mmp"])) >= 0.0
            assert float(torch.max(out["r_mmp"])) <= DEFAULT_R_MMP_CAP + 1e-7
            assert float(torch.min(out["r_ecm_dep"])) >= 0.0
            assert float(torch.max(out["r_ecm_dep"])) <= DEFAULT_R_ECM_DEP_CAP + 1e-7


def test_phase2_conservation_residual_zero_and_tamper_detection() -> None:
    model = ECMVascularTANCell(seed=42)
    N = 10
    u = torch.tensor(
        [[0.8, 0.1, 0.3, 0.2, 1.5, 0.9, 1.0]] * N,
        dtype=torch.float32,
    )
    z = torch.zeros((N, 4), dtype=torch.float32)
    H = u.unsqueeze(1).repeat(1, 5, 1)
    _, _, out = model(u, z, H, dt=0.25)

    q5 = np.tile(unit_vec_to_q5(np.array([1.0, 0.0, 0.0])), (N, 1))
    s_ecm, _ = compute_order_and_director(q5)
    c_grid = np.linspace(0.0, 1.0, 64).reshape(4, 4, 4)
    rho_ecm = np.full((4, 4, 4), 2.0, dtype=np.float64)

    # Valid physics-locked step with p_grid=None -> R_cons == 0.0
    res_ok = compute_phase2_conservation_residual(
        out["V_max"],
        out["r_prol"],
        out["r_death"],
        c_grid,
        c_max_bound=1.0,
        p_grid=None,
        alpha_guid=out["alpha_guid"],
        r_mmp=out["r_mmp"],
        r_ecm_dep=out["r_ecm_dep"],
        rho_ecm=rho_ecm,
        S_ecm=s_ecm,
        q5_or_mat=q5,
    )
    assert res_ok["R_cons"] == 0.0
    assert res_ok["drug_excess"] == 0.0

    # Tampering each invariant must trigger R_cons > 0.0
    res_neg_c = compute_phase2_conservation_residual(
        out["V_max"], out["r_prol"], out["r_death"], np.array([-0.05, 0.5]), 1.0
    )
    assert res_neg_c["R_cons"] > 0.0 and res_neg_c["positivity_violation"] > 0.0

    res_excess_c = compute_phase2_conservation_residual(
        out["V_max"], out["r_prol"], out["r_death"], np.array([0.5, 1.2]), 1.0
    )
    assert res_excess_c["R_cons"] > 0.0 and res_excess_c["nutrient_excess"] > 0.0

    res_neg_ecm = compute_phase2_conservation_residual(
        out["V_max"], out["r_prol"], out["r_death"], c_grid, 1.0, rho_ecm=np.array([-0.1, 1.0])
    )
    assert res_neg_ecm["R_cons"] > 0.0 and res_neg_ecm["ecm_neg_density_frac"] > 0.0

    bad_Q = np.eye(3)[None, :, :]  # trace = 3.0 != 0
    res_trace = compute_phase2_conservation_residual(
        out["V_max"], out["r_prol"], out["r_death"], c_grid, 1.0, q5_or_mat=bad_Q
    )
    assert res_trace["R_cons"] > 0.0 and res_trace["q_trace_excess"] > 0.0

    res_nan = compute_phase2_conservation_residual(
        out["V_max"], out["r_prol"], out["r_death"], np.array([np.nan, 0.5]), 1.0
    )
    assert res_nan["R_cons"] > 0.0 and res_nan["nonfinite_violation"] > 0.0


# ==============================================================================
# Section 3: Advection Solver & Lean 4 CFL Breakdown Tests
# ==============================================================================


def test_explicit_cfl_breakdown_lean4_witness_and_rollout() -> None:
    """Matches Lean 4 `explicit_advection_cfl_breakdown` exact witness."""
    step_val = explicit_upwind_1d_step(81000.0, 1.0, 0.0)
    assert step_val == -80999.0

    witness = demonstrate_explicit_cfl_breakdown(U=300.0, dt_sub=5400.0, dx=20.0, c_curr=1.0, c_up=0.0)
    assert witness["cfl_adv"] == pytest.approx(81000.0, rel=0.0, abs=1e-12)
    assert witness["explicit_one_step_c_next"] == pytest.approx(-80999.0, rel=0.0, abs=1e-12)
    assert witness["went_negative"] is True
    assert witness["lean4_witness_verified"] is True

    # Multi-step explicit rollout logs finite breakdown without NaN/Inf leakage:
    # Case A: c_curr=1.0 with zero inflow (c_up=0.0) breaks negative on step 1
    c0 = np.ones((16, 16), dtype=np.float64)
    rollout_step1 = run_explicit_upwind_rollout(
        c_prev=c0,
        u=(300.0, 0.0),
        D=0.0,
        kappa=0.0,
        gamma=0.0,
        c_ext=0.0,
        dt=5400.0,
        dx=20.0,
        steps=4,
        bc_values={"x_min": 0.0},
    )
    assert rollout_step1["cfl_adv_max"] == pytest.approx(81000.0, rel=1e-12)
    assert rollout_step1["went_negative"] is True
    assert rollout_step1["first_negative_step"] == 1
    assert rollout_step1["last_finite_c_min"] < 0.0
    assert math.isfinite(rollout_step1["last_finite_c_min"])
    assert math.isfinite(rollout_step1["last_finite_c_max"])

    # Case B: lobule inflow c_ext=1.0 with sink also turns negative/explodes in few steps
    rollout_lob = run_explicit_upwind_rollout(
        c_prev=c0,
        u=(300.0, 0.0),
        D=1e-3,
        kappa=1e-5,
        gamma=0.0,
        c_ext=1.0,
        dt=5400.0,
        dx=20.0,
        steps=6,
    )
    assert rollout_lob["cfl_adv_max"] == pytest.approx(81000.0, rel=1e-12)
    assert rollout_lob["went_negative"] is True
    assert rollout_lob["first_negative_step"] >= 1
    assert math.isfinite(rollout_lob["last_finite_c_min"])
    assert math.isfinite(rollout_lob["last_finite_c_max"])


@pytest.mark.parametrize("shape", [(12, 10), (6, 6, 6)])
def test_adr_2d_3d_m_matrix_properties_and_zero_rhs_fast_path(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(17)
    ndim = len(shape)
    c_prev = np.zeros(shape, dtype=np.float64)
    # Non-uniform velocity with positive and negative components
    u = tuple(rng.uniform(-4.0, 8.0, size=shape) for _ in range(ndim))
    D = rng.uniform(0.01, 0.2, size=shape)
    kappa = rng.uniform(0.0, 0.5, size=shape)
    gamma = rng.uniform(0.0, 0.3, size=shape)

    M, b = assemble_adr_m_matrix(
        c_prev=c_prev,
        u=u,
        D=D,
        kappa=kappa,
        gamma=gamma,
        c_ext=1.0,
        dt=0.5,
        dx=0.1,
    )
    assert M.shape == (int(np.prod(shape)), int(np.prod(shape)))
    assert b.shape == (int(np.prod(shape)),)
    props = verify_m_matrix_properties(M)
    assert props["is_m_matrix"] is True
    assert props["min_diag"] >= 1.0 - 1e-12
    assert props["max_offdiag"] <= 0.0
    assert props["min_row_margin"] >= 1.0 - 1e-12

    # Zero-RHS fast path (c_prev = 0, c_ext = 0, dirichlet bc = 0)
    res_zero = solve_adr_implicit_upwind(
        c_prev=np.zeros(shape, dtype=np.float64),
        u=u,
        D=D,
        kappa=kappa,
        gamma=gamma,
        c_ext=0.0,
        dt=10.0,
        dx=0.1,
        bc_values={"x_min": 0.0},
    )
    assert isinstance(res_zero, AdvectionSolveResult)
    assert res_zero.iterations == 0
    assert res_zero.converged is True
    assert res_zero.box_invariant is True
    assert res_zero.rel_residual == 0.0
    assert res_zero.abs_residual == 0.0
    assert res_zero.c_min == 0.0 and res_zero.c_max == 0.0
    np.testing.assert_array_equal(res_zero.c_next, 0.0)


def test_implicit_upwind_unconditional_positivity_3d_extreme_cfl() -> None:
    """Verifies Lean 4 `implicit_upwind_advection_unconditional_positivity` in 3D at CFL=81,000."""
    G = 8
    dx = 20.0
    U = 300.0
    dt = 5400.0  # CFL_adv = 81,000
    L_dom = (G - 1) * dx
    D = U * L_dom / 75.0
    kappa = 1.2 * U / L_dom
    c_prev = np.zeros((G, G, G), dtype=np.float64)

    for method in ("splu", "bicgstab_ilu"):
        res = solve_adr_implicit_upwind(
            c_prev=c_prev,
            u=(U, 0.0, 0.0),
            D=D,
            kappa=kappa,
            gamma=0.0,
            c_ext=1.0,
            dt=dt,
            dx=dx,
            method=method,
            c_max_bound=1.0,
            allow_fallback=False,
        )
        assert res.converged is True
        assert res.box_invariant is True
        assert 0.0 <= res.c_min <= res.c_max <= 1.0
        assert res.rel_residual < 1e-10
        assert res.m_matrix_min_row_margin >= 1.0 - 1e-12
        # Streamwise physiological decay from x=0 toward x=G-1
        prof = np.mean(res.c_next, axis=(1, 2))
        assert prof[0] > prof[-1] > 0.0


def test_peclet_cfl_sweep_krylov_lu_convergence_vs_rb_gs_stall() -> None:
    records = benchmark_peclet_cfl_sweep(
        pe_values=(1, 10, 100, 1000, 10000),
        cfl_values=(1, 100, 81000),
        grid_size=24,
        L_domain=1.0,
    )
    assert len(records) == 5 * 3 * 4

    for rec in records:
        if rec["method"] in ("splu", "bicgstab_ilu"):
            assert rec["converged"] is True, f"Failed convergence: {rec}"
            assert rec["box_invariant"] is True, f"Box violation: {rec}"
            assert 0.0 <= rec["c_min"] <= rec["c_max"] <= 1.0
            assert rec["rel_residual"] < 1e-10, f"High residual: {rec}"

    rb_extreme = [
        r
        for r in records
        if r["method"] == "rb_gs" and r["Pe_domain"] >= 1000 and r["CFL_adv"] >= 81000
    ]
    assert len(rb_extreme) >= 2
    for rec in rb_extreme:
        assert rec["rel_residual"] > 1e-2
        assert rec["converged"] is False


# ==============================================================================
# Section 4: Deliverables, Statistics, Hygiene & Workspace Isolation Gate Tests
# ==============================================================================


def test_deliverables_results_phase2_json_schema_and_gates() -> None:
    data = _load_strict_json(RESULTS_JSON)
    _assert_has_keys(
        data,
        (
            "metadata",
            "model",
            "V1_ecm_contact_guidance",
            "V2_high_peclet_advection",
            "V3_coupled_3d_vascular_spheroid",
            "acceptance_gates",
        ),
        "results_phase2",
    )

    assert data["metadata"]["seeds"] == [0, 1, 2, 3, 4, 5]
    model_info = data["model"]
    assert model_info["class_name"] == "ECMVascularTANCell"
    assert model_info["total_params"] == 692
    assert 600 <= model_info["total_params"] <= 750
    assert model_info["fp32_bytes"] == 2768
    assert model_info["fp32_bytes"] < 3072
    assert model_info["o1_in_W"] is True
    assert model_info["latent_integrator"] == "exp_euler"

    # V1 statistical & algebraic gates
    v1 = data["V1_ecm_contact_guidance"]
    alg = v1["algebraic_antiparallel_proof"]
    assert alg["naive_vector_norm_max"] < 1e-12
    assert alg["q_tensor_S_ecm_mean"] > 0.999999
    assert alg["q_tensor_director_alignment"] >= 1.0 - 1e-12
    assert alg["q_tensor_trace_abs_max"] < 1e-12
    assert v1["conditions"]["nematic_q_antiparallel"]["summary"]["S_ecm_mean"]["mean"] > 0.4
    assert len(v1["conditions"]["nematic_q_antiparallel"]["per_seed"]) == 6
    assert v1["statistics"]["q_vs_naive_welch_p"] < 0.01
    assert v1["statistics"]["q_vs_naive_mwu_p"] < 0.01
    assert v1["statistics"]["q_vs_naive_cohens_d"] > 3.0
    assert v1["statistics"]["q_vs_iso_welch_p"] < 0.01
    assert v1["statistics"]["q_vs_iso_cohens_d"] > 3.0
    assert v1["max_R_cons"] == 0.0

    # V2 high-Peclet explicit breakdown, sweep, and lobule zonation gates
    v2 = data["V2_high_peclet_advection"]
    bd = v2["explicit_cfl_breakdown"]
    assert bd["cfl_adv"] == pytest.approx(81000.0, rel=0.0, abs=1e-9)
    assert bd["explicit_one_step_c_next"] == pytest.approx(-80999.0, rel=0.0, abs=1e-9)

    sweep = v2["peclet_cfl_sweep"]
    assert len(sweep) > 0
    for rec in sweep:
        if rec["method"] in ("splu", "bicgstab_ilu"):
            assert rec["rel_residual"] < 1e-10
            assert rec["box_invariant"] is True
            assert rec["converged"] is True
    rb_stall = [
        r for r in sweep if r["method"] == "rb_gs" and r["Pe_domain"] >= 1000 and r["CFL_adv"] >= 81000
    ]
    assert rb_stall and all(r["rel_residual"] > 1e-2 for r in rb_stall)

    lob = v2["lobule_zonation"]
    assert lob["cfl_adv"] == pytest.approx(81000.0, rel=0.0, abs=1e-9)
    imp_sum = lob["solvers"]["implicit_upwind"]["summary"]
    assert (
        imp_sum["zone1_c_mean"]["mean"]
        > imp_sum["zone2_c_mean"]["mean"]
        > imp_sum["zone3_c_mean"]["mean"]
    )
    assert lob["statistics"]["zone1_vs_zone3_welch_p"] < 0.01
    assert lob["statistics"]["zone1_vs_zone3_cohens_d"] > 3.0
    assert lob["solvers"]["explicit_upwind"]["went_negative"] is True
    assert v2["max_R_cons"] == 0.0

    # V3 coupled 3D vascular spheroid & O(N) CPU scaling gates
    v3 = data["V3_coupled_3d_vascular_spheroid"]
    assert len(v3["conditions"]["vascular_perfused"]["per_seed"]) == 6
    assert len(v3["conditions"]["avascular_diffusion_only"]["per_seed"]) == 6
    assert v3["statistics"]["viable_welch_p"] < 0.01
    assert v3["statistics"]["viable_cohens_d"] > 2.0
    assert v3["statistics"]["core_c_welch_p"] < 0.01
    assert v3["statistics"]["core_c_cohens_d"] > 2.0
    alpha_exp = v3["cpu_scaling"]["scaling_exponent_alpha"]
    assert 0.70 <= alpha_exp <= 1.30
    assert v3["nan_count"] == 0
    assert v3["max_R_cons"] == 0.0

    gates = data["acceptance_gates"]
    assert gates["V1_passed"] is True
    assert gates["V2_passed"] is True
    assert gates["V3_passed"] is True
    assert gates["all_passed"] is True


def test_deliverables_figure_and_report_hygiene() -> None:
    # 1. Valid publication PNG >= 800x600 and > 20 KB
    assert FIGURE_PNG.exists(), f"Missing figure: {FIGURE_PNG}"
    assert FIGURE_PNG.stat().st_size > 20_000, f"Figure too small: {FIGURE_PNG.stat().st_size} bytes"
    with Image.open(FIGURE_PNG) as img:
        img.verify()
    with Image.open(FIGURE_PNG) as img:
        w, h = img.size
        assert img.format == "PNG"
        assert w >= 800 and h >= 600, f"Figure dimensions too small: {w}x{h}"

    # 2. Report exists, non-empty, contains JSON-consistent metrics
    assert REPORT_MD.exists(), f"Missing report: {REPORT_MD}"
    report_text = REPORT_MD.read_text(encoding="utf-8")
    assert len(report_text.strip()) > 500
    assert "692" in report_text
    assert "81,000" in report_text or "81000" in report_text
    assert "-80,999" in report_text or "-80999" in report_text
    assert "ECMVascularTANCell" in report_text

    data = _load_strict_json(RESULTS_JSON)
    v1_q_ar = data["V1_ecm_contact_guidance"]["conditions"]["nematic_q_antiparallel"]["summary"][
        "aspect_ratio_x_over_yz"
    ]["mean"]
    assert any(f"{v1_q_ar:.{d}f}" in report_text for d in (4, 3, 2))

    # 3. Zero absolute Windows user paths in JSON and Markdown report
    _assert_no_abs_windows_user_paths(RESULTS_JSON.read_text(encoding="utf-8"), "results_phase2.json")
    _assert_no_abs_windows_user_paths(report_text, "PHASE2_ECM_VASCULAR_REPORT.md")


def test_isolation_bytecode_and_git_workspace_audit() -> None:
    # 1. Snapshot src/tan_tissue/__pycache__/ before and after subprocess import/smoke check
    pycache_dir = SRC_DIR / "__pycache__"
    before_pyc = (
        {p.name: p.stat().st_mtime_ns for p in pycache_dir.glob("*.pyc")}
        if pycache_dir.exists()
        else {}
    )

    before_readonly_digests = {
        rel_path: hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()[:16]
        for rel_path in READONLY_SOURCE_SHA256_PREFIXES
        if (REPO_ROOT / rel_path).exists()
    }

    smoke_code = (
        "import sys; sys.path.insert(0, 'research_phase2_ecm_vascular'); "
        "import ecm_q_tensor, advection_solver; "
        "m = ecm_q_tensor.ECMVascularTANCell(); "
        "w = advection_solver.demonstrate_explicit_cfl_breakdown(); "
        "assert m.parameter_breakdown()['total'] == 692; "
        "assert w['explicit_one_step_c_next'] == -80999.0"
    )
    proc_smoke = subprocess.run(
        [sys.executable, "-c", smoke_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_smoke.returncode == 0, "\n".join(
        [
            f"Subprocess smoke check failed (rc={proc_smoke.returncode}):",
            "STDOUT:",
            proc_smoke.stdout,
            "STDERR:",
            proc_smoke.stderr,
        ]
    )

    after_pyc = (
        {p.name: p.stat().st_mtime_ns for p in pycache_dir.glob("*.pyc")}
        if pycache_dir.exists()
        else {}
    )
    assert after_pyc == before_pyc, (
        f"Subprocess wrote/modified bytecode inside src/tan_tissue/__pycache__: "
        f"before={before_pyc}, after={after_pyc}"
    )

    # 2. Git status isolation audit scoped strictly to protected core files
    proc_git = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "status",
            "--porcelain",
            "-uall",
            "--",
            "src/tan_tissue",
            "tests",
            "pyproject.toml",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    unexpected_external: list[str] = []
    for raw_line in proc_git.stdout.splitlines():
        if not raw_line.strip():
            continue
        rel_path = raw_line[3:].strip().strip('"').replace("\\", "/")
        if rel_path not in PRE_EXISTING_DIRTY_PATHS:
            unexpected_external.append(raw_line)

    assert not unexpected_external, (
        f"Found unexpected modified/untracked files in protected paths "
        f"(src/tan_tissue, tests, pyproject.toml): {unexpected_external}"
    )

    # 3. Verify read-only core source & Lean 4 files exist and were not modified by smoke execution
    drifted_sources: list[str] = []
    for rel_path in READONLY_SOURCE_SHA256_PREFIXES:
        full_path = REPO_ROOT / rel_path
        assert full_path.exists() and full_path.stat().st_size > 0, (
            f"Read-only source file missing or empty: {rel_path}"
        )
        actual_prefix = hashlib.sha256(full_path.read_bytes()).hexdigest()[:16]
        before_prefix = before_readonly_digests.get(rel_path)
        if before_prefix is not None and actual_prefix != before_prefix:
            drifted_sources.append(f"{rel_path} ({before_prefix} -> {actual_prefix})")
    assert not drifted_sources, f"Read-only source files were modified: {drifted_sources}"

    # 4. Verify .pytest_cache remains gitignored and untracked
    proc_pytest_cache = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "-uall", "--", ".pytest_cache"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not proc_pytest_cache.stdout.strip(), (
        f".pytest_cache must remain gitignored/untracked, found in git status: "
        f"{proc_pytest_cache.stdout.strip()}"
    )
    if (REPO_ROOT / ".pytest_cache").exists():
        ign = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", ".pytest_cache"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ign.returncode == 0, ".pytest_cache exists at repository root but is not gitignored"
        tracked = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", ".pytest_cache"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert not tracked.stdout.strip(), (
            f".pytest_cache must remain untracked in git, found: {tracked.stdout.strip()}"
        )

    # 5. Audit zero absolute Windows user paths inside research_phase2_ecm_vascular/
    for artifact_name in ("results_phase2.json", "PHASE2_ECM_VASCULAR_REPORT.md"):
        artifact_path = PHASE2_DIR / artifact_name
        assert artifact_path.exists(), f"Missing artifact for path audit: {artifact_path}"
        _assert_no_abs_windows_user_paths(
            artifact_path.read_text(encoding="utf-8"),
            f"research_phase2_ecm_vascular/{artifact_name}",
        )

    def _filter_non_sentinel_lines(source_text: str, module_name: str) -> str:
        kept: list[str] = []
        in_sentinel_fn = False
        in_abs_patterns = False
        for line in source_text.splitlines():
            stripped = line.strip()
            if module_name == "run_phase2_experiments.py":
                if line.startswith("def _assert_no_abs_windows_paths("):
                    in_sentinel_fn = True
                elif in_sentinel_fn and line and not line[0].isspace():
                    in_sentinel_fn = False
                if in_sentinel_fn and stripped.startswith("forbidden = ("):
                    continue
            elif module_name == "test_phase2.py":
                if line.startswith("def _assert_no_abs_windows_user_paths("):
                    in_sentinel_fn = True
                elif in_sentinel_fn and line and not line[0].isspace():
                    in_sentinel_fn = False
                    in_abs_patterns = False
                if in_sentinel_fn and stripped.startswith("abs_patterns = ("):
                    in_abs_patterns = True
                    continue
                if in_abs_patterns:
                    if stripped == ")":
                        in_abs_patterns = False
                    continue
            kept.append(line)
        return "\n".join(kept)

    for module_name in (
        "__init__.py",
        "ecm_q_tensor.py",
        "advection_solver.py",
        "run_phase2_experiments.py",
        "test_phase2.py",
    ):
        module_path = PHASE2_DIR / module_name
        assert module_path.exists(), f"Missing Phase 2 module for path audit: {module_path}"
        filtered_src = _filter_non_sentinel_lines(
            module_path.read_text(encoding="utf-8"),
            module_name,
        )
        # Unescape Python multi-letter label newline escapes without touching
        # any single-letter Windows drive prefix.
        filtered_src = re.sub(r"([A-Za-z]{2,}):\\n", "\\1:\n", filtered_src)
        _assert_no_abs_windows_user_paths(
            filtered_src,
            f"research_phase2_ecm_vascular/{module_name}",
        )
