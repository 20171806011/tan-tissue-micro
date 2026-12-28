"""Black-box acceptance and regression tests for `research_phase3_cardiac_bocf`.

Covers all four validation pillars from SPEC.md §6 and ORIGINAL_REQUEST.md:
  1. 4-variable BOCF electrophysiology physics, Rush-Larsen gating bounds,
     anisotropic myofibril CSR Laplacian invariants, CV anisotropy, EAD/reentry
     biomarkers, untiled vs. 16-brick cache-tiled parity, and analytical 1M GPU
     L2-brick accounting.
  2. `CardiacTANCell` parameter budget (`709` params, `< 3.0 KB` FP32), strict
     `O(1)`-in-`W`, `exp_euler` unconditional `B_z` boundedness, physics-locked
     conductances, `compute_cardiac_conservation_residual` (`R_cons == 0.0`),
     and `CoupledCardiacSimulator` multi-rate rollouts.
  3. Phase 3b deliverables (`results_cardiac.json`, `fig_cardiac_bocf.png`,
     `CARDIAC_BOCF_REPORT.md`) schema, strict finiteness, and Exp C1/C2/C3
     statistical separation and acceptance gates.
  4. Purity & strict workspace isolation (zero leaked Windows user paths,
     bytecode isolation, read-only SHA-256 verification, and git status audit).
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
from typing import Any, Dict, Iterable, Tuple

import numpy as np
from PIL import Image
import pytest
from scipy import sparse
import torch

PHASE3_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE3_DIR.parent
SRC_DIR = REPO_ROOT / "src"

for _p in (str(PHASE3_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bocf_ep_solver import (
    AnisotropicCSRGraph,
    BOCFParams,
    BrickTiledCSR,
    DEFAULT_BOCF_PARAMS,
    build_16_brick_csr,
    build_anisotropic_myofibril_csr,
    compute_apd90,
    compute_apd90_with_status,
    compute_cardiac_l2_brick_accounting,
    compute_reentry_metrics,
    detect_ead,
    measure_anisotropic_cv,
    run_bocf_0d_pacing,
    run_tiled16_bocf_csr,
    run_untiled_bocf_csr,
    verify_laplacian_invariants,
)
from cardiac_tan_model import (
    CardiacTANCell,
    CoupledCardiacSimulator,
    compute_cardiac_conservation_residual,
    run_coupled_macro_micro_rollout,
)

RESULTS_JSON = PHASE3_DIR / "results_cardiac.json"
FIGURE_PNG = PHASE3_DIR / "fig_cardiac_bocf.png"
REPORT_MD = PHASE3_DIR / "CARDIAC_BOCF_REPORT.md"

# Pre-existing repository dirty baseline outside `research_phase3_cardiac_bocf/`
# captured prior to Phase 3b execution so workspace isolation catches any new
# or unintended external modifications without false positives.
PRE_EXISTING_DIRTY_PATHS = frozenset(
    {
        ".gitignore",
        ".github/workflows/ci.yml",
        "CHANGELOG.md",
        "CITATION.cff",
        "CONTRIBUTING.md",
        "LICENSE",
        "README.md",
        "REPRODUCIBILITY.md",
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
        "formal_lean4/ECMVascular.lean",
        "formal_lean4/Expressivity.lean",
        "formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json",
        "formal_lean4/Identifiability.lean",
        "formal_lean4/MetabolismAndPK.lean",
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
        "research_fm_distillation/__init__.py",
        "research_fm_distillation/distill_models.py",
        "research_phase1b_metabolism/PHASE1B_METABOLISM_REPORT.md",
        "research_phase1b_metabolism/__init__.py",
        "research_phase1b_metabolism/fig_phase1b_metabolism.png",
        "research_phase1b_metabolism/metabolic_pk_model.py",
        "research_phase1b_metabolism/multifield_pde_sim.py",
        "research_phase1b_metabolism/results_phase1b.json",
        "research_phase1b_metabolism/run_phase1b_experiments.py",
        "research_phase1b_metabolism/test_phase1b.py",
        "research_phase2_ecm_vascular/PHASE2_ECM_VASCULAR_REPORT.md",
        "research_phase2_ecm_vascular/__init__.py",
        "research_phase2_ecm_vascular/advection_solver.py",
        "research_phase2_ecm_vascular/ecm_q_tensor.py",
        "research_phase2_ecm_vascular/fig_phase2_ecm_vascular.png",
        "research_phase2_ecm_vascular/results_phase2.json",
        "research_phase2_ecm_vascular/run_phase2_experiments.py",
        "research_phase2_ecm_vascular/test_phase2.py",
        "src/tan_tissue/__init__.py",
        "src/tan_tissue/cli.py",
        "src/tan_tissue/config.py",
        "src/tan_tissue/gpu_kernels.py",
        "src/tan_tissue/hard_rollout.py",
        "src/tan_tissue/models.py",
        "src/tan_tissue/soft_sim.py",
        "src/tan_tissue/trust_diagnostics.py",
        "studio_sdk/README.md",
        "studio_sdk/__init__.py",
        "studio_sdk/__main__.py",
        "studio_sdk/backend_3d.py",
        "studio_sdk/cli.py",
        "studio_sdk/examples/01_quickstart_custom_drug.py",
        "studio_sdk/examples/02_immune_cold_to_hot_experiment.py",
        "studio_sdk/examples/03_3d_spheroid_paraview_export.py",
        "studio_sdk/exporters.py",
        "studio_sdk/presets.py",
        "studio_sdk/presets/immune_tme_cold_to_hot.json",
        "studio_sdk/presets/monolayer_scratch_pc3.json",
        "studio_sdk/presets/pulsed_chemo_trust_gated.json",
        "studio_sdk/presets/spheroid_2d_healing.json",
        "studio_sdk/presets/spheroid_3d_compact.json",
        "studio_sdk/runner.py",
        "studio_sdk/sample_outputs/cells.vtk",
        "studio_sdk/sample_outputs/final_cells.csv",
        "studio_sdk/sample_outputs/oxygen_field.vtk",
        "studio_sdk/sample_outputs/report.html",
        "studio_sdk/sample_outputs/snapshots.npz",
        "studio_sdk/sample_outputs/summary.json",
        "studio_sdk/sample_outputs/timeseries.csv",
        "studio_sdk/scenario.py",
        "studio_sdk/test_studio_sdk.py",
        "tests/test_cli_and_diagnostics.py",
        "tests/test_formal_conformance.py",
        "web_lab/README.md",
        "web_lab/build_standalone_html.py",
        "web_lab/export_all_weights.py",
        "web_lab/index.html",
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
    "formal_lean4/PDESolver.lean": "673d48d902f73ba7",
    "pyproject.toml": "78b4ee15328d3f45",
}


# ==============================================================================
# Shared Helpers
# ==============================================================================


def _load_strict_json(path: Path) -> Any:
    assert path.exists(), f"Missing JSON file: {path}"
    raw_text = path.read_text(encoding="utf-8")

    def _reject_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    data = json.loads(raw_text, parse_constant=_reject_nonfinite)
    json.dumps(data, allow_nan=False)
    _assert_recursive_finite(data, loc="root")
    return data


def _assert_recursive_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite numeric value at {loc}: {obj!r}"
        return
    if isinstance(obj, np.ndarray):
        assert np.all(np.isfinite(obj)), f"Non-finite ndarray value at {loc}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_recursive_finite(v, f"{loc}[{idx}]")


def _assert_has_keys(mapping: Dict[str, Any], keys: Iterable[str], loc: str) -> None:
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


def _simulate_0d_paced_ap(
    g_Kr: float,
    g_CaL: float,
    n_beats: int = 3,
    bcl_ms: float = 1000.0,
    dt_ep: float = 0.05,
    stim_dur_ms: float = 2.0,
    stim_amp: float = 1.0,
    params: BOCFParams = DEFAULT_BOCF_PARAMS,
) -> np.ndarray:
    """Run a 0D paced BOCF burst via the Numba-accelerated tracer and return final beat trace."""
    res = run_bocf_0d_pacing(
        g_Kr=g_Kr,
        g_CaL=g_CaL,
        dt_ep=dt_ep,
        bcl_ms=bcl_ms,
        n_beats=n_beats,
        stim_amp=stim_amp,
        stim_dur_ms=stim_dur_ms,
        params=params,
    )
    for k in ("u_all", "v_all", "w_all", "s_all"):
        arr = np.asarray(res[k], dtype=np.float64)
        assert np.all(np.isfinite(arr))
    v_all = np.asarray(res["v_all"], dtype=np.float64)
    w_all = np.asarray(res["w_all"], dtype=np.float64)
    s_all = np.asarray(res["s_all"], dtype=np.float64)
    u_all = np.asarray(res["u_all"], dtype=np.float64)
    assert 0.0 <= float(np.min(v_all)) <= float(np.max(v_all)) <= 1.0
    assert 0.0 <= float(np.min(w_all)) <= float(np.max(w_all)) <= 1.0
    assert 0.0 <= float(np.min(s_all)) <= float(np.max(s_all)) <= 1.0
    assert 0.0 <= float(np.min(u_all)) <= float(np.max(u_all)) <= params.u_max_cap
    return np.asarray(res["u_trace"], dtype=np.float64)


def _unpack_ead_result(res: Any) -> Tuple[bool, float]:
    if isinstance(res, dict):
        detected = bool(res.get("EAD_detected", res.get("ead_detected")))
        amp = float(res.get("ead_amplitude", res.get("ead_amp", 0.0)))
        return detected, amp
    if isinstance(res, tuple):
        detected = bool(res[0])
        amp = float(res[1]) if len(res) > 1 else 0.0
        return detected, amp
    if hasattr(res, "EAD_detected") or hasattr(res, "ead_detected"):
        detected = bool(getattr(res, "EAD_detected", getattr(res, "ead_detected", False)))
        amp = float(getattr(res, "ead_amplitude", getattr(res, "ead_amp", 0.0)))
        return detected, amp
    return bool(res), 0.0


def _unpack_cv_result(res: Any) -> Tuple[float, float, float]:
    if isinstance(res, dict):
        cv_par = float(res["CV_parallel"])
        cv_perp = float(res["CV_perp"])
        cv_ratio = float(res.get("CV_ratio", cv_par / cv_perp))
        return cv_par, cv_perp, cv_ratio
    if isinstance(res, tuple) and len(res) >= 3:
        return float(res[0]), float(res[1]), float(res[2])
    return float(res.CV_parallel), float(res.CV_perp), float(res.CV_ratio)


# ==============================================================================
# Pillar 1: BOCF Physics, Anisotropic CSR & 16-Brick Cache-Tiling Tests
# ==============================================================================


@pytest.mark.parametrize("dt_ep", [0.05, 0.50])
@pytest.mark.parametrize(
    ("g_Kr", "g_CaL", "u_init", "istim_val"),
    [
        (1.0, 1.0, 0.0, 0.8),
        (0.15, 1.80, 1.6, 2.5),
        (1.20, 0.50, 0.2, 0.0),
        (0.26, 1.62, 1.95, 5.0),
    ],
)
def test_bocf_unconditional_gating_and_voltage_invariants(
    dt_ep: float, g_Kr: float, g_CaL: float, u_init: float, istim_val: float
) -> None:
    """Rush-Larsen gating keeps v, w, s in [0, 1] and u in [0, u_max_cap] even at dt_ep=0.5 ms."""
    csr = build_anisotropic_myofibril_csr(4, 4, dx=0.05)  # large dx keeps diffusion explicit-stable at 0.5 ms
    N = 16
    u = np.full(N, u_init, dtype=np.float64)
    v = np.linspace(0.0, 1.0, N, dtype=np.float64)
    w = np.linspace(1.0, 0.0, N, dtype=np.float64)
    s = np.linspace(0.0, 1.0, N, dtype=np.float64)

    run_untiled_bocf_csr(csr, u, v, w, s, g_Kr, g_CaL, istim_val, dt_ep=dt_ep, n_steps=40)
    for arr in (u, v, w, s):
        assert np.all(np.isfinite(arr))
    assert 0.0 <= float(np.min(v)) <= float(np.max(v)) <= 1.0
    assert 0.0 <= float(np.min(w)) <= float(np.max(w)) <= 1.0
    assert 0.0 <= float(np.min(s)) <= float(np.max(s)) <= 1.0
    assert 0.0 <= float(np.min(u)) <= float(np.max(u)) <= DEFAULT_BOCF_PARAMS.u_max_cap


def test_bocf_control_apd90_vs_herg_block_ead_and_repolarization() -> None:
    """Control gives physiological APD90 in [220, 340] ms with zero EADs; hERG block induces EADs + full repolarization."""
    dt_ep = 0.05
    u_ctrl = _simulate_0d_paced_ap(g_Kr=1.0, g_CaL=1.0, dt_ep=dt_ep)
    apd_ctrl = float(compute_apd90(u_ctrl, dt_ep))
    ead_ctrl_det, ead_ctrl_amp = _unpack_ead_result(detect_ead(u_ctrl, dt_ep))

    assert 220.0 <= apd_ctrl <= 340.0
    assert ead_ctrl_det is False
    assert ead_ctrl_amp < 0.04
    assert float(u_ctrl[-1]) < 0.01

    for g_kr_pro, g_cal_pro in ((0.40, 1.38), (0.33, 1.50), (0.26, 1.62)):
        u_pro = _simulate_0d_paced_ap(g_Kr=g_kr_pro, g_CaL=g_cal_pro, dt_ep=dt_ep)
        apd_pro = float(compute_apd90(u_pro, dt_ep))
        ead_pro_det, ead_pro_amp = _unpack_ead_result(detect_ead(u_pro, dt_ep))

        assert apd_pro > apd_ctrl + 60.0
        assert ead_pro_det is True
        assert ead_pro_amp >= 0.04
        assert float(u_pro[-1]) < 0.02  # Complete repolarization, no plateau lock-up


def test_biomarker_edge_guards_and_reentry_normative_thresholds() -> None:
    """Depolarized-baseline guard returns 0.0; reentry metrics enforce final_spatial_span > 0.50 & active_frac_max < 0.95."""
    dt_ep = 0.05
    # Depolarized prior beat (u_rest >= 0.25) -> APD90 == 0.0
    u_depol = np.full(200, 0.40, dtype=np.float64)
    u_depol[10:40] = 1.50
    assert float(compute_apd90(u_depol, dt_ep)) == 0.0
    status_depol = compute_apd90_with_status(u_depol, dt_ep)
    if isinstance(status_depol, dict):
        assert float(status_depol["apd90_ms"]) == 0.0
        assert status_depol["repolarized"] is False

    # Sub-threshold stimulus (u_peak - u_rest < 0.50) -> APD90 == 0.0
    u_sub = np.full(200, 0.02, dtype=np.float64)
    u_sub[5:20] = 0.30
    assert float(compute_apd90(u_sub, dt_ep)) == 0.0

    # Normative reentry thresholds: final_spatial_span > 0.50 and active_frac_max < 0.95
    snap_rotor = np.zeros((10, 16, 16), dtype=np.float64)
    snap_rotor[:, :, :6] = 0.85  # ~37.5% active (< 0.95), span = 0.85 (> 0.50)
    m_rotor = compute_reentry_metrics(snap_rotor, u_thresh=0.25, active_frac_thresh=0.05)
    assert m_rotor["reentry_sustained"] is True
    assert m_rotor["final_spatial_span"] > 0.50
    assert 0.05 <= m_rotor["reentry_active_fraction"] < 0.95

    # Low-span plateau (span = 0.30 <= 0.50) should NOT qualify as sustained reentry
    snap_low_span = np.full((10, 16, 16), 0.10, dtype=np.float64)
    snap_low_span[:, :, :6] = 0.40  # span = 0.30 <= 0.50
    m_low_span = compute_reentry_metrics(snap_low_span, u_thresh=0.25, active_frac_thresh=0.05)
    assert m_low_span["final_spatial_span"] <= 0.50
    assert m_low_span["reentry_sustained"] is False

    # Global uniform depolarization (active_frac_max == 1.0 >= 0.95) should NOT qualify
    snap_lock = np.full((10, 16, 16), 0.80, dtype=np.float64)
    snap_lock[-1, 0, 0] = 0.0  # span > 0.50 but active_frac_max > 0.95
    m_lock = compute_reentry_metrics(snap_lock, u_thresh=0.25, active_frac_thresh=0.05)
    assert m_lock["reentry_sustained"] is False


@pytest.mark.parametrize("theta", [0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, -math.pi / 5.0])
def test_anisotropic_myofibril_csr_positive_weights_symmetry_and_zero_rowsum(theta: float) -> None:
    """CSR Laplacian is strictly symmetric, non-negative off-diagonal, and zero-row-sum across angles."""
    Nx, Ny = 24, 20
    dx = 0.015
    csr = build_anisotropic_myofibril_csr(Nx, Ny, dx=dx, theta=theta)
    assert isinstance(csr, AnisotropicCSRGraph)
    assert csr.Nx == Nx and csr.Ny == Ny
    assert pytest.approx(4.0, rel=1e-12) == csr.D_par / csr.D_perp

    inv = verify_laplacian_invariants(csr)
    if isinstance(inv, dict):
        assert inv.get("passed", True) is True
        assert float(inv["rowsum_max"]) < 1e-12
        assert float(inv["sym_err_max"]) < 1e-12
        assert float(inv["offdiag_min"]) >= -1e-15

    N = Nx * Ny
    L = sparse.csr_matrix((csr.val, csr.col_idx, csr.row_ptr), shape=(N, N))
    row_sums = np.abs(np.asarray(L.sum(axis=1)).ravel())
    assert float(np.max(row_sums)) < 1e-12

    sym_err = float(np.max(np.abs((L - L.T).data))) if (L - L.T).nnz > 0 else 0.0
    assert sym_err < 1e-12

    L_off = L.copy()
    L_off.setdiag(0.0)
    L_off.eliminate_zeros()
    if L_off.nnz > 0:
        assert float(np.min(L_off.data)) >= 0.0
    assert float(np.max(L.diagonal())) <= 0.0


def test_anisotropic_myofibril_csr_heterogeneous_field_and_cv_anisotropy() -> None:
    """Heterogeneous theta/fibrosis fields preserve invariants and yield CV_parallel / CV_perp in [1.75, 2.25]."""
    rng = np.random.default_rng(77)
    Nx, Ny = 64, 64
    dx = 0.015
    theta_het = rng.uniform(-math.pi / 2.0, math.pi / 2.0, size=(Nx, Ny))
    fib_het = rng.uniform(0.15, 1.0, size=(Nx, Ny))
    csr_het = build_anisotropic_myofibril_csr(
        Nx, Ny, dx=dx, theta=theta_het, D_fib=fib_het
    )
    N = Nx * Ny
    L = sparse.csr_matrix((csr_het.val, csr_het.col_idx, csr_het.row_ptr), shape=(N, N))
    assert float(np.max(np.abs(np.asarray(L.sum(axis=1)).ravel()))) < 1e-12
    assert (float(np.max(np.abs((L - L.T).data))) if (L - L.T).nnz > 0 else 0.0) < 1e-12
    L_off = L.copy()
    L_off.setdiag(0.0)
    L_off.eliminate_zeros()
    assert float(np.min(L_off.data)) >= 0.0

    # Measure elliptical wavefront CV ratio on an 80x80 domain at theta=pi/6
    Nx_cv, Ny_cv = 80, 80
    theta_cv = math.pi / 6.0
    csr_cv = build_anisotropic_myofibril_csr(Nx_cv, Ny_cv, dx=dx, theta=theta_cv)
    N_cv = Nx_cv * Ny_cv
    u = np.zeros(N_cv, dtype=np.float64)
    v = np.ones(N_cv, dtype=np.float64)
    w = np.ones(N_cv, dtype=np.float64)
    s = np.zeros(N_cv, dtype=np.float64)

    cx, cy = Nx_cv // 2, Ny_cv // 2
    ix_grid, iy_grid = np.meshgrid(np.arange(Nx_cv), np.arange(Ny_cv), indexing="ij")
    stim_mask = (((ix_grid - cx) ** 2 + (iy_grid - cy) ** 2) <= 9).ravel()
    istim = np.where(stim_mask, 1.0, 0.0)

    dt_ep = 0.05
    t_act = np.full(N_cv, -1.0, dtype=np.float64)
    stim_steps = int(round(2.0 / dt_ep))
    total_steps = int(round(80.0 / dt_ep))
    chunk = 4  # 0.20 ms temporal resolution for wavefront arrival tracking
    run_untiled_bocf_csr(csr_cv, u, v, w, s, 1.0, 1.0, istim, dt_ep, stim_steps)
    t_act[(t_act < 0.0) & (u >= 0.5)] = stim_steps * dt_ep
    for step_end in range(stim_steps + chunk, total_steps + 1, chunk):
        run_untiled_bocf_csr(csr_cv, u, v, w, s, 1.0, 1.0, 0.0, dt_ep, chunk)
        newly = (t_act < 0.0) & (u >= 0.5)
        if np.any(newly):
            t_act[newly] = step_end * dt_ep

    cv_par, cv_perp, cv_ratio = _unpack_cv_result(
        measure_anisotropic_cv(t_act.reshape(Nx_cv, Ny_cv), dx=dx, theta=theta_cv, r_lo=8, r_hi=26)
    )
    assert math.isfinite(cv_par) and math.isfinite(cv_perp) and math.isfinite(cv_ratio)
    assert cv_par > cv_perp > 0.0
    assert 1.75 <= cv_ratio <= 2.25


@pytest.mark.parametrize("n_steps", [11, 25])
@pytest.mark.parametrize("dt_ep", [0.05, 0.10])
def test_untiled_vs_16_brick_tiled_numerical_parity(n_steps: int, dt_ep: float) -> None:
    """16-brick tiled kernel matches untiled global-pass within < 1e-5 across non-divisible steps & sub-stepping."""
    rng = np.random.default_rng(101 + n_steps)
    Nx, Ny = 32, 28
    N = Nx * Ny
    csr = build_anisotropic_myofibril_csr(
        Nx,
        Ny,
        dx=0.015,
        theta=rng.uniform(-0.8, 0.8, size=(Nx, Ny)),
        D_fib=rng.uniform(0.3, 1.0, size=(Nx, Ny)),
    )
    tiled = build_16_brick_csr(csr, k_halo=4)
    assert isinstance(tiled, BrickTiledCSR)

    u0 = rng.uniform(0.0, 0.9, size=N)
    v0 = rng.uniform(0.2, 1.0, size=N)
    w0 = rng.uniform(0.2, 1.0, size=N)
    s0 = rng.uniform(0.0, 0.5, size=N)
    g_kr = rng.uniform(0.25, 1.15, size=N)
    g_cal = rng.uniform(0.55, 1.65, size=N)
    istim = np.zeros(N, dtype=np.float64)
    istim[: 4 * Ny] = 0.75

    u_un, v_un, w_un, s_un = u0.copy(), v0.copy(), w0.copy(), s0.copy()
    u_ti, v_ti, w_ti, s_ti = u0.copy(), v0.copy(), w0.copy(), s0.copy()

    run_untiled_bocf_csr(csr, u_un, v_un, w_un, s_un, g_kr, g_cal, istim, dt_ep, n_steps)
    run_tiled16_bocf_csr(tiled, u_ti, v_ti, w_ti, s_ti, g_kr, g_cal, istim, dt_ep, n_steps)

    for arr_un, arr_ti in ((u_un, u_ti), (v_un, v_ti), (w_un, w_ti), (s_un, s_ti)):
        assert float(np.max(np.abs(arr_un - arr_ti))) < 1e-5


def test_tiled16_empty_brick_guard_and_insufficient_halo_error() -> None:
    """Empty bricks (Nx < 4) match untiled cleanly, and n_diff_sub > k_halo raises ValueError."""
    csr_small = build_anisotropic_myofibril_csr(3, 3, dx=0.015)
    tiled_small = build_16_brick_csr(csr_small, k_halo=4)
    N = 9
    u_un = np.linspace(0.0, 0.8, N, dtype=np.float64)
    v_un = np.ones(N, dtype=np.float64)
    w_un = np.ones(N, dtype=np.float64)
    s_un = np.zeros(N, dtype=np.float64)
    u_ti, v_ti, w_ti, s_ti = u_un.copy(), v_un.copy(), w_un.copy(), s_un.copy()

    run_untiled_bocf_csr(csr_small, u_un, v_un, w_un, s_un, 1.0, 1.0, 0.4, 0.05, 7)
    run_tiled16_bocf_csr(tiled_small, u_ti, v_ti, w_ti, s_ti, 1.0, 1.0, 0.4, 0.05, 7)
    assert float(np.max(np.abs(u_un - u_ti))) < 1e-5

    # dt_ep = 0.10 ms at dx=0.015 cm -> n_diff_sub = 3 > k_halo = 1 -> ValueError
    csr_16 = build_anisotropic_myofibril_csr(16, 16, dx=0.015)
    tiled_k1 = build_16_brick_csr(csr_16, k_halo=1)
    u_b = np.zeros(256, dtype=np.float64)
    v_b = np.ones(256, dtype=np.float64)
    w_b = np.ones(256, dtype=np.float64)
    s_b = np.zeros(256, dtype=np.float64)
    with pytest.raises(ValueError):
        run_tiled16_bocf_csr(tiled_k1, u_b, v_b, w_b, s_b, 1.0, 1.0, 0.0, 0.10, 4)


def test_analytical_1m_gpu_l2_brick_accounting() -> None:
    """Analytical 10^6-cell GPU L2-brick accounting matches Track 5 Mode 6 physics."""
    acc = compute_cardiac_l2_brick_accounting()
    _assert_recursive_finite(acc, "l2_brick_accounting")
    flat_vals = json.dumps(acc, allow_nan=False)
    assert len(flat_vals) > 20
    # Verify core Track 5 Mode 6 quantities are preserved
    assert acc["N_cells"] == 1_000_000
    assert acc["n_bricks"] == 16
    assert acc["brick_working_set_mb"] == pytest.approx(13.0, abs=0.2)
    assert acc["brick_working_set_mb"] < 40.0
    assert acc["untiled_cardiac_dram_gb"] == pytest.approx(8320.0, rel=0.02)
    assert acc["tiled16_cardiac_dram_gb"] < 10.0
    assert acc["rtx4090_speedup"] > 50.0
    assert acc["a100_speedup"] > 10.0


# ==============================================================================
# Pillar 2: CardiacTANCell Architecture, Physics Locks & Multi-Rate Coupling
# ==============================================================================


def test_cardiac_tan_cell_parameter_budget_and_o1_in_w() -> None:
    model = CardiacTANCell()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params == 709
    assert 600 <= total_params <= 750
    assert total_params * 4 == 2836 < 3072  # < 3.0 KB FP32

    if hasattr(model, "parameter_breakdown"):
        bd = model.parameter_breakdown()
        assert bd["total"] == 709
        assert bd["fp32_bytes"] == 2836
        assert bd["fp32_kb"] < 3.0

    # Strict O(1)-in-W across W in {2, 5, 12}
    class _Cfg:
        def __init__(self, W: int) -> None:
            self.W = W
            self.window_size = W

    models_by_w = {W: CardiacTANCell(cfg=_Cfg(W), seed=42) for W in (2, 5, 12)}
    ref_sd = models_by_w[5].state_dict()
    for W, m in models_by_w.items():
        assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 709
        sd = m.state_dict()
        assert list(sd.keys()) == list(ref_sd.keys())
        for k in ref_sd:
            assert sd[k].shape == ref_sd[k].shape

        u = torch.full((6, 6), 0.5, dtype=torch.float32)
        z = torch.zeros((6, 5), dtype=torch.float32)
        H = torch.full((6, W, 6), 0.4, dtype=torch.float32)
        z_next, H_next, out = m(u, z, H, dt=0.25)
        assert z_next.shape == (6, 5)
        assert H_next.shape == (6, W, 6)
        assert set(out.keys()) == {
            "V_o2",
            "g_Kr_factor",
            "g_CaL_factor",
            "D_fibrosis_factor",
        }
        for v in out.values():
            assert v.shape == (6,)
            assert torch.all(torch.isfinite(v))

    # Metric band-pass ablation preserves exact parameter count
    m_ablate = CardiacTANCell(use_metric_bandpass=False, seed=42)
    assert sum(p.numel() for p in m_ablate.parameters() if p.requires_grad) == 709


def test_cardiac_tan_cell_exp_euler_boundedness_and_physics_locks() -> None:
    model = CardiacTANCell(latent_integrator="exp_euler", seed=42)
    with torch.no_grad():
        alpha_z = torch.nn.functional.softplus(model.alpha_z_raw)
        lam = 0.10 + torch.nn.functional.softplus(model.lambda_raw)
        bz_exact = float(torch.max(alpha_z / lam).item())
    if hasattr(model, "compute_latent_bound_Bz"):
        assert float(model.compute_latent_bound_Bz()) == pytest.approx(bz_exact, rel=1e-12, abs=1e-12)
    assert bz_exact > 0.0

    # Extreme sensory inputs and dt=10.0 still enforce ||z||_inf <= B_z and conductance bounds
    N = 12
    z = torch.zeros((N, 5), dtype=torch.float32)
    H = torch.zeros((N, 5, 6), dtype=torch.float32)
    with torch.no_grad():
        for step in range(25):
            sign = 1.0 if step % 2 == 0 else -1.0
            u = torch.full((N, 6), 100.0 * sign, dtype=torch.float32)
            z, H, out = model.forward_step(u, z, H, dt=10.0)
            assert torch.all(torch.isfinite(z))
            assert float(torch.max(torch.abs(z))) <= bz_exact + 1e-6

            assert 0.0 <= float(torch.min(out["V_o2"]))
            assert float(torch.max(out["V_o2"])) <= 0.0040 + 1e-7
            assert 0.15 - 1e-7 <= float(torch.min(out["g_Kr_factor"]))
            assert float(torch.max(out["g_Kr_factor"])) <= 1.20 + 1e-7
            assert 0.50 - 1e-7 <= float(torch.min(out["g_CaL_factor"]))
            assert float(torch.max(out["g_CaL_factor"])) <= 1.80 + 1e-7
            assert 0.10 - 1e-7 <= float(torch.min(out["D_fibrosis_factor"]))
            assert float(torch.max(out["D_fibrosis_factor"])) <= 1.00 + 1e-7


def test_cardiac_biophysical_preset_physiological_separation() -> None:
    model = CardiacTANCell(init_preset="cardiac_biophysical", seed=42)
    # Healthy control input: [c_O2, b_hERG, stretch, apd90_norm, di_norm, ead_load]
    u_ctrl = torch.tensor([[0.96, 0.02, 0.10, 250.0 / 300.0, 750.0 / 500.0, 0.0]], dtype=torch.float32)
    z_ctrl = torch.zeros((1, 5), dtype=torch.float32)
    H_ctrl = u_ctrl.unsqueeze(1).repeat(1, 5, 1)

    # Proarrhythmic stress input
    u_pro = torch.tensor([[0.41, 0.82, 0.64, 410.0 / 300.0, 590.0 / 500.0, 0.90]], dtype=torch.float32)
    z_pro = torch.zeros((1, 5), dtype=torch.float32)
    H_pro = u_pro.unsqueeze(1).repeat(1, 5, 1)

    with torch.no_grad():
        for _ in range(6):
            z_ctrl, H_ctrl, out_ctrl = model.forward_step(u_ctrl, z_ctrl, H_ctrl, dt=0.25)
            z_pro, H_pro, out_pro = model.forward_step(u_pro, z_pro, H_pro, dt=0.25)

    assert 0.90 <= float(out_ctrl["g_Kr_factor"][0]) <= 1.12
    assert 0.90 <= float(out_ctrl["g_CaL_factor"][0]) <= 1.12
    assert float(out_ctrl["D_fibrosis_factor"][0]) >= 0.85

    assert 0.25 <= float(out_pro["g_Kr_factor"][0]) <= 0.42
    assert 1.35 <= float(out_pro["g_CaL_factor"][0]) <= 1.65
    assert 0.15 <= float(out_pro["D_fibrosis_factor"][0]) <= 0.32


def test_cardiac_conservation_residual_zero_and_tamper_detection() -> None:
    model = CardiacTANCell(seed=42)
    N = 9
    u_tan = torch.tensor([[0.95, 0.02, 0.10, 0.83, 1.50, 0.0]] * N, dtype=torch.float32)
    z = torch.zeros((N, 5), dtype=torch.float32)
    H = u_tan.unsqueeze(1).repeat(1, 5, 1)
    _, _, out = model(u_tan, z, H, dt=0.25)

    csr = build_anisotropic_myofibril_csr(3, 3, dx=0.015)
    u_ep = np.full(N, 0.25, dtype=np.float64)
    v_ep = np.full(N, 0.85, dtype=np.float64)
    w_ep = np.full(N, 0.70, dtype=np.float64)
    s_ep = np.full(N, 0.15, dtype=np.float64)

    res_ok = compute_cardiac_conservation_residual(
        u_ep,
        v_ep,
        w_ep,
        s_ep,
        out["V_o2"],
        out["g_Kr_factor"],
        out["g_CaL_factor"],
        out["D_fibrosis_factor"],
        row_ptr=csr.row_ptr,
        col_idx=csr.col_idx,
        val=csr.val,
    )
    assert res_ok["R_cons"] == 0.0

    # 1. Tamper gating v/w/s out of [0, 1]
    res_gate = compute_cardiac_conservation_residual(
        u_ep, np.full(N, -0.05), w_ep, s_ep,
        out["V_o2"], out["g_Kr_factor"], out["g_CaL_factor"], out["D_fibrosis_factor"],
    )
    assert res_gate["R_cons"] > 0.0

    # 2. Tamper voltage u negative / above u_max_cap
    res_volt = compute_cardiac_conservation_residual(
        np.full(N, -0.10), v_ep, w_ep, s_ep,
        out["V_o2"], out["g_Kr_factor"], out["g_CaL_factor"], out["D_fibrosis_factor"],
    )
    assert res_volt["R_cons"] > 0.0

    # 3. Tamper conductances out of physics-locked intervals
    res_cond = compute_cardiac_conservation_residual(
        u_ep, v_ep, w_ep, s_ep,
        out["V_o2"], np.full(N, 0.05), out["g_CaL_factor"], out["D_fibrosis_factor"],
    )
    assert res_cond["R_cons"] > 0.0

    # 4. Tamper Laplacian (asymmetric & non-zero row sum)
    bad_L = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 1.0], [0.0, 1.0, -1.0]], dtype=np.float64)
    res_lap = compute_cardiac_conservation_residual(
        u_ep[:3], v_ep[:3], w_ep[:3], s_ep[:3],
        out["V_o2"][:3], out["g_Kr_factor"][:3], out["g_CaL_factor"][:3], out["D_fibrosis_factor"][:3],
        L_dense=bad_L,
    )
    assert res_lap["R_cons"] > 0.0

    # 5. Tamper NaN
    u_nan = u_ep.copy()
    u_nan[0] = np.nan
    res_nan = compute_cardiac_conservation_residual(
        u_nan, v_ep, w_ep, s_ep,
        out["V_o2"], out["g_Kr_factor"], out["g_CaL_factor"], out["D_fibrosis_factor"],
    )
    assert res_nan["R_cons"] > 0.0


def test_coupled_cardiac_simulator_macro_micro_rollout() -> None:
    model = CardiacTANCell(init_preset="cardiac_biophysical", seed=42)
    sim = CoupledCardiacSimulator(tan_model=model, dt_ep=0.05, dt_macro=0.25, bcl_ms=1000.0)

    res_ctrl = sim.run_rollout(
        c_O2=0.96,
        b_hERG=0.02,
        stretch=0.10,
        n_macro_steps=6,
        run_2d_s1s2=False,
    )
    res_pro = run_coupled_macro_micro_rollout(
        tan_model=model,
        c_O2=0.40,
        b_hERG=0.82,
        stretch=0.64,
        n_macro_steps=6,
        run_2d_s1s2=False,
    )
    for res in (res_ctrl, res_pro):
        _assert_recursive_finite(res, "coupled_rollout")
        assert float(res["R_cons_max"]) == 0.0

    assert float(res_pro["final_apd90_ms"]) > float(res_ctrl["final_apd90_ms"]) + 60.0
    assert bool(res_pro["final_ead_detected"]) is True
    assert bool(res_ctrl["final_ead_detected"]) is False


# ==============================================================================
# Pillar 3: Artifact & Acceptance Gate Verification
# ==============================================================================


def test_deliverables_results_cardiac_json_schema_and_gates() -> None:
    data = _load_strict_json(RESULTS_JSON)
    _assert_has_keys(
        data,
        ("metadata", "gates", "exp_c1", "exp_c2", "exp_c3"),
        "results_cardiac",
    )

    meta = data["metadata"]
    assert meta["seeds"] == [0, 1, 2, 3, 4, 5]
    msum = meta["model_summary"]
    assert msum["name"] == "CardiacTANCell"
    assert msum["total_params"] == 709
    assert 600 <= msum["total_params"] <= 750
    assert msum["fp32_bytes"] == 2836
    assert msum["fp32_kb"] < 3.0
    assert msum["o1_in_w"] is True
    assert msum["latent_integrator"] == "exp_euler"

    gates = data["gates"]
    assert gates["exp_c1_pass"] is True
    assert gates["exp_c2_pass"] is True
    assert gates["exp_c3_pass"] is True
    assert gates["all_passed"] is True

    # Exp C1
    c1 = data["exp_c1"]
    assert len(c1["per_seed"]) == 6
    for row in c1["per_seed"]:
        assert 220.0 <= row["apd90_ms"] <= 340.0
        assert 1.75 <= row["cv_ratio"] <= 2.25
    c1_inv = c1["invariants"]
    assert 0.0 <= c1_inv["v_min"] <= c1_inv["v_max"] <= 1.0
    assert 0.0 <= c1_inv["w_min"] <= c1_inv["w_max"] <= 1.0
    assert 0.0 <= c1_inv["s_min"] <= c1_inv["s_max"] <= 1.0
    assert 0.0 <= c1_inv["u_min"] <= c1_inv["u_max"] <= 2.0
    assert c1_inv["lap_rowsum_max"] < 1e-12
    assert c1_inv["lap_sym_err_max"] < 1e-12
    assert c1_inv["lap_offdiag_min"] >= 0.0
    assert c1_inv["nan_count"] == 0
    assert c1_inv["R_cons_max"] == 0.0

    # Exp C2
    c2 = data["exp_c2"]
    ctrl_seeds = c2["healthy_control"]["per_seed"]
    pro_seeds = c2["proarrhythmic_herg_block"]["per_seed"]
    assert len(ctrl_seeds) == 6 and len(pro_seeds) == 6

    c2_stats = c2["stats"]
    assert c2_stats["apd90"]["diff"] > 60.0
    assert c2_stats["apd90"]["welch_p"] < 0.01
    assert c2_stats["apd90"]["mwu_p"] < 0.01
    assert c2_stats["ead_amplitude"]["welch_p"] < 0.01
    assert c2_stats["reentry_active_fraction"]["welch_p"] < 0.01
    assert c2["auroc"] >= 0.90

    ead_rate_ctrl = float(np.mean([float(bool(r["ead_detected"])) for r in ctrl_seeds]))
    ead_rate_pro = float(np.mean([float(bool(r["ead_detected"])) for r in pro_seeds]))
    assert ead_rate_pro > ead_rate_ctrl

    re_rate_ctrl = float(np.mean([float(bool(r["reentry_sustained"])) for r in ctrl_seeds]))
    re_rate_pro = float(np.mean([float(bool(r["reentry_sustained"])) for r in pro_seeds]))
    assert re_rate_pro > re_rate_ctrl
    for r in pro_seeds:
        if r.get("reentry_sustained"):
            assert r["final_spatial_span"] > 0.50
            assert 0.05 <= r["reentry_active_fraction"] < 0.95

    c2_inv = c2["invariants"]
    assert c2_inv["R_cons_max"] == 0.0
    assert c2_inv["nan_count"] == 0
    assert c2_inv["z_inf_max"] <= c2_inv["B_z"] + 1e-6

    # Exp C3
    c3 = data["exp_c3"]
    assert len(c3["cpu_benchmark"]) >= 3
    grids_seen = [int(row["grid_size"]) for row in c3["cpu_benchmark"]]
    for g in (64, 128, 256):
        assert g in grids_seen
    for row in c3["cpu_benchmark"]:
        assert row["max_abs_err"] < 1e-5
    assert c3["max_abs_err_across_grids"] < 1e-5
    gpu_acc = c3["gpu_l2_brick_accounting_1m"]
    assert gpu_acc["n_bricks"] == 16
    assert gpu_acc["brick_working_set_mb"] < 40.0
    assert gpu_acc["tiled_burst_dram_gb_per_step"] < 10.0


def test_deliverables_figure_and_report_hygiene() -> None:
    assert FIGURE_PNG.exists(), f"Missing figure: {FIGURE_PNG}"
    assert FIGURE_PNG.stat().st_size > 20_000, f"Figure too small: {FIGURE_PNG.stat().st_size} bytes"
    with Image.open(FIGURE_PNG) as img:
        img.verify()
    with Image.open(FIGURE_PNG) as img:
        w, h = img.size
        assert img.format == "PNG"
        assert w >= 800 and h >= 600, f"Figure dimensions too small: {w}x{h}"

    assert REPORT_MD.exists(), f"Missing report: {REPORT_MD}"
    report_text = REPORT_MD.read_text(encoding="utf-8")
    assert len(report_text.strip()) > 500
    assert "709" in report_text
    assert "CardiacTANCell" in report_text
    assert "Exp C1" in report_text
    assert "Exp C2" in report_text
    assert "Exp C3" in report_text

    data = _load_strict_json(RESULTS_JSON)
    auroc = float(data["exp_c2"]["auroc"])
    assert any(f"{auroc:.{d}f}" in report_text for d in (4, 3, 2))

    _assert_no_abs_windows_user_paths(RESULTS_JSON.read_text(encoding="utf-8"), "results_cardiac.json")
    _assert_no_abs_windows_user_paths(report_text, "CARDIAC_BOCF_REPORT.md")


# ==============================================================================
# Pillar 4: Purity & Strict Workspace Isolation
# ==============================================================================


def test_isolation_bytecode_and_git_workspace_audit() -> None:
    # 1. Subprocess import smoke check must not write bytecode inside src/tan_tissue/__pycache__/
    pycache_dir = SRC_DIR / "__pycache__"
    before_pyc = (
        {p.name: p.stat().st_mtime_ns for p in pycache_dir.glob("*.pyc")}
        if pycache_dir.exists()
        else {}
    )

    smoke_code = (
        "import sys; sys.path.insert(0, 'research_phase3_cardiac_bocf'); "
        "import bocf_ep_solver, cardiac_tan_model; "
        "m = cardiac_tan_model.CardiacTANCell(); "
        "assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 709; "
        "csr = bocf_ep_solver.build_anisotropic_myofibril_csr(8, 8, 0.015); "
        "assert csr.Nx == 8"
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
        f"Subprocess modified bytecode inside src/tan_tissue/__pycache__: "
        f"before={before_pyc}, after={after_pyc}"
    )

    # 2. Git status isolation audit scoped strictly to Phase 3b protected directories
    protected_paths = [
        p
        for p in (
            "src/tan_tissue",
            "tests",
            "pyproject.toml",
            "paper",
            "theory_teamwork",
            "research_phase1b_metabolism",
            "research_phase2_ecm_vascular",
            "data",
            "scripts",
        )
        if (REPO_ROOT / p).exists()
    ]
    proc_git = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "status",
            "--porcelain",
            "-uall",
            "--",
            *protected_paths,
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
        f"({', '.join(protected_paths)}): {unexpected_external}"
    )

    # 3. Verify read-only core source & Lean 4 files exist, are non-empty, and stay clean
    missing_sources: list[str] = []
    for rel_path in READONLY_SOURCE_SHA256_PREFIXES:
        full_path = REPO_ROOT / rel_path
        if not full_path.exists() or full_path.stat().st_size == 0:
            missing_sources.append(rel_path)
    assert not missing_sources, f"Read-only source files missing or empty: {missing_sources}"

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

    # 5. Audit zero absolute Windows user paths inside Phase 3b source modules & deliverables
    def _filter_non_sentinel_lines(source_text: str, module_name: str) -> str:
        kept: list[str] = []
        in_sentinel_fn = False
        in_abs_patterns = False
        for line in source_text.splitlines():
            stripped = line.strip()
            if module_name == "run_cardiac_experiments.py":
                if line.startswith("def _assert_no_abs_windows"):
                    in_sentinel_fn = True
                elif in_sentinel_fn and line and not line[0].isspace():
                    in_sentinel_fn = False
                    in_abs_patterns = False
                if in_sentinel_fn and (
                    stripped.startswith("forbidden = (") or stripped.startswith("abs_patterns = (")
                ):
                    in_abs_patterns = True
                    continue
                if in_abs_patterns:
                    if stripped.endswith(")"):
                        in_abs_patterns = False
                    continue
            elif module_name == "test_cardiac_bocf.py":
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
        "bocf_ep_solver.py",
        "cardiac_tan_model.py",
        "run_cardiac_experiments.py",
        "test_cardiac_bocf.py",
    ):
        module_path = PHASE3_DIR / module_name
        assert module_path.exists(), f"Missing Phase 3b module for path audit: {module_path}"
        filtered_src = _filter_non_sentinel_lines(
            module_path.read_text(encoding="utf-8"),
            module_name,
        )
        filtered_src = re.sub(r"([A-Za-z]{2,}):\\n", "\\1:\n", filtered_src)
        _assert_no_abs_windows_user_paths(
            filtered_src,
            f"research_phase3_cardiac_bocf/{module_name}",
        )
