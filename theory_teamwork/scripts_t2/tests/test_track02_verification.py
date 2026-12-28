"""Black-box acceptance, mathematical invariant, CLI, and report-consistency tests for Track 2."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

THEORY_DIR: Path = Path(__file__).resolve().parents[2]
SCRIPTS_DIR: Path = THEORY_DIR / "scripts_t2"
SUMMARY_JSON_PATH: Path = SCRIPTS_DIR / "verification_summary.json"
REPORT_MD_PATH: Path = THEORY_DIR / "track02_identifiability_and_tan_theorems.md"

if str(THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(THEORY_DIR))

from scripts_t2 import verify_identifiability as vi  # noqa: E402
from scripts_t2.models_rd import (  # noqa: E402
    DEFAULT_THETA,
    DEFAULT_THETA_VEC,
    THETA_NAMES,
    analyze_fim,
    compute_normalized_jacobian,
    simulate_protocol,
)


def _theta_with(**overrides: float) -> np.ndarray:
    params = dict(DEFAULT_THETA)
    params.update(overrides)
    return np.array([params[name] for name in THETA_NAMES], dtype=np.float64)


@pytest.fixture(scope="module")
def jacobians_by_protocol() -> Dict[str, np.ndarray]:
    protocols = ("P1_normoxia", "P2_hypoxia", "P3_pulsed", "P4_wedge_cut")
    return {
        prot: compute_normalized_jacobian(DEFAULT_THETA_VEC, [prot])
        for prot in protocols
    }


@pytest.fixture(scope="module")
def committed_summary() -> Dict[str, Any]:
    assert SUMMARY_JSON_PATH.is_file(), f"Missing {SUMMARY_JSON_PATH}"
    return json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Analytical Gauge & Lie Symmetry Invariance (Black-Box Tests on models_rd)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1.7, 2.5])
def test_g1_dc_vmax_lie_scaling_invariance_and_breaking(alpha: float) -> None:
    """G1: (D_c, V_max) -> (alpha * D_c, alpha * V_max) is exact in elliptic P1/P2 and breaks in parabolic P3."""
    theta_scaled = _theta_with(
        D_c=alpha * DEFAULT_THETA["D_c"],
        V_max=alpha * DEFAULT_THETA["V_max"],
    )

    for prot in ("P1_normoxia", "P2_hypoxia"):
        obs_base = simulate_protocol(DEFAULT_THETA_VEC, prot)
        obs_scaled = simulate_protocol(theta_scaled, prot)
        max_diff = float(np.max(np.abs(obs_scaled - obs_base)))
        assert max_diff < 1e-11, f"{prot} violated G1 invariance for alpha={alpha}: max_diff={max_diff}"

    obs_p3_base = simulate_protocol(DEFAULT_THETA_VEC, "P3_pulsed")
    obs_p3_scaled = simulate_protocol(theta_scaled, "P3_pulsed")
    p3_diff = float(np.max(np.abs(obs_p3_scaled - obs_p3_base)))
    assert p3_diff > 1e-3, f"P3_pulsed failed to break G1 for alpha={alpha}: diff={p3_diff}"


@pytest.mark.parametrize("chi_pert", [0.001, 0.12])
def test_g3_radial_chemotaxis_gauge_invariance_and_wedge_breaking(chi_pert: float) -> None:
    """G3: chi is exactly unobservable (0.0 diff) in P1..P3 and strictly observable in P4_wedge_cut."""
    theta_pert = _theta_with(chi=chi_pert)

    for prot in ("P1_normoxia", "P2_hypoxia", "P3_pulsed"):
        obs_base = simulate_protocol(DEFAULT_THETA_VEC, prot)
        obs_pert = simulate_protocol(theta_pert, prot)
        max_diff = float(np.max(np.abs(obs_pert - obs_base)))
        assert max_diff == 0.0, f"{prot} leaked chi dependence: max_diff={max_diff}"

    obs_p4_base = simulate_protocol(DEFAULT_THETA_VEC, "P4_wedge_cut")
    obs_p4_pert = simulate_protocol(theta_pert, "P4_wedge_cut")
    p4_diff = float(np.max(np.abs(obs_p4_pert - obs_p4_base)))
    assert p4_diff > 1e-3, f"P4_wedge_cut failed to observe chi={chi_pert}: diff={p4_diff}"


@pytest.mark.parametrize(
    ("alpha_hyst", "lambda_hyst"),
    [(2.4, 0.15), (0.2, 1.2)],
)
def test_g4_constant_env_hysteresis_gauge_invariance_and_pulsed_breaking(
    alpha_hyst: float,
    lambda_hyst: float,
) -> None:
    """G4: (alpha_hyst, lambda_hyst) have zero effect in stationary P1/P2 (S_t == 0) and break in P3_pulsed."""
    theta_pert = _theta_with(alpha_hyst=alpha_hyst, lambda_hyst=lambda_hyst)

    for prot in ("P1_normoxia", "P2_hypoxia"):
        det_base = simulate_protocol(DEFAULT_THETA_VEC, prot, return_details=True)
        det_pert = simulate_protocol(theta_pert, prot, return_details=True)
        assert det_base["max_surprise"] == 0.0
        assert det_pert["max_surprise"] == 0.0
        max_diff = float(np.max(np.abs(det_pert["obs"] - det_base["obs"])))
        assert max_diff == 0.0, f"{prot} violated G4 invariance: max_diff={max_diff}"

    det_p3_base = simulate_protocol(DEFAULT_THETA_VEC, "P3_pulsed", return_details=True)
    det_p3_pert = simulate_protocol(theta_pert, "P3_pulsed", return_details=True)
    assert det_p3_base["max_surprise"] > 0.0
    p3_diff = float(np.max(np.abs(det_p3_pert["obs"] - det_p3_base["obs"])))
    assert p3_diff > 1e-3, f"P3_pulsed failed to break G4: diff={p3_diff}"


# ---------------------------------------------------------------------------
# 2. Jacobian / FIM Rank, Spectral Conditioning & Nullspace Algebra
# ---------------------------------------------------------------------------


def test_fim_rank_progression_and_nullspace_structure(
    jacobians_by_protocol: Dict[str, np.ndarray],
) -> None:
    """Verify R1 <= 6 < R2 == 7 <= 8, R3 == 10 (null == chi), R4 == 11 (kappa < 1e5), and FIM properties."""
    J_r1 = jacobians_by_protocol["P1_normoxia"]
    J_r2 = np.vstack([jacobians_by_protocol["P1_normoxia"], jacobians_by_protocol["P2_hypoxia"]])
    J_r3 = np.vstack([J_r2, jacobians_by_protocol["P3_pulsed"]])
    J_r4 = np.vstack([J_r3, jacobians_by_protocol["P4_wedge_cut"]])

    fim_r1 = analyze_fim(J_r1, svd_tol=1e-6)
    fim_r2 = analyze_fim(J_r2, svd_tol=1e-6)
    fim_r3 = analyze_fim(J_r3, svd_tol=1e-6)
    fim_r4 = analyze_fim(J_r4, svd_tol=1e-6)

    assert fim_r1["rank"] <= 6
    assert fim_r1["rank"] < fim_r2["rank"] == 7 <= 8
    assert fim_r2["rank"] < fim_r3["rank"] == 10
    assert fim_r4["rank"] == 11
    assert fim_r4["nullity"] == 0
    assert fim_r4["condition_number_J"] < 1e5
    assert fim_r4["sigma_ratio"] > 1e-5

    chi_idx = THETA_NAMES.index("chi")
    v_null_r3 = np.asarray(fim_r3["nullspace_vectors"], dtype=np.float64)
    assert v_null_r3.shape == (1, len(THETA_NAMES))
    assert abs(v_null_r3[0, chi_idx]) > 0.99

    # G1 Lie direction (D_c, V_max) must lie inside R2 nullspace
    dv_lie = np.zeros(len(THETA_NAMES), dtype=np.float64)
    dv_lie[THETA_NAMES.index("D_c")] = 1.0 / math.sqrt(2.0)
    dv_lie[THETA_NAMES.index("V_max")] = 1.0 / math.sqrt(2.0)
    v_null_r2 = np.asarray(fim_r2["nullspace_vectors"], dtype=np.float64)
    assert float(np.linalg.norm(v_null_r2 @ dv_lie)) > 0.999

    # Fixed-D_c 10-parameter progression
    assert analyze_fim(J_r2[:, 1:], svd_tol=1e-6)["rank"] == 7
    assert analyze_fim(J_r3[:, 1:], svd_tol=1e-6)["rank"] == 9
    assert analyze_fim(J_r4[:, 1:], svd_tol=1e-6)["rank"] == 10

    # FIM symmetry, PSD/PD, nullspace orthonormality, and ||J @ v_null|| < 1e-8
    for name, J, fim in (("R1", J_r1, fim_r1), ("R2", J_r2, fim_r2), ("R3", J_r3, fim_r3), ("R4", J_r4, fim_r4)):
        F = J.T @ J
        assert np.allclose(F, F.T, atol=1e-12), f"{name} FIM not symmetric"
        eigs = np.linalg.eigvalsh(F)
        assert float(np.min(eigs)) >= -1e-12, f"{name} FIM has negative eigenvalue {np.min(eigs)}"

        v_null = np.asarray(fim["nullspace_vectors"], dtype=np.float64)
        if v_null.shape[0] > 0:
            gram = v_null @ v_null.T
            assert np.allclose(gram, np.eye(v_null.shape[0]), atol=1e-12), f"{name} nullspace not orthonormal"
            residuals = np.linalg.norm(J @ v_null.T, axis=0)
            assert float(np.max(residuals)) < 1e-8, f"{name} ||J v_null|| too large: {residuals}"
        else:
            assert float(np.min(eigs)) > 0.0, f"{name} full-rank FIM must be strictly positive definite"


# ---------------------------------------------------------------------------
# 3. Suite B & Suite C Independent Invariants & Determinism
# ---------------------------------------------------------------------------


def test_suite_b_and_c_determinism_and_invariants() -> None:
    """Verify exact seed determinism and all independent mathematical invariants in Suites B & C."""
    sb1 = vi._run_suite_b(n_trials=2000, seed=vi.SEED)
    sb2 = vi._run_suite_b(n_trials=2000, seed=vi.SEED)
    assert sb1 == sb2

    hits = sb1["intermediate_hit_rates"]
    assert hits["PositiveScalar"] == 0.0
    assert hits["SignedScalar"] == 0.0
    assert hits["Metric1D"] == 1.0
    assert hits["Metric1D_jittered"] == 1.0
    for gres in sb1["soft_softmax_bounds"].values():
        assert gres["bound_satisfaction_rate"] == 1.0
        assert gres["max_violation"] <= 1e-12

    sc1 = vi._run_suite_c(n_hist=20000, seed=vi.SEED)
    sc2 = vi._run_suite_c(n_hist=20000, seed=vi.SEED)
    assert sc1 == sc2

    assert sc1["M0_markov"]["max_probe_output_diff"] == 0.0
    assert sc1["1D_LIF"]["n_collision_pairs"] > 100
    assert sc1["1D_LIF"]["max_abs_K_minus_lambda_step"] < 1e-10
    assert sc1["1D_LIF"]["pct_K_gt_1"] == 0.0

    closed = sc1["TAN_Cell"]["gate_closed"]
    opened = sc1["TAN_Cell"]["gate_open"]
    assert closed["n_pairs"] > 100
    assert closed["max_abs_K_minus_lambda_step"] < 1e-10
    assert closed["pct_K_gt_1"] == 0.0
    assert opened["n_pairs"] > 100
    assert opened["median_K"] > 10.0
    assert opened["pct_K_gt_10"] > 50.0


def test_independent_p1a_metric_barrier_and_softmax_bound() -> None:
    """Independent black-box verification of P1-A Proposition 1 & 2 across arbitrary ordered keys."""
    rng = np.random.default_rng(12345)
    n_cases = 500
    n_keys = 5
    # Strictly ordered 5 keys in (0, 2)
    gaps = rng.uniform(0.05, 0.30, size=(n_cases, n_keys))
    keys = np.cumsum(gaps, axis=1)
    vals = rng.uniform(-1.0, 2.0, size=(n_cases, n_keys))
    alphas = rng.uniform(-5.0, 5.0, size=n_cases)

    # Proposition 2: any scalar multiplier alpha * k_j cannot uniquely maximize any intermediate key
    for m in range(1, n_keys - 1):
        scores = alphas[:, None] * keys
        max_others = np.max(np.delete(scores, m, axis=1), axis=1)
        assert not np.any(scores[:, m] > max_others)

    # Proposition 1: 1D metric -(q - k_j)^2 uniquely selects every intermediate key & obeys soft bound
    gamma = 18.0
    for m in range(1, n_keys - 1):
        q = keys[:, m]
        d_min = np.min(np.abs(np.delete(keys, m, axis=1) - q[:, None]), axis=1)
        s = -((q[:, None] - keys) ** 2)
        assert np.all(np.argmax(s, axis=1) == m)

        logits = gamma * s
        logits -= np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.sum(w, axis=1, keepdims=True)
        v_soft = np.sum(w * vals, axis=1)
        v_t = vals[:, m]
        M = np.max(np.abs(np.delete(vals, m, axis=1) - v_t[:, None]), axis=1)
        exp_term = (n_keys - 1) * np.exp(-gamma * (d_min ** 2))
        bound = M * (exp_term / (1.0 + exp_term))
        assert np.all(np.abs(v_soft - v_t) <= bound + 1e-12)


# ---------------------------------------------------------------------------
# 4. CLI Subprocess & JSON Schema Checks
# ---------------------------------------------------------------------------


def test_cli_verify_identifiability_check_and_schema(
    tmp_path: Path,
    committed_summary: Dict[str, Any],
) -> None:
    """Invoke CLI with --out-json <tmp> --check, validate schema, and compare with committed JSON."""
    out_json = tmp_path / "cli_summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts_t2/verify_identifiability.py",
            "--out-json",
            str(out_json),
            "--check",
        ],
        cwd=str(THEORY_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.is_file()

    cli_summary = json.loads(out_json.read_text(encoding="utf-8"))
    expected_top_keys = {"seed", "runtime_seconds", "suite_a", "suite_b", "suite_c", "gates"}
    assert expected_top_keys.issubset(cli_summary.keys())
    assert cli_summary["seed"] == 20261225
    assert cli_summary["runtime_seconds"] > 0.0
    assert cli_summary["gates"]["all_passed"] is True
    assert len(cli_summary["gates"]["checks"]) >= 16
    assert all(c["passed"] is True for c in cli_summary["gates"]["checks"])

    # Deterministic exact agreement with committed verification_summary.json (excluding runtime_seconds)
    for section in ("seed", "suite_a", "suite_b", "suite_c", "gates"):
        assert cli_summary[section] == committed_summary[section], f"Mismatch in {section}"


# ---------------------------------------------------------------------------
# 5. Report-vs-JSON Consistency Audit (Non-Skipping Gate 1 Check)
# ---------------------------------------------------------------------------


def _normalize_report(text: str) -> str:
    """Strip markdown emphasis and LaTeX markup for robust numeric-in-context checks."""
    cleaned = text
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    cleaned = cleaned.replace("**", "").replace("`", "")
    cleaned = cleaned.replace("$", " ")
    # Convert LaTeX scientific notation like 7.24 \times 10^{-11} -> 7.24e-11
    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*\\times\s*10\^\{?(-?\d+)\}?",
        lambda m: f"{m.group(1)}e{m.group(2)}",
        cleaned,
    )
    cleaned = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^}]*)\}", r"\1", cleaned)
    for cmd in ("kappa", "sigma", "lambda", "chi", "alpha", "gamma", "min", "max"):
        cleaned = cleaned.replace(f"\\{cmd}", cmd)
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\bR_([1-4])\b", r"R\1", cleaned)
    cleaned = re.sub(r"J_R_?([1-4])\b", r"J_R\1", cleaned)
    cleaned = cleaned.replace(r"\%", "%").replace(r"\approx", "=").replace(r"\le", "<=").replace(r"\ge", ">=")
    return cleaned


def _has_number_near(
    text: str,
    anchor_pattern: str,
    target: float,
    rel_tol: float = 0.015,
    abs_tol: float = 1e-12,
    window: int = 350,
) -> bool:
    """Return True if a numeric value matching `target` appears within `window` chars of `anchor_pattern`."""
    num_re = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
    for m in re.finditer(anchor_pattern, text, flags=re.IGNORECASE):
        start = max(0, m.start() - 80)
        end = min(len(text), m.end() + window)
        snippet = text[start:end]
        for nm in num_re.finditer(snippet):
            try:
                val = float(nm.group(0))
            except ValueError:
                continue
            if math.isclose(val, target, rel_tol=rel_tol, abs_tol=abs_tol):
                return True
    return False


def test_report_matches_verification_summary(committed_summary: Dict[str, Any]) -> None:
    """Fail if track02_identifiability_and_tan_theorems.md is missing or disagrees with verification_summary.json."""
    assert REPORT_MD_PATH.is_file(), (
        f"Missing M2 report deliverable: {REPORT_MD_PATH}"
    )
    raw = REPORT_MD_PATH.read_text(encoding="utf-8")
    norm = _normalize_report(raw)

    # Required theoretical milestones & frozen model budgets
    required_anchors = [
        r"Theorem\s+2\.1",
        r"Theorem\s+2\.2",
        r"Theorem\s+4\.1",
        r"578",
        r"588",
        r"68360",
        r"20261225",
        r"verification_summary\.json",
    ]
    for pat in required_anchors:
        assert re.search(pat, norm, flags=re.IGNORECASE), f"Report missing required anchor pattern: {pat}"

    sa = committed_summary["suite_a"]
    regs = sa["regimes"]
    fregs = sa["fixed_Dc_regimes"]

    # Suite A: ranks & key spectral quantities must match verification_summary.json
    assert _has_number_near(norm, r"\bR1\b", float(regs["R1"]["rank"]), rel_tol=0.0, abs_tol=0.0)
    assert _has_number_near(norm, r"\bR2\b", float(regs["R2"]["rank"]), rel_tol=0.0, abs_tol=0.0)
    assert _has_number_near(norm, r"\bR3\b", float(regs["R3"]["rank"]), rel_tol=0.0, abs_tol=0.0)
    assert _has_number_near(norm, r"\bR4\b", float(regs["R4"]["rank"]), rel_tol=0.0, abs_tol=0.0)

    assert _has_number_near(norm, r"\bR4\b|kappa\(J_?\{?R4\}?\)", float(regs["R4"]["condition_number_J"]), rel_tol=0.01)
    assert _has_number_near(norm, r"\bR4\b|sigma_?\{?\\?min\}?", float(regs["R4"]["sigma_min"]), rel_tol=0.02)
    assert _has_number_near(norm, r"\bR4\b|sigma_?\{?\\?max\}?", float(regs["R4"]["sigma_max"]), rel_tol=0.01)

    assert _has_number_near(norm, r"fixed[-_\s]?D_?c|R3_fixed_Dc", float(fregs["R3_fixed_Dc"]["rank"]), rel_tol=0.0, abs_tol=0.0)
    assert _has_number_near(norm, r"fixed[-_\s]?D_?c|R4_fixed_Dc", float(fregs["R4_fixed_Dc"]["rank"]), rel_tol=0.0, abs_tol=0.0)
    assert _has_number_near(norm, r"fixed[-_\s]?D_?c|R4_fixed_Dc", float(fregs["R4_fixed_Dc"]["condition_number_J"]), rel_tol=0.01)

    # Suite B: hit rates & trials
    sb = committed_summary["suite_b"]
    assert _has_number_near(norm, r"PositiveScalar", 100.0 * float(sb["intermediate_hit_rates"]["PositiveScalar"]), rel_tol=0.0, abs_tol=1e-6)
    assert _has_number_near(norm, r"SignedScalar", 100.0 * float(sb["intermediate_hit_rates"]["SignedScalar"]), rel_tol=0.0, abs_tol=1e-6)
    assert _has_number_near(norm, r"Metric1D", 100.0 * float(sb["intermediate_hit_rates"]["Metric1D"]), rel_tol=0.0, abs_tol=1e-6)

    # Suite C: hysteresis & state-collision metrics
    sc = committed_summary["suite_c"]
    assert _has_number_near(norm, r"lambda_?\{?step\}?|1D[-_\s]?LIF", float(sc["lambda_step"]), rel_tol=1e-3)
    assert _has_number_near(norm, r"gate[-_\s]?open|median_?K|median\s+K", float(sc["TAN_Cell"]["gate_open"]["median_K"]), rel_tol=0.01)
    assert _has_number_near(norm, r"gate[-_\s]?open|mean_?K|mean\s+K", float(sc["TAN_Cell"]["gate_open"]["mean_K"]), rel_tol=0.01)
    assert _has_number_near(norm, r"gate[-_\s]?open|pct_?K_?gt_?10|K\s*>\s*10", float(sc["TAN_Cell"]["gate_open"]["pct_K_gt_10"]), rel_tol=0.01)
    assert _has_number_near(norm, r"gate[-_\s]?open|3979", float(sc["TAN_Cell"]["gate_open"]["n_pairs"]), rel_tol=0.0, abs_tol=0.0)
    assert _has_number_near(norm, r"gate[-_\s]?closed|4000", float(sc["TAN_Cell"]["gate_closed"]["n_pairs"]), rel_tol=0.0, abs_tol=0.0)
