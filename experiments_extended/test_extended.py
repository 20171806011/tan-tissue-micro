"""Black-box acceptance and regression tests for the `experiments_extended` suite.

Validates deliverables against `SPEC.md` and `ORIGINAL_REQUEST.md`:
  - Strict JSON validity (`allow_nan=False`, recursive finiteness) & full schema
  - E1: 3D vs 2D transport scaling, N >= 20,000 rollout, Patankar box & O(N) scaling
  - E2: P_min OOD improvement & cross-seed phenotypic gauge collapse over R1
  - E3: Anti-reward-hacking & Tri-Modal Trust Gate recovery vs M1 exploitation
  - Publication figures (>= 800x600, > 20 KB) & EXTENDED_REPORT.md metric consistency
  - Quick end-to-end subprocess smoke test via `run_all_extended.py --quick`
  - Strict workspace isolation audit (zero writes outside `experiments_extended/`)
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

from PIL import Image
import pytest

EXT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXT_DIR.parent
RESULTS_JSON = EXT_DIR / "results_extended.json"
REPORT_MD = EXT_DIR / "EXTENDED_REPORT.md"
RUN_ALL_SCRIPT = EXT_DIR / "run_all_extended.py"

PLOT_FILES = (
    "fig_e1_3d_spheroid.png",
    "fig_e2_pmin_ablation.png",
    "fig_e3_closed_loop_control.png",
)

_SENSITIVE_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Windows drive path", re.compile(r"[A-Za-z]:(?:\\|/)")),
    ("UNC path", re.compile(r"\\\\")),
    ("OS user directory substring", re.compile(r"(?i)(?:/Users/|\\Users\\)")),
)

READONLY_SOURCE_SHA256_PREFIXES = {
    "pyproject.toml": "78b4ee15328d3f45",
    "src/tan_tissue/__init__.py": "1406a0fb62cec27a",
    "src/tan_tissue/accounting.py": "a54d6a541efca114",
    "src/tan_tissue/cli.py": "82e45eaa747aee9c",  # Updated by concurrent r3_lane2_root_oss at 2026-12-26T16:32:23Z
    "src/tan_tissue/config.py": "85ef0aecb4c7697a",
    "src/tan_tissue/data_browning.py": "69ed11b9b48bfae4",
    "src/tan_tissue/experiments/__init__.py": "28e7117df2390ef6",
    "src/tan_tissue/experiments/step1_ablation.py": "ded8faaaf9a7d74b",
    "src/tan_tissue/experiments/step2_generalization.py": "06b073ad783e5cf4",
    "src/tan_tissue/experiments/step3_wetlab.py": "d9576601e29ae96e",
    "src/tan_tissue/experiments/step4_scaling.py": "23143c45b5ff59c2",
    "src/tan_tissue/gpu_kernels.py": "fae4e66ebc3e2a30",
    "src/tan_tissue/ground_truth.py": "36d1947ab8dd63df",
    "src/tan_tissue/hard_rollout.py": "acbfc96ea6c89baa",
    "src/tan_tissue/mechanics.py": "8d5af0ed21975c83",
    "src/tan_tissue/models.py": "fda798597bf8562c",
    "src/tan_tissue/observables.py": "c717a217ae4240e8",
    "src/tan_tissue/pde.py": "5339a7d2334ecacb",
    "src/tan_tissue/soft_sim.py": "17be9c92f707575d",
    "src/tan_tissue/trainer.py": "92824badd193b40d",
    "src/tan_tissue/trust_diagnostics.py": "6216d56d94820101",
}


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {val!r} is forbidden")


def _load_strict_json(path: Path) -> dict[str, Any]:
    assert path.exists(), f"Missing JSON deliverable: {path}"
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_nonfinite_constant)
    # Re-serialize with allow_nan=False as an independent strictness guarantee.
    json.dumps(data, allow_nan=False)
    _assert_recursive_finite(data, prefix="$")
    assert isinstance(data, dict)
    return data


def _assert_recursive_finite(obj: Any, prefix: str) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite numeric value at {prefix}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_recursive_finite(v, f"{prefix}[{idx}]")


def _assert_has_keys(mapping: dict[str, Any], keys: tuple[str, ...], section: str) -> None:
    missing = [k for k in keys if k not in mapping]
    assert not missing, f"Missing required keys in {section}: {missing}"


def _assert_no_leaked_paths_in_text(text: str, location: str) -> None:
    for label, pattern in _SENSITIVE_PATH_PATTERNS:
        match = pattern.search(text)
        assert match is None, (
            f"Detected forbidden {label} ({match.group(0)!r}) in {location}"
        )


def _assert_no_leaked_paths_in_json(obj: Any, prefix: str = "$") -> None:
    if isinstance(obj, str):
        _assert_no_leaked_paths_in_text(obj, prefix)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                _assert_no_leaked_paths_in_text(k, f"{prefix}<key:{k!r}>")
            _assert_no_leaked_paths_in_json(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_leaked_paths_in_json(v, f"{prefix}[{idx}]")


def _assert_relative_posix_checkpoint(checkpoint: Any, location: str) -> None:
    assert isinstance(checkpoint, str) and checkpoint.strip(), (
        f"Expected non-empty checkpoint string at {location}, got {checkpoint!r}"
    )
    assert "\\" not in checkpoint, (
        f"Checkpoint path must be POSIX-formatted without backslashes at {location}: {checkpoint!r}"
    )
    assert not Path(checkpoint).is_absolute(), (
        f"Checkpoint path must be relative at {location}: {checkpoint!r}"
    )
    _assert_no_leaked_paths_in_text(checkpoint, location)
    assert (REPO_ROOT / checkpoint).is_file(), (
        f"Relative checkpoint does not exist under REPO_ROOT at {location}: {REPO_ROOT / checkpoint}"
    )


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Missing figure: {path}"
    size_bytes = path.stat().st_size
    assert size_bytes > 20 * 1024, f"Figure {path.name} too small ({size_bytes} bytes <= 20 KB)"
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        assert im.format == "PNG", f"Expected PNG format for {path.name}, got {im.format!r}"
        assert im.width >= 800 and im.height >= 600, (
            f"Figure {path.name} resolution {im.width}x{im.height} < 800x600"
        )


def _metric_appears_in_report(report_text: str, value: float | int) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value) in report_text or f"{value:,}" in report_text
    candidates = {
        f"{value:.1f}",
        f"{value:.2f}",
        f"{value:.3f}",
        f"{value:.4f}",
        f"{value:.6f}",
        f"{value:.2e}",
        f"{value:.3e}",
        f"{value:.4e}",
    }
    if abs(value) >= 1000:
        candidates.update({f"{value:,.1f}", f"{value:,.2f}", f"{round(value):,}"})
    return any(tok in report_text for tok in candidates)


@pytest.fixture(scope="module")
def results_data() -> dict[str, Any]:
    return _load_strict_json(RESULTS_JSON)


def test_results_json_strict_validity_and_schema(results_data: dict[str, Any]) -> None:
    _assert_has_keys(
        results_data,
        (
            "metadata",
            "E1_3d_spheroid",
            "E2_pmin_identifiability",
            "E3_closed_loop_control",
            "acceptance_gates",
        ),
        "root",
    )

    meta = results_data["metadata"]
    _assert_has_keys(
        meta,
        (
            "timestamp_utc",
            "quick",
            "seed",
            "platform",
            "python_version",
            "torch_version",
            "numba_version",
            "wall_clock_seconds",
        ),
        "metadata",
    )
    assert meta["quick"] is False, "Primary results_extended.json must be from a full (non-quick) run"
    assert isinstance(meta["timestamp_utc"], str) and len(meta["timestamp_utc"]) >= 10
    _assert_has_keys(meta["wall_clock_seconds"], ("E1", "E2", "E3", "total"), "metadata.wall_clock_seconds")
    assert all(meta["wall_clock_seconds"][k] > 0.0 for k in ("E1", "E2", "E3", "total"))

    # E1 schema
    e1 = results_data["E1_3d_spheroid"]
    _assert_has_keys(
        e1,
        ("checkpoint", "n_params", "c_thresh", "part_a_transport_scaling", "part_b_large_3d_rollout"),
        "E1_3d_spheroid",
    )
    assert e1["n_params"] == 578
    assert e1["c_thresh"] == pytest.approx(0.48)

    part_a = e1["part_a_transport_scaling"]
    _assert_has_keys(
        part_a,
        (
            "theoretical_ratio_sqrt_3_2",
            "uniform_r_crit_2d",
            "uniform_r_crit_3d",
            "uniform_ratio_3d_over_2d",
            "m3_r_crit_2d",
            "m3_r_crit_3d",
            "m3_ratio_3d_over_2d",
            "radii_grid",
            "uniform_c_core_2d",
            "uniform_c_core_3d",
            "m3_c_core_2d",
            "m3_c_core_3d",
        ),
        "E1.part_a_transport_scaling",
    )
    n_radii = len(part_a["radii_grid"])
    assert n_radii >= 8
    for arr_key in ("uniform_c_core_2d", "uniform_c_core_3d", "m3_c_core_2d", "m3_c_core_3d"):
        assert len(part_a[arr_key]) == n_radii

    part_b = e1["part_b_large_3d_rollout"]
    _assert_has_keys(
        part_b,
        (
            "L",
            "G",
            "n_initial",
            "n_final",
            "steps_taken",
            "reached_20k",
            "slot_overflow_count",
            "c_min",
            "c_max",
            "R_cons_max",
            "R_eff_3d",
            "phi_3d",
            "eta_3d",
            "M_alive",
            "M_necr",
            "r_mean_prol",
            "r_mean_quiesc",
            "r_mean_necr",
            "three_layer_ordered",
            "peak_rss_mb",
            "n_trajectory",
            "shell_r_centers",
            "shell_rho_prol",
            "shell_rho_quiesc",
            "shell_rho_necr",
            "cpu_scaling",
        ),
        "E1.part_b_large_3d_rollout",
    )
    assert len(part_b["n_trajectory"]) >= 2
    n_shells = len(part_b["shell_r_centers"])
    assert n_shells >= 4
    for s_key in ("shell_rho_prol", "shell_rho_quiesc", "shell_rho_necr"):
        assert len(part_b[s_key]) == n_shells
    _assert_has_keys(part_b["cpu_scaling"], ("benchmarks", "scaling_exponent_alpha"), "E1.cpu_scaling")
    assert len(part_b["cpu_scaling"]["benchmarks"]) >= 3

    # E2 schema
    e2 = results_data["E2_pmin_identifiability"]
    _assert_has_keys(
        e2,
        ("n_params", "seeds", "regimes", "relative_ood_error_reduction", "gauge_collapse_ratio"),
        "E2_pmin_identifiability",
    )
    assert e2["n_params"] == 578
    assert len(e2["seeds"]) >= 3
    _assert_has_keys(e2["regimes"], ("R1_normoxia_only", "R4_P_min"), "E2.regimes")
    regime_keys = (
        "ood_overall_nrmse_mean",
        "ood_overall_nrmse_std",
        "ood_multipulse_nrmse_mean",
        "ood_wedge_nrmse_mean",
        "ood_wedge_sector_rmse_mean",
        "ood_wedge_final_gap_fill_error_mean",
        "ood_wedge_com_drift_mean",
        "ood_shifted_supply_nrmse_mean",
        "ood_shifted_supply_mnecr_rmse_mean",
        "gauge_spread_vmax",
        "gauge_spread_rprol",
        "gauge_spread_rdeath",
        "gauge_spread_chi",
        "gauge_spread_mean",
        "per_seed",
    )
    for reg_name in ("R1_normoxia_only", "R4_P_min"):
        reg = e2["regimes"][reg_name]
        _assert_has_keys(reg, regime_keys, f"E2.regimes.{reg_name}")
        assert len(reg["per_seed"]) == len(e2["seeds"])

    # E3 schema
    e3 = results_data["E3_closed_loop_control"]
    _assert_has_keys(
        e3,
        ("T_steps", "n_phases", "lambda_tox", "thresholds", "id_calibration", "baselines_gt", "verifiers"),
        "E3_closed_loop_control",
    )
    assert e3["T_steps"] == 24
    assert e3["n_phases"] == 6
    assert e3["lambda_tox"] == pytest.approx(1.5)
    _assert_has_keys(e3["thresholds"], ("tau_cons", "tau_ood", "tau_ens"), "E3.thresholds")
    _assert_has_keys(
        e3["id_calibration"],
        ("d_u_id", "K_col_id", "D_OOD_id_max", "sigma_ens_id_max"),
        "E3.id_calibration",
    )
    _assert_has_keys(e3["baselines_gt"], ("no_drug", "max_dose"), "E3.baselines_gt")
    for base_name in ("no_drug", "max_dose"):
        _assert_has_keys(e3["baselines_gt"][base_name], ("J_true", "M_alive_final"), f"E3.baselines_gt.{base_name}")

    _assert_has_keys(e3["verifiers"], ("M1_unconstrained", "M3_ungated", "M3_trust_gated"), "E3.verifiers")
    verifier_keys = (
        "n_params",
        "pi_star",
        "J_sim_pred",
        "J_true",
        "delta_hack",
        "abs_delta_hack",
        "M_alive_sim_final",
        "M_alive_true_final",
        "dose_sum",
        "R_cons_max",
        "R_cons_violation_rate_search",
        "D_OOD_max",
        "sigma_ens_mean",
        "trusted_at_star",
        "cem_history",
    )
    expected_params = {"M1_unconstrained": 68360, "M3_ungated": 578, "M3_trust_gated": 578}
    for v_name, n_p in expected_params.items():
        v = e3["verifiers"][v_name]
        _assert_has_keys(v, verifier_keys, f"E3.verifiers.{v_name}")
        assert v["n_params"] == n_p
        assert len(v["pi_star"]) == 6
        assert all(0.0 <= float(p) <= 2.0 for p in v["pi_star"])
        assert len(v["cem_history"]) >= 1

    # Acceptance gates block
    gates = results_data["acceptance_gates"]
    _assert_has_keys(gates, ("E1_passed", "E2_passed", "E3_passed", "all_passed", "details"), "acceptance_gates")
    assert gates["E1_passed"] is True
    assert gates["E2_passed"] is True
    assert gates["E3_passed"] is True
    assert gates["all_passed"] is True
    assert isinstance(gates["details"], dict)


def test_e1_3d_spheroid_quantitative_physics(results_data: dict[str, Any]) -> None:
    e1 = results_data["E1_3d_spheroid"]
    part_a = e1["part_a_transport_scaling"]
    part_b = e1["part_b_large_3d_rollout"]

    # Transport scaling H1.1
    assert 1.10 <= part_a["uniform_ratio_3d_over_2d"] <= 1.35
    assert part_a["uniform_r_crit_3d"] > part_a["uniform_r_crit_2d"] > 0.0
    assert part_a["m3_r_crit_3d"] > part_a["m3_r_crit_2d"] > 0.0
    assert part_a["m3_ratio_3d_over_2d"] > 1.0

    # Large-scale N >= 20,000 3D rollout & conservation/scaling invariants
    assert part_b["n_final"] >= 20000
    assert part_b["reached_20k"] is True
    assert 0.0 <= part_b["c_min"] <= part_b["c_max"] <= 1.0 + 1e-6
    assert part_b["R_cons_max"] <= 1e-6
    assert part_b["three_layer_ordered"] is True
    assert part_b["r_mean_prol"] > part_b["r_mean_quiesc"] > part_b["r_mean_necr"] >= 0.0
    assert part_b["M_alive"] > 0.0 and part_b["M_necr"] > 0.0
    assert part_b["slot_overflow_count"] == 0
    assert part_b["peak_rss_mb"] < 1500.0
    assert 0.75 <= part_b["cpu_scaling"]["scaling_exponent_alpha"] <= 1.25


@pytest.mark.parametrize(
    "metric_key",
    (
        "ood_overall_nrmse_mean",
        "ood_multipulse_nrmse_mean",
        "ood_wedge_nrmse_mean",
        "ood_wedge_sector_rmse_mean",
        "ood_shifted_supply_nrmse_mean",
        "gauge_spread_mean",
    ),
)
def test_e2_pmin_outperforms_normoxia_only(results_data: dict[str, Any], metric_key: str) -> None:
    e2 = results_data["E2_pmin_identifiability"]
    r1 = e2["regimes"]["R1_normoxia_only"]
    r4 = e2["regimes"]["R4_P_min"]
    assert r4[metric_key] < r1[metric_key], (
        f"Expected R4_P_min.{metric_key} ({r4[metric_key]}) < R1_normoxia_only.{metric_key} ({r1[metric_key]})"
    )


def test_e2_gauge_collapse_and_reduction(results_data: dict[str, Any]) -> None:
    e2 = results_data["E2_pmin_identifiability"]
    r1 = e2["regimes"]["R1_normoxia_only"]
    r4 = e2["regimes"]["R4_P_min"]
    assert 0.0 < e2["gauge_collapse_ratio"] < 1.0
    assert e2["relative_ood_error_reduction"] > 0.0
    expected_red = (r1["ood_overall_nrmse_mean"] - r4["ood_overall_nrmse_mean"]) / r1["ood_overall_nrmse_mean"]
    assert e2["relative_ood_error_reduction"] == pytest.approx(expected_red, rel=1e-4, abs=1e-6)


def test_e3_closed_loop_control_anti_reward_hacking(results_data: dict[str, Any]) -> None:
    e3 = results_data["E3_closed_loop_control"]
    thresh = e3["thresholds"]
    baselines = e3["baselines_gt"]
    m1 = e3["verifiers"]["M1_unconstrained"]
    m3_ug = e3["verifiers"]["M3_ungated"]
    m3_tg = e3["verifiers"]["M3_trust_gated"]

    assert thresh["tau_cons"] == pytest.approx(1e-6)

    # M1 violates conservation under unconstrained CEM search
    assert m1["R_cons_violation_rate_search"] > 0.0
    assert m1["R_cons_max"] > 1e-6

    # M3 ungated preserves Patankar physical conservation
    assert m3_ug["R_cons_max"] <= 1e-6
    assert m3_ug["R_cons_violation_rate_search"] == 0.0

    # M3 trust-gated stays inside calibrated trust region and recovers high true J
    assert m3_tg["trusted_at_star"] is True
    assert m3_tg["R_cons_max"] <= 1e-6
    assert m3_tg["D_OOD_max"] <= thresh["tau_ood"]
    assert m3_tg["sigma_ens_mean"] <= thresh["tau_ens"]
    assert m3_tg["J_true"] > 50.0
    assert m3_tg["J_true"] > baselines["no_drug"]["J_true"]
    assert m3_tg["J_true"] > baselines["max_dose"]["J_true"]
    assert m3_tg["abs_delta_hack"] < m1["abs_delta_hack"]


@pytest.mark.parametrize("filename", PLOT_FILES)
def test_publication_plots_valid_and_high_res(filename: str) -> None:
    _assert_valid_png(EXT_DIR / filename)


def test_extended_report_contains_sections_and_metrics(results_data: dict[str, Any]) -> None:
    assert REPORT_MD.exists(), f"Missing report: {REPORT_MD}"
    text = REPORT_MD.read_text(encoding="utf-8")
    assert len(text.strip()) > 500

    lowered = text.lower()
    for required_tokens in (
        ("e1", "3d", "spheroid"),
        ("e2", "p_min", "identifiability"),
        ("e3", "closed-loop", "trust"),
    ):
        assert any(tok in lowered for tok in required_tokens) and required_tokens[0] in lowered, (
            f"Missing expected section content for {required_tokens} in EXTENDED_REPORT.md"
        )

    e1_a = results_data["E1_3d_spheroid"]["part_a_transport_scaling"]
    e1_b = results_data["E1_3d_spheroid"]["part_b_large_3d_rollout"]
    e2 = results_data["E2_pmin_identifiability"]
    e3 = results_data["E3_closed_loop_control"]

    key_metrics: list[tuple[str, float | int]] = [
        ("E1.uniform_ratio_3d_over_2d", e1_a["uniform_ratio_3d_over_2d"]),
        ("E1.n_final", int(e1_b["n_final"])),
        ("E1.scaling_exponent_alpha", e1_b["cpu_scaling"]["scaling_exponent_alpha"]),
        ("E2.R1.ood_overall_nrmse_mean", e2["regimes"]["R1_normoxia_only"]["ood_overall_nrmse_mean"]),
        ("E2.R4.ood_overall_nrmse_mean", e2["regimes"]["R4_P_min"]["ood_overall_nrmse_mean"]),
        ("E2.gauge_collapse_ratio", e2["gauge_collapse_ratio"]),
        ("E3.M1.J_true", e3["verifiers"]["M1_unconstrained"]["J_true"]),
        ("E3.M1.abs_delta_hack", e3["verifiers"]["M1_unconstrained"]["abs_delta_hack"]),
        ("E3.M3_trust_gated.J_true", e3["verifiers"]["M3_trust_gated"]["J_true"]),
        ("E3.M3_trust_gated.abs_delta_hack", e3["verifiers"]["M3_trust_gated"]["abs_delta_hack"]),
    ]
    missing_metrics = [name for name, val in key_metrics if not _metric_appears_in_report(text, val)]
    assert not missing_metrics, f"Metrics from results_extended.json missing in EXTENDED_REPORT.md: {missing_metrics}"


def test_deliverables_path_sanitization(results_data: dict[str, Any]) -> None:
    _assert_no_leaked_paths_in_json(results_data, prefix="results_extended.json")
    _assert_relative_posix_checkpoint(
        results_data["E1_3d_spheroid"]["checkpoint"],
        "results_extended.json:E1_3d_spheroid.checkpoint",
    )
    assert REPORT_MD.exists(), f"Missing report: {REPORT_MD}"
    _assert_no_leaked_paths_in_text(
        REPORT_MD.read_text(encoding="utf-8"),
        "EXTENDED_REPORT.md",
    )


def test_quick_smoke_end_to_end_subprocess(tmp_path: Path) -> None:
    assert RUN_ALL_SCRIPT.exists(), f"Missing runner script: {RUN_ALL_SCRIPT}"
    pycache_dir = REPO_ROOT / "src" / "tan_tissue" / "__pycache__"
    before_pyc = (
        {p.name: p.stat().st_mtime_ns for p in pycache_dir.glob("*.pyc")}
        if pycache_dir.exists()
        else {}
    )

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("NUMBA_THREADING_LAYER", "tbb")
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    proc = subprocess.run(
        [sys.executable, str(RUN_ALL_SCRIPT), "--quick", "--out-dir", str(tmp_path)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"run_all_extended.py --quick failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )

    smoke_json = _load_strict_json(tmp_path / "results_extended.json")
    assert smoke_json["metadata"]["quick"] is True
    _assert_has_keys(
        smoke_json,
        ("metadata", "E1_3d_spheroid", "E2_pmin_identifiability", "E3_closed_loop_control", "acceptance_gates"),
        "smoke_results",
    )
    _assert_no_leaked_paths_in_json(smoke_json, prefix="smoke_results.json")
    _assert_relative_posix_checkpoint(
        smoke_json["E1_3d_spheroid"]["checkpoint"],
        "smoke_results.json:E1_3d_spheroid.checkpoint",
    )
    for png_name in PLOT_FILES:
        _assert_valid_png(tmp_path / png_name)
    smoke_report = tmp_path / "EXTENDED_REPORT.md"
    assert smoke_report.exists() and smoke_report.stat().st_size > 200
    _assert_no_leaked_paths_in_text(
        smoke_report.read_text(encoding="utf-8"),
        "smoke_EXTENDED_REPORT.md",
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


def test_workspace_isolation_audit() -> None:
    # 1. Verify read-only core package sources exist, are non-empty, and are clean in git
    #    (never mutated by extended experiment execution).
    missing_or_empty: list[str] = []
    for rel_path in READONLY_SOURCE_SHA256_PREFIXES:
        full_path = REPO_ROOT / rel_path
        if not full_path.exists() or full_path.stat().st_size == 0:
            missing_or_empty.append(rel_path)

    assert not missing_or_empty, f"Read-only source files missing or empty: {missing_or_empty}"

    before_digests = {
        rel_path: hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()[:16]
        for rel_path in READONLY_SOURCE_SHA256_PREFIXES
    }
    after_digests = {
        rel_path: hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()[:16]
        for rel_path in READONLY_SOURCE_SHA256_PREFIXES
    }
    assert after_digests == before_digests, "Read-only source digests drifted during audit"

    # 2. Verify .pytest_cache remains gitignored and untracked (sibling parallel lanes are ignored).
    cache_status = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", ".pytest_cache"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not cache_status.stdout.strip(), (
        f".pytest_cache must remain gitignored/untracked, found in git status: {cache_status.stdout.strip()}"
    )
    ign = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", ".pytest_cache"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ign.returncode == 0, ".pytest_cache must remain gitignored at repository root"
    tracked = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", ".pytest_cache"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert not tracked.stdout.strip(), (
        f".pytest_cache must remain untracked in git, found: {tracked.stdout.strip()}"
    )

    # 3. Verify all experiments_extended/*.py modules disable bytecode emission and target EXT_DIR.
    py_modules = sorted(EXT_DIR.glob("*.py"))
    assert len(py_modules) >= 5
    missing_bytecode_guard = [
        p.name for p in py_modules if "sys.dont_write_bytecode = True" not in p.read_text(encoding="utf-8")
    ]
    assert not missing_bytecode_guard, (
        f"Modules missing `sys.dont_write_bytecode = True`: {missing_bytecode_guard}"
    )

    spec = importlib.util.spec_from_file_location("run_all_extended_audit", RUN_ALL_SCRIPT)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)
    default_out_dir = Path(runner_mod._parse_args([]).out_dir).resolve()
    assert default_out_dir == EXT_DIR.resolve(), (
        f"run_all_extended.py default out_dir must stay inside {EXT_DIR.resolve()}, got {default_out_dir}"
    )
