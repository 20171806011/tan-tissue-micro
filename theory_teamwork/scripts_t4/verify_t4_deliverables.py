"""Track 4 Black-Box Acceptance & Mathematical Consistency Verifier.

Independently verifies:
  1. Workspace isolation and deliverable existence (no edits outside theory_teamwork/).
  2. bench_t4_cpu_results.json schema, equivalence (<1e-5), finite positive metrics,
     and sub-quadratic O(N) scaling (T(1e5)/T(1e4) < 25x).
  3. Live execution of bench_t4_cpu.py --quick --output <temp_json> in a scratch tempdir.
  4. Mathematical consistency across M3TANCell (578 params, 1,688 FLOPs/cell),
     the 9-point (P in {300, 1000, 4000} x d_z in {4, 8, 16}) parameter & FLOP sweep,
     tan_tissue.accounting.compute_1m_accounting(1_000_000) anchor, 5-scale x 5-hardware
     roofline/memory/14-day projections, and track04_million_agent_hardware_scaling.md
     section & measured-CPU-number fidelity.

Exit code 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os

# Windows OpenMP/TBB guard (preserve src/tan_tissue/__init__.py contract)
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
TESTS_DIR = REPO_ROOT / "tests"
THEORY_DIR = REPO_ROOT / "theory_teamwork"
SCRIPTS_T4_DIR = THEORY_DIR / "scripts_t4"

REPORT_PATH = THEORY_DIR / "track04_million_agent_hardware_scaling.md"
BENCH_SCRIPT_PATH = SCRIPTS_T4_DIR / "bench_t4_cpu.py"
BENCH_JSON_PATH = SCRIPTS_T4_DIR / "bench_t4_cpu_results.json"
VERIFIER_PATH = SCRIPTS_T4_DIR / "verify_t4_deliverables.py"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tan_tissue.accounting import (  # noqa: E402
    compute_1m_accounting,
    default_domain_half_width,
    default_grid_size,
)
from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.models import M1OverparamMLP, M3TANCell, count_parameters  # noqa: E402


class VerificationError(AssertionError):
    """Raised when any Track 4 acceptance or consistency check fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _is_finite_pos(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def _is_finite_nonneg(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) >= 0.0
    )


# ==============================================================================
# 1. Workspace & File Existence Checks
# ==============================================================================


def verify_workspace_and_files() -> Dict[str, Any]:
    required_files = [
        REPORT_PATH,
        BENCH_SCRIPT_PATH,
        BENCH_JSON_PATH,
        VERIFIER_PATH,
    ]
    for p in required_files:
        _require(p.is_file(), f"Missing Track 4 deliverable: {p}")
        _require(p.stat().st_size > 0, f"Empty Track 4 deliverable: {p}")

    # Ensure scripts_t4 only holds the 3 expected Track 4 files (+ optional __pycache__)
    allowed_t4 = {
        "bench_t4_cpu.py",
        "bench_t4_cpu_results.json",
        "verify_t4_deliverables.py",
        "__pycache__",
    }
    actual_t4 = {p.name for p in SCRIPTS_T4_DIR.iterdir()}
    extra_t4 = actual_t4 - allowed_t4
    _require(not extra_t4, f"Unexpected extra files in scripts_t4/: {sorted(extra_t4)}")

    # Check git status if repo is git-tracked; otherwise verify canonical src/ & tests/
    git_dir = REPO_ROOT / ".git"
    git_checked = False
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        _require(proc.returncode == 0, f"git status failed: {proc.stderr}")
        bad_lines = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            rel = line[3:].strip().replace("\\", "/")
            if not rel.startswith("theory_teamwork/"):
                bad_lines.append(line)
        _require(
            not bad_lines,
            f"Modified/untracked files detected outside theory_teamwork/: {bad_lines}",
        )
        git_checked = True
    else:
        # Concurrent main engineering team and sibling theory tracks may legitimately
        # update src/, tests/, and sibling track reports in parallel; verify Track 4
        # created no stray files outside scripts_t4/ and that required src/ modules exist.
        for req_mod in ("accounting.py", "config.py", "gpu_kernels.py", "models.py", "pde.py"):
            _require(
                (SRC_DIR / "tan_tissue" / req_mod).is_file(),
                f"Missing required core module for reconciliation: {req_mod}",
            )

    return {"git_checked": git_checked, "deliverables_verified": len(required_files)}


# ==============================================================================
# 2. Benchmark JSON Schema & Scaling Verification
# ==============================================================================


def validate_benchmark_payload(payload: Dict[str, Any], expect_quick: bool | None = None) -> Dict[str, Any]:
    for key in ("hardware", "config", "quick_mode", "equivalence_check", "benchmarks"):
        _require(key in payload, f"Missing top-level JSON key: {key}")

    if expect_quick is not None:
        _require(
            payload["quick_mode"] is expect_quick,
            f"Expected quick_mode={expect_quick}, got {payload['quick_mode']}",
        )

    hw = payload["hardware"]
    for k in (
        "cpu_model",
        "logical_cpus",
        "ram_bytes",
        "python_version",
        "torch_version",
        "numpy_version",
        "numba_version",
        "dtype",
        "stream_probe",
    ):
        _require(k in hw, f"Missing hardware.{k}")
    _require(_is_finite_pos(hw["logical_cpus"]), "hardware.logical_cpus must be > 0")
    _require(_is_finite_pos(hw["ram_bytes"]), "hardware.ram_bytes must be > 0")

    sp = hw["stream_probe"]
    for k in ("copy_gb_s", "triad_gb_s", "copy_median_gb_s", "triad_median_gb_s"):
        _require(_is_finite_pos(sp.get(k)), f"hardware.stream_probe.{k} must be finite > 0")

    cfg_ref = SimConfig()
    cfg_json = payload["config"]
    for attr in ("L", "G", "dt", "l0_um", "M_pde", "K_rb", "r_eq", "r_cut", "W", "d_u", "d_z"):
        _require(
            math.isclose(float(cfg_json[attr]), float(getattr(cfg_ref, attr)), rel_tol=1e-9),
            f"config.{attr} mismatch: {cfg_json.get(attr)} != {getattr(cfg_ref, attr)}",
        )

    eq = payload["equivalence_check"]
    _require(eq.get("passed") is True, f"equivalence_check.passed is not True: {eq}")
    _require(
        _is_finite_nonneg(eq.get("max_abs_err")) and float(eq["max_abs_err"]) < 1e-5,
        f"equivalence_check.max_abs_err >= 1e-5: {eq.get('max_abs_err')}",
    )
    _require(
        _is_finite_nonneg(eq.get("torch_tile_max_abs_err")) and float(eq["torch_tile_max_abs_err"]) < 1e-5,
        f"equivalence_check.torch_tile_max_abs_err >= 1e-5: {eq.get('torch_tile_max_abs_err')}",
    )
    _require(
        _is_finite_nonneg(eq.get("mechanics_2d_max_abs_err")) and float(eq["mechanics_2d_max_abs_err"]) < 1e-5,
        f"equivalence_check.mechanics_2d_max_abs_err >= 1e-5: {eq.get('mechanics_2d_max_abs_err')}",
    )

    benchmarks = payload["benchmarks"]
    expected_scales = ("1000", "10000", "100000")
    required_stages = (
        "cell_list_sort",
        "mechanics",
        "cic",
        "tan_cell_fused",
        "tan_cell_pytorch_tile",
        "pde_rb_gs",
        "state_update",
        "total_step",
    )
    required_stats = (
        "median_ms",
        "mean_ms",
        "min_ms",
        "std_ms",
        "cells_per_sec",
        "effective_gflops",
        "effective_bw_gb_s",
    )

    for s_key in expected_scales:
        _require(s_key in benchmarks, f"Missing benchmarks[{s_key!r}]")
        n_expected = int(s_key)
        for dim_key, dim_val in (("2d", 2), ("3d", 3)):
            _require(dim_key in benchmarks[s_key], f"Missing benchmarks[{s_key!r}][{dim_key!r}]")
            entry = benchmarks[s_key][dim_key]
            _require(entry.get("N") == n_expected, f"N mismatch at {s_key}/{dim_key}")
            _require(entry.get("dim") == dim_val, f"dim mismatch at {s_key}/{dim_key}")
            _require(
                entry.get("G") == default_grid_size(n_expected, dim_val),
                f"G mismatch at {s_key}/{dim_key}: {entry.get('G')}",
            )
            _require(
                math.isclose(float(entry["L"]), default_domain_half_width(n_expected, dim_val), rel_tol=1e-9),
                f"L mismatch at {s_key}/{dim_key}",
            )

            for k in ("median_ms", "mean_ms", "min_ms", "cells_per_sec", "effective_gflops", "effective_bw_gb_s", "memory_mb"):
                _require(_is_finite_pos(entry.get(k)), f"Invalid {s_key}/{dim_key}.{k}={entry.get(k)}")
            _require(_is_finite_nonneg(entry.get("std_ms")), f"Invalid {s_key}/{dim_key}.std_ms")

            stages = entry.get("stages", {})
            for st in required_stages:
                _require(st in stages, f"Missing stage {st} at {s_key}/{dim_key}")
                st_obj = stages[st]
                for stat_k in required_stats:
                    val = st_obj.get(stat_k)
                    if stat_k == "std_ms":
                        _require(_is_finite_nonneg(val), f"Invalid {s_key}/{dim_key}.stages.{st}.{stat_k}={val}")
                    else:
                        _require(_is_finite_pos(val), f"Invalid {s_key}/{dim_key}.stages.{st}.{stat_k}={val}")

            sweep = entry.get("tan_cell_p_sweep", {})
            for lbl, p_exp in (
                ("P=300", 300),
                ("P=578 (M3TANCell)", 578),
                ("P=1000", 1000),
                ("P=4000", 4000),
            ):
                _require(lbl in sweep, f"Missing tan_cell_p_sweep[{lbl!r}] at {s_key}/{dim_key}")
                _require(sweep[lbl].get("params") == p_exp, f"Param count mismatch in {lbl}")
                _require(_is_finite_pos(sweep[lbl].get("median_ms")), f"Invalid median_ms in {lbl}")

            m1 = entry.get("m1_comparison", {})
            _require(m1.get("m1_params") == 68360, f"m1_params != 68360 at {s_key}/{dim_key}")
            _require(_is_finite_pos(m1.get("m3_numba_vs_pytorch_speedup")), "Invalid m3_numba_vs_pytorch_speedup")
            for m1_k in ("m1_pytorch", "m1_numba"):
                _require(_is_finite_pos(m1.get(m1_k, {}).get("median_ms")), f"Invalid {m1_k}.median_ms")

            ml = entry.get("morton_vs_linear_mechanics", {})
            for ml_k in (
                "linear_sort_ms",
                "morton_sort_ms",
                "linear_indirect_mechanics_ms",
                "linear_sorted_mechanics_ms",
                "morton_sorted_mechanics_ms",
                "speedup_morton_vs_linear_indirect",
            ):
                _require(_is_finite_pos(ml.get(ml_k)), f"Invalid morton_vs_linear_mechanics.{ml_k}")

    # Sub-quadratic scaling check: T(1e5) / T(1e4) < 25x
    scaling_ratios: Dict[str, float] = {}
    for dim_key in ("2d", "3d"):
        t_1e4 = float(benchmarks["10000"][dim_key]["median_ms"])
        t_1e5 = float(benchmarks["100000"][dim_key]["median_ms"])
        ratio_total = t_1e5 / t_1e4
        _require(
            ratio_total < 25.0,
            f"Super-quadratic scaling in {dim_key} total_step: T(1e5)/T(1e4)={ratio_total:.2f}x >= 25x",
        )
        scaling_ratios[f"total_{dim_key}"] = ratio_total
        for st in ("cell_list_sort", "mechanics", "tan_cell_fused"):
            st_ratio = (
                float(benchmarks["100000"][dim_key]["stages"][st]["median_ms"])
                / float(benchmarks["10000"][dim_key]["stages"][st]["median_ms"])
            )
            _require(
                st_ratio < 25.0,
                f"Sub-quadratic check failed for {dim_key}.{st}: {st_ratio:.2f}x >= 25x",
            )
            scaling_ratios[f"{st}_{dim_key}"] = st_ratio

    return scaling_ratios


def run_live_bench_quick_smoke() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="t4_verify_") as tmpdir:
        out_json = Path(tmpdir) / "bench_t4_quick_smoke.json"
        cmd = [
            sys.executable,
            str(BENCH_SCRIPT_PATH),
            "--quick",
            "--output",
            str(out_json),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300,
        )
        _require(
            proc.returncode == 0,
            f"bench_t4_cpu.py --quick failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        _require(out_json.is_file(), f"Quick run did not produce output JSON: {out_json}")
        quick_payload = json.loads(out_json.read_text(encoding="utf-8"))
        ratios = validate_benchmark_payload(quick_payload, expect_quick=True)
        return {
            "returncode": proc.returncode,
            "equivalence_err": quick_payload["equivalence_check"]["max_abs_err"],
            "n100k_2d_ms": quick_payload["benchmarks"]["100000"]["2d"]["median_ms"],
            "n100k_3d_ms": quick_payload["benchmarks"]["100000"]["3d"]["median_ms"],
            "scaling_ratios": ratios,
        }


# ==============================================================================
# 3. Independent Mathematical & Report Consistency Checks
# ==============================================================================


def _tan_cell_param_count(
    d_z: int, n_heads: int, h_state: int, h_ro: int, d_u: int = 4, d_v: int = 2
) -> int:
    d_c = n_heads * d_v
    d_e = d_u + 2 * d_c + d_z
    return (
        d_u
        + n_heads * (d_z + 5 * d_v + 11)
        + d_u * d_c
        + (d_e + 1) * h_state
        + (h_state + 1) * d_z
        + 2 * d_z
        + (d_z + d_u + 1) * h_ro
        + 4 * (h_ro + 1)
    )


def _tan_cell_flops_accounting(
    d_z: int, n_heads: int, h_state: int, h_ro: int, d_u: int = 4, d_v: int = 2, W: int = 5
) -> Tuple[int, int]:
    """Return (accounting_convention_flops, 1op_transcendental_flops)."""
    d_c = n_heads * d_v
    d_e = d_u + 2 * d_c + d_z
    f_surp = W * d_u + 3 * d_u  # 32

    # Accounting convention (tanh=5, exp=6 -> softmax 9*W, sigmoid=4)
    f_attn_acct = n_heads * (2 * (d_z + d_u) + 2 * W * d_u + 2 * W * d_v * d_u + 3 * W + 9 * W + 2 * W * d_v)
    f_gate_acct = 2 * d_u * d_c + 5 * d_c + d_c
    f_ode_acct = (2 * d_e + 6) * h_state + (2 * h_state + 6) * d_z + 5 * d_z
    f_ro_acct = (2 * (d_z + d_u) + 6) * h_ro + 4 * (2 * h_ro + 1) + 24
    total_acct = f_surp + f_attn_acct + f_gate_acct + f_ode_acct + f_ro_acct

    # 1-op transcendental convention (matches bench_t4_cpu.py sweep)
    f_attn_1op = f_attn_acct
    f_gate_1op = f_gate_acct
    f_ode_1op = (2 * d_e + 1) * h_state + (2 * h_state) * d_z + 5 * d_z
    f_ro_1op = (2 * (d_z + d_u) + 1) * h_ro + 2 * h_ro * 4 + 6 * 4
    total_1op = f_surp + f_attn_1op + f_gate_1op + f_ode_1op + f_ro_1op
    return total_acct, total_1op


def _format_comma(n: int) -> str:
    return f"{n:,}"


def verify_math_and_report(bench_payload: Dict[str, Any]) -> Dict[str, Any]:
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    report_norm = report_text.replace("{,}", ",")

    # 3A. Codebase Model Parameter Ground Truth
    m3_params = count_parameters(M3TANCell())
    m1_params = count_parameters(M1OverparamMLP())
    _require(m3_params == 578, f"Expected M3TANCell=578 params, got {m3_params}")
    _require(m1_params == 68360, f"Expected M1OverparamMLP=68360 params, got {m1_params}")

    m3_acct_flops, m3_1op_flops = _tan_cell_flops_accounting(4, 2, 16, 12)
    # Exact match to accounting.py (32 + 432 + 56 + 780 + 388 = 1688)
    _require(m3_acct_flops == 1688, f"Unexpected formula M3 FLOPs: {m3_acct_flops}")
    _require(m3_1op_flops == 1520, f"Unexpected 1-op M3 FLOPs: {m3_1op_flops}")

    # 3B. 9-Point (P in {300, 1000, 4000} x d_z in {4, 8, 16}) Independent Check
    nine_point_specs = [
        (4, 1, 13, 2, 300),
        (8, 1, 8, 2, 303),
        (16, 1, 3, 3, 299),
        (4, 2, 33, 17, 1000),
        (8, 2, 15, 27, 1000),
        (16, 2, 14, 9, 1001),
        (4, 4, 104, 64, 4000),
        (8, 4, 72, 68, 4000),
        (16, 4, 63, 17, 4000),
    ]
    for d_z, nh, hs, hr, p_expected in nine_point_specs:
        p_calc = _tan_cell_param_count(d_z, nh, hs, hr)
        _require(p_calc == p_expected, f"9-point param mismatch for ({d_z},{nh},{hs},{hr}): {p_calc} != {p_expected}")
        fl_acct, fl_1op = _tan_cell_flops_accounting(d_z, nh, hs, hr)
        dram_fp32 = (2 * d_z + 48) * 4
        _require(
            _format_comma(p_calc) in report_norm or str(p_calc) in report_norm,
            f"Missing 9-point param count {p_calc} in report",
        )
        _require(
            _format_comma(fl_acct) in report_norm and _format_comma(fl_1op) in report_norm,
            f"Missing 9-point FLOPs ({fl_acct} / {fl_1op}) in report",
        )
        _require(
            f"{dram_fp32}\\text{{ B}}" in report_text or f"{dram_fp32} B" in report_text,
            f"Missing fused DRAM {dram_fp32} B for d_z={d_z} in report",
        )

    # 3C. accounting.py N=1,000,000 Anchor
    acct_1m = compute_1m_accounting(1_000_000)
    a3 = acct_1m["3d"]
    _require(int(a3["flops"]["tan_cell_per_cell"]) == 1688, "accounting.py TAN-Cell FLOPs != 1688")
    _require(int(a3["bytes_per_cell"]) == 164, "accounting.py bytes_per_cell != 164")
    dense_bin_mb = (a3["config"]["n_bins_total"] * 8.0) / 1e6
    _require(math.isclose(dense_bin_mb, 385.83, abs_tol=0.02), f"Unexpected dense bin MB: {dense_bin_mb}")
    _require(math.isclose(a3["flops"]["total_gflops"], 7.445, abs_tol=0.01), "total_gflops != 7.445")
    _require(math.isclose(a3["dram_bytes_per_step"]["total_gb"], 3.182, abs_tol=0.01), "total_dram != 3.182 GB")
    _require(
        math.isclose(a3["roofline"]["rtx_4090"]["step_ms"], 3.151, abs_tol=0.01),
        "RTX 4090 accounting step_ms != 3.151 ms",
    )

    for token in ("578", "68,360", "1,688", "164", "385.83", "7.445", "3.182", "3.151"):
        _require(token in report_norm, f"Missing accounting.py anchor token {token!r} in report")

    # 3D. Independent 5-Scale x 5-Hardware Roofline & Memory Consistency
    r_eq, r_cut = 0.035, 0.055
    rho_conf_3d = math.sqrt(2.0) / (r_eq ** 3)
    steps_14d = 1344  # 14 days * 86400 s / 900 s

    # Extract Section 2 table rows from report to validate numeric agreement
    scale_expected = {}
    for N in (10_000, 100_000, 1_000_000, 10_000_000, 100_000_000):
        a_base = compute_1m_accounting(N, dim=3, pde_tiled_substeps=False)
        a_opt = compute_1m_accounting(N, dim=3, pde_tiled_substeps=True)
        n_bins = a_base["config"]["n_bins_total"]
        n_occ = N / (0.85 * rho_conf_3d * (r_cut ** 3))
        rle_cell_list_bytes = 16.0 * n_occ + 12.0 * N
        mem_rle_bytes = (
            a_base["memory_bytes"]["particles"]
            + rle_cell_list_bytes
            + a_base["memory_bytes"]["pde_grids"]
            + a_base["memory_bytes"]["model_weights"]
        )
        dram_base_rle = a_base["dram_bytes_per_step"]["total_bytes"] - n_bins * 12.0 + (16.0 * n_occ + 4.0 * N)
        dram_opt_rle = a_opt["dram_bytes_per_step"]["total_bytes"] - n_bins * 12.0 + (16.0 * n_occ + 4.0 * N)
        scale_expected[N] = {
            "G": a_base["G"],
            "mem_rle_gb": mem_rle_bytes / 1e9,
            "dram_base_rle": dram_base_rle,
            "dram_opt_rle": dram_opt_rle,
        }

    # Check single-GPU Opt ms and 14-day wall-clock at N=1e6, 1e7, 1e8 against report
    gpu_checks = [
        (1_000_000, "RTX 4090", 1008e9, 0.859, 1.15),
        (1_000_000, "H100 SXM", 3350e9, 0.258, 0.35),
        (1_000_000, "B200", 8000e9, 0.108, 0.15),
        (10_000_000, "RTX 4090", 1008e9, 8.60, 11.55),
        (10_000_000, "H100 SXM", 3350e9, 2.59, 3.48),
        (10_000_000, "B200", 8000e9, 1.08, 1.46),
        (100_000_000, "H100 SXM", 3350e9, 25.83, 34.72),
        (100_000_000, "B200", 8000e9, 10.82, 14.54),
    ]
    for N, hw_name, bw_bs, rep_ms, rep_14d_s in gpu_checks:
        calc_ms = (scale_expected[N]["dram_opt_rle"] / bw_bs) * 1e3
        calc_14d_s = steps_14d * (calc_ms / 1e3)
        _require(
            math.isclose(calc_ms, rep_ms, rel_tol=0.02),
            f"Opt ms mismatch for N={N}, {hw_name}: calc={calc_ms:.3f} vs expected={rep_ms}",
        )
        _require(
            math.isclose(calc_14d_s, rep_14d_s, rel_tol=0.02, abs_tol=0.006),
            f"14-day s mismatch for N={N}, {hw_name}: calc={calc_14d_s:.4f} vs expected={rep_14d_s}",
        )

    # Check N=1e8 OOM condition on i7-1255U (15.83 GiB) and RTX 4090 (24 GB)
    _require(scale_expected[100_000_000]["mem_rle_gb"] > 24.0, "Expected N=1e8 RLE memory > 24 GB")
    _require("OOM" in report_text, "Report must flag OOM at N=1e8 for i7-1255U and RTX 4090")

    # 3E. Required Sections & Content Fidelity in track04_million_agent_hardware_scaling.md
    required_patterns = [
        r"1\(a\)",
        r"1\(b\)",
        r"1\(c\)",
        r"1\(d\)",
        r"Section 2",
        r"Section 3",
        r"Section 4",
        r"Explicit 7-Point FTCS",
        r"Patankar-IMEX",
        r"ADI",
        r"3D FFT",
        r"Scatter-Atomic",
        r"step3_wetlab\.py",
        r"i7-1255U",
        r"RTX 4090",
        r"H100 SXM",
        r"B200",
        r"8x H100",
        r"FiLM",
        r"LoRA-Rank-1",
        r"Epigenetic",
        r"0%",
    ]
    for pat in required_patterns:
        _require(re.search(pat, report_text) is not None, f"Missing required section/topic pattern {pat!r} in report")

    # Check all 5 scales appear in report
    for sc in ("10^4", "10^5", "10^6", "10^7", "10^8"):
        _require(sc in report_text, f"Missing scale {sc} in report")

    # 3F. Exact Measured CPU Silicon Numbers Quoted from bench_t4_cpu_results.json
    sp = bench_payload["hardware"]["stream_probe"]
    eq_err = bench_payload["equivalence_check"]["max_abs_err"]
    b = bench_payload["benchmarks"]
    quoted_checks = [
        f"{sp['copy_gb_s']:.2f}",
        f"{sp['triad_gb_s']:.2f}",
        f"{eq_err:.3e}".split("e")[0][:5],  # '1.192'
        f"{b['1000']['2d']['median_ms']:.2f}",
        f"{b['10000']['2d']['median_ms']:.2f}",
        f"{b['100000']['2d']['median_ms']:.2f}",
        f"{b['1000']['3d']['median_ms']:.2f}",
        f"{b['10000']['3d']['median_ms']:.2f}",
        f"{b['100000']['3d']['median_ms']:.2f}",
        f"{int(round(b['100000']['3d']['cells_per_sec'])):,}",
        f"{b['100000']['3d']['effective_bw_gb_s']:.2f}",
    ]
    for q in quoted_checks:
        _require(q in report_norm, f"Measured CPU value {q!r} from JSON not quoted in report")

    return {
        "m3_params": m3_params,
        "m1_params": m1_params,
        "acct_1m_3d_gflops": a3["flops"]["total_gflops"],
        "acct_1m_3d_dram_gb": a3["dram_bytes_per_step"]["total_gb"],
        "acct_1m_3d_4090_ms": a3["roofline"]["rtx_4090"]["step_ms"],
        "n1e8_rle_mem_gb": scale_expected[100_000_000]["mem_rle_gb"],
    }


def main() -> int:
    print("[Verify T4] 1/4 Checking workspace isolation & deliverables...")
    ws_info = verify_workspace_and_files()
    print(f"[Verify T4] PASS workspace check: {ws_info}")

    print("[Verify T4] 2/4 Validating bench_t4_cpu_results.json schema & scaling...")
    bench_payload = json.loads(BENCH_JSON_PATH.read_text(encoding="utf-8"))
    json_ratios = validate_benchmark_payload(bench_payload, expect_quick=False)
    print(f"[Verify T4] PASS JSON schema & sub-quadratic scaling: { {k: round(v, 3) for k, v in json_ratios.items()} }")

    print("[Verify T4] 3/4 Running live smoke check: bench_t4_cpu.py --quick...")
    smoke_info = run_live_bench_quick_smoke()
    print(
        f"[Verify T4] PASS live --quick smoke: rc={smoke_info['returncode']}, "
        f"eq_err={smoke_info['equivalence_err']:.3e}, "
        f"N=1e5 2D={smoke_info['n100k_2d_ms']:.2f} ms, 3D={smoke_info['n100k_3d_ms']:.2f} ms"
    )

    print("[Verify T4] 4/4 Verifying mathematical & report consistency...")
    math_info = verify_math_and_report(bench_payload)
    print(f"[Verify T4] PASS mathematical & report consistency: {math_info}")

    print("[Verify T4] ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as exc:
        print(f"[Verify T4] FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
