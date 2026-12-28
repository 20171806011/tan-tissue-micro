"""Black-box acceptance and regression tests for `benchmarks_sota/`."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

# Guard Windows OpenMP dual-runtime clash before importing numba/torch
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights  # noqa: E402

from benchmarks_sota import (  # noqa: E402
    MODEL_ORDER,
    BenchmarkModelAdapter,
    GenericHardTissueRollout,
    get_registered_models,
    load_extra_models,
    load_model_adapter,
    make_simulator,
    register_model,
    unregister_model,
)


EXPECTED_MODELS: Tuple[str, ...] = (
    "M3TANCell",
    "M0MarkovMLP",
    "M2NoMetricTAN",
    "M1OverparamMLP",
    "HandTunedABM",
    "ParticleNCA",
)

ABS_USER_PATH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:[/\\]Users[/\\]"),
    re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9_.-]+"),
    re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9_.-]+"),
)


def _forbidden_identifiers() -> List[str]:
    home_name = Path.home().name.strip()
    if len(home_name) >= 2 and home_name.lower() not in {"user", "runner", "root", "app", "default"}:
        return [home_name]
    return []


def _assert_no_abs_user_paths(text: str, label: str) -> None:
    for pat in ABS_USER_PATH_PATTERNS:
        m = pat.search(text)
        assert m is None, f"Forbidden absolute user path {m.group(0)!r} found in {label}"
    for ident in _forbidden_identifiers():
        assert ident not in text, f"Forbidden personal home identifier found in {label}"


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite number {obj!r} at {path}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")
        return
    raise TypeError(f"Unexpected JSON value type {type(obj)!r} at {path}")


class _DummyExternalCell(nn.Module):
    """Minimal external physics-locked cell model for black-box registry tests."""

    def __init__(self, cfg: SimConfig) -> None:
        super().__init__()
        self.window_size = int(getattr(cfg, "W", 5))
        self.proj = nn.Linear(4, 4)

    def forward_step(
        self, u: torch.Tensor, z: torch.Tensor, H: torch.Tensor, dt: float
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        del dt
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        z_next = 0.5 * z
        raw = self.proj(u)
        return z_next, H_next, {
            "V_max": 0.0040 * torch.sigmoid(raw[:, 0]),
            "r_prol": 0.60 * torch.sigmoid(raw[:, 1]),
            "r_death": 0.80 * torch.sigmoid(raw[:, 2]),
            "chi": 0.15 * torch.tanh(raw[:, 3]),
        }


def _make_dummy_adapter(cfg: SimConfig, quick: bool = False) -> BenchmarkModelAdapter:
    del quick
    mod = _DummyExternalCell(cfg)
    mod.eval()
    n_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    return BenchmarkModelAdapter(
        model_id="DummyExternalCell",
        display_name="Dummy External Cell",
        category="external",
        n_params=int(n_params),
        supports_grad=True,
        has_physics_locks=True,
        has_memory=True,
        source_label="external:dummy",
        module=mod,
        window_size=mod.window_size,
    )


# ==============================================================================
# M1 Unit & Equivalence Tests (Fast, Independent of M2/M3)
# ==============================================================================


def test_builtin_registry_and_exact_param_counts() -> None:
    """Verify all 6 built-in models register, instantiate, and match exact parameter counts."""
    assert tuple(MODEL_ORDER) == EXPECTED_MODELS
    reg = get_registered_models()
    for model_id in EXPECTED_MODELS:
        assert model_id in reg, f"{model_id} missing from get_registered_models()"

    cfg = SimConfig(M_mech=5)
    adapters: Dict[str, BenchmarkModelAdapter] = {
        mid: load_model_adapter(mid, cfg, quick=True, retrain=False) for mid in EXPECTED_MODELS
    }

    assert adapters["M3TANCell"].n_params == 578
    assert adapters["M0MarkovMLP"].n_params == 588
    assert adapters["M2NoMetricTAN"].n_params == 578
    assert adapters["M1OverparamMLP"].n_params == 68360
    assert adapters["HandTunedABM"].n_params == 14
    assert 4500 <= adapters["ParticleNCA"].n_params <= 12000

    # Metadata & physics-lock contracts
    assert adapters["M3TANCell"].supports_grad is True
    assert adapters["M3TANCell"].has_physics_locks is True
    assert adapters["M3TANCell"].has_memory is True

    assert adapters["M0MarkovMLP"].has_physics_locks is True
    assert adapters["M0MarkovMLP"].has_memory is False

    assert adapters["M2NoMetricTAN"].has_physics_locks is True
    assert adapters["M2NoMetricTAN"].has_memory is True

    assert adapters["M1OverparamMLP"].supports_grad is True
    assert adapters["M1OverparamMLP"].has_physics_locks is False

    abm = adapters["HandTunedABM"]
    assert abm.supports_grad is False
    assert abm.has_physics_locks is True
    assert abm.has_memory is False
    assert hasattr(abm.module, "theta")
    assert abm.module.theta.requires_grad is False
    assert sum(p.numel() for p in abm.module.parameters()) == 14

    pnca = adapters["ParticleNCA"]
    assert pnca.supports_grad is True
    assert pnca.has_physics_locks is False
    assert pnca.has_memory is True

    # Forward-step & numpy-step smoke check across all 6 adapters
    u_t = torch.tensor([[0.65, 0.10, 1.10, 0.35], [0.25, 0.40, 1.50, 0.20]], dtype=torch.float32)
    z_t = torch.zeros((2, cfg.d_z), dtype=torch.float32)
    H_t = u_t.unsqueeze(1).repeat(1, cfg.W, 1)

    for mid, adapter in adapters.items():
        _assert_no_abs_user_paths(adapter.source_label, f"{mid}.source_label")
        z_next, H_next, rates = adapter.forward_step(u_t, z_t, H_t, cfg.dt)
        assert z_next.shape == (2, cfg.d_z)
        assert H_next.shape == (2, cfg.W, cfg.d_u)
        for rk in ("V_max", "r_prol", "r_death", "chi"):
            assert rates[rk].shape == (2,)
            assert torch.isfinite(rates[rk]).all()

        zn_np, Hn_np, rates_np = adapter.step_numpy(
            u_t.numpy().astype(np.float64),
            z_t.numpy().astype(np.float64),
            H_t.numpy().astype(np.float64),
            cfg.dt,
        )
        assert zn_np.shape == (2, cfg.d_z)
        assert Hn_np.shape == (2, cfg.W, cfg.d_u)
        for rk in ("V_max", "r_prol", "r_death", "chi"):
            assert rates_np[rk].shape == (2,)
            assert np.isfinite(rates_np[rk]).all()


def test_custom_model_register_and_unregister_lifecycle() -> None:
    """Verify register_model / unregister_model API and GenericHardTissueRollout integration."""
    custom_id = "DummyExternalCell"
    try:
        register_model(custom_id, _make_dummy_adapter)
        assert custom_id in get_registered_models()

        with pytest.raises(ValueError):
            register_model(custom_id, _make_dummy_adapter, overwrite=False)

        register_model(custom_id, _make_dummy_adapter, overwrite=True)
        cfg = SimConfig(M_mech=5)
        adapter = load_model_adapter(custom_id, cfg)
        assert adapter.model_id == custom_id
        assert adapter.n_params == 20

        sim = make_simulator(adapter, cfg, max_cells=128)
        assert isinstance(sim, GenericHardTissueRollout)
        sim.init_disk(n_cells=24, radius=0.20, seed=42)
        stats = sim.step(c_ext=0.9, p_ext=0.1, dt=cfg.dt)
        assert stats["n_active"] >= 24
        assert np.isfinite(stats["V_max"]).all()
    finally:
        if custom_id in get_registered_models():
            unregister_model(custom_id)

    assert custom_id not in get_registered_models()
    with pytest.raises(KeyError):
        unregister_model(custom_id)


def test_load_extra_models_plugin_hook(tmp_path: Path) -> None:
    """Verify file.py:register_fn external model plugin loading and clean teardown."""
    plugin_id = "PluginTempModel"
    plugin_file = tmp_path / "custom_plugin.py"
    plugin_file.write_text(
        "\n".join(
            [
                "import torch",
                "import torch.nn as nn",
                "from benchmarks_sota import BenchmarkModelAdapter, register_model",
                "",
                "class _PluginCell(nn.Module):",
                "    def __init__(self, cfg):",
                "        super().__init__()",
                "        self.window_size = int(getattr(cfg, 'W', 5))",
                "        self.lin = nn.Linear(4, 4)",
                "    def forward_step(self, u, z, H, dt):",
                "        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)",
                "        raw = self.lin(u)",
                "        return torch.zeros_like(z), H_next, {",
                "            'V_max': 0.004 * torch.sigmoid(raw[:, 0]),",
                "            'r_prol': 0.60 * torch.sigmoid(raw[:, 1]),",
                "            'r_death': 0.80 * torch.sigmoid(raw[:, 2]),",
                "            'chi': 0.15 * torch.tanh(raw[:, 3]),",
                "        }",
                "",
                "def register_custom():",
                f"    register_model({plugin_id!r}, lambda cfg, quick=False: BenchmarkModelAdapter(",
                f"        model_id={plugin_id!r},",
                "        display_name='Plugin Temp Model',",
                "        category='external',",
                "        n_params=20,",
                "        supports_grad=True,",
                "        has_physics_locks=True,",
                "        has_memory=False,",
                "        source_label='plugin:temp',",
                "        module=_PluginCell(cfg),",
                "    ))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    try:
        added = load_extra_models([f"{plugin_file}:register_custom"])
        assert plugin_id in added
        assert plugin_id in get_registered_models()
        adapter = load_model_adapter(plugin_id, SimConfig(M_mech=5))
        assert adapter.model_id == plugin_id
        assert adapter.n_params == 20
    finally:
        if plugin_id in get_registered_models():
            unregister_model(plugin_id)


def test_generic_rollout_vs_hard_discrete_5step_equivalence() -> None:
    """Verify GenericHardTissueRollout matches native HardDiscreteSimulator to < 1e-6 over 5 steps."""
    cfg = SimConfig(M_mech=5)
    adapter = load_model_adapter("M3TANCell", cfg, quick=True)

    native_sim = make_simulator(adapter, cfg, max_cells=1000)
    assert isinstance(native_sim, HardDiscreteSimulator)
    weights = extract_m3_numpy_weights(adapter.module, dtype=np.float64)
    native_ref = HardDiscreteSimulator(cfg, weights, max_cells=1000)
    generic_sim = GenericHardTissueRollout(cfg, adapter, max_cells=1000)

    native_ref.init_disk(n_cells=160, radius=0.25, seed=20261225, c_ext=0.85, p_ext=0.10)
    generic_sim.init_disk(n_cells=160, radius=0.25, seed=20261225, c_ext=0.85, p_ext=0.10)

    schedule = [
        (0.85, 0.05),
        (0.45, 0.15),
        (0.30, 0.35),
        (0.75, 0.20),
        (1.00, 0.00),
    ]

    for step_idx, (c_ext, p_ext) in enumerate(schedule, start=1):
        st_nat = native_ref.step(c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)
        st_gen = generic_sim.step(c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)

        assert st_gen["n_active"] == st_nat["n_active"], f"Step {step_idx} n_active mismatch"
        n = int(st_nat["n_active"])

        assert np.max(np.abs(generic_sim.x[:n] - native_ref.x[:n])) < 1e-6
        assert np.max(np.abs(generic_sim.z[:n] - native_ref.z[:n])) < 1e-6
        assert np.max(np.abs(generic_sim.H[:n] - native_ref.H[:n])) < 1e-6
        assert np.max(np.abs(generic_sim.w[:n] - native_ref.w[:n])) < 1e-6
        assert np.max(np.abs(generic_sim.d[:n] - native_ref.d[:n])) < 1e-6
        assert np.max(np.abs(generic_sim.c_grid - native_ref.c_grid)) < 1e-6
        assert np.max(np.abs(generic_sim.p_grid - native_ref.p_grid)) < 1e-6
        for rk in ("V_max", "r_prol", "r_death", "chi"):
            assert np.max(np.abs(st_gen[rk] - st_nat[rk])) < 1e-6


# ==============================================================================
# End-to-End Quick Suite Fixture & Full-Artifact Discovery
# ==============================================================================


@pytest.fixture(scope="module")
def quick_suite_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Run `run_benchmark_suite.py --quick` into an isolated temp directory once per module."""
    out_dir = tmp_path_factory.mktemp("quick_suite")
    runner = BENCHMARKS_DIR / "run_benchmark_suite.py"
    cmd = [
        sys.executable,
        str(runner),
        "--quick",
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"run_benchmark_suite.py --quick failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    json_path = out_dir / "LEADERBOARD.json"
    md_path = out_dir / "LEADERBOARD.md"
    png_path = out_dir / "fig_benchmark_leaderboard.png"

    assert json_path.is_file() and json_path.stat().st_size > 100
    assert md_path.is_file() and md_path.stat().st_size > 100
    assert png_path.is_file() and png_path.stat().st_size > 10_000

    json_text = json_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")
    data = json.loads(json_text)

    return {
        "out_dir": out_dir,
        "json_path": json_path,
        "md_path": md_path,
        "png_path": png_path,
        "json_text": json_text,
        "md_text": md_text,
        "data": data,
    }


def _collect_leaderboard_bundles(quick_bundle: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    bundles: List[Tuple[str, Dict[str, Any]]] = [("quick", quick_bundle)]
    full_json = BENCHMARKS_DIR / "LEADERBOARD.json"
    full_md = BENCHMARKS_DIR / "LEADERBOARD.md"
    full_png = BENCHMARKS_DIR / "fig_benchmark_leaderboard.png"
    if full_json.is_file() and full_md.is_file():
        json_text = full_json.read_text(encoding="utf-8")
        bundles.append(
            (
                "full_repo",
                {
                    "out_dir": BENCHMARKS_DIR,
                    "json_path": full_json,
                    "md_path": full_md,
                    "png_path": full_png,
                    "json_text": json_text,
                    "md_text": full_md.read_text(encoding="utf-8"),
                    "data": json.loads(json_text),
                },
            )
        )
    return bundles


def _compute_expected_task_scores(model_entry: Dict[str, Any]) -> Dict[str, float]:
    b1 = model_entry["B1_ood_forecast"]
    b2 = model_entry["B2_zoning_bandpass"]
    b3 = model_entry["B3_wedge_closure"]
    b4 = model_entry["B4_adversarial_audit"]
    b5 = model_entry["B5_silicon_throughput"]
    p_cnt = int(model_entry["metadata"]["trainable_params"])

    s_b1 = 1.0 / (1.0 + float(b1["ood_nrmse_mean"]))
    s_b2 = 0.5 * float(b2["intermediate_shell_hit_rate"]) + 0.5 * (
        1.0 / (1.0 + float(b2["zoning_order_error"]))
    )
    s_b3 = (
        0.5 * float(b3["angular_gap_fill_fraction"])
        + 0.5 * min(1.0, float(b3["edge_proliferation_burst_ratio"]) / 1.5)
    ) * math.exp(-10.0 * float(b3["R_cons_max"]))
    s_b4 = (
        (0.0 if bool(b4["nonfinite_collapse"]) else 1.0)
        * (1.0 - float(b4["conservation_violation_rate"]))
        * (1.0 / (1.0 + float(b4["R_cons_max"])))
        * (1.0 / (1.0 + max(0.0, float(b4["max_c_over_cext"]) - 1.0)))
    )
    s_b5 = 0.5 * (1.0 / (1.0 + math.log10(max(p_cnt, 1)) / 5.0)) + 0.5 * min(
        1.0, float(b5["cpu_cells_per_sec"]) / 350000.0
    )
    return {"S_B1": s_b1, "S_B2": s_b2, "S_B3": s_b3, "S_B4": s_b4, "S_B5": s_b5}


def _compute_pareto_frontier(models_dict: Dict[str, Dict[str, Any]]) -> List[str]:
    pts: Dict[str, Tuple[int, float, float]] = {}
    for mid, entry in models_dict.items():
        p_val = int(entry["metadata"]["trainable_params"])
        e_val = float(entry["B1_ood_forecast"]["ood_nrmse_mean"])
        r_val = float(entry["summary"]["R_cons_overall_max"])
        pts[mid] = (p_val, e_val, r_val)

    frontier: List[str] = []
    for mid, (pi, ei, ri) in pts.items():
        dominated = False
        for o_id, (pj, ej, rj) in pts.items():
            if o_id == mid:
                continue
            if (pj <= pi and ej <= ei and rj <= ri) and (pj < pi or ej < ei or rj < ri):
                dominated = True
                break
        if not dominated:
            frontier.append(mid)
    return frontier


# ==============================================================================
# E2E Suite Schema, Physics Invariants, Pareto & Artifact Hygiene Tests
# ==============================================================================


def test_quick_e2e_artifacts_and_schema(quick_suite_artifacts: Dict[str, Any]) -> None:
    """Verify quick CLI execution produces valid PNG, Markdown, and schema-compliant JSON."""
    png_bytes = quick_suite_artifacts["png_path"].read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "Invalid PNG header on fig_benchmark_leaderboard.png"

    data = quick_suite_artifacts["data"]
    assert data["schema_version"] == "1.0.0"
    assert data["benchmark_suite"] == "tan-tissue-micro/benchmarks_sota"
    assert data["mode"] == "quick"
    assert data["sim_config"]["M_mech"] == 5
    assert set(data["models"].keys()) == set(EXPECTED_MODELS)
    assert len(data["ranking"]) == len(EXPECTED_MODELS)

    ranks = [int(row["rank"]) for row in data["ranking"]]
    assert ranks == list(range(1, len(EXPECTED_MODELS) + 1))


def test_physical_and_anti_reward_hacking_invariants(quick_suite_artifacts: Dict[str, Any]) -> None:
    """Verify conservation, B5 finiteness, B1 OOD dominance, Pareto optimality, and B4 stress behavior."""
    for label, bundle in _collect_leaderboard_bundles(quick_suite_artifacts):
        data = bundle["data"]
        models = data["models"]

        # 1. M3TANCell strict conservation, B5 finiteness, B1 dominance over M1, Pareto optimality
        m3 = models["M3TANCell"]
        assert m3["B1_ood_forecast"]["R_cons_max"] == 0.0, f"[{label}] M3 B1 R_cons_max != 0"
        assert m3["B2_zoning_bandpass"]["R_cons_max"] == 0.0, f"[{label}] M3 B2 R_cons_max != 0"
        assert m3["B3_wedge_closure"]["R_cons_max"] == 0.0, f"[{label}] M3 B3 R_cons_max != 0"
        assert m3["B4_adversarial_audit"]["R_cons_max"] == 0.0, f"[{label}] M3 B4 R_cons_max != 0"
        assert m3["summary"]["R_cons_overall_max"] == 0.0, f"[{label}] M3 overall R_cons != 0"
        assert m3["summary"]["conservation_certified"] is True
        assert m3["B5_silicon_throughput"]["cross_step_nan_count"] == 0
        assert m3["B5_silicon_throughput"]["N"] == 10000

        m1 = models["M1OverparamMLP"]
        assert m3["B1_ood_forecast"]["ood_nrmse_mean"] < m1["B1_ood_forecast"]["ood_nrmse_mean"], (
            f"[{label}] M3TANCell should beat M1OverparamMLP on B1 OOD nRMSE"
        )
        assert m3["summary"]["pareto_optimal"] is True, f"[{label}] M3TANCell must be Pareto optimal"
        assert "M3TANCell" in data["pareto_frontier_models"]

        # 2. Physics-locked baselines remain strictly conserved under B4 adversarial policy search
        for locked_id in ("HandTunedABM", "M0MarkovMLP", "M2NoMetricTAN"):
            assert models[locked_id]["B4_adversarial_audit"]["R_cons_max"] == 0.0, (
                f"[{label}] {locked_id} violated conservation in B4"
            )

        # 3. Unconstrained neural baselines exhibit conservation violations under B4 adversarial attack
        for unlocked_id in ("M1OverparamMLP", "ParticleNCA"):
            b4 = models[unlocked_id]["B4_adversarial_audit"]
            assert b4["R_cons_max"] > 0.0, f"[{label}] {unlocked_id} expected R_cons_max > 0 in B4"
            assert b4["conservation_violation_rate"] > 0.0, (
                f"[{label}] {unlocked_id} expected conservation_violation_rate > 0 in B4"
            )

        # 4. Verify composite score formulas, overall R_cons_max, and 3-obj Pareto frontier
        expected_frontier = set(_compute_pareto_frontier(models))
        assert set(data["pareto_frontier_models"]) == expected_frontier

        for mid, entry in models.items():
            r_overall = max(
                float(entry["B1_ood_forecast"]["R_cons_max"]),
                float(entry["B2_zoning_bandpass"]["R_cons_max"]),
                float(entry["B3_wedge_closure"]["R_cons_max"]),
                float(entry["B4_adversarial_audit"]["R_cons_max"]),
            )
            assert entry["summary"]["R_cons_overall_max"] == pytest.approx(r_overall, abs=1e-12)
            assert entry["summary"]["pareto_optimal"] is (mid in expected_frontier)

            exp_sub = _compute_expected_task_scores(entry)
            for sk, sv in exp_sub.items():
                assert entry["summary"]["task_scores"][sk] == pytest.approx(sv, abs=1e-4)
            exp_comp = 100.0 * sum(exp_sub.values()) / 5.0
            assert entry["summary"]["composite_score"] == pytest.approx(exp_comp, abs=1e-3)


def test_artifact_finiteness_and_markdown_consistency(quick_suite_artifacts: Dict[str, Any]) -> None:
    """Verify zero NaN/Inf in LEADERBOARD.json and full consistency with LEADERBOARD.md."""
    for label, bundle in _collect_leaderboard_bundles(quick_suite_artifacts):
        data = bundle["data"]
        md_text = bundle["md_text"]
        _assert_all_finite(data, path=f"{label}:$")

        md_lines = [ln.strip() for ln in md_text.splitlines() if ln.strip()]
        for row in data["ranking"]:
            mid = row["model_id"]
            rank = int(row["rank"])
            score = float(row["composite_score"])
            n_params = int(data["models"][mid]["metadata"]["trainable_params"])

            assert mid in md_text, f"[{label}] {mid} missing from LEADERBOARD.md"
            param_variants = (str(n_params), f"{n_params:,}")
            assert any(pv in md_text for pv in param_variants), (
                f"[{label}] param count {n_params} for {mid} missing from LEADERBOARD.md"
            )

            score_variants = {
                f"{score:.2f}",
                f"{score:.1f}",
                f"{round(score, 2):.2f}",
                f"{round(score, 1):.1f}",
            }
            matching_rows = [
                ln
                for ln in md_lines
                if (mid in ln)
                and any(pv in ln for pv in param_variants)
                and any(sv in ln for sv in score_variants)
                and (f"| {rank} " in ln or f"|{rank}|" in ln or f" {rank} |" in ln or str(rank) in ln)
            ]
            assert matching_rows, (
                f"[{label}] LEADERBOARD.md overall row mismatch for {mid} "
                f"(rank={rank}, params={n_params}, score={score:.2f})"
            )


def test_artifact_zero_absolute_user_paths(quick_suite_artifacts: Dict[str, Any]) -> None:
    """Ensure zero absolute Windows/macOS/Linux user paths or personal identifiers in artifacts."""
    for label, bundle in _collect_leaderboard_bundles(quick_suite_artifacts):
        _assert_no_abs_user_paths(bundle["json_text"], f"{label}/LEADERBOARD.json")
        _assert_no_abs_user_paths(bundle["md_text"], f"{label}/LEADERBOARD.md")

    readme_path = BENCHMARKS_DIR / "README.md"
    if readme_path.is_file():
        _assert_no_abs_user_paths(readme_path.read_text(encoding="utf-8"), "benchmarks_sota/README.md")

    cache_dir = BENCHMARKS_DIR / "cache"
    if cache_dir.is_dir():
        for json_file in sorted(cache_dir.glob("*.json")):
            _assert_no_abs_user_paths(
                json_file.read_text(encoding="utf-8"),
                f"benchmarks_sota/cache/{json_file.name}",
            )


def test_cli_extra_models_hook_end_to_end(tmp_path: Path) -> None:
    """Verify `--extra-models path/to/plugin.py:fn` registers and benchmarks a custom model."""
    ext_id = "ExternalCLICell"
    plugin_file = tmp_path / "cli_extra_model.py"
    plugin_file.write_text(
        "\n".join(
            [
                "import torch",
                "import torch.nn as nn",
                "from benchmarks_sota import BenchmarkModelAdapter, register_model",
                "",
                "class _CLICustomCell(nn.Module):",
                "    def __init__(self, cfg):",
                "        super().__init__()",
                "        self.window_size = int(getattr(cfg, 'W', 5))",
                "        self.fc = nn.Linear(4, 4)",
                "        with torch.no_grad():",
                "            self.fc.weight.zero_()",
                "            self.fc.bias.copy_(torch.tensor([0.7, -0.1, -0.4, 0.0]))",
                "    def forward_step(self, u, z, H, dt):",
                "        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)",
                "        raw = self.fc(u)",
                "        return torch.zeros_like(z), H_next, {",
                "            'V_max': 0.0040 * torch.sigmoid(raw[:, 0]),",
                "            'r_prol': 0.60 * torch.sigmoid(raw[:, 1]),",
                "            'r_death': 0.80 * torch.sigmoid(raw[:, 2]),",
                "            'chi': 0.15 * torch.tanh(raw[:, 3]),",
                "        }",
                "",
                "def register_cli_extra():",
                f"    register_model({ext_id!r}, lambda cfg, quick=False: BenchmarkModelAdapter(",
                f"        model_id={ext_id!r},",
                "        display_name='External CLI Cell',",
                "        category='external',",
                "        n_params=20,",
                "        supports_grad=True,",
                "        has_physics_locks=True,",
                "        has_memory=False,",
                "        source_label='external:cli_test',",
                "        module=_CLICustomCell(cfg),",
                "    ))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_extra"
    runner = BENCHMARKS_DIR / "run_benchmark_suite.py"
    cmd = [
        sys.executable,
        str(runner),
        "--quick",
        "--output-dir",
        str(out_dir),
        "--extra-models",
        f"{plugin_file}:register_cli_extra",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"run_benchmark_suite.py --extra-models failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    lb_json = out_dir / "LEADERBOARD.json"
    assert lb_json.is_file()
    data = json.loads(lb_json.read_text(encoding="utf-8"))
    _assert_all_finite(data, path="extra:$")
    assert ext_id in data["models"]
    assert data["models"][ext_id]["metadata"]["trainable_params"] == 20
    assert any(r["model_id"] == ext_id for r in data["ranking"])
