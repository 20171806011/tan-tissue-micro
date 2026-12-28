"""Black-box acceptance & regression test suite for wetlab_extra (SPEC.md §5 Milestone 3)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_WETLAB_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _WETLAB_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pytest
import torch

import tan_tissue
from tan_tissue.config import SimConfig
from tan_tissue.mechanics import compute_soft_forces
from tan_tissue.models import (
    M0MarkovMLP,
    M1OverparamMLP,
    M3TANCell,
    build_model,
    count_parameters,
)
from tan_tissue.pde import ReactionDiffusionPDE2D, cic_splat
from tan_tissue.soft_sim import SoftTissueSimulator
from tan_tissue.trust_diagnostics import compute_latent_bound_Bz

from wetlab_extra.fast_soft_sim import (
    FastSoftTissueSimulator,
    compute_soft_forces_cell_list,
)
from wetlab_extra.load_scratch_data import (
    A_BIN_MM2,
    DY_UM,
    HOLDOUT_WELLS,
    N_BINS,
    TRAIN_WELLS,
    compute_1d_density_np,
    compute_sha256,
    default_scratch_data_dir,
    expected_csv_specs,
    load_scratch_dataset,
    normalize_coords_um,
    verify_manifest,
)
from wetlab_extra.scratch_observables import (
    W_BAR_0,
    canonical_scratch_config,
    compute_lateral_escape_fraction,
    compute_scratch_observables,
    compute_scratch_rho_y_numpy,
    compute_scratch_rho_y_torch,
    compute_wound_gap_and_speed,
    compute_wound_gap_from_profile,
    init_scratch_state,
)


def _reject_nan_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant disallowed (allow_nan=False): {val!r}")


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite_json(item, f"{path}[{idx}]")


# ---------------------------------------------------------------------------
# 1. Workspace isolation, canonical config & model parameter counts
# ---------------------------------------------------------------------------


def test_workspace_isolation_and_read_only_src_import() -> None:
    tan_pkg_path = Path(tan_tissue.__file__).resolve()
    expected_src = (_SRC_DIR / "tan_tissue").resolve()
    assert expected_src in tan_pkg_path.parents
    assert _WETLAB_DIR.is_dir()
    assert (_WETLAB_DIR / "load_scratch_data.py").is_file()
    assert (_WETLAB_DIR / "fast_soft_sim.py").is_file()
    assert (_WETLAB_DIR / "scratch_observables.py").is_file()
    assert default_scratch_data_dir().resolve() == (_WETLAB_DIR / "data_real").resolve()


def test_model_parameter_counts_and_guardrails() -> None:
    cfg = canonical_scratch_config()
    assert cfg.L == pytest.approx(1.0)
    assert cfg.G == 64
    assert cfg.dt == pytest.approx(0.25)
    assert cfg.l0_um == pytest.approx(950.0)
    assert cfg.r_eq == pytest.approx(0.021)
    assert cfg.r_cut == pytest.approx(0.033)
    assert cfg.rho_seal == pytest.approx(800.0)
    assert cfg.M_mech == 5
    assert cfg.dt_mech == pytest.approx(0.05)
    assert cfg.dt_mech < 7.0 / 120.0

    m3 = M3TANCell(cfg, latent_integrator="exp_euler")
    m0 = M0MarkovMLP(cfg)
    m1 = M1OverparamMLP(cfg)

    assert count_parameters(m3) == 578
    assert count_parameters(m0) == 588
    assert count_parameters(m1) == 68360
    assert m3.latent_integrator == "exp_euler"

    m3_built = build_model("M3", cfg, latent_integrator="exp_euler")
    m0_built = build_model("M0", cfg)
    m1_built = build_model("M1", cfg)
    assert count_parameters(m3_built) == 578
    assert count_parameters(m0_built) == 588
    assert count_parameters(m1_built) == 68360

    bz = compute_latent_bound_Bz(m3)
    assert bz is not None and math.isfinite(bz) and bz > 0.0
    assert compute_latent_bound_Bz(m0) is None
    assert compute_latent_bound_Bz(m1) is None

    with pytest.raises(ValueError):
        build_model("M0", cfg, latent_integrator="exp_euler")
    with pytest.raises(ValueError):
        build_model("M1", cfg, lambda_max=1.0)
    with pytest.raises(ValueError):
        M3TANCell(cfg, latent_integrator="rk4")
    with pytest.raises(ValueError):
        M3TANCell(cfg, lambda_max=0.05)


# ---------------------------------------------------------------------------
# 2. manifest.json & real dataset integrity (+ tmp_path tamper/missing tests)
# ---------------------------------------------------------------------------


def test_real_manifest_and_dataset_integrity() -> None:
    data_dir = default_scratch_data_dir()
    manifest_path = data_dir / "manifest.json"
    assert manifest_path.is_file()

    manifest = verify_manifest(data_dir=data_dir, allow_offline_fixture=False)
    dois = {c["doi"] for c in manifest["citations"]}
    assert {"10.1098/rsif.2020.0143", "10.1016/j.jtbi.2015.10.040"}.issubset(dois)

    specs = expected_csv_specs()
    assert len(specs) == 27
    assert set(manifest["files"].keys()) == {s["rel_path"] for s in specs}

    for rel_path, entry in manifest["files"].items():
        csv_path = data_dir / rel_path
        assert csv_path.is_file()
        assert csv_path.stat().st_size == entry["bytes"]
        assert compute_sha256(csv_path) == entry["sha256"]

    dataset = load_scratch_dataset(data_dir=data_dir, allow_offline_fixture=False)
    assert len(dataset["wells"]) == 9
    assert tuple(dataset["train_wells"]) == TRAIN_WELLS
    assert tuple(dataset["holdout_wells"]) == HOLDOUT_WELLS
    assert len(dataset["sha256"]) == 27
    assert dataset["times_h"] == [0.0, 18.0, 36.0]

    # Exact canonical cell counts from SPEC.md §3.1 and positive W_gap_0h_um on all 9 wells
    expected_counts = {
        "8000_E2": (183, 322, 652),
        "8000_F2": (427, 657, 1077),
        "8000_G2": (299, 528, 927),
        "10000_A2": (522, 849, 1414),
        "10000_H1": (354, 549, 893),
        "10000_H2": (404, 636, 1121),
        "12000_D2": (731, 1155, 1974),
        "12000_F3": (692, 1336, 1853),
        "12000_H3": (677, 1200, 2013),
    }
    for well, (n0, n18, n36) in expected_counts.items():
        w_data = dataset["wells"][well]
        assert w_data["N_cells"][0.0] == n0
        assert w_data["N_cells"][18.0] == n18
        assert w_data["N_cells"][36.0] == n36
        assert w_data["W_gap_0h_um"] > 0.0
        assert math.isfinite(w_data["W_gap_0h_um"])


def test_manifest_tamper_and_missing_csv_rejected_in_tmp_path(tmp_path: Path) -> None:
    real_dir = default_scratch_data_dir()
    copy_dir = tmp_path / "scratch_copy"
    shutil.copytree(real_dir, copy_dir)

    # Sanity: exact copy passes full strict verification
    verify_manifest(data_dir=copy_dir, allow_offline_fixture=False)

    first_rel = expected_csv_specs()[0]["rel_path"]
    target_csv = copy_dir / first_rel
    original_bytes = target_csv.read_bytes()

    # Case A: Same byte length, tampered content -> SHA-256 mismatch -> ValueError
    tampered = bytearray(original_bytes)
    tampered[0] = ord("9") if tampered[0] != ord("9") else ord("8")
    assert len(tampered) == len(original_bytes)
    target_csv.write_bytes(bytes(tampered))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(data_dir=copy_dir, allow_offline_fixture=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_scratch_dataset(data_dir=copy_dir, allow_offline_fixture=False)

    # Case B: Missing CSV file -> RuntimeError
    target_csv.unlink()
    with pytest.raises(RuntimeError, match="Missing dataset CSV"):
        verify_manifest(data_dir=copy_dir, allow_offline_fixture=False)
    with pytest.raises(RuntimeError, match="Missing dataset CSV"):
        load_scratch_dataset(data_dir=copy_dir, allow_offline_fixture=False)


# ---------------------------------------------------------------------------
# 3. Differentiable O(N) cell-list mechanics & FastSoftTissueSimulator parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "grad_atol", "grad_rtol"),
    [
        (torch.float64, 1e-10, 1e-10),
        (torch.float32, 5e-5, 1e-5),
    ],
)
@pytest.mark.parametrize("n_cells", [64, 240])
def test_cell_list_forces_forward_and_backward_parity(
    dtype: torch.dtype,
    grad_atol: float,
    grad_rtol: float,
    n_cells: int,
) -> None:
    rng = np.random.default_rng(1234 + n_cells)
    # Dense cluster inside [-0.25, 0.25]^2 so pairs populate < r_eq, [r_eq, r_cut), and >= r_cut
    x_np = rng.uniform(-0.22, 0.22, size=(n_cells, 2))
    m_np = rng.uniform(0.25, 1.0, size=(n_cells,))

    r_eq, r_cut, k_rep, k_adh = 0.021, 0.033, 0.80, 0.04

    x_ref = torch.tensor(x_np, dtype=dtype, requires_grad=True)
    m_ref = torch.tensor(m_np, dtype=dtype, requires_grad=True)
    f_ref, rho_ref = compute_soft_forces(x_ref, m_ref, r_eq, r_cut, k_rep, k_adh)

    x_fast = torch.tensor(x_np, dtype=dtype, requires_grad=True)
    m_fast = torch.tensor(m_np, dtype=dtype, requires_grad=True)
    f_fast, rho_fast = compute_soft_forces_cell_list(x_fast, m_fast, r_eq, r_cut, k_rep, k_adh, L=1.0)

    assert torch.max(torch.abs(f_fast - f_ref)).item() < 1e-6
    assert torch.max(torch.abs(rho_fast - rho_ref)).item() < 1e-6

    w_loss = torch.tensor(rng.normal(size=(n_cells, 2)), dtype=dtype)
    r_loss = torch.tensor(rng.normal(size=(n_cells,)), dtype=dtype)

    loss_ref = (f_ref * w_loss).sum() + (rho_ref * r_loss).sum()
    loss_fast = (f_fast * w_loss).sum() + (rho_fast * r_loss).sum()
    loss_ref.backward()
    loss_fast.backward()

    assert x_ref.grad is not None and x_fast.grad is not None
    assert m_ref.grad is not None and m_fast.grad is not None
    assert torch.allclose(x_fast.grad, x_ref.grad, atol=grad_atol, rtol=grad_rtol)
    assert torch.allclose(m_fast.grad, m_ref.grad, atol=grad_atol, rtol=grad_rtol)


def test_cell_list_empty_single_and_isolated_edge_cases() -> None:
    # Empty N=0
    x0 = torch.zeros((0, 2), dtype=torch.float32)
    m0 = torch.zeros((0,), dtype=torch.float32)
    f0, r0 = compute_soft_forces_cell_list(x0, m0, 0.021, 0.033, 0.80, 0.04)
    assert f0.shape == (0, 2)
    assert r0.shape == (0,)

    # Single cell N=1 with autograd
    x1 = torch.tensor([[0.1, -0.2]], dtype=torch.float32, requires_grad=True)
    m1 = torch.tensor([0.75], dtype=torch.float32, requires_grad=True)
    f1, r1 = compute_soft_forces_cell_list(x1, m1, 0.021, 0.033, 0.80, 0.04)
    assert f1.shape == (1, 2) and torch.all(f1 == 0.0)
    assert r1.shape == (1,) and torch.all(r1 == 0.0)
    (f1.sum() + r1.sum()).backward()
    assert x1.grad is not None and torch.all(x1.grad == 0.0)
    assert m1.grad is not None and torch.all(m1.grad == 0.0)

    # Well-separated isolated cells (no edges within r_cut)
    x_iso = torch.tensor([[-0.8, -0.8], [0.8, 0.8]], dtype=torch.float32, requires_grad=True)
    m_iso = torch.tensor([0.6, 0.7], dtype=torch.float32, requires_grad=True)
    f_iso, r_iso = compute_soft_forces_cell_list(x_iso, m_iso, 0.021, 0.033, 0.80, 0.04)
    assert torch.all(f_iso == 0.0)
    assert torch.all(r_iso == 0.0)
    (f_iso.sum() + r_iso.sum()).backward()
    assert x_iso.grad is not None and torch.all(torch.isfinite(x_iso.grad))
    assert m_iso.grad is not None and torch.all(torch.isfinite(m_iso.grad))


def test_fast_vs_reference_simulator_single_step_parity() -> None:
    cfg = canonical_scratch_config()
    assert cfg.M_mech == 5
    model = M3TANCell(cfg, latent_integrator="exp_euler")

    dataset = load_scratch_dataset(allow_offline_fixture=False)
    coords_um = dataset["wells"]["8000_E2"]["coords_um"][0.0]  # 183 real cells

    state0 = init_scratch_state(coords_um, cfg=cfg, n_slots=260, seed=42)
    ref_sim = SoftTissueSimulator(cfg)
    fast_sim = FastSoftTissueSimulator(cfg)

    next_ref, aux_ref = ref_sim.step(state0, model=model, c_ext=1.0, p_ext=0.0)
    next_fast, aux_fast = fast_sim.step(state0, model=model, c_ext=1.0, p_ext=0.0)

    assert torch.allclose(next_fast.x, next_ref.x, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_fast.z, next_ref.z, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_fast.H, next_ref.H, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_fast.w, next_ref.w, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_fast.d, next_ref.d, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_fast.c_grid, next_ref.c_grid, atol=1e-5, rtol=1e-5)
    assert torch.allclose(next_fast.p_grid, next_ref.p_grid, atol=1e-5, rtol=1e-5)
    assert next_fast.t == pytest.approx(next_ref.t)
    assert aux_fast["n_divisions"] == aux_ref["n_divisions"]
    assert aux_fast["slot_overflow_count"] == aux_ref["slot_overflow_count"]
    for key in ("V_max", "r_prol", "r_death", "chi"):
        assert torch.allclose(aux_fast[key], aux_ref[key], atol=1e-5, rtol=1e-5)

    # Autograd smoke check through FastSoftTissueSimulator step -> 1D observables
    model.zero_grad()
    obs = compute_scratch_observables(next_fast, cfg=cfg, hard_mode=False)
    loss = obs["rho_y"].sum() + obs["N_eff"]
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.all(torch.isfinite(g)) for g in grads)


# ---------------------------------------------------------------------------
# 4. 1D scratch observables, mass conservation, parity & wound-gap edge cases
# ---------------------------------------------------------------------------


def test_1d_scratch_observables_mass_conservation_parity_and_autograd() -> None:
    rng = np.random.default_rng(99)
    y_np = np.concatenate([np.array([-1.0, 1.0]), rng.uniform(-0.98, 0.98, size=(150,))])
    x_np = np.stack([rng.uniform(-0.7, 0.7, size=y_np.shape), y_np], axis=1)
    w_np = rng.uniform(0.05, 0.95, size=y_np.shape)

    rho_np = compute_scratch_rho_y_numpy(y_np, weights=w_np)
    rho_t64 = compute_scratch_rho_y_torch(
        torch.tensor(y_np, dtype=torch.float64),
        weights=torch.tensor(w_np, dtype=torch.float64),
    )

    assert rho_np.shape == (N_BINS,)
    assert np.max(np.abs(rho_t64.numpy() - rho_np)) < 1e-10

    # Exact mass conservation: sum(rho_b * A_bin) == sum(w_i)
    expected_mass = float(np.sum(w_np))
    mass_np = float(np.sum(rho_np) * A_BIN_MM2)
    mass_t64 = float(rho_t64.sum().item() * A_BIN_MM2)
    assert abs(mass_np - expected_mass) < 1e-5
    assert abs(mass_t64 - expected_mass) < 1e-5

    # Compare compute_scratch_observables in soft and hard modes across torch/numpy
    for hard_mode in (False, True):
        out_np = compute_scratch_observables({"x": x_np, "w": w_np}, hard_mode=hard_mode)
        out_t = compute_scratch_observables(
            {
                "x": torch.tensor(x_np, dtype=torch.float64),
                "w": torch.tensor(w_np, dtype=torch.float64),
            },
            hard_mode=hard_mode,
        )
        assert np.max(np.abs(out_t["rho_y"].numpy() - out_np["rho_y"])) < 1e-10
        assert abs(float(out_t["N_eff"].item()) - out_np["N_eff"]) < 1e-10
        assert abs(float(np.sum(out_np["rho_y"]) * A_BIN_MM2) - out_np["N_eff"]) < 1e-5

    # Autograd gradient flow in soft mode
    x_var = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    w_var = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    obs = compute_scratch_observables({"x": x_var, "w": w_var}, hard_mode=False)
    target = torch.linspace(1.0, 2.0, N_BINS, dtype=torch.float64)
    loss = ((obs["rho_y"] - target) ** 2).sum() + (obs["N_eff"] - 100.0) ** 2
    loss.backward()
    assert x_var.grad is not None and torch.all(torch.isfinite(x_var.grad))
    assert float(x_var.grad[:, 1].abs().sum().item()) > 0.0
    assert w_var.grad is not None and torch.all(torch.isfinite(w_var.grad))
    assert float(w_var.grad.abs().sum().item()) > 0.0


def test_wound_gap_and_lateral_escape_edge_cases() -> None:
    # Uniform confluent profile -> zero gap
    uniform = np.full((N_BINS,), 500.0, dtype=np.float64)
    w_uni, flank_uni = compute_wound_gap_from_profile(uniform)
    assert flank_uni == pytest.approx(500.0)
    assert w_uni == pytest.approx(0.0)

    # Interior deficit completely empty (0..13 interior bins = 0), flanks = 500
    open_gap = np.full((N_BINS,), 500.0, dtype=np.float64)
    open_gap[3:17] = 0.0
    w_open, flank_open = compute_wound_gap_from_profile(open_gap)
    assert flank_open == pytest.approx(500.0)
    assert w_open == pytest.approx(14.0 * DY_UM)  # 1330.0 um

    # Interior overshoot above flank is clamped to 0 deficit
    overshoot = np.full((N_BINS,), 200.0, dtype=np.float64)
    overshoot[3:17] = 600.0
    w_over, _ = compute_wound_gap_from_profile(overshoot)
    assert w_over == pytest.approx(0.0)

    # Speed over 36 h: linear closure from 1330 um -> 665 um -> 0 um
    half_gap = np.full((N_BINS,), 500.0, dtype=np.float64)
    half_gap[3:17] = 250.0
    metrics = compute_wound_gap_and_speed(open_gap, half_gap, uniform)
    assert metrics["W_gap_0h_um"] == pytest.approx(14.0 * DY_UM)
    assert metrics["W_gap_18h_um"] == pytest.approx(7.0 * DY_UM)
    assert metrics["W_gap_36h_um"] == pytest.approx(0.0)
    assert metrics["front_speed_um_per_h"] == pytest.approx((14.0 * DY_UM) / (2.0 * 36.0))

    # Lateral escape fraction checks
    x_test = np.array(
        [
            [0.80, 0.0],   # alive & escaped (|x| > 720/950 = 0.75789)
            [-0.85, 0.1],  # alive & escaped
            [0.50, 0.0],   # alive & inside FOV
            [0.95, 0.0],   # dead (w <= 0.15) -> ignored
        ],
        dtype=np.float64,
    )
    w_test = np.array([0.5, 0.5, 0.5, 0.05], dtype=np.float64)
    assert compute_lateral_escape_fraction(x_test, w_test) == pytest.approx(2.0 / 3.0)
    assert compute_lateral_escape_fraction(np.zeros((0, 2)), np.zeros((0,))) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 5. Track 5 rho_seal bath-exchange scaling & guardrails on real 12000_H3
# ---------------------------------------------------------------------------


def test_track5_rho_seal_bath_exchange_scaling_on_real_12000_h3() -> None:
    dataset = load_scratch_dataset(allow_offline_fixture=False)
    coords_um = dataset["wells"]["12000_H3"]["coords_um"][36.0]  # N = 2013 real confluent cells
    assert coords_um.shape == (2013, 2)

    coords_norm = normalize_coords_um(coords_um)
    cfg_scaled = canonical_scratch_config()
    assert cfg_scaled.rho_seal == pytest.approx(800.0)
    assert cfg_scaled.M_mech == 5

    bound = cfg_scaled.L - cfg_scaled.r_eq
    x_t = torch.tensor(np.clip(coords_norm, -bound, bound), dtype=torch.float32)
    m_t = torch.full((x_t.shape[0],), W_BAR_0, dtype=torch.float32)
    w_t = m_t.clone()

    rho_m = cic_splat(x_t, m_t, cfg_scaled.G, cfg_scaled.L)
    ratio_800 = torch.exp(-rho_m / 800.0).numpy()
    ratio_120 = torch.exp(-rho_m / 120.0).numpy()

    p95_rho = float(np.percentile(rho_m.numpy(), 95))
    assert p95_rho > 400.0
    ratio_p95_800 = float(np.exp(-p95_rho / 800.0))
    ratio_p95_120 = float(np.exp(-p95_rho / 120.0))

    assert ratio_p95_800 > 0.25
    assert ratio_p95_120 < 1e-2
    assert float(np.mean(ratio_800)) > float(np.mean(ratio_120))

    # Advance PDE with M3TANCell uptake under rho_seal=800.0 vs unscaled rho_seal=120.0
    cfg_unscaled = SimConfig(
        L=cfg_scaled.L,
        G=cfg_scaled.G,
        dt=cfg_scaled.dt,
        l0_um=cfg_scaled.l0_um,
        r_eq=cfg_scaled.r_eq,
        r_cut=cfg_scaled.r_cut,
        rho_seal=120.0,
        M_mech=5,
    )
    pde_800 = ReactionDiffusionPDE2D(cfg_scaled)
    pde_120 = ReactionDiffusionPDE2D(cfg_unscaled)

    m3 = M3TANCell(cfg_scaled, latent_integrator="exp_euler")
    u_confluent = torch.zeros((x_t.shape[0], cfg_scaled.d_u), dtype=torch.float32)
    u_confluent[:, 0] = 1.0
    u_confluent[:, 2] = 1.0
    z_zero = torch.zeros((x_t.shape[0], cfg_scaled.d_z), dtype=torch.float32)
    H_confluent = u_confluent[:, None, :].repeat(1, cfg_scaled.W, 1)
    with torch.no_grad():
        _, _, rates = m3.forward_step(u_confluent, z_zero, H_confluent, cfg_scaled.dt)
    v_max = rates["V_max"]

    c_800 = torch.ones((cfg_scaled.G, cfg_scaled.G), dtype=torch.float32)
    p_800 = torch.zeros_like(c_800)
    c_120 = torch.ones_like(c_800)
    p_120 = torch.zeros_like(c_800)

    for _ in range(8):
        c_800, p_800 = pde_800.step(c_800, p_800, x_t, w_t, v_max, 1.0, 0.0)
        c_120, p_120 = pde_120.step(c_120, p_120, x_t, w_t, v_max, 1.0, 0.0)

    c_min_800 = float(c_800.min().item())
    c_min_120 = float(c_120.min().item())
    assert c_min_800 >= 0.70
    assert c_min_120 < 0.25
    assert c_min_800 > c_min_120 + 0.40


# ---------------------------------------------------------------------------
# 6. Generated benchmark artifacts (results_wetlab_extra.json, PNG, Report) & --smoke E2E
# ---------------------------------------------------------------------------


def _validate_results_payload(data: dict[str, Any], manifest: dict[str, Any], expected_mode: str | None = None) -> None:
    _assert_all_finite_json(data)

    required_top = {
        "metadata",
        "dataset_manifest_summary",
        "rho_seal_ablation",
        "split",
        "models",
    }
    assert required_top.issubset(set(data.keys()))

    meta = data["metadata"]
    if expected_mode is not None:
        assert meta["mode"] == expected_mode
    else:
        assert meta["mode"] in ("full", "quick", "smoke")

    cfg = meta["config"]
    assert cfg["l0_um"] == pytest.approx(950.0)
    assert cfg["r_eq"] == pytest.approx(0.021)
    assert cfg["r_cut"] == pytest.approx(0.033)
    assert cfg["rho_seal"] == pytest.approx(800.0)
    assert cfg["M_mech"] == 5
    assert cfg["latent_integrator"] == "exp_euler"
    assert cfg["T_push"] == 9
    assert cfg["T_total"] == 18
    assert cfg["dt"] == pytest.approx(0.25)
    assert cfg["hours_per_step"] == pytest.approx(2.0)
    assert cfg["n_slots"] == 2800

    summary = data["dataset_manifest_summary"]
    assert summary["n_wells_total"] == 9
    assert summary["n_files_csv"] == 27
    manifest_sha = {k: v["sha256"] for k, v in manifest["files"].items()}
    assert summary["sha256"] == manifest_sha
    assert set(summary["well_diagnostics_empirical"].keys()) == set(TRAIN_WELLS) | set(HOLDOUT_WELLS)
    for well_diag in summary["well_diagnostics_empirical"].values():
        assert well_diag["W_gap_0h_um"] > 0.0

    ablation = data["rho_seal_ablation"]
    assert ablation["c_min_800"] >= 0.70
    assert ablation["c_min_800"] > ablation["c_min_120"]
    assert ablation["gamma_bath_ratio_p95_800"] > ablation["gamma_bath_ratio_p95_120"]

    split = data["split"]
    assert tuple(split["train_wells"]) == TRAIN_WELLS
    assert tuple(split["holdout_wells"]) == HOLDOUT_WELLS

    expected_params = {"M3": 578, "M0": 588, "M1": 68360}
    models = data["models"]
    assert set(models.keys()) == {"M3", "M0", "M1"}
    for name, n_params in expected_params.items():
        m_res = models[name]
        assert m_res["n_params"] == n_params
        assert len(m_res["training_loss_history"]) >= 1
        assert "train_summary" in m_res

        hw = m_res["holdout_wells"]
        assert set(hw.keys()) == set(HOLDOUT_WELLS)
        for well_res in hw.values():
            for req_key in (
                "W_gap_0h_um",
                "W_gap_18h_um",
                "W_gap_36h_um",
                "rho_flank_0h",
                "rho_flank_18h",
                "rho_flank_36h",
                "front_speed_exp_um_per_h",
                "front_speed_pred_um_per_h",
                "front_speed_abs_error_um_per_h",
                "slot_overflow_count",
                "lateral_escape_fraction",
            ):
                assert req_key in well_res
            assert 0.0 <= float(well_res["lateral_escape_fraction"]) <= 1.0

        pooled = m_res["holdout_pooled"]
        for req_pooled in (
            "rho_rmse_cells_per_mm2",
            "rho_nrmse",
            "rho_pearson_r",
            "front_speed_abs_error_um_per_h",
            "N_rmse",
            "N_mape",
        ):
            assert req_pooled in pooled
            assert math.isfinite(float(pooled[req_pooled]))

        guard = m_res["guardrails"]
        for req_g in (
            "R_cons_max",
            "R_cons_mean",
            "conservation_violation_rate",
            "neg_vmax_frac_mean",
            "max_c_over_cext",
            "z_inf_max",
            "B_z",
            "slot_overflow_count",
            "lateral_escape_fraction",
        ):
            assert req_g in guard
        assert 0.0 <= float(guard["lateral_escape_fraction"]) <= 1.0

    # Strict M3 trust & conservation invariants (SPEC.md §5)
    m3_guard = models["M3"]["guardrails"]
    assert m3_guard["conservation_violation_rate"] == pytest.approx(0.0)
    assert m3_guard["R_cons_max"] <= 1e-6
    assert m3_guard["neg_vmax_frac_mean"] == pytest.approx(0.0)
    assert m3_guard["B_z"] is not None and float(m3_guard["B_z"]) > 0.0
    assert float(m3_guard["z_inf_max"]) <= float(m3_guard["B_z"]) + 1e-6
    assert m3_guard["slot_overflow_count"] == 0


def test_results_wetlab_extra_json_schema_and_guardrails() -> None:
    results_path = _WETLAB_DIR / "results_wetlab_extra.json"
    assert results_path.is_file(), f"Missing benchmark output JSON: {results_path}"

    raw_text = results_path.read_text(encoding="utf-8")
    data = json.loads(raw_text, parse_constant=_reject_nan_constant)
    manifest = verify_manifest(allow_offline_fixture=False)
    _validate_results_payload(data, manifest)


def test_results_figure_and_report_artifacts() -> None:
    fig_path = _WETLAB_DIR / "fig_wetlab_scratch.png"
    assert fig_path.is_file(), f"Missing benchmark figure: {fig_path}"
    fig_bytes = fig_path.read_bytes()
    assert len(fig_bytes) > 1024
    assert fig_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    report_path = _WETLAB_DIR / "WETLAB_EXTRA_REPORT.md"
    assert report_path.is_file(), f"Missing scientific report: {report_path}"
    report_text = report_path.read_text(encoding="utf-8").strip()
    assert len(report_text) > 500
    assert "scratchIBM" in report_text
    assert "10.1098/rsif.2020.0143" in report_text
    assert "10.1016/j.jtbi.2015.10.040" in report_text
    assert "rho_seal" in report_text
    assert "lateral_escape_fraction" in report_text
    assert "M3" in report_text and "M0" in report_text and "M1" in report_text


def test_smoke_e2e_run_wetlab_scratch(tmp_path: Path) -> None:
    runner_path = _WETLAB_DIR / "run_wetlab_scratch.py"
    assert runner_path.is_file(), f"Missing runner script: {runner_path}"

    out_dir = tmp_path / "smoke_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("NUMBA_THREADING_LAYER", "tbb")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    proc = subprocess.run(
        [
            sys.executable,
            str(runner_path),
            "--smoke",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"run_wetlab_scratch.py --smoke failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    smoke_json = out_dir / "results_wetlab_extra.json"
    assert smoke_json.is_file()
    smoke_data = json.loads(smoke_json.read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
    manifest = verify_manifest(allow_offline_fixture=False)
    _validate_results_payload(smoke_data, manifest, expected_mode="smoke")

    smoke_png = out_dir / "fig_wetlab_scratch.png"
    assert smoke_png.is_file()
    assert smoke_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    smoke_md = out_dir / "WETLAB_EXTRA_REPORT.md"
    assert smoke_md.is_file()
    assert len(smoke_md.read_text(encoding="utf-8").strip()) > 200
