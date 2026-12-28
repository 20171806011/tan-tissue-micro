"""Executable black-box conformance tests against the formal Lean 4 / Track 3 specification.

Covers SPEC.md §4.5:
1. Exact parameter counts (M3=578, M2=578, M0=588, M1=68360) and strict O(1) W-independence.
2. Exact 1,688 FLOPs/cell & SRAM residency (2,312 B < 128 KB vs M1 273,440 B > 256 KB).
3. Frozen checkpoint strict=True backward compatibility across euler & exp_euler + M_mech=1 default.
4. Patankar-IMEX [0, c_max] box invariance for dt_sub in {0.005, 0.0625, 0.25, 1.0}.
5. Exponential Euler unconditional boundedness at dt=10.0 vs Euler divergence (PyTorch & Numba),
   lambda -> 0+ Taylor limit stability, and lambda_max >= 0.10 validation/clamping.
6. Z=6 hexagonal cluster mechanical stability with M_mech=5 vs M_mech=1 (Soft & Hard + parity).
7. Tri-modal O(N) trust_diagnostics (R_cons, B_z, d_u, K_col, D_OOD, sigma_ens, TriModalTrustMonitor).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tan_tissue.accounting import compute_1m_accounting
from tan_tissue.config import SimConfig
from tan_tissue.gpu_kernels import torch_tile_tan_step
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    extract_m3_numpy_weights,
    hard_tan_step,
)
from tan_tissue.models import (
    M0MarkovMLP,
    M1OverparamMLP,
    M2NoMetricTAN,
    M3TANCell,
    build_model,
    count_parameters,
)
from tan_tissue.pde import ReactionDiffusionPDE2D
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.trust_diagnostics import (
    SensoryManifoldReference,
    TriModalTrustMonitor,
    TrustReport,
    compute_collision_jacobian,
    compute_conservation_residual,
    compute_ensemble_disagreement,
    compute_latent_bound_Bz,
    compute_ood_diagnostics,
    compute_sensory_mahalanobis,
    fit_sensory_manifold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_STEP1_M3 = REPO_ROOT / "results" / "checkpoints" / "step1_M3_best.pt"


# ==============================================================================
# 1. Exact Parameter Counts & O(1)-in-W Independence
# ==============================================================================


def test_exact_parameter_counts_and_w_independence():
    m3_w5 = M3TANCell(SimConfig(W=5))
    m3_w12 = M3TANCell(SimConfig(W=12))
    m2_w5 = M2NoMetricTAN(SimConfig(W=5))
    m0_w5 = M0MarkovMLP(SimConfig(W=5))
    m1_w5 = M1OverparamMLP(SimConfig(W=5))
    m1_w12 = M1OverparamMLP(SimConfig(W=12))

    assert count_parameters(m3_w5) == 578
    assert count_parameters(m3_w12) == 578
    assert count_parameters(m2_w5) == 578
    assert count_parameters(m0_w5) == 588
    assert count_parameters(m1_w5) == 68360
    assert count_parameters(m1_w12) > count_parameters(m1_w5)

    # Guardrail options must not register extra parameters or buffers
    m3_exp = build_model("M3", SimConfig(W=12), latent_integrator="exp_euler", lambda_max=0.5)
    assert count_parameters(m3_exp) == 578
    assert len(list(m3_exp.buffers())) == 0
    assert m3_exp.window_size == 12

    # Forward step works cleanly for larger W=12
    u = torch.randn((6, 4), dtype=torch.float32)
    z = torch.zeros((6, 4), dtype=torch.float32)
    H = torch.randn((6, 12, 4), dtype=torch.float32)
    z_next, H_next, out = m3_exp.forward_step(u, z, H, dt=0.25)
    assert z_next.shape == (6, 4)
    assert H_next.shape == (6, 12, 4)
    assert torch.isfinite(z_next).all()
    assert torch.all((out["V_max"] >= 0.0) & (out["V_max"] <= 0.0040 + 1e-7))


def test_build_model_guardrail_validation():
    with pytest.raises(ValueError):
        build_model("M3", unknown_kw=123)
    with pytest.raises(ValueError):
        build_model("M3", latent_integrator="rk4")
    with pytest.raises(ValueError):
        build_model("M0", latent_integrator="exp_euler")
    with pytest.raises(ValueError):
        build_model("M1", lambda_max=0.5)

    # Default guardrail kwargs on M0/M1 succeed cleanly
    assert count_parameters(build_model("M0", latent_integrator="euler", lambda_max=None)) == 588
    assert count_parameters(build_model("M1", latent_integrator="euler", lambda_max=None)) == 68360


# ==============================================================================
# 2. Exact FLOPs/cell & SRAM Residency Accounting
# ==============================================================================


def test_accounting_1688_flops_and_sram_residency():
    acc = compute_1m_accounting(N=1_000_000)

    for dim_key in ("2d", "3d"):
        sub = acc[dim_key]
        assert sub["flops"]["tan_cell_per_cell"] == 1688.0
        assert sub["config"]["tan_cell_params"] == 578

        m3_weight_bytes = int(sub["memory_bytes"]["model_weights"])
        assert m3_weight_bytes == 578 * 4 == 2312
        assert m3_weight_bytes < 128 * 1024

    m1_weight_bytes = count_parameters(M1OverparamMLP()) * 4
    assert m1_weight_bytes == 273440
    assert m1_weight_bytes > 256 * 1024


# ==============================================================================
# 3. Frozen Checkpoint strict=True Compatibility & M_mech=1 Default
# ==============================================================================


def test_checkpoint_strict_compatibility_and_default_m_mech():
    cfg_default = SimConfig()
    assert cfg_default.M_mech == 1
    assert math.isclose(cfg_default.dt_mech, cfg_default.dt, rel_tol=1e-12)
    assert math.isclose(SimConfig(M_mech=5).dt_mech, 0.05, rel_tol=1e-12)

    with pytest.raises(ValueError):
        SimConfig(M_mech=0)
    with pytest.raises(ValueError):
        SimConfig(M_pde=0)

    if not CKPT_STEP1_M3.exists():
        pytest.skip(f"Frozen checkpoint not found at {CKPT_STEP1_M3}")

    raw = torch.load(CKPT_STEP1_M3, map_location="cpu", weights_only=False)
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw

    for integrator in ("euler", "exp_euler"):
        m3 = M3TANCell(cfg_default, latent_integrator=integrator)
        m3.load_state_dict(state_dict, strict=True)
        m3.eval()

        u = torch.full((4, 4), 0.5, dtype=torch.float32)
        z = torch.zeros((4, 4), dtype=torch.float32)
        H = torch.full((4, cfg_default.W, 4), 0.5, dtype=torch.float32)
        with torch.no_grad():
            z_next, _, out = m3.forward_step(u, z, H, dt=cfg_default.dt)
        assert torch.isfinite(z_next).all()
        assert torch.all((out["V_max"] >= 0.0) & (out["V_max"] <= cfg_default.V_max_cap + 1e-7))


# ==============================================================================
# 4. Patankar-IMEX [0, c_max] Box Invariance Across dt_sub Values
# ==============================================================================


@pytest.mark.parametrize("dt_sub", [0.005, 0.0625, 0.25, 1.0])
def test_patankar_imex_box_invariance_across_dt_sub(dt_sub: float):
    # Use M_pde=2 with dt = 2 * dt_sub so cfg.dt_sub == dt_sub exactly
    cfg = SimConfig(dt=2.0 * dt_sub, M_pde=2, M_mech=1)
    assert math.isclose(cfg.dt_sub, dt_sub, rel_tol=1e-12)

    c_ext, p_ext = 1.0, 0.8
    pde = ReactionDiffusionPDE2D(cfg)

    rng = torch.Generator().manual_seed(123)
    n_cells = 180
    x = (torch.rand((n_cells, 2), generator=rng) * 2.0 - 1.0) * 0.45
    w = torch.full((n_cells,), 0.85, dtype=torch.float32)
    v_max = torch.full((n_cells,), 0.04, dtype=torch.float32)  # 10x V_max_cap stress

    c = torch.full((cfg.G, cfg.G), c_ext, dtype=torch.float32)
    p = torch.full((cfg.G, cfg.G), p_ext, dtype=torch.float32)
    for _ in range(4):
        c, p = pde.step(c, p, x, w, v_max, c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)
        assert torch.isfinite(c).all() and torch.isfinite(p).all()
        assert torch.all((c >= 0.0) & (c <= c_ext + 1e-6))
        assert torch.all((p >= 0.0) & (p <= p_ext + 1e-6))

    # Also verify HardDiscreteSimulator (Numba RB-GS Patankar-IMEX) under identical dt_sub
    model = M3TANCell(cfg, latent_integrator="exp_euler")
    model.eval()
    weights = extract_m3_numpy_weights(model)
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=256)
    hard_sim.init_disk(n_cells=120, radius=0.40, c_ext=c_ext, p_ext=p_ext, w0=0.60, seed=19)
    for _ in range(3):
        hard_sim.step(c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)
        assert np.all(np.isfinite(hard_sim.c_grid))
        assert np.all(np.isfinite(hard_sim.p_grid))
        assert np.all((hard_sim.c_grid >= 0.0) & (hard_sim.c_grid <= c_ext + 1e-6))
        assert np.all((hard_sim.p_grid >= 0.0) & (hard_sim.p_grid <= p_ext + 1e-6))


# ==============================================================================
# 5. Exponential Euler Boundedness, Taylor Limit & lambda_max Guardrails
# ==============================================================================


def test_exponential_euler_boundedness_vs_euler_divergence_torch_and_numba():
    torch.manual_seed(7)
    cfg = SimConfig()
    m_euler = M3TANCell(cfg, latent_integrator="euler")
    m_exp = M3TANCell(cfg, latent_integrator="exp_euler")

    # Configure lambda_k > 0.2 so at dt=10.0, dt * lambda_k > 2.0 (Euler amplification |1 - dt*lam| > 1)
    with torch.no_grad():
        m_euler.lambda_raw.fill_(0.0)  # lam = 0.10 + ln(2) ~= 0.7931 -> dt*lam ~= 7.931
        m_exp.load_state_dict(m_euler.state_dict())
    m_euler.eval()
    m_exp.eval()

    w_euler = extract_m3_numpy_weights(m_euler)
    w_exp = extract_m3_numpy_weights(m_exp)
    assert w_euler.latent_integrator == "euler"
    assert w_exp.latent_integrator == "exp_euler"

    with torch.no_grad():
        alpha_z = torch.nn.functional.softplus(m_exp.alpha_z_raw)
        lam = 0.10 + torch.nn.functional.softplus(m_exp.lambda_raw)
        Bz = (alpha_z / lam).max().item()

    B = 8
    dt_extreme = 10.0
    u = torch.full((B, 4), 1.5, dtype=torch.float32)
    H0 = torch.full((B, cfg.W, 4), 0.5, dtype=torch.float32)
    z0 = torch.full((B, 4), 2.5, dtype=torch.float32)
    expected_bound = max(float(z0.abs().max().item()), Bz)

    # PyTorch comparison
    z_e, H_e = z0.clone(), H0.clone()
    z_x, H_x = z0.clone(), H0.clone()
    with torch.no_grad():
        for _ in range(6):
            z_e, H_e, _ = m_euler.forward_step(u, z_e, H_e, dt=dt_extreme)
            z_x, H_x, out_x = m_exp.forward_step(u, z_x, H_x, dt=dt_extreme)
            assert torch.isfinite(z_x).all()
            assert float(z_x.abs().max().item()) <= expected_bound + 1e-5
            assert torch.all((out_x["V_max"] >= 0.0) & (out_x["V_max"] <= cfg.V_max_cap + 1e-7))

    assert float(z_e.abs().max().item()) > 100.0, "Explicit Euler must diverge for dt * lam > 2"

    # Numba hard_tan_step and torch_tile_tan_step parity at dt=10.0
    z_nb_e, H_nb_e = z0.numpy().copy(), H0.numpy().copy()
    z_nb_x, H_nb_x = z0.numpy().copy(), H0.numpy().copy()
    for _ in range(6):
        z_nb_e, H_nb_e, _ = hard_tan_step(u.numpy(), z_nb_e, H_nb_e, w_euler, dt=dt_extreme)
        z_nb_x, H_nb_x, out_nb_x = hard_tan_step(u.numpy(), z_nb_x, H_nb_x, w_exp, dt=dt_extreme)
        assert np.all(np.isfinite(z_nb_x))
        assert float(np.max(np.abs(z_nb_x))) <= expected_bound + 1e-5
        assert np.all((out_nb_x["V_max"] >= 0.0) & (out_nb_x["V_max"] <= cfg.V_max_cap + 1e-7))

    assert float(np.max(np.abs(z_nb_e))) > 100.0
    np.testing.assert_allclose(z_x.numpy(), z_nb_x, atol=1e-4, rtol=1e-4)

    with torch.no_grad():
        z_tile_x, _, out_tile_x = torch_tile_tan_step(u, z0, H0, m_exp, dt=dt_extreme, tile_size=4)
        z_pt1_x, _, out_pt1_x = m_exp.forward_step(u, z0, H0, dt=dt_extreme)
    assert torch.allclose(z_tile_x, z_pt1_x, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_tile_x["V_max"], out_pt1_x["V_max"], atol=1e-5, rtol=1e-5)


def test_exponential_euler_small_lambda_dt_taylor_limit_and_lambda_max():
    # Validate lambda_max >= 0.10 constraint
    for bad_lmax in (0.09, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            M3TANCell(latent_integrator="exp_euler", lambda_max=bad_lmax)
        with pytest.raises(ValueError):
            M2NoMetricTAN(latent_integrator="exp_euler", lambda_max=bad_lmax)

    # Verify cfg fallback and clamping behavior
    cfg_ns = SimpleNamespace(W=5, lambda_max=0.35)
    m_clamped = M3TANCell(cfg_ns, latent_integrator="exp_euler")
    assert m_clamped.lambda_max == 0.35
    with torch.no_grad():
        m_clamped.lambda_raw.fill_(5.0)  # unclamped lam > 5.0, clamped to 0.35
    m_clamped.eval()

    w_clamped = extract_m3_numpy_weights(m_clamped)
    assert w_clamped.lambda_max == 0.35
    assert np.all(w_clamped.lam >= 0.10 - 1e-12)
    assert np.all(w_clamped.lam <= 0.35 + 1e-7)

    # Trigger x_lam = lam * dt <= 1e-6 Taylor branch cleanly in both PyTorch and Numba
    dt_tiny = 1e-6  # lam <= 0.35 => x_lam <= 3.5e-7 <= 1e-6
    u = torch.randn((5, 4), dtype=torch.float32)
    z = torch.randn((5, 4), dtype=torch.float32)
    H = torch.randn((5, 5, 4), dtype=torch.float32)
    with torch.no_grad():
        z_pt, _, out_pt = m_clamped.forward_step(u, z, H, dt=dt_tiny)
    z_nb, _, out_nb = hard_tan_step(u.numpy(), z.numpy(), H.numpy(), w_clamped, dt=dt_tiny)

    assert torch.isfinite(z_pt).all()
    assert np.all(np.isfinite(z_nb))
    np.testing.assert_allclose(z_pt.numpy(), z_nb, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(out_pt["V_max"].numpy(), out_nb["V_max"], atol=1e-6, rtol=1e-6)

    # Compare Taylor branch vs un-clamped exact Euler at dt=1e-6 (difference is O(dt^2) ~ 1e-12)
    m_eul = M3TANCell(cfg_ns, latent_integrator="euler")
    with torch.no_grad():
        m_eul.load_state_dict(m_clamped.state_dict())
        z_eul, _, _ = m_eul.forward_step(u, z, H, dt=dt_tiny)
    assert torch.allclose(z_pt, z_eul, atol=1e-6, rtol=1e-6)


# ==============================================================================
# 6. Z=6 Confluent Hexagonal Stability (M_mech=5 vs M_mech=1) & Parity
# ==============================================================================


def _build_compressed_hex_cluster(r_spacing: float) -> np.ndarray:
    """19-cell 2-ring Z=6 hexagonal cluster (1 center + 6 + 12 neighbors)."""
    pts = [(0.0, 0.0)]
    for k in range(6):
        ang = k * math.pi / 3.0
        pts.append((r_spacing * math.cos(ang), r_spacing * math.sin(ang)))
    for k in range(6):
        ang = k * math.pi / 3.0
        pts.append((2.0 * r_spacing * math.cos(ang), 2.0 * r_spacing * math.sin(ang)))
        ang_mid = ang + math.pi / 6.0
        r_mid = math.sqrt(3.0) * r_spacing
        pts.append((r_mid * math.cos(ang_mid), r_mid * math.sin(ang_mid)))
    return np.asarray(pts, dtype=np.float32)


def _measure_hex_oscillation(radii_history: list[float]) -> tuple[float, int]:
    diffs = np.diff(np.asarray(radii_history, dtype=np.float64))
    sign_flips = int(np.sum((diffs[1:] * diffs[:-1]) < -1e-12))
    tail_jump = float(np.max(np.abs(diffs[-3:])))
    return tail_jump, sign_flips


def test_z6_hexagonal_mechanical_stability_soft_and_hard():
    torch.manual_seed(11)
    # Use w_div=1.5 so full-mass m=w=1.0 cells remain non-dividing during Z=6 mechanical relaxation
    cfg1 = SimConfig(G=24, M_pde=2, K_rb=4, M_mech=1, w_div=1.5)
    cfg5 = SimConfig(G=24, M_pde=2, K_rb=4, M_mech=5, w_div=1.5)
    assert cfg5.dt_mech < 7.0 / 120.0 < cfg1.dt_mech

    model = M3TANCell(cfg5, latent_integrator="exp_euler")
    with torch.no_grad():
        # Suppress chemotaxis/growth noise so mechanics dominates Z=6 relaxation
        model.readout_mlp[-1].bias.copy_(torch.tensor([-3.0, -6.0, -6.0, 0.0]))
        model.readout_mlp[-1].weight[3].zero_()
        model.readout_mlp[-1].bias[3] = 0.0
    model.eval()
    weights = extract_m3_numpy_weights(model)

    x_hex = _build_compressed_hex_cluster(r_spacing=0.88 * cfg1.r_eq)
    n_act = x_hex.shape[0]
    n_slots = 24
    n_steps = 10

    def run_soft(cfg: SimConfig) -> list[float]:
        sim = SoftTissueSimulator(cfg)
        x_s = torch.zeros((n_slots, 2), dtype=torch.float32)
        x_s[:n_act] = torch.from_numpy(x_hex.copy())
        w_s = torch.zeros(n_slots, dtype=torch.float32)
        w_s[:n_act] = 1.0
        d_s = torch.zeros(n_slots, dtype=torch.float32)
        z_s = torch.zeros((n_slots, 4), dtype=torch.float32)
        H_s = torch.zeros((n_slots, cfg.W, 4), dtype=torch.float32)
        H_s[:n_act, :, 0] = 1.0
        st = SoftState(
            x=x_s, z=z_s, H=H_s, w=w_s, d=d_s,
            c_grid=torch.ones((cfg.G, cfg.G), dtype=torch.float32),
            p_grid=torch.zeros((cfg.G, cfg.G), dtype=torch.float32),
        )
        r_hist = []
        with torch.no_grad():
            for _ in range(n_steps):
                st, _ = sim.step(st, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)
                r_mean = float(torch.linalg.norm(st.x[1:7] - st.x[0:1], dim=-1).mean().item())
                r_hist.append(r_mean)
        return r_hist

    def run_hard(cfg: SimConfig) -> list[float]:
        sim = HardDiscreteSimulator(cfg, weights, max_cells=n_slots)
        z0 = np.zeros((n_act, 4), dtype=np.float32)
        H0 = np.zeros((n_act, cfg.W, 4), dtype=np.float32)
        H0[:, :, 0] = 1.0
        w0 = np.ones(n_act, dtype=np.float32)
        d0 = np.zeros(n_act, dtype=np.float32)
        sim.set_state(x_hex.copy(), z0, H0, w0, d0,
                      c_grid=np.ones((cfg.G, cfg.G), dtype=np.float32),
                      p_grid=np.zeros((cfg.G, cfg.G), dtype=np.float32))
        r_hist = []
        for _ in range(n_steps):
            sim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
            r_mean = float(np.mean(np.linalg.norm(sim.x[1:7] - sim.x[0:1], axis=-1)))
            r_hist.append(r_mean)
        return r_hist

    r_soft_1 = run_soft(cfg1)
    r_soft_5 = run_soft(cfg5)
    r_hard_1 = run_hard(cfg1)
    r_hard_5 = run_hard(cfg5)

    tail_s1, flips_s1 = _measure_hex_oscillation(r_soft_1)
    tail_s5, flips_s5 = _measure_hex_oscillation(r_soft_5)
    tail_h1, flips_h1 = _measure_hex_oscillation(r_hard_1)
    tail_h5, flips_h5 = _measure_hex_oscillation(r_hard_5)

    overshoot_s1 = float(max(r_soft_1) - cfg1.r_eq)
    overshoot_h1 = float(max(r_hard_1) - cfg1.r_eq)
    overshoot_s5 = float(max(r_soft_5) - cfg5.r_eq)
    overshoot_h5 = float(max(r_hard_5) - cfg5.r_eq)

    assert flips_s1 >= 3 and overshoot_s1 > 0.010, f"Expected M_mech=1 oscillation/overshoot in Soft, got {r_soft_1}"
    assert flips_h1 >= 3 and overshoot_h1 > 0.010, f"Expected M_mech=1 oscillation/overshoot in Hard, got {r_hard_1}"
    assert flips_s5 == 0 and overshoot_s5 < 2e-3 and tail_s5 < 1e-4, f"Expected M_mech=5 smooth convergence in Soft, got {r_soft_5}"
    assert flips_h5 == 0 and overshoot_h5 < 2e-3 and tail_h5 < 1e-4, f"Expected M_mech=5 smooth convergence in Hard, got {r_hard_5}"


def test_soft_vs_hard_equivalence_at_m_mech_5():
    torch.manual_seed(42)
    cfg = SimConfig(M_mech=5)
    model = M3TANCell(cfg, latent_integrator="exp_euler")
    model.eval()

    n_act, n_slots = 48, 64
    rng = np.random.default_rng(42)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n_act)
    radii = 0.30 * np.sqrt(rng.uniform(0.05, 1.0, size=n_act))
    x0 = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1).astype(np.float32)
    w0 = rng.uniform(0.35, 0.55, size=n_act).astype(np.float32)
    d0 = rng.uniform(0.0, 0.10, size=n_act).astype(np.float32)
    z0 = rng.normal(0.0, 0.1, size=(n_act, 4)).astype(np.float32)
    H0 = np.zeros((n_act, cfg.W, 4), dtype=np.float32)
    H0[:, :, 0] = 0.85
    H0[:, :, 2] = 0.40
    c0 = np.ones((cfg.G, cfg.G), dtype=np.float32)
    p0 = np.full((cfg.G, cfg.G), 0.20, dtype=np.float32)

    x_s = torch.zeros((n_slots, 2), dtype=torch.float32)
    w_s = torch.zeros(n_slots, dtype=torch.float32)
    d_s = torch.zeros(n_slots, dtype=torch.float32)
    z_s = torch.zeros((n_slots, 4), dtype=torch.float32)
    H_s = torch.zeros((n_slots, cfg.W, 4), dtype=torch.float32)
    x_s[:n_act] = torch.from_numpy(x0)
    w_s[:n_act] = torch.from_numpy(w0)
    d_s[:n_act] = torch.from_numpy(d0)
    z_s[:n_act] = torch.from_numpy(z0)
    H_s[:n_act] = torch.from_numpy(H0)

    soft_sim = SoftTissueSimulator(cfg)
    soft_state = SoftState(
        x=x_s, z=z_s, H=H_s, w=w_s, d=d_s,
        c_grid=torch.from_numpy(c0.copy()), p_grid=torch.from_numpy(p0.copy()),
    )

    weights = extract_m3_numpy_weights(model)
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=n_slots)
    hard_sim.set_state(x0, z0, H0, w0, d0, c_grid=c0, p_grid=p0)

    with torch.no_grad():
        for _ in range(3):
            soft_state, _ = soft_sim.step(soft_state, model, c_ext=1.0, p_ext=0.20, dt=cfg.dt)
            hard_sim.step(c_ext=1.0, p_ext=0.20, dt=cfg.dt)

    np.testing.assert_allclose(soft_state.x[:n_act].numpy(), hard_sim.x[:n_act], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(soft_state.w[:n_act].numpy(), hard_sim.w[:n_act], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(soft_state.z[:n_act].numpy(), hard_sim.z[:n_act], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(soft_state.c_grid.numpy(), hard_sim.c_grid, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(soft_state.p_grid.numpy(), hard_sim.p_grid, atol=1e-4, rtol=1e-4)


# ==============================================================================
# 7. Tri-Modal O(N) Trust Diagnostics
# ==============================================================================


def test_conservation_residual_m3_vs_m1_and_guards():
    cfg = SimConfig()
    m3 = M3TANCell(cfg, latent_integrator="exp_euler")
    m3.eval()
    pde = ReactionDiffusionPDE2D(cfg)

    B = 32
    u = torch.full((B, 4), 0.6, dtype=torch.float32)
    z = torch.zeros((B, 4), dtype=torch.float32)
    H = torch.full((B, cfg.W, 4), 0.6, dtype=torch.float32)
    with torch.no_grad():
        _, _, out3 = m3.forward_step(u, z, H, dt=cfg.dt)

    x = torch.zeros((B, 2), dtype=torch.float32)
    w = torch.ones(B, dtype=torch.float32)
    c0 = torch.ones((cfg.G, cfg.G), dtype=torch.float32)
    p0 = torch.zeros((cfg.G, cfg.G), dtype=torch.float32)
    c_next, p_next = pde.step(c0, p0, x, w, out3["V_max"], c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    # Zero violation on M3 + Patankar-IMEX even when p_max_bound == 0.0
    res_m3 = compute_conservation_residual(
        out3["V_max"], out3["r_prol"], out3["r_death"], c_next, p_next,
        c_max_bound=1.0, p_max_bound=0.0,
    )
    assert res_m3["R_cons"] == 0.0
    assert res_m3["drug_excess"] == 0.0
    assert res_m3["nonfinite_violation"] == 0.0

    # Zero-bound small excess stays finite and well-scaled
    p_excess = torch.full((4, 4), 0.05, dtype=torch.float32)
    res_p0 = compute_conservation_residual(
        out3["V_max"], out3["r_prol"], out3["r_death"], c_next, p_excess,
        c_max_bound=1.0, p_max_bound=0.0,
    )
    assert 0.0 < res_p0["drug_excess"] < 0.10

    # M1 negative V_max causes nutrient excess c > c_ext and R_cons > 0
    m1 = M1OverparamMLP(cfg)
    with torch.no_grad():
        last_lin = [m for m in m1.modules() if isinstance(m, torch.nn.Linear)][-1]
        last_lin.bias[4].fill_(-3.0)
        _, _, out1 = m1.forward_step(u, z, H, dt=cfg.dt)
    c_m1, p_m1 = pde.step(c0, p0, x, w, out1["V_max"], c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    res_m1 = compute_conservation_residual(
        out1["V_max"], out1["r_prol"], out1["r_death"], c_m1, p_m1,
        c_max_bound=1.0, p_max_bound=0.0,
    )
    assert res_m1["neg_vmax_frac"] > 0.0
    assert res_m1["nutrient_excess"] > 0.0
    assert res_m1["R_cons"] > 0.0

    # Explicit NaN / Inf guard
    vmax_nan = out3["V_max"].clone()
    vmax_nan[0] = float("nan")
    c_inf = c_next.clone()
    c_inf[0, 0] = float("inf")
    res_nf = compute_conservation_residual(
        vmax_nan, out3["r_prol"], out3["r_death"], c_inf, p_next,
        c_max_bound=1.0, p_max_bound=0.0,
    )
    assert res_nf["nonfinite_violation"] > 0.0
    assert res_nf["R_cons"] > 0.0

    # Empty N=0 inputs stay safe
    empty = np.zeros((0,), dtype=np.float64)
    res_empty = compute_conservation_residual(
        empty, empty, empty, np.ones((4, 4)), np.zeros((4, 4)),
        c_max_bound=1.0, p_max_bound=0.0,
    )
    assert res_empty["R_cons"] == 0.0


def test_ood_collision_jacobian_ensemble_and_edge_guards():
    cfg = SimConfig()
    m3 = M3TANCell(cfg, latent_integrator="exp_euler", lambda_max=0.5)
    m3.eval()
    w3 = extract_m3_numpy_weights(m3)

    bz_pt = compute_latent_bound_Bz(m3)
    bz_np = compute_latent_bound_Bz(w3)
    assert bz_pt is not None and bz_np is not None and math.isclose(bz_pt, bz_np, rel_tol=1e-6)
    assert compute_latent_bound_Bz(M0MarkovMLP(cfg)) is None
    assert compute_latent_bound_Bz(M1OverparamMLP(cfg)) is None

    # N_ref == 1 safety & N == 0 query safety
    ref1 = fit_sensory_manifold(np.array([[0.5, 0.1, 0.2, 0.0]]))
    assert isinstance(ref1, SensoryManifoldReference)
    assert compute_sensory_mahalanobis(np.zeros((0, 4)), ref1) == 0.0
    with pytest.raises(ValueError):
        fit_sensory_manifold(np.zeros((0, 4)))

    rng = np.random.default_rng(7)
    u_id = rng.normal(loc=0.5, scale=0.05, size=(120, 4))
    ref_id = fit_sensory_manifold(u_id)
    z_id = np.zeros((120, 4), dtype=np.float32)
    H_id = np.repeat(u_id[:, None, :], cfg.W, axis=1).astype(np.float32)

    # Collision Jacobian parity between PyTorch and NumPy weights, plus N=0 and W<=1 guards
    k_pt = compute_collision_jacobian(m3, u_id, z_id, H_id, dt=cfg.dt)
    k_np = compute_collision_jacobian(w3, u_id, z_id, H_id, dt=cfg.dt)
    assert math.isclose(k_pt, k_np, rel_tol=1e-4, abs_tol=1e-5)
    assert all(p.grad is None for p in m3.parameters())
    assert compute_collision_jacobian(m3, np.zeros((0, 4)), np.zeros((0, 4)), np.zeros((0, 5, 4)), dt=0.25) == 0.0
    assert compute_collision_jacobian(m3, u_id[:4], z_id[:4], H_id[:4, :1, :], dt=0.25) == 0.0

    # OOD diagnostics increase sharply on shifted inputs + latent excursion
    ood_id = compute_ood_diagnostics(u_id, z_id, H_id, m3, ref_id, dt=cfg.dt)
    u_ood = u_id + 4.0
    z_ood = np.full_like(z_id, 5.0 * bz_pt)
    ood_shift = compute_ood_diagnostics(u_ood, z_ood, H_id, m3, ref_id, dt=cfg.dt)
    assert ood_shift["d_u"] > ood_id["d_u"] + 10.0
    assert ood_shift["eta_z"] > 1.0
    assert ood_shift["D_OOD"] > ood_id["D_OOD"] + 10.0

    # Ensemble disagreement edge cases
    ens_single = compute_ensemble_disagreement([100.0])
    assert ens_single["sigma_ens"] == 0.0 and ens_single["macro_spread"] == 0.0
    ens_n0 = compute_ensemble_disagreement(
        [100.0, 140.0],
        r_prol_per_seed=np.zeros((2, 0)),
        r_death_per_seed=np.zeros((2, 0)),
    )
    assert ens_n0["pheno_spread"] == 0.0 and ens_n0["macro_spread"] > 0.0
    ens_full = compute_ensemble_disagreement(
        [100.0, 140.0, 120.0],
        r_prol_per_seed=np.array([[0.1, 0.2], [0.4, 0.5], [0.2, 0.3]]),
        r_death_per_seed=np.array([[0.05, 0.05], [0.25, 0.35], [0.10, 0.15]]),
    )
    assert ens_full["sigma_ens"] > ens_full["macro_spread"] > 0.0


def test_tri_modal_trust_monitor_end_to_end():
    cfg = SimConfig()
    m3 = M3TANCell(cfg, latent_integrator="exp_euler")
    m3.eval()
    monitor = TriModalTrustMonitor(tau_cons=1e-6, tau_ood=3.0, tau_ens=0.25)

    rng = np.random.default_rng(123)
    u_ref = rng.normal(loc=0.5, scale=0.05, size=(64, 4)).astype(np.float32)
    z_ref = np.zeros((64, 4), dtype=np.float32)
    H_ref = np.repeat(u_ref[:, None, :], cfg.W, axis=1)

    # Passing u before fit_reference raises ValueError
    with pytest.raises(ValueError):
        monitor.evaluate_step(
            V_max=np.full(4, 0.001), r_prol=np.full(4, 0.1), r_death=np.full(4, 0.05),
            c_grid=np.ones((8, 8)), p_grid=np.zeros((8, 8)), c_max_bound=1.0, u=u_ref[:4],
        )

    monitor.fit_reference(u_ref, model_or_weights=m3, z=z_ref, H=H_ref, dt=cfg.dt)

    with torch.no_grad():
        _, _, out = m3.forward_step(torch.from_numpy(u_ref), torch.from_numpy(z_ref), torch.from_numpy(H_ref), dt=cfg.dt)

    rep_ok = monitor.evaluate_step(
        V_max=out["V_max"], r_prol=out["r_prol"], r_death=out["r_death"],
        c_grid=np.full((8, 8), 0.9), p_grid=np.zeros((8, 8)),
        c_max_bound=1.0, p_max_bound=0.0,
        u=u_ref, z=z_ref, H=H_ref, model_or_weights=m3, dt=cfg.dt,
        M_alive_per_seed=[100.0, 102.0, 99.0],
    )
    assert isinstance(rep_ok, TrustReport)
    assert rep_ok.trusted is True
    assert rep_ok.R_cons == 0.0
    assert rep_ok.D_OOD <= 3.0
    assert rep_ok.sigma_ens <= 0.25
    assert "R_cons" in rep_ok.details and "D_OOD" in rep_ok.details and "sigma_ens" in rep_ok.details

    # Trigger untrusted via extreme OOD shift
    rep_ood = monitor.evaluate_step(
        V_max=out["V_max"], r_prol=out["r_prol"], r_death=out["r_death"],
        c_grid=np.full((8, 8), 0.9), p_grid=np.zeros((8, 8)),
        c_max_bound=1.0, p_max_bound=0.0,
        u=u_ref + 5.0, z=z_ref, H=H_ref, model_or_weights=m3, dt=cfg.dt,
        M_alive_per_seed=[100.0, 101.0],
    )
    assert rep_ood.trusted is False
    assert rep_ood.D_OOD > 3.0
