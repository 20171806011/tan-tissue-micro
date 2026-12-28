"""Gate-2 Empirical Challenger regression probes against `tan_tissue`.

Lightweight (single-process, N <= 500 except single-shot N=1025 stateless tile parity)
boundary, conservation, numerical-differential, symmetry, determinism, and kernel-contract tests.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
import torch

from tan_tissue.config import SimConfig
from tan_tissue.gpu_kernels import (
    TRITON_AVAILABLE,
    cell_list_bin_particles,
    cell_mechanics_3x3_stencil,
    pde_imex_rb_gs_2d,
    pde_imex_rb_gs_2d_torch,
    tan_cell_fused_step,
    torch_tile_tan_step,
)
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    _build_cell_list_seq,
    _compute_forces_and_rho_loc_seq,
    extract_m3_numpy_weights,
    hard_tan_step,
)
from tan_tissue.mechanics import compute_soft_forces
from tan_tissue.models import (
    M0MarkovMLP,
    M1OverparamMLP,
    M2NoMetricTAN,
    M3TANCell,
)
from tan_tissue.observables import compute_macro_observables
from tan_tissue.pde import (
    ReactionDiffusionPDE2D,
    cic_gather,
    cic_gradient,
    cic_splat,
)
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator


# ==============================================================================
# 1. Boundary, Empty / Single-Cell / Slot-Overflow & Domain-Edge Probes
# ==============================================================================


@pytest.mark.parametrize("n_slots", [0, 1, 8])
def test_soft_simulator_empty_system_n_active_zero(n_slots: int):
    cfg = SimConfig()
    sim = SoftTissueSimulator(cfg)
    model = M3TANCell(cfg)
    model.eval()

    state = sim.init_state(n_active=0, n_slots=n_slots, radius=0.3, c_ext=1.0, p_ext=0.2)
    with torch.no_grad():
        next_state, aux = sim.step(state, model, c_ext=1.0, p_ext=0.2, dt=cfg.dt)

    assert aux["n_active"] == 0
    assert aux["n_divisions"] == 0
    assert aux["slot_overflow_count"] == 0
    assert torch.isfinite(next_state.c_grid).all()
    assert torch.isfinite(next_state.p_grid).all()
    assert torch.all((next_state.c_grid >= 0.0) & (next_state.c_grid <= 1.0 + 1e-6))
    assert torch.all((next_state.p_grid >= 0.0) & (next_state.p_grid <= 0.2 + 1e-6))


def test_hard_simulator_empty_system_n_active_zero():
    cfg = SimConfig()
    model = M3TANCell(cfg)
    model.eval()
    weights = extract_m3_numpy_weights(model)
    sim = HardDiscreteSimulator(cfg, weights, max_cells=8)
    sim.init_disk(n_cells=0, radius=0.3, c_ext=1.0, p_ext=0.2)

    stats = sim.step(c_ext=1.0, p_ext=0.2, dt=cfg.dt)
    assert stats["n_active"] == 0
    assert stats["n_divisions"] == 0
    assert stats["slot_overflow_count"] == 0
    assert np.all(np.isfinite(sim.c_grid))
    assert np.all(np.isfinite(sim.p_grid))
    assert np.all((sim.c_grid >= 0.0) & (sim.c_grid <= 1.0 + 1e-6))
    assert np.all((sim.p_grid >= 0.0) & (sim.p_grid <= 0.2 + 1e-6))


def test_single_cell_soft_and_hard_with_and_without_headroom():
    torch.manual_seed(0)
    cfg = SimConfig()
    model = M3TANCell(cfg)
    with torch.no_grad():
        model.readout_mlp[-1].bias.copy_(torch.tensor([0.5, 1.5, -2.5, 0.0]))
    model.eval()
    weights = extract_m3_numpy_weights(model)

    # Soft: n_active=1 with headroom (n_slots=4) -> divides cleanly into slot 1
    soft_sim = SoftTissueSimulator(cfg)
    st_headroom = soft_sim.init_state(n_active=1, n_slots=4, radius=0.2, w_init=0.90)
    st_next, aux = soft_sim.step(st_headroom, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    assert aux["n_active"] == 1
    assert aux["n_divisions"] == 1
    assert aux["slot_overflow_count"] == 0
    assert int((st_next.w >= 1e-3).sum().item()) == 2
    assert torch.isfinite(st_next.x).all() and torch.isfinite(st_next.z).all()

    # Hard: n_active=1 with headroom (max_cells=4) -> divides cleanly
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=4)
    hard_sim.init_disk(n_cells=1, radius=0.2, w0=0.90)
    h_stats = hard_sim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    assert h_stats["n_active"] == 2
    assert h_stats["n_divisions"] == 1
    assert h_stats["slot_overflow_count"] == 0
    assert np.all(np.isfinite(hard_sim.x[:2])) and np.all(np.isfinite(hard_sim.z[:2]))

    # Observables single-cell & empty checks (Torch and NumPy)
    obs_s = compute_macro_observables(
        st_next.x[:2].detach(), st_next.w[:2].detach(), st_next.d[:2].detach(),
        aux["r_prol"][:2].detach(), aux["r_death"][:2].detach(), L=cfg.L,
    )
    obs_h = compute_macro_observables(
        hard_sim.x[:2], hard_sim.w[:2], hard_sim.d[:2],
        h_stats["r_prol"][:2], h_stats["r_death"][:2], L=cfg.L,
    )
    assert math.isfinite(float(obs_s["R_eff"])) and float(obs_s["R_eff"]) > 0.0
    assert math.isfinite(float(obs_h["R_eff"])) and float(obs_h["R_eff"]) > 0.0


@pytest.mark.parametrize("n_active,max_cells", [(1, 1), (16, 16), (10, 13)])
def test_slot_exhaustion_during_mitosis_soft_and_hard(n_active: int, max_cells: int):
    torch.manual_seed(0)
    cfg = SimConfig()
    model = M3TANCell(cfg)
    with torch.no_grad():
        model.readout_mlp[-1].bias.copy_(torch.tensor([0.5, 1.5, -2.5, 0.0]))
    model.eval()
    weights = extract_m3_numpy_weights(model)

    expected_vacant = max_cells - n_active
    expected_overflow = n_active - expected_vacant

    # SoftTissueSimulator
    soft_sim = SoftTissueSimulator(cfg)
    st = soft_sim.init_state(n_active=n_active, n_slots=max_cells, radius=0.25, w_init=0.90, seed=5)
    st_next, aux = soft_sim.step(st, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    assert aux["n_divisions"] == expected_vacant
    assert aux["slot_overflow_count"] == expected_overflow
    assert int((st_next.w >= 1e-3).sum().item()) == max_cells
    assert torch.all((st_next.w >= 0.0) & (st_next.w <= 1.0))
    assert torch.isfinite(st_next.x).all()

    # Autograd remains intact even under slot exhaustion
    loss = st_next.w.sum() + st_next.x.pow(2).sum()
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # HardDiscreteSimulator (explicit max_cells -> fixed capacity)
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=max_cells)
    hard_sim.init_disk(n_cells=n_active, radius=0.25, w0=0.90, seed=5)
    h_stats = hard_sim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    assert h_stats["n_divisions"] == expected_vacant
    assert h_stats["slot_overflow_count"] == expected_overflow
    assert h_stats["n_active"] == max_cells
    assert np.all((hard_sim.w[:max_cells] >= 0.0) & (hard_sim.w[:max_cells] <= 1.0))
    assert np.all(np.isfinite(hard_sim.x[:max_cells]))


def test_domain_boundary_and_cell_list_bin_edge_parity():
    cfg = SimConfig()
    L, G = cfg.L, cfg.G
    dx = cfg.dx
    h_bin = cfg.r_cut

    # Place particles directly on +-L corners, edge midpoints, and internal bin boundaries
    pts = [
        [-L, -L],
        [-L + 1e-7, -L + 1e-7],
        [-L + h_bin, -L + h_bin],
        [-L + h_bin - 1e-7, -L + h_bin + 1e-7],
        [L, L],
        [L - 0.02, L - 0.02],
        [L, -L],
        [-L, L],
        [0.0, L],
        [0.0, L - 0.03],
    ]
    x_t = torch.tensor(pts, dtype=torch.float32)
    vals = torch.linspace(0.5, 1.5, len(pts), dtype=torch.float32)

    # 1. CIC splat mass conservation right on +-L corners
    rho = cic_splat(x_t, vals, G=G, L=L)
    assert torch.isfinite(rho).all() and torch.all(rho >= 0.0)
    assert torch.isclose(rho.sum() * (dx * dx), vals.sum(), rtol=1e-5, atol=1e-5)

    # 2. CIC gather & gradient exactness on linear field right on +-L corners
    coords = torch.linspace(-L, L, G, dtype=torch.float32)
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    a, b, c0 = 0.42, -0.31, 0.55
    lin_field = a * gx + b * gy + c0

    gathered = cic_gather(lin_field, x_t, L)
    expected_g = a * x_t[:, 0] + b * x_t[:, 1] + c0
    assert torch.allclose(gathered, expected_g, atol=1e-5)

    grad = cic_gradient(lin_field, x_t, L)
    expected_grad = torch.tensor([[a, b]], dtype=torch.float32).expand(len(pts), 2)
    assert torch.allclose(grad, expected_grad, atol=1e-4)

    # 3. O(N) Cell-List bin-edge mechanics vs O(N^2) compute_soft_forces
    x_np = np.array(pts, dtype=np.float64)
    m_np = np.ones(len(pts), dtype=np.float64)
    f_soft, rho_soft = compute_soft_forces(
        torch.from_numpy(x_np), torch.from_numpy(m_np),
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
    )

    n_pts = len(pts)
    nbx = max(1, int(math.ceil((2.0 * L) / h_bin)))
    cb = np.zeros(n_pts, dtype=np.int32)
    bc = np.zeros(nbx * nbx, dtype=np.int32)
    bo = np.zeros(nbx * nbx + 1, dtype=np.int32)
    bcur = np.zeros(nbx * nbx, dtype=np.int32)
    si = np.zeros(n_pts, dtype=np.int32)
    f_hard = np.zeros((n_pts, 2), dtype=np.float64)
    rho_hard = np.zeros(n_pts, dtype=np.float64)

    _build_cell_list_seq(x_np, n_pts, L, 1.0 / h_bin, nbx, cb, bc, bo, bcur, si)
    _compute_forces_and_rho_loc_seq(
        x_np, m_np, n_pts, L, 1.0 / h_bin, nbx, cb, bo, si,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, f_hard, rho_hard,
    )
    np.testing.assert_allclose(f_soft.numpy(), f_hard, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rho_soft.numpy(), rho_hard, atol=1e-12, rtol=1e-12)


# ==============================================================================
# 2. Differential PDE, Mitosis Mass Conservation & Dissipative Decay Probes
# ==============================================================================


def test_mitosis_mass_conservation_soft_and_hard():
    torch.manual_seed(0)
    cfg = SimConfig()
    model = M3TANCell(cfg)
    with torch.no_grad():
        model.readout_mlp[-1].bias.copy_(torch.tensor([0.5, 1.5, -2.5, 0.0]))
    model.eval()
    weights = extract_m3_numpy_weights(model)

    # SoftTissueSimulator mass conservation across mitosis
    soft_sim = SoftTissueSimulator(cfg)
    st = soft_sim.init_state(n_active=40, n_slots=120, radius=0.30, w_init=0.84, seed=42)
    saw_div_soft = False
    with torch.no_grad():
        for _ in range(4):
            w_prev = st.w.clone()
            m_mask = (w_prev + st.d).clamp(0.0, 1.0) >= 1e-3
            st_next, aux = soft_sim.step(st, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)
            if aux["n_divisions"] > 0:
                saw_div_soft = True
            w_pre_expected = torch.clamp(
                w_prev[m_mask] + cfg.dt * (aux["r_prol"][m_mask] - aux["r_death"][m_mask]) * w_prev[m_mask],
                0.0, 1.0,
            )
            assert torch.isclose(w_pre_expected.sum(), st_next.w.sum(), atol=1e-5, rtol=1e-5)
            st = st_next
    assert saw_div_soft, "Expected mitosis to trigger in soft rollout"

    # HardDiscreteSimulator exact w_parent_pre == w_parent_post + w_daughter_post & d_daughter == 0
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=120)
    hard_sim.init_disk(n_cells=40, radius=0.30, seed=42, w0=0.84)
    saw_div_hard = False
    for _ in range(4):
        n_prev = hard_sim.n_active
        w_prev = hard_sim.w[:n_prev].copy()
        stats = hard_sim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
        w_pre_h = np.clip(
            w_prev + cfg.dt * (stats["r_prol"][:n_prev] - stats["r_death"][:n_prev]) * w_prev,
            0.0, 1.0,
        )
        n_now = hard_sim.n_active
        if stats["n_divisions"] > 0:
            saw_div_hard = True
            assert np.all(hard_sim.d[n_prev:n_now] == 0.0)
        assert math.isclose(float(np.sum(w_pre_h)), float(np.sum(hard_sim.w[:n_now])), rel_tol=1e-12, abs_tol=1e-12)
    assert saw_div_hard, "Expected mitosis to trigger in hard rollout"


def test_m3_extreme_inputs_nonnegative_vmax_pde_bounds_and_invariant_ball_decay():
    cfg = SimConfig()
    model = M3TANCell(cfg)
    model.eval()
    pde = ReactionDiffusionPDE2D(cfg)

    with torch.no_grad():
        alpha_z = torch.nn.functional.softplus(model.alpha_z_raw)
        lam = 0.10 + torch.nn.functional.softplus(model.lambda_raw)
        ball_r = alpha_z / lam

        # Extreme u in [0, 100] and z in [-50, 50]
        B = 16
        u_grid_cases = [
            torch.zeros((B, 4), dtype=torch.float32),
            torch.full((B, 4), 100.0, dtype=torch.float32),
            torch.linspace(0.0, 100.0, B * 4, dtype=torch.float32).reshape(B, 4),
        ]
        for u_case in u_grid_cases:
            z = torch.linspace(-50.0, 50.0, B * 4, dtype=torch.float32).reshape(B, 4)
            H = u_case[:, None, :].repeat(1, cfg.W, 1)

            prev_max_norm = float(z.abs().max().item())
            for step_idx in range(80):
                z, H, out = model.forward_step(u_case, z, H, dt=cfg.dt)
                assert torch.isfinite(z).all()
                assert torch.all((out["V_max"] >= 0.0) & (out["V_max"] <= cfg.V_max_cap + 1e-7))
                assert torch.all((out["r_prol"] >= 0.0) & (out["r_prol"] <= cfg.r_prol_cap + 1e-7))
                assert torch.all((out["r_death"] >= 0.0) & (out["r_death"] <= cfg.r_death_cap + 1e-7))
                assert torch.all(out["chi"].abs() <= cfg.chi_cap + 1e-7)
                cur_max_norm = float(z.abs().max().item())
                if step_idx < 10:
                    assert cur_max_norm < prev_max_norm
                prev_max_norm = cur_max_norm

            # Must converge inside compact invariant ball |z_k| <= alpha_z_k / lam_k
            assert torch.all(z.abs() <= ball_r.unsqueeze(0) + 1e-4)

            # Feed saturated V_max into PDE and verify 0 <= c <= c_ext and 0 <= p <= p_ext
            c_ext, p_ext = 1.0, 0.6
            c = torch.full((cfg.G, cfg.G), c_ext, dtype=torch.float32)
            p = torch.full((cfg.G, cfg.G), p_ext, dtype=torch.float32)
            x = torch.zeros((B, 2), dtype=torch.float32)
            w = torch.ones((B,), dtype=torch.float32)
            for _ in range(5):
                c, p = pde.step(c, p, x, w, out["V_max"], c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)
                assert torch.isfinite(c).all() and torch.isfinite(p).all()
                assert torch.all((c >= 0.0) & (c <= c_ext + 1e-6))
                assert torch.all((p >= 0.0) & (p <= p_ext + 1e-6))


# ==============================================================================
# 3. 1/3 Wedge-Cut, Symmetry, Wrap-Around & Bath-Cavity Invariance Probes
# ==============================================================================


def test_excise_wedge_symmetry_wraparound_compaction_and_bath_rise():
    cfg = SimConfig()
    model = M3TANCell(cfg)
    model.eval()
    weights = extract_m3_numpy_weights(model)

    def make_confluent_sim(c0_val: float = 0.25) -> HardDiscreteSimulator:
        sim = HardDiscreteSimulator(cfg, weights, max_cells=500)
        sim.init_disk(n_cells=400, radius=0.45, seed=101, w0=0.75, c_ext=c0_val)
        return sim

    # Sector A: [-pi/3, +pi/3]
    sim_a = make_confluent_sim(0.25)
    rem_a = sim_a.excise_wedge(-math.pi / 3.0, math.pi / 3.0)
    # Sector B (rotated by 90 deg): [pi/6, 5*pi/6]
    sim_b = make_confluent_sim(0.25)
    rem_b = sim_b.excise_wedge(math.pi / 6.0, 5.0 * math.pi / 6.0)
    # Sector C (wrap-around across +-pi): [2*pi/3, -2*pi/3]
    sim_c = make_confluent_sim(0.25)
    rem_c = sim_c.excise_wedge(2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0)

    for sim, rem in ((sim_a, rem_a), (sim_b, rem_b), (sim_c, rem_c)):
        assert 115 <= rem <= 155, f"Expected ~1/3 of 400 excised, got {rem}"
        assert sim.n_active == 400 - rem
        # Clean compaction with zero NaNs and zero ghost tail
        assert np.all(np.isfinite(sim.x[:sim.n_active]))
        assert np.all(sim.w[sim.n_active:] == 0.0)
        assert np.all(sim.d[sim.n_active:] == 0.0)
        assert np.all(sim.x[sim.n_active:] == 0.0)
        assert np.all(sim.z[sim.n_active:] == 0.0)
        assert np.all(sim.H[sim.n_active:] == 0.0)

    # Verify wrap-around sector left zero cells in [2pi/3, pi] U [-pi, -2pi/3] relative to original CoM
    sim_ref = make_confluent_sim(0.25)
    com_ref = np.mean(sim_ref.x[:400], axis=0)
    ang_c = np.arctan2(sim_c.x[:sim_c.n_active, 1] - com_ref[1], sim_c.x[:sim_c.n_active, 0] - com_ref[0])
    assert not np.any((ang_c >= 2.0 * math.pi / 3.0) | (ang_c <= -2.0 * math.pi / 3.0))

    # Immediate c rise inside excised sector via gamma_bath vs sealed intact side
    sim_a.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    sim_b.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    def sample_c(sim_obj: HardDiscreteSimulator, px: float, py: float) -> float:
        ix = int(round((px + cfg.L) / cfg.dx))
        iy = int(round((py + cfg.L) / cfg.dx))
        return float(sim_obj.c_grid[ix, iy])

    c_cav_a = sample_c(sim_a, 0.25, 0.0)
    c_intact_a = sample_c(sim_a, -0.25, 0.0)
    c_cav_b = sample_c(sim_b, 0.0, 0.25)
    c_intact_b = sample_c(sim_b, 0.0, -0.25)

    assert c_cav_a > 0.75 and c_cav_a > c_intact_a + 0.25
    assert c_cav_b > 0.75 and c_cav_b > c_intact_b + 0.25
    assert abs(c_cav_a - c_cav_b) < 0.05  # rotational symmetry of bath replenishment

    # Full-circle excision (-pi, pi) leaves 0 active cells and steps cleanly
    rem_all = sim_a.excise_wedge(-math.pi, math.pi)
    assert rem_all > 0 and sim_a.n_active == 0
    stats_empty = sim_a.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
    assert stats_empty["n_active"] == 0 and np.all(np.isfinite(sim_a.c_grid))


# ==============================================================================
# 4. Determinism, Permutation Sensitivity, Non-Uniform Tile & Triton Contracts
# ==============================================================================


def test_hard_simulator_determinism_and_permutation_invariance():
    cfg = SimConfig()
    model = M3TANCell(cfg)
    model.eval()
    weights = extract_m3_numpy_weights(model)

    def run_seed(seed: int) -> HardDiscreteSimulator:
        sim = HardDiscreteSimulator(cfg, weights, max_cells=320)
        sim.init_disk(n_cells=120, radius=0.35, seed=seed, w0=0.80)
        for _ in range(5):
            sim.step(c_ext=1.0, p_ext=0.15, dt=cfg.dt)
        return sim

    h1 = run_seed(2026)
    h2 = run_seed(2026)
    h3 = run_seed(2027)

    assert h1.n_active == h2.n_active
    assert np.array_equal(h1.x[:h1.n_active], h2.x[:h2.n_active])
    assert np.array_equal(h1.z[:h1.n_active], h2.z[:h2.n_active])
    assert np.array_equal(h1.w[:h1.n_active], h2.w[:h2.n_active])
    assert np.array_equal(h1.c_grid, h2.c_grid)
    assert not np.array_equal(h1.x[:min(120, h1.n_active)], h3.x[:min(120, h3.n_active)])

    # Cell index permutation invariance (pre-mitosis regime)
    rng = np.random.default_rng(77)
    n_act = 80
    x0 = rng.uniform(-0.35, 0.35, size=(n_act, 2))
    z0 = rng.normal(0.0, 0.1, size=(n_act, 4))
    H0 = rng.uniform(0.0, 1.0, size=(n_act, 5, 4))
    w0 = rng.uniform(0.30, 0.55, size=(n_act,))
    d0 = rng.uniform(0.0, 0.10, size=(n_act,))
    perm = rng.permutation(n_act)
    inv_perm = np.argsort(perm)

    s_orig = HardDiscreteSimulator(cfg, weights, max_cells=120)
    s_orig.initialize_state(x0, z0, H0, w0, d0)
    s_perm = HardDiscreteSimulator(cfg, weights, max_cells=120)
    s_perm.initialize_state(x0[perm], z0[perm], H0[perm], w0[perm], d0[perm])

    for _ in range(4):
        s_orig.step(c_ext=1.0, p_ext=0.1, dt=cfg.dt)
        s_perm.step(c_ext=1.0, p_ext=0.1, dt=cfg.dt)

    np.testing.assert_allclose(s_orig.x[:n_act], s_perm.x[:n_act][inv_perm], atol=1e-12)
    np.testing.assert_allclose(s_orig.z[:n_act], s_perm.z[:n_act][inv_perm], atol=1e-12)
    np.testing.assert_allclose(s_orig.c_grid, s_perm.c_grid, atol=1e-12)


@pytest.mark.parametrize("batch_size,tile_size", [(0, 1024), (1, 1024), (7, 1024), (1025, 1024), (1025, 256)])
def test_torch_tile_tan_step_nonuniform_batches_and_hard_parity(batch_size: int, tile_size: int):
    torch.manual_seed(99)
    cfg = SimConfig()
    model = M3TANCell(cfg)
    model.eval()
    weights = extract_m3_numpy_weights(model)

    u = torch.randn((batch_size, 4), dtype=torch.float32)
    z = torch.randn((batch_size, 4), dtype=torch.float32) * 0.4
    H = torch.randn((batch_size, cfg.W, 4), dtype=torch.float32)

    with torch.no_grad():
        z_tile, H_tile, out_tile = torch_tile_tan_step(u, z, H, model, dt=cfg.dt, tile_size=tile_size)

    assert z_tile.shape == (batch_size, 4)
    assert H_tile.shape == (batch_size, cfg.W, 4)
    for k in ("V_max", "r_prol", "r_death", "chi"):
        assert out_tile[k].shape == (batch_size,)

    if batch_size > 0:
        with torch.no_grad():
            z_ref, H_ref, out_ref = model.forward_step(u, z, H, dt=cfg.dt)
        assert torch.allclose(z_tile, z_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(H_tile, H_ref, atol=1e-6, rtol=1e-6)
        for k in ("V_max", "r_prol", "r_death", "chi"):
            assert torch.allclose(out_tile[k], out_ref[k], atol=1e-5, rtol=1e-5)

        z_hard, H_hard, out_hard = hard_tan_step(u.numpy(), z.numpy(), H.numpy(), weights, dt=cfg.dt)
        np.testing.assert_allclose(z_tile.numpy(), z_hard, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(H_tile.numpy(), H_hard, atol=1e-6, rtol=1e-6)
        for k in ("V_max", "r_prol", "r_death", "chi"):
            np.testing.assert_allclose(out_tile[k].numpy(), out_hard[k], atol=1e-5, rtol=1e-5)


def test_triton_kernel_signatures_and_pde_torch_tile_parity():
    assert isinstance(TRITON_AVAILABLE, bool)
    expected_kernels = [
        ("cell_list_bin_particles", cell_list_bin_particles, ("x_ptr", "y_ptr", "cell_bin_ptr", "bin_counts_ptr", "N", "L", "inv_h_bin", "n_bins_x", "BLOCK_SIZE")),
        ("cell_mechanics_3x3_stencil", cell_mechanics_3x3_stencil, ("x_sorted_ptr", "y_sorted_ptr", "m_sorted_ptr", "sorted_idx_ptr", "bin_offsets_ptr", "fx_out_ptr", "fy_out_ptr", "rho_loc_out_ptr")),
        ("tan_cell_fused_step", tan_cell_fused_step, ("u_ptr", "z_ptr", "H_ptr", "z_next_ptr", "H_next_ptr", "vmax_ptr", "rprol_ptr", "rdeath_ptr", "chi_ptr")),
        ("pde_imex_rb_gs_2d", pde_imex_rb_gs_2d, ("field_ptr", "field_sub_ptr", "gamma_bath_ptr", "kappa_ptr", "source_neg_ptr", "G", "alpha", "dt_sub", "ext_val", "lambda_decay", "parity", "BLOCK_SIZE")),
    ]
    for name, fn, req_prefix in expected_kernels:
        raw_fn = getattr(fn, "fn", fn)
        arg_names = getattr(fn, "arg_names", None)
        params = list(arg_names) if arg_names is not None else list(inspect.signature(raw_fn).parameters.keys())
        for req in req_prefix:
            assert req in params, f"Missing parameter {req!r} in Triton kernel {name} (params={params})"
        assert "BLOCK_SIZE" in params

    # Verify pde_imex_rb_gs_2d_torch matches ReactionDiffusionPDE2D.step
    cfg = SimConfig()
    pde = ReactionDiffusionPDE2D(cfg)
    G = cfg.G
    torch.manual_seed(13)
    c0 = torch.full((G, G), 0.75, dtype=torch.float32)
    p0 = torch.full((G, G), 0.20, dtype=torch.float32)
    x = (torch.rand((40, 2), dtype=torch.float32) * 2.0 - 1.0) * 0.4
    w = torch.rand((40,), dtype=torch.float32) * 0.7 + 0.1
    d = torch.rand((40,), dtype=torch.float32) * 0.1
    vmax = torch.full((40,), 0.0025, dtype=torch.float32)

    c_ref, p_ref = pde.step(c0, p0, x, w, vmax, c_ext=1.0, p_ext=0.5, dt=cfg.dt, d=d)
    m = torch.clamp(w + d, 0.0, 1.0)
    rho_m = cic_splat(x, m, G, cfg.L)
    c_cell = torch.clamp(cic_gather(c0, x, cfg.L), min=0.0)
    p_cell = torch.clamp(cic_gather(p0, x, cfg.L), min=0.0)
    kappa_c = cic_splat(x, w * vmax / (cfg.K_m + c_cell), G, cfg.L)
    kappa_p = cic_splat(x, w * cfg.V_pmax / (cfg.K_mp + p_cell), G, cfg.L)
    c_tile, p_tile = pde_imex_rb_gs_2d_torch(c0, p0, rho_m, kappa_c, kappa_p, None, 1.0, 0.5, cfg=cfg)

    assert torch.allclose(c_ref, c_tile, atol=1e-5, rtol=1e-5)
    assert torch.allclose(p_ref, p_tile, atol=1e-5, rtol=1e-5)
