"""Black-box acceptance & regression tests for CIC operators, Patankar-IMEX PDE,
overdamped mechanics, and autograd-safe SoftTissueSimulator rollouts.
"""

from __future__ import annotations

import math
import torch
import pytest

from tan_tissue.config import SimConfig
from tan_tissue.pde import (
    ReactionDiffusionPDE2D,
    cic_gather,
    cic_gradient,
    cic_splat,
)
from tan_tissue.mechanics import compute_soft_forces
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.models import M3TANCell, M1OverparamMLP


def _make_cfg(**overrides) -> SimConfig:
    return SimConfig(**overrides)


def test_cic_constant_field_preservation():
    cfg = _make_cfg()
    G, L = cfg.G, cfg.L
    field = torch.full((G, G), 0.73, dtype=torch.float32)
    x = torch.tensor(
        [
            [-0.85, -0.42],
            [0.0, 0.0],
            [0.37, -0.61],
            [0.91, 0.88],
        ],
        dtype=torch.float32,
    )
    gathered = cic_gather(field, x, L)
    assert gathered.shape == (4,)
    assert torch.allclose(gathered, torch.full((4,), 0.73), atol=1e-6)


def test_cic_linear_field_and_gradient_exactness():
    cfg = _make_cfg()
    G, L = cfg.G, cfg.L
    coords = torch.linspace(-L, L, G, dtype=torch.float32)
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    a, b, c0 = 0.45, -0.32, 0.50
    field = a * gx + b * gy + c0

    # Interior particle positions away from domain boundary stencil edges
    rng = torch.Generator().manual_seed(42)
    x = (torch.rand((32, 2), generator=rng) * 2.0 - 1.0) * (0.8 * L)

    gathered = cic_gather(field, x, L)
    expected_val = a * x[:, 0] + b * x[:, 1] + c0
    assert torch.allclose(gathered, expected_val, atol=1e-5)

    grad = cic_gradient(field, x, L)
    assert grad.shape == (32, 2)
    expected_grad = torch.tensor([[a, b]], dtype=torch.float32).expand(32, 2)
    assert torch.allclose(grad, expected_grad, atol=1e-4)


def test_cic_splat_mass_conservation():
    cfg = _make_cfg()
    G, L = cfg.G, cfg.L
    dx = 2.0 * L / (G - 1)

    rng = torch.Generator().manual_seed(7)
    x = (torch.rand((120, 2), generator=rng) * 2.0 - 1.0) * (0.95 * L)
    weights = torch.rand((120,), generator=rng) * 2.5

    rho = cic_splat(x, weights, G=G, L=L)
    assert rho.shape == (G, G)
    assert torch.all(rho >= 0.0)
    total_splatted_mass = rho.sum() * (dx ** 2)
    assert torch.isclose(total_splatted_mass, weights.sum(), rtol=1e-5, atol=1e-5)


def test_pde_positivity_and_bounds_nonnegative_vmax():
    cfg = _make_cfg()
    pde = ReactionDiffusionPDE2D(cfg)
    G, L = cfg.G, cfg.L
    c_ext = 1.0
    p_ext = 0.8

    c = torch.full((G, G), c_ext, dtype=torch.float32)
    p = torch.full((G, G), p_ext, dtype=torch.float32)

    # Dense cluster with very high non-negative V_max to stress Patankar-IMEX
    rng = torch.Generator().manual_seed(11)
    x = (torch.rand((400, 2), generator=rng) * 2.0 - 1.0) * 0.4
    w = torch.ones(400, dtype=torch.float32)
    v_max = torch.full((400,), 0.05, dtype=torch.float32)  # >> V_max_cap

    for _ in range(10):
        c, p = pde.step(c, p, x, w, v_max, c_ext=c_ext, p_ext=p_ext, dt=cfg.dt)
        assert torch.isfinite(c).all()
        assert torch.isfinite(p).all()
        assert torch.all(c >= 0.0) and torch.all(c <= c_ext + 1e-6)
        assert torch.all(p >= 0.0) and torch.all(p <= p_ext + 1e-6)


def test_pde_bath_sealing_vs_cavity_replenishment():
    cfg = _make_cfg()
    pde = ReactionDiffusionPDE2D(cfg)
    G, L = cfg.G, cfg.L
    c_ext = 1.0

    # Annular / punctured tissue disk: dense cells everywhere in r < 0.45 EXCEPT
    # a 120-degree wedge cavity in theta in [-pi/3, pi/3]
    coords = torch.linspace(-L, L, G, dtype=torch.float32)
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    r = torch.linalg.norm(pts, dim=-1)
    theta = torch.atan2(pts[:, 1], pts[:, 0])
    in_disk = (r < 0.45) & (r > 0.02)
    in_wedge = (theta >= -math.pi / 3.0) & (theta <= math.pi / 3.0)
    x = pts[in_disk & (~in_wedge)]
    w = torch.ones(x.shape[0], dtype=torch.float32)
    v_max = torch.full((x.shape[0],), 0.0025, dtype=torch.float32)

    c = torch.full((G, G), c_ext, dtype=torch.float32)
    p = torch.zeros((G, G), dtype=torch.float32)
    for _ in range(15):
        c, p = pde.step(c, p, x, w, v_max, c_ext=c_ext, p_ext=0.0, dt=cfg.dt)

    # Probe inside dense sealed tissue (theta = pi, r = 0.25) vs excised cavity (theta = 0, r = 0.25)
    probe_tissue = torch.tensor([[-0.25, 0.0]], dtype=torch.float32)
    probe_cavity = torch.tensor([[0.25, 0.0]], dtype=torch.float32)
    c_tissue = cic_gather(c, probe_tissue, L).item()
    c_cavity = cic_gather(c, probe_cavity, L).item()

    assert c_tissue < 0.70 * c_ext, f"Expected bath sealing hypoxic drop, got {c_tissue}"
    assert c_cavity > 0.90 * c_ext, f"Expected bath replenishment in cavity, got {c_cavity}"
    assert c_cavity > c_tissue + 0.20


def test_pde_explicit_source_negative_vmax_finite_creation():
    cfg = _make_cfg()
    pde = ReactionDiffusionPDE2D(cfg)
    G = cfg.G
    c_ext = 1.0
    c = torch.full((G, G), c_ext, dtype=torch.float32)
    p = torch.zeros((G, G), dtype=torch.float32)

    x = torch.zeros((25, 2), dtype=torch.float32)
    w = torch.ones(25, dtype=torch.float32)
    v_max = torch.full((25,), -0.05, dtype=torch.float32)

    for _ in range(5):
        c, p = pde.step(c, p, x, w, v_max, c_ext=c_ext, p_ext=0.0, dt=cfg.dt)

    assert torch.isfinite(c).all()
    assert c.max().item() > c_ext + 1e-3, "Negative V_max should produce finite nutrient creation c > c_ext"


def test_mechanics_repulsion_adhesion_self_force_and_vacant_slots():
    cfg = _make_cfg()
    r_eq = cfg.r_eq
    r_cut = cfg.r_cut

    # 1. Zero self-force for single active particle
    x_single = torch.tensor([[0.1, -0.2]], dtype=torch.float32)
    m_single = torch.tensor([1.0], dtype=torch.float32)
    f_single, rho_single = compute_soft_forces(x_single, m_single, r_eq, r_cut, cfg.k_rep, cfg.k_adh)
    assert torch.allclose(f_single, torch.zeros_like(f_single), atol=1e-7)
    assert torch.allclose(rho_single, torch.zeros_like(rho_single), atol=1e-7)

    # 2. Repulsion at r < r_eq pushes particles apart
    d_rep = 0.5 * r_eq
    x_rep = torch.tensor([[-0.5 * d_rep, 0.0], [0.5 * d_rep, 0.0]], dtype=torch.float32)
    m_two = torch.tensor([1.0, 1.0], dtype=torch.float32)
    f_rep, rho_rep = compute_soft_forces(x_rep, m_two, r_eq, r_cut, cfg.k_rep, cfg.k_adh)
    assert f_rep[0, 0].item() < 0.0 and f_rep[1, 0].item() > 0.0
    assert torch.allclose(f_rep[0], -f_rep[1], atol=1e-6)
    assert torch.all(rho_rep > 0.0)

    # 3. Adhesion at r_eq < r < r_cut pulls particles together
    d_adh = 0.5 * (r_eq + r_cut)
    x_adh = torch.tensor([[-0.5 * d_adh, 0.0], [0.5 * d_adh, 0.0]], dtype=torch.float32)
    f_adh, rho_adh = compute_soft_forces(x_adh, m_two, r_eq, r_cut, cfg.k_rep, cfg.k_adh)
    assert f_adh[0, 0].item() > 0.0 and f_adh[1, 0].item() < 0.0
    assert torch.allclose(f_adh[0], -f_adh[1], atol=1e-6)
    assert torch.all(rho_adh > 0.0)

    # 4. Vacant slots (m_j == 0) exert zero force and zero crowding cue
    x_with_vacant = torch.tensor(
        [[-0.5 * d_rep, 0.0], [0.5 * d_rep, 0.0], [-0.5 * d_rep + 0.005, 0.0]],
        dtype=torch.float32,
    )
    m_with_vacant = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
    f_vac, rho_vac = compute_soft_forces(x_with_vacant, m_with_vacant, r_eq, r_cut, cfg.k_rep, cfg.k_adh)
    assert torch.allclose(f_vac[:2], f_rep, atol=1e-6)
    assert torch.allclose(rho_vac[:2], rho_rep, atol=1e-6)
    assert torch.allclose(f_vac[2], torch.zeros(2), atol=1e-7)


def test_soft_simulator_3step_backward_across_mitosis():
    cfg = _make_cfg()
    sim = SoftTissueSimulator(cfg)
    model = M3TANCell()

    # Initialize 16 active cells near w_div = 0.85 so mitosis triggers within 3 steps
    N = 64
    n_act = 16
    angles = torch.linspace(0, 2 * math.pi, n_act + 1)[:-1]
    x = torch.zeros((N, 2), dtype=torch.float32)
    x[:n_act, 0] = 0.12 * torch.cos(angles)
    x[:n_act, 1] = 0.12 * torch.sin(angles)

    w = torch.zeros(N, dtype=torch.float32)
    w[:n_act] = 0.88  # triggers mitosis within 3 steps
    d = torch.zeros(N, dtype=torch.float32)
    z = torch.zeros((N, 4), dtype=torch.float32)
    H = torch.zeros((N, 5, 4), dtype=torch.float32)
    H[:n_act, :, 0] = 1.0

    c_grid = torch.ones((cfg.G, cfg.G), dtype=torch.float32)
    p_grid = torch.zeros((cfg.G, cfg.G), dtype=torch.float32)

    state = SoftState(x=x, z=z, H=H, w=w, d=d, c_grid=c_grid, p_grid=p_grid, t=0.0)

    for _ in range(3):
        state, stats = sim.step(state, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    # Confirm mitosis occurred (more than 16 active slots now)
    assert (state.w > 0.1).sum().item() > n_act

    loss = state.w.sum() + state.x.pow(2).sum() + state.c_grid.mean() + state.z.pow(2).sum()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0.0 for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
