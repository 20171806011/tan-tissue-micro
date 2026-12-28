"""Black-box equivalence and surgical wedge-cut tests between
SoftTissueSimulator (PyTorch) and HardDiscreteSimulator (Numba O(N) Cell-List).
"""

from __future__ import annotations

import math
import numpy as np
import torch
import pytest

from tan_tissue.config import SimConfig
from tan_tissue.models import M3TANCell
from tan_tissue.observables import compute_macro_observables
from tan_tissue.soft_sim import SoftState, SoftTissueSimulator
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights


def _build_identical_initial_state(cfg: SimConfig, n_slots: int = 128, n_active: int = 80, seed: int = 2026):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n_active)
    radii = 0.40 * np.sqrt(rng.uniform(0.02, 1.0, size=n_active))
    x_act = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1).astype(np.float32)

    # Keep w below w_div=0.85 so no mitosis overflow or slot-indexing divergence happens during 5 steps
    w_act = rng.uniform(0.35, 0.60, size=n_active).astype(np.float32)
    d_act = rng.uniform(0.0, 0.15, size=n_active).astype(np.float32)
    z_act = rng.normal(0.0, 0.1, size=(n_active, 4)).astype(np.float32)
    H_act = np.zeros((n_active, 5, 4), dtype=np.float32)
    H_act[:, :, 0] = 0.85
    H_act[:, :, 1] = 0.10
    H_act[:, :, 2] = 0.50

    c_init = np.ones((cfg.G, cfg.G), dtype=np.float32)
    p_init = np.full((cfg.G, cfg.G), 0.15, dtype=np.float32)

    N_slots = n_slots
    x_soft = torch.zeros((N_slots, 2), dtype=torch.float32)
    w_soft = torch.zeros(N_slots, dtype=torch.float32)
    d_soft = torch.zeros(N_slots, dtype=torch.float32)
    z_soft = torch.zeros((N_slots, 4), dtype=torch.float32)
    H_soft = torch.zeros((N_slots, 5, 4), dtype=torch.float32)

    x_soft[:n_active] = torch.from_numpy(x_act)
    w_soft[:n_active] = torch.from_numpy(w_act)
    d_soft[:n_active] = torch.from_numpy(d_act)
    z_soft[:n_active] = torch.from_numpy(z_act)
    H_soft[:n_active] = torch.from_numpy(H_act)

    soft_state = SoftState(
        x=x_soft,
        z=z_soft,
        H=H_soft,
        w=w_soft,
        d=d_soft,
        c_grid=torch.from_numpy(c_init.copy()),
        p_grid=torch.from_numpy(p_init.copy()),
        t=0.0,
    )
    return soft_state, (x_act, z_act, H_act, w_act, d_act, c_init, p_init)


def _assert_equivalent(soft_state: SoftState, soft_stats: dict, hard_sim: HardDiscreteSimulator, hard_stats: dict, n_act: int, L: float, tol: float = 1e-4):
    assert hard_sim.n_active == n_act

    np.testing.assert_allclose(soft_state.c_grid.detach().cpu().numpy(), hard_sim.c_grid, atol=tol, rtol=tol)
    np.testing.assert_allclose(soft_state.p_grid.detach().cpu().numpy(), hard_sim.p_grid, atol=tol, rtol=tol)
    np.testing.assert_allclose(soft_state.x[:n_act].detach().cpu().numpy(), hard_sim.x[:n_act], atol=tol, rtol=tol)
    np.testing.assert_allclose(soft_state.z[:n_act].detach().cpu().numpy(), hard_sim.z[:n_act], atol=tol, rtol=tol)
    np.testing.assert_allclose(soft_state.w[:n_act].detach().cpu().numpy(), hard_sim.w[:n_act], atol=tol, rtol=tol)
    np.testing.assert_allclose(soft_state.d[:n_act].detach().cpu().numpy(), hard_sim.d[:n_act], atol=tol, rtol=tol)
    np.testing.assert_allclose(soft_state.H[:n_act].detach().cpu().numpy(), hard_sim.H[:n_act], atol=tol, rtol=tol)

    soft_obs = compute_macro_observables(
        soft_state.x.detach(),
        soft_state.w.detach(),
        soft_state.d.detach(),
        soft_stats["r_prol"].detach(),
        soft_stats["r_death"].detach(),
        L=L,
    )
    hard_obs = compute_macro_observables(
        hard_sim.x[:n_act],
        hard_sim.w[:n_act],
        hard_sim.d[:n_act],
        hard_stats["r_prol"][:n_act],
        hard_stats["r_death"][:n_act],
        L=L,
    )

    for key in ("M_alive", "M_necr", "R_eff", "phi", "eta", "rho_prol", "rho_quiesc", "rho_necr"):
        s_val = np.asarray(soft_obs[key], dtype=np.float64)
        h_val = np.asarray(hard_obs[key], dtype=np.float64)
        np.testing.assert_allclose(s_val, h_val, atol=5e-3, rtol=5e-3, err_msg=f"Mismatch in {key}")


@pytest.mark.parametrize("n_steps", [1, 5])
def test_soft_vs_hard_1step_and_5step_equivalence(n_steps: int):
    torch.manual_seed(17)
    n_act = 80
    n_slots = 128
    cfg = SimConfig()
    model = M3TANCell()
    model.eval()

    soft_sim = SoftTissueSimulator(cfg)
    weights = extract_m3_numpy_weights(model)
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=n_slots)

    soft_state, (x0, z0, H0, w0, d0, c0, p0) = _build_identical_initial_state(cfg, n_slots=n_slots, n_active=n_act)
    hard_sim.set_state(x0, z0, H0, w0, d0, c_grid=c0, p_grid=p0, t=0.0)

    soft_stats = {}
    hard_stats = {}
    with torch.no_grad():
        for _ in range(n_steps):
            soft_state, soft_stats = soft_sim.step(soft_state, model, c_ext=1.0, p_ext=0.25, dt=cfg.dt)
            hard_stats = hard_sim.step(c_ext=1.0, p_ext=0.25, dt=cfg.dt)

    _assert_equivalent(soft_state, soft_stats, hard_sim, hard_stats, n_act=n_act, L=cfg.L, tol=1e-4)


def test_hard_simulator_excise_wedge_and_bath_replenishment():
    torch.manual_seed(31)
    cfg = SimConfig()
    model = M3TANCell()
    model.eval()
    weights = extract_m3_numpy_weights(model)
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=1024)

    # Create dense disk of 600 cells covering all angles in r <= 0.45
    rng = np.random.default_rng(31)
    n_init = 600
    angles = np.linspace(-math.pi, math.pi, n_init, endpoint=False)
    radii = 0.45 * np.sqrt(rng.uniform(0.01, 1.0, size=n_init))
    x0 = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1).astype(np.float32)
    z0 = np.zeros((n_init, 4), dtype=np.float32)
    H0 = np.zeros((n_init, 5, 4), dtype=np.float32)
    H0[:, :, 0] = 1.0
    w0 = np.full(n_init, 0.70, dtype=np.float32)
    d0 = np.zeros(n_init, dtype=np.float32)
    # Start with hypoxic interior to highlight bath replenishment inside excised cavity
    c0 = np.full((cfg.G, cfg.G), 0.30, dtype=np.float32)
    p0 = np.zeros((cfg.G, cfg.G), dtype=np.float32)

    hard_sim.set_state(x0, z0, H0, w0, d0, c_grid=c0, p_grid=p0, t=0.0)

    theta_min, theta_max = -math.pi / 3.0, math.pi / 3.0
    hard_sim.excise_wedge(theta_min, theta_max)

    remaining_angles = np.arctan2(hard_sim.x[:hard_sim.n_active, 1], hard_sim.x[:hard_sim.n_active, 0])
    in_sector = (remaining_angles >= theta_min) & (remaining_angles <= theta_max)
    assert not np.any(in_sector), "excise_wedge must remove all cells inside [theta_min, theta_max]"
    assert 350 <= hard_sim.n_active <= 450

    # Step forward and verify nutrient replenishes inside the excised cavity
    for _ in range(5):
        hard_sim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    # Sample grid node inside excised cavity at (x=0.25, y=0.0) -> theta=0
    idx_x = int(round((0.25 + cfg.L) / (2.0 * cfg.L / (cfg.G - 1))))
    idx_y = int(round((0.0 + cfg.L) / (2.0 * cfg.L / (cfg.G - 1))))
    c_cavity = float(hard_sim.c_grid[idx_x, idx_y])
    assert c_cavity > 0.85, f"Expected bath replenishment inside excised cavity, got c={c_cavity}"


def test_soft_vs_hard_mitosis_daughter_rates_and_observables_equivalence():
    """Regression test: when mitosis fires (k_div > 0), SoftTissueSimulator must
    propagate parent phenotypic rates (r_prol, r_death, V_max, chi) to newborn
    daughter slots identically to HardDiscreteSimulator, so macroscopic 3-layer
    observables match within < 1e-4.
    """
    torch.manual_seed(0)
    n_act = 40
    n_slots = 128
    cfg = SimConfig()
    model = M3TANCell()
    with torch.no_grad():
        model.readout_mlp[-1].bias.copy_(torch.tensor([0.5, 1.5, -2.5, 0.0]))
    model.eval()

    soft_sim = SoftTissueSimulator(cfg)
    weights = extract_m3_numpy_weights(model)
    hard_sim = HardDiscreteSimulator(cfg, weights, max_cells=n_slots)

    soft_state, (x0, z0, H0, _, d0, c0, p0) = _build_identical_initial_state(
        cfg, n_slots=n_slots, n_active=n_act, seed=42
    )
    # Set w_init = 0.84 (plus slight deterministic gradient to avoid arbitrary ties)
    # so mitosis fires on step 1 for active cells
    w_mit = np.linspace(0.840, 0.849, n_act, dtype=np.float32)
    d_zero = np.zeros(n_act, dtype=np.float32)

    soft_state.w[:n_act] = torch.from_numpy(w_mit.copy())
    soft_state.d[:n_act] = torch.from_numpy(d_zero.copy())
    hard_sim.set_state(x0, z0, H0, w_mit.copy(), d_zero.copy(), c_grid=c0.copy(), p_grid=p0.copy(), t=0.0)

    with torch.no_grad():
        soft_next, soft_stats = soft_sim.step(soft_state, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)
        hard_stats = hard_sim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    k_div_soft = int(soft_stats["n_divisions"])
    k_div_hard = int(hard_stats["n_divisions"])
    assert k_div_soft > 0 and k_div_soft == k_div_hard
    n_post = n_act + k_div_hard
    assert hard_sim.n_active == n_post

    # Newborn daughter slots [n_act : n_post] must have non-zero, identical rates
    for key in ("r_prol", "r_death", "V_max", "chi"):
        s_arr = soft_stats[key][:n_post].detach().cpu().numpy()
        h_arr = hard_stats[key][:n_post]
        np.testing.assert_allclose(s_arr, h_arr, atol=1e-4, rtol=1e-4, err_msg=f"Daughter rate mismatch in {key}")
    assert np.all(soft_stats["r_prol"][n_act:n_post].detach().cpu().numpy() > 0.0)

    # Macroscopic observables (including 3-layer radial profiles) must match tightly (< 1e-4)
    soft_obs = compute_macro_observables(
        soft_next.x.detach(),
        soft_next.w.detach(),
        soft_next.d.detach(),
        soft_stats["r_prol"].detach(),
        soft_stats["r_death"].detach(),
        L=cfg.L,
    )
    hard_obs = compute_macro_observables(
        hard_sim.x[:n_post],
        hard_sim.w[:n_post],
        hard_sim.d[:n_post],
        hard_stats["r_prol"][:n_post],
        hard_stats["r_death"][:n_post],
        L=cfg.L,
    )

    for key in ("M_alive", "M_necr", "R_eff", "phi", "eta", "rho_prol", "rho_quiesc", "rho_necr"):
        s_val = np.asarray(soft_obs[key], dtype=np.float64)
        h_val = np.asarray(hard_obs[key], dtype=np.float64)
        max_diff = float(np.max(np.abs(s_val - h_val)))
        assert max_diff < 1e-4, f"Observable {key} Soft vs Hard mismatch across mitosis: max_abs={max_diff}"
