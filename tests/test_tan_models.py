"""Black-box acceptance & regression tests for M0-M3 micro-models,
parameter budgets, Stage 1 surprise gate, P1-A 1D metric band-pass,
physics conservation/dissipation locks, and 3-layer macroscopic observables.
"""

from __future__ import annotations

import torch
import pytest

from tan_tissue.models import (
    M0MarkovMLP,
    M1OverparamMLP,
    M2NoMetricTAN,
    M3TANCell,
    build_model,
    count_parameters,
)
from tan_tissue.observables import compute_macro_observables


def test_exact_parameter_counts():
    m0 = M0MarkovMLP()
    m1 = M1OverparamMLP()
    m2 = M2NoMetricTAN()
    m3 = M3TANCell()

    p0 = count_parameters(m0)
    p1 = count_parameters(m1)
    p2 = count_parameters(m2)
    p3 = count_parameters(m3)

    assert p3 == 578 and p3 < 1000
    assert p2 == 578
    assert p0 == 588
    assert p1 == 68360 and p1 > 100 * p3

    assert count_parameters(build_model("M3")) == 578
    assert count_parameters(build_model("M2")) == 578
    assert count_parameters(build_model("M0")) == 588
    assert count_parameters(build_model("M1")) == 68360


def test_m3_stage1_surprise_gate_behavior():
    torch.manual_seed(0)
    m3 = M3TANCell()

    # Make surprise threshold eps small and known (~log(2)=0.693 at raw=0, set raw=-2 -> eps~0.127)
    # and ensure W_s has non-zero weights so nonzero S_i visibly affects z_next.
    with torch.no_grad():
        for name, param in m3.named_parameters():
            if "eps" in name:
                param.fill_(-2.0)  # eps = softplus(-2.0) ~= 0.1269

    # Case A: steady history H == u_0 and current u == u_0 => u - mu(H_next) == 0 < eps => S_i == 0, g_i == 0
    B = 4
    u_steady = torch.full((B, 4), 0.5)
    H_steady = torch.full((B, 5, 4), 0.5)
    z0 = torch.zeros((B, 4))

    # Black-box check: changing W_s MUST produce zero difference when S_i == 0
    z_a1, _, out_a1 = m3.forward_step(u_steady, z0, H_steady, dt=0.25)
    with torch.no_grad():
        for name, param in m3.named_parameters():
            if "W_s" in name or "surp" in name:
                param.mul_(5.0)
    z_a2, _, out_a2 = m3.forward_step(u_steady, z0, H_steady, dt=0.25)
    assert torch.allclose(z_a1, z_a2, atol=1e-7), "When S_i == 0, bias-free g_i must be identically zero"

    # Also check explicit diagnostics if exposed
    if "S_i" in out_a1:
        assert torch.allclose(out_a1["S_i"], torch.zeros_like(out_a1["S_i"]), atol=1e-7)
    if "g_i" in out_a1:
        assert torch.allclose(out_a1["g_i"], torch.zeros_like(out_a1["g_i"]), atol=1e-7)

    # Case B: sharp jump above eps => S_i > 0 and g_i != 0
    u_jump = torch.full((B, 4), 3.0)
    z_b1, _, out_b1 = m3.forward_step(u_jump, z0, H_steady, dt=0.25)
    with torch.no_grad():
        for name, param in m3.named_parameters():
            if "W_s" in name or "surp" in name:
                param.mul_(0.0)
    z_b2, _, _ = m3.forward_step(u_jump, z0, H_steady, dt=0.25)
    assert (z_b1 - z_b2).abs().max().item() > 1e-4, "Above eps, surprise injection must activate"
    if "S_i" in out_b1:
        assert (out_b1["S_i"] > 0).all()
    if "g_i" in out_b1:
        assert out_b1["g_i"].abs().max().item() > 1e-3


def test_m3_1d_metric_bandpass_vs_m2_monotonic_dot_product():
    """Verify M3 attention selectivity is non-monotonic (peaks at q == k),
    whereas M2 dot-product attention is monotonic across keys.
    """
    torch.manual_seed(123)
    m3 = M3TANCell()
    m2 = M2NoMetricTAN()

    # Copy identical parameters from M3 into M2
    m2.load_state_dict(m3.state_dict())

    # Isolate attention head 0 & 1 to depend cleanly on feature 0 for key/query and feature 1 for value
    with torch.no_grad():
        for model in (m3, m2):
            for name, p in model.named_parameters():
                p.zero_()
            # Configure query to equal +1.0 (via bias), key = 1.0 * H[..., 0], value = 1.0 * H[..., 1]
            # gamma = softplus(4.0) ~= 4.02
            for name, p in model.named_parameters():
                if "q" in name and "bias" in name:
                    p.fill_(1.0)
                elif "k" in name and "weight" in name:
                    p[:, 0] = 1.0
                elif "v" in name and "weight" in name:
                    p[:, 1] = 1.0
                elif "gamma" in name:
                    p.fill_(0.0)  # softplus(0.0) = ln(2) ~= 0.693
                # Make state/readout linearly pass C_i through to r_prol / z_next
                elif "alpha_z" in name:
                    p.fill_(2.0)
                elif "lam" in name:
                    p.fill_(-5.0)
                elif "state" in name and "weight" in name:
                    if p.shape == (16, 16):  # first layer: C_i is at indices 4:8
                        p[0, 4] = 1.0
                    elif p.shape == (4, 16):  # second layer
                        p[0, 0] = 1.0

    # Sweep target key k_scan in slot 1 (shifts to slot 0), while slots 2..4 & incoming u are distractors at k = 0.0 with value 0.0.
    # Slot 1 carries value = 1.0; thus attention weight on slot 0 (post-shift) controls readout magnitude.
    k_values = torch.tensor([-2.0, -0.5, 1.0, 2.5, 4.0], dtype=torch.float32)
    z0 = torch.zeros((len(k_values), 4))
    u = torch.zeros((len(k_values), 4))
    H = torch.zeros((len(k_values), 5, 4))
    H[:, 1:, 0] = 0.0
    H[:, 1:, 1] = 0.0
    H[:, 1, 0] = k_values
    H[:, 1, 1] = 1.0

    z_m3, _, _ = m3.forward_step(u, z0, H, dt=0.25)
    z_m2, _, _ = m2.forward_step(u, z0, H, dt=0.25)

    resp_m3 = z_m3[:, 0]
    resp_m2 = z_m2[:, 0]

    # M3 peaks at interior index 2 (k == q == 1.0), strictly higher than both endpoints
    peak_idx_m3 = int(torch.argmax(resp_m3).item())
    assert peak_idx_m3 == 2, f"Expected M3 band-pass peak at k==q (idx 2), got {peak_idx_m3}, vals={resp_m3}"
    assert resp_m3[2] > resp_m3[0] and resp_m3[2] > resp_m3[-1]

    # M2 dot-product (+gamma * q * k) is monotonic with respect to k, peaking at right endpoint
    assert int(torch.argmax(resp_m2).item()) == len(k_values) - 1
    assert torch.all(resp_m2[1:] >= resp_m2[:-1] - 1e-6)


def test_m3_physics_locks_and_dissipation_vs_m1_unbounded():
    torch.manual_seed(99)
    m3 = M3TANCell()
    m1 = M1OverparamMLP()

    B = 16
    dt = 0.25
    u_extreme = torch.cat(
        [torch.full((8, 4), 100.0), torch.full((8, 4), -100.0)],
        dim=0,
    )
    H = torch.zeros((B, 5, 4))
    z_m3 = torch.full((B, 4), 10.0)

    z_norms_m3 = []
    for _ in range(100):
        z_m3, H, out_m3 = m3.forward_step(u_extreme, z_m3, H, dt=dt)
        assert torch.isfinite(z_m3).all()
        assert torch.all((out_m3["V_max"] >= 0.0) & (out_m3["V_max"] <= 0.0040 + 1e-7))
        assert torch.all((out_m3["r_prol"] >= 0.0) & (out_m3["r_prol"] <= 0.60 + 1e-7))
        assert torch.all((out_m3["r_death"] >= 0.0) & (out_m3["r_death"] <= 0.80 + 1e-7))
        assert torch.all(out_m3["chi"].abs() <= 0.15 + 1e-7)
        z_norms_m3.append(z_m3.abs().max().item())

    # Dissipative decay (-Lambda z) strictly shrinks initial ||z||=10 down to compact invariant set
    assert z_norms_m3[-1] < z_norms_m3[0]
    assert z_norms_m3[-1] < 5.0

    # Contrast with unconstrained M1: can emit negative V_max and unbounded / non-dissipative z
    with torch.no_grad():
        # Bias M1's final layer negatively for V_max and positively for dz
        last_linear = [m for m in m1.modules() if isinstance(m, torch.nn.Linear)][-1]
        last_linear.bias[:4].fill_(5.0)
        last_linear.bias[4].fill_(-2.0)  # V_max < 0

    z_m1 = torch.zeros((B, 4))
    H_m1 = torch.zeros((B, 5, 4))
    for _ in range(100):
        z_m1, H_m1, out_m1 = m1.forward_step(torch.zeros((B, 4)), z_m1, H_m1, dt=dt)

    assert (out_m1["V_max"] < 0.0).any(), "M1 lacks non-negativity lock and should emit V_max < 0"
    assert z_m1.abs().max().item() > 20.0, "M1 lacks -Lambda z dissipation and grows unboundedly"


def test_compute_macro_observables_partition_empty_safe_and_no_phantoms():
    L = 1.0

    # 1. Empty system safety (M_tot == 0)
    N = 20
    x_empty = torch.zeros((N, 2))
    w_empty = torch.zeros(N)
    d_empty = torch.zeros(N)
    rp_empty = torch.zeros(N)
    rd_empty = torch.zeros(N)
    obs_empty = compute_macro_observables(x_empty, w_empty, d_empty, rp_empty, rd_empty, L)

    assert float(obs_empty["M_alive"]) == 0.0
    assert float(obs_empty["M_necr"]) == 0.0
    assert float(obs_empty["R_eff"]) == 0.0
    assert float(obs_empty["phi"]) == 0.0
    assert float(obs_empty["eta"]) == 0.0
    assert torch.allclose(obs_empty["rho_prol"], torch.zeros(12))
    assert torch.allclose(obs_empty["rho_quiesc"], torch.zeros(12))
    assert torch.allclose(obs_empty["rho_necr"], torch.zeros(12))

    # 2. Active cells + vacant slots: zero phantom quiescent cells & partition of unity
    n_act = 30
    angles = torch.linspace(0, 6.0, n_act)
    radii = torch.linspace(0.05, 0.45, n_act)
    x_act = torch.stack([radii * torch.cos(angles), radii * torch.sin(angles)], dim=-1)
    w_act = torch.linspace(0.02, 0.90, n_act)
    d_act = torch.linspace(0.30, 0.0, n_act)
    rp_act = torch.linspace(0.05, 0.50, n_act)
    rd_act = torch.full((n_act,), 0.10)

    obs_act = compute_macro_observables(x_act, w_act, d_act, rp_act, rd_act, L)

    # Pad with 100 vacant slots (w=0, d=0) at arbitrary positions and nonzero rates
    x_pad = torch.cat([x_act, torch.full((100, 2), 0.2)], dim=0)
    w_pad = torch.cat([w_act, torch.zeros(100)], dim=0)
    d_pad = torch.cat([d_act, torch.zeros(100)], dim=0)
    rp_pad = torch.cat([rp_act, torch.full((100,), 0.0)], dim=0)
    rd_pad = torch.cat([rd_act, torch.full((100,), 0.5)], dim=0)

    obs_pad = compute_macro_observables(x_pad, w_pad, d_pad, rp_pad, rd_pad, L)

    for key in ("M_alive", "M_necr", "R_eff", "phi", "eta", "rho_prol", "rho_quiesc", "rho_necr"):
        assert torch.allclose(
            torch.as_tensor(obs_act[key], dtype=torch.float32),
            torch.as_tensor(obs_pad[key], dtype=torch.float32),
            atol=1e-6,
        ), f"Vacant slots leaked into {key}"

    # Partition of unity: M_alive + M_necr == sum(clamp(w + d, 0, 1))
    m_tot_expected = torch.clamp(w_act + d_act, 0.0, 1.0).sum().item()
    assert abs((float(obs_act["M_alive"]) + float(obs_act["M_necr"])) - m_tot_expected) < 1e-5
    assert 0.0 <= float(obs_act["eta"]) <= float(obs_act["phi"]) <= 1.0
