"""GPU-Ready Triton Kernels & Vectorized Tile-Structured PyTorch Reference Path.

Exports:
- TRITON_AVAILABLE: bool
- Triton @triton.jit kernels:
    * cell_list_bin_particles
    * cell_mechanics_3x3_stencil
    * tan_cell_fused_step
    * pde_imex_rb_gs_2d
- CPU/CUDA-executable PyTorch tile-structured reference path:
    * torch_tile_tan_step(u, z, H, model, dt, tile_size=1024)
    * pde_imex_rb_gs_2d_torch(...)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _triton_jit(fn):
    """Apply @triton.jit when Triton is installed; preserve inspectable kernel otherwise."""
    if TRITON_AVAILABLE:
        return triton.jit(fn)
    return fn


# ==============================================================================
# Triton GPU Kernels (complete DSL definitions; compiled when TRITON_AVAILABLE)
# ==============================================================================


@_triton_jit
def cell_list_bin_particles(
    x_ptr,
    y_ptr,
    cell_bin_ptr,
    bin_counts_ptr,
    N,
    L,
    inv_h_bin,
    n_bins_x,
    BLOCK_SIZE: "tl.constexpr",
):
    """Assign each particle to a 2D spatial-hash bin and atomically accumulate bin counts."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)

    bx = tl.floor((x + L) * inv_h_bin).to(tl.int32)
    by = tl.floor((y + L) * inv_h_bin).to(tl.int32)
    bx = tl.maximum(0, tl.minimum(n_bins_x - 1, bx))
    by = tl.maximum(0, tl.minimum(n_bins_x - 1, by))

    b = bx * n_bins_x + by
    tl.store(cell_bin_ptr + offs, b, mask=mask)
    tl.atomic_add(bin_counts_ptr + b, 1, mask=mask)


@_triton_jit
def cell_mechanics_3x3_stencil(
    x_sorted_ptr,
    y_sorted_ptr,
    m_sorted_ptr,
    sorted_idx_ptr,
    bin_offsets_ptr,
    fx_out_ptr,
    fy_out_ptr,
    rho_loc_out_ptr,
    N,
    L,
    inv_h_bin,
    n_bins_x,
    r_eq,
    r_cut,
    k_rep,
    k_adh,
    BLOCK_SIZE: "tl.constexpr",
):
    """Compute pairwise short-range repulsion/adhesion and rho_loc via 3x3 bin stencil."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    xi = tl.load(x_sorted_ptr + offs, mask=mask, other=0.0)
    yi = tl.load(y_sorted_ptr + offs, mask=mask, other=0.0)
    mi = tl.load(m_sorted_ptr + offs, mask=mask, other=0.0)
    orig_i = tl.load(sorted_idx_ptr + offs, mask=mask, other=-1)

    bx = tl.floor((xi + L) * inv_h_bin).to(tl.int32)
    by = tl.floor((yi + L) * inv_h_bin).to(tl.int32)
    bx = tl.maximum(0, tl.minimum(n_bins_x - 1, bx))
    by = tl.maximum(0, tl.minimum(n_bins_x - 1, by))

    half_w = 0.5 * (r_cut - r_eq)
    inv_half_w2 = 1.0 / (half_w * half_w)

    fx_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    fy_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    rho_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # 3x3 neighbor bin stencil (coalesced across sorted cells in the same bin tile)
    for dbx in range(-1, 2):
        nbx = bx + dbx
        valid_x = (nbx >= 0) & (nbx < n_bins_x)
        nbx_safe = tl.maximum(0, tl.minimum(n_bins_x - 1, nbx))
        for dby in range(-1, 2):
            nby = by + dby
            valid_bin = mask & valid_x & (nby >= 0) & (nby < n_bins_x)
            nby_safe = tl.maximum(0, tl.minimum(n_bins_x - 1, nby))
            nb = nbx_safe * n_bins_x + nby_safe

            b_start = tl.load(bin_offsets_ptr + nb, mask=valid_bin, other=0)
            b_end = tl.load(bin_offsets_ptr + nb + 1, mask=valid_bin, other=0)
            max_len = tl.max(b_end - b_start, axis=0)

            step_j = 0
            while step_j < max_len:
                j_pos = b_start + step_j
                in_bin = valid_bin & (j_pos < b_end)
                j_pos_safe = tl.where(in_bin, j_pos, 0)

                xj = tl.load(x_sorted_ptr + j_pos_safe, mask=in_bin, other=0.0)
                yj = tl.load(y_sorted_ptr + j_pos_safe, mask=in_bin, other=0.0)
                mj = tl.load(m_sorted_ptr + j_pos_safe, mask=in_bin, other=0.0)

                dx = xi - xj
                dy = yi - yj
                r2 = dx * dx + dy * dy
                r = tl.sqrt(r2 + 1e-16) + 1e-8

                active_pair = in_bin & (j_pos != offs) & (r < r_cut)
                f_rep = k_rep * (1.0 - r / r_eq)
                f_adh = -k_adh * (r - r_eq) * (r_cut - r) * inv_half_w2
                f_mag = tl.where(r < r_eq, f_rep, f_adh)

                scale = tl.where(active_pair, mi * mj * f_mag / r, 0.0)
                fx_acc += scale * dx
                fy_acc += scale * dy

                t_rho = 1.0 - r / r_cut
                rho_acc += tl.where(active_pair, mj * t_rho * t_rho, 0.0)
                step_j += 1

    # Scatter back to original particle indices
    tl.store(fx_out_ptr + orig_i, fx_acc, mask=mask)
    tl.store(fy_out_ptr + orig_i, fy_acc, mask=mask)
    tl.store(rho_loc_out_ptr + orig_i, rho_acc / 6.0, mask=mask)


@_triton_jit
def tan_cell_fused_step(
    u_ptr,
    z_ptr,
    H_ptr,
    z_next_ptr,
    H_next_ptr,
    vmax_ptr,
    rprol_ptr,
    rdeath_ptr,
    chi_ptr,
    eps_ptr,
    gamma_ptr,
    q_w_ptr,
    q_b_ptr,
    k_w_ptr,
    k_b_ptr,
    v_w_ptr,
    v_b_ptr,
    W_s_ptr,
    s_w0_ptr,
    s_b0_ptr,
    s_w1_ptr,
    s_b1_ptr,
    alpha_z_ptr,
    lam_ptr,
    ro_w0_ptr,
    ro_b0_ptr,
    ro_w1_ptr,
    ro_b1_ptr,
    N,
    dt,
    V_max_cap,
    r_prol_cap,
    r_death_cap,
    chi_cap,
    USE_METRIC_BANDPASS: "tl.constexpr",
    BLOCK_SIZE: "tl.constexpr",
):
    """Fused register-resident TAN-Cell micro-model step (W=5, d_u=4, d_z=4, M=2 heads).

    Zero intermediate global-memory writes for history shift, Stage 1 surprise,
    P1-A 1D metric band-pass attention, dissipative ODE, and physics-locked readout.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load u[i, 0..3] and z[i, 0..3]
    u0 = tl.load(u_ptr + offs * 4 + 0, mask=mask, other=0.0)
    u1 = tl.load(u_ptr + offs * 4 + 1, mask=mask, other=0.0)
    u2 = tl.load(u_ptr + offs * 4 + 2, mask=mask, other=0.0)
    u3 = tl.load(u_ptr + offs * 4 + 3, mask=mask, other=0.0)

    z0 = tl.load(z_ptr + offs * 4 + 0, mask=mask, other=0.0)
    z1 = tl.load(z_ptr + offs * 4 + 1, mask=mask, other=0.0)
    z2 = tl.load(z_ptr + offs * 4 + 2, mask=mask, other=0.0)
    z3 = tl.load(z_ptr + offs * 4 + 3, mask=mask, other=0.0)

    # Shift history H -> H_next in registers and compute mean(H_next)
    sum_h0 = u0
    sum_h1 = u1
    sum_h2 = u2
    sum_h3 = u3

    # Also accumulate q_m for M=2 heads from [z, u]
    q0 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(q_b_ptr + 0)
    q1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(q_b_ptr + 1)
    for idx_zu in range(8):
        val_zu = (
            z0 if idx_zu == 0 else
            z1 if idx_zu == 1 else
            z2 if idx_zu == 2 else
            z3 if idx_zu == 3 else
            u0 if idx_zu == 4 else
            u1 if idx_zu == 5 else
            u2 if idx_zu == 6 else u3
        )
        q0 += tl.load(q_w_ptr + 0 * 8 + idx_zu) * val_zu
        q1 += tl.load(q_w_ptr + 1 * 8 + idx_zu) * val_zu

    gamma0 = tl.load(gamma_ptr + 0)
    gamma1 = tl.load(gamma_ptr + 1)

    # First pass over W=5 shifted slots: write H_next, compute mu, k_{m,tau}, logit_{m,tau}
    # Use unrolled slot values for exact max-subtracted softmax in registers
    # (Separate single-target assignments required by Triton JIT AST parser)
    k0_0 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k0_1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k0_2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k0_3 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k0_4 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k1_0 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k1_1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k1_2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k1_3 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    k1_4 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for tau in range(5):
        if tau < 4:
            base_in = offs * 20 + (tau + 1) * 4
            ht0 = tl.load(H_ptr + base_in + 0, mask=mask, other=0.0)
            ht1 = tl.load(H_ptr + base_in + 1, mask=mask, other=0.0)
            ht2 = tl.load(H_ptr + base_in + 2, mask=mask, other=0.0)
            ht3 = tl.load(H_ptr + base_in + 3, mask=mask, other=0.0)
            sum_h0 += ht0
            sum_h1 += ht1
            sum_h2 += ht2
            sum_h3 += ht3
        else:
            ht0, ht1, ht2, ht3 = u0, u1, u2, u3

        base_out = offs * 20 + tau * 4
        tl.store(H_next_ptr + base_out + 0, ht0, mask=mask)
        tl.store(H_next_ptr + base_out + 1, ht1, mask=mask)
        tl.store(H_next_ptr + base_out + 2, ht2, mask=mask)
        tl.store(H_next_ptr + base_out + 3, ht3, mask=mask)

        kt0 = (
            tl.load(k_b_ptr + 0)
            + tl.load(k_w_ptr + 0) * ht0
            + tl.load(k_w_ptr + 1) * ht1
            + tl.load(k_w_ptr + 2) * ht2
            + tl.load(k_w_ptr + 3) * ht3
        )
        kt1 = (
            tl.load(k_b_ptr + 1)
            + tl.load(k_w_ptr + 4) * ht0
            + tl.load(k_w_ptr + 5) * ht1
            + tl.load(k_w_ptr + 6) * ht2
            + tl.load(k_w_ptr + 7) * ht3
        )
        if tau == 0:
            k0_0, k1_0 = kt0, kt1
        elif tau == 1:
            k0_1, k1_1 = kt0, kt1
        elif tau == 2:
            k0_2, k1_2 = kt0, kt1
        elif tau == 3:
            k0_3, k1_3 = kt0, kt1
        else:
            k0_4, k1_4 = kt0, kt1

    # Stage 1 Rectified Surprise S_i = ReLU(u_i - mu(H_next) - eps)
    inv_w = 0.2
    S0 = tl.maximum(0.0, u0 - sum_h0 * inv_w - tl.load(eps_ptr + 0))
    S1 = tl.maximum(0.0, u1 - sum_h1 * inv_w - tl.load(eps_ptr + 1))
    S2 = tl.maximum(0.0, u2 - sum_h2 * inv_w - tl.load(eps_ptr + 2))
    S3 = tl.maximum(0.0, u3 - sum_h3 * inv_w - tl.load(eps_ptr + 3))

    # P1-A 1D metric band-pass logits & max-subtracted softmax
    if USE_METRIC_BANDPASS:
        l0_0 = -gamma0 * (q0 - k0_0) * (q0 - k0_0)
        l0_1 = -gamma0 * (q0 - k0_1) * (q0 - k0_1)
        l0_2 = -gamma0 * (q0 - k0_2) * (q0 - k0_2)
        l0_3 = -gamma0 * (q0 - k0_3) * (q0 - k0_3)
        l0_4 = -gamma0 * (q0 - k0_4) * (q0 - k0_4)

        l1_0 = -gamma1 * (q1 - k1_0) * (q1 - k1_0)
        l1_1 = -gamma1 * (q1 - k1_1) * (q1 - k1_1)
        l1_2 = -gamma1 * (q1 - k1_2) * (q1 - k1_2)
        l1_3 = -gamma1 * (q1 - k1_3) * (q1 - k1_3)
        l1_4 = -gamma1 * (q1 - k1_4) * (q1 - k1_4)
    else:
        l0_0 = gamma0 * (q0 * k0_0)
        l0_1 = gamma0 * (q0 * k0_1)
        l0_2 = gamma0 * (q0 * k0_2)
        l0_3 = gamma0 * (q0 * k0_3)
        l0_4 = gamma0 * (q0 * k0_4)

        l1_0 = gamma1 * (q1 * k1_0)
        l1_1 = gamma1 * (q1 * k1_1)
        l1_2 = gamma1 * (q1 * k1_2)
        l1_3 = gamma1 * (q1 * k1_3)
        l1_4 = gamma1 * (q1 * k1_4)

    m0 = tl.maximum(tl.maximum(tl.maximum(l0_0, l0_1), tl.maximum(l0_2, l0_3)), l0_4)
    e0_0 = tl.exp(l0_0 - m0)
    e0_1 = tl.exp(l0_1 - m0)
    e0_2 = tl.exp(l0_2 - m0)
    e0_3 = tl.exp(l0_3 - m0)
    e0_4 = tl.exp(l0_4 - m0)
    inv_s0 = 1.0 / (e0_0 + e0_1 + e0_2 + e0_3 + e0_4)

    m1 = tl.maximum(tl.maximum(tl.maximum(l1_0, l1_1), tl.maximum(l1_2, l1_3)), l1_4)
    e1_0 = tl.exp(l1_0 - m1)
    e1_1 = tl.exp(l1_1 - m1)
    e1_2 = tl.exp(l1_2 - m1)
    e1_3 = tl.exp(l1_3 - m1)
    e1_4 = tl.exp(l1_4 - m1)
    inv_s1 = 1.0 / (e1_0 + e1_1 + e1_2 + e1_3 + e1_4)

    # Context vector C = [C0_0, C0_1, C1_0, C1_1]
    c0 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    c1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    c2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    c3 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for tau in range(5):
        base_out = offs * 20 + tau * 4
        ht0 = tl.load(H_next_ptr + base_out + 0, mask=mask, other=0.0)
        ht1 = tl.load(H_next_ptr + base_out + 1, mask=mask, other=0.0)
        ht2 = tl.load(H_next_ptr + base_out + 2, mask=mask, other=0.0)
        ht3 = tl.load(H_next_ptr + base_out + 3, mask=mask, other=0.0)

        a0 = (
            e0_0 if tau == 0 else
            e0_1 if tau == 1 else
            e0_2 if tau == 2 else
            e0_3 if tau == 3 else e0_4
        ) * inv_s0
        a1 = (
            e1_0 if tau == 0 else
            e1_1 if tau == 1 else
            e1_2 if tau == 2 else
            e1_3 if tau == 3 else e1_4
        ) * inv_s1

        # v_m = W_v_m @ h_tau + b_v_m
        v00 = (
            tl.load(v_b_ptr + 0)
            + tl.load(v_w_ptr + 0) * ht0
            + tl.load(v_w_ptr + 1) * ht1
            + tl.load(v_w_ptr + 2) * ht2
            + tl.load(v_w_ptr + 3) * ht3
        )
        v01 = (
            tl.load(v_b_ptr + 1)
            + tl.load(v_w_ptr + 4) * ht0
            + tl.load(v_w_ptr + 5) * ht1
            + tl.load(v_w_ptr + 6) * ht2
            + tl.load(v_w_ptr + 7) * ht3
        )
        v10 = (
            tl.load(v_b_ptr + 2)
            + tl.load(v_w_ptr + 8) * ht0
            + tl.load(v_w_ptr + 9) * ht1
            + tl.load(v_w_ptr + 10) * ht2
            + tl.load(v_w_ptr + 11) * ht3
        )
        v11 = (
            tl.load(v_b_ptr + 3)
            + tl.load(v_w_ptr + 12) * ht0
            + tl.load(v_w_ptr + 13) * ht1
            + tl.load(v_w_ptr + 14) * ht2
            + tl.load(v_w_ptr + 15) * ht3
        )
        c0 += a0 * v00
        c1 += a0 * v01
        c2 += a1 * v10
        c3 += a1 * v11

    # Stage 1 surprise-modulated context injection: g = tanh(W_s @ S), A_surp = g * C
    gs0 = tl.load(W_s_ptr + 0) * S0 + tl.load(W_s_ptr + 1) * S1 + tl.load(W_s_ptr + 2) * S2 + tl.load(W_s_ptr + 3) * S3
    gs1 = tl.load(W_s_ptr + 4) * S0 + tl.load(W_s_ptr + 5) * S1 + tl.load(W_s_ptr + 6) * S2 + tl.load(W_s_ptr + 7) * S3
    gs2 = tl.load(W_s_ptr + 8) * S0 + tl.load(W_s_ptr + 9) * S1 + tl.load(W_s_ptr + 10) * S2 + tl.load(W_s_ptr + 11) * S3
    gs3 = tl.load(W_s_ptr + 12) * S0 + tl.load(W_s_ptr + 13) * S1 + tl.load(W_s_ptr + 14) * S2 + tl.load(W_s_ptr + 15) * S3

    a_surp0 = (2.0 * tl.sigmoid(2.0 * gs0) - 1.0) * c0
    a_surp1 = (2.0 * tl.sigmoid(2.0 * gs1) - 1.0) * c1
    a_surp2 = (2.0 * tl.sigmoid(2.0 * gs2) - 1.0) * c2
    a_surp3 = (2.0 * tl.sigmoid(2.0 * gs3) - 1.0) * c3

    # Dissipative ODE update: phi = state_mlp([u, C, A_surp, z])
    phi0 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(s_b1_ptr + 0)
    phi1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(s_b1_ptr + 1)
    phi2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(s_b1_ptr + 2)
    phi3 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(s_b1_ptr + 3)

    for h in range(16):
        acc = tl.load(s_b0_ptr + h)
        row = h * 16
        acc += tl.load(s_w0_ptr + row + 0) * u0
        acc += tl.load(s_w0_ptr + row + 1) * u1
        acc += tl.load(s_w0_ptr + row + 2) * u2
        acc += tl.load(s_w0_ptr + row + 3) * u3
        acc += tl.load(s_w0_ptr + row + 4) * c0
        acc += tl.load(s_w0_ptr + row + 5) * c1
        acc += tl.load(s_w0_ptr + row + 6) * c2
        acc += tl.load(s_w0_ptr + row + 7) * c3
        acc += tl.load(s_w0_ptr + row + 8) * a_surp0
        acc += tl.load(s_w0_ptr + row + 9) * a_surp1
        acc += tl.load(s_w0_ptr + row + 10) * a_surp2
        acc += tl.load(s_w0_ptr + row + 11) * a_surp3
        acc += tl.load(s_w0_ptr + row + 12) * z0
        acc += tl.load(s_w0_ptr + row + 13) * z1
        acc += tl.load(s_w0_ptr + row + 14) * z2
        acc += tl.load(s_w0_ptr + row + 15) * z3
        act = 2.0 * tl.sigmoid(2.0 * acc) - 1.0
        phi0 += tl.load(s_w1_ptr + 0 * 16 + h) * act
        phi1 += tl.load(s_w1_ptr + 1 * 16 + h) * act
        phi2 += tl.load(s_w1_ptr + 2 * 16 + h) * act
        phi3 += tl.load(s_w1_ptr + 3 * 16 + h) * act

    zn0 = z0 + dt * (-tl.load(lam_ptr + 0) * z0 + tl.load(alpha_z_ptr + 0) * (2.0 * tl.sigmoid(2.0 * phi0) - 1.0))
    zn1 = z1 + dt * (-tl.load(lam_ptr + 1) * z1 + tl.load(alpha_z_ptr + 1) * (2.0 * tl.sigmoid(2.0 * phi1) - 1.0))
    zn2 = z2 + dt * (-tl.load(lam_ptr + 2) * z2 + tl.load(alpha_z_ptr + 2) * (2.0 * tl.sigmoid(2.0 * phi2) - 1.0))
    zn3 = z3 + dt * (-tl.load(lam_ptr + 3) * z3 + tl.load(alpha_z_ptr + 3) * (2.0 * tl.sigmoid(2.0 * phi3) - 1.0))

    tl.store(z_next_ptr + offs * 4 + 0, zn0, mask=mask)
    tl.store(z_next_ptr + offs * 4 + 1, zn1, mask=mask)
    tl.store(z_next_ptr + offs * 4 + 2, zn2, mask=mask)
    tl.store(z_next_ptr + offs * 4 + 3, zn3, mask=mask)

    # Readout MLP: [z_next, u] -> 12 -> 4
    l0 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(ro_b1_ptr + 0)
    l1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(ro_b1_ptr + 1)
    l2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(ro_b1_ptr + 2)
    l3 = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + tl.load(ro_b1_ptr + 3)
    for h in range(12):
        acc = tl.load(ro_b0_ptr + h)
        row = h * 8
        acc += tl.load(ro_w0_ptr + row + 0) * zn0
        acc += tl.load(ro_w0_ptr + row + 1) * zn1
        acc += tl.load(ro_w0_ptr + row + 2) * zn2
        acc += tl.load(ro_w0_ptr + row + 3) * zn3
        acc += tl.load(ro_w0_ptr + row + 4) * u0
        acc += tl.load(ro_w0_ptr + row + 5) * u1
        acc += tl.load(ro_w0_ptr + row + 6) * u2
        acc += tl.load(ro_w0_ptr + row + 7) * u3
        act = 2.0 * tl.sigmoid(2.0 * acc) - 1.0
        l0 += tl.load(ro_w1_ptr + 0 * 12 + h) * act
        l1 += tl.load(ro_w1_ptr + 1 * 12 + h) * act
        l2 += tl.load(ro_w1_ptr + 2 * 12 + h) * act
        l3 += tl.load(ro_w1_ptr + 3 * 12 + h) * act

    tl.store(vmax_ptr + offs, V_max_cap * tl.sigmoid(l0), mask=mask)
    tl.store(rprol_ptr + offs, r_prol_cap * tl.sigmoid(l1), mask=mask)
    tl.store(rdeath_ptr + offs, r_death_cap * tl.sigmoid(l2), mask=mask)
    tl.store(chi_ptr + offs, chi_cap * (2.0 * tl.sigmoid(2.0 * l3) - 1.0), mask=mask)


@_triton_jit
def pde_imex_rb_gs_2d(
    field_ptr,
    field_sub_ptr,
    gamma_bath_ptr,
    kappa_ptr,
    source_neg_ptr,
    G,
    alpha,
    dt_sub,
    ext_val,
    lambda_decay,
    parity,
    BLOCK_SIZE: "tl.constexpr",
):
    """Single Red (parity=0) or Black (parity=1) Patankar-IMEX Gauss-Seidel sweep on GxG 2D grid."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = G * G
    mask = offs < total

    i = offs // G
    j = offs % G
    is_interior = (i > 0) & (i < G - 1) & (j > 0) & (j < G - 1)
    is_color = ((i + j) & 1) == parity
    active = mask & is_interior & is_color

    f_sub = tl.load(field_sub_ptr + offs, mask=active, other=0.0)
    g_bath = tl.load(gamma_bath_ptr + offs, mask=active, other=0.0)
    kap = tl.load(kappa_ptr + offs, mask=active, other=0.0)
    s_neg = tl.load(source_neg_ptr + offs, mask=active, other=0.0)

    up = tl.load(field_ptr + (offs - G), mask=active, other=0.0)
    down = tl.load(field_ptr + (offs + G), mask=active, other=0.0)
    left = tl.load(field_ptr + (offs - 1), mask=active, other=0.0)
    right = tl.load(field_ptr + (offs + 1), mask=active, other=0.0)

    numer = f_sub + dt_sub * (g_bath * ext_val + s_neg) + alpha * (up + down + left + right)
    denom = 1.0 + dt_sub * (g_bath + kap + lambda_decay) + 4.0 * alpha
    f_new = numer / denom

    tl.store(field_ptr + offs, f_new, mask=active)


# ==============================================================================
# PyTorch Vectorized Tile-Structured Reference Kernels (CPU & CUDA)
# ==============================================================================


def _tan_tile_forward(
    u: torch.Tensor,
    z: torch.Tensor,
    H: torch.Tensor,
    model: Any,
    dt: float,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Execute one tile of M3TANCell / M2NoMetricTAN forward step with explicit tensor primitives."""
    # 1. Window shift: H_next = [H[:, 1:, :], u[:, None, :]]
    H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)  # [B, W, 4]

    # 2. Stage 1 Rectified Surprise Gate
    mu_H = H_next.mean(dim=1)  # [B, 4]
    eps = F.softplus(model.eps_raw)  # [4]
    S = F.relu(u - mu_H - eps.unsqueeze(0))  # [B, 4]

    # 3. P1-A 1D Metric Band-Pass Temporal Attention (M=2 heads, d_v=2)
    zu = torch.cat([z, u], dim=-1)  # [B, 8]
    gamma = F.softplus(model.gamma_raw)  # [2]
    use_metric = bool(getattr(model, "use_metric_bandpass", True))

    ctx_heads = []
    for m in range(2):
        q_m = model.q_projs[m](zu)  # [B, 1]
        k_m = model.k_projs[m](H_next).squeeze(-1)  # [B, W]
        v_m = model.v_projs[m](H_next)  # [B, W, 2]
        if use_metric:
            logits_m = -gamma[m] * (q_m - k_m).pow(2)  # [B, W]
        else:
            logits_m = gamma[m] * (q_m * k_m)  # [B, W]
        # Exact max-subtracted softmax
        logits_m = logits_m - logits_m.max(dim=-1, keepdim=True).values
        alpha_m = torch.softmax(logits_m, dim=-1)  # [B, W]
        c_m = torch.sum(alpha_m.unsqueeze(-1) * v_m, dim=1)  # [B, 2]
        ctx_heads.append(c_m)

    C = torch.cat(ctx_heads, dim=-1)  # [B, 4]

    # 4. Stage 1 Surprise-Modulated Context Injection (bias-free W_s)
    g = torch.tanh(model.W_s(S))  # [B, 4]
    A_surp = g * C  # [B, 4]

    # 5. Dissipative Latent State ODE Update
    e = torch.cat([u, C, A_surp, z], dim=-1)  # [B, 16]
    phi_e = model.state_mlp(e)  # [B, 4] (both layers end with tanh)
    # Note: handle if state_mlp is Sequential without trailing Tanh vs with trailing Tanh
    if not isinstance(model.state_mlp[-1], torch.nn.Tanh):
        phi_e = torch.tanh(phi_e)
    alpha_z = F.softplus(model.alpha_z_raw)
    lam = 0.10 + F.softplus(model.lambda_raw)
    lambda_max = getattr(model, "lambda_max", None)
    if lambda_max is not None:
        lam_max_f = float(lambda_max)
        if not math.isfinite(lam_max_f) or lam_max_f < 0.10:
            raise ValueError(
                f"lambda_max must be finite and >= 0.10 (dissipation floor), got {lambda_max!r}."
            )
        lam = torch.clamp(lam, max=lam_max_f)

    latent_integrator = str(getattr(model, "latent_integrator", "euler"))
    if latent_integrator == "euler":
        z_next = z + float(dt) * (-lam.unsqueeze(0) * z + alpha_z.unsqueeze(0) * phi_e)
    elif latent_integrator == "exp_euler":
        dt_f = float(dt)
        lam_row = lam.unsqueeze(0)
        x_lam = lam_row * dt_f
        decay = torch.exp(-x_lam)
        phi_scale = torch.where(
            x_lam > 1e-6,
            -torch.expm1(-x_lam) / torch.clamp(lam_row, min=1e-12),
            dt_f * (1.0 - 0.5 * x_lam + (x_lam * x_lam) / 6.0),
        )
        z_next = decay * z + phi_scale * (alpha_z.unsqueeze(0) * phi_e)
    else:
        raise ValueError(
            f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
        )

    # 6. Physics-Locked Phenotypic Readout Head
    logits = model.readout_mlp(torch.cat([z_next, u], dim=-1))  # [B, 4]
    V_max = float(model.V_max_cap) * torch.sigmoid(logits[:, 0])
    r_prol = float(model.r_prol_cap) * torch.sigmoid(logits[:, 1])
    r_death = float(model.r_death_cap) * torch.sigmoid(logits[:, 2])
    chi = float(model.chi_cap) * torch.tanh(logits[:, 3])

    return z_next, H_next, {
        "V_max": V_max,
        "r_prol": r_prol,
        "r_death": r_death,
        "chi": chi,
    }


def torch_tile_tan_step(
    u: torch.Tensor,
    z: torch.Tensor,
    H: torch.Tensor,
    model: Any,
    dt: float,
    tile_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Vectorized tile-structured PyTorch reference path matching `tan_cell_fused_step` and `M3TANCell`.

    Processes cells in tiles of `tile_size` (matching GPU thread-block tiling) and returns
    `(z_next, H_next, {'V_max', 'r_prol', 'r_death', 'chi'})` identical to `model.forward_step`.
    """
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    n = int(u.shape[0])
    if n == 0:
        empty_4 = u.new_empty((0, 4))
        empty_h = H.new_empty((0, H.shape[1], H.shape[2]))
        empty_1 = u.new_empty((0,))
        return empty_4, empty_h, {
            "V_max": empty_1,
            "r_prol": empty_1,
            "r_death": empty_1,
            "chi": empty_1,
        }

    is_tan_cell = hasattr(model, "eps_raw") and hasattr(model, "q_projs") and hasattr(model, "W_s")
    if n <= tile_size:
        if is_tan_cell:
            return _tan_tile_forward(u, z, H, model, dt)
        return model.forward_step(u, z, H, dt)

    z_chunks = []
    H_chunks = []
    vmax_chunks = []
    rprol_chunks = []
    rdeath_chunks = []
    chi_chunks = []

    for start in range(0, n, tile_size):
        end = min(start + tile_size, n)
        u_t = u[start:end]
        z_t = z[start:end]
        H_t = H[start:end]
        if is_tan_cell:
            zn, hn, out_t = _tan_tile_forward(u_t, z_t, H_t, model, dt)
        else:
            zn, hn, out_t = model.forward_step(u_t, z_t, H_t, dt)
        z_chunks.append(zn)
        H_chunks.append(hn)
        vmax_chunks.append(out_t["V_max"])
        rprol_chunks.append(out_t["r_prol"])
        rdeath_chunks.append(out_t["r_death"])
        chi_chunks.append(out_t["chi"])

    return (
        torch.cat(z_chunks, dim=0),
        torch.cat(H_chunks, dim=0),
        {
            "V_max": torch.cat(vmax_chunks, dim=0),
            "r_prol": torch.cat(rprol_chunks, dim=0),
            "r_death": torch.cat(rdeath_chunks, dim=0),
            "chi": torch.cat(chi_chunks, dim=0),
        },
    )


def pde_imex_rb_gs_2d_torch(
    c_grid: torch.Tensor,
    p_grid: torch.Tensor,
    rho_m: torch.Tensor,
    kappa_c: torch.Tensor,
    kappa_p: torch.Tensor,
    s_c_neg: Optional[torch.Tensor],
    c_ext: float,
    p_ext: float,
    cfg: Any = None,
    dt: Optional[float] = None,
    *,
    L: float = 1.0,
    D_c: float = 0.025,
    D_p: float = 0.025,
    gamma_0: float = 20.0,
    rho_seal: float = 120.0,
    lambda_p: float = 0.05,
    M_pde: int = 4,
    K_rb: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Out-of-place Patankar-IMEX Red-Black Gauss-Seidel 2D PDE solver in PyTorch (CPU/CUDA)."""
    if cfg is not None:
        L = float(cfg.L)
        D_c = float(cfg.D_c)
        D_p = float(cfg.D_p)
        gamma_0 = float(cfg.gamma_0)
        rho_seal = float(cfg.rho_seal)
        lambda_p = float(cfg.lambda_p)
        M_pde = int(cfg.M_pde)
        K_rb = int(cfg.K_rb)
        dt_val = float(cfg.dt) if dt is None else float(dt)
    else:
        dt_val = 0.25 if dt is None else float(dt)

    G = int(c_grid.shape[0])
    dx = (2.0 * L) / (G - 1)
    dt_sub = dt_val / float(M_pde)
    alpha_c = D_c * dt_sub / (dx * dx)
    alpha_p = D_p * dt_sub / (dx * dx)

    gamma_bath = gamma_0 * torch.exp(-rho_m / rho_seal)
    if s_c_neg is None:
        s_c_neg = torch.zeros_like(c_grid)

    idx = torch.arange(1, G - 1, device=c_grid.device)
    ii, jj = torch.meshgrid(idx, idx, indexing="ij")
    red_mask = ((ii + jj) % 2) == 0
    black_mask = ~red_mask

    denom_c = 1.0 + dt_sub * (gamma_bath[1:-1, 1:-1] + kappa_c[1:-1, 1:-1]) + 4.0 * alpha_c
    denom_p = 1.0 + dt_sub * (gamma_bath[1:-1, 1:-1] + kappa_p[1:-1, 1:-1] + lambda_p) + 4.0 * alpha_p

    c = c_grid.clone()
    p = p_grid.clone()
    c[0, :] = c_ext
    c[-1, :] = c_ext
    c[:, 0] = c_ext
    c[:, -1] = c_ext
    p[0, :] = p_ext
    p[-1, :] = p_ext
    p[:, 0] = p_ext
    p[:, -1] = p_ext

    bath_int = gamma_bath[1:-1, 1:-1]
    s_neg_int = s_c_neg[1:-1, 1:-1]

    for _ in range(M_pde):
        rhs_c = c[1:-1, 1:-1] + dt_sub * (bath_int * c_ext + s_neg_int)
        rhs_p = p[1:-1, 1:-1] + dt_sub * (bath_int * p_ext)
        for _ in range(K_rb):
            # Red update
            nbr_c = c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]
            c_red = (rhs_c + alpha_c * nbr_c) / denom_c
            c_int = torch.where(red_mask, c_red, c[1:-1, 1:-1])
            c = c.clone()
            c[1:-1, 1:-1] = c_int

            nbr_p = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            p_red = (rhs_p + alpha_p * nbr_p) / denom_p
            p_int = torch.where(red_mask, p_red, p[1:-1, 1:-1])
            p = p.clone()
            p[1:-1, 1:-1] = p_int

            # Black update
            nbr_c = c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]
            c_blk = (rhs_c + alpha_c * nbr_c) / denom_c
            c_int = torch.where(black_mask, c_blk, c[1:-1, 1:-1])
            c = c.clone()
            c[1:-1, 1:-1] = c_int

            nbr_p = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            p_blk = (rhs_p + alpha_p * nbr_p) / denom_p
            p_int = torch.where(black_mask, p_blk, p[1:-1, 1:-1])
            p = p.clone()
            p[1:-1, 1:-1] = p_int

    return c, p
