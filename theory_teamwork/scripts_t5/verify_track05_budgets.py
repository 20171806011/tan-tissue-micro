"""Programmatic verification of Track 5 baseline counts, Type (A) delta-P arithmetic,
Phase 1-4 composed resource budgets (3D Q-tensor, d_out scratch, Krylov advection,
4V cardiac L2-brick vs un-tiled DRAM, 2-level Patch-AMR), and GPU roofline scaling.

Strictly read-only with respect to src/tan_tissue/; writes only a JSON summary
inside theory_teamwork/scripts_t5/budget_verification_summary.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from tan_tissue.accounting import (
    A100_80GB_SPEC,
    RTX_4090_SPEC,
    compute_1m_accounting,
)
from tan_tissue.config import SimConfig
from tan_tissue.models import build_model, count_parameters


class ParametricTANCell(nn.Module):
    """Exact parametric generalization of M3TANCell for verifying delta-P arithmetic."""

    def __init__(
        self,
        d_u: int = 4,
        d_z: int = 4,
        d_out: int = 4,
        n_heads: int = 2,
        d_v: int = 2,
        h_state: int = 16,
        h_ro: int = 12,
        k_types: int = 1,
        d_emb: int = 0,
        film_state: bool = False,
        film_ro: bool = False,
        jux_channels: int = 0,
        d_clone: int = 0,
        extra_global_params: int = 0,
    ) -> None:
        super().__init__()
        d_c = n_heads * d_v
        self.eps_raw = nn.Parameter(torch.full((d_u,), -2.0))
        self.q_projs = nn.ModuleList([nn.Linear(d_z + d_u, 1) for _ in range(n_heads)])
        self.k_projs = nn.ModuleList([nn.Linear(d_u, 1) for _ in range(n_heads)])
        self.v_projs = nn.ModuleList([nn.Linear(d_u, d_v) for _ in range(n_heads)])
        self.gamma_raw = nn.Parameter(torch.zeros(n_heads))
        self.W_s = nn.Linear(d_u, d_c, bias=False)
        d_e = d_u + 2 * d_c + d_z
        self.state_mlp = nn.Sequential(
            nn.Linear(d_e, h_state),
            nn.Tanh(),
            nn.Linear(h_state, d_z),
            nn.Tanh(),
        )
        self.alpha_z_raw = nn.Parameter(torch.zeros(d_z))
        self.lambda_raw = nn.Parameter(torch.full((d_z,), -0.5))
        self.readout_mlp = nn.Sequential(
            nn.Linear(d_z + d_u, h_ro),
            nn.Tanh(),
            nn.Linear(h_ro, d_out),
        )
        if k_types > 1 and d_emb > 0:
            self.type_emb = nn.Embedding(k_types, d_emb)
        if d_clone > 0 and d_emb > 0:
            self.clone_proj = nn.Linear(d_clone, d_emb, bias=False)
        if d_emb > 0 and film_state:
            self.film_state_proj = nn.Linear(d_emb, 2 * h_state)
        if d_emb > 0 and film_ro:
            self.film_ro_proj = nn.Linear(d_emb, 2 * h_ro)
        if k_types > 1 and jux_channels > 0:
            self.jux_matrix = nn.Parameter(torch.zeros(k_types, k_types, jux_channels))
        if extra_global_params > 0:
            self.extra_global = nn.Parameter(torch.zeros(extra_global_params))


def analytical_tan_params(
    d_u: int = 4,
    d_z: int = 4,
    d_out: int = 4,
    n_heads: int = 2,
    d_v: int = 2,
    h_state: int = 16,
    h_ro: int = 12,
    k_types: int = 1,
    d_emb: int = 0,
    film_state: bool = False,
    film_ro: bool = False,
    jux_channels: int = 0,
    d_clone: int = 0,
    extra_global_params: int = 0,
) -> int:
    d_c = n_heads * d_v
    p_eps = d_u
    p_attn = n_heads * ((d_z + d_u + 1) + (d_u + 1) + d_v * (d_u + 1)) + n_heads
    p_ws = d_u * d_c
    d_e = d_u + 2 * d_c + d_z
    p_state = h_state * (d_e + 1) + d_z * (h_state + 1) + 2 * d_z
    p_ro = h_ro * (d_z + d_u + 1) + d_out * (h_ro + 1)
    p_extra = 0
    if k_types > 1 and d_emb > 0:
        p_extra += k_types * d_emb
    if d_clone > 0 and d_emb > 0:
        p_extra += d_clone * d_emb
    if d_emb > 0 and film_state:
        p_extra += (2 * h_state) * (d_emb + 1)
    if d_emb > 0 and film_ro:
        p_extra += (2 * h_ro) * (d_emb + 1)
    if k_types > 1 and jux_channels > 0:
        p_extra += k_types * k_types * jux_channels
    p_extra += extra_global_params
    return p_eps + p_attn + p_ws + p_state + p_ro + p_extra


def cell_bytes_3d(d_u: int, d_z: int, d_out: int, extra_cell_floats: int = 0, dim: int = 3, W: int = 5) -> float:
    """Exact per-cell bytes matching accounting.py persistent + scratch + d_out + extra floats."""
    persistent_floats = dim + d_z + W * d_u + 2  # 29 at baseline 3D
    scratch_floats = d_u + dim + 1 + d_out       # 12 at baseline 3D (d_out=4)
    return float((persistent_floats + scratch_floats + extra_cell_floats) * 4)


def project_roofline_extended(
    N: int,
    dim: int,
    G: int,
    m_diffusive_pde: int,
    m_tensor_or_static: int,
    d_u: int,
    d_z: int,
    d_out: int,
    W: int,
    p_params: int,
    extra_cell_floats: int = 0,
    csr_bytes_per_cell: float = 0.0,
    extra_flops_per_cell: float = 0.0,
    extra_dram_bytes_per_cell: float = 0.0,
    use_krylov_advection: bool = False,
    static_vel_arrays: int = 0,
    amr_fine_patches: int = 0,
    amr_patch_g: int = 32,
    M_pde: int = 4,
    K_rb: int = 12,
    r_eq: float = 0.035,
    r_cut: float = 0.055,
) -> Dict[str, Any]:
    """Modular accounting separating diffusive RB-GS/Krylov fields from non-diffusive tensor/static fields,
    properly accounting for d_out > 4, CSR neighbor graph VRAM, and optional 2-level Patch-AMR.
    """
    acc_u = compute_1m_accounting(
        N=N, dim=dim, G=G, M_pde=M_pde, K_rb=K_rb, W=W, d_u=d_u, d_z=d_z, r_eq=r_eq, r_cut=r_cut
    )
    dtype_bytes = 4

    # 1. Per-cell bytes (correctly includes d_out > 4)
    delta_dout = d_out - 4
    bytes_per_cell_state = cell_bytes_3d(d_u=d_u, d_z=d_z, d_out=d_out, extra_cell_floats=extra_cell_floats, dim=dim, W=W)
    bytes_per_cell_total = bytes_per_cell_state + csr_bytes_per_cell

    # 2. PDE & Grid arrays (separated: diffusive PDE vs non-diffusive tensor/static)
    n_grid_nodes = G ** dim
    if not use_krylov_advection:
        # Base: (9 + dim) arrays for m_diffusive_pde == 2; each extra diffusive field adds (3 + dim) arrays
        diff_arrays = (9 + dim) + (3 + dim) * max(0, m_diffusive_pde - 2)
        pde_solve_flop_scale = m_diffusive_pde / 2.0
        pde_solve_dram_scale = m_diffusive_pde / 2.0
    else:
        # Implicit steady/Krylov (BiCGSTAB / GMG) advection-diffusion:
        # Needs ~7 arrays per active advected/diffused field (u, rhs, r, r0, p, v, grad) + 3 shared
        diff_arrays = 3 + 7 * m_diffusive_pde
        # ~10 BiCGSTAB iterations (20 SpMV stencil passes + 12 dot/axpy) per macro-step vs 96 RB-GS half-sweeps
        # Wait: 48 full sweeps = 96 half-sweeps in base RB-GS; 12 BiCGSTAB iters * 2 passes = 24 full-grid passes
        # plus upwind advection stencil (+6 FLOPs/node/pass). Ratio ~0.75 * (m_diff/2) of RB-GS sweeps, or ~0.65x DRAM.
        pde_solve_flop_scale = 0.75 * (m_diffusive_pde / 2.0)
        pde_solve_dram_scale = 0.65 * (m_diffusive_pde / 2.0)

    # Non-diffusive fields (e.g. 6 ECM tensor fields, 1 static vessel mask): 2 arrays each (field + splat/decay accum)
    non_diff_arrays = 2 * m_tensor_or_static + static_vel_arrays
    total_coarse_arrays = diff_arrays + non_diff_arrays
    coarse_grid_bytes = n_grid_nodes * total_coarse_arrays * dtype_bytes

    # Optional 2-level Patch-AMR fine tiles (e.g. 256 active 32^3 tiles covering active rims)
    amr_nodes = amr_fine_patches * (amr_patch_g ** dim)
    amr_arrays = 5 * m_diffusive_pde if amr_fine_patches > 0 else 0
    amr_grid_bytes = amr_nodes * amr_arrays * dtype_bytes

    # 3. CIC & PDE FLOPs / DRAM (only diffusive + dynamic tensor fields splat/gather; static mask doesn't splat)
    m_active_cic = m_diffusive_pde + m_tensor_or_static
    cic_scale = m_active_cic / 2.0
    flops_tan = acc_u["flops"]["tan_cell"] * (p_params / 578.0) + float(N) * extra_flops_per_cell
    flops_pde_coarse = acc_u["flops"]["pde_rb_gs"] * pde_solve_flop_scale + float(n_grid_nodes) * float(m_tensor_or_static) * 6.0
    flops_pde_amr = (
        float(amr_nodes) * float(m_diffusive_pde) * float(M_pde * K_rb * 2 * ((2 * dim - 1) + 8))
        if amr_fine_patches > 0
        else 0.0
    )
    flops_cic = acc_u["flops"]["cic_ops"] * cic_scale
    total_flops = (
        acc_u["flops"]["cell_list"]
        + acc_u["flops"]["mechanics"]
        + flops_cic
        + flops_tan
        + flops_pde_coarse
        + flops_pde_amr
        + acc_u["flops"]["state_update"]
    )

    dram_pde_coarse = acc_u["dram_bytes_per_step"]["pde_rb_gs"] * pde_solve_dram_scale + float(n_grid_nodes) * float(m_tensor_or_static) * (3.0 * dtype_bytes)
    dram_pde_amr = (
        float(amr_nodes) * float(m_diffusive_pde) * float(M_pde * K_rb) * (2.5 * dtype_bytes)
        if amr_fine_patches > 0
        else 0.0
    )
    dram_cic = acc_u["dram_bytes_per_step"]["cic_ops"] * cic_scale
    # Correct tan_cell & state_update DRAM for delta_dout + extra_cell_floats
    dram_tan = (
        acc_u["dram_bytes_per_step"]["tan_cell"]
        + float(N) * ((delta_dout + 2 * extra_cell_floats) * dtype_bytes + extra_dram_bytes_per_cell)
    )
    total_dram = (
        acc_u["dram_bytes_per_step"]["binning"]
        + acc_u["dram_bytes_per_step"]["mechanics"]
        + dram_cic
        + dram_tan
        + dram_pde_coarse
        + dram_pde_amr
        + acc_u["dram_bytes_per_step"]["state_update"]
    )

    def _ms(spec):
        t_comp = total_flops / (spec.peak_fp32_tflops * 1e12)
        t_mem = total_dram / (spec.bandwidth_tb_s * 1e12)
        return max(t_comp, t_mem) * 1e3

    particle_bytes = N * bytes_per_cell_total
    cell_list_bytes = acc_u["memory_bytes"]["cell_list"]
    total_vram_bytes = particle_bytes + cell_list_bytes + coarse_grid_bytes + amr_grid_bytes + p_params * dtype_bytes

    return {
        "N": N,
        "dim": dim,
        "G": G,
        "M_diffusive": m_diffusive_pde,
        "M_tensor_or_static": m_tensor_or_static,
        "M_fields_total": m_diffusive_pde + m_tensor_or_static,
        "P_params": p_params,
        "bytes_per_cell_state": bytes_per_cell_state,
        "csr_bytes_per_cell": csr_bytes_per_cell,
        "bytes_per_cell_total": bytes_per_cell_total,
        "coarse_grid_arrays": total_coarse_arrays,
        "coarse_grid_mb": coarse_grid_bytes / (1024.0 ** 2),
        "amr_fine_patches": amr_fine_patches,
        "amr_grid_mb": amr_grid_bytes / (1024.0 ** 2),
        "total_vram_mb": total_vram_bytes / (1024.0 ** 2),
        "total_vram_gb": total_vram_bytes / (1024.0 ** 3),
        "total_gflops": total_flops / 1e9,
        "total_dram_gb": total_dram / 1e9,
        "rtx4090_ms_per_step": _ms(RTX_4090_SPEC),
        "a100_ms_per_step": _ms(A100_80GB_SPEC),
    }


def main() -> None:
    # 1. Baseline models
    expected_counts = {"M0": 588, "M1": 68360, "M2": 578, "M3": 578}
    actual_counts = {name: count_parameters(build_model(name)) for name in expected_counts}
    assert actual_counts == expected_counts

    assert count_parameters(ParametricTANCell()) == 578
    assert analytical_tan_params() == 578

    # 2. Accounting baseline
    acc_1m = compute_1m_accounting(1_000_000)
    assert acc_1m["2d"]["bytes_per_cell"] == 156.0
    assert acc_1m["3d"]["bytes_per_cell"] == 164.0
    assert cell_bytes_3d(4, 4, 4, 0, dim=3, W=5) == 164.0
    assert cell_bytes_3d(4, 4, 4, 0, dim=2, W=5) == 156.0

    # 3. Section 2 standalone Type (A) extensions (delta-P and 3D delta-B/cell)
    extensions = {
        "G1_3D_Geometry": (dict(d_u=4, d_z=4, d_out=4), 0, 0.0),  # +8 B/cell vs 2D (156 -> 164)
        "G2_CellAuto_PK": (dict(d_u=5, d_z=4, d_out=6), 1, 0.0),  # +24 (du) + 8 (dout) + 4 (p_int) = +36 B
        "Mode1_ECM_Stress_3D": (dict(d_u=6, d_z=4, d_out=6), 0, 0.0),  # +48 (du) + 8 (dout) = +56 B
        "Mode2_Vasc_Advect_VEGF": (dict(d_u=5, d_z=4, d_out=5), 0, 0.0),  # +24 (du) + 4 (dout) = +28 B
        "Mode3_Clonal_FiLM_Carrier": (dict(d_u=4, d_z=4, d_out=4, d_emb=8, d_clone=2, film_ro=True), 2, 0.0),  # +8 B
        "Mode4_Immune_Chemokine_4Types": (dict(d_u=7, d_z=4, d_out=6, k_types=4, d_emb=8, film_state=True, film_ro=True, jux_channels=2), 1, 0.0),  # +72 (du+3) + 8 (dout+2) + 4 (type) = +84 B
        "Mode5_Systemic_PK_ODE": (dict(d_u=4, d_z=4, d_out=4, extra_global_params=12), 0, 0.0),  # 0 B
        "Mode6_Cardiac_4V_BOCF_CSR": (dict(d_u=6, d_z=5, d_out=5, extra_global_params=8), 4, 192.0),  # +72 B state + 192 B CSR = +264 B
        "Mode7_Epigenetic_SASP": (dict(d_u=5, d_z=5, d_out=5, extra_global_params=4), 1, 0.0),  # +24 (du) + 4 (dz) + 4 (dout) + 4 (s_epi) = +36 B
        "Mode8_Warburg_Acid_StoichLock": (dict(d_u=5, d_z=4, d_out=4), 0, 0.0),  # +24 (du) + 0 (dout locked) = +24 B
        "Mode9_Polarity_Lumen_3D": (dict(d_u=5, d_z=4, d_out=5, extra_global_params=2), 3, 0.0),  # +24 + 4 + 12 (p_vec 3D) = +40 B
    }

    ext_report: Dict[str, Any] = {}
    for name, (kw, ex_floats, csr_b) in extensions.items():
        mod_p = count_parameters(ParametricTANCell(**kw))
        ana_p = analytical_tan_params(**kw)
        assert mod_p == ana_p
        b_tot = cell_bytes_3d(kw["d_u"], kw["d_z"], kw["d_out"], extra_cell_floats=ex_floats, dim=3, W=5) + csr_b
        delta_b = 8.0 if name == "G1_3D_Geometry" else (b_tot - 164.0)
        ext_report[name] = {
            "P_total": mod_p,
            "delta_P": mod_p - 578,
            "delta_B_per_cell_3d": delta_b,
            "cell_state_bytes": b_tot - csr_b,
            "csr_bytes_per_cell": csr_b,
            "within_300_2000": 300 <= mod_p <= 2000,
        }

    # 4. Section 4 Cumulative Phases 1-4 (N = 1,000,000)
    p_base_spec = dict(d_u=4, d_z=4, d_out=4)
    # Phase 1a (2026): 3D MCTS (c, p) + Cell-Auto PK (G1 + G2)
    p1a_spec = dict(d_u=5, d_z=4, d_out=6)
    # Phase 1b (2026 D2 O2 x Glc x pH): + Glc + h_acid (stoich locked)
    p1b_spec = dict(d_u=7, d_z=4, d_out=6)
    # Phase 2 (2027 Immune-TME): Phase 1b + Mode 1 (ECM) + Mode 4 (4-type + chemokine) + Mode 3 (Clonal)
    p2_spec = dict(
        d_u=7 + 2 + 3,    # 12: [O2, Glc, p, rho_loc, |grad|, p_int, h_acid, rho_ecm, sigma_comp, jux_stim, jux_inhib, chemok]
        d_z=4,
        d_out=6 + 2 + 2,  # 10: [V_max, r_prol, r_death, chi, V_p, k_eff, r_mmp, chi_duro, lig_expr, r_kill]
        k_types=4,
        d_emb=8,
        d_clone=2,
        film_state=True,
        film_ro=True,
        jux_channels=2,
    )
    # Phase 3a (2028 Liver Lobule + Systemic PK): Phase 2 + Mode 2 (Vasc/VEGF) + Mode 5 (Sys PK) + Mode 7 (Epi/SASP)
    p3a_spec = dict(
        d_u=12 + 2,   # 14: + vegf_i, sasp_i
        d_z=4 + 1,    # 5: + s_epi
        d_out=10 + 2, # 12: + s_vegf, s_sasp
        k_types=4,
        d_emb=8,
        d_clone=2,
        film_state=True,
        film_ro=True,
        jux_channels=2,
        extra_global_params=12 + 4,
    )
    # Phase 3b (2028 Cardiac 4V BOCF + ECM): 2 types (CM + Fibroblast), 4V ionic state, myofibril CSR
    p3b_spec = dict(
        d_u=4 + 2 + 2,  # 8: [c, p, rho_loc, |grad|, rho_ecm, sigma_comp, APD90, Ca_peak]
        d_z=4 + 1,      # 5: + remodeling state
        d_out=4 + 2 + 1, # 7: + r_mmp, chi_duro, g_gap_mod
        k_types=2,
        d_emb=4,
        film_state=True,
        film_ro=True,
        jux_channels=1,
        extra_global_params=8,  # 4V BOCF ionic coupling
    )
    # Phase 4 (2029 Modular 10^6 Verifier w/ 2-level Patch-AMR): 5 types, d_emb=8
    p4_spec = dict(
        d_u=14,
        d_z=5,
        d_out=12,
        k_types=5,
        d_emb=8,
        d_clone=2,
        film_state=True,
        film_ro=True,
        jux_channels=2,
        extra_global_params=16,
    )
    # Flagged Unpartitioned Superset (K=8, d_emb=16 -> crosses 2,000!)
    p4_flag_spec = dict(
        d_u=16,
        d_z=6,
        d_out=13,
        k_types=8,
        d_emb=16,
        d_clone=2,
        film_state=True,
        film_ro=True,
        jux_channels=2,
        extra_global_params=24,
    )

    # Cardiac burst FLOPs & DRAM:
    # 2,000 ms (2-3 beats) @ dt_elec=0.05 ms => 40,000 substeps!
    # Per substep per cell: ~24 CSR neighbors * 3 FLOPs + 38 FLOPs (4V BOCF ionic) = 110 FLOPs => 4.40e6 FLOPs/cell => 4,400 GFLOPs!
    # Un-tiled DRAM: 40,000 * (24*8 B CSR + 16 B state) = 8.32 MB/cell => 8,320 GB/step!
    # L2-brick tiled (16 bricks of ~62.5k cells = 13 MB/brick < 40/72 MB L2, halo sync every 20 substeps):
    #   CSR + state loaded once per 2000 substeps? Even reloading brick 20 times (every 100 ms) + halo sync = ~20 * 208 B = 4,160 B/cell => ~4.16 GB/step extra DRAM!
    cardiac_burst_flops_per_cell = 40_000.0 * 110.0  # 4,400,000 FLOPs/cell = 4.4 TFLOPs at N=1e6
    cardiac_untiled_dram_per_cell = 40_000.0 * 208.0 # 8.32 MB/cell
    cardiac_l2brick_dram_per_cell = 20.0 * 208.0     # 4,160 B/cell (brick reload every 2000 substeps / 100 ms)

    phase_defs = {
        "Phase0_Baseline_2D_G2024": dict(spec=p_base_spec, dim=2, G=2024, m_diff=2, m_tens=0, ex_fl=0, csr=0.0, ex_flops=0.0, ex_dram=0.0, krylov=False, vel=0, amr=0),
        "Phase0_Baseline_3D_G128": dict(spec=p_base_spec, dim=3, G=128, m_diff=2, m_tens=0, ex_fl=0, csr=0.0, ex_flops=0.0, ex_dram=0.0, krylov=False, vel=0, amr=0),
        "Phase1a_2026_MCTS_3D": dict(spec=p1a_spec, dim=3, G=128, m_diff=2, m_tens=0, ex_fl=1, csr=0.0, ex_flops=10.0, ex_dram=0.0, krylov=False, vel=0, amr=0),
        "Phase1b_2026_O2_Glc_pH_3D": dict(spec=p1b_spec, dim=3, G=128, m_diff=4, m_tens=0, ex_fl=1, csr=0.0, ex_flops=25.0, ex_dram=0.0, krylov=False, vel=0, amr=0),
        # Phase 2: 5 diffusive (O2, Glc, p, h_acid, chemok) + 6 3D ECM Q-tensor (rho_ecm + 5 Q_ij) = 11 fields; ex_fl: p_int(1) + type(1) + clone(2) = 4
        "Phase2_2027_ImmuneTME_3D": dict(spec=p2_spec, dim=3, G=128, m_diff=5, m_tens=6, ex_fl=4, csr=0.0, ex_flops=180.0, ex_dram=0.0, krylov=False, vel=0, amr=0),
        # Phase 3a: 7 diffusive (O2, Glc, p, h_acid, chemok, vegf, sasp) + 7 non-diff (6 ECM + 1 Phi_ves) + 3 static vel = 14 fields; Krylov solver; ex_fl: 4 + s_epi(1) = 5
        "Phase3a_2028_Liver_Krylov_3D": dict(spec=p3a_spec, dim=3, G=128, m_diff=7, m_tens=7, ex_fl=5, csr=0.0, ex_flops=220.0, ex_dram=0.0, krylov=True, vel=3, amr=0),
        # Phase 3b (L2-Brick Tiled): 2 diffusive + 6 ECM Q-tensor = 8 fields; ex_fl: 4V BOCF (4) + type(1) = 5; CSR = 192 B/cell
        "Phase3b_2028_Cardiac_L2Brick_3D": dict(spec=p3b_spec, dim=3, G=128, m_diff=2, m_tens=6, ex_fl=5, csr=192.0, ex_flops=cardiac_burst_flops_per_cell, ex_dram=cardiac_l2brick_dram_per_cell, krylov=False, vel=0, amr=0),
        # Phase 3b (Un-tiled DRAM reference)
        "Phase3b_2028_Cardiac_Untiled_3D": dict(spec=p3b_spec, dim=3, G=128, m_diff=2, m_tens=6, ex_fl=5, csr=192.0, ex_flops=cardiac_burst_flops_per_cell, ex_dram=cardiac_untiled_dram_per_cell, krylov=False, vel=0, amr=0),
        # Phase 4: Modular Verifier w/ 256 active 32^3 AMR fine tiles (dx_fine ~ 1.1 r_eq)
        "Phase4_2029_Verifier_AMR_3D": dict(spec=p4_spec, dim=3, G=128, m_diff=7, m_tens=7, ex_fl=5, csr=0.0, ex_flops=260.0, ex_dram=0.0, krylov=True, vel=3, amr=256),
        # Unpartitioned Superset Flag (> 2,000 params)
        "Phase4_Flag_Unpartitioned_d16": dict(spec=p4_flag_spec, dim=3, G=128, m_diff=8, m_tens=7, ex_fl=9, csr=192.0, ex_flops=cardiac_burst_flops_per_cell, ex_dram=cardiac_l2brick_dram_per_cell, krylov=True, vel=3, amr=256),
    }

    phase_report: Dict[str, Any] = {}
    for pname, d in phase_defs.items():
        pspec = d["spec"]
        p_tot = count_parameters(ParametricTANCell(**pspec))
        assert p_tot == analytical_tan_params(**pspec)
        proj = project_roofline_extended(
            N=1_000_000,
            dim=d["dim"],
            G=d["G"],
            m_diffusive_pde=d["m_diff"],
            m_tensor_or_static=d["m_tens"],
            d_u=pspec["d_u"],
            d_z=pspec["d_z"],
            d_out=pspec["d_out"],
            W=5,
            p_params=p_tot,
            extra_cell_floats=d["ex_fl"],
            csr_bytes_per_cell=d["csr"],
            extra_flops_per_cell=d["ex_flops"],
            extra_dram_bytes_per_cell=d["ex_dram"],
            use_krylov_advection=d["krylov"],
            static_vel_arrays=d["vel"],
            amr_fine_patches=d["amr"],
        )
        proj["within_300_2000"] = 300 <= p_tot <= 2000
        proj["exceeds_2000_flag"] = p_tot > 2000
        phase_report[pname] = proj

    # 5. Stiffness, CFL, O(N^2) vs O(N) & scale checks
    diagnostics = {
        "cardiac_12h_vs_0p05ms": (12.0 * 3600.0) / 0.00005,
        "cardiac_12h_vs_0p2ms": (12.0 * 3600.0) / 0.0002,
        "liver_advective_cfl_6h_4sub": (300.0 * 5400.0) / 20.0,
        "browning_ic10000_3d_cells_R450_r10p45": (0.64 * (450.0 ** 3)) / (10.45 ** 3),
        "browning_ic10000_On2_disp_gb": (51100 ** 2) * 3 * 4 / (1024.0 ** 3),
        "d4_r0p020_rho_m_2d": 2.0 / (math.sqrt(3.0) * (0.020 ** 2)),
        "d4_gamma_bath_unscaled": 20.0 * math.exp(-(2.0 / (math.sqrt(3.0) * (0.020 ** 2))) / 120.0),
        "3d_G128_dx": 20.0 / 127.0,
        "3d_G572_dense_2fields_gb": (572 ** 3) * 12 * 4 / (1024.0 ** 3),
        "3d_G572_dense_7diff_gb": (572 ** 3) * 42 * 4 / (1024.0 ** 3),
    }

    summary = {
        "baseline_models": actual_counts,
        "section2_extensions": ext_report,
        "section4_composed_phases": phase_report,
        "diagnostics": diagnostics,
    }

    out_path = Path(__file__).resolve().parent / "budget_verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nALL ASSERTIONS PASSED (exit code 0).")


if __name__ == "__main__":
    main()
