"""Exact Analytical Arithmetic, Memory, Bandwidth & Roofline Accounting for N=10^6 Tissue Simulation.

Provides deterministic analytical cost models for the 2D (default G=2024^2) and
3D (default G=128^3, 27-bin neighbor stencil) TAN-Cell + Cell-List + Patankar-IMEX
RB-GS PDE pipeline at N = 1,000,000 agents (and general N).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class HardwareSpec:
    """Reference GPU hardware specification for roofline throughput projections."""

    name: str
    peak_fp32_tflops: float
    peak_fp16_tflops: float
    bandwidth_tb_s: float

    @property
    def ridge_point_fp32(self) -> float:
        return (self.peak_fp32_tflops * 1e12) / (self.bandwidth_tb_s * 1e12)


A100_80GB_SPEC = HardwareSpec(
    name="NVIDIA A100-80GB SXM",
    peak_fp32_tflops=19.5,
    peak_fp16_tflops=312.0,
    bandwidth_tb_s=2.0,
)

RTX_4090_SPEC = HardwareSpec(
    name="NVIDIA RTX 4090",
    peak_fp32_tflops=82.6,
    peak_fp16_tflops=165.2,
    bandwidth_tb_s=1.01,
)


def default_grid_size(N: int, dim: int = 2) -> int:
    """Match SPEC.md grid scaling: 2D G=round(64*sqrt(N/1000)) (=2024 at N=1e6), 3D G=128 at N=1e6."""
    if dim == 2:
        return max(16, int(round(64.0 * math.sqrt(N / 1000.0))))
    if dim == 3:
        return max(16, int(round(12.8 * (N / 1000.0) ** (1.0 / 3.0))))
    raise ValueError(f"Unsupported spatial dimension dim={dim}; expected 2 or 3.")


def default_domain_half_width(N: int, dim: int = 2) -> float:
    """Match SPEC.md domain scaling: 2D L=sqrt(N/1000), 3D L=(N/1000)^(1/3)."""
    if dim == 2:
        return math.sqrt(N / 1000.0)
    if dim == 3:
        return (N / 1000.0) ** (1.0 / 3.0)
    raise ValueError(f"Unsupported spatial dimension dim={dim}; expected 2 or 3.")


def _project_roofline(
    N: int,
    total_flops: float,
    total_dram_bytes: float,
    spec: HardwareSpec,
) -> Dict[str, Any]:
    peak_flops_s = spec.peak_fp32_tflops * 1e12
    peak_bw_s = spec.bandwidth_tb_s * 1e12
    compute_time_s = total_flops / peak_flops_s
    memory_time_s = total_dram_bytes / peak_bw_s
    step_time_s = max(compute_time_s, memory_time_s)
    bottleneck = "memory_bandwidth" if memory_time_s >= compute_time_s else "compute"
    achieved_tflops = (total_flops / step_time_s) / 1e12
    achieved_bw_tb_s = (total_dram_bytes / step_time_s) / 1e12
    return {
        "hardware": spec.name,
        "peak_tflops_fp32": spec.peak_fp32_tflops,
        "peak_tflops_fp16": spec.peak_fp16_tflops,
        "bandwidth_gbs": spec.bandwidth_tb_s * 1000.0,
        "bandwidth_tb_s": spec.bandwidth_tb_s,
        "ridge_point_flops_per_byte": spec.ridge_point_fp32,
        "compute_bound_ms": compute_time_s * 1e3,
        "memory_bound_ms": memory_time_s * 1e3,
        "step_ms": step_time_s * 1e3,
        "steps_per_sec": 1.0 / step_time_s,
        "cell_steps_per_sec": float(N) / step_time_s,
        "achieved_fp32_tflops": achieved_tflops,
        "achieved_bandwidth_tb_s": achieved_bw_tb_s,
        "bottleneck": bottleneck,
    }


def _compute_single_dim_accounting(
    N: int,
    dim: int,
    G: Optional[int] = None,
    L: Optional[float] = None,
    r_eq: float = 0.035,
    r_cut: float = 0.055,
    M_pde: int = 4,
    K_rb: int = 12,
    W: int = 5,
    d_u: int = 4,
    d_z: int = 4,
    dtype_bytes: int = 4,
    pde_tiled_substeps: bool = False,
) -> Dict[str, Any]:
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if N <= 0:
        raise ValueError(f"N must be positive, got {N}")

    G_eff = int(G) if G is not None else default_grid_size(N, dim=dim)
    L_eff = float(L) if L is not None else default_domain_half_width(N, dim=dim)
    n_grid_nodes = G_eff ** dim
    n_stencil_bins = 3 ** dim  # 9 in 2D, 27 in 3D
    n_cic_corners = 2 ** dim   # 4 in 2D, 8 in 3D

    bins_per_axis = max(1, int(math.ceil((2.0 * L_eff) / r_cut)))
    n_bins = bins_per_axis ** dim

    if dim == 2:
        confluent_density = 2.0 / (math.sqrt(3.0) * (r_eq ** 2))
        bin_measure = r_cut ** 2
        sphere_measure = math.pi * (r_cut ** 2)
    else:
        confluent_density = math.sqrt(2.0) / (r_eq ** 3)
        bin_measure = r_cut ** 3
        sphere_measure = (4.0 / 3.0) * math.pi * (r_cut ** 3)

    cells_per_occupied_bin = confluent_density * bin_measure
    avg_candidates_per_cell = n_stencil_bins * cells_per_occupied_bin
    avg_neighbors_per_cell = confluent_density * sphere_measure

    # 1. Exact FLOPs per macro-step
    flops_cell_list = float(N) * (5 * dim) + float(n_bins)

    # (b) 3^dim Neighbor Stencil Mechanics & rho_loc
    # Distance check per candidate: dx_k (dim), sq + sum (2*dim), sqrt(r2+eps)+1e-8 & cmp (6) => 3*dim + 6 FLOPs
    flops_per_candidate = 3 * dim + 6
    flops_per_neighbor = 20 + 2 * dim
    flops_mechanics = float(N) * (
        avg_candidates_per_cell * flops_per_candidate
        + avg_neighbors_per_cell * flops_per_neighbor
        + 6.0
    )

    flops_grid_grad = float(n_grid_nodes) * (2 * dim)
    flops_cic_per_cell = (
        5 * dim
        + n_cic_corners * dim
        + (2 + dim) * (2 * n_cic_corners)
        + (2 * dim + 2)
        + 10
        + 3 * (2 * n_cic_corners)
    )
    flops_cic = flops_grid_grad + float(N) * flops_cic_per_cell

    # TAN-Cell (578 params) exact per-cell FLOP breakdown
    flops_tan_surprise = W * d_u + 3 * d_u                     # 32
    flops_tan_attention = 32 + 80 + 160 + 30 + 90 + 40        # 432
    flops_tan_gate = 32 + 20 + 4                              # 56
    flops_tan_ode = 608 + 152 + 20                            # 780
    flops_tan_readout = 264 + 100 + 24                        # 388
    flops_tan_per_cell = (
        flops_tan_surprise
        + flops_tan_attention
        + flops_tan_gate
        + flops_tan_ode
        + flops_tan_readout
    )  # 1,688 FLOPs/cell
    flops_tan_cell = float(N) * flops_tan_per_cell

    flops_pde_bath = float(n_grid_nodes) * 8.0
    flops_per_pde_node_sweep = (2 * dim - 1) + 8  # 11 in 2D, 13 in 3D
    n_sweeps_total = M_pde * K_rb
    flops_pde = flops_pde_bath + float(n_grid_nodes) * 2.0 * float(n_sweeps_total) * flops_per_pde_node_sweep

    flops_state_update = float(N) * (6 * dim + 18)

    total_flops = (
        flops_cell_list
        + flops_mechanics
        + flops_cic
        + flops_tan_cell
        + flops_pde
        + flops_state_update
    )

    # 2. Memory footprint (bytes)
    persistent_floats_per_cell = dim + d_z + W * d_u + 2  # 28 (2D), 29 (3D)
    persistent_bytes_per_cell = persistent_floats_per_cell * dtype_bytes  # 112 B (2D), 116 B (3D)
    scratch_floats_per_cell = d_u + dim + 1 + 4  # 11 (2D), 12 (3D)
    scratch_bytes_per_cell = scratch_floats_per_cell * dtype_bytes  # 44 B (2D), 48 B (3D)
    total_bytes_per_cell = persistent_bytes_per_cell + scratch_bytes_per_cell  # 156 B (2D), 164 B (3D)

    particle_bytes = float(N * total_bytes_per_cell)
    cell_list_bytes = float((2 * N + 2 * n_bins + 1) * 4)
    n_grid_arrays = 9 + dim  # 11 in 2D, 12 in 3D
    pde_grid_bytes = float(n_grid_nodes * n_grid_arrays * dtype_bytes)
    model_weights_bytes = float(578 * dtype_bytes)
    total_memory_bytes = particle_bytes + cell_list_bytes + pde_grid_bytes + model_weights_bytes

    # 3. Global DRAM bandwidth per step (bytes) & arithmetic intensity
    dram_binning = float(N * (dim * dtype_bytes + 28) + n_bins * 12)
    dram_mechanics = float(N * (3 * (dim + 1) * dtype_bytes + 16))
    dram_grid_grad = float(n_grid_nodes * (1 + dim) * dtype_bytes)
    dram_cic_particles = float(N * ((dim + 2 + d_u + 3 * n_cic_corners) * dtype_bytes))
    dram_cic = dram_grid_grad + dram_cic_particles
    dram_tan_cell = float(N * (2 * (d_z + W * d_u) + d_u + 4) * dtype_bytes)

    dram_pde_bath = float(n_grid_nodes * 2 * dtype_bytes)
    if pde_tiled_substeps:
        dram_pde_sweeps = float(M_pde * 2 * n_grid_nodes * (4 * dtype_bytes))
    else:
        dram_pde_sweeps = float(n_sweeps_total) * 2.0 * float(n_grid_nodes) * (2.5 * dtype_bytes)
    dram_pde = dram_pde_bath + dram_pde_sweeps

    dram_state_update = float(N * (2 * (dim + 2) + 2 * dim + 4) * dtype_bytes)
    total_dram_bytes = (
        dram_binning
        + dram_mechanics
        + dram_cic
        + dram_tan_cell
        + dram_pde
        + dram_state_update
    )
    arithmetic_intensity = total_flops / total_dram_bytes

    rtx4090_proj = _project_roofline(N, total_flops, total_dram_bytes, RTX_4090_SPEC)
    a100_proj = _project_roofline(N, total_flops, total_dram_bytes, A100_80GB_SPEC)

    return {
        "N": int(N),
        "dim": int(dim),
        "G": int(G_eff),
        "grid_points": int(n_grid_nodes),
        "neighbor_bins": int(n_stencil_bins),
        "L": float(L_eff),
        "dx": float((2.0 * L_eff) / (G_eff - 1)),
        "config": {
            "N": int(N),
            "dim": int(dim),
            "G": int(G_eff),
            "grid_points": int(n_grid_nodes),
            "neighbor_bins": int(n_stencil_bins),
            "L": float(L_eff),
            "dx": float((2.0 * L_eff) / (G_eff - 1)),
            "r_eq": r_eq,
            "r_cut": r_cut,
            "n_bins_total": n_bins,
            "M_pde": M_pde,
            "K_rb": K_rb,
            "W": W,
            "d_u": d_u,
            "d_z": d_z,
            "tan_cell_params": 578,
            "dtype_bytes": dtype_bytes,
            "pde_tiled_substeps": pde_tiled_substeps,
            "avg_candidates_per_cell": avg_candidates_per_cell,
            "avg_neighbors_per_cell": avg_neighbors_per_cell,
        },
        "flops_per_step": total_flops,
        "flops": {
            "cell_list": flops_cell_list,
            "mechanics": flops_mechanics,
            "cic_ops": flops_cic,
            "tan_cell": flops_tan_cell,
            "tan_cell_per_cell": float(flops_tan_per_cell),
            "tan_cell_breakdown_per_cell": {
                "stage1_surprise": flops_tan_surprise,
                "p1a_metric_attention": flops_tan_attention,
                "surprise_gate_injection": flops_tan_gate,
                "dissipative_ode": flops_tan_ode,
                "physics_readout": flops_tan_readout,
            },
            "pde_rb_gs": flops_pde,
            "state_update": flops_state_update,
            "total_per_step": total_flops,
            "total_gflops": total_flops / 1e9,
        },
        "bytes_per_cell": float(total_bytes_per_cell),
        "grid_memory_bytes": pde_grid_bytes,
        "total_memory_bytes": total_memory_bytes,
        "memory_bytes": {
            "particles": particle_bytes,
            "persistent_bytes_per_cell": float(persistent_bytes_per_cell),
            "scratch_bytes_per_cell": float(scratch_bytes_per_cell),
            "bytes_per_cell": float(total_bytes_per_cell),
            "cell_list": cell_list_bytes,
            "pde_grids": pde_grid_bytes,
            "model_weights": model_weights_bytes,
            "total_bytes": total_memory_bytes,
            "total_mb": total_memory_bytes / (1024.0 ** 2),
            "total_gb": total_memory_bytes / (1024.0 ** 3),
        },
        "dram_bytes_per_step": {
            "binning": dram_binning,
            "mechanics": dram_mechanics,
            "cic_ops": dram_cic,
            "tan_cell": dram_tan_cell,
            "pde_rb_gs": dram_pde,
            "state_update": dram_state_update,
            "total_bytes": total_dram_bytes,
            "total_gb": total_dram_bytes / 1e9,
        },
        "arithmetic_intensity": arithmetic_intensity,
        "roofline": {
            "rtx_4090": rtx4090_proj,
            "a100_80gb": a100_proj,
        },
    }


def compute_1m_accounting(
    N: int = 1_000_000,
    dim: Optional[int] = None,
    G: Optional[int] = None,
    L: Optional[float] = None,
    r_eq: float = 0.035,
    r_cut: float = 0.055,
    M_pde: int = 4,
    K_rb: int = 12,
    W: int = 5,
    d_u: int = 4,
    d_z: int = 4,
    dtype_bytes: int = 4,
    pde_tiled_substeps: bool = False,
) -> Dict[str, Any]:
    """Compute exact analytical per-step FLOPs, memory footprint, DRAM traffic, and roofline projections.

    When `dim is None` (default), returns `{"N": N, "2d": <2d_report>, "3d": <3d_report>}` covering
    both 2D (`G=2024^2` at `N=1e6`) and 3D (`G=128^3`, 27-bin neighbor stencil at `N=1e6`).
    When `dim in (2, 3)`, returns the single-dimension report directly.
    """
    if dim is None:
        return {
            "N": int(N),
            "2d": _compute_single_dim_accounting(
                N=N,
                dim=2,
                G=G,
                L=L,
                r_eq=r_eq,
                r_cut=r_cut,
                M_pde=M_pde,
                K_rb=K_rb,
                W=W,
                d_u=d_u,
                d_z=d_z,
                dtype_bytes=dtype_bytes,
                pde_tiled_substeps=pde_tiled_substeps,
            ),
            "3d": _compute_single_dim_accounting(
                N=N,
                dim=3,
                G=G,
                L=L,
                r_eq=r_eq,
                r_cut=r_cut,
                M_pde=M_pde,
                K_rb=K_rb,
                W=W,
                d_u=d_u,
                d_z=d_z,
                dtype_bytes=dtype_bytes,
                pde_tiled_substeps=pde_tiled_substeps,
            ),
        }

    return _compute_single_dim_accounting(
        N=N,
        dim=dim,
        G=G,
        L=L,
        r_eq=r_eq,
        r_cut=r_cut,
        M_pde=M_pde,
        K_rb=K_rb,
        W=W,
        d_u=d_u,
        d_z=d_z,
        dtype_bytes=dtype_bytes,
        pde_tiled_substeps=pde_tiled_substeps,
    )
