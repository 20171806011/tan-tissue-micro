"""Black-box acceptance tests for GPU-ready tile reference kernel (`torch_tile_tan_step`),
Triton availability flag, and N=1,000,000 arithmetic/memory/roofline accounting.
"""

from __future__ import annotations

import math
import torch
import pytest

from tan_tissue.models import M3TANCell
from tan_tissue.gpu_kernels import TRITON_AVAILABLE, torch_tile_tan_step
from tan_tissue.accounting import compute_1m_accounting


def test_triton_available_flag_type():
    assert isinstance(TRITON_AVAILABLE, bool)


@pytest.mark.parametrize("batch_size,tile_size", [(17, 8), (100, 32), (257, 64)])
def test_torch_tile_tan_step_matches_m3_forward_step(batch_size: int, tile_size: int):
    torch.manual_seed(2026)
    model = M3TANCell()
    model.eval()

    u = torch.randn((batch_size, 4), dtype=torch.float32)
    z = torch.randn((batch_size, 4), dtype=torch.float32) * 0.3
    H = torch.randn((batch_size, 5, 4), dtype=torch.float32)
    dt = 0.25

    with torch.no_grad():
        z_ref, H_ref, out_ref = model.forward_step(u, z, H, dt=dt)
        z_tile, H_tile, out_tile = torch_tile_tan_step(u, z, H, model, dt=dt, tile_size=tile_size)

    assert torch.allclose(z_tile, z_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(H_tile, H_ref, atol=1e-6, rtol=1e-6)
    for key in ("V_max", "r_prol", "r_death", "chi"):
        assert torch.allclose(out_tile[key], out_ref[key], atol=1e-5, rtol=1e-5)


def _check_finite_positive_tree(obj):
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)) and float(obj) > 0.0
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_finite_positive_tree(v)


def test_compute_1m_accounting_2d_and_3d_consistency():
    acc = compute_1m_accounting(N=1_000_000)
    assert isinstance(acc, dict)
    assert "2d" in acc and "3d" in acc

    for dim_key, expected_dim in (("2d", 2), ("3d", 3)):
        sub = acc[dim_key]
        assert isinstance(sub, dict)
        assert sub.get("N") == 1_000_000
        assert sub.get("dim") == expected_dim

        _check_finite_positive_tree(sub)

        # Verify core scalars and self-consistency
        assert sub["flops_per_step"] > 0.0
        assert sub["bytes_per_cell"] > 0.0
        assert sub["grid_memory_bytes"] > 0.0
        assert sub["total_memory_bytes"] > sub["grid_memory_bytes"]
        assert sub["dram_bytes_per_step"]["total_bytes"] > 0.0
        assert sub["arithmetic_intensity"] > 0.0

        # Self-consistency: flops["total_per_step"] == flops_per_step
        assert math.isclose(sub["flops"]["total_per_step"], sub["flops_per_step"], rel_tol=1e-6)
        assert math.isclose(sub["memory_bytes"]["total_bytes"], sub["total_memory_bytes"], rel_tol=1e-6)
        assert math.isclose(sub["memory_bytes"]["pde_grids"], sub["grid_memory_bytes"], rel_tol=1e-6)

        # Roofline projections present and finite
        roof = sub["roofline"]
        assert isinstance(roof, dict) and len(roof) >= 1
        for gpu_proj in roof.values():
            assert gpu_proj["step_ms"] > 0.0
            assert gpu_proj["steps_per_sec"] > 0.0
            assert gpu_proj["cell_steps_per_sec"] > 0.0

    # 3D 27-bin stencil has higher per-step FLOPs than 2D 9-bin stencil
    assert acc["3d"]["flops_per_step"] > acc["2d"]["flops_per_step"]
