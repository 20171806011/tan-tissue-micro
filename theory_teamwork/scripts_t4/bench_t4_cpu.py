"""Track 4 Local CPU Micro-Benchmark & Silicon Measurement (2D & 3D, N in {1e3, 1e4, 1e5}).

Measures actual wall-clock latency, throughput, effective GFLOP/s, sustained memory
bandwidth (via STREAM Copy/Triad probe and per-stage effective bandwidth), cache-line
locality (Morton Z-order vs linear Cell-List mechanics), and PyTorch vs Numba
fused TAN-Cell inference across P in {300, 578, 1000, 4000} and M1 (68,360 params).

Strictly isolated inside `theory_teamwork/scripts_t4/`. Does not modify `src/` or `tests/`.
"""

from __future__ import annotations

import os

# Windows OpenMP/TBB guard (must execute before importing numba/torch/numpy)
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import ctypes
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numba

if getattr(numba.config, "THREADING_LAYER", "default") == "default":
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401

        numba.config.THREADING_LAYER = "tbb"
    except Exception:
        numba.config.THREADING_LAYER = "workqueue"

import numpy as np
import psutil
import torch
from numba import njit, prange

# Ensure repo `src/` is importable regardless of current working directory
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tan_tissue.accounting import (  # noqa: E402
    compute_1m_accounting,
    default_domain_half_width,
    default_grid_size,
)
from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.gpu_kernels import torch_tile_tan_step  # noqa: E402
from tan_tissue.hard_rollout import extract_m3_numpy_weights  # noqa: E402
from tan_tissue.mechanics import compute_soft_forces  # noqa: E402
from tan_tissue.models import M1OverparamMLP, M3TANCell  # noqa: E402
from tan_tissue.pde import cic_gather as torch_cic_gather  # noqa: E402
from tan_tissue.pde import cic_gradient as torch_cic_gradient  # noqa: E402
from tan_tissue.pde import cic_splat as torch_cic_splat  # noqa: E402


GOLDEN_ANGLE_INV = 0.6180339887498949
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "bench_t4_cpu_results.json"


# ==============================================================================
# Hardware / Memory Introspection Helpers
# ==============================================================================


def _detect_cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def _get_process_rss_bytes() -> int:
    return int(psutil.Process(os.getpid()).memory_info().rss)


# ==============================================================================
# STREAM Copy & Triad DRAM Bandwidth Probe (Numba Parallel)
# ==============================================================================


@njit(parallel=True)
def _stream_copy_kernel(a: np.ndarray, b: np.ndarray) -> None:
    n = a.shape[0]
    for i in prange(n):
        b[i] = a[i]


@njit(parallel=True)
def _stream_triad_kernel(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, scalar: float
) -> None:
    n = a.shape[0]
    for i in prange(n):
        a[i] = b[i] + scalar * c[i]


def run_stream_probe(np_dtype: Any, n_elems: int = 16_777_216) -> Dict[str, float]:
    """Measure sustained DRAM bandwidth with arrays exceeding L3 cache (64 MB in FP32)."""
    a = np.ones(n_elems, dtype=np_dtype)
    b = np.full(n_elems, 2.0, dtype=np_dtype)
    c = np.full(n_elems, 3.0, dtype=np_dtype)
    scalar = np_dtype(1.5)
    elem_bytes = np.dtype(np_dtype).itemsize

    # Warmup
    _stream_copy_kernel(a, b)
    _stream_triad_kernel(a, b, c, scalar)

    copy_times = []
    triad_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _stream_copy_kernel(a, b)
        copy_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _stream_triad_kernel(a, b, c, scalar)
        triad_times.append(time.perf_counter() - t0)

    copy_bytes = 2.0 * n_elems * elem_bytes
    triad_bytes = 3.0 * n_elems * elem_bytes
    copy_min_s = min(copy_times)
    triad_min_s = min(triad_times)
    return {
        "array_elems": int(n_elems),
        "per_array_mb": float(n_elems * elem_bytes / (1024.0 ** 2)),
        "copy_gb_s": float((copy_bytes / copy_min_s) / 1e9),
        "triad_gb_s": float((triad_bytes / triad_min_s) / 1e9),
        "copy_median_gb_s": float((copy_bytes / float(np.median(copy_times))) / 1e9),
        "triad_median_gb_s": float((triad_bytes / float(np.median(triad_times))) / 1e9),
    }


# ==============================================================================
# Confluent Tissue Initialization (2D Disk & 3D Ball at ~0.85 * rho_conf)
# ==============================================================================


def init_confluent_tissue(
    N: int,
    dim: int,
    cfg: SimConfig,
    np_dtype: Any,
    seed: int = 42,
    packing_frac: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Initialize N active cells in a confluent 2D disk or 3D ball, then shuffle order.

    Shuffling after geometric placement replicates post-mitosis / post-migration
    particle memory ordering so linear vs Morton Z-order locality differences reflect
    real tissue simulations.
    """
    L = default_domain_half_width(N, dim=dim)
    rng = np.random.default_rng(seed + dim * 1000 + N)

    if dim == 2:
        rho_conf = 2.0 / (math.sqrt(3.0) * (cfg.r_eq ** 2))
        rho_target = packing_frac * rho_conf
        radius = math.sqrt(float(N) / (math.pi * rho_target))
        radius = min(radius, L - cfg.r_eq)
        idx = np.arange(N, dtype=np.float64)
        r_k = radius * np.sqrt((idx + 0.5) / float(N))
        theta_k = 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
        x = np.empty((N, 2), dtype=np.float64)
        x[:, 0] = r_k * np.cos(theta_k)
        x[:, 1] = r_k * np.sin(theta_k)
    elif dim == 3:
        rho_conf = math.sqrt(2.0) / (cfg.r_eq ** 3)
        rho_target = packing_frac * rho_conf
        radius = ((3.0 * float(N)) / (4.0 * math.pi * rho_target)) ** (1.0 / 3.0)
        radius = min(radius, L - cfg.r_eq)
        # Uniform 3D FCC lattice scaled to target packing fraction (4 sites per cubic cell of side a)
        a_fcc = (4.0 / rho_target) ** (1.0 / 3.0)
        r_pad = radius + 1.5 * a_fcc
        half_cells = int(math.ceil(r_pad / a_fcc))
        grid_1d = np.arange(-half_cells, half_cells + 1, dtype=np.float64) * a_fcc
        gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        base = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        offsets = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.5 * a_fcc, 0.5 * a_fcc],
                [0.5 * a_fcc, 0.0, 0.5 * a_fcc],
                [0.5 * a_fcc, 0.5 * a_fcc, 0.0],
            ],
            dtype=np.float64,
        )
        all_pts = (base[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        r2 = np.sum(all_pts * all_pts, axis=1)
        idx_keep = np.argpartition(r2, N - 1)[:N]
        x = all_pts[idx_keep].copy()
    else:
        raise ValueError(f"Unsupported dim={dim}")

    x += rng.normal(0.0, 0.02 * cfg.r_eq, size=(N, dim))
    bound = L - cfg.r_eq
    x = np.clip(x, -bound, bound)

    # Permute order to simulate realistic scattered agent slots
    perm = rng.permutation(N)
    x = np.ascontiguousarray(x[perm], dtype=np_dtype)
    w = np.full((N,), 0.65, dtype=np_dtype)
    d = np.zeros((N,), dtype=np_dtype)
    return x, w, d, float(L), float(radius)


# ==============================================================================
# Subsystem 1: O(N) Cell-List + Morton Z-Order Sort + 2D/3D Mechanics
# ==============================================================================


@njit(inline="always")
def _part1by1_16(v: np.uint32) -> np.uint32:
    x = v & np.uint32(0xFFFF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x00FF00FF)
    x = (x | (x << np.uint32(4))) & np.uint32(0x0F0F0F0F)
    x = (x | (x << np.uint32(2))) & np.uint32(0x33333333)
    x = (x | (x << np.uint32(1))) & np.uint32(0x55555555)
    return x


@njit(inline="always")
def _part1by2_10(v: np.uint32) -> np.uint32:
    x = v & np.uint32(0x3FF)
    x = (x | (x << np.uint32(16))) & np.uint32(0xFF0000FF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x0F00F00F)
    x = (x | (x << np.uint32(4))) & np.uint32(0xC30C30C3)
    x = (x | (x << np.uint32(2))) & np.uint32(0x49249249)
    return x


@njit
def _build_linear_csr_2d(
    x: np.ndarray,
    n: int,
    L: float,
    inv_h_bin: float,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_counts: np.ndarray,
    bin_offsets: np.ndarray,
    bin_cursor: np.ndarray,
    sorted_idx: np.ndarray,
) -> None:
    n_bins = n_bins_x * n_bins_x
    for b in range(n_bins):
        bin_counts[b] = 0
        bin_cursor[b] = 0

    for i in range(n):
        bx = int(math.floor((x[i, 0] + L) * inv_h_bin))
        by = int(math.floor((x[i, 1] + L) * inv_h_bin))
        if bx < 0:
            bx = 0
        elif bx >= n_bins_x:
            bx = n_bins_x - 1
        if by < 0:
            by = 0
        elif by >= n_bins_x:
            by = n_bins_x - 1
        b = bx * n_bins_x + by
        cell_bin[i] = b
        bin_counts[b] += 1

    acc = 0
    bin_offsets[0] = 0
    for b in range(n_bins):
        acc += bin_counts[b]
        bin_offsets[b + 1] = acc

    for i in range(n):
        b = cell_bin[i]
        pos = bin_offsets[b] + bin_cursor[b]
        bin_cursor[b] = bin_cursor[b] + 1
        sorted_idx[pos] = i


@njit
def _build_linear_csr_3d(
    x: np.ndarray,
    n: int,
    L: float,
    inv_h_bin: float,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_counts: np.ndarray,
    bin_offsets: np.ndarray,
    bin_cursor: np.ndarray,
    sorted_idx: np.ndarray,
) -> None:
    n_bins_xy = n_bins_x * n_bins_x
    n_bins = n_bins_xy * n_bins_x
    for b in range(n_bins):
        bin_counts[b] = 0
        bin_cursor[b] = 0

    for i in range(n):
        bx = int(math.floor((x[i, 0] + L) * inv_h_bin))
        by = int(math.floor((x[i, 1] + L) * inv_h_bin))
        bz = int(math.floor((x[i, 2] + L) * inv_h_bin))
        if bx < 0:
            bx = 0
        elif bx >= n_bins_x:
            bx = n_bins_x - 1
        if by < 0:
            by = 0
        elif by >= n_bins_x:
            by = n_bins_x - 1
        if bz < 0:
            bz = 0
        elif bz >= n_bins_x:
            bz = n_bins_x - 1
        b = (bx * n_bins_x + by) * n_bins_x + bz
        cell_bin[i] = b
        bin_counts[b] += 1

    acc = 0
    bin_offsets[0] = 0
    for b in range(n_bins):
        acc += bin_counts[b]
        bin_offsets[b + 1] = acc

    for i in range(n):
        b = cell_bin[i]
        pos = bin_offsets[b] + bin_cursor[b]
        bin_cursor[b] = bin_cursor[b] + 1
        sorted_idx[pos] = i


@njit(parallel=True)
def _permute_particles_soa(
    x: np.ndarray,
    m: np.ndarray,
    perm: np.ndarray,
    n: int,
    dim: int,
    x_out: np.ndarray,
    m_out: np.ndarray,
) -> None:
    for p in prange(n):
        idx = perm[p]
        m_out[p] = m[idx]
        for k in range(dim):
            x_out[p, k] = x[idx, k]


@njit
def _morton_radix_sort_and_build_bins(
    x: np.ndarray,
    m: np.ndarray,
    n: int,
    dim: int,
    L: float,
    inv_h_bin: float,
    n_bins_x: int,
    keys: np.ndarray,
    lin_bins: np.ndarray,
    perm_a: np.ndarray,
    perm_b: np.ndarray,
    keys_tmp: np.ndarray,
    radix_hist: np.ndarray,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
    x_morton: np.ndarray,
    m_morton: np.ndarray,
    cell_bin_morton: np.ndarray,
) -> None:
    """O(N) 3-pass 10-bit radix sort by 30-bit Morton Z-order key + CSR bin span map."""
    n_bins = n_bins_x * n_bins_x if dim == 2 else n_bins_x * n_bins_x * n_bins_x
    for b in range(n_bins):
        bin_start[b] = 0
        bin_end[b] = 0

    for i in range(n):
        bx = int(math.floor((x[i, 0] + L) * inv_h_bin))
        by = int(math.floor((x[i, 1] + L) * inv_h_bin))
        if bx < 0:
            bx = 0
        elif bx >= n_bins_x:
            bx = n_bins_x - 1
        if by < 0:
            by = 0
        elif by >= n_bins_x:
            by = n_bins_x - 1

        if dim == 2:
            code = _part1by1_16(np.uint32(bx)) | (_part1by1_16(np.uint32(by)) << np.uint32(1))
            lin_bins[i] = bx * n_bins_x + by
        else:
            bz = int(math.floor((x[i, 2] + L) * inv_h_bin))
            if bz < 0:
                bz = 0
            elif bz >= n_bins_x:
                bz = n_bins_x - 1
            code = (
                _part1by2_10(np.uint32(bx))
                | (_part1by2_10(np.uint32(by)) << np.uint32(1))
                | (_part1by2_10(np.uint32(bz)) << np.uint32(2))
            )
            lin_bins[i] = (bx * n_bins_x + by) * n_bins_x + bz

        keys[i] = code
        perm_a[i] = i

    # 3 passes of 10-bit LSD radix sort (covers 30 bits; n_bins_x <= 1024)
    for pass_idx in range(3):
        shift = np.uint32(pass_idx * 10)
        for r in range(1024):
            radix_hist[r] = 0
        for i in range(n):
            bucket = int((keys[i] >> shift) & np.uint32(0x3FF))
            radix_hist[bucket] += 1
        acc = 0
        for r in range(1024):
            cnt = radix_hist[r]
            radix_hist[r] = acc
            acc += cnt
        for i in range(n):
            k = keys[i]
            bucket = int((k >> shift) & np.uint32(0x3FF))
            pos = radix_hist[bucket]
            radix_hist[bucket] = pos + 1
            perm_b[pos] = perm_a[i]
            keys_tmp[pos] = k
        for i in range(n):
            perm_a[i] = perm_b[i]
            keys[i] = keys_tmp[i]

    # Gather SoA particles in Morton order & record contiguous [bin_start, bin_end)
    prev_bin = -1
    for p in range(n):
        orig = perm_a[p]
        b = lin_bins[orig]
        cell_bin_morton[p] = b
        m_morton[p] = m[orig]
        for k in range(dim):
            x_morton[p, k] = x[orig, k]
        if b != prev_bin:
            if prev_bin >= 0:
                bin_end[prev_bin] = p
            bin_start[b] = p
            prev_bin = b
    if prev_bin >= 0:
        bin_end[prev_bin] = n


@njit(parallel=True)
def _mechanics_2d_indirect_par(
    x: np.ndarray,
    m: np.ndarray,
    n: int,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0

    for i in prange(n):
        xi = x[i, 0]
        yi = x[i, 1]
        mi = m[i]
        b = cell_bin[i]
        bx = b // n_bins_x
        by = b - bx * n_bins_x

        fx = 0.0
        fy = 0.0
        rho_acc = 0.0

        bx_lo = bx - 1 if bx > 0 else 0
        bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_lo = by - 1 if by > 0 else 0
        by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1

        for nbx in range(bx_lo, bx_hi + 1):
            row_off = nbx * n_bins_x
            for nby in range(by_lo, by_hi + 1):
                nb = row_off + nby
                start = bin_offsets[nb]
                end = bin_offsets[nb + 1]
                for p in range(start, end):
                    j = sorted_idx[p]
                    if j == i:
                        continue
                    dx = xi - x[j, 0]
                    dy = yi - x[j, 1]
                    r2 = dx * dx + dy * dy
                    r = math.sqrt(r2 + 1e-16) + 1e-8
                    if r < r_cut:
                        mj = m[j]
                        if r < r_eq:
                            f_mag = k_rep * (1.0 - r * inv_r_eq)
                        else:
                            f_mag = -adh_scale * (r - r_eq) * (r_cut - r)
                        scale = (mi * mj * f_mag) / r
                        fx += scale * dx
                        fy += scale * dy
                        t_rho = 1.0 - r * inv_r_cut
                        rho_acc += mj * t_rho * t_rho

        F_mech[i, 0] = fx
        F_mech[i, 1] = fy
        rho_loc[i] = rho_acc * inv_6


@njit(parallel=True)
def _mechanics_2d_sorted_par(
    x_s: np.ndarray,
    m_s: np.ndarray,
    n: int,
    n_bins_x: int,
    cell_bin_s: np.ndarray,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    F_mech_s: np.ndarray,
    rho_loc_s: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0

    for p in prange(n):
        xi = x_s[p, 0]
        yi = x_s[p, 1]
        mi = m_s[p]
        b = cell_bin_s[p]
        bx = b // n_bins_x
        by = b - bx * n_bins_x

        fx = 0.0
        fy = 0.0
        rho_acc = 0.0

        bx_lo = bx - 1 if bx > 0 else 0
        bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_lo = by - 1 if by > 0 else 0
        by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1

        for nbx in range(bx_lo, bx_hi + 1):
            row_off = nbx * n_bins_x
            for nby in range(by_lo, by_hi + 1):
                nb = row_off + nby
                start = bin_start[nb]
                end = bin_end[nb]
                for q in range(start, end):
                    if q == p:
                        continue
                    dx = xi - x_s[q, 0]
                    dy = yi - x_s[q, 1]
                    r2 = dx * dx + dy * dy
                    r = math.sqrt(r2 + 1e-16) + 1e-8
                    if r < r_cut:
                        mj = m_s[q]
                        if r < r_eq:
                            f_mag = k_rep * (1.0 - r * inv_r_eq)
                        else:
                            f_mag = -adh_scale * (r - r_eq) * (r_cut - r)
                        scale = (mi * mj * f_mag) / r
                        fx += scale * dx
                        fy += scale * dy
                        t_rho = 1.0 - r * inv_r_cut
                        rho_acc += mj * t_rho * t_rho

        F_mech_s[p, 0] = fx
        F_mech_s[p, 1] = fy
        rho_loc_s[p] = rho_acc * inv_6


@njit(parallel=True)
def _mechanics_3d_indirect_par(
    x: np.ndarray,
    m: np.ndarray,
    n: int,
    n_bins_x: int,
    cell_bin: np.ndarray,
    bin_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    F_mech: np.ndarray,
    rho_loc: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0
    n_bins_xy = n_bins_x * n_bins_x

    for i in prange(n):
        xi = x[i, 0]
        yi = x[i, 1]
        zi = x[i, 2]
        mi = m[i]
        b = cell_bin[i]
        bx = b // n_bins_xy
        rem = b - bx * n_bins_xy
        by = rem // n_bins_x
        bz = rem - by * n_bins_x

        fx = 0.0
        fy = 0.0
        fz = 0.0
        rho_acc = 0.0

        bx_lo = bx - 1 if bx > 0 else 0
        bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_lo = by - 1 if by > 0 else 0
        by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1
        bz_lo = bz - 1 if bz > 0 else 0
        bz_hi = bz + 1 if bz + 1 < n_bins_x else n_bins_x - 1

        for nbx in range(bx_lo, bx_hi + 1):
            x_off = nbx * n_bins_xy
            for nby in range(by_lo, by_hi + 1):
                xy_off = x_off + nby * n_bins_x
                for nbz in range(bz_lo, bz_hi + 1):
                    nb = xy_off + nbz
                    start = bin_offsets[nb]
                    end = bin_offsets[nb + 1]
                    for p in range(start, end):
                        j = sorted_idx[p]
                        if j == i:
                            continue
                        dx = xi - x[j, 0]
                        dy = yi - x[j, 1]
                        dz = zi - x[j, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        r = math.sqrt(r2 + 1e-16) + 1e-8
                        if r < r_cut:
                            mj = m[j]
                            if r < r_eq:
                                f_mag = k_rep * (1.0 - r * inv_r_eq)
                            else:
                                f_mag = -adh_scale * (r - r_eq) * (r_cut - r)
                            scale = (mi * mj * f_mag) / r
                            fx += scale * dx
                            fy += scale * dy
                            fz += scale * dz
                            t_rho = 1.0 - r * inv_r_cut
                            rho_acc += mj * t_rho * t_rho

        F_mech[i, 0] = fx
        F_mech[i, 1] = fy
        F_mech[i, 2] = fz
        rho_loc[i] = rho_acc * inv_6


@njit(parallel=True)
def _mechanics_3d_sorted_par(
    x_s: np.ndarray,
    m_s: np.ndarray,
    n: int,
    n_bins_x: int,
    cell_bin_s: np.ndarray,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    F_mech_s: np.ndarray,
    rho_loc_s: np.ndarray,
) -> None:
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_6 = 1.0 / 6.0
    n_bins_xy = n_bins_x * n_bins_x

    for p in prange(n):
        xi = x_s[p, 0]
        yi = x_s[p, 1]
        zi = x_s[p, 2]
        mi = m_s[p]
        b = cell_bin_s[p]
        bx = b // n_bins_xy
        rem = b - bx * n_bins_xy
        by = rem // n_bins_x
        bz = rem - by * n_bins_x

        fx = 0.0
        fy = 0.0
        fz = 0.0
        rho_acc = 0.0

        bx_lo = bx - 1 if bx > 0 else 0
        bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_lo = by - 1 if by > 0 else 0
        by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1
        bz_lo = bz - 1 if bz > 0 else 0
        bz_hi = bz + 1 if bz + 1 < n_bins_x else n_bins_x - 1

        for nbx in range(bx_lo, bx_hi + 1):
            x_off = nbx * n_bins_xy
            for nby in range(by_lo, by_hi + 1):
                xy_off = x_off + nby * n_bins_x
                for nbz in range(bz_lo, bz_hi + 1):
                    nb = xy_off + nbz
                    start = bin_start[nb]
                    end = bin_end[nb]
                    for q in range(start, end):
                        if q == p:
                            continue
                        dx = xi - x_s[q, 0]
                        dy = yi - x_s[q, 1]
                        dz = zi - x_s[q, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        r = math.sqrt(r2 + 1e-16) + 1e-8
                        if r < r_cut:
                            mj = m_s[q]
                            if r < r_eq:
                                f_mag = k_rep * (1.0 - r * inv_r_eq)
                            else:
                                f_mag = -adh_scale * (r - r_eq) * (r_cut - r)
                            scale = (mi * mj * f_mag) / r
                            fx += scale * dx
                            fy += scale * dy
                            fz += scale * dz
                            t_rho = 1.0 - r * inv_r_cut
                            rho_acc += mj * t_rho * t_rho

        F_mech_s[p, 0] = fx
        F_mech_s[p, 1] = fy
        F_mech_s[p, 2] = fz
        rho_loc_s[p] = rho_acc * inv_6


@njit(parallel=True)
def _count_neighbors_diag(
    x_s: np.ndarray,
    n: int,
    dim: int,
    n_bins_x: int,
    cell_bin_s: np.ndarray,
    bin_start: np.ndarray,
    bin_end: np.ndarray,
    r_cut: float,
    cand_counts: np.ndarray,
    nbr_counts: np.ndarray,
) -> None:
    """Non-timed diagnostic pass counting exact candidates and physical pairs < r_cut."""
    n_bins_xy = n_bins_x * n_bins_x
    r_cut2 = r_cut * r_cut
    for p in prange(n):
        cands = 0
        nbrs = 0
        b = cell_bin_s[p]
        if dim == 2:
            xi = x_s[p, 0]
            yi = x_s[p, 1]
            bx = b // n_bins_x
            by = b - bx * n_bins_x
            bx_lo = bx - 1 if bx > 0 else 0
            bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
            by_lo = by - 1 if by > 0 else 0
            by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1
            for nbx in range(bx_lo, bx_hi + 1):
                row_off = nbx * n_bins_x
                for nby in range(by_lo, by_hi + 1):
                    nb = row_off + nby
                    start = bin_start[nb]
                    end = bin_end[nb]
                    for q in range(start, end):
                        if q == p:
                            continue
                        cands += 1
                        dx = xi - x_s[q, 0]
                        dy = yi - x_s[q, 1]
                        r = math.sqrt(dx * dx + dy * dy + 1e-16) + 1e-8
                        if r < r_cut:
                            nbrs += 1
        else:
            xi = x_s[p, 0]
            yi = x_s[p, 1]
            zi = x_s[p, 2]
            bx = b // n_bins_xy
            rem = b - bx * n_bins_xy
            by = rem // n_bins_x
            bz = rem - by * n_bins_x
            bx_lo = bx - 1 if bx > 0 else 0
            bx_hi = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
            by_lo = by - 1 if by > 0 else 0
            by_hi = by + 1 if by + 1 < n_bins_x else n_bins_x - 1
            bz_lo = bz - 1 if bz > 0 else 0
            bz_hi = bz + 1 if bz + 1 < n_bins_x else n_bins_x - 1
            for nbx in range(bx_lo, bx_hi + 1):
                x_off = nbx * n_bins_xy
                for nby in range(by_lo, by_hi + 1):
                    xy_off = x_off + nby * n_bins_x
                    for nbz in range(bz_lo, bz_hi + 1):
                        nb = xy_off + nbz
                        start = bin_start[nb]
                        end = bin_end[nb]
                        for q in range(start, end):
                            if q == p:
                                continue
                            cands += 1
                            dx = xi - x_s[q, 0]
                            dy = yi - x_s[q, 1]
                            dz = zi - x_s[q, 2]
                            r = math.sqrt(dx * dx + dy * dy + dz * dz + 1e-16) + 1e-8
                            if r < r_cut:
                                nbrs += 1
        cand_counts[p] = cands
        nbr_counts[p] = nbrs


# ==============================================================================
# Subsystem 2: Fused Register-Resident M3 TAN-Cell + Parametric P Sweep + M1
# ==============================================================================


@njit(inline="always")
def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(parallel=True)
def _tan_cell_m3_fused_par(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    dt: float,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    eps: np.ndarray,
    gamma: np.ndarray,
    q_w0: np.ndarray,
    q_b0: float,
    q_w1: np.ndarray,
    q_b1: float,
    k_w0: np.ndarray,
    k_b0: float,
    k_w1: np.ndarray,
    k_b1: float,
    v_w0: np.ndarray,
    v_b0: np.ndarray,
    v_w1: np.ndarray,
    v_b1: np.ndarray,
    W_s: np.ndarray,
    state_w0: np.ndarray,
    state_b0: np.ndarray,
    state_w1: np.ndarray,
    state_b1: np.ndarray,
    alpha_z: np.ndarray,
    lam: np.ndarray,
    ro_w0: np.ndarray,
    ro_b0: np.ndarray,
    ro_w1: np.ndarray,
    ro_b1: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Zero-allocation register-resident M3TANCell (W=5, d_u=4, d_z=4, M=2) kernel."""
    inv_w = 0.2
    g0 = gamma[0]
    g1 = gamma[1]
    eps0 = eps[0]
    eps1 = eps[1]
    eps2 = eps[2]
    eps3 = eps[3]

    for i in prange(n):
        u0 = u[i, 0]
        u1 = u[i, 1]
        u2 = u[i, 2]
        u3 = u[i, 3]
        z0 = z[i, 0]
        z1 = z[i, 1]
        z2 = z[i, 2]
        z3 = z[i, 3]

        # Shift history window H_next[:, 0..4, :] and compute mean(H_next)
        h0_0 = H[i, 1, 0]
        h0_1 = H[i, 1, 1]
        h0_2 = H[i, 1, 2]
        h0_3 = H[i, 1, 3]
        h1_0 = H[i, 2, 0]
        h1_1 = H[i, 2, 1]
        h1_2 = H[i, 2, 2]
        h1_3 = H[i, 2, 3]
        h2_0 = H[i, 3, 0]
        h2_1 = H[i, 3, 1]
        h2_2 = H[i, 3, 2]
        h2_3 = H[i, 3, 3]
        h3_0 = H[i, 4, 0]
        h3_1 = H[i, 4, 1]
        h3_2 = H[i, 4, 2]
        h3_3 = H[i, 4, 3]

        H_next[i, 0, 0] = h0_0
        H_next[i, 0, 1] = h0_1
        H_next[i, 0, 2] = h0_2
        H_next[i, 0, 3] = h0_3
        H_next[i, 1, 0] = h1_0
        H_next[i, 1, 1] = h1_1
        H_next[i, 1, 2] = h1_2
        H_next[i, 1, 3] = h1_3
        H_next[i, 2, 0] = h2_0
        H_next[i, 2, 1] = h2_1
        H_next[i, 2, 2] = h2_2
        H_next[i, 2, 3] = h2_3
        H_next[i, 3, 0] = h3_0
        H_next[i, 3, 1] = h3_1
        H_next[i, 3, 2] = h3_2
        H_next[i, 3, 3] = h3_3
        H_next[i, 4, 0] = u0
        H_next[i, 4, 1] = u1
        H_next[i, 4, 2] = u2
        H_next[i, 4, 3] = u3

        sum0 = h0_0 + h1_0 + h2_0 + h3_0 + u0
        sum1 = h0_1 + h1_1 + h2_1 + h3_1 + u1
        sum2 = h0_2 + h1_2 + h2_2 + h3_2 + u2
        sum3 = h0_3 + h1_3 + h2_3 + h3_3 + u3

        S0 = u0 - sum0 * inv_w - eps0
        S1 = u1 - sum1 * inv_w - eps1
        S2 = u2 - sum2 * inv_w - eps2
        S3 = u3 - sum3 * inv_w - eps3
        if S0 < 0.0:
            S0 = 0.0
        if S1 < 0.0:
            S1 = 0.0
        if S2 < 0.0:
            S2 = 0.0
        if S3 < 0.0:
            S3 = 0.0

        q0 = (
            q_b0
            + q_w0[0] * z0 + q_w0[1] * z1 + q_w0[2] * z2 + q_w0[3] * z3
            + q_w0[4] * u0 + q_w0[5] * u1 + q_w0[6] * u2 + q_w0[7] * u3
        )
        q1 = (
            q_b1
            + q_w1[0] * z0 + q_w1[1] * z1 + q_w1[2] * z2 + q_w1[3] * z3
            + q_w1[4] * u0 + q_w1[5] * u1 + q_w1[6] * u2 + q_w1[7] * u3
        )

        # Unrolled W=5 P1-A 1D metric band-pass logits in registers (zero stack arrays)
        d0_0 = q0 - (k_b0 + k_w0[0] * h0_0 + k_w0[1] * h0_1 + k_w0[2] * h0_2 + k_w0[3] * h0_3)
        d0_1 = q0 - (k_b0 + k_w0[0] * h1_0 + k_w0[1] * h1_1 + k_w0[2] * h1_2 + k_w0[3] * h1_3)
        d0_2 = q0 - (k_b0 + k_w0[0] * h2_0 + k_w0[1] * h2_1 + k_w0[2] * h2_2 + k_w0[3] * h2_3)
        d0_3 = q0 - (k_b0 + k_w0[0] * h3_0 + k_w0[1] * h3_1 + k_w0[2] * h3_2 + k_w0[3] * h3_3)
        d0_4 = q0 - (k_b0 + k_w0[0] * u0 + k_w0[1] * u1 + k_w0[2] * u2 + k_w0[3] * u3)

        l0_0 = -g0 * d0_0 * d0_0
        l0_1 = -g0 * d0_1 * d0_1
        l0_2 = -g0 * d0_2 * d0_2
        l0_3 = -g0 * d0_3 * d0_3
        l0_4 = -g0 * d0_4 * d0_4

        m0 = l0_0
        if l0_1 > m0:
            m0 = l0_1
        if l0_2 > m0:
            m0 = l0_2
        if l0_3 > m0:
            m0 = l0_3
        if l0_4 > m0:
            m0 = l0_4

        e0_0 = math.exp(l0_0 - m0)
        e0_1 = math.exp(l0_1 - m0)
        e0_2 = math.exp(l0_2 - m0)
        e0_3 = math.exp(l0_3 - m0)
        e0_4 = math.exp(l0_4 - m0)
        inv_s0 = 1.0 / (e0_0 + e0_1 + e0_2 + e0_3 + e0_4)
        a0_0 = e0_0 * inv_s0
        a0_1 = e0_1 * inv_s0
        a0_2 = e0_2 * inv_s0
        a0_3 = e0_3 * inv_s0
        a0_4 = e0_4 * inv_s0

        d1_0 = q1 - (k_b1 + k_w1[0] * h0_0 + k_w1[1] * h0_1 + k_w1[2] * h0_2 + k_w1[3] * h0_3)
        d1_1 = q1 - (k_b1 + k_w1[0] * h1_0 + k_w1[1] * h1_1 + k_w1[2] * h1_2 + k_w1[3] * h1_3)
        d1_2 = q1 - (k_b1 + k_w1[0] * h2_0 + k_w1[1] * h2_1 + k_w1[2] * h2_2 + k_w1[3] * h2_3)
        d1_3 = q1 - (k_b1 + k_w1[0] * h3_0 + k_w1[1] * h3_1 + k_w1[2] * h3_2 + k_w1[3] * h3_3)
        d1_4 = q1 - (k_b1 + k_w1[0] * u0 + k_w1[1] * u1 + k_w1[2] * u2 + k_w1[3] * u3)

        l1_0 = -g1 * d1_0 * d1_0
        l1_1 = -g1 * d1_1 * d1_1
        l1_2 = -g1 * d1_2 * d1_2
        l1_3 = -g1 * d1_3 * d1_3
        l1_4 = -g1 * d1_4 * d1_4

        m1 = l1_0
        if l1_1 > m1:
            m1 = l1_1
        if l1_2 > m1:
            m1 = l1_2
        if l1_3 > m1:
            m1 = l1_3
        if l1_4 > m1:
            m1 = l1_4

        e1_0 = math.exp(l1_0 - m1)
        e1_1 = math.exp(l1_1 - m1)
        e1_2 = math.exp(l1_2 - m1)
        e1_3 = math.exp(l1_3 - m1)
        e1_4 = math.exp(l1_4 - m1)
        inv_s1 = 1.0 / (e1_0 + e1_1 + e1_2 + e1_3 + e1_4)
        a1_0 = e1_0 * inv_s1
        a1_1 = e1_1 * inv_s1
        a1_2 = e1_2 * inv_s1
        a1_3 = e1_3 * inv_s1
        a1_4 = e1_4 * inv_s1

        # Weighted temporal average of H_next for head 0 and head 1 -> linear value proj
        wh0_0 = a0_0 * h0_0 + a0_1 * h1_0 + a0_2 * h2_0 + a0_3 * h3_0 + a0_4 * u0
        wh0_1 = a0_0 * h0_1 + a0_1 * h1_1 + a0_2 * h2_1 + a0_3 * h3_1 + a0_4 * u1
        wh0_2 = a0_0 * h0_2 + a0_1 * h1_2 + a0_2 * h2_2 + a0_3 * h3_2 + a0_4 * u2
        wh0_3 = a0_0 * h0_3 + a0_1 * h1_3 + a0_2 * h2_3 + a0_3 * h3_3 + a0_4 * u3

        wh1_0 = a1_0 * h0_0 + a1_1 * h1_0 + a1_2 * h2_0 + a1_3 * h3_0 + a1_4 * u0
        wh1_1 = a1_0 * h0_1 + a1_1 * h1_1 + a1_2 * h2_1 + a1_3 * h3_1 + a1_4 * u1
        wh1_2 = a1_0 * h0_2 + a1_1 * h1_2 + a1_2 * h2_2 + a1_3 * h3_2 + a1_4 * u2
        wh1_3 = a1_0 * h0_3 + a1_1 * h1_3 + a1_2 * h2_3 + a1_3 * h3_3 + a1_4 * u3

        c0 = v_b0[0] + v_w0[0, 0] * wh0_0 + v_w0[0, 1] * wh0_1 + v_w0[0, 2] * wh0_2 + v_w0[0, 3] * wh0_3
        c1 = v_b0[1] + v_w0[1, 0] * wh0_0 + v_w0[1, 1] * wh0_1 + v_w0[1, 2] * wh0_2 + v_w0[1, 3] * wh0_3
        c2 = v_b1[0] + v_w1[0, 0] * wh1_0 + v_w1[0, 1] * wh1_1 + v_w1[0, 2] * wh1_2 + v_w1[0, 3] * wh1_3
        c3 = v_b1[1] + v_w1[1, 0] * wh1_0 + v_w1[1, 1] * wh1_1 + v_w1[1, 2] * wh1_2 + v_w1[1, 3] * wh1_3

        g_0 = math.tanh(W_s[0, 0] * S0 + W_s[0, 1] * S1 + W_s[0, 2] * S2 + W_s[0, 3] * S3)
        g_1 = math.tanh(W_s[1, 0] * S0 + W_s[1, 1] * S1 + W_s[1, 2] * S2 + W_s[1, 3] * S3)
        g_2 = math.tanh(W_s[2, 0] * S0 + W_s[2, 1] * S1 + W_s[2, 2] * S2 + W_s[2, 3] * S3)
        g_3 = math.tanh(W_s[3, 0] * S0 + W_s[3, 1] * S1 + W_s[3, 2] * S2 + W_s[3, 3] * S3)
        as0 = g_0 * c0
        as1 = g_1 * c1
        as2 = g_2 * c2
        as3 = g_3 * c3

        phi0 = state_b1[0]
        phi1 = state_b1[1]
        phi2 = state_b1[2]
        phi3 = state_b1[3]
        for h in range(16):
            acc = (
                state_b0[h]
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2 + state_w0[h, 3] * u3
                + state_w0[h, 4] * c0 + state_w0[h, 5] * c1 + state_w0[h, 6] * c2 + state_w0[h, 7] * c3
                + state_w0[h, 8] * as0 + state_w0[h, 9] * as1 + state_w0[h, 10] * as2 + state_w0[h, 11] * as3
                + state_w0[h, 12] * z0 + state_w0[h, 13] * z1 + state_w0[h, 14] * z2 + state_w0[h, 15] * z3
            )
            act = math.tanh(acc)
            phi0 += state_w1[0, h] * act
            phi1 += state_w1[1, h] * act
            phi2 += state_w1[2, h] * act
            phi3 += state_w1[3, h] * act

        zn0 = z0 + dt * (-lam[0] * z0 + alpha_z[0] * math.tanh(phi0))
        zn1 = z1 + dt * (-lam[1] * z1 + alpha_z[1] * math.tanh(phi1))
        zn2 = z2 + dt * (-lam[2] * z2 + alpha_z[2] * math.tanh(phi2))
        zn3 = z3 + dt * (-lam[3] * z3 + alpha_z[3] * math.tanh(phi3))

        z_next[i, 0] = zn0
        z_next[i, 1] = zn1
        z_next[i, 2] = zn2
        z_next[i, 3] = zn3

        lo0 = ro_b1[0]
        lo1 = ro_b1[1]
        lo2 = ro_b1[2]
        lo3 = ro_b1[3]
        for h in range(12):
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = math.tanh(acc)
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)


@njit(parallel=True)
def _tan_cell_param_sweep_par(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    n: int,
    n_heads: int,
    d_c: int,
    h_state: int,
    h_ro: int,
    dt: float,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    eps: np.ndarray,
    gamma: np.ndarray,
    q_w: np.ndarray,      # [n_heads, 8]
    q_b: np.ndarray,      # [n_heads]
    k_w: np.ndarray,      # [n_heads, 4]
    k_b: np.ndarray,      # [n_heads]
    v_w: np.ndarray,      # [n_heads, 2, 4]
    v_b: np.ndarray,      # [n_heads, 2]
    W_s: np.ndarray,      # [d_c, 4]
    state_w0: np.ndarray, # [h_state, 4 + 2*d_c + 4]
    state_b0: np.ndarray, # [h_state]
    state_w1: np.ndarray, # [4, h_state]
    state_b1: np.ndarray, # [4]
    alpha_z: np.ndarray,  # [4]
    lam: np.ndarray,      # [4]
    ro_w0: np.ndarray,    # [h_ro, 8]
    ro_b0: np.ndarray,    # [h_ro]
    ro_w1: np.ndarray,    # [4, h_ro]
    ro_b1: np.ndarray,    # [4]
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Parametric fused TAN-Cell kernel for P in {300, 1000, 4000} (d_v=2, d_u=4, d_z=4, W=5)."""
    inv_w = 0.2
    for i in prange(n):
        u0 = u[i, 0]
        u1 = u[i, 1]
        u2 = u[i, 2]
        u3 = u[i, 3]
        z0 = z[i, 0]
        z1 = z[i, 1]
        z2 = z[i, 2]
        z3 = z[i, 3]

        h0_0 = H[i, 1, 0]
        h0_1 = H[i, 1, 1]
        h0_2 = H[i, 1, 2]
        h0_3 = H[i, 1, 3]
        h1_0 = H[i, 2, 0]
        h1_1 = H[i, 2, 1]
        h1_2 = H[i, 2, 2]
        h1_3 = H[i, 2, 3]
        h2_0 = H[i, 3, 0]
        h2_1 = H[i, 3, 1]
        h2_2 = H[i, 3, 2]
        h2_3 = H[i, 3, 3]
        h3_0 = H[i, 4, 0]
        h3_1 = H[i, 4, 1]
        h3_2 = H[i, 4, 2]
        h3_3 = H[i, 4, 3]

        H_next[i, 0, 0] = h0_0
        H_next[i, 0, 1] = h0_1
        H_next[i, 0, 2] = h0_2
        H_next[i, 0, 3] = h0_3
        H_next[i, 1, 0] = h1_0
        H_next[i, 1, 1] = h1_1
        H_next[i, 1, 2] = h1_2
        H_next[i, 1, 3] = h1_3
        H_next[i, 2, 0] = h2_0
        H_next[i, 2, 1] = h2_1
        H_next[i, 2, 2] = h2_2
        H_next[i, 2, 3] = h2_3
        H_next[i, 3, 0] = h3_0
        H_next[i, 3, 1] = h3_1
        H_next[i, 3, 2] = h3_2
        H_next[i, 3, 3] = h3_3
        H_next[i, 4, 0] = u0
        H_next[i, 4, 1] = u1
        H_next[i, 4, 2] = u2
        H_next[i, 4, 3] = u3

        S0 = max(0.0, u0 - (h0_0 + h1_0 + h2_0 + h3_0 + u0) * inv_w - eps[0])
        S1 = max(0.0, u1 - (h0_1 + h1_1 + h2_1 + h3_1 + u1) * inv_w - eps[1])
        S2 = max(0.0, u2 - (h0_2 + h1_2 + h2_2 + h3_2 + u2) * inv_w - eps[2])
        S3 = max(0.0, u3 - (h0_3 + h1_3 + h2_3 + h3_3 + u3) * inv_w - eps[3])

        # Register-resident C[0..7] and A_surp[0..7] (zero heap allocations)
        c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0.0
        as0 = as1 = as2 = as3 = as4 = as5 = as6 = as7 = 0.0

        for m in range(n_heads):
            qm = (
                q_b[m]
                + q_w[m, 0] * z0 + q_w[m, 1] * z1 + q_w[m, 2] * z2 + q_w[m, 3] * z3
                + q_w[m, 4] * u0 + q_w[m, 5] * u1 + q_w[m, 6] * u2 + q_w[m, 7] * u3
            )
            gm = gamma[m]
            kb = k_b[m]
            kw0 = k_w[m, 0]
            kw1 = k_w[m, 1]
            kw2 = k_w[m, 2]
            kw3 = k_w[m, 3]

            d0 = qm - (kb + kw0 * h0_0 + kw1 * h0_1 + kw2 * h0_2 + kw3 * h0_3)
            d1 = qm - (kb + kw0 * h1_0 + kw1 * h1_1 + kw2 * h1_2 + kw3 * h1_3)
            d2 = qm - (kb + kw0 * h2_0 + kw1 * h2_1 + kw2 * h2_2 + kw3 * h2_3)
            d3 = qm - (kb + kw0 * h3_0 + kw1 * h3_1 + kw2 * h3_2 + kw3 * h3_3)
            d4 = qm - (kb + kw0 * u0 + kw1 * u1 + kw2 * u2 + kw3 * u3)

            l0 = -gm * d0 * d0
            l1 = -gm * d1 * d1
            l2 = -gm * d2 * d2
            l3 = -gm * d3 * d3
            l4 = -gm * d4 * d4
            mx = max(max(max(l0, l1), max(l2, l3)), l4)
            e0 = math.exp(l0 - mx)
            e1 = math.exp(l1 - mx)
            e2 = math.exp(l2 - mx)
            e3 = math.exp(l3 - mx)
            e4 = math.exp(l4 - mx)
            inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4)
            a0 = e0 * inv_s
            a1 = e1 * inv_s
            a2 = e2 * inv_s
            a3 = e3 * inv_s
            a4 = e4 * inv_s

            wh0 = a0 * h0_0 + a1 * h1_0 + a2 * h2_0 + a3 * h3_0 + a4 * u0
            wh1 = a0 * h0_1 + a1 * h1_1 + a2 * h2_1 + a3 * h3_1 + a4 * u1
            wh2 = a0 * h0_2 + a1 * h1_2 + a2 * h2_2 + a3 * h3_2 + a4 * u2
            wh3 = a0 * h0_3 + a1 * h1_3 + a2 * h2_3 + a3 * h3_3 + a4 * u3

            c_a = v_b[m, 0] + v_w[m, 0, 0] * wh0 + v_w[m, 0, 1] * wh1 + v_w[m, 0, 2] * wh2 + v_w[m, 0, 3] * wh3
            c_b = v_b[m, 1] + v_w[m, 1, 0] * wh0 + v_w[m, 1, 1] * wh1 + v_w[m, 1, 2] * wh2 + v_w[m, 1, 3] * wh3
            idx_c = 2 * m
            g_a = math.tanh(W_s[idx_c, 0] * S0 + W_s[idx_c, 1] * S1 + W_s[idx_c, 2] * S2 + W_s[idx_c, 3] * S3)
            g_b = math.tanh(W_s[idx_c + 1, 0] * S0 + W_s[idx_c + 1, 1] * S1 + W_s[idx_c + 1, 2] * S2 + W_s[idx_c + 1, 3] * S3)
            as_a = g_a * c_a
            as_b = g_b * c_b
            if m == 0:
                c0, c1, as0, as1 = c_a, c_b, as_a, as_b
            elif m == 1:
                c2, c3, as2, as3 = c_a, c_b, as_a, as_b
            elif m == 2:
                c4, c5, as4, as5 = c_a, c_b, as_a, as_b
            else:
                c6, c7, as6, as7 = c_a, c_b, as_a, as_b

        phi0 = state_b1[0]
        phi1 = state_b1[1]
        phi2 = state_b1[2]
        phi3 = state_b1[3]
        off_as = 4 + d_c
        off_z = 4 + 2 * d_c
        for h in range(h_state):
            acc = (
                state_b0[h]
                + state_w0[h, 0] * u0 + state_w0[h, 1] * u1 + state_w0[h, 2] * u2 + state_w0[h, 3] * u3
                + state_w0[h, off_z] * z0 + state_w0[h, off_z + 1] * z1
                + state_w0[h, off_z + 2] * z2 + state_w0[h, off_z + 3] * z3
                + state_w0[h, 4] * c0 + state_w0[h, 5] * c1
                + state_w0[h, off_as] * as0 + state_w0[h, off_as + 1] * as1
            )
            if d_c >= 4:
                acc += (
                    state_w0[h, 6] * c2 + state_w0[h, 7] * c3
                    + state_w0[h, off_as + 2] * as2 + state_w0[h, off_as + 3] * as3
                )
            if d_c >= 8:
                acc += (
                    state_w0[h, 8] * c4 + state_w0[h, 9] * c5 + state_w0[h, 10] * c6 + state_w0[h, 11] * c7
                    + state_w0[h, off_as + 4] * as4 + state_w0[h, off_as + 5] * as5
                    + state_w0[h, off_as + 6] * as6 + state_w0[h, off_as + 7] * as7
                )
            act = math.tanh(acc)
            phi0 += state_w1[0, h] * act
            phi1 += state_w1[1, h] * act
            phi2 += state_w1[2, h] * act
            phi3 += state_w1[3, h] * act

        zn0 = z0 + dt * (-lam[0] * z0 + alpha_z[0] * math.tanh(phi0))
        zn1 = z1 + dt * (-lam[1] * z1 + alpha_z[1] * math.tanh(phi1))
        zn2 = z2 + dt * (-lam[2] * z2 + alpha_z[2] * math.tanh(phi2))
        zn3 = z3 + dt * (-lam[3] * z3 + alpha_z[3] * math.tanh(phi3))

        z_next[i, 0] = zn0
        z_next[i, 1] = zn1
        z_next[i, 2] = zn2
        z_next[i, 3] = zn3

        lo0 = ro_b1[0]
        lo1 = ro_b1[1]
        lo2 = ro_b1[2]
        lo3 = ro_b1[3]
        for h in range(h_ro):
            acc = (
                ro_b0[h]
                + ro_w0[h, 0] * zn0 + ro_w0[h, 1] * zn1 + ro_w0[h, 2] * zn2 + ro_w0[h, 3] * zn3
                + ro_w0[h, 4] * u0 + ro_w0[h, 5] * u1 + ro_w0[h, 6] * u2 + ro_w0[h, 7] * u3
            )
            act = math.tanh(acc)
            lo0 += ro_w1[0, h] * act
            lo1 += ro_w1[1, h] * act
            lo2 += ro_w1[2, h] * act
            lo3 += ro_w1[3, h] * act

        V_max_out[i] = V_max_cap * _sigmoid(lo0)
        r_prol_out[i] = r_prol_cap * _sigmoid(lo1)
        r_death_out[i] = r_death_cap * _sigmoid(lo2)
        chi_out[i] = chi_cap * math.tanh(lo3)


@njit(parallel=True)
def _m1_overparam_numba_tile_par(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    start: int,
    tile_n: int,
    W: int,
    dt: float,
    w0: np.ndarray,
    b0: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
    inp_buf: np.ndarray,
    h0_buf: np.ndarray,
    h1_buf: np.ndarray,
    h2_buf: np.ndarray,
    z_next: np.ndarray,
    H_next: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Thread-private zero-allocation tiled Numba M1OverparamMLP (68,360 params) kernel."""
    in_dim = 4 + W * 4 + 4
    h0_dim = w0.shape[0]
    h1_dim = w1.shape[0]
    h2_dim = w2.shape[0]

    for ti in prange(tile_n):
        i = start + ti
        for tau in range(W - 1):
            for c in range(4):
                H_next[i, tau, c] = H[i, tau + 1, c]
        for c in range(4):
            H_next[i, W - 1, c] = u[i, c]

        for c in range(4):
            inp_buf[ti, c] = u[i, c]
        off = 4
        for tau in range(W):
            for c in range(4):
                inp_buf[ti, off] = H_next[i, tau, c]
                off += 1
        for c in range(4):
            inp_buf[ti, off + c] = z[i, c]

        for r in range(h0_dim):
            acc = b0[r]
            for c in range(in_dim):
                acc += w0[r, c] * inp_buf[ti, c]
            h0_buf[ti, r] = acc * _sigmoid(acc)

        for r in range(h1_dim):
            acc = b1[r]
            for c in range(h0_dim):
                acc += w1[r, c] * h0_buf[ti, c]
            h1_buf[ti, r] = acc * _sigmoid(acc)

        for r in range(h2_dim):
            acc = b2[r]
            for c in range(h1_dim):
                acc += w2[r, c] * h1_buf[ti, c]
            h2_buf[ti, r] = acc * _sigmoid(acc)

        for c in range(4):
            acc = b3[c]
            for k in range(h2_dim):
                acc += w3[c, k] * h2_buf[ti, k]
            z_next[i, c] = z[i, c] + dt * acc

        r4 = b3[4]
        r5 = b3[5]
        r6 = b3[6]
        r7 = b3[7]
        for k in range(h2_dim):
            hk = h2_buf[ti, k]
            r4 += w3[4, k] * hk
            r5 += w3[5, k] * hk
            r6 += w3[6, k] * hk
            r7 += w3[7, k] * hk
        V_max_out[i] = 20.0 * math.tanh(r4 / 20.0)
        r_prol_out[i] = 20.0 * math.tanh(r5 / 20.0)
        r_death_out[i] = 20.0 * math.tanh(r6 / 20.0)
        chi_out[i] = 20.0 * math.tanh(r7 / 20.0)


def _make_parametric_tan_weights(
    n_heads: int,
    h_state: int,
    h_ro: int,
    np_dtype: Any,
    seed: int = 123,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    d_c = n_heads * 2
    d_e = 4 + 2 * d_c + 4
    scale = 0.25
    return {
        "n_heads": n_heads,
        "d_c": d_c,
        "h_state": h_state,
        "h_ro": h_ro,
        "eps": rng.uniform(0.05, 0.2, size=(4,)).astype(np_dtype),
        "gamma": rng.uniform(0.5, 1.5, size=(n_heads,)).astype(np_dtype),
        "q_w": (rng.standard_normal((n_heads, 8)) * scale).astype(np_dtype),
        "q_b": (rng.standard_normal((n_heads,)) * scale).astype(np_dtype),
        "k_w": (rng.standard_normal((n_heads, 4)) * scale).astype(np_dtype),
        "k_b": (rng.standard_normal((n_heads,)) * scale).astype(np_dtype),
        "v_w": (rng.standard_normal((n_heads, 2, 4)) * scale).astype(np_dtype),
        "v_b": (rng.standard_normal((n_heads, 2)) * scale).astype(np_dtype),
        "W_s": (rng.standard_normal((d_c, 4)) * scale).astype(np_dtype),
        "state_w0": (rng.standard_normal((h_state, d_e)) * scale).astype(np_dtype),
        "state_b0": (rng.standard_normal((h_state,)) * scale).astype(np_dtype),
        "state_w1": (rng.standard_normal((4, h_state)) * scale).astype(np_dtype),
        "state_b1": (rng.standard_normal((4,)) * scale).astype(np_dtype),
        "alpha_z": rng.uniform(0.5, 1.0, size=(4,)).astype(np_dtype),
        "lam": rng.uniform(0.2, 0.8, size=(4,)).astype(np_dtype),
        "ro_w0": (rng.standard_normal((h_ro, 8)) * scale).astype(np_dtype),
        "ro_b0": (rng.standard_normal((h_ro,)) * scale).astype(np_dtype),
        "ro_w1": (rng.standard_normal((4, h_ro)) * scale).astype(np_dtype),
        "ro_b1": (rng.standard_normal((4,)) * scale).astype(np_dtype),
    }


# ==============================================================================
# Subsystem 3: 2D & 3D CIC (Gather, Gradient, Splat) + Patankar-IMEX RB-GS PDE
# ==============================================================================


@njit(parallel=True)
def _grid_grad_2d_par(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in prange(G):
        for j in range(G):
            if i == 0:
                grad_x[i, j] = (field[1, j] - field[0, j]) * inv_dx
            elif i == G - 1:
                grad_x[i, j] = (field[G - 1, j] - field[G - 2, j]) * inv_dx
            else:
                grad_x[i, j] = (field[i + 1, j] - field[i - 1, j]) * inv_2dx

            if j == 0:
                grad_y[i, j] = (field[i, 1] - field[i, 0]) * inv_dx
            elif j == G - 1:
                grad_y[i, j] = (field[i, G - 1] - field[i, G - 2]) * inv_dx
            else:
                grad_y[i, j] = (field[i, j + 1] - field[i, j - 1]) * inv_2dx


@njit(parallel=True)
def _grid_grad_3d_par(
    field: np.ndarray,
    G: int,
    dx_grid: float,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
) -> None:
    inv_dx = 1.0 / dx_grid
    inv_2dx = 0.5 * inv_dx
    for i in prange(G):
        for j in range(G):
            for k in range(G):
                if i == 0:
                    grad_x[i, j, k] = (field[1, j, k] - field[0, j, k]) * inv_dx
                elif i == G - 1:
                    grad_x[i, j, k] = (field[G - 1, j, k] - field[G - 2, j, k]) * inv_dx
                else:
                    grad_x[i, j, k] = (field[i + 1, j, k] - field[i - 1, j, k]) * inv_2dx

                if j == 0:
                    grad_y[i, j, k] = (field[i, 1, k] - field[i, 0, k]) * inv_dx
                elif j == G - 1:
                    grad_y[i, j, k] = (field[i, G - 1, k] - field[i, G - 2, k]) * inv_dx
                else:
                    grad_y[i, j, k] = (field[i, j + 1, k] - field[i, j - 1, k]) * inv_2dx

                if k == 0:
                    grad_z[i, j, k] = (field[i, j, 1] - field[i, j, 0]) * inv_dx
                elif k == G - 1:
                    grad_z[i, j, k] = (field[i, j, G - 1] - field[i, j, G - 2]) * inv_dx
                else:
                    grad_z[i, j, k] = (field[i, j, k + 1] - field[i, j, k - 1]) * inv_2dx


@njit(parallel=True)
def _cic_gather_2d_par(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2

    for i in prange(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = omx * omy
        a10 = fx * omy
        a01 = omx * fy
        a11 = fx * fy
        i1 = i0 + 1
        j1 = j0 + 1

        c_val = a00 * c_grid[i0, j0] + a10 * c_grid[i1, j0] + a01 * c_grid[i0, j1] + a11 * c_grid[i1, j1]
        p_val = a00 * p_grid[i0, j0] + a10 * p_grid[i1, j0] + a01 * p_grid[i0, j1] + a11 * p_grid[i1, j1]
        gc_x = a00 * grad_x[i0, j0] + a10 * grad_x[i1, j0] + a01 * grad_x[i0, j1] + a11 * grad_x[i1, j1]
        gc_y = a00 * grad_y[i0, j0] + a10 * grad_y[i1, j0] + a01 * grad_y[i0, j1] + a11 * grad_y[i1, j1]

        grad_c_out[i, 0] = gc_x
        grad_c_out[i, 1] = gc_y
        u_out[i, 0] = c_val
        u_out[i, 1] = p_val
        u_out[i, 2] = rho_loc[i]
        u_out[i, 3] = math.sqrt(gc_x * gc_x + gc_y * gc_y + 1e-16)


@njit(parallel=True)
def _cic_gather_3d_par(
    x: np.ndarray,
    n: int,
    G: int,
    L: float,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    rho_loc: np.ndarray,
    u_out: np.ndarray,
    grad_c_out: np.ndarray,
) -> None:
    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    g_max = float(G - 1)
    i_max = G - 2

    for i in prange(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        gz = (x[i, 2] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max
        if gz < 0.0:
            gz = 0.0
        elif gz > g_max:
            gz = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max
        k0 = int(math.floor(gz))
        if k0 < 0:
            k0 = 0
        elif k0 > i_max:
            k0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        fz = gz - float(k0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0
        if fz < 0.0:
            fz = 0.0
        elif fz > 1.0:
            fz = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz

        a000 = omx * omy * omz
        a100 = fx * omy * omz
        a010 = omx * fy * omz
        a110 = fx * fy * omz
        a001 = omx * omy * fz
        a101 = fx * omy * fz
        a011 = omx * fy * fz
        a111 = fx * fy * fz

        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1

        c_val = (
            a000 * c_grid[i0, j0, k0] + a100 * c_grid[i1, j0, k0]
            + a010 * c_grid[i0, j1, k0] + a110 * c_grid[i1, j1, k0]
            + a001 * c_grid[i0, j0, k1] + a101 * c_grid[i1, j0, k1]
            + a011 * c_grid[i0, j1, k1] + a111 * c_grid[i1, j1, k1]
        )
        p_val = (
            a000 * p_grid[i0, j0, k0] + a100 * p_grid[i1, j0, k0]
            + a010 * p_grid[i0, j1, k0] + a110 * p_grid[i1, j1, k0]
            + a001 * p_grid[i0, j0, k1] + a101 * p_grid[i1, j0, k1]
            + a011 * p_grid[i0, j1, k1] + a111 * p_grid[i1, j1, k1]
        )
        gc_x = (
            a000 * grad_x[i0, j0, k0] + a100 * grad_x[i1, j0, k0]
            + a010 * grad_x[i0, j1, k0] + a110 * grad_x[i1, j1, k0]
            + a001 * grad_x[i0, j0, k1] + a101 * grad_x[i1, j0, k1]
            + a011 * grad_x[i0, j1, k1] + a111 * grad_x[i1, j1, k1]
        )
        gc_y = (
            a000 * grad_y[i0, j0, k0] + a100 * grad_y[i1, j0, k0]
            + a010 * grad_y[i0, j1, k0] + a110 * grad_y[i1, j1, k0]
            + a001 * grad_y[i0, j0, k1] + a101 * grad_y[i1, j0, k1]
            + a011 * grad_y[i0, j1, k1] + a111 * grad_y[i1, j1, k1]
        )
        gc_z = (
            a000 * grad_z[i0, j0, k0] + a100 * grad_z[i1, j0, k0]
            + a010 * grad_z[i0, j1, k0] + a110 * grad_z[i1, j1, k0]
            + a001 * grad_z[i0, j0, k1] + a101 * grad_z[i1, j0, k1]
            + a011 * grad_z[i0, j1, k1] + a111 * grad_z[i1, j1, k1]
        )

        grad_c_out[i, 0] = gc_x
        grad_c_out[i, 1] = gc_y
        grad_c_out[i, 2] = gc_z
        u_out[i, 0] = c_val
        u_out[i, 1] = p_val
        u_out[i, 2] = rho_loc[i]
        u_out[i, 3] = math.sqrt(gc_x * gc_x + gc_y * gc_y + gc_z * gc_z + 1e-16)


@njit
def _cic_splat_2d_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    V_max: np.ndarray,
    n: int,
    G: int,
    L: float,
    K_m: float,
    K_mp: float,
    V_pmax: float,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
) -> None:
    for p in range(G):
        for q in range(G):
            rho_m[p, q] = 0.0
            kappa_c[p, q] = 0.0
            kappa_p[p, q] = 0.0
            s_c_neg[p, q] = 0.0

    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    inv_dx2 = inv_dx * inv_dx
    g_max = float(G - 1)
    i_max = G - 2

    for i in range(n):
        gx = (x[i, 0] + L) * inv_dx
        gy = (x[i, 1] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = omx * omy * inv_dx2
        a10 = fx * omy * inv_dx2
        a01 = omx * fy * inv_dx2
        a11 = fx * fy * inv_dx2
        i1 = i0 + 1
        j1 = j0 + 1

        mi = m[i]
        wi = w[i]
        ci = u[i, 0]
        if ci < 0.0:
            ci = 0.0
        pi = u[i, 1]
        if pi < 0.0:
            pi = 0.0
        vmax_i = V_max[i]
        v_pos = vmax_i if vmax_i > 0.0 else 0.0
        v_neg = -vmax_i if vmax_i < 0.0 else 0.0
        mm_c_denom = K_m + ci
        kc_i = wi * (v_pos / mm_c_denom)
        sc_neg_i = wi * (v_neg * ci / mm_c_denom)
        kp_i = wi * (V_pmax / (K_mp + pi))

        rho_m[i0, j0] += a00 * mi
        rho_m[i1, j0] += a10 * mi
        rho_m[i0, j1] += a01 * mi
        rho_m[i1, j1] += a11 * mi

        kappa_c[i0, j0] += a00 * kc_i
        kappa_c[i1, j0] += a10 * kc_i
        kappa_c[i0, j1] += a01 * kc_i
        kappa_c[i1, j1] += a11 * kc_i

        kappa_p[i0, j0] += a00 * kp_i
        kappa_p[i1, j0] += a10 * kp_i
        kappa_p[i0, j1] += a01 * kp_i
        kappa_p[i1, j1] += a11 * kp_i

        if sc_neg_i > 0.0:
            s_c_neg[i0, j0] += a00 * sc_neg_i
            s_c_neg[i1, j0] += a10 * sc_neg_i
            s_c_neg[i0, j1] += a01 * sc_neg_i
            s_c_neg[i1, j1] += a11 * sc_neg_i


@njit
def _cic_splat_3d_seq(
    x: np.ndarray,
    w: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    V_max: np.ndarray,
    n: int,
    G: int,
    L: float,
    K_m: float,
    K_mp: float,
    V_pmax: float,
    rho_m: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
) -> None:
    for i in range(G):
        for j in range(G):
            for k in range(G):
                rho_m[i, j, k] = 0.0
                kappa_c[i, j, k] = 0.0
                kappa_p[i, j, k] = 0.0
                s_c_neg[i, j, k] = 0.0

    dx_grid = (2.0 * L) / (G - 1)
    inv_dx = 1.0 / dx_grid
    inv_dx3 = inv_dx * inv_dx * inv_dx
    g_max = float(G - 1)
    i_max = G - 2

    for p in range(n):
        gx = (x[p, 0] + L) * inv_dx
        gy = (x[p, 1] + L) * inv_dx
        gz = (x[p, 2] + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > g_max:
            gx = g_max
        if gy < 0.0:
            gy = 0.0
        elif gy > g_max:
            gy = g_max
        if gz < 0.0:
            gz = 0.0
        elif gz > g_max:
            gz = g_max

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > i_max:
            i0 = i_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > i_max:
            j0 = i_max
        k0 = int(math.floor(gz))
        if k0 < 0:
            k0 = 0
        elif k0 > i_max:
            k0 = i_max

        fx = gx - float(i0)
        fy = gy - float(j0)
        fz = gz - float(k0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0
        if fz < 0.0:
            fz = 0.0
        elif fz > 1.0:
            fz = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz

        a000 = omx * omy * omz * inv_dx3
        a100 = fx * omy * omz * inv_dx3
        a010 = omx * fy * omz * inv_dx3
        a110 = fx * fy * omz * inv_dx3
        a001 = omx * omy * fz * inv_dx3
        a101 = fx * omy * fz * inv_dx3
        a011 = omx * fy * fz * inv_dx3
        a111 = fx * fy * fz * inv_dx3

        i1 = i0 + 1
        j1 = j0 + 1
        k1 = k0 + 1

        mi = m[p]
        wi = w[p]
        ci = u[p, 0]
        if ci < 0.0:
            ci = 0.0
        pi = u[p, 1]
        if pi < 0.0:
            pi = 0.0
        vmax_i = V_max[p]
        v_pos = vmax_i if vmax_i > 0.0 else 0.0
        v_neg = -vmax_i if vmax_i < 0.0 else 0.0
        mm_c_denom = K_m + ci
        kc_i = wi * (v_pos / mm_c_denom)
        sc_neg_i = wi * (v_neg * ci / mm_c_denom)
        kp_i = wi * (V_pmax / (K_mp + pi))

        rho_m[i0, j0, k0] += a000 * mi
        rho_m[i1, j0, k0] += a100 * mi
        rho_m[i0, j1, k0] += a010 * mi
        rho_m[i1, j1, k0] += a110 * mi
        rho_m[i0, j0, k1] += a001 * mi
        rho_m[i1, j0, k1] += a101 * mi
        rho_m[i0, j1, k1] += a011 * mi
        rho_m[i1, j1, k1] += a111 * mi

        kappa_c[i0, j0, k0] += a000 * kc_i
        kappa_c[i1, j0, k0] += a100 * kc_i
        kappa_c[i0, j1, k0] += a010 * kc_i
        kappa_c[i1, j1, k0] += a110 * kc_i
        kappa_c[i0, j0, k1] += a001 * kc_i
        kappa_c[i1, j0, k1] += a101 * kc_i
        kappa_c[i0, j1, k1] += a011 * kc_i
        kappa_c[i1, j1, k1] += a111 * kc_i

        kappa_p[i0, j0, k0] += a000 * kp_i
        kappa_p[i1, j0, k0] += a100 * kp_i
        kappa_p[i0, j1, k0] += a010 * kp_i
        kappa_p[i1, j1, k0] += a110 * kp_i
        kappa_p[i0, j0, k1] += a001 * kp_i
        kappa_p[i1, j0, k1] += a101 * kp_i
        kappa_p[i0, j1, k1] += a011 * kp_i
        kappa_p[i1, j1, k1] += a111 * kp_i

        if sc_neg_i > 0.0:
            s_c_neg[i0, j0, k0] += a000 * sc_neg_i
            s_c_neg[i1, j0, k0] += a100 * sc_neg_i
            s_c_neg[i0, j1, k0] += a010 * sc_neg_i
            s_c_neg[i1, j1, k0] += a110 * sc_neg_i
            s_c_neg[i0, j0, k1] += a001 * sc_neg_i
            s_c_neg[i1, j0, k1] += a101 * sc_neg_i
            s_c_neg[i0, j1, k1] += a011 * sc_neg_i
            s_c_neg[i1, j1, k1] += a111 * sc_neg_i


@njit(parallel=True)
def _pde_prepare_bath_2d_par(
    rho_m: np.ndarray,
    gamma_0: float,
    rho_seal: float,
    G: int,
    gamma_bath: np.ndarray,
) -> None:
    inv_seal = 1.0 / rho_seal
    for i in prange(G):
        for j in range(G):
            gamma_bath[i, j] = gamma_0 * math.exp(-rho_m[i, j] * inv_seal)


@njit(parallel=True)
def _pde_set_dirichlet_rhs_2d_par(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    gamma_bath: np.ndarray,
    s_c_neg: np.ndarray,
    c_ext: float,
    p_ext: float,
    dt_sub: float,
    G: int,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
) -> None:
    for j in range(G):
        c_grid[0, j] = c_ext
        c_grid[G - 1, j] = c_ext
        p_grid[0, j] = p_ext
        p_grid[G - 1, j] = p_ext
    for i in range(G):
        c_grid[i, 0] = c_ext
        c_grid[i, G - 1] = c_ext
        p_grid[i, 0] = p_ext
        p_grid[i, G - 1] = p_ext
    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            gb = gamma_bath[i, j]
            rhs_c[i, j] = c_grid[i, j] + dt_sub * (gb * c_ext + s_c_neg[i, j])
            rhs_p[i, j] = p_grid[i, j] + dt_sub * (gb * p_ext)


@njit(parallel=True)
def _pde_rb_sweep_2d_par(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    alpha_c: float,
    alpha_p: float,
    dt_sub: float,
    lambda_p: float,
    G: int,
    parity: int,
) -> None:
    four_ac = 4.0 * alpha_c
    four_ap = 4.0 * alpha_p
    for i in prange(1, G - 1):
        j_start = 1 + ((parity - (i + 1)) & 1)
        for j in range(j_start, G - 1, 2):
            gb = gamma_bath[i, j]
            nbr_c = c_grid[i - 1, j] + c_grid[i + 1, j] + c_grid[i, j - 1] + c_grid[i, j + 1]
            c_grid[i, j] = (rhs_c[i, j] + alpha_c * nbr_c) / (1.0 + dt_sub * (gb + kappa_c[i, j]) + four_ac)
            nbr_p = p_grid[i - 1, j] + p_grid[i + 1, j] + p_grid[i, j - 1] + p_grid[i, j + 1]
            p_grid[i, j] = (rhs_p[i, j] + alpha_p * nbr_p) / (1.0 + dt_sub * (gb + kappa_p[i, j] + lambda_p) + four_ap)


@njit(parallel=True)
def _pde_prepare_bath_3d_par(
    rho_m: np.ndarray,
    gamma_0: float,
    rho_seal: float,
    G: int,
    gamma_bath: np.ndarray,
) -> None:
    inv_seal = 1.0 / rho_seal
    for i in prange(G):
        for j in range(G):
            for k in range(G):
                gamma_bath[i, j, k] = gamma_0 * math.exp(-rho_m[i, j, k] * inv_seal)


@njit(parallel=True)
def _pde_set_dirichlet_rhs_3d_par(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    gamma_bath: np.ndarray,
    s_c_neg: np.ndarray,
    c_ext: float,
    p_ext: float,
    dt_sub: float,
    G: int,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
) -> None:
    for i in range(G):
        for j in range(G):
            c_grid[i, j, 0] = c_ext
            c_grid[i, j, G - 1] = c_ext
            p_grid[i, j, 0] = p_ext
            p_grid[i, j, G - 1] = p_ext
            c_grid[i, 0, j] = c_ext
            c_grid[i, G - 1, j] = c_ext
            p_grid[i, 0, j] = p_ext
            p_grid[i, G - 1, j] = p_ext
            c_grid[0, i, j] = c_ext
            c_grid[G - 1, i, j] = c_ext
            p_grid[0, i, j] = p_ext
            p_grid[G - 1, i, j] = p_ext

    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            for k in range(1, G - 1):
                gb = gamma_bath[i, j, k]
                rhs_c[i, j, k] = c_grid[i, j, k] + dt_sub * (gb * c_ext + s_c_neg[i, j, k])
                rhs_p[i, j, k] = p_grid[i, j, k] + dt_sub * (gb * p_ext)


@njit(parallel=True)
def _pde_rb_sweep_3d_par(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    alpha_c: float,
    alpha_p: float,
    dt_sub: float,
    lambda_p: float,
    G: int,
    parity: int,
) -> None:
    six_ac = 6.0 * alpha_c
    six_ap = 6.0 * alpha_p
    for i in prange(1, G - 1):
        for j in range(1, G - 1):
            k_start = 1 + ((parity - (i + j + 1)) & 1)
            for k in range(k_start, G - 1, 2):
                gb = gamma_bath[i, j, k]
                nbr_c = (
                    c_grid[i - 1, j, k] + c_grid[i + 1, j, k]
                    + c_grid[i, j - 1, k] + c_grid[i, j + 1, k]
                    + c_grid[i, j, k - 1] + c_grid[i, j, k + 1]
                )
                c_grid[i, j, k] = (rhs_c[i, j, k] + alpha_c * nbr_c) / (
                    1.0 + dt_sub * (gb + kappa_c[i, j, k]) + six_ac
                )
                nbr_p = (
                    p_grid[i - 1, j, k] + p_grid[i + 1, j, k]
                    + p_grid[i, j - 1, k] + p_grid[i, j + 1, k]
                    + p_grid[i, j, k - 1] + p_grid[i, j, k + 1]
                )
                p_grid[i, j, k] = (rhs_p[i, j, k] + alpha_p * nbr_p) / (
                    1.0 + dt_sub * (gb + kappa_p[i, j, k] + lambda_p) + six_ap
                )


def _run_pde_2d(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    cfg: SimConfig,
    G: int,
    L: float,
) -> None:
    dx = (2.0 * L) / (G - 1)
    dt_sub = cfg.dt / cfg.M_pde
    alpha_c = cfg.D_c * dt_sub / (dx * dx)
    alpha_p = cfg.D_p * dt_sub / (dx * dx)
    _pde_prepare_bath_2d_par(rho_m, cfg.gamma_0, cfg.rho_seal, G, gamma_bath)
    for _ in range(cfg.M_pde):
        _pde_set_dirichlet_rhs_2d_par(
            c_grid, p_grid, gamma_bath, s_c_neg, 1.0, 0.25, dt_sub, G, rhs_c, rhs_p
        )
        for _ in range(cfg.K_rb):
            _pde_rb_sweep_2d_par(
                c_grid, p_grid, rhs_c, rhs_p, gamma_bath, kappa_c, kappa_p,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 0,
            )
            _pde_rb_sweep_2d_par(
                c_grid, p_grid, rhs_c, rhs_p, gamma_bath, kappa_c, kappa_p,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 1,
            )


def _run_pde_3d(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rho_m: np.ndarray,
    gamma_bath: np.ndarray,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    s_c_neg: np.ndarray,
    rhs_c: np.ndarray,
    rhs_p: np.ndarray,
    cfg: SimConfig,
    G: int,
    L: float,
) -> None:
    dx = (2.0 * L) / (G - 1)
    dt_sub = cfg.dt / cfg.M_pde
    alpha_c = cfg.D_c * dt_sub / (dx * dx)
    alpha_p = cfg.D_p * dt_sub / (dx * dx)
    _pde_prepare_bath_3d_par(rho_m, cfg.gamma_0, cfg.rho_seal, G, gamma_bath)
    for _ in range(cfg.M_pde):
        _pde_set_dirichlet_rhs_3d_par(
            c_grid, p_grid, gamma_bath, s_c_neg, 1.0, 0.25, dt_sub, G, rhs_c, rhs_p
        )
        for _ in range(cfg.K_rb):
            _pde_rb_sweep_3d_par(
                c_grid, p_grid, rhs_c, rhs_p, gamma_bath, kappa_c, kappa_p,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 0,
            )
            _pde_rb_sweep_3d_par(
                c_grid, p_grid, rhs_c, rhs_p, gamma_bath, kappa_c, kappa_p,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 1,
            )


@njit(parallel=True)
def _state_update_par(
    x: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    F_mech: np.ndarray,
    grad_c: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    chi: np.ndarray,
    n: int,
    dim: int,
    dt: float,
    mu_mech: float,
    eps_g: float,
    bound: float,
    eta_deb: float,
    lambda_clr: float,
    x_out: np.ndarray,
    w_out: np.ndarray,
    d_out: np.ndarray,
) -> None:
    eps_g2 = eps_g * eps_g
    for i in prange(n):
        wi = w[i]
        di = d[i]
        chemo = wi * chi[i]
        gn2 = eps_g2
        for k in range(dim):
            gk = grad_c[i, k]
            gn2 += gk * gk
        inv_gn = 1.0 / math.sqrt(gn2)

        for k in range(dim):
            nx = x[i, k] + dt * (mu_mech * F_mech[i, k] + chemo * grad_c[i, k] * inv_gn)
            if nx < -bound:
                nx = -bound
            elif nx > bound:
                nx = bound
            x_out[i, k] = nx

        rp = r_prol[i]
        rd = r_death[i]
        wn = wi + dt * (rp - rd) * wi
        if wn < 0.0:
            wn = 0.0
        elif wn > 1.0:
            wn = 1.0
        w_out[i] = wn

        dn = di + dt * (eta_deb * rd * wi - lambda_clr * di)
        if dn < 0.0:
            dn = 0.0
        elif dn > 1.0:
            dn = 1.0
        d_out[i] = dn


# ==============================================================================
# Equivalence Verification (Numba vs PyTorch)
# ==============================================================================


def run_equivalence_checks(cfg: SimConfig, np_dtype: Any) -> Dict[str, Any]:
    torch_dtype = torch.float32 if np_dtype == np.float32 else torch.float64
    torch.manual_seed(7)
    rng = np.random.default_rng(7)

    # 1. M3TANCell equivalence (N=1024)
    n_test = 1024
    model = M3TANCell(cfg=cfg).to(dtype=torch_dtype).eval()
    u_np = rng.uniform(0.0, 1.5, size=(n_test, 4)).astype(np_dtype)
    z_np = rng.normal(0.0, 0.5, size=(n_test, 4)).astype(np_dtype)
    H_np = rng.uniform(0.0, 1.5, size=(n_test, cfg.W, 4)).astype(np_dtype)

    with torch.no_grad():
        zn_t, hn_t, out_t = model.forward_step(
            torch.from_numpy(u_np),
            torch.from_numpy(z_np),
            torch.from_numpy(H_np),
            cfg.dt,
        )
        zn_tile, hn_tile, out_tile = torch_tile_tan_step(
            torch.from_numpy(u_np),
            torch.from_numpy(z_np),
            torch.from_numpy(H_np),
            model,
            cfg.dt,
            tile_size=512,
        )

    weights = extract_m3_numpy_weights(model, dtype=np_dtype)
    z_next = np.empty_like(z_np)
    H_next = np.empty_like(H_np)
    V_max = np.empty((n_test,), dtype=np_dtype)
    r_prol = np.empty((n_test,), dtype=np_dtype)
    r_death = np.empty((n_test,), dtype=np_dtype)
    chi = np.empty((n_test,), dtype=np_dtype)

    _tan_cell_m3_fused_par(
        u_np, z_np, H_np, n_test, float(cfg.dt),
        weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
        weights.eps, weights.gamma,
        weights.q_w0, weights.q_b0, weights.q_w1, weights.q_b1,
        weights.k_w0, weights.k_b0, weights.k_w1, weights.k_b1,
        weights.v_w0, weights.v_b0, weights.v_w1, weights.v_b1,
        weights.W_s,
        weights.state_w0, weights.state_b0, weights.state_w1, weights.state_b1,
        weights.alpha_z, weights.lam,
        weights.ro_w0, weights.ro_b0, weights.ro_w1, weights.ro_b1,
        z_next, H_next, V_max, r_prol, r_death, chi,
    )

    errs = {
        "z_next": float(np.max(np.abs(z_next - zn_t.numpy()))),
        "H_next": float(np.max(np.abs(H_next - hn_t.numpy()))),
        "V_max": float(np.max(np.abs(V_max - out_t["V_max"].numpy()))),
        "r_prol": float(np.max(np.abs(r_prol - out_t["r_prol"].numpy()))),
        "r_death": float(np.max(np.abs(r_death - out_t["r_death"].numpy()))),
        "chi": float(np.max(np.abs(chi - out_t["chi"].numpy()))),
    }
    max_tan_err = max(errs.values())
    tile_err = float(
        max(
            np.max(np.abs(zn_tile.numpy() - zn_t.numpy())),
            np.max(np.abs(out_tile["r_prol"].numpy() - out_t["r_prol"].numpy())),
        )
    )

    # 2. 2D Mechanics equivalence against autograd-safe O(N^2) compute_soft_forces
    n_mech = 512
    x2, w2, d2, L2, _ = init_confluent_tissue(n_mech, 2, cfg, np_dtype, seed=99)
    m2 = np.clip(w2 + d2, 0.0, 1.0).astype(np_dtype)
    with torch.no_grad():
        f_ref, rho_ref = compute_soft_forces(
            torch.from_numpy(x2), torch.from_numpy(m2),
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
        )
    n_bx = max(1, int(math.ceil((2.0 * L2) / cfg.r_cut)))
    n_bins = n_bx * n_bx
    cell_bin = np.empty(n_mech, dtype=np.int32)
    bin_counts = np.empty(n_bins, dtype=np.int32)
    bin_offsets = np.empty(n_bins + 1, dtype=np.int32)
    bin_cursor = np.empty(n_bins, dtype=np.int32)
    sorted_idx = np.empty(n_mech, dtype=np.int32)
    _build_linear_csr_2d(
        x2, n_mech, L2, 1.0 / cfg.r_cut, n_bx,
        cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx,
    )
    f_numba = np.empty_like(x2)
    rho_numba = np.empty_like(m2)
    _mechanics_2d_indirect_par(
        x2, m2, n_mech, n_bx, cell_bin, bin_offsets, sorted_idx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, f_numba, rho_numba,
    )
    # Also check Morton-sorted mechanics equivalence
    keys = np.empty(n_mech, dtype=np.uint32)
    lin_bins = np.empty(n_mech, dtype=np.int32)
    perm_a = np.empty(n_mech, dtype=np.int32)
    perm_b = np.empty(n_mech, dtype=np.int32)
    keys_tmp = np.empty(n_mech, dtype=np.uint32)
    radix_hist = np.empty(1024, dtype=np.int32)
    bin_start = np.empty(n_bins, dtype=np.int32)
    bin_end = np.empty(n_bins, dtype=np.int32)
    x_morton = np.empty_like(x2)
    m_morton = np.empty_like(m2)
    cb_morton = np.empty(n_mech, dtype=np.int32)
    _morton_radix_sort_and_build_bins(
        x2, m2, n_mech, 2, L2, 1.0 / cfg.r_cut, n_bx,
        keys, lin_bins, perm_a, perm_b, keys_tmp, radix_hist,
        bin_start, bin_end, x_morton, m_morton, cb_morton,
    )
    f_morton = np.empty_like(x2)
    rho_morton = np.empty_like(m2)
    _mechanics_2d_sorted_par(
        x_morton, m_morton, n_mech, n_bx, cb_morton, bin_start, bin_end,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, f_morton, rho_morton,
    )
    mech_err = float(
        max(
            np.max(np.abs(f_numba - f_ref.numpy())),
            np.max(np.abs(rho_numba - rho_ref.numpy())),
            np.max(np.abs(f_morton - f_ref.numpy()[perm_a])),
            np.max(np.abs(rho_morton - rho_ref.numpy()[perm_a])),
        )
    )

    # 3. 2D CIC gather/gradient equivalence
    G_t = 64
    c_g = rng.uniform(0.2, 1.0, size=(G_t, G_t)).astype(np_dtype)
    p_g = rng.uniform(0.0, 0.25, size=(G_t, G_t)).astype(np_dtype)
    gx_arr = np.empty_like(c_g)
    gy_arr = np.empty_like(c_g)
    dx_g = (2.0 * L2) / (G_t - 1)
    _grid_grad_2d_par(c_g, G_t, dx_g, gx_arr, gy_arr)
    u_cic = np.empty((n_mech, 4), dtype=np_dtype)
    gc_cic = np.empty((n_mech, 2), dtype=np_dtype)
    _cic_gather_2d_par(x2, n_mech, G_t, L2, c_g, p_g, gx_arr, gy_arr, rho_numba, u_cic, gc_cic)
    with torch.no_grad():
        c_ref = torch_cic_gather(torch.from_numpy(c_g), torch.from_numpy(x2), L2).numpy()
        gc_ref = torch_cic_gradient(torch.from_numpy(c_g), torch.from_numpy(x2), L2).numpy()
        rho_splat_ref = torch_cic_splat(torch.from_numpy(x2), torch.from_numpy(m2), G_t, L2).numpy()
    rho_m_numba = np.empty_like(c_g)
    kc_numba = np.empty_like(c_g)
    kp_numba = np.empty_like(c_g)
    sc_numba = np.empty_like(c_g)
    _cic_splat_2d_seq(
        x2, w2, m2, u_cic, np.full((n_mech,), 0.002, dtype=np_dtype),
        n_mech, G_t, L2, cfg.K_m, cfg.K_mp, cfg.V_pmax,
        rho_m_numba, kc_numba, kp_numba, sc_numba,
    )
    cic_err = float(
        max(
            np.max(np.abs(u_cic[:, 0] - c_ref)),
            np.max(np.abs(gc_cic - gc_ref)),
            np.max(np.abs(rho_m_numba - rho_splat_ref)) / max(1.0, float(np.max(np.abs(rho_splat_ref)))),
        )
    )

    return {
        "max_abs_err": float(max_tan_err),
        "threshold": 1e-5,
        "passed": bool(max_tan_err < 1e-5),
        "tan_cell_per_output_max_abs_err": errs,
        "torch_tile_max_abs_err": tile_err,
        "mechanics_2d_max_abs_err": mech_err,
        "cic_2d_rel_or_abs_max_err": cic_err,
    }


# ==============================================================================
# Timing Helper
# ==============================================================================


def _stats_from_ms(samples_ms: List[float], N: int, flops: float, dram_bytes: float) -> Dict[str, Any]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    mn = float(np.min(arr))
    std = float(np.std(arr))
    med_s = med * 1e-3
    return {
        "median_ms": med,
        "mean_ms": mean,
        "min_ms": mn,
        "std_ms": std,
        "cells_per_sec": float(N / med_s) if med_s > 0.0 else 0.0,
        "effective_gflops": float((flops / med_s) / 1e9) if med_s > 0.0 else 0.0,
        "effective_bw_gb_s": float((dram_bytes / med_s) / 1e9) if med_s > 0.0 else 0.0,
        "analytical_flops": float(flops),
        "analytical_dram_bytes": float(dram_bytes),
    }


def _time_fn(fn, n_warmup: int, n_iters: int) -> List[float]:
    for _ in range(n_warmup):
        fn()
    out: List[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


# ==============================================================================
# Benchmark Runner for (N, dim)
# ==============================================================================


def benchmark_scale_dim(
    N: int,
    dim: int,
    cfg: SimConfig,
    np_dtype: Any,
    torch_dtype: torch.dtype,
    m3_model: M3TANCell,
    m1_model: M1OverparamMLP,
    sweep_configs: List[Tuple[int, Dict[str, Any]]],
    n_warmup: int,
    n_iters: int,
    quick: bool,
) -> Dict[str, Any]:
    dtype_bytes = np.dtype(np_dtype).itemsize
    G = default_grid_size(N, dim=dim)
    x, w, d, L, radius = init_confluent_tissue(N, dim, cfg, np_dtype, seed=42)
    m = np.clip(w + d, 0.0, 1.0).astype(np_dtype)
    inv_h_bin = 1.0 / cfg.r_cut
    n_bins_x = max(1, int(math.ceil((2.0 * L) / cfg.r_cut)))
    n_bins = n_bins_x ** dim

    acct = compute_1m_accounting(N=N, dim=dim, G=G, L=L, dtype_bytes=dtype_bytes)

    # Cell-list CSR buffers (linear + Morton)
    cell_bin = np.empty(N, dtype=np.int32)
    bin_counts = np.empty(n_bins, dtype=np.int32)
    bin_offsets = np.empty(n_bins + 1, dtype=np.int32)
    bin_cursor = np.empty(n_bins, dtype=np.int32)
    sorted_idx = np.empty(N, dtype=np.int32)

    x_lin = np.empty_like(x)
    m_lin = np.empty_like(m)
    cell_bin_lin = np.empty(N, dtype=np.int32)
    bin_start_lin = np.empty(n_bins, dtype=np.int32)
    bin_end_lin = np.empty(n_bins, dtype=np.int32)

    keys = np.empty(N, dtype=np.uint32)
    lin_bins = np.empty(N, dtype=np.int32)
    perm_a = np.empty(N, dtype=np.int32)
    perm_b = np.empty(N, dtype=np.int32)
    keys_tmp = np.empty(N, dtype=np.uint32)
    radix_hist = np.empty(1024, dtype=np.int32)
    bin_start_m = np.empty(n_bins, dtype=np.int32)
    bin_end_m = np.empty(n_bins, dtype=np.int32)
    x_morton = np.empty_like(x)
    m_morton = np.empty_like(m)
    cell_bin_morton = np.empty(N, dtype=np.int32)

    F_mech = np.empty_like(x)
    rho_loc = np.empty_like(m)
    F_mech_s = np.empty_like(x)
    rho_loc_s = np.empty_like(m)

    # Populate once for diagnostic neighbor counts & mechanics runs
    if dim == 2:
        _build_linear_csr_2d(x, N, L, inv_h_bin, n_bins_x, cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx)
    else:
        _build_linear_csr_3d(x, N, L, inv_h_bin, n_bins_x, cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx)
    _permute_particles_soa(x, m, sorted_idx, N, dim, x_lin, m_lin)
    for p in range(N):
        cell_bin_lin[p] = cell_bin[sorted_idx[p]]
    bin_start_lin[:] = bin_offsets[:-1]
    bin_end_lin[:] = bin_offsets[1:]

    _morton_radix_sort_and_build_bins(
        x, m, N, dim, L, inv_h_bin, n_bins_x,
        keys, lin_bins, perm_a, perm_b, keys_tmp, radix_hist,
        bin_start_m, bin_end_m, x_morton, m_morton, cell_bin_morton,
    )

    # Exact runtime candidate / neighbor diagnostic
    cand_counts = np.empty(N, dtype=np.int64)
    nbr_counts = np.empty(N, dtype=np.int64)
    _count_neighbors_diag(
        x_morton, N, dim, n_bins_x, cell_bin_morton, bin_start_m, bin_end_m,
        cfg.r_cut, cand_counts, nbr_counts,
    )
    avg_cands_actual = float(np.mean(cand_counts))
    avg_nbrs_actual = float(np.mean(nbr_counts))
    flops_per_cand = 3 * dim + 6
    flops_per_nbr = 20 + 2 * dim
    actual_mech_flops = float(N) * (
        avg_cands_actual * flops_per_cand + avg_nbrs_actual * flops_per_nbr + 6.0
    )

    # PDE & CIC grids
    grid_shape = (G, G) if dim == 2 else (G, G, G)
    c_grid = np.full(grid_shape, 0.85, dtype=np_dtype)
    p_grid = np.full(grid_shape, 0.10, dtype=np_dtype)
    grad_x = np.empty(grid_shape, dtype=np_dtype)
    grad_y = np.empty(grid_shape, dtype=np_dtype)
    grad_z = np.empty(grid_shape, dtype=np_dtype) if dim == 3 else None
    rho_m = np.empty(grid_shape, dtype=np_dtype)
    gamma_bath = np.empty(grid_shape, dtype=np_dtype)
    kappa_c = np.empty(grid_shape, dtype=np_dtype)
    kappa_p = np.empty(grid_shape, dtype=np_dtype)
    s_c_neg = np.empty(grid_shape, dtype=np_dtype)
    rhs_c = np.empty(grid_shape, dtype=np_dtype)
    rhs_p = np.empty(grid_shape, dtype=np_dtype)

    u = np.empty((N, 4), dtype=np_dtype)
    grad_c = np.empty((N, dim), dtype=np_dtype)
    z = np.zeros((N, cfg.d_z), dtype=np_dtype)
    H = np.full((N, cfg.W, cfg.d_u), 0.75, dtype=np_dtype)
    z_next = np.empty_like(z)
    H_next = np.empty_like(H)
    V_max = np.full((N,), 0.002, dtype=np_dtype)
    r_prol = np.empty((N,), dtype=np_dtype)
    r_death = np.empty((N,), dtype=np_dtype)
    chi = np.empty((N,), dtype=np_dtype)
    x_next = np.empty_like(x)
    w_next = np.empty_like(w)
    d_next = np.empty_like(d)

    weights = extract_m3_numpy_weights(m3_model, dtype=np_dtype)
    dx_grid = (2.0 * L) / (G - 1)

    # ---- Stage functions ----
    def fn_cell_list_sort():
        _morton_radix_sort_and_build_bins(
            x, m, N, dim, L, inv_h_bin, n_bins_x,
            keys, lin_bins, perm_a, perm_b, keys_tmp, radix_hist,
            bin_start_m, bin_end_m, x_morton, m_morton, cell_bin_morton,
        )

    def fn_linear_sort():
        if dim == 2:
            _build_linear_csr_2d(
                x, N, L, inv_h_bin, n_bins_x, cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx
            )
        else:
            _build_linear_csr_3d(
                x, N, L, inv_h_bin, n_bins_x, cell_bin, bin_counts, bin_offsets, bin_cursor, sorted_idx
            )

    def fn_mech_morton():
        if dim == 2:
            _mechanics_2d_sorted_par(
                x_morton, m_morton, N, n_bins_x, cell_bin_morton, bin_start_m, bin_end_m,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_mech_s, rho_loc_s,
            )
        else:
            _mechanics_3d_sorted_par(
                x_morton, m_morton, N, n_bins_x, cell_bin_morton, bin_start_m, bin_end_m,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_mech_s, rho_loc_s,
            )

    def fn_mech_linear_indirect():
        if dim == 2:
            _mechanics_2d_indirect_par(
                x, m, N, n_bins_x, cell_bin, bin_offsets, sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_mech, rho_loc,
            )
        else:
            _mechanics_3d_indirect_par(
                x, m, N, n_bins_x, cell_bin, bin_offsets, sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_mech, rho_loc,
            )

    def fn_mech_linear_sorted():
        if dim == 2:
            _mechanics_2d_sorted_par(
                x_lin, m_lin, N, n_bins_x, cell_bin_lin, bin_start_lin, bin_end_lin,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_mech_s, rho_loc_s,
            )
        else:
            _mechanics_3d_sorted_par(
                x_lin, m_lin, N, n_bins_x, cell_bin_lin, bin_start_lin, bin_end_lin,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_mech_s, rho_loc_s,
            )

    def fn_cic_morton():
        if dim == 2:
            _grid_grad_2d_par(c_grid, G, dx_grid, grad_x, grad_y)
            _cic_gather_2d_par(x_morton, N, G, L, c_grid, p_grid, grad_x, grad_y, rho_loc_s, u, grad_c)
            _cic_splat_2d_seq(
                x_morton, w, m_morton, u, V_max, N, G, L, cfg.K_m, cfg.K_mp, cfg.V_pmax,
                rho_m, kappa_c, kappa_p, s_c_neg,
            )
        else:
            _grid_grad_3d_par(c_grid, G, dx_grid, grad_x, grad_y, grad_z)
            _cic_gather_3d_par(x_morton, N, G, L, c_grid, p_grid, grad_x, grad_y, grad_z, rho_loc_s, u, grad_c)
            _cic_splat_3d_seq(
                x_morton, w, m_morton, u, V_max, N, G, L, cfg.K_m, cfg.K_mp, cfg.V_pmax,
                rho_m, kappa_c, kappa_p, s_c_neg,
            )

    def fn_tan_fused():
        _tan_cell_m3_fused_par(
            u, z, H, N, float(cfg.dt),
            weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
            weights.eps, weights.gamma,
            weights.q_w0, weights.q_b0, weights.q_w1, weights.q_b1,
            weights.k_w0, weights.k_b0, weights.k_w1, weights.k_b1,
            weights.v_w0, weights.v_b0, weights.v_w1, weights.v_b1,
            weights.W_s,
            weights.state_w0, weights.state_b0, weights.state_w1, weights.state_b1,
            weights.alpha_z, weights.lam,
            weights.ro_w0, weights.ro_b0, weights.ro_w1, weights.ro_b1,
            z_next, H_next, V_max, r_prol, r_death, chi,
        )

    u_t = torch.from_numpy(u)
    z_t = torch.from_numpy(z)
    H_t = torch.from_numpy(H)

    def fn_tan_pytorch():
        with torch.no_grad():
            torch_tile_tan_step(u_t, z_t, H_t, m3_model, cfg.dt, tile_size=1024)

    def fn_pde():
        if dim == 2:
            _run_pde_2d(c_grid, p_grid, rho_m, gamma_bath, kappa_c, kappa_p, s_c_neg, rhs_c, rhs_p, cfg, G, L)
        else:
            _run_pde_3d(c_grid, p_grid, rho_m, gamma_bath, kappa_c, kappa_p, s_c_neg, rhs_c, rhs_p, cfg, G, L)

    def fn_state_update():
        _state_update_par(
            x_morton, w, d, F_mech_s, grad_c, r_prol, r_death, chi,
            N, dim, cfg.dt, cfg.mu_mech, cfg.eps_g, L - cfg.r_eq, cfg.eta_deb, cfg.lambda_clr,
            x_next, w_next, d_next,
        )

    def fn_total_step():
        fn_cell_list_sort()
        fn_mech_morton()
        fn_cic_morton()
        fn_tan_fused()
        fn_pde()
        fn_state_update()

    # Initialize `u` cleanly before standalone TAN-Cell benchmark
    fn_mech_morton()
    fn_cic_morton()

    t_sort = _time_fn(fn_cell_list_sort, n_warmup, n_iters)
    t_lin_sort = _time_fn(fn_linear_sort, n_warmup, n_iters)
    t_mech_morton = _time_fn(fn_mech_morton, n_warmup, n_iters)
    t_mech_lin_ind = _time_fn(fn_mech_linear_indirect, n_warmup, n_iters)
    t_mech_lin_srt = _time_fn(fn_mech_linear_sorted, n_warmup, n_iters)
    t_cic = _time_fn(fn_cic_morton, n_warmup, n_iters)
    t_tan_fused = _time_fn(fn_tan_fused, n_warmup, n_iters)
    t_tan_pt = _time_fn(fn_tan_pytorch, max(1, n_warmup), max(2, min(n_iters, 5)) if N == 100000 else n_iters)
    t_pde = _time_fn(fn_pde, n_warmup, n_iters)
    t_state = _time_fn(fn_state_update, n_warmup, n_iters)
    t_total = _time_fn(fn_total_step, n_warmup, n_iters)

    # Parameter sweep P in {300, 578, 1000, 4000} and M1 (68,360)
    # Run once per N (on 3D call or shared; compute on both or keep fast)
    p_sweep: Dict[str, Any] = {}
    sweep_iters = 2 if quick else (4 if N == 100000 else 8)
    for p_label, sw in sweep_configs:
        def _fn_sw(sw=sw):
            _tan_cell_param_sweep_par(
                u, z, H, N,
                sw["n_heads"], sw["d_c"], sw["h_state"], sw["h_ro"], float(cfg.dt),
                cfg.V_max_cap, cfg.r_prol_cap, cfg.r_death_cap, cfg.chi_cap,
                sw["eps"], sw["gamma"], sw["q_w"], sw["q_b"], sw["k_w"], sw["k_b"],
                sw["v_w"], sw["v_b"], sw["W_s"],
                sw["state_w0"], sw["state_b0"], sw["state_w1"], sw["state_b1"],
                sw["alpha_z"], sw["lam"],
                sw["ro_w0"], sw["ro_b0"], sw["ro_w1"], sw["ro_b1"],
                z_next, H_next, V_max, r_prol, r_death, chi,
            )

        t_sw = _time_fn(_fn_sw, 1, sweep_iters)
        # Analytical FLOPs for parametric TAN-Cell (W=5, d_u=4, d_z=4, d_v=2)
        nh = sw["n_heads"]
        dc = sw["d_c"]
        hs = sw["h_state"]
        hr = sw["h_ro"]
        de = 4 + 2 * dc + 4
        sw_flops_cell = (
            (5 * 4 + 3 * 4)
            + nh * (16 + 40 + 80 + 15 + 45 + 20)
            + (8 * dc + 5 * dc + dc)
            + ((2 * de + 1) * hs + 2 * hs * 4 + 5 * 4)
            + (2 * 8 * hr + hr + 2 * hr * 4 + 6 * 4)
        )
        p_sweep[p_label] = _stats_from_ms(
            t_sw, N, float(N) * sw_flops_cell, acct["dram_bytes_per_step"]["tan_cell"]
        )
        p_sweep[p_label]["params"] = int(
            4 + nh * (4 + 5 * 2 + 11) + 4 * dc + (de + 1) * hs + (hs + 1) * 4 + 8 + (9) * hr + 4 * (hr + 1)
        )

    # M1OverparamMLP comparison (68,360 params): PyTorch BLAS vs Numba thread-private
    m1_weights = extract_m3_numpy_weights(m1_model, dtype=np_dtype)
    m1_flops_total = float(N) * (2.0 * 68360.0)
    m1_dram_bytes = float(N) * (2 * (4 + 20) + 28 + 8) * dtype_bytes + 68360.0 * dtype_bytes

    def _fn_m1_pt():
        with torch.no_grad():
            m1_model.forward_step(u_t, z_t, H_t, cfg.dt)

    m1_tile = 1024
    m1_inp_buf = np.empty((m1_tile, 4 + cfg.W * 4 + 4), dtype=np_dtype)
    m1_h0_buf = np.empty((m1_tile, 192), dtype=np_dtype)
    m1_h1_buf = np.empty((m1_tile, 192), dtype=np_dtype)
    m1_h2_buf = np.empty((m1_tile, 128), dtype=np_dtype)

    def _fn_m1_nb():
        for start in range(0, N, m1_tile):
            tile_n = min(m1_tile, N - start)
            _m1_overparam_numba_tile_par(
                u, z, H, start, tile_n, cfg.W, float(cfg.dt),
                m1_weights.m1_w0, m1_weights.m1_b0,
                m1_weights.m1_w1, m1_weights.m1_b1,
                m1_weights.m1_w2, m1_weights.m1_b2,
                m1_weights.m1_w3, m1_weights.m1_b3,
                m1_inp_buf, m1_h0_buf, m1_h1_buf, m1_h2_buf,
                z_next, H_next, V_max, r_prol, r_death, chi,
            )

    m1_iters = 2 if (quick or N == 100000) else 5
    t_m1_pt = _time_fn(_fn_m1_pt, 1, m1_iters)
    t_m1_nb = _time_fn(_fn_m1_nb, 1, 2 if N == 100000 else m1_iters)

    # Build stage stats
    fl = acct["flops"]
    dr = acct["dram_bytes_per_step"]
    # Total analytical flops replacing infinite-bulk mechanics with actual confluent-ball/disk flops
    total_actual_flops = (
        fl["cell_list"] + actual_mech_flops + fl["cic_ops"]
        + fl["tan_cell"] + fl["pde_rb_gs"] + fl["state_update"]
    )

    stages = {
        "cell_list_sort": _stats_from_ms(t_sort, N, fl["cell_list"], dr["binning"]),
        "mechanics": _stats_from_ms(t_mech_morton, N, actual_mech_flops, dr["mechanics"]),
        "cic": _stats_from_ms(t_cic, N, fl["cic_ops"], dr["cic_ops"]),
        "tan_cell_fused": _stats_from_ms(t_tan_fused, N, fl["tan_cell"], dr["tan_cell"]),
        "tan_cell_pytorch_tile": _stats_from_ms(t_tan_pt, N, fl["tan_cell"], dr["tan_cell"]),
        "pde_rb_gs": _stats_from_ms(t_pde, N, fl["pde_rb_gs"], dr["pde_rb_gs"]),
        "state_update": _stats_from_ms(t_state, N, fl["state_update"], dr["state_update"]),
        "total_step": _stats_from_ms(t_total, N, total_actual_flops, dr["total_bytes"]),
    }

    # Stage percentages of total_step median
    total_med = stages["total_step"]["median_ms"]
    stage_pct = {
        k: (stages[k]["median_ms"] / total_med * 100.0 if total_med > 0 else 0.0)
        for k in ("cell_list_sort", "mechanics", "cic", "tan_cell_fused", "pde_rb_gs", "state_update")
    }

    # Memory footprint (allocated arrays + process RSS)
    array_bytes = (
        x.nbytes + w.nbytes + d.nbytes + m.nbytes
        + x_morton.nbytes + m_morton.nbytes + F_mech_s.nbytes + rho_loc_s.nbytes
        + cell_bin_morton.nbytes + bin_start_m.nbytes + bin_end_m.nbytes
        + keys.nbytes + lin_bins.nbytes + perm_a.nbytes + perm_b.nbytes + keys_tmp.nbytes
        + u.nbytes + grad_c.nbytes + z.nbytes + H.nbytes + z_next.nbytes + H_next.nbytes
        + V_max.nbytes + r_prol.nbytes + r_death.nbytes + chi.nbytes
        + c_grid.nbytes + p_grid.nbytes + grad_x.nbytes + grad_y.nbytes
        + (grad_z.nbytes if grad_z is not None else 0)
        + rho_m.nbytes + gamma_bath.nbytes + kappa_c.nbytes + kappa_p.nbytes
        + s_c_neg.nbytes + rhs_c.nbytes + rhs_p.nbytes
    )

    m3_med_ms = stages["tan_cell_fused"]["median_ms"]
    pt_tile_med_ms = stages["tan_cell_pytorch_tile"]["median_ms"]
    m1_pt_stats = _stats_from_ms(t_m1_pt, N, m1_flops_total, m1_dram_bytes)
    m1_nb_stats = _stats_from_ms(t_m1_nb, N, m1_flops_total, m1_dram_bytes)

    p_sweep["P=578 (M3TANCell)"] = {**stages["tan_cell_fused"], "params": 578}

    lin_ind_med = float(np.median(t_mech_lin_ind))
    lin_srt_med = float(np.median(t_mech_lin_srt))
    morton_med = float(np.median(t_mech_morton))

    return {
        "N": int(N),
        "dim": int(dim),
        "G": int(G),
        "L": float(L),
        "tissue_radius": float(radius),
        "bins_per_axis": int(n_bins_x),
        "n_bins_total": int(n_bins),
        "avg_candidates_per_cell_actual": avg_cands_actual,
        "avg_neighbors_per_cell_actual": avg_nbrs_actual,
        "median_ms": stages["total_step"]["median_ms"],
        "mean_ms": stages["total_step"]["mean_ms"],
        "min_ms": stages["total_step"]["min_ms"],
        "std_ms": stages["total_step"]["std_ms"],
        "cells_per_sec": stages["total_step"]["cells_per_sec"],
        "effective_gflops": stages["total_step"]["effective_gflops"],
        "effective_bw_gb_s": stages["total_step"]["effective_bw_gb_s"],
        "memory_mb": float(array_bytes / (1024.0 ** 2)),
        "accounting_memory_mb": float(acct["memory_bytes"]["total_mb"]),
        "process_rss_mb": float(_get_process_rss_bytes() / (1024.0 ** 2)),
        "stage_pct": stage_pct,
        "stages": stages,
        "morton_vs_linear_mechanics": {
            "linear_sort_ms": float(np.median(t_lin_sort)),
            "morton_sort_ms": float(np.median(t_sort)),
            "linear_indirect_mechanics_ms": lin_ind_med,
            "linear_sorted_mechanics_ms": lin_srt_med,
            "morton_sorted_mechanics_ms": morton_med,
            "speedup_morton_vs_linear_indirect": float(lin_ind_med / morton_med) if morton_med > 0 else 0.0,
            "speedup_morton_vs_linear_sorted": float(lin_srt_med / morton_med) if morton_med > 0 else 0.0,
        },
        "tan_cell_p_sweep": p_sweep,
        "m1_comparison": {
            "m3_fused_numba_ms": m3_med_ms,
            "m3_pytorch_tile_ms": pt_tile_med_ms,
            "m3_numba_vs_pytorch_speedup": float(pt_tile_med_ms / m3_med_ms) if m3_med_ms > 0 else 0.0,
            "m1_params": 68360,
            "m1_pytorch": m1_pt_stats,
            "m1_numba": m1_nb_stats,
            "m1_pytorch_vs_m3_fused_ratio": float(m1_pt_stats["median_ms"] / m3_med_ms) if m3_med_ms > 0 else 0.0,
            "m1_numba_vs_m3_fused_ratio": float(m1_nb_stats["median_ms"] / m3_med_ms) if m3_med_ms > 0 else 0.0,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track 4 local CPU micro-benchmark for TAN-Cell + Cell-List + 2D/3D PDE."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: theory_teamwork/scripts_t4/bench_t4_cpu_results.json)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke run covering all N in {1000,10000,100000} 2D+3D with 1 warmup + 2 timed iters.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Floating-point precision (default: float32).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np_dtype = np.float32 if args.dtype == "float32" else np.float64
    torch_dtype = torch.float32 if args.dtype == "float32" else torch.float64

    cfg = SimConfig()
    m3_model = M3TANCell(cfg=cfg).to(dtype=torch_dtype).eval()
    m1_model = M1OverparamMLP(cfg=cfg).to(dtype=torch_dtype).eval()

    sweep_configs = [
        ("P=300", _make_parametric_tan_weights(1, 13, 2, np_dtype, seed=101)),
        ("P=1000", _make_parametric_tan_weights(2, 33, 17, np_dtype, seed=102)),
        ("P=4000", _make_parametric_tan_weights(4, 104, 64, np_dtype, seed=103)),
    ]

    print(f"[T4 CPU Bench] dtype={args.dtype}, quick={args.quick}, numba_layer={numba.config.THREADING_LAYER}")
    eq_check = run_equivalence_checks(cfg, np_dtype)
    print(f"[T4 CPU Bench] Equivalence check: max_abs_err={eq_check['max_abs_err']:.3e} (passed={eq_check['passed']})")
    if not eq_check["passed"]:
        raise RuntimeError(f"Equivalence check failed: {eq_check}")

    stream_probe = run_stream_probe(np_dtype)
    print(
        f"[T4 CPU Bench] STREAM probe ({stream_probe['per_array_mb']:.1f} MB/arr): "
        f"Copy={stream_probe['copy_gb_s']:.2f} GB/s, Triad={stream_probe['triad_gb_s']:.2f} GB/s"
    )

    hardware = {
        "cpu_model": _detect_cpu_model(),
        "physical_cpus": int(psutil.cpu_count(logical=False) or 0),
        "logical_cpus": int(os.cpu_count() or 0),
        "ram_bytes": int(psutil.virtual_memory().total),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "numba_version": numba.__version__,
        "numba_threading_layer": str(numba.config.THREADING_LAYER),
        "dtype": args.dtype,
        "stream_probe": stream_probe,
    }

    config_dict = {
        "L": cfg.L,
        "G": cfg.G,
        "dt": cfg.dt,
        "l0_um": cfg.l0_um,
        "M_pde": cfg.M_pde,
        "K_rb": cfg.K_rb,
        "D_c": cfg.D_c,
        "D_p": cfg.D_p,
        "K_m": cfg.K_m,
        "K_mp": cfg.K_mp,
        "lambda_p": cfg.lambda_p,
        "V_pmax": cfg.V_pmax,
        "gamma_0": cfg.gamma_0,
        "rho_seal": cfg.rho_seal,
        "r_eq": cfg.r_eq,
        "r_cut": cfg.r_cut,
        "k_rep": cfg.k_rep,
        "k_adh": cfg.k_adh,
        "mu_mech": cfg.mu_mech,
        "eps_g": cfg.eps_g,
        "W": cfg.W,
        "d_u": cfg.d_u,
        "d_z": cfg.d_z,
        "V_max_cap": cfg.V_max_cap,
        "r_prol_cap": cfg.r_prol_cap,
        "r_death_cap": cfg.r_death_cap,
        "chi_cap": cfg.chi_cap,
    }

    benchmarks: Dict[str, Any] = {}
    for N in (1000, 10000, 100000):
        n_warmup = 1 if args.quick else 3
        n_iters = 2 if args.quick else (12 if N <= 10000 else 7)

        res_2d = benchmark_scale_dim(
            N, 2, cfg, np_dtype, torch_dtype, m3_model, m1_model, sweep_configs,
            n_warmup=n_warmup, n_iters=n_iters, quick=args.quick,
        )
        res_3d = benchmark_scale_dim(
            N, 3, cfg, np_dtype, torch_dtype, m3_model, m1_model, sweep_configs,
            n_warmup=n_warmup, n_iters=n_iters, quick=args.quick,
        )
        benchmarks[str(N)] = {"2d": res_2d, "3d": res_3d}
        print(
            f"[T4 CPU Bench] N={N:>6}: "
            f"2D={res_2d['median_ms']:.2f} ms ({res_2d['cells_per_sec']/1e6:.2f}M cells/s, "
            f"Morton speedup={res_2d['morton_vs_linear_mechanics']['speedup_morton_vs_linear_indirect']:.2f}x) | "
            f"3D={res_3d['median_ms']:.2f} ms ({res_3d['cells_per_sec']/1e6:.2f}M cells/s, "
            f"Morton speedup={res_3d['morton_vs_linear_mechanics']['speedup_morton_vs_linear_indirect']:.2f}x)"
        )

    payload = {
        "hardware": hardware,
        "config": config_dict,
        "quick_mode": bool(args.quick),
        "equivalence_check": eq_check,
        "benchmarks": benchmarks,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[T4 CPU Bench] Saved results to {out_path}")


if __name__ == "__main__":
    main()
