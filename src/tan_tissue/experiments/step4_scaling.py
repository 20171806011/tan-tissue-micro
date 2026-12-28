"""Step 4: Strict O(N) CPU scaling benchmark, GPU-ready equivalence, and N=10^6 accounting.

1. Benchmarks Numba @njit(parallel=True) HardDiscreteSimulator across
   N in [1_000, 10_000, 100_000] (L=sqrt(N/1000), G=round(64*sqrt(N/1000)),
   20 steps after JIT warmup), measuring wall-clock ms/step, cells-steps/sec,
   peak RSS MB, and log-log scaling exponent alpha (T(N) ~ N^alpha).
2. Verifies gpu_kernels.torch_tile_tan_step equivalence (< 1e-5 max abs diff)
   against M3TANCell.forward_step and HardDiscreteSimulator/hard_tan_step, and
   logs TRITON_AVAILABLE.
3. Computes exact 2D and 3D arithmetic, memory, DRAM bandwidth, and GPU roofline
   accounting at N = 1,000,000 via accounting.compute_1m_accounting.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import torch

from tan_tissue.accounting import compute_1m_accounting
from tan_tissue.config import SimConfig
from tan_tissue.gpu_kernels import TRITON_AVAILABLE, torch_tile_tan_step
from tan_tissue.hard_rollout import (
    HardDiscreteSimulator,
    extract_m3_numpy_weights,
    hard_tan_step,
)
from tan_tissue.models import M3TANCell, count_parameters
from tan_tissue.soft_sim import SoftTissueSimulator

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None


def _get_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using psutil or Windows GetProcessMemoryInfo."""
    if psutil is not None:
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        rss_mb = float(mem.rss) / (1024.0 ** 2)
        peak_mb = float(getattr(mem, "peak_wset", mem.rss)) / (1024.0 ** 2)
        return rss_mb, peak_mb

    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(pmc), pmc.cb
        ):
            return (
                float(pmc.WorkingSetSize) / (1024.0 ** 2),
                float(pmc.PeakWorkingSetSize) / (1024.0 ** 2),
            )
    return 0.0, 0.0


def _load_m3_model(
    output_dir: Path, m3_checkpoint: str | Path | dict[str, Any] | None
) -> tuple[M3TANCell, str]:
    cfg = SimConfig()
    model = M3TANCell(cfg)

    if isinstance(m3_checkpoint, dict):
        sd = m3_checkpoint.get("state_dict", m3_checkpoint)
        model.load_state_dict(sd)
        model.eval()
        return model, "in_memory_state_dict"

    cand_paths: list[Path] = []
    if m3_checkpoint is not None:
        cand_paths.append(Path(m3_checkpoint))
    else:
        cand_paths.append(output_dir / "checkpoints" / "step1_M3_best.pt")
        cand_paths.append(output_dir / "checkpoints" / "step3_M3_browning.pt")

    for p in cand_paths:
        if p.exists():
            payload = torch.load(p, map_location="cpu", weights_only=False)
            sd = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            model.load_state_dict(sd)
            model.eval()
            return model, str(p)

    model.eval()
    return model, "fresh_initialized_M3"


def _verify_equivalence(model: M3TANCell, cfg: SimConfig) -> dict[str, Any]:
    """Check < 1e-5 equivalence across PyTorch M3, torch_tile_tan_step, and Numba HardDiscrete."""
    model.eval()
    weights = extract_m3_numpy_weights(model, dtype=np.float64)

    rng = np.random.default_rng(20261225)
    n_test = 256
    u_np = rng.uniform(0.0, 1.0, size=(n_test, 4)).astype(np.float64)
    z_np = rng.uniform(-0.5, 0.5, size=(n_test, 4)).astype(np.float64)
    H_np = rng.uniform(0.0, 1.0, size=(n_test, cfg.W, 4)).astype(np.float64)

    u_t = torch.from_numpy(u_np.astype(np.float32))
    z_t = torch.from_numpy(z_np.astype(np.float32))
    H_t = torch.from_numpy(H_np.astype(np.float32))

    with torch.no_grad():
        z_ref, H_ref, out_ref = model.forward_step(u_t, z_t, H_t, cfg.dt)
        z_tile, H_tile, out_tile = torch_tile_tan_step(
            u_t, z_t, H_t, model, cfg.dt, tile_size=64
        )

    z_numba, H_numba, out_numba = hard_tan_step(u_np, z_np, H_np, weights, cfg.dt)

    def _max_abs(a: Any, b: Any) -> float:
        a_np = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
        b_np = b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
        return float(np.max(np.abs(a_np - b_np)))

    tile_vs_m3 = {
        "z_next": _max_abs(z_tile, z_ref),
        "H_next": _max_abs(H_tile, H_ref),
        "V_max": _max_abs(out_tile["V_max"], out_ref["V_max"]),
        "r_prol": _max_abs(out_tile["r_prol"], out_ref["r_prol"]),
        "r_death": _max_abs(out_tile["r_death"], out_ref["r_death"]),
        "chi": _max_abs(out_tile["chi"], out_ref["chi"]),
    }
    numba_vs_m3 = {
        "z_next": _max_abs(z_numba, z_ref),
        "H_next": _max_abs(H_numba, H_ref),
        "V_max": _max_abs(out_numba["V_max"], out_ref["V_max"]),
        "r_prol": _max_abs(out_numba["r_prol"], out_ref["r_prol"]),
        "r_death": _max_abs(out_numba["r_death"], out_ref["r_death"]),
        "chi": _max_abs(out_numba["chi"], out_ref["chi"]),
    }

    # Full 1-step SoftTissueSimulator vs HardDiscreteSimulator check
    soft_sim = SoftTissueSimulator(cfg)
    st0 = soft_sim.init_state(
        n_active=120, n_slots=200, radius=0.25, c_ext=1.0, p_ext=0.0, seed=7
    )
    with torch.no_grad():
        st1, soft_stats = soft_sim.step(st0, model, c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    hsim = HardDiscreteSimulator(cfg, weights, max_cells=256)
    hsim.init_from_soft_state(st0)
    hard_stats = hsim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)

    n_act = int((st1.w + st1.d >= 1e-3).sum().item())
    full_step_diff = {
        "n_active_soft": n_act,
        "n_active_hard": int(hard_stats["n_active"]),
        "x_max_abs": _max_abs(st1.x[:n_act], hsim.x[:n_act]),
        "w_max_abs": _max_abs(st1.w[:n_act], hsim.w[:n_act]),
        "c_grid_max_abs": _max_abs(st1.c_grid, hsim.c_grid),
    }

    max_tile_diff = max(tile_vs_m3.values())
    max_numba_diff = max(numba_vs_m3.values())
    return {
        "TRITON_AVAILABLE": bool(TRITON_AVAILABLE),
        "torch_tile_vs_M3_max_abs": float(max_tile_diff),
        "torch_tile_vs_M3_by_field": tile_vs_m3,
        "numba_vs_M3_max_abs": float(max_numba_diff),
        "numba_vs_M3_by_field": numba_vs_m3,
        "full_step_soft_vs_hard": full_step_diff,
        "passed_1e_5_threshold": bool(max_tile_diff < 1e-5 and max_numba_diff < 1e-5),
    }


def _plot_step4_figure(
    out_path: Path,
    bench_rows: list[dict[str, Any]],
    alpha: float,
    acc_2d: dict[str, Any],
    acc_3d: dict[str, Any],
    multicore_100k: dict[str, Any] | None = None,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)

    ns = np.array([r["N"] for r in bench_rows], dtype=np.float64)
    ms = np.array([r["ms_per_step"] for r in bench_rows], dtype=np.float64)
    throughput = np.array([r["cell_steps_per_sec"] for r in bench_rows], dtype=np.float64)
    rss = np.array([r["peak_rss_mb"] for r in bench_rows], dtype=np.float64)

    # Panel A: Log-log ms/step vs N + fitted O(N^alpha) + O(N) reference + multicore point
    ax = axes[0, 0]
    ax.loglog(ns, ms, "o-", color="#1f77b4", lw=2.2, ms=7, label=f"1-Thread O(N) Sweep (alpha={alpha:.3f})")
    ref_linear = ms[0] * (ns / ns[0])
    ax.loglog(ns, ref_linear, "k--", lw=1.6, alpha=0.75, label="Ideal O(N) (alpha=1.000)")
    for x_v, y_v in zip(ns, ms):
        ax.annotate(f"{y_v:.1f} ms", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    if multicore_100k is not None:
        mc_n = float(multicore_100k["N"])
        mc_ms = float(multicore_100k["parallel_100k_ms_per_step"])
        mc_thr = int(multicore_100k["n_threads"])
        ax.loglog(
            [mc_n],
            [mc_ms],
            "*",
            color="#2ca02c",
            ms=12,
            label=f"{mc_thr}-Thread Parallel ({mc_ms:.1f} ms, {multicore_100k['speedup_vs_1thread']:.1f}x)",
        )
        ax.annotate(f"{mc_ms:.1f} ms\n({mc_thr}T)", (mc_n, mc_ms), textcoords="offset points", xytext=(-24, -18), ha="center", fontsize=8, color="#2ca02c")
    ax.set_title("A. CPU Rollout Time Scaling: O(N) Cell-List + Numba")
    ax.set_xlabel("Active Cell Count N")
    ax.set_ylabel("Wall-Clock Time per Macro-Step (ms)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    # Panel B: Throughput & Memory vs N
    ax = axes[0, 1]
    ax2 = ax.twinx()
    l1 = ax.semilogx(ns, throughput / 1e5, "s-", color="#2ca02c", lw=2.0, ms=6.5, label="1-Thread Throughput (10^5 cs/s)")
    extra_lines = []
    if multicore_100k is not None:
        mc_n = float(multicore_100k["N"])
        mc_cs = float(multicore_100k["parallel_100k_cell_steps_per_sec"]) / 1e5
        mc_thr = int(multicore_100k["n_threads"])
        l_mc = ax.semilogx([mc_n], [mc_cs], "*", color="#1f77b4", ms=12, label=f"{mc_thr}-Thread Parallel ({mc_cs/10.0:.2f}M cs/s)")
        extra_lines = l_mc
    l2 = ax2.semilogx(ns, rss, "^--", color="#d62728", lw=2.0, ms=6.5, label="Peak RSS (MB)")
    ax.set_title("B. CPU Throughput & Memory Footprint vs Scale")
    ax.set_xlabel("Active Cell Count N")
    ax.set_ylabel("Throughput (x10^5 cell-steps / s)", color="#2ca02c")
    ax2.set_ylabel("Peak Process RSS (MB)", color="#d62728")
    lines = l1 + extra_lines + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=7.5, loc="upper left")
    ax.grid(True, which="both", alpha=0.25)

    # Panel C: N=10^6 2D vs 3D Analytical FLOPs Breakdown
    ax = axes[1, 0]
    cats = ["Cell-List", "Mechanics", "CIC", "TAN-Cell", "PDE RB-GS", "State"]
    f2d = [
        acc_2d["flops"]["cell_list"] / 1e9,
        acc_2d["flops"]["mechanics"] / 1e9,
        acc_2d["flops"]["cic_ops"] / 1e9,
        acc_2d["flops"]["tan_cell"] / 1e9,
        acc_2d["flops"]["pde_rb_gs"] / 1e9,
        acc_2d["flops"]["state_update"] / 1e9,
    ]
    f3d = [
        acc_3d["flops"]["cell_list"] / 1e9,
        acc_3d["flops"]["mechanics"] / 1e9,
        acc_3d["flops"]["cic_ops"] / 1e9,
        acc_3d["flops"]["tan_cell"] / 1e9,
        acc_3d["flops"]["pde_rb_gs"] / 1e9,
        acc_3d["flops"]["state_update"] / 1e9,
    ]
    xp = np.arange(len(cats))
    w = 0.36
    ax.bar(xp - w / 2, f2d, w, color="#1f77b4", label=f"2D (G={acc_2d['config']['G']}^2, {acc_2d['flops']['total_gflops']:.2f} GFLOPs)")
    ax.bar(xp + w / 2, f3d, w, color="#ff7f0e", label=f"3D (G={acc_3d['config']['G']}^3, {acc_3d['flops']['total_gflops']:.2f} GFLOPs)")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=8.5, rotation=15)
    ax.set_ylabel("GFLOPs per Macro-Step")
    ax.set_title("C. N = 10^6 Per-Step Arithmetic Breakdown (2D vs 3D)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Roofline Projections at N=10^6 (A100-80GB & RTX 4090)
    ax = axes[1, 1]
    hw_labels = ["2D A100", "2D RTX 4090", "3D A100", "3D RTX 4090"]
    step_ms_proj = [
        acc_2d["roofline"]["a100_80gb"]["step_ms"],
        acc_2d["roofline"]["rtx_4090"]["step_ms"],
        acc_3d["roofline"]["a100_80gb"]["step_ms"],
        acc_3d["roofline"]["rtx_4090"]["step_ms"],
    ]
    colors_hw = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax.bar(np.arange(4), step_ms_proj, color=colors_hw)
    for b, val in zip(bars, step_ms_proj):
        ax.text(b.get_x() + b.get_width() / 2.0, val, f"{val:.2f} ms", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(hw_labels, fontsize=8.5)
    ax.set_ylabel("Projected Macro-Step Time (ms)")
    ax.set_title("D. N = 10^6 GPU Roofline Projections (Step Time)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_step4_scaling(
    output_dir: str | Path,
    m3_checkpoint: str | Path | dict[str, Any] | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Run Step 4 CPU O(N) scaling, GPU-kernel equivalence, and N=10^6 accounting."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt_source = _load_m3_model(out_dir, m3_checkpoint)
    cfg_base = SimConfig()
    weights = extract_m3_numpy_weights(model, dtype=np.float64)

    n_list = [1_000, 5_000, 20_000] if quick else [1_000, 10_000, 100_000]
    n_steps = 5 if quick else 20

    bench_rows: list[dict[str, Any]] = []
    warmed = False
    orig_threads = int(numba.get_num_threads())

    def _run_scale_point(N: int, n_threads_label: int) -> dict[str, Any]:
        nonlocal warmed
        L = math.sqrt(N / 1000.0)
        G = max(16, int(round(64.0 * math.sqrt(N / 1000.0))))
        cfg_n = SimConfig(L=L, G=G)
        max_cells = max(int(N * 1.25), N + 512)
        hsim = HardDiscreteSimulator(cfg_n, weights, max_cells=max_cells)

        if not warmed:
            hsim.warmup()
            warmed = True

        cell_area = 0.5 * math.sqrt(3.0) * (cfg_n.r_eq ** 2)
        radius = min(0.80 * L, math.sqrt(N * cell_area / math.pi))
        hsim.init_disk(n_cells=N, radius=radius, seed=20261225, w0=0.65, c_ext=1.0)

        rss_before, _ = _get_rss_mb()
        t0 = time.perf_counter()
        peak_step_rss = rss_before
        for _ in range(n_steps):
            hsim.step(c_ext=1.0, p_ext=0.0, dt=cfg_n.dt)
            cur_rss, _ = _get_rss_mb()
            if cur_rss > peak_step_rss:
                peak_step_rss = cur_rss
        elapsed_s = time.perf_counter() - t0
        rss_after, proc_peak_rss = _get_rss_mb()

        ms_per_step = (elapsed_s * 1000.0) / float(n_steps)
        cell_steps_per_sec = float(N * n_steps) / max(elapsed_s, 1e-9)

        return {
            "N": int(N),
            "n_threads": int(n_threads_label),
            "n_active_final": int(hsim.n_active),
            "L": float(L),
            "G": int(G),
            "n_steps": int(n_steps),
            "elapsed_s": float(elapsed_s),
            "ms_per_step": float(ms_per_step),
            "cell_steps_per_sec": float(cell_steps_per_sec),
            "rss_mb": float(rss_after),
            "peak_rss_mb": float(max(peak_step_rss, rss_after)),
            "process_peak_rss_mb": float(proc_peak_rss),
        }

    # Fixed single-thread sweep isolates pure algorithmic O(N) scaling without
    # seq/parallel threshold switching across G<=320 vs G>320.
    try:
        numba.set_num_threads(1)
        for N in n_list:
            bench_rows.append(_run_scale_point(N, n_threads_label=1))
    finally:
        numba.set_num_threads(orig_threads)

    # Multi-core parallel throughput benchmark at the largest scale (100k full / 20k quick)
    mc_row = _run_scale_point(n_list[-1], n_threads_label=orig_threads)
    single_ref_ms = bench_rows[-1]["ms_per_step"]
    multicore_100k = {
        "N": int(mc_row["N"]),
        "G": int(mc_row["G"]),
        "n_threads": int(orig_threads),
        "n_steps": int(n_steps),
        "elapsed_s": float(mc_row["elapsed_s"]),
        "parallel_100k_ms_per_step": float(mc_row["ms_per_step"]),
        "parallel_100k_cell_steps_per_sec": float(mc_row["cell_steps_per_sec"]),
        "speedup_vs_1thread": float(single_ref_ms / max(mc_row["ms_per_step"], 1e-9)),
        "rss_mb": float(mc_row["rss_mb"]),
        "peak_rss_mb": float(mc_row["peak_rss_mb"]),
    }

    log_n = np.log(np.array([r["N"] for r in bench_rows], dtype=np.float64))
    log_t = np.log(np.array([r["ms_per_step"] for r in bench_rows], dtype=np.float64))
    slope, intercept = np.polyfit(log_n, log_t, 1)
    alpha = float(slope)

    equiv = _verify_equivalence(model, cfg_base)

    # Analytical N = 1,000,000 accounting for both 2D and 3D
    acc_all = compute_1m_accounting(N=1_000_000)
    acc_2d = acc_all["2d"]
    acc_3d = acc_all["3d"]

    fig_path = out_dir / "fig_step4_scaling.png"
    _plot_step4_figure(fig_path, bench_rows, alpha, acc_2d, acc_3d, multicore_100k=multicore_100k)

    report = {
        "model": {
            "name": "M3TANCell",
            "n_params": count_parameters(model),
            "checkpoint_source": ckpt_source,
        },
        "cpu_scaling": {
            "quick": bool(quick),
            "scaling_threads": 1,
            "orig_numba_threads": int(orig_threads),
            "benchmarks": bench_rows,
            "multicore_100k": multicore_100k,
            "scaling_exponent_alpha": alpha,
            "linear_scaling_pass": bool(0.85 <= alpha <= 1.15),
        },
        "equivalence_and_gpu_ready": equiv,
        "accounting_1m": {
            "2d": acc_2d,
            "3d": acc_3d,
        },
        "artifacts": {
            "json": str(out_dir / "step4_scaling.json"),
            "figure": str(fig_path),
        },
    }
    json_path = out_dir / "step4_scaling.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
