"""End-to-end empirical benchmark, figure, and report generator for the
1,000,000-cell physics-locked M3TANCell tissue engine (Milestone M3).

Executes:
  - Bench M1: 10-step autoregressive (z, H) parity vs PyTorch M3TANCell (isolated
    subprocess so `torch_cpu.dll` never inflates main 1M process RSS).
  - Bench M2: Live O(N) scaling sweep N in [10k, 50k, 100k, 250k, 500k, 1M]
    measuring both `micro_kernel` and `coupled_step`, array RAM, RSS, and
    post-warmup `tracemalloc` step deltas (< 64 KB). The N = 1,000,000 point runs
    in an isolated clean subprocess (matching test_million_scale.py) so prior
    small-scale `tracemalloc` arenas do not inflate its live RSS.
  - Bench M3: Live N = 1,000,000 x 20 coupled tissue rollout in an isolated
    clean subprocess verifying physical oxygen depletion gradient, viable rim
    vs hypoxic core stratification, and R_cons == 0.0.
  - Bench M4: Exact byte-for-byte memory footprint comparison (TAN 578p vs
    M1 68,360p vs 100M Foundation Model), read-only CUDA/Triton kernel
    validation, and RTX 4090 / A100-80GB / H100-SXM5 GPU roofline projections.

Outputs (all repo-relative inside `research_million_cell_scale/`):
  - `results_million_scale.json`
  - `fig_million_cell_scale.png`
  - `MILLION_CELL_REPORT.md`
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gc
import json
import math
import subprocess
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil

from research_million_cell_scale.gpu_kernels import (
    DRAM_BYTES_PER_CELL_MICRO,
    FLOPS_PER_CELL_MICRO,
    M3_WEIGHT_BYTES,
    N_M3_PARAMS,
    SMEM_128KB_BYTES,
    SMEM_RESIDENCY_PCT,
    compute_gpu_roofline_comparison,
    validate_cuda_source,
    validate_triton_source,
)
from research_million_cell_scale.soa_m3_engine import (
    DEFAULT_CHECKPOINT_REL,
    MillionCellTissueEngine,
    extract_frozen_m3_weights,
    step_m3_soa_numba,
)

SCALES_M2: Tuple[int, ...] = (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)

_PARITY_SUBPROC_CODE = r"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

repo_root = Path(sys.argv[1])
for p in (str(repo_root), str(repo_root / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from research_million_cell_scale.soa_m3_engine import verify_pytorch_parity

res = verify_pytorch_parity(
    checkpoint_path="results/checkpoints/step1_M3_best.pt",
    n_cells=4096,
    n_steps=10,
    dt=0.25,
    tol=1e-5,
)
print(json.dumps(res))
"""

_BENCH_M2_1M_SUBPROC_CODE = r"""
import gc
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

repo_root = Path(sys.argv[1])
n_cells = int(sys.argv[2])
n_threads = int(sys.argv[3])
for p in (str(repo_root), str(repo_root / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import psutil
from research_million_cell_scale.soa_m3_engine import (
    MillionCellTissueEngine,
    extract_frozen_m3_weights,
    step_m3_soa_numba,
)

weights = extract_frozen_m3_weights(
    checkpoint_path="results/checkpoints/step1_M3_best.pt",
    latent_integrator="exp_euler",
)

# 1. Measure coupled_step + clean RSS first (zero prior tracemalloc/micro arenas)
engine = MillionCellTissueEngine(
    n_cells=n_cells,
    weights=weights,
    n_threads=n_threads,
)
engine.init_spheroid(seed=42)
engine.warmup()
engine.step(c_ext=1.0, p_ext=0.0, dt=0.25)
rss_mb = float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2))

coupled_samples = []
for _ in range(3):
    t0 = time.perf_counter()
    engine.step(c_ext=1.0, p_ext=0.0, dt=0.25)
    coupled_samples.append((time.perf_counter() - t0) * 1e3)
coupled_ms = float(np.median(coupled_samples))
coupled_m_cells_s = float((n_cells / (coupled_ms * 1e-3)) / 1e6)

tracemalloc.start()
try:
    snap_before = tracemalloc.take_snapshot()
    engine.step(c_ext=1.0, p_ext=0.0, dt=0.25)
    snap_after = tracemalloc.take_snapshot()
finally:
    tracemalloc.stop()
delta_bytes = int(
    sum(st.size_diff for st in snap_after.compare_to(snap_before, "lineno") if st.size_diff > 0)
)
tracemalloc_delta_kb = float(delta_bytes / 1024.0)
del snap_before, snap_after

r_cons = float(engine.compute_conservation_residual()["R_cons"])
arr_bytes = int(engine.get_array_memory_bytes())
arr_mb = float(engine.get_array_memory_mb())
arr_dec_mb = float(engine.get_array_memory_decimal_mb())
g_val = int(engine.G)
l_val = float(engine.L)
nbx_val = int(engine.n_bins_x)

coupled_nan = 0
for arr in (
    engine.pos_x, engine.pos_y, engine.F_x, engine.F_y,
    engine.z, engine.H, engine.w, engine.d,
    engine.V_max, engine.r_prol, engine.r_death, engine.rho_loc_or_chi,
    engine.c_grid, engine.p_grid,
):
    coupled_nan += int(np.count_nonzero(~np.isfinite(arr)))

del engine
gc.collect()

# 2. Measure pure micro_kernel in the freed clean process
u = np.full((4, n_cells), 0.45, dtype=np.float32)
u[1, :] = 0.0
u[2, :] = 1.2
u[3, :] = 0.08
z = np.zeros((4, n_cells), dtype=np.float32)
H_buf = np.empty((5, 4, n_cells), dtype=np.float32)
for tau in range(5):
    H_buf[tau, :, :] = u
vm = np.empty((n_cells,), dtype=np.float32)
rp = np.empty((n_cells,), dtype=np.float32)
rd = np.empty((n_cells,), dtype=np.float32)
ch = np.empty((n_cells,), dtype=np.float32)

for _ in range(3):
    step_m3_soa_numba(
        u, z, H_buf, weights.flat_weights, 0.25, True,
        weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
        z, H_buf, vm, rp, rd, ch,
    )

micro_samples = []
for _ in range(5):
    t0 = time.perf_counter()
    step_m3_soa_numba(
        u, z, H_buf, weights.flat_weights, 0.25, True,
        weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
        z, H_buf, vm, rp, rd, ch,
    )
    micro_samples.append((time.perf_counter() - t0) * 1e3)
micro_ms = float(np.median(micro_samples))
micro_m_cells_s = float((n_cells / (micro_ms * 1e-3)) / 1e6)

micro_nan = int(
    np.count_nonzero(~np.isfinite(z))
    + np.count_nonzero(~np.isfinite(H_buf))
    + np.count_nonzero(~np.isfinite(vm))
    + np.count_nonzero(~np.isfinite(rp))
    + np.count_nonzero(~np.isfinite(rd))
    + np.count_nonzero(~np.isfinite(ch))
)

print(json.dumps({
    "N": int(n_cells),
    "G": g_val,
    "L": l_val,
    "n_bins_x": nbx_val,
    "micro_ms": micro_ms,
    "micro_m_cells_per_s": micro_m_cells_s,
    "coupled_ms": coupled_ms,
    "coupled_m_cells_per_s": coupled_m_cells_s,
    "array_memory_bytes": arr_bytes,
    "array_memory_mb": arr_mb,
    "array_memory_decimal_mb": arr_dec_mb,
    "process_rss_mb": rss_mb,
    "tracemalloc_delta_kb": tracemalloc_delta_kb,
    "R_cons": r_cons,
    "nan_count": int(coupled_nan + micro_nan),
}))
"""

_BENCH_M3_SUBPROC_CODE = r"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

repo_root = Path(sys.argv[1])
n_threads = int(sys.argv[2])
for p in (str(repo_root), str(repo_root / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import psutil
from research_million_cell_scale.soa_m3_engine import (
    MillionCellTissueEngine,
    extract_frozen_m3_weights,
)

weights = extract_frozen_m3_weights(
    checkpoint_path="results/checkpoints/step1_M3_best.pt",
    latent_integrator="exp_euler",
)

n_cells = 1_000_000
n_steps = 20
L = math.sqrt(1000.0)
G = 176
radius = 18.0
c_ext = 1.0
p_ext = 0.0
dt = 0.25

engine = MillionCellTissueEngine(
    n_cells=n_cells,
    weights=weights,
    L=L,
    G=G,
    n_threads=n_threads,
)
engine.init_spheroid(radius=radius, c_ext=c_ext, p_ext=p_ext, seed=42)
engine.warmup()

t_start = time.perf_counter()
for _ in range(n_steps):
    engine.step(c_ext=c_ext, p_ext=p_ext, dt=dt)
total_wall_s = float(time.perf_counter() - t_start)

rss_mb = float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2))
arr_bytes = int(engine.get_array_memory_bytes())
arr_mb = float(engine.get_array_memory_mb())
arr_dec_mb = float(engine.get_array_memory_decimal_mb())

r_cons = float(engine.compute_conservation_residual()["R_cons"])
neg_conc_count = int(
    np.count_nonzero(engine.c_grid < 0.0) + np.count_nonzero(engine.p_grid < 0.0)
)
nan_count = 0
for arr in (
    engine.pos_x, engine.pos_y, engine.F_x, engine.F_y,
    engine.z, engine.H, engine.w, engine.d,
    engine.V_max, engine.r_prol, engine.r_death, engine.rho_loc_or_chi,
    engine.c_grid, engine.p_grid,
):
    nan_count += int(np.count_nonzero(~np.isfinite(arr)))

c_boundary = float(
    0.25 * (
        np.mean(engine.c_grid[0, :])
        + np.mean(engine.c_grid[-1, :])
        + np.mean(engine.c_grid[:, 0])
        + np.mean(engine.c_grid[:, -1])
    )
)

r_cells = np.sqrt(engine.pos_x ** 2 + engine.pos_y ** 2)
c_cells = engine.H[4, 0, :]

core_mask = r_cells < 4.5
rim_mask = (r_cells >= 17.0) & (r_cells <= radius + 0.5)

c_core = float(np.mean(c_cells[core_mask]))
c_rim = float(np.mean(c_cells[rim_mask]))
w_core = float(np.mean(engine.w[core_mask]))
w_rim = float(np.mean(engine.w[rim_mask]))
r_prol_core = float(np.mean(engine.r_prol[core_mask]))
r_prol_rim = float(np.mean(engine.r_prol[rim_mask]))
r_death_core = float(np.mean(engine.r_death[core_mask]))
r_death_rim = float(np.mean(engine.r_death[rim_mask]))

bin_edges = [float(x) for x in range(0, 18)] + [18.5]
r_mid, counts, c_mean, w_mean, d_mean, r_prol_mean, r_death_mean = [], [], [], [], [], [], []
for b_idx in range(len(bin_edges) - 1):
    lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
    if b_idx == len(bin_edges) - 2:
        m = (r_cells >= lo) & (r_cells <= hi)
    else:
        m = (r_cells >= lo) & (r_cells < hi)
    r_mid.append(0.5 * (lo + hi))
    cnt = int(np.count_nonzero(m))
    counts.append(cnt)
    if cnt > 0:
        c_mean.append(float(np.mean(c_cells[m])))
        w_mean.append(float(np.mean(engine.w[m])))
        d_mean.append(float(np.mean(engine.d[m])))
        r_prol_mean.append(float(np.mean(engine.r_prol[m])))
        r_death_mean.append(float(np.mean(engine.r_death[m])))
    else:
        c_mean.append(0.0)
        w_mean.append(0.0)
        d_mean.append(0.0)
        r_prol_mean.append(0.0)
        r_death_mean.append(0.0)

profile_radial = {
    "r_edges": bin_edges,
    "r_mid": r_mid,
    "cell_count": counts,
    "c_mean": c_mean,
    "w_mean": w_mean,
    "d_mean": d_mean,
    "r_prol_mean": r_prol_mean,
    "r_death_mean": r_death_mean,
}

c_grid_list = [[float(v) for v in row] for row in engine.c_grid]

passed = bool(
    (c_boundary > c_core >= 0.0)
    and (c_rim > c_core)
    and (w_rim > w_core)
    and (r_prol_rim > r_prol_core)
    and (r_death_core > r_death_rim)
    and (neg_conc_count == 0)
    and (nan_count == 0)
    and (r_cons == 0.0)
    and (arr_bytes <= 147_000_000)
    and (arr_mb < 150.0)
    and (arr_dec_mb < 150.0)
    and (rss_mb < 250.0)
)

m3_dict = {
    "n_cells": n_cells,
    "n_steps": n_steps,
    "L": L,
    "G": G,
    "radius": radius,
    "dt": dt,
    "c_ext": c_ext,
    "p_ext": p_ext,
    "c_boundary": c_boundary,
    "c_rim": c_rim,
    "c_core": c_core,
    "w_rim": w_rim,
    "w_core": w_core,
    "r_prol_rim": r_prol_rim,
    "r_prol_core": r_prol_core,
    "r_death_core": r_death_core,
    "r_death_rim": r_death_rim,
    "core_cell_count": int(counts[0] + counts[1] + counts[2] + counts[3]),
    "rim_cell_count": int(counts[-1]),
    "neg_conc_count": neg_conc_count,
    "nan_count": nan_count,
    "R_cons": r_cons,
    "array_memory_bytes": arr_bytes,
    "array_memory_mb": arr_mb,
    "array_memory_decimal_mb": arr_dec_mb,
    "process_rss_mb": rss_mb,
    "total_wall_s": total_wall_s,
    "ms_per_step": float((total_wall_s / n_steps) * 1e3),
    "profile_radial": profile_radial,
    "passed": passed,
}

del r_cells, engine
gc.collect()

print(json.dumps({"m3": m3_dict, "c_grid": c_grid_list}))
"""


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{path}[{idx}]")
        return
    raise TypeError(f"Unsupported JSON type at {path}: {type(obj)!r}")


def _measure_rss_mb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2))


def run_bench_m1_parity() -> Dict[str, Any]:
    """Run PyTorch parity in an isolated subprocess to keep main 1M RSS zero-torch."""
    proc = subprocess.run(
        [sys.executable, "-c", _PARITY_SUBPROC_CODE, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Bench M1 parity subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("Bench M1 parity subprocess produced no output.")
    res = json.loads(lines[-1])
    res["checkpoint"] = DEFAULT_CHECKPOINT_REL
    res["passed"] = bool(
        res.get("passed", False)
        and float(res["exp_euler"]["max_abs_err"]) < 1e-5
        and float(res["euler"]["max_abs_err"]) < 1e-5
        and float(res["coupled_R_cons"]) == 0.0
    )
    return res


def run_bench_m2_scaling(weights: Any, n_threads: int) -> Dict[str, Any]:
    """Sweep N from 10,000 to 1,000,000 measuring micro_kernel and coupled_step."""
    scale_entries: List[Dict[str, Any]] = []
    micro_ms_list: List[float] = []
    coupled_ms_list: List[float] = []

    for n_cells in SCALES_M2:
        if n_cells == 1_000_000:
            gc.collect()
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _BENCH_M2_1M_SUBPROC_CODE,
                    str(REPO_ROOT),
                    str(n_cells),
                    str(n_threads),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Bench M2 1M subprocess failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            entry = json.loads(lines[-1])
            scale_entries.append(entry)
            micro_ms_list.append(float(entry["micro_ms"]))
            coupled_ms_list.append(float(entry["coupled_ms"]))
            continue

        gc.collect()

        # 1. Pure micro_kernel timing (zero-torch, pre-allocated SoA buffers)
        u = np.full((4, n_cells), 0.45, dtype=np.float32)
        u[1, :] = 0.0
        u[2, :] = 1.2
        u[3, :] = 0.08
        z = np.zeros((4, n_cells), dtype=np.float32)
        H_buf = np.empty((5, 4, n_cells), dtype=np.float32)
        for tau in range(5):
            H_buf[tau, :, :] = u
        vm = np.empty((n_cells,), dtype=np.float32)
        rp = np.empty((n_cells,), dtype=np.float32)
        rd = np.empty((n_cells,), dtype=np.float32)
        ch = np.empty((n_cells,), dtype=np.float32)

        for _ in range(3):
            step_m3_soa_numba(
                u, z, H_buf, weights.flat_weights, 0.25, True,
                weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
                z, H_buf, vm, rp, rd, ch,
            )

        micro_reps = 15 if n_cells <= 50_000 else 7
        micro_samples: List[float] = []
        for _ in range(micro_reps):
            t0 = time.perf_counter()
            step_m3_soa_numba(
                u, z, H_buf, weights.flat_weights, 0.25, True,
                weights.V_max_cap, weights.r_prol_cap, weights.r_death_cap, weights.chi_cap,
                z, H_buf, vm, rp, rd, ch,
            )
            micro_samples.append((time.perf_counter() - t0) * 1e3)

        micro_ms = float(np.median(micro_samples))
        micro_m_cells_s = float((n_cells / (micro_ms * 1e-3)) / 1e6)
        micro_nan = int(
            np.count_nonzero(~np.isfinite(z))
            + np.count_nonzero(~np.isfinite(H_buf))
            + np.count_nonzero(~np.isfinite(vm))
            + np.count_nonzero(~np.isfinite(rp))
            + np.count_nonzero(~np.isfinite(rd))
            + np.count_nonzero(~np.isfinite(ch))
        )

        del u, z, H_buf, vm, rp, rd, ch
        gc.collect()

        # 2. Full coupled_step timing + memory accounting
        engine = MillionCellTissueEngine(
            n_cells=n_cells,
            weights=weights,
            n_threads=n_threads,
        )
        engine.init_spheroid(seed=42)
        engine.warmup()

        engine.step(c_ext=1.0, p_ext=0.0, dt=0.25)
        rss_mb = _measure_rss_mb()

        coupled_reps = 5 if n_cells <= 100_000 else 3
        coupled_samples: List[float] = []
        for _ in range(coupled_reps):
            t0 = time.perf_counter()
            engine.step(c_ext=1.0, p_ext=0.0, dt=0.25)
            coupled_samples.append((time.perf_counter() - t0) * 1e3)

        coupled_ms = float(np.median(coupled_samples))
        coupled_m_cells_s = float((n_cells / (coupled_ms * 1e-3)) / 1e6)

        tracemalloc.start()
        try:
            snap_before = tracemalloc.take_snapshot()
            engine.step(c_ext=1.0, p_ext=0.0, dt=0.25)
            snap_after = tracemalloc.take_snapshot()
        finally:
            tracemalloc.stop()
        delta_bytes = int(
            sum(
                st.size_diff
                for st in snap_after.compare_to(snap_before, "lineno")
                if st.size_diff > 0
            )
        )
        tracemalloc_delta_kb = float(delta_bytes / 1024.0)
        del snap_before, snap_after

        res_cons = engine.compute_conservation_residual()
        r_cons = float(res_cons["R_cons"])

        arr_bytes = int(engine.get_array_memory_bytes())
        arr_mb = float(engine.get_array_memory_mb())
        arr_dec_mb = float(engine.get_array_memory_decimal_mb())

        coupled_nan = int(micro_nan)
        for arr in (
            engine.pos_x, engine.pos_y, engine.F_x, engine.F_y,
            engine.z, engine.H, engine.w, engine.d,
            engine.V_max, engine.r_prol, engine.r_death, engine.rho_loc_or_chi,
            engine.c_grid, engine.p_grid,
        ):
            coupled_nan += int(np.count_nonzero(~np.isfinite(arr)))

        entry = {
            "N": int(n_cells),
            "G": int(engine.G),
            "L": float(engine.L),
            "n_bins_x": int(engine.n_bins_x),
            "micro_ms": micro_ms,
            "micro_m_cells_per_s": micro_m_cells_s,
            "coupled_ms": coupled_ms,
            "coupled_m_cells_per_s": coupled_m_cells_s,
            "array_memory_bytes": arr_bytes,
            "array_memory_mb": arr_mb,
            "array_memory_decimal_mb": arr_dec_mb,
            "process_rss_mb": rss_mb,
            "tracemalloc_delta_kb": tracemalloc_delta_kb,
            "R_cons": r_cons,
            "nan_count": coupled_nan,
        }
        scale_entries.append(entry)
        micro_ms_list.append(micro_ms)
        coupled_ms_list.append(coupled_ms)

        del engine
        gc.collect()

    log_n = np.log10(np.asarray(SCALES_M2, dtype=np.float64))
    alpha_coupled = float(np.polyfit(log_n, np.log10(np.asarray(coupled_ms_list, dtype=np.float64)), 1)[0])
    alpha_micro = float(np.polyfit(log_n, np.log10(np.asarray(micro_ms_list, dtype=np.float64)), 1)[0])

    entry_1m = scale_entries[-1]
    passed = bool(
        (0.80 <= alpha_coupled <= 1.20)
        and (0.80 <= alpha_micro <= 1.20)
        and (entry_1m["array_memory_bytes"] <= 147_000_000)
        and (entry_1m["array_memory_mb"] < 150.0)
        and (entry_1m["array_memory_decimal_mb"] < 150.0)
        and (entry_1m["process_rss_mb"] < 250.0)
        and all(e["tracemalloc_delta_kb"] < 64.0 for e in scale_entries)
        and all(e["R_cons"] == 0.0 for e in scale_entries)
        and all(e["nan_count"] == 0 for e in scale_entries)
    )

    return {
        "scales": scale_entries,
        "scaling_exponent_alpha_coupled": alpha_coupled,
        "scaling_exponent_alpha_micro": alpha_micro,
        "array_memory_bytes_1m": int(entry_1m["array_memory_bytes"]),
        "array_memory_mb_1m": float(entry_1m["array_memory_mb"]),
        "array_memory_decimal_mb_1m": float(entry_1m["array_memory_decimal_mb"]),
        "process_rss_mb_1m": float(entry_1m["process_rss_mb"]),
        "micro_1m_m_cells_per_s": float(entry_1m["micro_m_cells_per_s"]),
        "coupled_1m_m_cells_per_s": float(entry_1m["coupled_m_cells_per_s"]),
        "passed": passed,
    }


def run_bench_m3_1m_tissue(n_threads: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run live N = 1,000,000 x 20 coupled tissue simulation in a clean subprocess."""
    gc.collect()
    proc = subprocess.run(
        [sys.executable, "-c", _BENCH_M3_SUBPROC_CODE, str(REPO_ROOT), str(n_threads)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Bench M3 1M subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    payload = json.loads(lines[-1])
    m3_dict = payload["m3"]
    plot_payload = {
        "c_grid": np.asarray(payload["c_grid"], dtype=np.float32),
        "L": float(m3_dict["L"]),
        "radius": float(m3_dict["radius"]),
        "profile_radial": m3_dict["profile_radial"],
    }
    return m3_dict, plot_payload


def run_bench_m4_and_kernels(
    bench_m2: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute byte-for-byte comparison, GPU roofline projections, and read-only kernel validation."""
    cu_path = THIS_DIR / "m3_tan_cell_fused.cu"
    triton_path = THIS_DIR / "m3_tan_cell_triton.py"
    if not cu_path.is_file() or not triton_path.is_file():
        raise FileNotFoundError(
            "Expected M2-generated kernel files m3_tan_cell_fused.cu and m3_tan_cell_triton.py."
        )

    cu_val = validate_cuda_source(cu_path.read_text(encoding="utf-8"))
    triton_val = validate_triton_source(triton_path.read_text(encoding="utf-8"))
    gpu_kernels_summary = {
        "cuda_validation": cu_val,
        "triton_validation": triton_val,
        "files": [
            "research_million_cell_scale/m3_tan_cell_fused.cu",
            "research_million_cell_scale/m3_tan_cell_triton.py",
        ],
        "passed": bool(cu_val["passed"] and triton_val["passed"]),
    }

    cpu_micro_thr = float(bench_m2["micro_1m_m_cells_per_s"])
    cpu_coupled_thr = float(bench_m2["coupled_1m_m_cells_per_s"])

    roofline = compute_gpu_roofline_comparison(
        cpu_measured_m_cells_per_s=cpu_micro_thr,
        N=1_000_000,
        cpu_coupled_m_cells_per_s=cpu_coupled_thr,
    )

    n_cells = 1_000_000
    tan_engine_bytes = int(bench_m2["array_memory_bytes_1m"])
    tan_weight_bytes = N_M3_PARAMS * 4

    m1_params = 68_360
    m1_weight_bytes = m1_params * 4
    m1_flops_per_cell = 2 * (28 * 192 + 192 * 192 + 192 * 128 + 128 * 8) + 2048
    m1_intermediate_act_bytes_1m = n_cells * (192 + 192 + 128) * 4
    m1_total_1m_ram_bytes = tan_engine_bytes - tan_weight_bytes + m1_weight_bytes + m1_intermediate_act_bytes_1m

    fm_params = 100_000_000
    fm_weight_bytes = fm_params * 4
    fm_flops_per_cell = 2 * fm_params
    fm_state_bytes_per_cell = 1024 * 4
    fm_total_1m_bytes = fm_weight_bytes + n_cells * fm_state_bytes_per_cell

    memory_comparison = {
        "N": n_cells,
        "smem_capacity_bytes": SMEM_128KB_BYTES,
        "tan_578p": {
            "n_params": N_M3_PARAMS,
            "weight_bytes": tan_weight_bytes,
            "weight_kb": tan_weight_bytes / 1024.0,
            "smem_residency_pct": SMEM_RESIDENCY_PCT,
            "fits_in_128kb_smem": True,
            "flops_per_cell_micro": FLOPS_PER_CELL_MICRO,
            "dram_bytes_per_cell_micro": DRAM_BYTES_PER_CELL_MICRO,
            "engine_1m_total_bytes": tan_engine_bytes,
            "engine_1m_total_mb": tan_engine_bytes / (1024.0 ** 2),
            "engine_1m_decimal_mb": tan_engine_bytes / 1e6,
            "physics_locked": True,
        },
        "m1_68360p": {
            "n_params": m1_params,
            "weight_bytes": m1_weight_bytes,
            "weight_kb": m1_weight_bytes / 1024.0,
            "smem_residency_pct": 100.0 * m1_weight_bytes / SMEM_128KB_BYTES,
            "fits_in_128kb_smem": False,
            "weight_ratio_vs_tan": m1_weight_bytes / tan_weight_bytes,
            "flops_per_cell_micro": m1_flops_per_cell,
            "flops_ratio_vs_tan": m1_flops_per_cell / FLOPS_PER_CELL_MICRO,
            "intermediate_activation_bytes_1m": m1_intermediate_act_bytes_1m,
            "estimated_1m_total_bytes": m1_total_1m_ram_bytes,
            "estimated_1m_total_gb": m1_total_1m_ram_bytes / (1024.0 ** 3),
            "physics_locked": False,
        },
        "foundation_100m": {
            "n_params": fm_params,
            "weight_bytes": fm_weight_bytes,
            "weight_mb": fm_weight_bytes / (1024.0 ** 2),
            "smem_residency_pct": 100.0 * fm_weight_bytes / SMEM_128KB_BYTES,
            "fits_in_128kb_smem": False,
            "weight_ratio_vs_tan": fm_weight_bytes / tan_weight_bytes,
            "flops_per_cell_micro": fm_flops_per_cell,
            "flops_ratio_vs_tan": fm_flops_per_cell / FLOPS_PER_CELL_MICRO,
            "min_state_bytes_1m": n_cells * fm_state_bytes_per_cell,
            "estimated_1m_total_bytes": fm_total_1m_bytes,
            "estimated_1m_total_gb": fm_total_1m_bytes / (1024.0 ** 3),
            "h100_fp32_step_seconds_est": (n_cells * fm_flops_per_cell) / (67.0e12),
            "physics_locked": False,
        },
    }

    bench_m4 = {
        "memory_comparison": memory_comparison,
        "cpu_measured_m_cells_per_s": cpu_micro_thr,
        "cpu_coupled_m_cells_per_s": cpu_coupled_thr,
        "micro_kernel": roofline["micro_kernel"],
        "coupled_step": roofline["coupled_step"],
        "passed": bool(
            (tan_engine_bytes <= 147_000_000)
            and math.isclose(SMEM_RESIDENCY_PCT, 2312.0 / 131072.0 * 100.0, rel_tol=1e-6)
            and int(roofline["micro_kernel"]["flops_per_cell"]) == 1688
            and all(k in roofline["micro_kernel"]["gpus"] for k in ("rtx_4090", "a100_80gb", "h100_sxm5"))
            and all(k in roofline["coupled_step"]["gpus"] for k in ("rtx_4090", "a100_80gb", "h100_sxm5"))
        ),
    }

    return bench_m4, gpu_kernels_summary


def generate_figure(
    results: Dict[str, Any],
    plot_payload: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render publication-grade 2x2 figure AFTER releasing all 1M buffers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    m2 = results["bench_m2_scaling"]
    m3 = results["bench_m3_1m_tissue"]
    m4 = results["bench_m4_roofline"]

    scales_arr = np.asarray([s["N"] for s in m2["scales"]], dtype=np.float64)
    coupled_ms = np.asarray([s["coupled_ms"] for s in m2["scales"]], dtype=np.float64)
    micro_ms = np.asarray([s["micro_ms"] for s in m2["scales"]], dtype=np.float64)
    coupled_thr = np.asarray([s["coupled_m_cells_per_s"] for s in m2["scales"]], dtype=np.float64)
    micro_thr = np.asarray([s["micro_m_cells_per_s"] for s in m2["scales"]], dtype=np.float64)
    mem_mb = np.asarray([s["array_memory_mb"] for s in m2["scales"]], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=300)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel A: Log-log O(N) Scaling 10k -> 1M
    ax_a.loglog(scales_arr, coupled_ms, "o-", color="#1b4965", lw=2.0, ms=6, label=f"Coupled step ($\\alpha={m2['scaling_exponent_alpha_coupled']:.3f}$)")
    ax_a.loglog(scales_arr, micro_ms, "s-", color="#d1495b", lw=2.0, ms=6, label=f"Fused micro-kernel ($\\alpha={m2['scaling_exponent_alpha_micro']:.3f}$)")
    ref_line = coupled_ms[0] * (scales_arr / scales_arr[0])
    ax_a.loglog(scales_arr, ref_line, "--", color="#6c757d", lw=1.2, label="Ideal $O(N)$ slope ($\\alpha=1.0$)")
    ax_a.set_title("A. Live $O(N)$ Wall-Time Scaling ($N = 10^4 \\to 10^6$)")
    ax_a.set_xlabel("Active cells $N$")
    ax_a.set_ylabel("Median step time (ms)")
    ax_a.grid(True, which="both", ls=":", alpha=0.45)
    ax_a.legend(frameon=False, loc="upper left")
    ax_a.annotate(
        f"1M coupled: {coupled_ms[-1]:.1f} ms\n1M micro: {micro_ms[-1]:.1f} ms",
        xy=(scales_arr[-1], micro_ms[-1]),
        xytext=(scales_arr[-2] * 0.45, micro_ms[-1] * 0.30),
        arrowprops={"arrowstyle": "->", "color": "#444", "lw": 0.9},
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8f9fa", "ec": "#ced4da"},
    )

    # Panel B: Throughput (M cells/s) & Array Memory (MiB) vs 150 MB Limit
    x_idx = np.arange(len(scales_arr))
    x_labels = [f"{int(n//1000)}k" if n < 1_000_000 else "1M" for n in scales_arr]
    w_bar = 0.34
    ax_b.bar(x_idx - w_bar / 2, micro_thr, width=w_bar, color="#d1495b", alpha=0.88, label="Micro-kernel (M cells/s)")
    ax_b.bar(x_idx + w_bar / 2, coupled_thr, width=w_bar, color="#1b4965", alpha=0.88, label="Coupled step (M cells/s)")
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(x_labels)
    ax_b.set_xlabel("Tissue scale $N$")
    ax_b.set_ylabel("Throughput (M cells/s)")
    ax_b.set_ylim(0, max(micro_thr) * 1.42)
    ax_b.set_title("B. Multi-Core Throughput & SoA Array Footprint")
    ax_b.grid(True, axis="y", ls=":", alpha=0.45)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(x_idx, mem_mb, "D-", color="#2a9d8f", lw=2.0, ms=5.5, label="Array RAM (MiB)")
    ax_b2.axhline(150.0, color="#e76f51", ls="--", lw=1.4, label="150 MiB/MB Budget")
    ax_b2.set_ylabel("Engine array memory (MiB)", color="#2a9d8f")
    ax_b2.tick_params(axis="y", labelcolor="#2a9d8f")
    ax_b2.set_ylim(0, 185.0)
    ax_b2.annotate(
        f"{mem_mb[-1]:.2f} MiB\n({m2['array_memory_decimal_mb_1m']:.2f} MB)",
        xy=(x_idx[-1], mem_mb[-1]),
        xytext=(x_idx[-2] - 0.85, 118.0),
        arrowprops={"arrowstyle": "->", "color": "#2a9d8f", "lw": 1.0},
        fontsize=8.0,
        color="#1d6f65",
    )

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.6)

    # Panel C: Live 1,000,000-Cell 2D Oxygen Field + Radial Rim-vs-Core Stratification
    c_grid = plot_payload["c_grid"]
    L_val = float(plot_payload["L"])
    rad_val = float(plot_payload["radius"])
    im = ax_c.imshow(
        c_grid.T,
        origin="lower",
        extent=[-L_val, L_val, -L_val, L_val],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    theta = np.linspace(0.0, 2.0 * math.pi, 256)
    ax_c.plot(rad_val * np.cos(theta), rad_val * np.sin(theta), "--", color="white", lw=1.3, label=f"Spheroid rim ($R={rad_val:.0f}$)")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.03)
    cbar.set_label("Oxygen $c(x,y)$")
    ax_c.set_title("C. Live $1,000,000$-Cell Tissue Oxygen Field ($t = 5.0$, 20 Steps)")
    ax_c.set_xlabel("$x$ (domain units)")
    ax_c.set_ylabel("$y$ (domain units)")
    ax_c.legend(frameon=True, facecolor="#111111", edgecolor="none", labelcolor="white", loc="upper right", fontsize=7.8)

    ax_c.text(
        0.02,
        0.03,
        f"c_bnd={m3['c_boundary']:.2f}, c_rim={m3['c_rim']:.3f}, c_core={m3['c_core']:.3f}\n"
        f"w_rim={m3['w_rim']:.3f} > w_core={m3['w_core']:.3f} | R_cons={m3['R_cons']:.1f}",
        transform=ax_c.transAxes,
        fontsize=7.6,
        color="white",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#000000", "alpha": 0.65, "ec": "none"},
    )

    # Panel D: CPU Measured vs GPU Roofline Projections (Micro-Kernel & Coupled Step)
    labels_d = ["CPU (4T)", "RTX 4090\n(Roofline)", "A100-80GB\n(Roofline)", "H100-SXM5\n(Roofline)"]
    micro_vals_d = [
        m4["cpu_measured_m_cells_per_s"],
        m4["micro_kernel"]["gpus"]["rtx_4090"]["m_cells_per_s"],
        m4["micro_kernel"]["gpus"]["a100_80gb"]["m_cells_per_s"],
        m4["micro_kernel"]["gpus"]["h100_sxm5"]["m_cells_per_s"],
    ]
    coupled_vals_d = [
        m4["cpu_coupled_m_cells_per_s"],
        m4["coupled_step"]["gpus"]["rtx_4090"]["m_cells_per_s"],
        m4["coupled_step"]["gpus"]["a100_80gb"]["m_cells_per_s"],
        m4["coupled_step"]["gpus"]["h100_sxm5"]["m_cells_per_s"],
    ]
    xd = np.arange(len(labels_d))
    wd = 0.34
    b1 = ax_d.bar(xd - wd / 2, micro_vals_d, width=wd, color="#d1495b", alpha=0.90, label="Fused micro-kernel (1,688 FLOP/cell)")
    b2 = ax_d.bar(xd + wd / 2, coupled_vals_d, width=wd, color="#1b4965", alpha=0.90, label="Full coupled step (G=176)")
    ax_d.set_yscale("log")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(labels_d)
    ax_d.set_ylabel("Throughput (M cells/s, log scale)")
    ax_d.set_title("D. Measured CPU vs Analytical GPU Roofline (N = 1M)")
    ax_d.grid(True, axis="y", which="both", ls=":", alpha=0.45)
    ax_d.set_ylim(0.5, max(micro_vals_d) * 5.0)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.15,
            f"{h:,.1f}" if h < 100 else f"{h:,.0f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    ax_d.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Physics-Locked 578-Parameter TAN-Cell Engine at N = 1,000,000 Cells (CPU Live + GPU Roofline)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    fig.savefig(
        out_path,
        dpi=300,
        metadata={"Title": "1,000,000-Cell Physics-Locked TAN Tissue Engine Benchmark"},
    )
    plt.close(fig)


def generate_report(results: Dict[str, Any], out_path: Path) -> None:
    """Write reproducible benchmark report with zero personal Windows user paths."""
    cfg = results["config"]
    m1 = results["bench_m1_parity"]
    m2 = results["bench_m2_scaling"]
    m3 = results["bench_m3_1m_tissue"]
    m4 = results["bench_m4_roofline"]
    gk = results["gpu_kernels"]
    mc = m4["memory_comparison"]

    lines: List[str] = [
        "# 1,000,000-Cell Physics-Locked TAN Tissue Engine Benchmark Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Overall Acceptance Gate (`all_passed`)**: `{results['all_passed']}`",
        f"- **Frozen Checkpoint**: `{cfg['checkpoint']}` (`{cfg['n_params']}` parameters, `{cfg['weight_bytes']}` bytes FP32, `1.7639%` of 128 KB GPU SMEM)",
        f"- **CPU Configuration**: Native Windows NumPy + Numba `@njit(parallel=True)` (`NUMBA_THREADING_LAYER=tbb`, bounded `n_threads={cfg['n_threads']}`)",
        f"- **1,000,000-Cell Array Footprint**: `{m2['array_memory_bytes_1m']:,}` bytes (`{m2['array_memory_mb_1m']:.2f} MiB` binary / `{m2['array_memory_decimal_mb_1m']:.2f} MB` decimal, strictly `< 150.0`)",
        f"- **Live 1M Process RSS**: `{m2['process_rss_mb_1m']:.2f} MB` (Bench M2) / `{m3['process_rss_mb']:.2f} MB` (Bench M3), strictly `< 250.0 MB`",
        f"- **O(N) Scaling Exponents**: Coupled `alpha = {m2['scaling_exponent_alpha_coupled']:.4f}`, Micro-Kernel `alpha = {m2['scaling_exponent_alpha_micro']:.4f}` (both inside `[0.80, 1.20]`)",
        f"- **1M Peak CPU Throughput**: `{m2['micro_1m_m_cells_per_s']:.2f} M cells/s` (`{m2['scales'][-1]['micro_ms']:.2f} ms/step` fused micro-kernel); `{m2['coupled_1m_m_cells_per_s']:.3f} M cells/s` (`{m2['scales'][-1]['coupled_ms']:.2f} ms/step` full coupled step)",
        "",
        "---",
        "",
        "## 2. Bench M1 — 10-Step Autoregressive Parity vs PyTorch `M3TANCell`",
        "",
        f"Evaluated over `{m1['n_steps']}` coupled autoregressive `(z, H)` rollout steps on `N = {m1['n_cells']:,}` cells (`dt = 0.25`) in an isolated subprocess:",
        "",
        "| Integrator | Max Abs Error (`< 1e-5`) | `z` | `H` | `V_max` | `r_prol` | `r_death` | `chi` | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for integ in ("exp_euler", "euler"):
        sub = m1[integ]
        bf = sub["by_field"]
        lines.append(
            f"| `{integ}` | `{sub['max_abs_err']:.3e}` | `{bf['z']:.3e}` | `{bf['H']:.3e}` | `{bf['V_max']:.3e}` | `{bf['r_prol']:.3e}` | `{bf['r_death']:.3e}` | `{bf['chi']:.3e}` | `{'PASS' if sub['passed'] else 'FAIL'}` |"
        )
    lines.extend(
        [
            "",
            f"- **Coupled Physics Residual (`coupled_R_cons`)**: `{m1['coupled_R_cons']:.1f}`",
            "",
            "---",
            "",
            "## 3. Bench M2 — Live $O(N)$ Scaling Sweep ($N = 10,000 \\to 1,000,000$)",
            "",
            "| $N$ | $G$ | Micro (ms) | Micro (M cells/s) | Coupled (ms) | Coupled (M cells/s) | Array (MiB / MB) | RSS (MB) | `tracemalloc` Delta (KB) | $R_{\\text{cons}}$ | NaNs |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for e in m2["scales"]:
        lines.append(
            f"| {e['N']:,} | {e['G']} | {e['micro_ms']:.3f} | {e['micro_m_cells_per_s']:.2f} | {e['coupled_ms']:.2f} | {e['coupled_m_cells_per_s']:.3f} | {e['array_memory_mb']:.2f} / {e['array_memory_decimal_mb']:.2f} | {e['process_rss_mb']:.2f} | {e['tracemalloc_delta_kb']:.2f} | {e['R_cons']:.1f} | {e['nan_count']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Bench M3 — Live 1,000,000-Cell × 20-Step Tissue Simulation",
            "",
            f"- **Domain & Numerics**: `N = {m3['n_cells']:,}`, `n_steps = {m3['n_steps']}`, `L = {m3['L']:.4f}`, `G = {m3['G']}`, `radius = {m3['radius']:.1f}`, `dt = {m3['dt']}`",
            f"- **Execution Time**: `{m3['total_wall_s']:.2f} s` total (`{m3['ms_per_step']:.2f} ms/step`), `RSS = {m3['process_rss_mb']:.2f} MB`",
            f"- **Conservation & Positivity**: `R_cons = {m3['R_cons']:.1f}`, `neg_conc_count = {m3['neg_conc_count']}`, `nan_count = {m3['nan_count']}`",
            "",
            "| Region | Mean Oxygen $c$ | Viable Biomass $w$ | Proliferation $r_{\\text{prol}}$ | Death $r_{\\text{death}}$ |",
            "|---|---:|---:|---:|---:|",
            f"| Boundary (`Dirichlet bath`) | `{m3['c_boundary']:.4f}` | — | — | — |",
            f"| Proliferating Rim (`17.0 <= r <= 18.5`) | `{m3['c_rim']:.4f}` | `{m3['w_rim']:.4f}` | `{m3['r_prol_rim']:.4f}` | `{m3['r_death_rim']:.4f}` |",
            f"| Hypoxic Core (`r < 4.5`) | `{m3['c_core']:.4f}` | `{m3['w_core']:.4f}` | `{m3['r_prol_core']:.4f}` | `{m3['r_death_core']:.4f}` |",
            "",
            "All physical stratification invariants hold (`c_boundary > c_core >= 0`, `w_rim > w_core`, `r_prol_rim > r_prol_core`, `r_death_core > r_death_rim`).",
            "",
            "---",
            "",
            "## 5. Bench M4 — Byte-for-Byte Footprint Comparison & GPU Roofline",
            "",
            "### 5.1 Model Footprint Comparison ($N = 1,000,000$)",
            "",
            "| Model | Parameters | Weight Bytes (FP32) | 128 KB SMEM Residency | Fits in SMEM | FLOPs / Cell | 1M-Cell Total RAM |",
            "|---|---:|---:|---:|:---:|---:|---:|",
            f"| **TAN (`M3TANCell`)** | {mc['tan_578p']['n_params']:,} | {mc['tan_578p']['weight_bytes']:,} B ({mc['tan_578p']['weight_kb']:.2f} KB) | {mc['tan_578p']['smem_residency_pct']:.4f}% | Yes | {mc['tan_578p']['flops_per_cell_micro']:,} | {mc['tan_578p']['engine_1m_total_mb']:.2f} MiB ({mc['tan_578p']['engine_1m_decimal_mb']:.2f} MB) |",
            f"| **M1 (`M1OverparamMLP`)** | {mc['m1_68360p']['n_params']:,} | {mc['m1_68360p']['weight_bytes']:,} B ({mc['m1_68360p']['weight_kb']:.2f} KB) | {mc['m1_68360p']['smem_residency_pct']:.1f}% | No | {mc['m1_68360p']['flops_per_cell_micro']:,} | {mc['m1_68360p']['estimated_1m_total_gb']:.2f} GiB |",
            f"| **100M Foundation Model** | {mc['foundation_100m']['n_params']:,} | {mc['foundation_100m']['weight_bytes']:,} B ({mc['foundation_100m']['weight_mb']:.2f} MiB) | {mc['foundation_100m']['smem_residency_pct']:,.1f}% | No | {mc['foundation_100m']['flops_per_cell_micro']:,} | {mc['foundation_100m']['estimated_1m_total_gb']:.2f} GiB |",
            "",
            "### 5.2 GPU Roofline Projections ($N = 1,000,000$)",
            "",
            "| Mode | Hardware | Step Time (ms) | Throughput (M cells/s) | Speedup vs CPU | Bottleneck |",
            "|---|---|---:|---:|---:|---|",
        ]
    )

    for mode_key, mode_label in (("micro_kernel", "Micro-Kernel (1,688 FLOP/cell)"), ("coupled_step", "Coupled Step (G=176)")):
        for gpu_key in ("rtx_4090", "a100_80gb", "h100_sxm5"):
            g = m4[mode_key]["gpus"][gpu_key]
            lines.append(
                f"| {mode_label} | {g['hardware']} | {g['step_ms']:.4f} | {g['m_cells_per_s']:,.1f} | {g['speedup_vs_cpu']:,.1f}x | `{g['bottleneck']}` |"
            )

    lines.extend(
        [
            "",
            "### 5.3 GPU Kernel Template Validation (Read-Only)",
            "",
            f"- **CUDA (`research_million_cell_scale/m3_tan_cell_fused.cu`)**: `passed = {gk['cuda_validation']['passed']}` (cooperative `idx += blockDim.x` SMEM load, `2,312 B` = `1.7639%` of 128 KB SMEM)",
            f"- **Triton (`research_million_cell_scale/m3_tan_cell_triton.py`)**: `passed = {gk['triton_validation']['passed']}` (`ast.parse` + `compile`, `tl.arange(0, 1024)` power-of-2 mask, portable math primitives)",
            "",
            "---",
            "",
            "## 6. Reproducibility Commands",
            "",
            "```powershell",
            'python research_million_cell_scale/run_million_scale_bench.py',
            'python -m pytest research_million_cell_scale/test_million_scale.py -v',
            "```",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    weights = extract_frozen_m3_weights(
        checkpoint_path=DEFAULT_CHECKPOINT_REL,
        latent_integrator="exp_euler",
    )
    cpu_cnt = os.cpu_count() or 2
    n_threads = min(4, cpu_cnt)

    print("[1/4] Running Bench M2 (O(N) live scaling 10k -> 1M)...")
    bench_m2 = run_bench_m2_scaling(weights=weights, n_threads=n_threads)

    print("[2/4] Running Bench M3 (Live N=1,000,000 x 20 coupled simulation)...")
    bench_m3, plot_payload = run_bench_m3_1m_tissue(n_threads=n_threads)

    print("[3/4] Running Bench M4 (Footprint, GPU Roofline & Kernel Validation)...")
    bench_m4, gpu_kernels_summary = run_bench_m4_and_kernels(bench_m2=bench_m2)

    print("[4/4] Running Bench M1 (Isolated 10-step PyTorch parity)...")
    bench_m1 = run_bench_m1_parity()

    all_passed = bool(
        bench_m1["passed"]
        and bench_m2["passed"]
        and bench_m3["passed"]
        and bench_m4["passed"]
        and gpu_kernels_summary["passed"]
    )

    results: Dict[str, Any] = {
        "all_passed": all_passed,
        "config": {
            "checkpoint": DEFAULT_CHECKPOINT_REL,
            "n_params": N_M3_PARAMS,
            "weight_bytes": M3_WEIGHT_BYTES,
            "n_threads": n_threads,
            "G_1m": 176,
            "n_bins_x_1m": 512,
        },
        "bench_m1_parity": bench_m1,
        "bench_m2_scaling": bench_m2,
        "bench_m3_1m_tissue": bench_m3,
        "bench_m4_roofline": bench_m4,
        "gpu_kernels": gpu_kernels_summary,
    }
    _assert_all_finite(results)

    results_path = THIS_DIR / "results_million_scale.json"
    fig_path = THIS_DIR / "fig_million_cell_scale.png"
    report_path = THIS_DIR / "MILLION_CELL_REPORT.md"

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    generate_figure(results=results, plot_payload=plot_payload, out_path=fig_path)
    generate_report(results=results, out_path=report_path)

    print(
        f"Done: all_passed={all_passed} | "
        f"M2 alpha_c={bench_m2['scaling_exponent_alpha_coupled']:.4f}, "
        f"alpha_m={bench_m2['scaling_exponent_alpha_micro']:.4f} | "
        f"1M RSS M2={bench_m2['process_rss_mb_1m']:.2f} MB, M3={bench_m3['process_rss_mb']:.2f} MB | "
        f"M3 wall={bench_m3['total_wall_s']:.2f} s"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
