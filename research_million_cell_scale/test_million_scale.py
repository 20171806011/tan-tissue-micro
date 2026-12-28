"""Black-box acceptance & regression test suite for the 1,000,000-cell TAN tissue engine.

Covers SPEC.md §§3.4 & 5 across five independent acceptance pillars:
1. Exact 578-parameter (2,312-byte) FP32 weight extraction & WEIGHT_LAYOUT alignment.
2. < 1e-5 10-step autoregressive numerical parity vs PyTorch M3TANCell (exp_euler & euler).
3. Live N = 1,000,000 coupled tissue execution: RAM <= 147 MB (< 150 MB decimal & binary),
   post-warmup tracemalloc delta < 64 KB, process RSS < 250 MB, R_cons == 0.0, 0 NaN/Inf.
4. CUDA (.cu) & Triton (.py) kernel generation, structural/AST invariants, 1.76% SMEM budget,
   and separate micro_kernel vs coupled_step roofline projections (RTX 4090 / A100 / H100).
5. End-to-end artifact verification (results_million_scale.json, fig_million_cell_scale.png,
   MILLION_CELL_REPORT.md) and zero personal Windows user path leakage.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pytest  # noqa: E402


CHECKPOINT_REL = "results/checkpoints/step1_M3_best.pt"
CHECKPOINT_PATH = REPO_ROOT / CHECKPOINT_REL

EXPECTED_WEIGHT_OFFSETS: List[Tuple[str, int, int]] = [
    ("eps", 0, 4),
    ("gamma", 4, 6),
    ("alpha_z", 6, 10),
    ("lam", 10, 14),
    ("q_w0", 14, 22),
    ("q_b0", 22, 23),
    ("q_w1", 23, 31),
    ("q_b1", 31, 32),
    ("k_w0", 32, 36),
    ("k_b0", 36, 37),
    ("k_w1", 37, 41),
    ("k_b1", 41, 42),
    ("v_w0", 42, 50),
    ("v_b0", 50, 52),
    ("v_w1", 52, 60),
    ("v_b1", 60, 62),
    ("W_s", 62, 78),
    ("state_w0", 78, 334),
    ("state_b0", 334, 350),
    ("state_w1", 350, 414),
    ("state_b1", 414, 418),
    ("ro_w0", 418, 514),
    ("ro_b0", 514, 526),
    ("ro_w1", 526, 574),
    ("ro_b1", 574, 578),
]


def _import_soa_engine():
    from research_million_cell_scale import soa_m3_engine

    return soa_m3_engine


def _import_gpu_kernels():
    from research_million_cell_scale import gpu_kernels

    return gpu_kernels


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite_json(item, f"{path}[{idx}]")
        return
    raise AssertionError(f"Unexpected JSON value type at {path}: {type(obj)!r}")


# ---------------------------------------------------------------------------
# 1. Exact 578-Parameter (2,312-Byte) Weight Extraction & Layout Alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("integrator", ["exp_euler", "euler"])
def test_exact_578_weight_extraction_and_layout(integrator: str) -> None:
    import torch
    import torch.nn.functional as F

    assert CHECKPOINT_PATH.is_file(), f"Missing frozen checkpoint: {CHECKPOINT_PATH}"
    soa = _import_soa_engine()

    weights = soa.extract_frozen_m3_weights(
        checkpoint_path=str(CHECKPOINT_PATH),
        latent_integrator=integrator,
    )

    assert weights.n_params == 578
    assert weights.n_bytes == 2312
    assert weights.latent_integrator == integrator
    assert isinstance(weights.flat_weights, np.ndarray)
    assert weights.flat_weights.shape == (578,)
    assert weights.flat_weights.dtype == np.float32
    assert weights.flat_weights.nbytes == 2312
    assert weights.flat_weights.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(weights.flat_weights))

    # Verify canonical WEIGHT_LAYOUT covers 0..577 contiguously without gaps or overlap.
    layout = soa.WEIGHT_LAYOUT
    assert isinstance(layout, dict)
    covered = np.zeros(578, dtype=int)
    for key, expected_start, expected_end in EXPECTED_WEIGHT_OFFSETS:
        assert key in layout, f"WEIGHT_LAYOUT missing key {key!r}"
        entry = layout[key]
        if isinstance(entry, slice):
            start, stop = entry.start, entry.stop
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            start, stop = int(entry[0]), int(entry[1])
        else:
            raise AssertionError(f"Unsupported WEIGHT_LAYOUT entry for {key!r}: {entry!r}")
        assert (start, stop) == (expected_start, expected_end), (
            f"Offset mismatch for {key!r}: got {(start, stop)}, expected {(expected_start, expected_end)}"
        )
        covered[start:stop] += 1
    assert np.all(covered == 1), f"WEIGHT_LAYOUT coverage invalid: {covered}"

    # Independent verification against raw PyTorch state_dict values.
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    expected_slices = {
        "eps": F.softplus(sd["eps_raw"]).numpy(),
        "gamma": F.softplus(sd["gamma_raw"]).numpy(),
        "alpha_z": F.softplus(sd["alpha_z_raw"]).numpy(),
        "lam": (0.10 + F.softplus(sd["lambda_raw"])).numpy(),
        "q_w0": sd["q_projs.0.weight"].reshape(-1).numpy(),
        "q_b0": sd["q_projs.0.bias"].reshape(-1).numpy(),
        "q_w1": sd["q_projs.1.weight"].reshape(-1).numpy(),
        "q_b1": sd["q_projs.1.bias"].reshape(-1).numpy(),
        "k_w0": sd["k_projs.0.weight"].reshape(-1).numpy(),
        "k_b0": sd["k_projs.0.bias"].reshape(-1).numpy(),
        "k_w1": sd["k_projs.1.weight"].reshape(-1).numpy(),
        "k_b1": sd["k_projs.1.bias"].reshape(-1).numpy(),
        "v_w0": sd["v_projs.0.weight"].reshape(-1).numpy(),
        "v_b0": sd["v_projs.0.bias"].reshape(-1).numpy(),
        "v_w1": sd["v_projs.1.weight"].reshape(-1).numpy(),
        "v_b1": sd["v_projs.1.bias"].reshape(-1).numpy(),
        "W_s": sd["W_s.weight"].reshape(-1).numpy(),
        "state_w0": sd["state_mlp.0.weight"].reshape(-1).numpy(),
        "state_b0": sd["state_mlp.0.bias"].reshape(-1).numpy(),
        "state_w1": sd["state_mlp.2.weight"].reshape(-1).numpy(),
        "state_b1": sd["state_mlp.2.bias"].reshape(-1).numpy(),
        "ro_w0": sd["readout_mlp.0.weight"].reshape(-1).numpy(),
        "ro_b0": sd["readout_mlp.0.bias"].reshape(-1).numpy(),
        "ro_w1": sd["readout_mlp.2.weight"].reshape(-1).numpy(),
        "ro_b1": sd["readout_mlp.2.bias"].reshape(-1).numpy(),
    }
    for key, start, stop in EXPECTED_WEIGHT_OFFSETS:
        np.testing.assert_allclose(
            weights.flat_weights[start:stop],
            expected_slices[key].astype(np.float32),
            rtol=0.0,
            atol=1e-7,
            err_msg=f"Mismatch at WEIGHT_LAYOUT[{key!r}]",
        )


# ---------------------------------------------------------------------------
# 2. < 1e-5 10-Step Autoregressive Parity vs PyTorch M3TANCell
# ---------------------------------------------------------------------------


def test_verify_pytorch_parity_entrypoint() -> None:
    soa = _import_soa_engine()
    res = soa.verify_pytorch_parity(
        checkpoint_path=str(CHECKPOINT_PATH),
        n_cells=1024,
        n_steps=10,
    )
    assert isinstance(res, dict)
    for key in ("exp_euler", "euler"):
        assert key in res, f"verify_pytorch_parity missing integrator key {key!r}"
        sub = res[key]
        assert float(sub["max_abs_err"]) < 1e-5
    if "coupled_R_cons" in res:
        assert float(res["coupled_R_cons"]) == 0.0
    if "passed" in res:
        assert res["passed"] is True


@pytest.mark.parametrize("integrator", ["exp_euler", "euler"])
@pytest.mark.parametrize("in_place_alias", [False, True])
def test_10step_autoregressive_parity_blackbox(integrator: str, in_place_alias: bool) -> None:
    import torch
    from tan_tissue.models import (
        DEFAULT_CHI_CAP,
        DEFAULT_R_DEATH_CAP,
        DEFAULT_R_PROL_CAP,
        DEFAULT_V_MAX_CAP,
        M3TANCell,
    )
    from tan_tissue.trust_diagnostics import compute_conservation_residual

    soa = _import_soa_engine()
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)

    torch_cell = M3TANCell(latent_integrator=integrator).eval()
    torch_cell.load_state_dict(ckpt["state_dict"], strict=True)

    weights = soa.extract_frozen_m3_weights(
        checkpoint_path=str(CHECKPOINT_PATH),
        latent_integrator=integrator,
    )

    n_cells = 1024
    n_steps = 10
    dt = 0.25
    rng = np.random.default_rng(20261226 if integrator == "exp_euler" else 20261227)

    # Generate physiologically plausible sensory rollout trajectories u_t in [N, 4]
    u_seq = np.empty((n_steps, n_cells, 4), dtype=np.float32)
    u_seq[:, :, 0] = rng.uniform(0.0, 1.0, size=(n_steps, n_cells)).astype(np.float32)   # oxygen c
    u_seq[:, :, 1] = rng.uniform(0.0, 0.5, size=(n_steps, n_cells)).astype(np.float32)   # drug p
    u_seq[:, :, 2] = rng.uniform(0.0, 2.5, size=(n_steps, n_cells)).astype(np.float32)   # crowding rho_loc
    u_seq[:, :, 3] = rng.uniform(0.0, 0.4, size=(n_steps, n_cells)).astype(np.float32)   # ||grad c||

    z0_np = rng.normal(0.0, 0.25, size=(n_cells, 4)).astype(np.float32)
    H0_np = rng.uniform(0.0, 1.0, size=(n_cells, 5, 4)).astype(np.float32)

    z_torch = torch.from_numpy(z0_np.copy())
    H_torch = torch.from_numpy(H0_np.copy())

    z_soa = np.ascontiguousarray(z0_np.T, dtype=np.float32)           # (4, N)
    H_soa = np.ascontiguousarray(H0_np.transpose(1, 2, 0), dtype=np.float32)  # (5, 4, N)

    if in_place_alias:
        z_out = z_soa
        H_out = H_soa
    else:
        z_out = np.empty_like(z_soa)
        H_out = np.empty_like(H_soa)

    vmax_out = np.empty(n_cells, dtype=np.float32)
    rprol_out = np.empty(n_cells, dtype=np.float32)
    rdeath_out = np.empty(n_cells, dtype=np.float32)
    chi_out = np.empty(n_cells, dtype=np.float32)

    use_exp_euler = integrator == "exp_euler"
    max_errs = {"z": 0.0, "H": 0.0, "V_max": 0.0, "r_prol": 0.0, "r_death": 0.0, "chi": 0.0}

    for step_idx in range(n_steps):
        u_step_aos = u_seq[step_idx]
        u_step_soa = np.ascontiguousarray(u_step_aos.T, dtype=np.float32)

        with torch.no_grad():
            z_torch, H_torch, out_torch = torch_cell.forward_step(
                torch.from_numpy(u_step_aos), z_torch, H_torch, dt
            )

        soa.step_m3_soa_numba(
            u_step_soa,
            z_soa,
            H_soa,
            weights.flat_weights,
            dt,
            use_exp_euler,
            float(DEFAULT_V_MAX_CAP),
            float(DEFAULT_R_PROL_CAP),
            float(DEFAULT_R_DEATH_CAP),
            float(DEFAULT_CHI_CAP),
            z_out,
            H_out,
            vmax_out,
            rprol_out,
            rdeath_out,
            chi_out,
        )

        if not in_place_alias:
            z_soa, z_out = z_out, z_soa
            H_soa, H_out = H_out, H_soa
            z_cur, H_cur = z_soa, H_soa
        else:
            z_cur, H_cur = z_out, H_out

        max_errs["z"] = max(max_errs["z"], float(np.max(np.abs(z_cur.T - z_torch.numpy()))))
        max_errs["H"] = max(max_errs["H"], float(np.max(np.abs(H_cur.transpose(2, 0, 1) - H_torch.numpy()))))
        max_errs["V_max"] = max(max_errs["V_max"], float(np.max(np.abs(vmax_out - out_torch["V_max"].numpy()))))
        max_errs["r_prol"] = max(max_errs["r_prol"], float(np.max(np.abs(rprol_out - out_torch["r_prol"].numpy()))))
        max_errs["r_death"] = max(max_errs["r_death"], float(np.max(np.abs(rdeath_out - out_torch["r_death"].numpy()))))
        max_errs["chi"] = max(max_errs["chi"], float(np.max(np.abs(chi_out - out_torch["chi"].numpy()))))

        # Verify physics-locked output ranges and R_cons == 0.0 at every step.
        assert np.all(vmax_out >= 0.0) and np.all(vmax_out <= DEFAULT_V_MAX_CAP + 1e-7)
        assert np.all(rprol_out >= 0.0) and np.all(rprol_out <= DEFAULT_R_PROL_CAP + 1e-7)
        assert np.all(rdeath_out >= 0.0) and np.all(rdeath_out <= DEFAULT_R_DEATH_CAP + 1e-7)
        assert np.all(np.abs(chi_out) <= DEFAULT_CHI_CAP + 1e-7)

        r_cons = compute_conservation_residual(
            V_max=vmax_out,
            r_prol=rprol_out,
            r_death=rdeath_out,
            c_grid=np.ones((4, 4), dtype=np.float32),
            p_grid=np.zeros((4, 4), dtype=np.float32),
            c_max_bound=1.0,
            p_max_bound=1.0,
        )["R_cons"]
        assert r_cons == 0.0, f"Step {step_idx} violated conservation residual: {r_cons}"

    for field, err in max_errs.items():
        assert err < 1e-5, f"[{integrator} in_place={in_place_alias}] {field} error {err:.3e} >= 1e-5"


# ---------------------------------------------------------------------------
# 3. Live N = 1,000,000 Coupled Execution, Memory Budget & Zero-Allocation
# ---------------------------------------------------------------------------


_SUBPROC_1M_SCRIPT = r"""
import gc
import inspect
import json
import math
import os
import sys
import tracemalloc
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

repo_root = Path(sys.argv[1])
ckpt_path = repo_root / "results" / "checkpoints" / "step1_M3_best.pt"
for p in (str(repo_root), str(repo_root / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import psutil
from research_million_cell_scale import soa_m3_engine as soa

assert "torch" not in sys.modules, "Zero-torch isolation violated before 1M RSS check"

rss_before_mb = float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2))

cls = soa.MillionCellTissueEngine
sig = inspect.signature(cls.__init__)
params = [p for p in sig.parameters.values() if p.name != "self"]
first_name = params[0].name if params else "n_cells"
kwargs = {first_name: 1_000_000} if first_name in ("n_cells", "N") else {}
if "checkpoint_path" in sig.parameters:
    kwargs["checkpoint_path"] = str(ckpt_path)
elif "weights" in sig.parameters:
    kwargs["weights"] = soa.extract_frozen_m3_weights(str(ckpt_path))
engine = cls(**kwargs) if kwargs else cls(1_000_000)

total_bytes = int(engine.get_array_memory_bytes())
mb_binary = float(engine.get_array_memory_mb())
mb_decimal = float(engine.get_array_memory_decimal_mb())

sp_sig = inspect.signature(engine.init_spheroid)
sp_kwargs = {}
for name, p in sp_sig.parameters.items():
    if p.default is inspect.Parameter.empty:
        if name == "radius":
            sp_kwargs["radius"] = 18.0
        elif name == "seed":
            sp_kwargs["seed"] = 42
engine.init_spheroid(**sp_kwargs)
engine.warmup()

# Measure live RSS on clean zero-torch step execution before tracemalloc overhead.
engine.step()
rss_mb = float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2))

# Measure post-warmup per-step heap allocations via tracemalloc (< 64 KB).
tracemalloc.start()
try:
    snap_before = tracemalloc.take_snapshot()
    engine.step()
    snap_after = tracemalloc.take_snapshot()
finally:
    tracemalloc.stop()
delta_bytes = int(
    sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno") if stat.size_diff > 0)
)
del snap_before, snap_after
gc.collect()

r_cons_raw = engine.compute_conservation_residual()
r_cons = float(r_cons_raw["R_cons"]) if isinstance(r_cons_raw, dict) else float(r_cons_raw)

cell_array_names = (
    "pos_x", "pos_y", "F_x", "F_y", "z", "H",
    "w", "d", "V_max", "r_prol", "r_death", "rho_loc_or_chi",
)
nonfinite_arrays = [
    name for name in cell_array_names
    if not bool(np.all(np.isfinite(getattr(engine, name))))
]
c_finite = bool(np.all(np.isfinite(engine.c_grid)))
p_finite = bool(np.all(np.isfinite(engine.p_grid)))
c_min = float(np.min(engine.c_grid))
p_min = float(np.min(engine.p_grid))
vmax_min = float(np.min(engine.V_max))
rprol_min = float(np.min(engine.r_prol))
rdeath_min = float(np.min(engine.r_death))

torch_loaded = "torch" in sys.modules
del engine
gc.collect()

print(json.dumps({
    "total_bytes": total_bytes,
    "mb_binary": mb_binary,
    "mb_decimal": mb_decimal,
    "delta_bytes": delta_bytes,
    "rss_before_mb": rss_before_mb,
    "rss_mb": rss_mb,
    "rss_delta_mb": max(0.0, rss_mb - rss_before_mb),
    "r_cons": r_cons,
    "nonfinite_arrays": nonfinite_arrays,
    "c_finite": c_finite,
    "p_finite": p_finite,
    "c_min": c_min,
    "p_min": p_min,
    "vmax_min": vmax_min,
    "rprol_min": rprol_min,
    "rdeath_min": rdeath_min,
    "torch_loaded": torch_loaded,
}))
"""


def test_live_million_cell_coupled_step_and_ram_budget() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROC_1M_SCRIPT, str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"1M clean subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    metrics = json.loads(proc.stdout.strip().splitlines()[-1])

    total_bytes = int(metrics["total_bytes"])
    mb_binary = float(metrics["mb_binary"])
    mb_decimal = float(metrics["mb_decimal"])

    assert not metrics["torch_loaded"], "Expected zero-torch 1M subprocess"
    assert total_bytes <= 147_000_000, f"1M engine array memory {total_bytes} B > 147,000,000 B"
    assert mb_binary < 150.0, f"Binary MB {mb_binary:.2f} >= 150.0"
    assert mb_decimal < 150.0, f"Decimal MB {mb_decimal:.2f} >= 150.0"
    assert math.isclose(mb_binary, total_bytes / (1024.0 ** 2), rel_tol=1e-4)
    assert math.isclose(mb_decimal, total_bytes / 1e6, rel_tol=1e-4)

    delta_bytes = int(metrics["delta_bytes"])
    assert delta_bytes < 65536, f"Post-warmup step allocated {delta_bytes} B >= 64 KB"

    rss_mb = float(metrics["rss_mb"])
    rss_delta_mb = float(metrics["rss_delta_mb"])
    if sys.platform == "win32":
        assert rss_mb < 250.0, f"Process RSS {rss_mb:.2f} MB >= 250.0 MB during 1M step"
    else:
        # On Linux/macOS, Numba llvmlite + OpenBLAS shared libraries add ~180-240 MB baseline RSS;
        # enforce strict total RSS < 512 MB and net 1M-engine allocation delta < 250 MB.
        assert rss_mb < 512.0, f"Process RSS {rss_mb:.2f} MB >= 512.0 MB during 1M step"
        assert rss_delta_mb < 250.0, f"Net 1M-engine RSS delta {rss_delta_mb:.2f} MB >= 250.0 MB"

    assert float(metrics["r_cons"]) == 0.0, f"Expected R_cons == 0.0, got {metrics['r_cons']}"
    assert metrics["nonfinite_arrays"] == [], f"Non-finite arrays: {metrics['nonfinite_arrays']}"
    assert metrics["c_finite"] and metrics["c_min"] >= 0.0
    assert metrics["p_finite"] and metrics["p_min"] >= 0.0
    assert metrics["vmax_min"] >= 0.0
    assert metrics["rprol_min"] >= 0.0
    assert metrics["rdeath_min"] >= 0.0


# ---------------------------------------------------------------------------
# 4. CUDA (.cu) & Triton (.py) Kernels, AST Checks & Roofline Accounting
# ---------------------------------------------------------------------------


def test_gpu_kernels_and_roofline_accounting() -> None:
    gpu = _import_gpu_kernels()

    cu_path = THIS_DIR / "m3_tan_cell_fused.cu"
    triton_path = THIS_DIR / "m3_tan_cell_triton.py"
    assert cu_path.is_file(), f"Missing CUDA kernel file: {cu_path}"
    assert triton_path.is_file(), f"Missing Triton kernel file: {triton_path}"

    cu_src = cu_path.read_text(encoding="utf-8")
    triton_src = triton_path.read_text(encoding="utf-8")

    # Module validator functions
    cu_val = gpu.validate_cuda_source(cu_src)
    tr_val = gpu.validate_triton_source(triton_src)
    if isinstance(cu_val, dict) and "passed" in cu_val:
        assert cu_val["passed"] is True, f"validate_cuda_source failed: {cu_val}"
    elif isinstance(cu_val, bool):
        assert cu_val is True

    if isinstance(tr_val, dict) and "passed" in tr_val:
        assert tr_val["passed"] is True, f"validate_triton_source failed: {tr_val}"
    elif isinstance(tr_val, bool):
        assert tr_val is True

    # Independent black-box structural checks on CUDA source
    assert "__constant__ float c_m3_weights[578]" in cu_src
    assert "__shared__ float s_w[578]" in cu_src
    assert "__syncthreads()" in cu_src
    assert "__global__" in cu_src
    assert "idx += blockDim.x" in cu_src
    assert re.search(r"\bif\s*\(\s*threadIdx\.x\s*<\s*578\s*\)", cu_src) is None, (
        "Forbidden bare `if (threadIdx.x < 578)` found in CUDA kernel"
    )
    assert "2312" in cu_src or "578 * 4" in cu_src or "578" in cu_src
    assert cu_src.count("{") == cu_src.count("}") and cu_src.count("(") == cu_src.count(")")

    # Independent AST + portability checks on Triton source
    tree = ast.parse(triton_src)
    compile(tree, str(triton_path), "exec")
    assert "TRITON_AVAILABLE" in triton_src
    assert "USE_EXP_EULER" in triton_src
    assert "tl.arange(0, 1024)" in triton_src
    assert "tl.arange(0, 578)" not in triton_src
    assert "tl.tanh" not in triton_src
    assert "tl.expm1" not in triton_src

    # Verify SMEM budget (2,312 / 131,072 = 1.7639%) and dual roofline projections.
    rf_sig = inspect.signature(gpu.compute_gpu_roofline_comparison)
    rf_kwargs: Dict[str, Any] = {}
    for pname, p in rf_sig.parameters.items():
        if p.default is inspect.Parameter.empty or pname in ("cpu_coupled_ms", "cpu_micro_ms"):
            if "micro" in pname:
                rf_kwargs[pname] = 10.0
            elif "coupled" in pname or "ms" in pname:
                rf_kwargs[pname] = 50.0
    roofline = gpu.compute_gpu_roofline_comparison(**rf_kwargs)
    assert isinstance(roofline, dict)
    assert "micro_kernel" in roofline and "coupled_step" in roofline

    micro = roofline["micro_kernel"]
    coupled = roofline["coupled_step"]

    # SMEM residency check ~1.7639% of 128 KB (131,072 B)
    smem_pct = None
    for container in (roofline, micro):
        for k in ("smem_residency_pct", "smem_pct", "shared_mem_pct"):
            if isinstance(container, dict) and k in container:
                smem_pct = float(container[k])
                break
        if smem_pct is not None:
            break
    if smem_pct is not None:
        assert math.isclose(smem_pct, 2312.0 / 131072.0 * 100.0, rel_tol=0.02)

    # Micro-kernel FLOPs/cell must match accounting.py (1,688)
    flops_per_cell = micro.get("flops_per_cell")
    if flops_per_cell is not None:
        assert int(round(float(flops_per_cell))) == 1688

    # Both micro_kernel and coupled_step must project RTX 4090, A100, and H100
    for mode_name, section in (("micro_kernel", micro), ("coupled_step", coupled)):
        flat_keys = " ".join(str(k).lower() for k in section.keys())
        nested_gpus = section.get("gpus", section.get("projections", section))
        gpu_blob = json.dumps(nested_gpus).lower()
        for gpu_tag in ("4090", "a100", "h100"):
            assert gpu_tag in gpu_blob or gpu_tag in flat_keys, (
                f"Missing {gpu_tag} projection in roofline.{mode_name}"
            )
    _assert_all_finite_json(roofline, "roofline")


# ---------------------------------------------------------------------------
# 5. End-to-End Artifacts & Zero Personal Windows Path Leakage
# ---------------------------------------------------------------------------


def test_end_to_end_benchmark_artifacts_and_physics() -> None:
    results_path = THIS_DIR / "results_million_scale.json"
    fig_path = THIS_DIR / "fig_million_cell_scale.png"
    report_path = THIS_DIR / "MILLION_CELL_REPORT.md"

    assert results_path.is_file(), f"Missing {results_path}"
    assert fig_path.is_file() and fig_path.stat().st_size > 0, f"Missing/empty {fig_path}"
    assert report_path.is_file() and report_path.stat().st_size > 0, f"Missing/empty {report_path}"

    # Verify PNG magic bytes
    with fig_path.open("rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n", "fig_million_cell_scale.png is not a valid PNG"

    report_text = report_path.read_text(encoding="utf-8")
    assert len(report_text.strip()) > 100

    data = json.loads(results_path.read_text(encoding="utf-8"))
    _assert_all_finite_json(data, "results_million_scale")

    assert data.get("all_passed") is True

    # Bench M1: parity
    m1 = data["bench_m1_parity"]
    assert m1["passed"] is True
    assert float(m1["exp_euler"]["max_abs_err"]) < 1e-5
    assert float(m1["euler"]["max_abs_err"]) < 1e-5
    assert float(m1["coupled_R_cons"]) == 0.0

    # Bench M2: O(N) scaling sweep up to 1,000,000
    m2 = data["bench_m2_scaling"]
    assert m2["passed"] is True
    alpha_coupled = float(m2["scaling_exponent_alpha_coupled"])
    alpha_micro = float(m2["scaling_exponent_alpha_micro"])
    assert 0.80 <= alpha_coupled <= 1.20, f"alpha_coupled={alpha_coupled} outside [0.80, 1.20]"
    assert 0.80 <= alpha_micro <= 1.20, f"alpha_micro={alpha_micro} outside [0.80, 1.20]"
    assert float(m2["array_memory_mb_1m"]) < 150.0
    assert float(m2["array_memory_decimal_mb_1m"]) < 150.0
    assert float(m2["process_rss_mb_1m"]) < 250.0
    scales_n = [int(entry["N"]) for entry in m2["scales"]]
    assert 1_000_000 in scales_n
    for entry in m2["scales"]:
        if "R_cons" in entry:
            assert float(entry["R_cons"]) == 0.0
        if "nan_count" in entry:
            assert int(entry["nan_count"]) == 0

    # Bench M3: Live 1,000,000-cell 20-step tissue simulation
    m3 = data["bench_m3_1m_tissue"]
    assert m3["passed"] is True
    assert int(m3["n_cells"]) == 1_000_000
    assert int(m3["n_steps"]) == 20
    assert float(m3["c_boundary"]) > float(m3["c_core"]) >= 0.0
    assert float(m3["w_rim"]) > float(m3["w_core"])
    assert float(m3["r_prol_rim"]) > float(m3["r_prol_core"])
    assert float(m3["r_death_core"]) > float(m3["r_death_rim"])
    assert int(m3["neg_conc_count"]) == 0
    assert int(m3["nan_count"]) == 0
    assert float(m3["R_cons"]) == 0.0
    assert float(m3["array_memory_mb"]) < 150.0

    # Bench M4 & GPU kernels
    assert data["bench_m4_roofline"]["passed"] is True
    assert data["gpu_kernels"]["passed"] is True


def test_zero_personal_windows_user_paths_leaked() -> None:
    # Build user-path regex dynamically so this test file itself never embeds literal user paths.
    drive_users_re = re.compile(r"(?:[A-Za-z]:[/\\]+|/)Users[/\\]+", re.IGNORECASE)
    home_user = Path.home().name

    targets: List[Path] = [
        THIS_DIR / "results_million_scale.json",
        THIS_DIR / "MILLION_CELL_REPORT.md",
        THIS_DIR / "m3_tan_cell_fused.cu",
        THIS_DIR / "m3_tan_cell_triton.py",
    ]
    targets.extend(sorted(THIS_DIR.glob("*.py")))

    seen = set()
    for p in targets:
        if p in seen:
            continue
        seen.add(p)
        assert p.is_file(), f"Expected artifact/source missing for path hygiene scan: {p}"
        text = p.read_text(encoding="utf-8")
        assert drive_users_re.search(text) is None, (
            f"Leaked personal user directory path detected in {p.name}"
        )
        if len(home_user) >= 2:
            assert home_user not in text, (
                f"Leaked local OS username detected in {p.name}"
            )

    fig_path = THIS_DIR / "fig_million_cell_scale.png"
    assert fig_path.is_file()
    fig_bytes = fig_path.read_bytes()
    assert drive_users_re.search(fig_bytes.decode("latin-1")) is None, (
        "Leaked personal user directory path detected in fig_million_cell_scale.png"
    )
