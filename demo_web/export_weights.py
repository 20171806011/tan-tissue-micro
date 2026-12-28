"""Export trained 578-param M3TANCell weights and 8-cell PyTorch reference fixture.

Generates:
  - demo_web/weights_m3_578.json
  - demo_web/ref_step_fixture.json

Run from anywhere:
  python demo_web/export_weights.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.models import M3TANCell, count_parameters  # noqa: E402


EXPECTED_NUM_TENSORS = 25
EXPECTED_NUM_PARAMS = 578
EXPECTED_FP32_BYTES = 2312


def compute_fp32_sha256(state_dict: Dict[str, torch.Tensor]) -> tuple[str, int, int]:
    """Compute deterministic SHA-256 over sorted keys serialized as contiguous <f4."""
    hasher = hashlib.sha256()
    total_params = 0
    total_bytes = 0
    for key in sorted(state_dict.keys()):
        arr = np.ascontiguousarray(state_dict[key].detach().cpu().numpy(), dtype="<f4")
        raw = arr.tobytes(order="C")
        hasher.update(raw)
        total_params += int(arr.size)
        total_bytes += len(raw)
    return hasher.hexdigest(), total_params, total_bytes


def build_reference_inputs() -> tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Construct N=8 diverse test cells covering normoxia, hypoxia, drug, crowding, latent z, and gradient."""
    dt = 0.25
    labels = [
        "steady_normoxia",
        "acute_hypoxia_jump",
        "drug_onset",
        "high_crowding",
        "zero_crowding",
        "nonzero_latent_z",
        "boundary_gradient",
        "reoxygenation_mixed",
    ]

    # u: [8, 4] -> [c_cell, p_cell, rho_loc, ||grad_c||]
    u_data = [
        [0.98, 0.00, 0.45, 0.08],   # 0: steady normoxia
        [0.12, 0.00, 0.55, 0.65],   # 1: acute hypoxia jump
        [0.80, 1.10, 0.40, 0.22],   # 2: drug onset (triggers surprise S_1 > 0)
        [0.60, 0.15, 1.48, 0.35],   # 3: high crowding (rho_loc > 1.2)
        [0.99, 0.00, 0.00, 0.02],   # 4: zero crowding (rho_loc = 0)
        [0.42, 0.85, 0.62, 0.48],   # 5: non-zero latent z
        [0.88, 0.30, 0.25, 1.95],   # 6: boundary high gradient
        [0.96, 0.05, 0.70, 0.12],   # 7: reoxygenation + drug clearance
    ]

    # z: [8, 4]
    z_data = [
        [0.00, 0.00, 0.00, 0.00],
        [0.05, -0.04, 0.02, -0.01],
        [0.00, 0.00, 0.00, 0.00],
        [0.25, -0.15, 0.10, -0.30],
        [-0.40, 0.35, -0.20, 0.15],
        [1.15, -1.20, 0.95, -1.05],
        [0.12, 0.08, -0.18, 0.24],
        [-0.85, 0.90, 0.60, -0.75],
    ]

    # H: [8, 5, 4] (oldest -> most recent prior to current u)
    H_data = [
        # 0: steady normoxia (identical history)
        [[0.98, 0.00, 0.45, 0.08] for _ in range(5)],
        # 1: acute hypoxia jump (normoxia dropping sharply into current u=0.12)
        [
            [0.96, 0.00, 0.48, 0.09],
            [0.95, 0.00, 0.49, 0.10],
            [0.94, 0.00, 0.50, 0.11],
            [0.90, 0.00, 0.51, 0.14],
            [0.82, 0.00, 0.53, 0.20],
        ],
        # 2: drug onset (zero drug in history, sudden p=1.10 in u)
        [
            [0.82, 0.00, 0.40, 0.20],
            [0.81, 0.00, 0.40, 0.21],
            [0.80, 0.00, 0.40, 0.21],
            [0.80, 0.00, 0.40, 0.22],
            [0.80, 0.00, 0.40, 0.22],
        ],
        # 3: high crowding buildup
        [
            [0.72, 0.10, 0.85, 0.25],
            [0.69, 0.12, 1.02, 0.28],
            [0.66, 0.13, 1.18, 0.30],
            [0.63, 0.14, 1.31, 0.33],
            [0.61, 0.15, 1.40, 0.34],
        ],
        # 4: zero crowding
        [
            [0.97, 0.00, 0.00, 0.03],
            [0.98, 0.00, 0.00, 0.03],
            [0.98, 0.00, 0.00, 0.02],
            [0.99, 0.00, 0.00, 0.02],
            [0.99, 0.00, 0.00, 0.02],
        ],
        # 5: oscillatory history for non-zero z
        [
            [0.55, 0.40, 0.58, 0.35],
            [0.48, 0.60, 0.60, 0.42],
            [0.45, 0.75, 0.61, 0.45],
            [0.43, 0.80, 0.62, 0.47],
            [0.42, 0.83, 0.62, 0.48],
        ],
        # 6: boundary gradient spike
        [
            [0.92, 0.25, 0.24, 0.25],
            [0.91, 0.26, 0.24, 0.30],
            [0.90, 0.28, 0.25, 0.35],
            [0.89, 0.29, 0.25, 0.42],
            [0.88, 0.30, 0.25, 0.55],
        ],
        # 7: reoxygenation after hypoxia + high drug
        [
            [0.20, 1.10, 0.92, 0.55],
            [0.22, 1.10, 0.90, 0.52],
            [0.24, 1.05, 0.86, 0.48],
            [0.35, 0.65, 0.80, 0.35],
            [0.58, 0.25, 0.74, 0.22],
        ],
    ]

    u = torch.tensor(u_data, dtype=torch.float32)
    z = torch.tensor(z_data, dtype=torch.float32)
    H = torch.tensor(H_data, dtype=torch.float32)
    assert u.shape == (8, 4)
    assert z.shape == (8, 4)
    assert H.shape == (8, 5, 4)
    return labels, u, z, H, dt


def run_forward_mode(
    cfg: SimConfig,
    state_dict: Dict[str, torch.Tensor],
    u: torch.Tensor,
    z: torch.Tensor,
    H: torch.Tensor,
    dt: float,
    integrator: str,
) -> Dict[str, Any]:
    model = M3TANCell(cfg=cfg, latent_integrator=integrator)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    with torch.no_grad():
        z_next, H_next, out = model.forward_step(u, z, H, dt=dt)
    return {
        "z_next": z_next.detach().cpu().numpy().astype("<f4").tolist(),
        "H_next": H_next.detach().cpu().numpy().astype("<f4").tolist(),
        "V_max": out["V_max"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_prol": out["r_prol"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_death": out["r_death"].detach().cpu().numpy().astype("<f4").tolist(),
        "chi": out["chi"].detach().cpu().numpy().astype("<f4").tolist(),
    }


def main() -> None:
    demo_dir = Path(__file__).resolve().parent
    ckpt_path = REPO_ROOT / "results" / "checkpoints" / "step1_M3_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict: Dict[str, torch.Tensor] = ckpt["state_dict"]

    cfg = SimConfig()
    model = M3TANCell(cfg=cfg, latent_integrator="euler")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    loaded_sd = model.state_dict()
    assert len(loaded_sd) == EXPECTED_NUM_TENSORS, (
        f"Expected {EXPECTED_NUM_TENSORS} tensors in state_dict, got {len(loaded_sd)}"
    )
    n_trainable = count_parameters(model)
    assert n_trainable == EXPECTED_NUM_PARAMS, (
        f"Expected {EXPECTED_NUM_PARAMS} trainable params, got {n_trainable}"
    )

    sha256_hex, total_params, fp32_bytes = compute_fp32_sha256(loaded_sd)
    assert total_params == EXPECTED_NUM_PARAMS, (
        f"Expected {EXPECTED_NUM_PARAMS} scalar params, got {total_params}"
    )
    assert fp32_bytes == EXPECTED_FP32_BYTES, (
        f"Expected {EXPECTED_FP32_BYTES} FP32 bytes, got {fp32_bytes}"
    )

    alpha_z = F.softplus(model.alpha_z_raw).detach().cpu()
    lam = (0.10 + F.softplus(model.lambda_raw)).detach().cpu()
    b_z = float((alpha_z / lam).max().item())

    checkpoint_meta: Dict[str, Any] = {}
    for k, v in ckpt.items():
        if k == "state_dict":
            continue
        if isinstance(v, (np.integer,)):
            checkpoint_meta[k] = int(v)
        elif isinstance(v, (np.floating,)):
            checkpoint_meta[k] = float(v)
        else:
            checkpoint_meta[k] = v

    json_state_dict: Dict[str, Any] = {}
    for key in sorted(loaded_sd.keys()):
        arr = np.ascontiguousarray(loaded_sd[key].detach().cpu().numpy(), dtype="<f4")
        json_state_dict[key] = arr.tolist()

    # Verify JSON round-trip preserves exact FP32 SHA-256
    rt_hasher = hashlib.sha256()
    for key in sorted(json_state_dict.keys()):
        rt_arr = np.ascontiguousarray(np.array(json_state_dict[key], dtype="<f4"), dtype="<f4")
        rt_hasher.update(rt_arr.tobytes(order="C"))
    assert rt_hasher.hexdigest() == sha256_hex, "JSON round-trip altered FP32 SHA-256!"

    weights_payload = {
        "model_name": str(ckpt.get("model_name", "M3")),
        "n_params": EXPECTED_NUM_PARAMS,
        "fp32_bytes": EXPECTED_FP32_BYTES,
        "sha256_fp32_weights": sha256_hex,
        "checkpoint_meta": checkpoint_meta,
        "config": {
            "W": int(cfg.W),
            "d_u": int(cfg.d_u),
            "d_z": int(cfg.d_z),
            "n_heads": int(model.n_heads),
            "d_v": int(model.d_v),
            "V_max_cap": float(cfg.V_max_cap),
            "r_prol_cap": float(cfg.r_prol_cap),
            "r_death_cap": float(cfg.r_death_cap),
            "chi_cap": float(cfg.chi_cap),
            "lambda_max": cfg.lambda_max if hasattr(cfg, "lambda_max") else None,
            "B_z": b_z,
            "alpha_z": [float(x) for x in alpha_z.tolist()],
            "lambda": [float(x) for x in lam.tolist()],
            "L": float(cfg.L),
            "G": int(cfg.G),
            "dt": float(cfg.dt),
        },
        "state_dict": json_state_dict,
    }

    weights_out_path = demo_dir / "weights_m3_578.json"
    with weights_out_path.open("w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)
        f.write("\n")

    # Generate 8-cell Euler + Exp-Euler reference fixture
    labels, u, z, H, dt = build_reference_inputs()
    euler_out = run_forward_mode(cfg, loaded_sd, u, z, H, dt, "euler")
    exp_euler_out = run_forward_mode(cfg, loaded_sd, u, z, H, dt, "exp_euler")

    fixture_payload = {
        "model_name": "M3",
        "n_params": EXPECTED_NUM_PARAMS,
        "weights_sha256": sha256_hex,
        "n_cells": int(u.shape[0]),
        "W": int(cfg.W),
        "d_u": int(cfg.d_u),
        "d_z": int(cfg.d_z),
        "dt": float(dt),
        "case_labels": labels,
        "inputs": {
            "u": u.numpy().astype("<f4").tolist(),
            "z": z.numpy().astype("<f4").tolist(),
            "H": H.numpy().astype("<f4").tolist(),
        },
        "outputs": {
            "euler": euler_out,
            "exp_euler": exp_euler_out,
        },
    }

    fixture_out_path = demo_dir / "ref_step_fixture.json"
    with fixture_out_path.open("w", encoding="utf-8") as f:
        json.dump(fixture_payload, f, indent=2)
        f.write("\n")

    print(
        f"Exported M3TANCell weights: {len(loaded_sd)} tensors, "
        f"{total_params} params, {fp32_bytes} bytes FP32"
    )
    print(f"SHA-256 (sorted <f4): {sha256_hex}")
    print(f"B_z = {b_z:.15f}")
    print(f"Wrote: {weights_out_path}")
    print(f"Wrote: {fixture_out_path} (N={u.shape[0]} cells, euler + exp_euler)")


if __name__ == "__main__":
    main()
