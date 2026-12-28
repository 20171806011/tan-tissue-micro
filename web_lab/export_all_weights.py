"""Export trained M3TANCell (578p), branchless FiLMTANCell (802p),
MetabolicPKTANCell (699p), and CardiacTANCell (709p) weights plus deterministic
PyTorch FP32 reference parity fixtures for TAN-Tissue Web Lab v2.

Generates (inside web_lab/):
  - web_lab/weights_bundle.json
  - web_lab/ref_fixtures.json

Run from anywhere (native Windows PowerShell / cross-platform):
  python web_lab/export_all_weights.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F


WEB_LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_LAB_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from immune_tme_demo.film_tan_model import (  # noqa: E402
    CELL_TYPE_NAMES,
    DEFAULT_R_KILL_CAP,
    FILM_DIM,
    NUM_CELL_TYPES,
    FiLMTANCell,
)
from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.models import M3TANCell, count_parameters  # noqa: E402
from research_phase1b_metabolism.metabolic_pk_model import (  # noqa: E402
    MetabolicPKTANCell,
    MetabolicSimConfig,
    count_parameters as count_metabolic_parameters,
    latent_bound_Bz as metabolic_latent_bound_Bz,
)
from research_phase3_cardiac_bocf.cardiac_tan_model import (  # noqa: E402
    CardiacTANCell,
    D_FIB_MAX,
    D_FIB_MIN,
    G_CAL_MAX,
    G_CAL_MIN,
    G_KR_MAX,
    G_KR_MIN,
    compute_latent_bound_Bz as cardiac_compute_latent_bound_Bz,
    count_parameters as count_cardiac_parameters,
)


EXPECTED_M3_TENSORS = 25
EXPECTED_M3_PARAMS = 578
EXPECTED_M3_FP32_BYTES = 2312

EXPECTED_FILM_TENSORS = 27
EXPECTED_FILM_BACKBONE_PARAMS = 578
EXPECTED_FILM_LUT_PARAMS = 224
EXPECTED_FILM_PARAMS = 802
EXPECTED_FILM_FP32_BYTES = 3208
EXPECTED_KILL_TYPE_MASK = [0.0, 1.0, 0.15, 0.0]

EXPECTED_METABOLIC_TENSORS = 25
EXPECTED_METABOLIC_PARAMS = 699
EXPECTED_METABOLIC_FP32_BYTES = 2796

EXPECTED_CARDIAC_TENSORS = 25
EXPECTED_CARDIAC_PARAMS = 709
EXPECTED_CARDIAC_FP32_BYTES = 2836


def compute_fp32_sha256(state_dict: Dict[str, Any]) -> Tuple[str, int, int]:
    """Compute deterministic SHA-256 over sorted keys serialized as contiguous <f4."""
    hasher = hashlib.sha256()
    total_params = 0
    total_bytes = 0
    for key in sorted(state_dict.keys()):
        val = state_dict[key]
        if isinstance(val, torch.Tensor):
            raw_np = val.detach().cpu().numpy()
        else:
            raw_np = np.asarray(val, dtype=np.float32)
        arr = np.ascontiguousarray(raw_np, dtype="<f4")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite value encountered in tensor {key!r}")
        raw = arr.tobytes(order="C")
        hasher.update(raw)
        total_params += int(arr.size)
        total_bytes += len(raw)
    return hasher.hexdigest(), total_params, total_bytes


def serialize_state_dict_fp32(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Convert sorted tensor dict into contiguous little-endian FP32 nested lists."""
    out: Dict[str, Any] = {}
    for key in sorted(state_dict.keys()):
        arr = np.ascontiguousarray(state_dict[key].detach().cpu().numpy(), dtype="<f4")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite value encountered when serializing {key!r}")
        out[key] = arr.tolist()
    return out


def compute_latent_bounds(
    alpha_z_raw: torch.Tensor,
    lambda_raw: torch.Tensor,
    lambda_max: Any = None,
) -> Tuple[List[float], List[float], float]:
    """Compute alpha_z, lambda, and exact dissipative bound B_z = max(alpha_z / lambda)."""
    alpha_z = F.softplus(alpha_z_raw).detach().cpu()
    lam = (0.10 + F.softplus(lambda_raw)).detach().cpu()
    if lambda_max is not None:
        lam = torch.clamp(lam, max=float(lambda_max))
    b_z = float((alpha_z / lam).max().item())
    return (
        [float(x) for x in alpha_z.tolist()],
        [float(x) for x in lam.tolist()],
        b_z,
    )


def build_m3_reference_inputs() -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Construct N=8 diverse test cells for M3TANCell (matching demo_web reference cases)."""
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
        [[0.98, 0.00, 0.45, 0.08] for _ in range(5)],
        [
            [0.96, 0.00, 0.48, 0.09],
            [0.95, 0.00, 0.49, 0.10],
            [0.94, 0.00, 0.50, 0.11],
            [0.90, 0.00, 0.51, 0.14],
            [0.82, 0.00, 0.53, 0.20],
        ],
        [
            [0.82, 0.00, 0.40, 0.20],
            [0.81, 0.00, 0.40, 0.21],
            [0.80, 0.00, 0.40, 0.21],
            [0.80, 0.00, 0.40, 0.22],
            [0.80, 0.00, 0.40, 0.22],
        ],
        [
            [0.72, 0.10, 0.85, 0.25],
            [0.69, 0.12, 1.02, 0.28],
            [0.66, 0.13, 1.18, 0.30],
            [0.63, 0.14, 1.31, 0.33],
            [0.61, 0.15, 1.40, 0.34],
        ],
        [
            [0.97, 0.00, 0.00, 0.03],
            [0.98, 0.00, 0.00, 0.03],
            [0.98, 0.00, 0.00, 0.02],
            [0.99, 0.00, 0.00, 0.02],
            [0.99, 0.00, 0.00, 0.02],
        ],
        [
            [0.55, 0.40, 0.58, 0.35],
            [0.48, 0.60, 0.60, 0.42],
            [0.45, 0.75, 0.61, 0.45],
            [0.43, 0.80, 0.62, 0.47],
            [0.42, 0.83, 0.62, 0.48],
        ],
        [
            [0.92, 0.25, 0.24, 0.25],
            [0.91, 0.26, 0.24, 0.30],
            [0.90, 0.28, 0.25, 0.35],
            [0.89, 0.29, 0.25, 0.42],
            [0.88, 0.30, 0.25, 0.55],
        ],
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


def build_film_reference_inputs() -> Tuple[
    List[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float
]:
    """Construct N=12 diverse test cells covering all 4 cell types across TME regimes."""
    dt = 0.25
    # Cycles cleanly over all 4 types (0=Tumor, 1=CD8+ T, 2=Macrophage, 3=CAF) x 3
    cell_type_data = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    labels = [
        "tumor_normoxia_prolif",
        "tcell_high_chemokine_grad",
        "macrophage_hypoxic_infiltrating",
        "caf_dense_stroma_nonzero_z",
        "tumor_acute_hypoxia_jump",
        "tcell_zero_crowding_sprint",
        "macrophage_crowded_washout",
        "caf_hypoxic_boundary_grad",
        "tumor_severe_hypoxia_crowded",
        "tcell_hypoxic_surprise_activation",
        "macrophage_steady_surveillance",
        "caf_reoxygenation_mixed_z",
    ]

    # u: [12, 4] -> [c_cell, q_cell, rho_loc, ||grad_drive||]
    u_data = [
        [0.95, 0.05, 0.42, 0.06],   # 0: Tumor normoxia
        [0.82, 0.95, 0.30, 1.45],   # 1: CD8+ T high chemokine + gradient
        [0.24, 0.60, 0.78, 0.55],   # 2: Macrophage hypoxic infiltrating
        [0.72, 0.12, 1.35, 0.10],   # 3: CAF dense stroma
        [0.14, 0.20, 0.65, 0.40],   # 4: Tumor acute hypoxia jump
        [0.92, 1.30, 0.00, 1.85],   # 5: CD8+ T zero crowding sprint
        [0.58, 0.08, 1.42, 0.18],   # 6: Macrophage crowded washout
        [0.18, 0.35, 0.90, 1.10],   # 7: CAF hypoxic boundary
        [0.08, 0.15, 1.55, 0.25],   # 8: Tumor severe hypoxia + crowding
        [0.28, 1.10, 0.48, 0.92],   # 9: CD8+ T hypoxic surprise activation
        [0.88, 0.45, 0.50, 0.30],   # 10: Macrophage steady surveillance
        [0.90, 0.02, 0.85, 0.12],   # 11: CAF reoxygenation mixed
    ]

    # z: [12, 4] (both zero and non-zero within [-0.95, +0.95])
    z_data = [
        [0.00, 0.00, 0.00, 0.00],
        [0.12, 0.28, -0.15, 0.42],
        [-0.35, 0.18, 0.24, -0.10],
        [0.45, -0.52, 0.30, -0.25],
        [0.10, -0.08, 0.15, -0.05],
        [-0.60, 0.72, -0.40, 0.65],
        [0.22, -0.18, 0.48, -0.32],
        [-0.15, 0.05, 0.35, 0.12],
        [0.75, -0.80, 0.68, -0.55],
        [0.00, 0.00, 0.00, 0.00],
        [-0.25, 0.30, -0.18, 0.22],
        [-0.78, 0.82, 0.52, -0.68],
    ]

    # H: [12, 5, 4]
    H_data = [
        # 0: Tumor steady normoxia
        [[0.95, 0.05, 0.42, 0.06] for _ in range(5)],
        # 1: CD8+ T rising chemokine & gradient (surprise > 0)
        [
            [0.85, 0.15, 0.28, 0.30],
            [0.84, 0.25, 0.28, 0.50],
            [0.83, 0.40, 0.29, 0.75],
            [0.83, 0.58, 0.29, 1.00],
            [0.82, 0.72, 0.30, 1.20],
        ],
        # 2: Macrophage entering hypoxic zone
        [
            [0.70, 0.22, 0.52, 0.25],
            [0.58, 0.32, 0.60, 0.34],
            [0.45, 0.42, 0.66, 0.42],
            [0.36, 0.50, 0.72, 0.48],
            [0.29, 0.56, 0.75, 0.52],
        ],
        # 3: CAF dense stroma buildup
        [
            [0.76, 0.10, 1.10, 0.08],
            [0.75, 0.11, 1.18, 0.09],
            [0.74, 0.11, 1.24, 0.09],
            [0.73, 0.12, 1.30, 0.10],
            [0.72, 0.12, 1.33, 0.10],
        ],
        # 4: Tumor acute hypoxia jump
        [
            [0.92, 0.05, 0.55, 0.10],
            [0.88, 0.08, 0.58, 0.14],
            [0.80, 0.10, 0.60, 0.20],
            [0.62, 0.14, 0.62, 0.28],
            [0.38, 0.18, 0.64, 0.35],
        ],
        # 5: CD8+ T zero crowding sprint
        [
            [0.94, 0.60, 0.02, 0.90],
            [0.93, 0.78, 0.01, 1.10],
            [0.93, 0.92, 0.00, 1.35],
            [0.92, 1.08, 0.00, 1.55],
            [0.92, 1.18, 0.00, 1.70],
        ],
        # 6: Macrophage chemokine washout + crowding
        [
            [0.65, 0.75, 1.15, 0.60],
            [0.63, 0.58, 1.22, 0.48],
            [0.61, 0.40, 1.29, 0.36],
            [0.60, 0.25, 1.35, 0.27],
            [0.59, 0.14, 1.39, 0.22],
        ],
        # 7: CAF hypoxic boundary
        [
            [0.35, 0.30, 0.86, 0.55],
            [0.30, 0.32, 0.87, 0.68],
            [0.25, 0.33, 0.88, 0.82],
            [0.22, 0.34, 0.89, 0.95],
            [0.19, 0.35, 0.90, 1.04],
        ],
        # 8: Tumor severe hypoxia + high crowding
        [
            [0.22, 0.12, 1.35, 0.18],
            [0.18, 0.13, 1.42, 0.20],
            [0.14, 0.14, 1.48, 0.22],
            [0.11, 0.14, 1.52, 0.24],
            [0.09, 0.15, 1.54, 0.25],
        ],
        # 9: CD8+ T sudden chemokine pulse under hypoxia
        [
            [0.30, 0.10, 0.48, 0.15],
            [0.29, 0.12, 0.48, 0.18],
            [0.29, 0.14, 0.48, 0.20],
            [0.28, 0.18, 0.48, 0.24],
            [0.28, 0.22, 0.48, 0.28],
        ],
        # 10: Macrophage steady surveillance
        [[0.88, 0.45, 0.50, 0.30] for _ in range(5)],
        # 11: CAF reoxygenation mixed
        [
            [0.25, 0.40, 1.05, 0.42],
            [0.38, 0.30, 1.00, 0.35],
            [0.52, 0.20, 0.95, 0.28],
            [0.68, 0.10, 0.90, 0.20],
            [0.80, 0.05, 0.87, 0.15],
        ],
    ]

    u = torch.tensor(u_data, dtype=torch.float32)
    z = torch.tensor(z_data, dtype=torch.float32)
    H = torch.tensor(H_data, dtype=torch.float32)
    cell_type = torch.tensor(cell_type_data, dtype=torch.int64)
    assert u.shape == (12, 4)
    assert z.shape == (12, 4)
    assert H.shape == (12, 5, 4)
    assert cell_type.shape == (12,)
    return labels, u, z, H, cell_type, dt


def run_m3_forward(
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


def run_film_forward(
    cfg: SimConfig,
    trainable_state_dict: Dict[str, torch.Tensor],
    kill_mask: torch.Tensor,
    u: torch.Tensor,
    z: torch.Tensor,
    H: torch.Tensor,
    cell_type: torch.Tensor,
    dt: float,
    integrator: str,
) -> Dict[str, Any]:
    model = FiLMTANCell(
        cfg=cfg,
        num_cell_types=NUM_CELL_TYPES,
        latent_integrator=integrator,
        init_preset="tme_biophysical",
        r_kill_cap=DEFAULT_R_KILL_CAP,
        seed=42,
    )
    full_sd = dict(trainable_state_dict)
    full_sd["kill_type_mask"] = kill_mask.clone()
    model.load_state_dict(full_sd, strict=True)
    model.eval()
    with torch.no_grad():
        z_next, H_next, out = model.forward_step(u, z, H, cell_type, dt=dt)
    return {
        "z_next": z_next.detach().cpu().numpy().astype("<f4").tolist(),
        "H_next": H_next.detach().cpu().numpy().astype("<f4").tolist(),
        "V_max": out["V_max"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_prol": out["r_prol"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_death": out["r_death"].detach().cpu().numpy().astype("<f4").tolist(),
        "chi": out["chi"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_kill": out["r_kill"].detach().cpu().numpy().astype("<f4").tolist(),
    }


def build_metabolic_reference_inputs() -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Construct N=8 diverse cells for MetabolicPKTANCell (d_u=6, d_z=4, W=5)."""
    dt = 0.25
    labels = [
        "normoxia_no_drug",
        "warburg_acidosis_low_o2",
        "weak_base_uptake_rim",
        "weak_acid_trapped_core",
        "high_crowding_acidic",
        "nonzero_latent_mdr",
        "acute_drug_surge",
        "reoxygenation_washout",
    ]
    # u: [8, 6] -> [c, g, a, p_ext, p_int, rho_loc]
    u_data = [
        [0.98, 0.96, 0.02, 0.00, 0.00, 0.40],
        [0.14, 0.42, 0.65, 0.00, 0.00, 0.85],
        [0.82, 0.85, 0.15, 1.00, 0.65, 0.50],
        [0.20, 0.48, 0.72, 0.80, 1.35, 0.78],
        [0.35, 0.55, 0.58, 0.45, 0.30, 1.45],
        [0.52, 0.68, 0.38, 1.10, 0.92, 0.62],
        [0.75, 0.80, 0.20, 1.45, 0.15, 0.30],
        [0.92, 0.90, 0.08, 0.10, 0.40, 0.55],
    ]
    # z: [8, 4]
    z_data = [
        [0.00, 0.00, 0.00, 0.00],
        [0.45, 0.00, 0.00, 0.35],
        [-0.10, 0.55, 0.42, 0.08],
        [0.62, 0.88, 0.95, 0.54],
        [0.38, 0.25, 0.30, 0.68],
        [0.85, 1.40, 1.10, -0.40],
        [-0.25, 0.15, 0.20, -0.15],
        [-0.50, 0.75, 0.60, 0.22],
    ]
    # H: [8, 5, 6]
    H_data = [
        [[0.98, 0.96, 0.02, 0.00, 0.00, 0.40] for _ in range(5)],
        [
            [0.85, 0.90, 0.08, 0.00, 0.00, 0.65],
            [0.65, 0.78, 0.22, 0.00, 0.00, 0.72],
            [0.42, 0.65, 0.38, 0.00, 0.00, 0.78],
            [0.25, 0.52, 0.52, 0.00, 0.00, 0.82],
            [0.18, 0.46, 0.60, 0.00, 0.00, 0.84],
        ],
        [
            [0.84, 0.88, 0.12, 0.20, 0.10, 0.48],
            [0.83, 0.87, 0.13, 0.50, 0.24, 0.49],
            [0.83, 0.86, 0.14, 0.80, 0.40, 0.49],
            [0.82, 0.85, 0.15, 0.95, 0.54, 0.50],
            [0.82, 0.85, 0.15, 1.00, 0.61, 0.50],
        ],
        [
            [0.28, 0.58, 0.55, 0.75, 0.55, 0.74],
            [0.25, 0.55, 0.60, 0.78, 0.78, 0.75],
            [0.23, 0.52, 0.65, 0.80, 1.02, 0.76],
            [0.21, 0.50, 0.69, 0.80, 1.20, 0.77],
            [0.20, 0.49, 0.71, 0.80, 1.29, 0.78],
        ],
        [
            [0.50, 0.70, 0.40, 0.45, 0.22, 1.05],
            [0.45, 0.65, 0.46, 0.45, 0.25, 1.18],
            [0.41, 0.61, 0.51, 0.45, 0.27, 1.28],
            [0.38, 0.58, 0.55, 0.45, 0.29, 1.38],
            [0.36, 0.56, 0.57, 0.45, 0.30, 1.42],
        ],
        [
            [0.55, 0.72, 0.35, 1.05, 0.70, 0.60],
            [0.54, 0.71, 0.36, 1.08, 0.78, 0.61],
            [0.53, 0.70, 0.37, 1.10, 0.84, 0.61],
            [0.52, 0.69, 0.38, 1.10, 0.88, 0.62],
            [0.52, 0.68, 0.38, 1.10, 0.90, 0.62],
        ],
        [
            [0.80, 0.85, 0.16, 0.00, 0.00, 0.28],
            [0.79, 0.84, 0.17, 0.00, 0.00, 0.29],
            [0.78, 0.83, 0.18, 0.05, 0.01, 0.29],
            [0.77, 0.82, 0.19, 0.40, 0.04, 0.30],
            [0.76, 0.81, 0.20, 0.95, 0.09, 0.30],
        ],
        [
            [0.30, 0.45, 0.62, 1.10, 0.95, 0.75],
            [0.48, 0.60, 0.45, 0.75, 0.80, 0.70],
            [0.68, 0.74, 0.28, 0.40, 0.65, 0.64],
            [0.82, 0.84, 0.15, 0.20, 0.52, 0.59],
            [0.89, 0.88, 0.10, 0.12, 0.44, 0.56],
        ],
    ]
    u = torch.tensor(u_data, dtype=torch.float32)
    z = torch.tensor(z_data, dtype=torch.float32)
    H = torch.tensor(H_data, dtype=torch.float32)
    assert u.shape == (8, 6)
    assert z.shape == (8, 4)
    assert H.shape == (8, 5, 6)
    return labels, u, z, H, dt


def run_metabolic_forward(
    cfg: MetabolicSimConfig,
    state_dict: Dict[str, torch.Tensor],
    u: torch.Tensor,
    z: torch.Tensor,
    H: torch.Tensor,
    dt: float,
    integrator: str,
) -> Dict[str, Any]:
    model = MetabolicPKTANCell(
        cfg=cfg,
        latent_integrator=integrator,
        init_preset="warburg_pk_biophysical",
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    with torch.no_grad():
        z_next, H_next, out = model.forward_step(u, z, H, dt=dt)
    return {
        "z_next": z_next.detach().cpu().numpy().astype("<f4").tolist(),
        "H_next": H_next.detach().cpu().numpy().astype("<f4").tolist(),
        "V_O2": out["V_O2"].detach().cpu().numpy().astype("<f4").tolist(),
        "V_Glc": out["V_Glc"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_prol": out["r_prol"].detach().cpu().numpy().astype("<f4").tolist(),
        "r_death": out["r_death"].detach().cpu().numpy().astype("<f4").tolist(),
        "chi": out["chi"].detach().cpu().numpy().astype("<f4").tolist(),
        "k_in": out["k_in"].detach().cpu().numpy().astype("<f4").tolist(),
        "k_eff": out["k_eff"].detach().cpu().numpy().astype("<f4").tolist(),
    }


def build_cardiac_reference_inputs() -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Construct N=8 diverse cardiomyocytes for CardiacTANCell (d_u=6, d_z=5, W=5)."""
    dt = 0.25
    labels = [
        "healthy_control",
        "moderate_herg_block",
        "severe_herg_block_ead",
        "hypoxia_stretch_fibrosis",
        "s1s2_vulnerable_substrate",
        "nonzero_latent_remodeling",
        "acute_ischemic_jump",
        "recovery_washout",
    ]
    # u: [8, 6] -> [c_O2, b_hERG, stretch, apd90_norm, di_norm, ead_load]
    u_data = [
        [0.96, 0.00, 0.10, 252.0 / 300.0, 748.0 / 500.0, 0.00],
        [0.85, 0.50, 0.25, 340.0 / 300.0, 660.0 / 500.0, 0.10],
        [0.42, 0.85, 0.64, 470.0 / 300.0, 530.0 / 500.0, 1.15],
        [0.32, 0.20, 0.82, 315.0 / 300.0, 685.0 / 500.0, 0.18],
        [0.45, 0.78, 0.60, 469.0 / 300.0, 531.0 / 500.0, 1.22],
        [0.65, 0.60, 0.45, 405.0 / 300.0, 595.0 / 500.0, 0.65],
        [0.18, 0.70, 0.72, 430.0 / 300.0, 570.0 / 500.0, 0.90],
        [0.90, 0.10, 0.18, 275.0 / 300.0, 725.0 / 500.0, 0.02],
    ]
    # z: [8, 5]
    z_data = [
        [0.00, 0.00, 0.00, 0.00, 0.00],
        [0.12, 0.35, 0.18, 0.22, 0.28],
        [0.65, 0.92, 0.80, 0.75, 0.88],
        [0.72, 0.18, 0.95, 0.30, 0.48],
        [0.58, 0.84, 0.74, 0.70, 0.82],
        [0.40, 0.62, 0.50, -0.35, 0.55],
        [-0.20, 0.45, 0.60, 0.42, 0.38],
        [-0.45, 0.28, 0.22, -0.18, 0.15],
    ]
    # H: [8, 5, 6]
    H_data = [
        [[0.96, 0.00, 0.10, 252.0 / 300.0, 748.0 / 500.0, 0.00] for _ in range(5)],
        [
            [0.92, 0.10, 0.15, 265.0 / 300.0, 735.0 / 500.0, 0.00],
            [0.90, 0.25, 0.18, 285.0 / 300.0, 715.0 / 500.0, 0.02],
            [0.88, 0.38, 0.21, 305.0 / 300.0, 695.0 / 500.0, 0.04],
            [0.86, 0.46, 0.23, 325.0 / 300.0, 675.0 / 500.0, 0.08],
            [0.85, 0.49, 0.24, 336.0 / 300.0, 664.0 / 500.0, 0.09],
        ],
        [
            [0.65, 0.55, 0.45, 360.0 / 300.0, 640.0 / 500.0, 0.30],
            [0.55, 0.70, 0.54, 410.0 / 300.0, 590.0 / 500.0, 0.65],
            [0.48, 0.80, 0.60, 445.0 / 300.0, 555.0 / 500.0, 0.90],
            [0.44, 0.83, 0.62, 462.0 / 300.0, 538.0 / 500.0, 1.05],
            [0.43, 0.84, 0.63, 468.0 / 300.0, 532.0 / 500.0, 1.12],
        ],
        [
            [0.70, 0.15, 0.40, 275.0 / 300.0, 725.0 / 500.0, 0.05],
            [0.56, 0.18, 0.55, 290.0 / 300.0, 710.0 / 500.0, 0.08],
            [0.45, 0.19, 0.68, 300.0 / 300.0, 700.0 / 500.0, 0.12],
            [0.37, 0.20, 0.76, 310.0 / 300.0, 690.0 / 500.0, 0.15],
            [0.34, 0.20, 0.80, 313.0 / 300.0, 687.0 / 500.0, 0.17],
        ],
        [
            [0.55, 0.68, 0.52, 420.0 / 300.0, 580.0 / 500.0, 0.85],
            [0.50, 0.74, 0.56, 448.0 / 300.0, 552.0 / 500.0, 1.02],
            [0.47, 0.76, 0.58, 460.0 / 300.0, 540.0 / 500.0, 1.12],
            [0.46, 0.77, 0.59, 466.0 / 300.0, 534.0 / 500.0, 1.18],
            [0.45, 0.78, 0.60, 468.0 / 300.0, 532.0 / 500.0, 1.20],
        ],
        [
            [0.68, 0.58, 0.42, 390.0 / 300.0, 610.0 / 500.0, 0.55],
            [0.67, 0.59, 0.43, 396.0 / 300.0, 604.0 / 500.0, 0.58],
            [0.66, 0.60, 0.44, 400.0 / 300.0, 600.0 / 500.0, 0.61],
            [0.65, 0.60, 0.45, 403.0 / 300.0, 597.0 / 500.0, 0.63],
            [0.65, 0.60, 0.45, 404.0 / 300.0, 596.0 / 500.0, 0.64],
        ],
        [
            [0.92, 0.05, 0.15, 255.0 / 300.0, 745.0 / 500.0, 0.00],
            [0.75, 0.25, 0.30, 295.0 / 300.0, 705.0 / 500.0, 0.15],
            [0.52, 0.48, 0.48, 355.0 / 300.0, 645.0 / 500.0, 0.42],
            [0.32, 0.62, 0.62, 400.0 / 300.0, 600.0 / 500.0, 0.70],
            [0.22, 0.68, 0.68, 420.0 / 300.0, 580.0 / 500.0, 0.84],
        ],
        [
            [0.45, 0.75, 0.55, 440.0 / 300.0, 560.0 / 500.0, 0.80],
            [0.58, 0.55, 0.44, 385.0 / 300.0, 615.0 / 500.0, 0.48],
            [0.72, 0.35, 0.32, 335.0 / 300.0, 665.0 / 500.0, 0.22],
            [0.83, 0.18, 0.24, 295.0 / 300.0, 705.0 / 500.0, 0.08],
            [0.88, 0.12, 0.20, 280.0 / 300.0, 720.0 / 500.0, 0.04],
        ],
    ]
    u = torch.tensor(u_data, dtype=torch.float32)
    z = torch.tensor(z_data, dtype=torch.float32)
    H = torch.tensor(H_data, dtype=torch.float32)
    assert u.shape == (8, 6)
    assert z.shape == (8, 5)
    assert H.shape == (8, 5, 6)
    return labels, u, z, H, dt


def run_cardiac_forward(
    state_dict: Dict[str, torch.Tensor],
    u: torch.Tensor,
    z: torch.Tensor,
    H: torch.Tensor,
    dt: float,
    integrator: str,
) -> Dict[str, Any]:
    model = CardiacTANCell(
        latent_integrator=integrator,
        init_preset="cardiac_biophysical",
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    with torch.no_grad():
        z_next, H_next, out = model.forward_step(u, z, H, dt=dt)
    return {
        "z_next": z_next.detach().cpu().numpy().astype("<f4").tolist(),
        "H_next": H_next.detach().cpu().numpy().astype("<f4").tolist(),
        "V_o2": out["V_o2"].detach().cpu().numpy().astype("<f4").tolist(),
        "g_Kr_factor": out["g_Kr_factor"].detach().cpu().numpy().astype("<f4").tolist(),
        "g_CaL_factor": out["g_CaL_factor"].detach().cpu().numpy().astype("<f4").tolist(),
        "D_fibrosis_factor": out["D_fibrosis_factor"].detach().cpu().numpy().astype("<f4").tolist(),
    }


def _verify_all_finite_nested(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _verify_all_finite_nested(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _verify_all_finite_nested(v, f"{path}[{idx}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if not np.isfinite(obj):
            raise ValueError(f"Non-finite scalar at {path}: {obj!r}")


def main() -> None:
    ckpt_path = REPO_ROOT / "results" / "checkpoints" / "step1_M3_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg = SimConfig()

    # ------------------------------------------------------------------
    # 1. M3TANCell (578 params, 25 tensors, 2,312 B FP32)
    # ------------------------------------------------------------------
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_sd: Dict[str, torch.Tensor] = ckpt["state_dict"]

    m3_model = M3TANCell(cfg=cfg, latent_integrator="euler")
    m3_model.load_state_dict(ckpt_sd, strict=True)
    m3_model.eval()

    m3_loaded_sd = m3_model.state_dict()
    assert len(m3_loaded_sd) == EXPECTED_M3_TENSORS, (
        f"Expected {EXPECTED_M3_TENSORS} tensors in M3 state_dict, got {len(m3_loaded_sd)}"
    )
    m3_trainable = count_parameters(m3_model)
    assert m3_trainable == EXPECTED_M3_PARAMS, (
        f"Expected {EXPECTED_M3_PARAMS} M3 trainable params, got {m3_trainable}"
    )

    m3_sha256, m3_total_params, m3_fp32_bytes = compute_fp32_sha256(m3_loaded_sd)
    assert m3_total_params == EXPECTED_M3_PARAMS
    assert m3_fp32_bytes == EXPECTED_M3_FP32_BYTES

    m3_alpha_z, m3_lambda, m3_b_z = compute_latent_bounds(
        m3_model.alpha_z_raw,
        m3_model.lambda_raw,
        getattr(cfg, "lambda_max", None),
    )

    m3_json_sd = serialize_state_dict_fp32(m3_loaded_sd)
    m3_rt_sha, m3_rt_params, m3_rt_bytes = compute_fp32_sha256(m3_json_sd)
    assert m3_rt_sha == m3_sha256, "M3 JSON serialization altered FP32 SHA-256!"
    assert m3_rt_params == EXPECTED_M3_PARAMS
    assert m3_rt_bytes == EXPECTED_M3_FP32_BYTES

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

    # ------------------------------------------------------------------
    # 2. FiLMTANCell (802 trainable params = 578 + 224, 27 tensors, 3,208 B FP32)
    # ------------------------------------------------------------------
    film_model = FiLMTANCell(
        cfg=cfg,
        num_cell_types=NUM_CELL_TYPES,
        latent_integrator="exp_euler",
        init_preset="tme_biophysical",
        r_kill_cap=DEFAULT_R_KILL_CAP,
        seed=42,
    )
    film_model.eval()

    film_trainable_sd = {name: param.detach() for name, param in film_model.named_parameters()}
    assert len(film_trainable_sd) == EXPECTED_FILM_TENSORS, (
        f"Expected {EXPECTED_FILM_TENSORS} trainable tensors in FiLMTANCell, got {len(film_trainable_sd)}"
    )
    assert set(film_model.state_dict().keys()) - set(film_trainable_sd.keys()) == {"kill_type_mask"}

    film_breakdown = film_model.parameter_breakdown()
    assert film_breakdown["shared_backbone"] == EXPECTED_FILM_BACKBONE_PARAMS
    assert film_breakdown["film_lut"] == EXPECTED_FILM_LUT_PARAMS
    assert film_breakdown["total"] == EXPECTED_FILM_PARAMS
    assert film_breakdown["fp32_bytes"] == EXPECTED_FILM_FP32_BYTES

    film_sha256, film_total_params, film_fp32_bytes = compute_fp32_sha256(film_trainable_sd)
    assert film_total_params == EXPECTED_FILM_PARAMS
    assert film_fp32_bytes == EXPECTED_FILM_FP32_BYTES

    film_alpha_z, film_lambda, film_b_z = compute_latent_bounds(
        film_model.backbone.alpha_z_raw,
        film_model.backbone.lambda_raw,
        getattr(cfg, "lambda_max", None),
    )

    kill_mask_arr = np.ascontiguousarray(
        film_model.kill_type_mask.detach().cpu().numpy(), dtype="<f4"
    )
    expected_mask_arr = np.asarray(EXPECTED_KILL_TYPE_MASK, dtype="<f4")
    if not np.array_equal(kill_mask_arr, expected_mask_arr):
        raise AssertionError(
            f"Unexpected kill_type_mask: {kill_mask_arr.tolist()} != {EXPECTED_KILL_TYPE_MASK}"
        )
    kill_mask_list = [float(x) for x in EXPECTED_KILL_TYPE_MASK]

    film_json_sd = serialize_state_dict_fp32(film_trainable_sd)
    film_rt_sha, film_rt_params, film_rt_bytes = compute_fp32_sha256(film_json_sd)
    assert film_rt_sha == film_sha256, "FiLM JSON serialization altered FP32 SHA-256!"
    assert film_rt_params == EXPECTED_FILM_PARAMS
    assert film_rt_bytes == EXPECTED_FILM_FP32_BYTES

    # ------------------------------------------------------------------
    # 2b. MetabolicPKTANCell (699 params, 25 tensors, 2,796 B FP32)
    # ------------------------------------------------------------------
    met_cfg = MetabolicSimConfig()
    met_model = MetabolicPKTANCell(
        cfg=met_cfg,
        latent_integrator="exp_euler",
        init_preset="warburg_pk_biophysical",
    )
    met_model.eval()

    met_loaded_sd = met_model.state_dict()
    assert len(met_loaded_sd) == EXPECTED_METABOLIC_TENSORS, (
        f"Expected {EXPECTED_METABOLIC_TENSORS} tensors in Metabolic state_dict, got {len(met_loaded_sd)}"
    )
    met_trainable = count_metabolic_parameters(met_model)
    assert met_trainable == EXPECTED_METABOLIC_PARAMS, (
        f"Expected {EXPECTED_METABOLIC_PARAMS} Metabolic params, got {met_trainable}"
    )

    met_sha256, met_total_params, met_fp32_bytes = compute_fp32_sha256(met_loaded_sd)
    assert met_total_params == EXPECTED_METABOLIC_PARAMS
    assert met_fp32_bytes == EXPECTED_METABOLIC_FP32_BYTES

    met_alpha_z, met_lambda, met_b_z = compute_latent_bounds(
        met_model.alpha_z_raw,
        met_model.lambda_raw,
        getattr(met_model, "lambda_max", None),
    )
    assert abs(met_b_z - metabolic_latent_bound_Bz(met_model)) < 1e-12

    met_json_sd = serialize_state_dict_fp32(met_loaded_sd)
    met_rt_sha, met_rt_params, met_rt_bytes = compute_fp32_sha256(met_json_sd)
    assert met_rt_sha == met_sha256, "Metabolic JSON serialization altered FP32 SHA-256!"
    assert met_rt_params == EXPECTED_METABOLIC_PARAMS
    assert met_rt_bytes == EXPECTED_METABOLIC_FP32_BYTES

    # ------------------------------------------------------------------
    # 2c. CardiacTANCell (709 params, 25 tensors, 2,836 B FP32)
    # ------------------------------------------------------------------
    card_model = CardiacTANCell(
        latent_integrator="exp_euler",
        init_preset="cardiac_biophysical",
    )
    card_model.eval()

    card_loaded_sd = card_model.state_dict()
    assert len(card_loaded_sd) == EXPECTED_CARDIAC_TENSORS, (
        f"Expected {EXPECTED_CARDIAC_TENSORS} tensors in Cardiac state_dict, got {len(card_loaded_sd)}"
    )
    card_trainable = count_cardiac_parameters(card_model)
    assert card_trainable == EXPECTED_CARDIAC_PARAMS, (
        f"Expected {EXPECTED_CARDIAC_PARAMS} Cardiac params, got {card_trainable}"
    )

    card_sha256, card_total_params, card_fp32_bytes = compute_fp32_sha256(card_loaded_sd)
    assert card_total_params == EXPECTED_CARDIAC_PARAMS
    assert card_fp32_bytes == EXPECTED_CARDIAC_FP32_BYTES

    card_alpha_z, card_lambda, card_b_z = compute_latent_bounds(
        card_model.alpha_z_raw,
        card_model.lambda_raw,
        getattr(card_model, "lambda_max", None),
    )
    assert abs(card_b_z - cardiac_compute_latent_bound_Bz(card_model)) < 1e-12

    card_json_sd = serialize_state_dict_fp32(card_loaded_sd)
    card_rt_sha, card_rt_params, card_rt_bytes = compute_fp32_sha256(card_json_sd)
    assert card_rt_sha == card_sha256, "Cardiac JSON serialization altered FP32 SHA-256!"
    assert card_rt_params == EXPECTED_CARDIAC_PARAMS
    assert card_rt_bytes == EXPECTED_CARDIAC_FP32_BYTES

    # ------------------------------------------------------------------
    # 3. Write web_lab/weights_bundle.json
    # ------------------------------------------------------------------
    weights_bundle = {
        "schema_version": "tan_lab_weights_v2",
        "m3_578": {
            "model_name": str(ckpt.get("model_name", "M3")),
            "n_params": EXPECTED_M3_PARAMS,
            "fp32_bytes": EXPECTED_M3_FP32_BYTES,
            "sha256_fp32_weights": m3_sha256,
            "checkpoint_meta": checkpoint_meta,
            "config": {
                "W": int(cfg.W),
                "d_u": int(cfg.d_u),
                "d_z": int(cfg.d_z),
                "n_heads": int(m3_model.n_heads),
                "d_v": int(m3_model.d_v),
                "V_max_cap": float(cfg.V_max_cap),
                "r_prol_cap": float(cfg.r_prol_cap),
                "r_death_cap": float(cfg.r_death_cap),
                "chi_cap": float(cfg.chi_cap),
                "lambda_max": getattr(cfg, "lambda_max", None),
                "B_z": m3_b_z,
                "alpha_z": m3_alpha_z,
                "lambda": m3_lambda,
                "L": float(cfg.L),
                "G": int(cfg.G),
                "dt": float(cfg.dt),
            },
            "state_dict": m3_json_sd,
        },
        "film_802": {
            "model_name": "FiLMTANCell",
            "init_preset": "tme_biophysical",
            "seed": 42,
            "num_cell_types": int(NUM_CELL_TYPES),
            "cell_type_names": list(CELL_TYPE_NAMES),
            "film_dim": int(FILM_DIM),
            "n_params": EXPECTED_FILM_PARAMS,
            "shared_backbone_params": EXPECTED_FILM_BACKBONE_PARAMS,
            "film_params": EXPECTED_FILM_LUT_PARAMS,
            "fp32_bytes": EXPECTED_FILM_FP32_BYTES,
            "sha256_fp32_weights": film_sha256,
            "config": {
                "W": int(cfg.W),
                "d_u": int(cfg.d_u),
                "d_z": int(cfg.d_z),
                "n_heads": int(film_model.backbone.n_heads),
                "d_v": int(film_model.backbone.d_v),
                "V_max_cap": float(cfg.V_max_cap),
                "r_prol_cap": float(cfg.r_prol_cap),
                "r_death_cap": float(cfg.r_death_cap),
                "chi_cap": float(cfg.chi_cap),
                "r_kill_cap": float(film_model.r_kill_cap),
                "lambda_max": getattr(cfg, "lambda_max", None),
                "B_z": film_b_z,
                "alpha_z": film_alpha_z,
                "lambda": film_lambda,
                "kill_type_mask": kill_mask_list,
                "L": float(cfg.L),
                "G": int(cfg.G),
                "dt": float(cfg.dt),
            },
            "state_dict": film_json_sd,
        },
        "metabolic_699": {
            "model_name": "MetabolicPKTANCell",
            "init_preset": "warburg_pk_biophysical",
            "n_params": EXPECTED_METABOLIC_PARAMS,
            "fp32_bytes": EXPECTED_METABOLIC_FP32_BYTES,
            "sha256_fp32_weights": met_sha256,
            "config": {
                "W": int(met_model.window_size),
                "d_u": int(met_model.d_u),
                "d_z": int(met_model.d_z),
                "d_out": int(met_model.d_out),
                "n_heads": int(met_model.n_heads),
                "d_v": int(met_model.d_v),
                "h_state": int(met_model.h_state),
                "h_ro": int(met_model.h_ro),
                "V_O2_cap": float(met_model.V_O2_cap),
                "V_Glc_cap": float(met_model.V_Glc_cap),
                "r_prol_cap": float(met_model.r_prol_cap),
                "r_death_cap": float(met_model.r_death_cap),
                "chi_cap": float(met_model.chi_cap),
                "k_in_cap": float(met_model.k_in_cap),
                "k_eff_cap": float(met_model.k_eff_cap),
                "B_z": met_b_z,
                "alpha_z": met_alpha_z,
                "lambda": met_lambda,
                "lambda_max": getattr(met_model, "lambda_max", None),
                "L": float(met_cfg.L),
                "G": int(met_cfg.G),
                "dt": float(met_cfg.dt),
            },
            "state_dict": met_json_sd,
        },
        "cardiac_709": {
            "model_name": "CardiacTANCell",
            "init_preset": "cardiac_biophysical",
            "n_params": EXPECTED_CARDIAC_PARAMS,
            "fp32_bytes": EXPECTED_CARDIAC_FP32_BYTES,
            "sha256_fp32_weights": card_sha256,
            "config": {
                "W": int(card_model.window_size),
                "d_u": int(card_model.d_u),
                "d_z": int(card_model.d_z),
                "d_out": int(card_model.d_out),
                "n_heads": int(card_model.n_heads),
                "d_v": int(card_model.d_v),
                "h_state": int(card_model.h_state),
                "h_ro": int(card_model.h_ro),
                "V_o2_cap": float(card_model.V_o2_cap),
                "G_KR_MIN": float(G_KR_MIN),
                "G_KR_MAX": float(G_KR_MAX),
                "G_CAL_MIN": float(G_CAL_MIN),
                "G_CAL_MAX": float(G_CAL_MAX),
                "D_FIB_MIN": float(D_FIB_MIN),
                "D_FIB_MAX": float(D_FIB_MAX),
                "B_z": card_b_z,
                "alpha_z": card_alpha_z,
                "lambda": card_lambda,
                "lambda_max": getattr(card_model, "lambda_max", None),
            },
            "state_dict": card_json_sd,
        },
    }

    _verify_all_finite_nested(weights_bundle, "weights_bundle")
    weights_out_path = WEB_LAB_DIR / "weights_bundle.json"
    with weights_out_path.open("w", encoding="utf-8") as f:
        json.dump(weights_bundle, f, indent=2, allow_nan=False)
        f.write("\n")

    # ------------------------------------------------------------------
    # 4. Generate web_lab/ref_fixtures.json (M3 + FiLM + Metabolic + Cardiac)
    # ------------------------------------------------------------------
    m3_labels, m3_u, m3_z, m3_H, m3_dt = build_m3_reference_inputs()
    m3_euler = run_m3_forward(cfg, m3_loaded_sd, m3_u, m3_z, m3_H, m3_dt, "euler")
    m3_exp_euler = run_m3_forward(cfg, m3_loaded_sd, m3_u, m3_z, m3_H, m3_dt, "exp_euler")

    film_labels, film_u, film_z, film_H, film_ct, film_dt = build_film_reference_inputs()
    film_euler = run_film_forward(
        cfg,
        film_trainable_sd,
        film_model.kill_type_mask,
        film_u,
        film_z,
        film_H,
        film_ct,
        film_dt,
        "euler",
    )
    film_exp_euler = run_film_forward(
        cfg,
        film_trainable_sd,
        film_model.kill_type_mask,
        film_u,
        film_z,
        film_H,
        film_ct,
        film_dt,
        "exp_euler",
    )

    met_labels, met_u, met_z, met_H, met_dt = build_metabolic_reference_inputs()
    met_euler = run_metabolic_forward(met_cfg, met_loaded_sd, met_u, met_z, met_H, met_dt, "euler")
    met_exp_euler = run_metabolic_forward(met_cfg, met_loaded_sd, met_u, met_z, met_H, met_dt, "exp_euler")

    card_labels, card_u, card_z, card_H, card_dt = build_cardiac_reference_inputs()
    card_euler = run_cardiac_forward(card_loaded_sd, card_u, card_z, card_H, card_dt, "euler")
    card_exp_euler = run_cardiac_forward(card_loaded_sd, card_u, card_z, card_H, card_dt, "exp_euler")

    ref_fixtures = {
        "schema_version": "tan_lab_ref_fixtures_v2",
        "m3": {
            "model_name": "M3",
            "n_params": EXPECTED_M3_PARAMS,
            "weights_sha256": m3_sha256,
            "n_cells": int(m3_u.shape[0]),
            "W": int(cfg.W),
            "d_u": int(cfg.d_u),
            "d_z": int(cfg.d_z),
            "dt": float(m3_dt),
            "case_labels": m3_labels,
            "inputs": {
                "u": m3_u.numpy().astype("<f4").tolist(),
                "z": m3_z.numpy().astype("<f4").tolist(),
                "H": m3_H.numpy().astype("<f4").tolist(),
            },
            "outputs": {
                "euler": m3_euler,
                "exp_euler": m3_exp_euler,
            },
        },
        "film": {
            "model_name": "FiLMTANCell",
            "init_preset": "tme_biophysical",
            "seed": 42,
            "num_cell_types": int(NUM_CELL_TYPES),
            "n_params": EXPECTED_FILM_PARAMS,
            "weights_sha256": film_sha256,
            "n_cells": int(film_u.shape[0]),
            "W": int(cfg.W),
            "d_u": int(cfg.d_u),
            "d_z": int(cfg.d_z),
            "dt": float(film_dt),
            "case_labels": film_labels,
            "inputs": {
                "u": film_u.numpy().astype("<f4").tolist(),
                "z": film_z.numpy().astype("<f4").tolist(),
                "H": film_H.numpy().astype("<f4").tolist(),
                "cell_type": [int(x) for x in film_ct.tolist()],
            },
            "outputs": {
                "euler": film_euler,
                "exp_euler": film_exp_euler,
            },
        },
        "metabolic": {
            "model_name": "MetabolicPKTANCell",
            "init_preset": "warburg_pk_biophysical",
            "n_params": EXPECTED_METABOLIC_PARAMS,
            "weights_sha256": met_sha256,
            "n_cells": int(met_u.shape[0]),
            "W": int(met_model.window_size),
            "d_u": int(met_model.d_u),
            "d_z": int(met_model.d_z),
            "dt": float(met_dt),
            "case_labels": met_labels,
            "inputs": {
                "u": met_u.numpy().astype("<f4").tolist(),
                "z": met_z.numpy().astype("<f4").tolist(),
                "H": met_H.numpy().astype("<f4").tolist(),
            },
            "outputs": {
                "euler": met_euler,
                "exp_euler": met_exp_euler,
            },
        },
        "cardiac": {
            "model_name": "CardiacTANCell",
            "init_preset": "cardiac_biophysical",
            "n_params": EXPECTED_CARDIAC_PARAMS,
            "weights_sha256": card_sha256,
            "n_cells": int(card_u.shape[0]),
            "W": int(card_model.window_size),
            "d_u": int(card_model.d_u),
            "d_z": int(card_model.d_z),
            "dt": float(card_dt),
            "case_labels": card_labels,
            "inputs": {
                "u": card_u.numpy().astype("<f4").tolist(),
                "z": card_z.numpy().astype("<f4").tolist(),
                "H": card_H.numpy().astype("<f4").tolist(),
            },
            "outputs": {
                "euler": card_euler,
                "exp_euler": card_exp_euler,
            },
        },
    }

    _verify_all_finite_nested(ref_fixtures, "ref_fixtures")
    fixtures_out_path = WEB_LAB_DIR / "ref_fixtures.json"
    with fixtures_out_path.open("w", encoding="utf-8") as f:
        json.dump(ref_fixtures, f, indent=2, allow_nan=False)
        f.write("\n")

    # ------------------------------------------------------------------
    # 5. Full JSON round-trip verification from disk
    # ------------------------------------------------------------------
    loaded_bundle = json.loads(weights_out_path.read_text(encoding="utf-8"))
    disk_m3_sha, disk_m3_params, disk_m3_bytes = compute_fp32_sha256(loaded_bundle["m3_578"]["state_dict"])
    assert len(loaded_bundle["m3_578"]["state_dict"]) == EXPECTED_M3_TENSORS
    assert disk_m3_params == EXPECTED_M3_PARAMS
    assert disk_m3_bytes == EXPECTED_M3_FP32_BYTES
    assert disk_m3_sha == m3_sha256

    disk_film_sha, disk_film_params, disk_film_bytes = compute_fp32_sha256(
        loaded_bundle["film_802"]["state_dict"]
    )
    assert len(loaded_bundle["film_802"]["state_dict"]) == EXPECTED_FILM_TENSORS
    assert disk_film_params == EXPECTED_FILM_PARAMS
    assert disk_film_bytes == EXPECTED_FILM_FP32_BYTES
    assert disk_film_sha == film_sha256
    assert loaded_bundle["film_802"]["config"]["kill_type_mask"] == EXPECTED_KILL_TYPE_MASK

    loaded_fixtures = json.loads(fixtures_out_path.read_text(encoding="utf-8"))
    _verify_all_finite_nested(loaded_fixtures, "loaded_fixtures")
    assert loaded_fixtures["m3"]["weights_sha256"] == m3_sha256
    assert loaded_fixtures["film"]["weights_sha256"] == film_sha256
    assert sorted(set(loaded_fixtures["film"]["inputs"]["cell_type"])) == [0, 1, 2, 3]

    disk_met_sha, disk_met_params, disk_met_bytes = compute_fp32_sha256(
        loaded_bundle["metabolic_699"]["state_dict"]
    )
    assert len(loaded_bundle["metabolic_699"]["state_dict"]) == EXPECTED_METABOLIC_TENSORS
    assert disk_met_params == EXPECTED_METABOLIC_PARAMS
    assert disk_met_bytes == EXPECTED_METABOLIC_FP32_BYTES
    assert disk_met_sha == met_sha256
    assert loaded_fixtures["metabolic"]["weights_sha256"] == met_sha256

    disk_card_sha, disk_card_params, disk_card_bytes = compute_fp32_sha256(
        loaded_bundle["cardiac_709"]["state_dict"]
    )
    assert len(loaded_bundle["cardiac_709"]["state_dict"]) == EXPECTED_CARDIAC_TENSORS
    assert disk_card_params == EXPECTED_CARDIAC_PARAMS
    assert disk_card_bytes == EXPECTED_CARDIAC_FP32_BYTES
    assert disk_card_sha == card_sha256
    assert loaded_fixtures["cardiac"]["weights_sha256"] == card_sha256

    print(
        f"[OK] m3_578: {len(m3_loaded_sd)} tensors, {disk_m3_params} params, "
        f"{disk_m3_bytes} B FP32, sha256={disk_m3_sha}, B_z={m3_b_z:.15f}"
    )
    print(
        f"[OK] film_802: {len(film_trainable_sd)} trainable tensors, {disk_film_params} params "
        f"(578+224), {disk_film_bytes} B FP32, sha256={disk_film_sha}, B_z={film_b_z:.15f}, "
        f"kill_type_mask={kill_mask_list}"
    )
    print(
        f"[OK] metabolic_699: {len(met_loaded_sd)} tensors, {disk_met_params} params, "
        f"{disk_met_bytes} B FP32, sha256={disk_met_sha}, B_z={met_b_z:.15f}"
    )
    print(
        f"[OK] cardiac_709: {len(card_loaded_sd)} tensors, {disk_card_params} params, "
        f"{disk_card_bytes} B FP32, sha256={disk_card_sha}, B_z={card_b_z:.15f}"
    )
    print(
        f"[OK] ref_fixtures: m3 N={loaded_fixtures['m3']['n_cells']}, "
        f"film N={loaded_fixtures['film']['n_cells']}, "
        f"metabolic N={loaded_fixtures['metabolic']['n_cells']}, "
        f"cardiac N={loaded_fixtures['cardiac']['n_cells']}"
    )
    print(f"[OK] Wrote {weights_out_path.name} and {fixtures_out_path.name} in {WEB_LAB_DIR.name}/")


if __name__ == "__main__":
    main()
