"""1,000,000-cell float32 Structure-of-Arrays (SoA) M3TANCell tissue engine.

Implements:
- Exact 578-parameter (2,312 B) frozen weight extraction from
  `results/checkpoints/step1_M3_best.pt` matching `src/tan_tissue/models.py:M3TANCell`.
- Register-only, zero-allocation Numba `@njit(parallel=True, fastmath=False, cache=True)`
  micro-kernel (`step_m3_soa_numba`) and coupled CIC micro-kernel (`step_m3_coupled_soa_numba`).
- O(N) counting-sort spatial hash (`build_cell_list_numba`) and 3x3 stencil soft mechanics
  (`compute_crowding_and_forces_numba`).
- Positivity-preserving Patankar-IMEX Red-Black Gauss-Seidel 2D PDE solver
  (`step_pde_patankar_imex_numba`) keeping `c >= 0`, `p >= 0`, and `R_cons == 0.0`.
- `MillionCellTissueEngine` strictly within <= 147,000,000 B array memory at N = 1,000,000.
- `verify_pytorch_parity` validating < 1e-5 parity against `M3TANCell` over 10 steps.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataclasses import dataclass
import gc
import math
import pickle
from typing import Any, Dict, Optional, Tuple, Union
import zipfile

import numba as nb
import numpy as np

DEFAULT_V_MAX_CAP = 0.0040
DEFAULT_R_PROL_CAP = 0.60
DEFAULT_R_DEATH_CAP = 0.80
DEFAULT_CHI_CAP = 0.15
DEFAULT_WINDOW_SIZE = 5

GOLDEN_ANGLE_INV = 0.6180339887498949
DEFAULT_CHECKPOINT_REL = "results/checkpoints/step1_M3_best.pt"
N_M3_PARAMS = 578
N_M3_BYTES = 578 * 4  # 2,312 bytes FP32


@dataclass
class _DefaultSimConfig:
    """Zero-torch mirror of `src/tan_tissue/config.py:SimConfig` physical constants."""

    L: float = 1.0
    G: int = 64
    dt: float = 0.25
    l0_um: float = 550.0
    M_pde: int = 4
    K_rb: int = 12
    D_c: float = 0.025
    K_m: float = 0.15
    c_ext_norm: float = 1.0
    D_p: float = 0.025
    K_mp: float = 0.25
    lambda_p: float = 0.05
    V_pmax: float = 0.0008
    gamma_0: float = 20.0
    rho_seal: float = 120.0
    M_mech: int = 1
    r_eq: float = 0.035
    r_cut: float = 0.055
    k_rep: float = 0.80
    k_adh: float = 0.04
    mu_mech: float = 0.25
    eps_g: float = 0.05
    W: int = 5
    d_u: int = 4
    d_z: int = 4
    V_max_cap: float = 0.0040
    r_prol_cap: float = 0.60
    r_death_cap: float = 0.80
    chi_cap: float = 0.15
    w_div: float = 0.85
    eta_deb: float = 0.85
    lambda_clr: float = 0.02
    beta_obs: float = 20.0


def _validate_latent_guardrails(
    latent_integrator: str,
    lambda_max: Optional[float],
    cfg: Optional[Any] = None,
) -> Tuple[str, Optional[float]]:
    if not isinstance(latent_integrator, str) or latent_integrator not in ("euler", "exp_euler"):
        raise ValueError(
            f"Unsupported latent_integrator={latent_integrator!r}; expected 'euler' or 'exp_euler'."
        )
    resolved_lambda_max = lambda_max
    if resolved_lambda_max is None and cfg is not None:
        resolved_lambda_max = getattr(cfg, "lambda_max", None)
    if resolved_lambda_max is not None:
        lam_max_f = float(resolved_lambda_max)
        if not math.isfinite(lam_max_f) or lam_max_f < 0.10:
            raise ValueError(
                f"lambda_max must be finite and >= 0.10 (dissipation floor), got {resolved_lambda_max!r}."
            )
        resolved_lambda_max = lam_max_f
    return latent_integrator, resolved_lambda_max


def _softplus_f32(x: np.ndarray) -> np.ndarray:
    x_f32 = np.asarray(x, dtype=np.float32)
    return np.where(
        x_f32 > np.float32(20.0),
        x_f32,
        np.log1p(np.exp(np.minimum(x_f32, np.float32(20.0)))),
    ).astype(np.float32, copy=False)


def _load_pt_checkpoint_lightweight(resolved_path: Path) -> Dict[str, Any]:
    """Load PyTorch ZIP checkpoint without importing `torch` (saves ~140 MB RSS)."""
    if zipfile.is_zipfile(resolved_path):
        try:
            with zipfile.ZipFile(resolved_path, "r") as zf:
                names = zf.namelist()
                prefix = names[0].split("/")[0] if "/" in names[0] else ""
                pkl_name = f"{prefix}/data.pkl" if prefix else "data.pkl"
                storages: Dict[str, Tuple[str, bytes]] = {}

                def _rebuild_tensor_v2(
                    storage: Tuple[str, bytes],
                    storage_offset: int,
                    size: Tuple[int, ...],
                    stride: Tuple[int, ...],
                    requires_grad: bool,
                    backward_hooks: Any,
                    metadata: Any = None,
                ) -> np.ndarray:
                    dtype_str, raw_bytes = storage
                    arr = np.frombuffer(raw_bytes, dtype=np.dtype(dtype_str))
                    if len(size) == 0:
                        return np.array(arr[storage_offset], copy=True)
                    itemsize = arr.dtype.itemsize
                    byte_strides = tuple(int(s) * itemsize for s in stride)
                    view = np.lib.stride_tricks.as_strided(
                        arr[storage_offset:], shape=size, strides=byte_strides
                    )
                    return np.array(view, copy=True)

                class _ZeroTorchUnpickler(pickle.Unpickler):
                    def persistent_load(self, saved_id: Any) -> Tuple[str, bytes]:
                        typename = saved_id[0]
                        if typename != "storage":
                            raise RuntimeError(f"Unsupported storage type: {typename!r}")
                        data_type, key, _location, _size = saved_id[1:]
                        data_path = f"{prefix}/data/{key}" if prefix else f"data/{key}"
                        if key not in storages:
                            storages[key] = (data_type, zf.read(data_path))
                        return storages[key]

                    def find_class(self, module: str, name: str) -> Any:
                        if module == "torch._utils" and name == "_rebuild_tensor_v2":
                            return _rebuild_tensor_v2
                        if module == "torch" and name == "FloatStorage":
                            return "float32"
                        if module == "torch" and name == "DoubleStorage":
                            return "float64"
                        if module == "torch" and name == "HalfStorage":
                            return "float16"
                        if module == "torch" and name == "LongStorage":
                            return "int64"
                        if module == "torch" and name == "IntStorage":
                            return "int32"
                        if module == "collections" and name == "OrderedDict":
                            from collections import OrderedDict

                            return OrderedDict
                        return super().find_class(module, name)

                with zf.open(pkl_name) as f:
                    obj = _ZeroTorchUnpickler(f).load()
                if isinstance(obj, dict) and "state_dict" in obj:
                    return obj
        except Exception:
            pass

    import torch  # fallback only for non-zip legacy checkpoints

    return torch.load(resolved_path, map_location="cpu", weights_only=False)

# Canonical packed flat float32 layout (578 parameters = 2,312 bytes)
WEIGHT_LAYOUT: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {
    "eps": (0, 4, (4,)),
    "gamma": (4, 6, (2,)),
    "alpha_z": (6, 10, (4,)),
    "lam": (10, 14, (4,)),
    "q_w0": (14, 22, (8,)),
    "q_b0": (22, 23, (1,)),
    "q_w1": (23, 31, (8,)),
    "q_b1": (31, 32, (1,)),
    "k_w0": (32, 36, (4,)),
    "k_b0": (36, 37, (1,)),
    "k_w1": (37, 41, (4,)),
    "k_b1": (41, 42, (1,)),
    "v_w0": (42, 50, (2, 4)),
    "v_b0": (50, 52, (2,)),
    "v_w1": (52, 60, (2, 4)),
    "v_b1": (60, 62, (2,)),
    "W_s": (62, 78, (4, 4)),
    "state_w0": (78, 334, (16, 16)),
    "state_b0": (334, 350, (16,)),
    "state_w1": (350, 414, (4, 16)),
    "state_b1": (414, 418, (4,)),
    "ro_w0": (418, 514, (12, 8)),
    "ro_b0": (514, 526, (12,)),
    "ro_w1": (526, 574, (4, 12)),
    "ro_b1": (574, 578, (4,)),
}


@dataclass(frozen=True)
class FrozenM3Weights:
    """Pre-activated contiguous 578-parameter float32 M3TANCell weights."""

    flat_weights: np.ndarray
    n_params: int = N_M3_PARAMS
    n_bytes: int = N_M3_BYTES
    latent_integrator: str = "exp_euler"
    lambda_max: Optional[float] = None
    V_max_cap: float = DEFAULT_V_MAX_CAP
    r_prol_cap: float = DEFAULT_R_PROL_CAP
    r_death_cap: float = DEFAULT_R_DEATH_CAP
    chi_cap: float = DEFAULT_CHI_CAP
    window_size: int = DEFAULT_WINDOW_SIZE
    checkpoint_rel_path: str = DEFAULT_CHECKPOINT_REL


def _resolve_checkpoint_path(checkpoint_path: Union[str, Path]) -> Tuple[Path, str]:
    """Resolve checkpoint path safely without leaking personal Windows paths."""
    raw = Path(checkpoint_path)
    if raw.exists():
        resolved = raw.resolve()
    else:
        candidate = (_REPO_ROOT / raw).resolve()
        if candidate.exists():
            resolved = candidate
        else:
            raise FileNotFoundError(
                f"Checkpoint not found at relative path '{raw.as_posix()}'."
            )
    try:
        rel_str = resolved.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        rel_str = resolved.name
    return resolved, rel_str


def extract_frozen_m3_weights(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_REL,
    latent_integrator: str = "exp_euler",
    lambda_max: Optional[float] = None,
    cfg: Optional[Any] = None,
) -> FrozenM3Weights:
    """Load frozen M3TANCell checkpoint into canonical 578-float32 packed buffer."""
    resolved_path, rel_path = _resolve_checkpoint_path(checkpoint_path)
    integrator, resolved_lmax = _validate_latent_guardrails(
        latent_integrator, lambda_max, cfg=cfg
    )

    ckpt = _load_pt_checkpoint_lightweight(resolved_path)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Invalid checkpoint structure in '{rel_path}'.")
    model_name = str(ckpt.get("model_name", "M3")).upper()
    if model_name != "M3":
        raise ValueError(f"Expected model_name='M3', got {model_name!r}.")

    sd = ckpt["state_dict"]

    def _to_f32_np(val: Any) -> np.ndarray:
        if isinstance(val, np.ndarray):
            return np.asarray(val, dtype=np.float32)
        return val.detach().to(dtype=val.dtype).cpu().numpy().astype(np.float32, copy=False)

    flat = np.zeros((N_M3_PARAMS,), dtype=np.float32)

    eps = _softplus_f32(_to_f32_np(sd["eps_raw"]))
    gamma = _softplus_f32(_to_f32_np(sd["gamma_raw"]))
    alpha_z = _softplus_f32(_to_f32_np(sd["alpha_z_raw"]))
    lam = np.float32(0.10) + _softplus_f32(_to_f32_np(sd["lambda_raw"]))
    if resolved_lmax is not None:
        lam = np.minimum(lam, np.float32(resolved_lmax))

    tensors: Dict[str, np.ndarray] = {
        "eps": eps.reshape(4),
        "gamma": gamma.reshape(2),
        "alpha_z": alpha_z.reshape(4),
        "lam": lam.reshape(4),
        "q_w0": _to_f32_np(sd["q_projs.0.weight"]).reshape(8),
        "q_b0": _to_f32_np(sd["q_projs.0.bias"]).reshape(1),
        "q_w1": _to_f32_np(sd["q_projs.1.weight"]).reshape(8),
        "q_b1": _to_f32_np(sd["q_projs.1.bias"]).reshape(1),
        "k_w0": _to_f32_np(sd["k_projs.0.weight"]).reshape(4),
        "k_b0": _to_f32_np(sd["k_projs.0.bias"]).reshape(1),
        "k_w1": _to_f32_np(sd["k_projs.1.weight"]).reshape(4),
        "k_b1": _to_f32_np(sd["k_projs.1.bias"]).reshape(1),
        "v_w0": _to_f32_np(sd["v_projs.0.weight"]).reshape(8),
        "v_b0": _to_f32_np(sd["v_projs.0.bias"]).reshape(2),
        "v_w1": _to_f32_np(sd["v_projs.1.weight"]).reshape(8),
        "v_b1": _to_f32_np(sd["v_projs.1.bias"]).reshape(2),
        "W_s": _to_f32_np(sd["W_s.weight"]).reshape(16),
        "state_w0": _to_f32_np(sd["state_mlp.0.weight"]).reshape(256),
        "state_b0": _to_f32_np(sd["state_mlp.0.bias"]).reshape(16),
        "state_w1": _to_f32_np(sd["state_mlp.2.weight"]).reshape(64),
        "state_b1": _to_f32_np(sd["state_mlp.2.bias"]).reshape(4),
        "ro_w0": _to_f32_np(sd["readout_mlp.0.weight"]).reshape(96),
        "ro_b0": _to_f32_np(sd["readout_mlp.0.bias"]).reshape(12),
        "ro_w1": _to_f32_np(sd["readout_mlp.2.weight"]).reshape(48),
        "ro_b1": _to_f32_np(sd["readout_mlp.2.bias"]).reshape(4),
    }

    for key, (start, end, _) in WEIGHT_LAYOUT.items():
        arr = np.asarray(tensors[key], dtype=np.float32).reshape(-1)
        if arr.size != (end - start):
            raise ValueError(f"Weight layout mismatch for {key}: {arr.size} != {end - start}")
        flat[start:end] = arr

    flat = np.ascontiguousarray(flat, dtype=np.float32)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Extracted M3 weights contain non-finite entries.")

    v_max_cap = float(getattr(cfg, "V_max_cap", DEFAULT_V_MAX_CAP)) if cfg is not None else DEFAULT_V_MAX_CAP
    r_prol_cap = float(getattr(cfg, "r_prol_cap", DEFAULT_R_PROL_CAP)) if cfg is not None else DEFAULT_R_PROL_CAP
    r_death_cap = float(getattr(cfg, "r_death_cap", DEFAULT_R_DEATH_CAP)) if cfg is not None else DEFAULT_R_DEATH_CAP
    chi_cap = float(getattr(cfg, "chi_cap", DEFAULT_CHI_CAP)) if cfg is not None else DEFAULT_CHI_CAP
    window_size = int(getattr(cfg, "W", DEFAULT_WINDOW_SIZE)) if cfg is not None else DEFAULT_WINDOW_SIZE

    return FrozenM3Weights(
        flat_weights=flat,
        n_params=N_M3_PARAMS,
        n_bytes=int(flat.nbytes),
        latent_integrator=integrator,
        lambda_max=resolved_lmax,
        V_max_cap=v_max_cap,
        r_prol_cap=r_prol_cap,
        r_death_cap=r_death_cap,
        chi_cap=chi_cap,
        window_size=window_size,
        checkpoint_rel_path=rel_path,
    )


@nb.njit(fastmath=False)
def _sigmoid_f32(x: nb.float32) -> nb.float32:
    if x >= nb.float32(0.0):
        z = nb.float32(math.exp(-float(x)))
        return nb.float32(1.0) / (nb.float32(1.0) + z)
    z = nb.float32(math.exp(float(x)))
    return z / (nb.float32(1.0) + z)


@nb.njit(fastmath=False)
def _m3_cell_scalar(
    u0: nb.float32,
    u1: nb.float32,
    u2: nb.float32,
    u3: nb.float32,
    z0: nb.float32,
    z1: nb.float32,
    z2: nb.float32,
    z3: nb.float32,
    h00: nb.float32,
    h01: nb.float32,
    h02: nb.float32,
    h03: nb.float32,
    h10: nb.float32,
    h11: nb.float32,
    h12: nb.float32,
    h13: nb.float32,
    h20: nb.float32,
    h21: nb.float32,
    h22: nb.float32,
    h23: nb.float32,
    h30: nb.float32,
    h31: nb.float32,
    h32: nb.float32,
    h33: nb.float32,
    w: np.ndarray,
    dt_f: nb.float32,
    use_exp_euler: bool,
    V_max_cap_f: nb.float32,
    r_prol_cap_f: nb.float32,
    r_death_cap_f: nb.float32,
    chi_cap_f: nb.float32,
):
    """Register-only single-cell M3TANCell forward transition (zero heap allocation).

    Takes shifted history frames H_next[0..3] (from H[1..4]) and H_next[4] = u[0..3].
    Returns (zn0..zn3, V_max, r_prol, r_death, chi).
    """
    f0 = nb.float32(0.0)
    f02 = nb.float32(0.2)

    # 1. Stage 1 Rectified Surprise Gate over H_next = [h0, h1, h2, h3, u]
    mu0 = (h00 + h10 + h20 + h30 + u0) * f02
    mu1 = (h01 + h11 + h21 + h31 + u1) * f02
    mu2 = (h02 + h12 + h22 + h32 + u2) * f02
    mu3 = (h03 + h13 + h23 + h33 + u3) * f02

    s0 = u0 - mu0 - w[0]
    s1 = u1 - mu1 - w[1]
    s2 = u2 - mu2 - w[2]
    s3 = u3 - mu3 - w[3]
    if s0 < f0:
        s0 = f0
    if s1 < f0:
        s1 = f0
    if s2 < f0:
        s2 = f0
    if s3 < f0:
        s3 = f0

    # 2. 2-Head P1-A 1D Metric Band-Pass Attention
    # Head 0
    q0 = (
        w[14] * z0 + w[15] * z1 + w[16] * z2 + w[17] * z3
        + w[18] * u0 + w[19] * u1 + w[20] * u2 + w[21] * u3
        + w[22]
    )
    g0_att = w[4]
    k00 = w[32] * h00 + w[33] * h01 + w[34] * h02 + w[35] * h03 + w[36]
    k01 = w[32] * h10 + w[33] * h11 + w[34] * h12 + w[35] * h13 + w[36]
    k02 = w[32] * h20 + w[33] * h21 + w[34] * h22 + w[35] * h23 + w[36]
    k03 = w[32] * h30 + w[33] * h31 + w[34] * h32 + w[35] * h33 + w[36]
    k04 = w[32] * u0 + w[33] * u1 + w[34] * u2 + w[35] * u3 + w[36]

    d00 = q0 - k00
    d01 = q0 - k01
    d02 = q0 - k02
    d03 = q0 - k03
    d04 = q0 - k04
    l00 = -g0_att * d00 * d00
    l01 = -g0_att * d01 * d01
    l02 = -g0_att * d02 * d02
    l03 = -g0_att * d03 * d03
    l04 = -g0_att * d04 * d04

    m0 = l00
    if l01 > m0:
        m0 = l01
    if l02 > m0:
        m0 = l02
    if l03 > m0:
        m0 = l03
    if l04 > m0:
        m0 = l04

    e00 = nb.float32(math.exp(float(l00 - m0)))
    e01 = nb.float32(math.exp(float(l01 - m0)))
    e02 = nb.float32(math.exp(float(l02 - m0)))
    e03 = nb.float32(math.exp(float(l03 - m0)))
    e04 = nb.float32(math.exp(float(l04 - m0)))
    inv_s0 = nb.float32(1.0) / (e00 + e01 + e02 + e03 + e04)
    a00 = e00 * inv_s0
    a01 = e01 * inv_s0
    a02 = e02 * inv_s0
    a03 = e03 * inv_s0
    a04 = e04 * inv_s0

    c0_0 = (
        a00 * (w[42] * h00 + w[43] * h01 + w[44] * h02 + w[45] * h03 + w[50])
        + a01 * (w[42] * h10 + w[43] * h11 + w[44] * h12 + w[45] * h13 + w[50])
        + a02 * (w[42] * h20 + w[43] * h21 + w[44] * h22 + w[45] * h23 + w[50])
        + a03 * (w[42] * h30 + w[43] * h31 + w[44] * h32 + w[45] * h33 + w[50])
        + a04 * (w[42] * u0 + w[43] * u1 + w[44] * u2 + w[45] * u3 + w[50])
    )
    c0_1 = (
        a00 * (w[46] * h00 + w[47] * h01 + w[48] * h02 + w[49] * h03 + w[51])
        + a01 * (w[46] * h10 + w[47] * h11 + w[48] * h12 + w[49] * h13 + w[51])
        + a02 * (w[46] * h20 + w[47] * h21 + w[48] * h22 + w[49] * h23 + w[51])
        + a03 * (w[46] * h30 + w[47] * h31 + w[48] * h32 + w[49] * h33 + w[51])
        + a04 * (w[46] * u0 + w[47] * u1 + w[48] * u2 + w[49] * u3 + w[51])
    )

    # Head 1
    q1 = (
        w[23] * z0 + w[24] * z1 + w[25] * z2 + w[26] * z3
        + w[27] * u0 + w[28] * u1 + w[29] * u2 + w[30] * u3
        + w[31]
    )
    g1_att = w[5]
    k10 = w[37] * h00 + w[38] * h01 + w[39] * h02 + w[40] * h03 + w[41]
    k11 = w[37] * h10 + w[38] * h11 + w[39] * h12 + w[40] * h13 + w[41]
    k12 = w[37] * h20 + w[38] * h21 + w[39] * h22 + w[40] * h23 + w[41]
    k13 = w[37] * h30 + w[38] * h31 + w[39] * h32 + w[40] * h33 + w[41]
    k14 = w[37] * u0 + w[38] * u1 + w[39] * u2 + w[40] * u3 + w[41]

    d10 = q1 - k10
    d11 = q1 - k11
    d12 = q1 - k12
    d13 = q1 - k13
    d14 = q1 - k14
    l10 = -g1_att * d10 * d10
    l11 = -g1_att * d11 * d11
    l12 = -g1_att * d12 * d12
    l13 = -g1_att * d13 * d13
    l14 = -g1_att * d14 * d14

    m1 = l10
    if l11 > m1:
        m1 = l11
    if l12 > m1:
        m1 = l12
    if l13 > m1:
        m1 = l13
    if l14 > m1:
        m1 = l14

    e10 = nb.float32(math.exp(float(l10 - m1)))
    e11 = nb.float32(math.exp(float(l11 - m1)))
    e12 = nb.float32(math.exp(float(l12 - m1)))
    e13 = nb.float32(math.exp(float(l13 - m1)))
    e14 = nb.float32(math.exp(float(l14 - m1)))
    inv_s1 = nb.float32(1.0) / (e10 + e11 + e12 + e13 + e14)
    a10 = e10 * inv_s1
    a11 = e11 * inv_s1
    a12 = e12 * inv_s1
    a13 = e13 * inv_s1
    a14 = e14 * inv_s1

    c1_0 = (
        a10 * (w[52] * h00 + w[53] * h01 + w[54] * h02 + w[55] * h03 + w[60])
        + a11 * (w[52] * h10 + w[53] * h11 + w[54] * h12 + w[55] * h13 + w[60])
        + a12 * (w[52] * h20 + w[53] * h21 + w[54] * h22 + w[55] * h23 + w[60])
        + a13 * (w[52] * h30 + w[53] * h31 + w[54] * h32 + w[55] * h33 + w[60])
        + a14 * (w[52] * u0 + w[53] * u1 + w[54] * u2 + w[55] * u3 + w[60])
    )
    c1_1 = (
        a10 * (w[56] * h00 + w[57] * h01 + w[58] * h02 + w[59] * h03 + w[61])
        + a11 * (w[56] * h10 + w[57] * h11 + w[58] * h12 + w[59] * h13 + w[61])
        + a12 * (w[56] * h20 + w[57] * h21 + w[58] * h22 + w[59] * h23 + w[61])
        + a13 * (w[56] * h30 + w[57] * h31 + w[58] * h32 + w[59] * h33 + w[61])
        + a14 * (w[56] * u0 + w[57] * u1 + w[58] * u2 + w[59] * u3 + w[61])
    )

    # 3. Bias-free Surprise-Modulated Context Injection
    g_0 = nb.float32(math.tanh(float(w[62] * s0 + w[63] * s1 + w[64] * s2 + w[65] * s3)))
    g_1 = nb.float32(math.tanh(float(w[66] * s0 + w[67] * s1 + w[68] * s2 + w[69] * s3)))
    g_2 = nb.float32(math.tanh(float(w[70] * s0 + w[71] * s1 + w[72] * s2 + w[73] * s3)))
    g_3 = nb.float32(math.tanh(float(w[74] * s0 + w[75] * s1 + w[76] * s2 + w[77] * s3)))

    as0 = g_0 * c0_0
    as1 = g_1 * c0_1
    as2 = g_2 * c1_0
    as3 = g_3 * c1_1

    # 4. Dissipative Latent State ODE Update: e = [u, C, A_surp, z] in R^16
    pe0 = w[414]
    pe1 = w[415]
    pe2 = w[416]
    pe3 = w[417]
    for r in range(16):
        b0 = 78 + r * 16
        acc = (
            w[b0 + 0] * u0 + w[b0 + 1] * u1 + w[b0 + 2] * u2 + w[b0 + 3] * u3
            + w[b0 + 4] * c0_0 + w[b0 + 5] * c0_1 + w[b0 + 6] * c1_0 + w[b0 + 7] * c1_1
            + w[b0 + 8] * as0 + w[b0 + 9] * as1 + w[b0 + 10] * as2 + w[b0 + 11] * as3
            + w[b0 + 12] * z0 + w[b0 + 13] * z1 + w[b0 + 14] * z2 + w[b0 + 15] * z3
            + w[334 + r]
        )
        sh_r = nb.float32(math.tanh(float(acc)))
        pe0 = nb.float32(pe0 + w[350 + r] * sh_r)
        pe1 = nb.float32(pe1 + w[366 + r] * sh_r)
        pe2 = nb.float32(pe2 + w[382 + r] * sh_r)
        pe3 = nb.float32(pe3 + w[398 + r] * sh_r)

    pe0 = nb.float32(math.tanh(float(pe0)))
    pe1 = nb.float32(math.tanh(float(pe1)))
    pe2 = nb.float32(math.tanh(float(pe2)))
    pe3 = nb.float32(math.tanh(float(pe3)))

    if use_exp_euler:
        f_one = nb.float32(1.0)
        f_half = nb.float32(0.5)
        f_sixth = nb.float32(1.0 / 6.0)
        f_thr = nb.float32(1e-6)
        f_min_lam = nb.float32(1e-12)

        lam0 = w[10]
        xl0 = lam0 * dt_f
        dec0 = nb.float32(math.exp(-float(xl0)))
        if xl0 > f_thr:
            ps0 = -nb.float32(math.expm1(-float(xl0))) / (lam0 if lam0 > f_min_lam else f_min_lam)
        else:
            ps0 = dt_f * (f_one - f_half * xl0 + xl0 * xl0 * f_sixth)
        zn0 = dec0 * z0 + ps0 * (w[6] * pe0)

        lam1 = w[11]
        xl1 = lam1 * dt_f
        dec1 = nb.float32(math.exp(-float(xl1)))
        if xl1 > f_thr:
            ps1 = -nb.float32(math.expm1(-float(xl1))) / (lam1 if lam1 > f_min_lam else f_min_lam)
        else:
            ps1 = dt_f * (f_one - f_half * xl1 + xl1 * xl1 * f_sixth)
        zn1 = dec1 * z1 + ps1 * (w[7] * pe1)

        lam2 = w[12]
        xl2 = lam2 * dt_f
        dec2 = nb.float32(math.exp(-float(xl2)))
        if xl2 > f_thr:
            ps2 = -nb.float32(math.expm1(-float(xl2))) / (lam2 if lam2 > f_min_lam else f_min_lam)
        else:
            ps2 = dt_f * (f_one - f_half * xl2 + xl2 * xl2 * f_sixth)
        zn2 = dec2 * z2 + ps2 * (w[8] * pe2)

        lam3 = w[13]
        xl3 = lam3 * dt_f
        dec3 = nb.float32(math.exp(-float(xl3)))
        if xl3 > f_thr:
            ps3 = -nb.float32(math.expm1(-float(xl3))) / (lam3 if lam3 > f_min_lam else f_min_lam)
        else:
            ps3 = dt_f * (f_one - f_half * xl3 + xl3 * xl3 * f_sixth)
        zn3 = dec3 * z3 + ps3 * (w[9] * pe3)
    else:
        zn0 = z0 + dt_f * (-w[10] * z0 + w[6] * pe0)
        zn1 = z1 + dt_f * (-w[11] * z1 + w[7] * pe1)
        zn2 = z2 + dt_f * (-w[12] * z2 + w[8] * pe2)
        zn3 = z3 + dt_f * (-w[13] * z3 + w[9] * pe3)

    # 5. Physics-Locked Phenotypic Readout Head: [z_next, u] in R^8
    lo0 = w[574]
    lo1 = w[575]
    lo2 = w[576]
    lo3 = w[577]
    for r in range(12):
        rb0 = 418 + r * 8
        racc = (
            w[rb0 + 0] * zn0 + w[rb0 + 1] * zn1 + w[rb0 + 2] * zn2 + w[rb0 + 3] * zn3
            + w[rb0 + 4] * u0 + w[rb0 + 5] * u1 + w[rb0 + 6] * u2 + w[rb0 + 7] * u3
            + w[514 + r]
        )
        rh_r = nb.float32(math.tanh(float(racc)))
        lo0 = nb.float32(lo0 + w[526 + r] * rh_r)
        lo1 = nb.float32(lo1 + w[538 + r] * rh_r)
        lo2 = nb.float32(lo2 + w[550 + r] * rh_r)
        lo3 = nb.float32(lo3 + w[562 + r] * rh_r)

    vmax_i = V_max_cap_f * _sigmoid_f32(lo0)
    rprol_i = r_prol_cap_f * _sigmoid_f32(lo1)
    rdeath_i = r_death_cap_f * _sigmoid_f32(lo2)
    chi_i = chi_cap_f * nb.float32(math.tanh(float(lo3)))

    return zn0, zn1, zn2, zn3, vmax_i, rprol_i, rdeath_i, chi_i


@nb.njit(parallel=True, fastmath=False, cache=True)
def step_m3_soa_numba(
    u: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    flat_weights: np.ndarray,
    dt: float,
    use_exp_euler: bool,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    z_out: np.ndarray,
    H_out: np.ndarray,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
    chi_out: np.ndarray,
) -> None:
    """Fused SoA M3TANCell micro-kernel on canonical (4, N) and (5, 4, N) float32 arrays.

    Safe for in-place aliasing (`z_out is z` and `H_out is H`).
    Zero heap allocations inside `prange(N)`.
    """
    n_cells = u.shape[1]
    dt_f = nb.float32(dt)
    v_cap = nb.float32(V_max_cap)
    rp_cap = nb.float32(r_prol_cap)
    rd_cap = nb.float32(r_death_cap)
    c_cap = nb.float32(chi_cap)

    for i in nb.prange(n_cells):
        u0 = u[0, i]
        u1 = u[1, i]
        u2 = u[2, i]
        u3 = u[3, i]

        z0 = z[0, i]
        z1 = z[1, i]
        z2 = z[2, i]
        z3 = z[3, i]

        # Load H[1..4, :, i] into registers before writing H_out (aliasing-safe)
        h00 = H[1, 0, i]
        h01 = H[1, 1, i]
        h02 = H[1, 2, i]
        h03 = H[1, 3, i]
        h10 = H[2, 0, i]
        h11 = H[2, 1, i]
        h12 = H[2, 2, i]
        h13 = H[2, 3, i]
        h20 = H[3, 0, i]
        h21 = H[3, 1, i]
        h22 = H[3, 2, i]
        h23 = H[3, 3, i]
        h30 = H[4, 0, i]
        h31 = H[4, 1, i]
        h32 = H[4, 2, i]
        h33 = H[4, 3, i]

        H_out[0, 0, i] = h00
        H_out[0, 1, i] = h01
        H_out[0, 2, i] = h02
        H_out[0, 3, i] = h03
        H_out[1, 0, i] = h10
        H_out[1, 1, i] = h11
        H_out[1, 2, i] = h12
        H_out[1, 3, i] = h13
        H_out[2, 0, i] = h20
        H_out[2, 1, i] = h21
        H_out[2, 2, i] = h22
        H_out[2, 3, i] = h23
        H_out[3, 0, i] = h30
        H_out[3, 1, i] = h31
        H_out[3, 2, i] = h32
        H_out[3, 3, i] = h33
        H_out[4, 0, i] = u0
        H_out[4, 1, i] = u1
        H_out[4, 2, i] = u2
        H_out[4, 3, i] = u3

        zn0, zn1, zn2, zn3, vmax_i, rprol_i, rdeath_i, chi_i = _m3_cell_scalar(
            u0, u1, u2, u3,
            z0, z1, z2, z3,
            h00, h01, h02, h03,
            h10, h11, h12, h13,
            h20, h21, h22, h23,
            h30, h31, h32, h33,
            flat_weights,
            dt_f,
            use_exp_euler,
            v_cap,
            rp_cap,
            rd_cap,
            c_cap,
        )

        z_out[0, i] = zn0
        z_out[1, i] = zn1
        z_out[2, i] = zn2
        z_out[3, i] = zn3
        V_max_out[i] = vmax_i
        r_prol_out[i] = rprol_i
        r_death_out[i] = rdeath_i
        chi_out[i] = chi_i


@nb.njit(inline="always", fastmath=False)
def _cic_gather_scalar(
    field: np.ndarray,
    px: float,
    py: float,
    L: float,
    inv_dx: float,
    g_max: int,
) -> nb.float32:
    gx = (px + L) * inv_dx
    gy = (py + L) * inv_dx
    max_coord = float(g_max + 1)
    if gx < 0.0:
        gx = 0.0
    elif gx > max_coord:
        gx = max_coord
    if gy < 0.0:
        gy = 0.0
    elif gy > max_coord:
        gy = max_coord

    i0 = int(math.floor(gx))
    if i0 < 0:
        i0 = 0
    elif i0 > g_max:
        i0 = g_max
    j0 = int(math.floor(gy))
    if j0 < 0:
        j0 = 0
    elif j0 > g_max:
        j0 = g_max

    fx = gx - float(i0)
    if fx < 0.0:
        fx = 0.0
    elif fx > 1.0:
        fx = 1.0
    fy = gy - float(j0)
    if fy < 0.0:
        fy = 0.0
    elif fy > 1.0:
        fy = 1.0

    omx = 1.0 - fx
    omy = 1.0 - fy
    val = (
        (omx * omy) * float(field[i0, j0])
        + (fx * omy) * float(field[i0 + 1, j0])
        + (omx * fy) * float(field[i0, j0 + 1])
        + (fx * fy) * float(field[i0 + 1, j0 + 1])
    )
    return nb.float32(val)


@nb.njit(parallel=True, fastmath=False, cache=True)
def step_m3_coupled_soa_numba(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x_grid: np.ndarray,
    grad_y_grid: np.ndarray,
    rho_loc_or_chi: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    flat_weights: np.ndarray,
    L: float,
    G: int,
    dt: float,
    use_exp_euler: bool,
    V_max_cap: float,
    r_prol_cap: float,
    r_death_cap: float,
    chi_cap: float,
    V_max_out: np.ndarray,
    r_prol_out: np.ndarray,
    r_death_out: np.ndarray,
) -> None:
    """Coupled Stage 2 micro-kernel: CIC-gathers sensory cues, updates (z, H) in-place,
    writes (V_max, r_prol, r_death) and overwrites `rho_loc_or_chi[i]` with `chi`.
    """
    n_cells = pos_x.shape[0]
    dx = 2.0 * L / float(G - 1)
    inv_dx = 1.0 / dx
    g_max = G - 2

    dt_f = nb.float32(dt)
    v_cap = nb.float32(V_max_cap)
    rp_cap = nb.float32(r_prol_cap)
    rd_cap = nb.float32(r_death_cap)
    c_cap = nb.float32(chi_cap)

    for i in nb.prange(n_cells):
        px = float(pos_x[i])
        py = float(pos_y[i])

        # Bilinear CIC coordinates shared across the 4 grids
        gx_c = (px + L) * inv_dx
        gy_c = (py + L) * inv_dx
        max_coord = float(G - 1)
        if gx_c < 0.0:
            gx_c = 0.0
        elif gx_c > max_coord:
            gx_c = max_coord
        if gy_c < 0.0:
            gy_c = 0.0
        elif gy_c > max_coord:
            gy_c = max_coord

        i0 = int(math.floor(gx_c))
        if i0 < 0:
            i0 = 0
        elif i0 > g_max:
            i0 = g_max
        j0 = int(math.floor(gy_c))
        if j0 < 0:
            j0 = 0
        elif j0 > g_max:
            j0 = g_max

        fx = gx_c - float(i0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        fy = gy_c - float(j0)
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = nb.float32(omx * omy)
        a10 = nb.float32(fx * omy)
        a01 = nb.float32(omx * fy)
        a11 = nb.float32(fx * fy)

        i1 = i0 + 1
        j1 = j0 + 1
        u0 = a00 * c_grid[i0, j0] + a10 * c_grid[i1, j0] + a01 * c_grid[i0, j1] + a11 * c_grid[i1, j1]
        u1 = a00 * p_grid[i0, j0] + a10 * p_grid[i1, j0] + a01 * p_grid[i0, j1] + a11 * p_grid[i1, j1]
        u2 = rho_loc_or_chi[i]
        grad_xi = a00 * grad_x_grid[i0, j0] + a10 * grad_x_grid[i1, j0] + a01 * grad_x_grid[i0, j1] + a11 * grad_x_grid[i1, j1]
        grad_yi = a00 * grad_y_grid[i0, j0] + a10 * grad_y_grid[i1, j0] + a01 * grad_y_grid[i0, j1] + a11 * grad_y_grid[i1, j1]
        u3 = nb.float32(math.sqrt(float(grad_xi) * float(grad_xi) + float(grad_yi) * float(grad_yi) + 1e-16))

        z0 = z[0, i]
        z1 = z[1, i]
        z2 = z[2, i]
        z3 = z[3, i]

        h00 = H[1, 0, i]
        h01 = H[1, 1, i]
        h02 = H[1, 2, i]
        h03 = H[1, 3, i]
        h10 = H[2, 0, i]
        h11 = H[2, 1, i]
        h12 = H[2, 2, i]
        h13 = H[2, 3, i]
        h20 = H[3, 0, i]
        h21 = H[3, 1, i]
        h22 = H[3, 2, i]
        h23 = H[3, 3, i]
        h30 = H[4, 0, i]
        h31 = H[4, 1, i]
        h32 = H[4, 2, i]
        h33 = H[4, 3, i]

        H[0, 0, i] = h00
        H[0, 1, i] = h01
        H[0, 2, i] = h02
        H[0, 3, i] = h03
        H[1, 0, i] = h10
        H[1, 1, i] = h11
        H[1, 2, i] = h12
        H[1, 3, i] = h13
        H[2, 0, i] = h20
        H[2, 1, i] = h21
        H[2, 2, i] = h22
        H[2, 3, i] = h23
        H[3, 0, i] = h30
        H[3, 1, i] = h31
        H[3, 2, i] = h32
        H[3, 3, i] = h33
        H[4, 0, i] = u0
        H[4, 1, i] = u1
        H[4, 2, i] = u2
        H[4, 3, i] = u3

        zn0, zn1, zn2, zn3, vmax_i, rprol_i, rdeath_i, chi_i = _m3_cell_scalar(
            u0, u1, u2, u3,
            z0, z1, z2, z3,
            h00, h01, h02, h03,
            h10, h11, h12, h13,
            h20, h21, h22, h23,
            h30, h31, h32, h33,
            flat_weights,
            dt_f,
            use_exp_euler,
            v_cap,
            rp_cap,
            rd_cap,
            c_cap,
        )

        z[0, i] = zn0
        z[1, i] = zn1
        z[2, i] = zn2
        z[3, i] = zn3
        V_max_out[i] = vmax_i
        r_prol_out[i] = rprol_i
        r_death_out[i] = rdeath_i
        rho_loc_or_chi[i] = chi_i


@nb.njit(fastmath=False, cache=True)
def build_cell_list_numba(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    L: float,
    n_bins_x: int,
    n_bins_y: int,
    cell_bin: np.ndarray,
    sorted_idx: np.ndarray,
    bin_offsets: np.ndarray,
    bin_counts: np.ndarray,
) -> None:
    """Two-pass O(N) counting-sort spatial hash reusing `bin_counts` as scatter cursor."""
    n_cells = pos_x.shape[0]
    n_bins = n_bins_x * n_bins_y
    inv_h = float(n_bins_x) / (2.0 * L)
    max_bx = n_bins_x - 1
    max_by = n_bins_y - 1

    for b in range(n_bins):
        bin_counts[b] = np.int32(0)

    for i in range(n_cells):
        bx = int(math.floor((float(pos_x[i]) + L) * inv_h))
        if bx < 0:
            bx = 0
        elif bx > max_bx:
            bx = max_bx
        by = int(math.floor((float(pos_y[i]) + L) * inv_h))
        if by < 0:
            by = 0
        elif by > max_by:
            by = max_by
        b = bx * n_bins_y + by
        cell_bin[i] = np.int32(b)
        bin_counts[b] += np.int32(1)

    acc = np.int32(0)
    for b in range(n_bins):
        bin_offsets[b] = acc
        acc += bin_counts[b]
        bin_counts[b] = np.int32(0)
    bin_offsets[n_bins] = acc

    for i in range(n_cells):
        b = int(cell_bin[i])
        pos = int(bin_offsets[b] + bin_counts[b])
        sorted_idx[pos] = np.int32(i)
        bin_counts[b] += np.int32(1)


@nb.njit(parallel=True, fastmath=False, cache=True)
def compute_crowding_and_forces_numba(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    cell_bin: np.ndarray,
    sorted_idx: np.ndarray,
    bin_offsets: np.ndarray,
    n_bins_x: int,
    n_bins_y: int,
    r_eq: float,
    r_cut: float,
    k_rep: float,
    k_adh: float,
    F_x: np.ndarray,
    F_y: np.ndarray,
    rho_loc_out: np.ndarray,
) -> None:
    """O(N) 3x3 neighbor-stencil soft mechanics & local crowding cue `rho_loc`."""
    n_cells = pos_x.shape[0]
    half_band = 0.5 * (r_cut - r_eq)
    adh_scale = k_adh / (half_band * half_band)
    inv_r_eq = 1.0 / r_eq
    inv_r_cut = 1.0 / r_cut
    r_cut2 = r_cut * r_cut

    for s_i in nb.prange(n_cells):
        i = int(sorted_idx[s_i])
        mi = float(w[i]) + float(d[i])
        if mi < 0.0:
            mi = 0.0
        elif mi > 1.0:
            mi = 1.0

        if mi < 1e-3:
            F_x[i] = nb.float32(0.0)
            F_y[i] = nb.float32(0.0)
            rho_loc_out[i] = nb.float32(0.0)
            continue

        xi = float(pos_x[i])
        yi = float(pos_y[i])
        b = int(cell_bin[i])
        bx = b // n_bins_y
        by = b - bx * n_bins_y

        bx_min = bx - 1 if bx > 0 else 0
        bx_max = bx + 1 if bx + 1 < n_bins_x else n_bins_x - 1
        by_min = by - 1 if by > 0 else 0
        by_max = by + 1 if by + 1 < n_bins_y else n_bins_y - 1

        fx_acc = 0.0
        fy_acc = 0.0
        rho_acc = 0.0

        for nbx in range(bx_min, bx_max + 1):
            row_off = nbx * n_bins_y
            for nby in range(by_min, by_max + 1):
                nb_id = row_off + nby
                start = int(bin_offsets[nb_id])
                end = int(bin_offsets[nb_id + 1])
                for s_j in range(start, end):
                    j = int(sorted_idx[s_j])
                    if j == i:
                        continue
                    dx = xi - float(pos_x[j])
                    if dx >= r_cut or dx <= -r_cut:
                        continue
                    dy = yi - float(pos_y[j])
                    if dy >= r_cut or dy <= -r_cut:
                        continue
                    r2 = dx * dx + dy * dy
                    if r2 >= r_cut2:
                        continue
                    mj = float(w[j]) + float(d[j])
                    if mj < 0.0:
                        mj = 0.0
                    elif mj > 1.0:
                        mj = 1.0
                    if mj < 1e-3:
                        continue
                    r = math.sqrt(r2 + 1e-16) + 1e-8
                    if r < r_cut:
                        if r < r_eq:
                            f_scalar = k_rep * (1.0 - r * inv_r_eq)
                        else:
                            f_scalar = -adh_scale * (r - r_eq) * (r_cut - r)
                        scale = (mi * mj * f_scalar) / r
                        fx_acc += scale * dx
                        fy_acc += scale * dy
                        tc = 1.0 - r * inv_r_cut
                        rho_acc += mj * (tc * tc)

        F_x[i] = nb.float32(fx_acc)
        F_y[i] = nb.float32(fy_acc)
        rho_loc_out[i] = nb.float32(rho_acc / 6.0)


@nb.njit(parallel=True, fastmath=False, cache=True)
def compute_grad_c_numba(
    c_grid: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    L: float,
    G: int,
) -> None:
    """Compute [G, G] finite-difference gradient of `c_grid` into `grad_x`, `grad_y`."""
    dx = 2.0 * L / float(G - 1)
    inv_dx = nb.float32(1.0 / dx)
    inv_2dx = nb.float32(0.5 / dx)
    last = G - 1

    for i in nb.prange(G):
        for j in range(G):
            if i == 0:
                gx = (c_grid[1, j] - c_grid[0, j]) * inv_dx
            elif i == last:
                gx = (c_grid[last, j] - c_grid[last - 1, j]) * inv_dx
            else:
                gx = (c_grid[i + 1, j] - c_grid[i - 1, j]) * inv_2dx

            if j == 0:
                gy = (c_grid[i, 1] - c_grid[i, 0]) * inv_dx
            elif j == last:
                gy = (c_grid[i, last] - c_grid[i, last - 1]) * inv_dx
            else:
                gy = (c_grid[i, j + 1] - c_grid[i, j - 1]) * inv_2dx

            grad_x[i, j] = gx
            grad_y[i, j] = gy


@nb.njit(fastmath=False, cache=True)
def cic_splat_numba(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    w: np.ndarray,
    d: np.ndarray,
    V_max: np.ndarray,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    sorted_idx: np.ndarray,
    L: float,
    G: int,
    K_m: float,
    V_pmax: float,
    K_mp: float,
    rho_m_out: np.ndarray,
    kappa_c_out: np.ndarray,
    kappa_p_out: np.ndarray,
) -> None:
    """Zero-allocation Stage 3a CIC splat of occupancy and uptake sinks."""
    for i in range(G):
        for j in range(G):
            rho_m_out[i, j] = nb.float32(0.0)
            kappa_c_out[i, j] = nb.float32(0.0)
            kappa_p_out[i, j] = nb.float32(0.0)

    n_cells = pos_x.shape[0]
    dx = 2.0 * L / float(G - 1)
    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    g_max = G - 2
    max_coord = float(G - 1)

    for s_i in range(n_cells):
        i = int(sorted_idx[s_i])
        wi = float(w[i])
        di = float(d[i])
        mi = wi + di
        if mi < 0.0:
            mi = 0.0
        elif mi > 1.0:
            mi = 1.0
        if mi < 1e-3 and wi <= 0.0:
            continue

        px = float(pos_x[i])
        py = float(pos_y[i])
        gx = (px + L) * inv_dx
        gy = (py + L) * inv_dx
        if gx < 0.0:
            gx = 0.0
        elif gx > max_coord:
            gx = max_coord
        if gy < 0.0:
            gy = 0.0
        elif gy > max_coord:
            gy = max_coord

        i0 = int(math.floor(gx))
        if i0 < 0:
            i0 = 0
        elif i0 > g_max:
            i0 = g_max
        j0 = int(math.floor(gy))
        if j0 < 0:
            j0 = 0
        elif j0 > g_max:
            j0 = g_max

        fx = gx - float(i0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        fy = gy - float(j0)
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = nb.float32(omx * omy)
        a10 = nb.float32(fx * omy)
        a01 = nb.float32(omx * fy)
        a11 = nb.float32(fx * fy)

        i1 = i0 + 1
        j1 = j0 + 1

        c_i = float(
            a00 * c_grid[i0, j0]
            + a10 * c_grid[i1, j0]
            + a01 * c_grid[i0, j1]
            + a11 * c_grid[i1, j1]
        )
        if c_i < 0.0:
            c_i = 0.0
        p_i = float(
            a00 * p_grid[i0, j0]
            + a10 * p_grid[i1, j0]
            + a01 * p_grid[i0, j1]
            + a11 * p_grid[i1, j1]
        )
        if p_i < 0.0:
            p_i = 0.0

        vm_i = float(V_max[i])
        if vm_i < 0.0:
            vm_i = 0.0

        s_m = nb.float32(mi * inv_dx2)
        s_kc = nb.float32(wi * (vm_i / (K_m + c_i)) * inv_dx2)
        s_kp = nb.float32(wi * (V_pmax / (K_mp + p_i)) * inv_dx2)

        rho_m_out[i0, j0] += a00 * s_m
        rho_m_out[i1, j0] += a10 * s_m
        rho_m_out[i0, j1] += a01 * s_m
        rho_m_out[i1, j1] += a11 * s_m

        kappa_c_out[i0, j0] += a00 * s_kc
        kappa_c_out[i1, j0] += a10 * s_kc
        kappa_c_out[i0, j1] += a01 * s_kc
        kappa_c_out[i1, j1] += a11 * s_kc

        kappa_p_out[i0, j0] += a00 * s_kp
        kappa_p_out[i1, j0] += a10 * s_kp
        kappa_p_out[i0, j1] += a01 * s_kp
        kappa_p_out[i1, j1] += a11 * s_kp


@nb.njit(parallel=True, fastmath=False, cache=True)
def update_positions_numba(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    F_x: np.ndarray,
    F_y: np.ndarray,
    w: np.ndarray,
    chi: np.ndarray,
    grad_x_grid: np.ndarray,
    grad_y_grid: np.ndarray,
    dt: float,
    mu_mech: float,
    eps_g: float,
    L: float,
    r_eq: float,
    G: int,
) -> None:
    """Stage 4: In-place overdamped mechanical + chemotactic position update."""
    n_cells = pos_x.shape[0]
    dx = 2.0 * L / float(G - 1)
    inv_dx = 1.0 / dx
    g_max = G - 2
    max_coord = float(G - 1)
    bound = L - r_eq
    eps_g2 = eps_g * eps_g

    for i in nb.prange(n_cells):
        px = float(pos_x[i])
        py = float(pos_y[i])

        gx_c = (px + L) * inv_dx
        gy_c = (py + L) * inv_dx
        if gx_c < 0.0:
            gx_c = 0.0
        elif gx_c > max_coord:
            gx_c = max_coord
        if gy_c < 0.0:
            gy_c = 0.0
        elif gy_c > max_coord:
            gy_c = max_coord

        i0 = int(math.floor(gx_c))
        if i0 < 0:
            i0 = 0
        elif i0 > g_max:
            i0 = g_max
        j0 = int(math.floor(gy_c))
        if j0 < 0:
            j0 = 0
        elif j0 > g_max:
            j0 = g_max

        fx = gx_c - float(i0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        fy = gy_c - float(j0)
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

        gx_i = (
            a00 * float(grad_x_grid[i0, j0])
            + a10 * float(grad_x_grid[i1, j0])
            + a01 * float(grad_x_grid[i0, j1])
            + a11 * float(grad_x_grid[i1, j1])
        )
        gy_i = (
            a00 * float(grad_y_grid[i0, j0])
            + a10 * float(grad_y_grid[i1, j0])
            + a01 * float(grad_y_grid[i0, j1])
            + a11 * float(grad_y_grid[i1, j1])
        )

        inv_gn = 1.0 / math.sqrt(gx_i * gx_i + gy_i * gy_i + eps_g2)
        chemo_coeff = float(w[i]) * float(chi[i]) * inv_gn
        vx = mu_mech * float(F_x[i]) + chemo_coeff * gx_i
        vy = mu_mech * float(F_y[i]) + chemo_coeff * gy_i

        nx = px + dt * vx
        ny = py + dt * vy
        if nx < -bound:
            nx = -bound
        elif nx > bound:
            nx = bound
        if ny < -bound:
            ny = -bound
        elif ny > bound:
            ny = bound

        pos_x[i] = nb.float32(nx)
        pos_y[i] = nb.float32(ny)


@nb.njit(parallel=True, fastmath=False, cache=True)
def step_pde_patankar_imex_numba(
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    rhs_buf: np.ndarray,
    rho_m_or_gamma_buf: np.ndarray,
    kappa_c_grid: np.ndarray,
    kappa_p_grid: np.ndarray,
    L: float,
    G: int,
    dt: float,
    M_pde: int,
    K_rb: int,
    D_c: float,
    D_p: float,
    lambda_p: float,
    gamma_0: float,
    rho_seal: float,
    c_ext: float,
    p_ext: float,
) -> None:
    """Stage 3b: Positivity-preserving Patankar-IMEX Red-Black Gauss-Seidel PDE solver.

    Converts `rho_m_or_gamma_buf` in-place to `gamma_bath = gamma_0 * exp(-rho_m / rho_seal)`
    and reuses `rhs_buf` sequentially for `c_grid` and `p_grid`.
    """
    c_ext_val = c_ext if c_ext >= 0.0 else 0.0
    p_ext_val = p_ext if p_ext >= 0.0 else 0.0
    c_ext_f = nb.float32(c_ext_val)
    p_ext_f = nb.float32(p_ext_val)

    dt_sub = dt / float(M_pde)
    dx = 2.0 * L / float(G - 1)
    inv_dx2 = 1.0 / (dx * dx)
    alpha_c = nb.float32(D_c * dt_sub * inv_dx2)
    alpha_p = nb.float32(D_p * dt_sub * inv_dx2)
    dt_sub_f = nb.float32(dt_sub)
    gamma0_f = nb.float32(gamma_0)
    inv_rho_seal = nb.float32(1.0 / rho_seal)
    lam_p_f = nb.float32(lambda_p)
    f_one = nb.float32(1.0)
    f_four = nb.float32(4.0)

    # Convert rho_m -> gamma_bath in-place
    for i in nb.prange(G):
        for j in range(G):
            rho_val = rho_m_or_gamma_buf[i, j]
            rho_m_or_gamma_buf[i, j] = gamma0_f * nb.float32(math.exp(-float(rho_val * inv_rho_seal)))

    # Enforce non-negative Dirichlet boundaries
    last = G - 1
    for i in range(G):
        c_grid[i, 0] = c_ext_f
        c_grid[i, last] = c_ext_f
        p_grid[i, 0] = p_ext_f
        p_grid[i, last] = p_ext_f
    for j in range(G):
        c_grid[0, j] = c_ext_f
        c_grid[last, j] = c_ext_f
        p_grid[0, j] = p_ext_f
        p_grid[last, j] = p_ext_f

    # Nutrient c_grid substeps
    for _sub in range(M_pde):
        for i in nb.prange(1, last):
            for j in range(1, last):
                rhs_buf[i, j] = c_grid[i, j] + dt_sub_f * rho_m_or_gamma_buf[i, j] * c_ext_f

        for _rb in range(K_rb):
            # Red sweep: (i + j) % 2 == 0
            for i in nb.prange(1, last):
                j_start = 1 if (i & 1) == 1 else 2
                for j in range(j_start, last, 2):
                    nbr = (
                        c_grid[i - 1, j]
                        + c_grid[i + 1, j]
                        + c_grid[i, j - 1]
                        + c_grid[i, j + 1]
                    )
                    denom = (
                        f_one
                        + dt_sub_f * (rho_m_or_gamma_buf[i, j] + kappa_c_grid[i, j])
                        + f_four * alpha_c
                    )
                    val = (rhs_buf[i, j] + alpha_c * nbr) / denom
                    c_grid[i, j] = val if val > nb.float32(0.0) else nb.float32(0.0)

            # Black sweep: (i + j) % 2 == 1
            for i in nb.prange(1, last):
                j_start = 2 if (i & 1) == 1 else 1
                for j in range(j_start, last, 2):
                    nbr = (
                        c_grid[i - 1, j]
                        + c_grid[i + 1, j]
                        + c_grid[i, j - 1]
                        + c_grid[i, j + 1]
                    )
                    denom = (
                        f_one
                        + dt_sub_f * (rho_m_or_gamma_buf[i, j] + kappa_c_grid[i, j])
                        + f_four * alpha_c
                    )
                    val = (rhs_buf[i, j] + alpha_c * nbr) / denom
                    c_grid[i, j] = val if val > nb.float32(0.0) else nb.float32(0.0)

    # Check exact zero fast-path for drug p_grid
    p_has_nonzero = p_ext_val > 0.0
    if not p_has_nonzero:
        for i in range(1, last):
            for j in range(1, last):
                if p_grid[i, j] != nb.float32(0.0):
                    p_has_nonzero = True
                    break
            if p_has_nonzero:
                break

    if p_has_nonzero:
        for _sub in range(M_pde):
            for i in nb.prange(1, last):
                for j in range(1, last):
                    rhs_buf[i, j] = p_grid[i, j] + dt_sub_f * rho_m_or_gamma_buf[i, j] * p_ext_f

            for _rb in range(K_rb):
                for i in nb.prange(1, last):
                    j_start = 1 if (i & 1) == 1 else 2
                    for j in range(j_start, last, 2):
                        nbr = (
                            p_grid[i - 1, j]
                            + p_grid[i + 1, j]
                            + p_grid[i, j - 1]
                            + p_grid[i, j + 1]
                        )
                        denom = (
                            f_one
                            + dt_sub_f * (rho_m_or_gamma_buf[i, j] + kappa_p_grid[i, j] + lam_p_f)
                            + f_four * alpha_p
                        )
                        val = (rhs_buf[i, j] + alpha_p * nbr) / denom
                        p_grid[i, j] = val if val > nb.float32(0.0) else nb.float32(0.0)

                for i in nb.prange(1, last):
                    j_start = 2 if (i & 1) == 1 else 1
                    for j in range(j_start, last, 2):
                        nbr = (
                            p_grid[i - 1, j]
                            + p_grid[i + 1, j]
                            + p_grid[i, j - 1]
                            + p_grid[i, j + 1]
                        )
                        denom = (
                            f_one
                            + dt_sub_f * (rho_m_or_gamma_buf[i, j] + kappa_p_grid[i, j] + lam_p_f)
                            + f_four * alpha_p
                        )
                        val = (rhs_buf[i, j] + alpha_p * nbr) / denom
                        p_grid[i, j] = val if val > nb.float32(0.0) else nb.float32(0.0)


@nb.njit(parallel=True, fastmath=False, cache=True)
def update_biomass_debris_numba(
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    dt: float,
    eta_deb: float,
    lambda_clr: float,
) -> None:
    """Stage 5: In-place viable biomass `w` and necrotic debris `d` update."""
    n_cells = w.shape[0]
    for i in nb.prange(n_cells):
        wi = float(w[i])
        di = float(d[i])
        rp = float(r_prol[i])
        rd = float(r_death[i])

        wn = wi + dt * (rp - rd) * wi
        if wn < 0.0:
            wn = 0.0
        elif wn > 1.0:
            wn = 1.0

        dn = di + dt * (eta_deb * rd * wi - lambda_clr * di)
        if dn < 0.0:
            dn = 0.0
        elif dn > 1.0:
            dn = 1.0

        w[i] = nb.float32(wn)
        d[i] = nb.float32(dn)


@nb.njit(parallel=True, fastmath=False, cache=True)
def _init_history_from_grids_numba(
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    c_grid: np.ndarray,
    p_grid: np.ndarray,
    grad_x_grid: np.ndarray,
    grad_y_grid: np.ndarray,
    rho_loc: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    V_max: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
    L: float,
    G: int,
) -> None:
    """Populate initial H(0) = repeat(u(0), 5) and zero latent/rate buffers without heap alloc."""
    n_cells = pos_x.shape[0]
    dx = 2.0 * L / float(G - 1)
    inv_dx = 1.0 / dx
    g_max = G - 2
    max_coord = float(G - 1)

    for i in nb.prange(n_cells):
        px = float(pos_x[i])
        py = float(pos_y[i])
        gx_c = (px + L) * inv_dx
        gy_c = (py + L) * inv_dx
        if gx_c < 0.0:
            gx_c = 0.0
        elif gx_c > max_coord:
            gx_c = max_coord
        if gy_c < 0.0:
            gy_c = 0.0
        elif gy_c > max_coord:
            gy_c = max_coord

        i0 = int(math.floor(gx_c))
        if i0 < 0:
            i0 = 0
        elif i0 > g_max:
            i0 = g_max
        j0 = int(math.floor(gy_c))
        if j0 < 0:
            j0 = 0
        elif j0 > g_max:
            j0 = g_max

        fx = gx_c - float(i0)
        if fx < 0.0:
            fx = 0.0
        elif fx > 1.0:
            fx = 1.0
        fy = gy_c - float(j0)
        if fy < 0.0:
            fy = 0.0
        elif fy > 1.0:
            fy = 1.0

        omx = 1.0 - fx
        omy = 1.0 - fy
        a00 = nb.float32(omx * omy)
        a10 = nb.float32(fx * omy)
        a01 = nb.float32(omx * fy)
        a11 = nb.float32(fx * fy)
        i1 = i0 + 1
        j1 = j0 + 1

        u0 = a00 * c_grid[i0, j0] + a10 * c_grid[i1, j0] + a01 * c_grid[i0, j1] + a11 * c_grid[i1, j1]
        u1 = a00 * p_grid[i0, j0] + a10 * p_grid[i1, j0] + a01 * p_grid[i0, j1] + a11 * p_grid[i1, j1]
        u2 = rho_loc[i]
        gxi = a00 * grad_x_grid[i0, j0] + a10 * grad_x_grid[i1, j0] + a01 * grad_x_grid[i0, j1] + a11 * grad_x_grid[i1, j1]
        gyi = a00 * grad_y_grid[i0, j0] + a10 * grad_y_grid[i1, j0] + a01 * grad_y_grid[i0, j1] + a11 * grad_y_grid[i1, j1]
        u3 = nb.float32(math.sqrt(float(gxi) * float(gxi) + float(gyi) * float(gyi) + 1e-16))

        for k in range(4):
            z[k, i] = nb.float32(0.0)
        for tau in range(5):
            H[tau, 0, i] = u0
            H[tau, 1, i] = u1
            H[tau, 2, i] = u2
            H[tau, 3, i] = u3

        V_max[i] = nb.float32(0.0)
        r_prol[i] = nb.float32(0.0)
        r_death[i] = nb.float32(0.0)


@nb.njit(fastmath=False, cache=True)
def _scan_1d_stats_numba(arr: np.ndarray) -> Tuple[int, int, int, float, float]:
    """Zero-allocation scan returning (total, nonfinite, neg_count, min_fin, max_fin)."""
    n = arr.shape[0]
    nonfin = 0
    neg = 0
    min_v = math.inf
    max_v = -math.inf
    for i in range(n):
        v = float(arr[i])
        if not math.isfinite(v):
            nonfin += 1
        else:
            if v < 0.0:
                neg += 1
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
    return n, nonfin, neg, min_v, max_v


@nb.njit(fastmath=False, cache=True)
def _scan_2d_stats_numba(arr: np.ndarray) -> Tuple[int, int, int, float, float]:
    """Zero-allocation 2D scan returning (total, nonfinite, neg_count, min_fin, max_fin)."""
    rows = arr.shape[0]
    cols = arr.shape[1]
    nonfin = 0
    neg = 0
    min_v = math.inf
    max_v = -math.inf
    for i in range(rows):
        for j in range(cols):
            v = float(arr[i, j])
            if not math.isfinite(v):
                nonfin += 1
            else:
                if v < 0.0:
                    neg += 1
                if v < min_v:
                    min_v = v
                if v > max_v:
                    max_v = v
    return rows * cols, nonfin, neg, min_v, max_v


class MillionCellTissueEngine:
    """Memory-bounded float32 SoA multicellular engine scaling to N = 1,000,000 cells."""

    def __init__(
        self,
        n_cells: int = 1_000_000,
        weights: Optional[FrozenM3Weights] = None,
        checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_REL,
        latent_integrator: str = "exp_euler",
        lambda_max: Optional[float] = None,
        cfg: Optional[Any] = None,
        L: Optional[float] = None,
        G: Optional[int] = None,
        n_threads: Optional[int] = None,
    ) -> None:
        if n_cells <= 0:
            raise ValueError(f"n_cells must be positive, got {n_cells}")

        self.N = int(n_cells)
        self.cfg = cfg if cfg is not None else _DefaultSimConfig()
        self.weights = (
            weights
            if weights is not None
            else extract_frozen_m3_weights(
                checkpoint_path=checkpoint_path,
                latent_integrator=latent_integrator,
                lambda_max=lambda_max,
                cfg=self.cfg,
            )
        )
        self.use_exp_euler = self.weights.latent_integrator == "exp_euler"

        cpu_cnt = os.cpu_count() or 2
        if n_threads is None:
            resolved_threads = min(4, cpu_cnt)
        else:
            resolved_threads = max(1, min(int(n_threads), cpu_cnt))
        self.n_threads = resolved_threads
        nb.set_num_threads(self.n_threads)

        self.L = float(L) if L is not None else math.sqrt(self.N / 1000.0)
        self.G = (
            int(G)
            if G is not None
            else max(32, min(176, int(round(0.176 * math.sqrt(self.N)))))
        )
        if self.G < 3:
            raise ValueError(f"PDE grid G must be >= 3, got {self.G}")

        self.n_bins_x = min(512, max(16, int(math.floor(2.0 * self.L / self.cfg.r_cut))))
        self.n_bins_y = self.n_bins_x
        self.n_bins = self.n_bins_x * self.n_bins_y

        # Pre-allocate all float32 / int32 SoA buffers once (exact §3.1B budget)
        self.pos_x = np.zeros((self.N,), dtype=np.float32)
        self.pos_y = np.zeros((self.N,), dtype=np.float32)
        self.F_x = np.zeros((self.N,), dtype=np.float32)
        self.F_y = np.zeros((self.N,), dtype=np.float32)
        self.z = np.zeros((4, self.N), dtype=np.float32)
        self.H = np.zeros((5, 4, self.N), dtype=np.float32)
        self.w = np.zeros((self.N,), dtype=np.float32)
        self.d = np.zeros((self.N,), dtype=np.float32)
        self.V_max = np.zeros((self.N,), dtype=np.float32)
        self.r_prol = np.zeros((self.N,), dtype=np.float32)
        self.r_death = np.zeros((self.N,), dtype=np.float32)
        self.rho_loc_or_chi = np.zeros((self.N,), dtype=np.float32)

        self.cell_bin = np.zeros((self.N,), dtype=np.int32)
        self.sorted_idx = np.zeros((self.N,), dtype=np.int32)
        self.bin_offsets = np.zeros((self.n_bins + 1,), dtype=np.int32)
        self.bin_counts = np.zeros((self.n_bins,), dtype=np.int32)

        self.c_grid = np.zeros((self.G, self.G), dtype=np.float32)
        self.p_grid = np.zeros((self.G, self.G), dtype=np.float32)
        self.grid_buf0 = np.zeros((self.G, self.G), dtype=np.float32)
        self.grid_buf1 = np.zeros((self.G, self.G), dtype=np.float32)
        self.grid_buf2 = np.zeros((self.G, self.G), dtype=np.float32)
        self.grid_buf3 = np.zeros((self.G, self.G), dtype=np.float32)
        self.grid_buf4 = np.zeros((self.G, self.G), dtype=np.float32)

        self.flat_weights = np.ascontiguousarray(self.weights.flat_weights, dtype=np.float32)

        self.t = 0.0
        self.step_count = 0
        self.init_c_ext = float(self.cfg.c_ext_norm)
        self.init_p_ext = 0.0
        self.last_c_ext = float(self.cfg.c_ext_norm)
        self.last_p_ext = 0.0
        self._warmed_up = False

    def get_array_memory_bytes(self) -> int:
        """Return exact total bytes of all engine-owned NumPy SoA and PDE buffers."""
        arrays = (
            self.pos_x,
            self.pos_y,
            self.F_x,
            self.F_y,
            self.z,
            self.H,
            self.w,
            self.d,
            self.V_max,
            self.r_prol,
            self.r_death,
            self.rho_loc_or_chi,
            self.cell_bin,
            self.sorted_idx,
            self.bin_offsets,
            self.bin_counts,
            self.c_grid,
            self.p_grid,
            self.grid_buf0,
            self.grid_buf1,
            self.grid_buf2,
            self.grid_buf3,
            self.grid_buf4,
            self.flat_weights,
        )
        return int(sum(arr.nbytes for arr in arrays))

    def get_array_memory_mb(self) -> float:
        """Return engine array footprint in binary MiB (`total_bytes / 1024**2`)."""
        return float(self.get_array_memory_bytes() / (1024.0 ** 2))

    def get_array_memory_decimal_mb(self) -> float:
        """Return engine array footprint in decimal MB (`total_bytes / 1e6`)."""
        return float(self.get_array_memory_bytes() / 1_000_000.0)

    def init_spheroid(
        self,
        radius: Optional[float] = None,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        seed: int = 0,
        w_init: float = 0.65,
    ) -> None:
        """Initialize Vogel-spiral 2D tissue disk in-place with minimal transient memory."""
        cfg = self.cfg
        rad = float(radius) if radius is not None else 0.57 * self.L
        c0 = float(c_ext)
        p0 = float(p_ext)

        self.c_grid.fill(np.float32(c0))
        self.p_grid.fill(np.float32(p0))
        self.w.fill(np.float32(w_init))
        self.d.fill(np.float32(0.0))

        rng = np.random.default_rng(seed)
        theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
        bound = self.L - cfg.r_eq
        chunk_size = 65536
        inv_n = 1.0 / float(self.N)

        if self.N == 1:
            self.pos_x[0] = np.float32(0.0)
            self.pos_y[0] = np.float32(0.0)
        else:
            for start in range(0, self.N, chunk_size):
                end = min(self.N, start + chunk_size)
                m_chunk = end - start
                idx = np.arange(start, end, dtype=np.float64)
                r_k = rad * np.sqrt((idx + 0.5) * inv_n)
                theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
                px = r_k * np.cos(theta_k)
                py = r_k * np.sin(theta_k)
                if rad > 0.0:
                    px += rng.normal(0.0, 0.015 * cfg.r_eq, size=(m_chunk,))
                    py += rng.normal(0.0, 0.015 * cfg.r_eq, size=(m_chunk,))
                np.clip(px, -bound, bound, out=px)
                np.clip(py, -bound, bound, out=py)
                self.pos_x[start:end] = px.astype(np.float32)
                self.pos_y[start:end] = py.astype(np.float32)

        build_cell_list_numba(
            self.pos_x,
            self.pos_y,
            self.L,
            self.n_bins_x,
            self.n_bins_y,
            self.cell_bin,
            self.sorted_idx,
            self.bin_offsets,
            self.bin_counts,
        )
        compute_crowding_and_forces_numba(
            self.pos_x,
            self.pos_y,
            self.w,
            self.d,
            self.cell_bin,
            self.sorted_idx,
            self.bin_offsets,
            self.n_bins_x,
            self.n_bins_y,
            cfg.r_eq,
            cfg.r_cut,
            cfg.k_rep,
            cfg.k_adh,
            self.F_x,
            self.F_y,
            self.rho_loc_or_chi,
        )
        compute_grad_c_numba(self.c_grid, self.grid_buf0, self.grid_buf1, self.L, self.G)
        _init_history_from_grids_numba(
            self.pos_x,
            self.pos_y,
            self.c_grid,
            self.p_grid,
            self.grid_buf0,
            self.grid_buf1,
            self.rho_loc_or_chi,
            self.z,
            self.H,
            self.V_max,
            self.r_prol,
            self.r_death,
            self.L,
            self.G,
        )

        self.t = 0.0
        self.step_count = 0
        self.init_c_ext = c0
        self.init_p_ext = p0
        self.last_c_ext = c0
        self.last_p_ext = p0

    def warmup(self) -> None:
        """JIT-compile all Numba kernels on tiny temporary buffers without mutating state."""
        if self._warmed_up:
            return
        n_w = 32
        g_w = 16
        nbx_w = 16
        nby_w = 16
        nb_tot = nbx_w * nby_w
        L_w = 1.0
        cfg = self.cfg

        u_w = np.zeros((4, n_w), dtype=np.float32)
        z_w = np.zeros((4, n_w), dtype=np.float32)
        H_w = np.zeros((5, 4, n_w), dtype=np.float32)
        vm_w = np.zeros((n_w,), dtype=np.float32)
        rp_w = np.zeros((n_w,), dtype=np.float32)
        rd_w = np.zeros((n_w,), dtype=np.float32)
        chi_w = np.zeros((n_w,), dtype=np.float32)

        step_m3_soa_numba(
            u_w, z_w, H_w, self.flat_weights, cfg.dt, self.use_exp_euler,
            self.weights.V_max_cap, self.weights.r_prol_cap, self.weights.r_death_cap,
            self.weights.chi_cap, z_w, H_w, vm_w, rp_w, rd_w, chi_w,
        )

        px_w = np.linspace(-0.5, 0.5, n_w, dtype=np.float32)
        py_w = np.linspace(-0.5, 0.5, n_w, dtype=np.float32)
        fx_w = np.zeros((n_w,), dtype=np.float32)
        fy_w = np.zeros((n_w,), dtype=np.float32)
        w_w = np.full((n_w,), 0.65, dtype=np.float32)
        d_w = np.zeros((n_w,), dtype=np.float32)
        cb_w = np.zeros((n_w,), dtype=np.int32)
        si_w = np.zeros((n_w,), dtype=np.int32)
        bo_w = np.zeros((nb_tot + 1,), dtype=np.int32)
        bc_w = np.zeros((nb_tot,), dtype=np.int32)

        c_w = np.ones((g_w, g_w), dtype=np.float32)
        p_w = np.zeros((g_w, g_w), dtype=np.float32)
        b0_w = np.zeros((g_w, g_w), dtype=np.float32)
        b1_w = np.zeros((g_w, g_w), dtype=np.float32)
        b2_w = np.zeros((g_w, g_w), dtype=np.float32)
        b3_w = np.zeros((g_w, g_w), dtype=np.float32)
        b4_w = np.zeros((g_w, g_w), dtype=np.float32)

        build_cell_list_numba(px_w, py_w, L_w, nbx_w, nby_w, cb_w, si_w, bo_w, bc_w)
        compute_crowding_and_forces_numba(
            px_w, py_w, w_w, d_w, cb_w, si_w, bo_w, nbx_w, nby_w,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, fx_w, fy_w, chi_w,
        )
        compute_grad_c_numba(c_w, b0_w, b1_w, L_w, g_w)
        _init_history_from_grids_numba(
            px_w, py_w, c_w, p_w, b0_w, b1_w, chi_w, z_w, H_w, vm_w, rp_w, rd_w, L_w, g_w
        )
        step_m3_coupled_soa_numba(
            px_w, py_w, c_w, p_w, b0_w, b1_w, chi_w, z_w, H_w, self.flat_weights,
            L_w, g_w, cfg.dt, self.use_exp_euler, self.weights.V_max_cap,
            self.weights.r_prol_cap, self.weights.r_death_cap, self.weights.chi_cap,
            vm_w, rp_w, rd_w,
        )
        cic_splat_numba(
            px_w, py_w, w_w, d_w, vm_w, c_w, p_w, si_w, L_w, g_w,
            cfg.K_m, cfg.V_pmax, cfg.K_mp, b2_w, b3_w, b4_w,
        )
        update_positions_numba(
            px_w, py_w, fx_w, fy_w, w_w, chi_w, b0_w, b1_w,
            cfg.dt, cfg.mu_mech, cfg.eps_g, L_w, cfg.r_eq, g_w,
        )
        step_pde_patankar_imex_numba(
            c_w, p_w, b0_w, b2_w, b3_w, b4_w, L_w, g_w, cfg.dt,
            cfg.M_pde, cfg.K_rb, cfg.D_c, cfg.D_p, cfg.lambda_p,
            cfg.gamma_0, cfg.rho_seal, 1.0, 0.0,
        )
        update_biomass_debris_numba(w_w, d_w, rp_w, rd_w, cfg.dt, cfg.eta_deb, cfg.lambda_clr)
        _scan_1d_stats_numba(vm_w)
        _scan_2d_stats_numba(c_w)
        self._warmed_up = True
        gc.collect()

    def step(
        self,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        dt: Optional[float] = None,
    ) -> Dict[str, float]:
        """Execute one zero-allocation 5-stage coupled macro-step."""
        cfg = self.cfg
        dt_val = cfg.dt if dt is None else float(dt)
        c_ext_f = float(c_ext)
        p_ext_f = float(p_ext)

        # Stage 1: Spatial-Hash Mechanics, Crowding & Nutrient Gradient
        build_cell_list_numba(
            self.pos_x,
            self.pos_y,
            self.L,
            self.n_bins_x,
            self.n_bins_y,
            self.cell_bin,
            self.sorted_idx,
            self.bin_offsets,
            self.bin_counts,
        )
        compute_crowding_and_forces_numba(
            self.pos_x,
            self.pos_y,
            self.w,
            self.d,
            self.cell_bin,
            self.sorted_idx,
            self.bin_offsets,
            self.n_bins_x,
            self.n_bins_y,
            cfg.r_eq,
            cfg.r_cut,
            cfg.k_rep,
            cfg.k_adh,
            self.F_x,
            self.F_y,
            self.rho_loc_or_chi,
        )
        compute_grad_c_numba(self.c_grid, self.grid_buf0, self.grid_buf1, self.L, self.G)

        # Stage 2: Coupled Fused M3TANCell Micro-Kernel
        step_m3_coupled_soa_numba(
            self.pos_x,
            self.pos_y,
            self.c_grid,
            self.p_grid,
            self.grid_buf0,
            self.grid_buf1,
            self.rho_loc_or_chi,
            self.z,
            self.H,
            self.flat_weights,
            self.L,
            self.G,
            dt_val,
            self.use_exp_euler,
            self.weights.V_max_cap,
            self.weights.r_prol_cap,
            self.weights.r_death_cap,
            self.weights.chi_cap,
            self.V_max,
            self.r_prol,
            self.r_death,
        )

        # Stage 3a: CIC Splat using pre-move coordinates
        cic_splat_numba(
            self.pos_x,
            self.pos_y,
            self.w,
            self.d,
            self.V_max,
            self.c_grid,
            self.p_grid,
            self.sorted_idx,
            self.L,
            self.G,
            cfg.K_m,
            cfg.V_pmax,
            cfg.K_mp,
            self.grid_buf2,
            self.grid_buf3,
            self.grid_buf4,
        )

        # Stage 4: In-Place Position Update (reads step-initial grad_c in buf0, buf1 and chi)
        update_positions_numba(
            self.pos_x,
            self.pos_y,
            self.F_x,
            self.F_y,
            self.w,
            self.rho_loc_or_chi,
            self.grid_buf0,
            self.grid_buf1,
            dt_val,
            cfg.mu_mech,
            cfg.eps_g,
            self.L,
            cfg.r_eq,
            self.G,
        )

        # Stage 3b: Positivity-Preserving Patankar-IMEX RB-GS PDE Solver (reuses buf0 as rhs)
        step_pde_patankar_imex_numba(
            self.c_grid,
            self.p_grid,
            self.grid_buf0,
            self.grid_buf2,
            self.grid_buf3,
            self.grid_buf4,
            self.L,
            self.G,
            dt_val,
            cfg.M_pde,
            cfg.K_rb,
            cfg.D_c,
            cfg.D_p,
            cfg.lambda_p,
            cfg.gamma_0,
            cfg.rho_seal,
            c_ext_f,
            p_ext_f,
        )

        # Stage 5: In-Place Viable Biomass & Debris Update
        update_biomass_debris_numba(
            self.w,
            self.d,
            self.r_prol,
            self.r_death,
            dt_val,
            cfg.eta_deb,
            cfg.lambda_clr,
        )

        self.t += dt_val
        self.step_count += 1
        self.last_c_ext = c_ext_f
        self.last_p_ext = p_ext_f
        return {"t": self.t, "step": float(self.step_count), "dt": dt_val}

    def compute_conservation_residual(
        self,
        c_max_bound: Optional[float] = None,
        p_max_bound: Optional[float] = None,
        tol: float = 1e-6,
    ) -> Dict[str, float]:
        """Compute O(N + G^2) R_cons matching `src/tan_tissue/trust_diagnostics.py` without array copies."""
        v_n, v_nf, v_neg, _, _ = _scan_1d_stats_numba(self.V_max)
        rp_n, rp_nf, rp_neg, _, _ = _scan_1d_stats_numba(self.r_prol)
        rd_n, rd_nf, rd_neg, _, _ = _scan_1d_stats_numba(self.r_death)
        c_n, c_nf, _, c_min, c_max = _scan_2d_stats_numba(self.c_grid)
        p_n, p_nf, _, p_min, p_max = _scan_2d_stats_numba(self.p_grid)

        total_elems = v_n + rp_n + rd_n + c_n + p_n
        nonfinite_count = v_nf + rp_nf + rd_nf + c_nf + p_nf
        nonfinite_violation = float(nonfinite_count / total_elems) if total_elems > 0 else 0.0

        c_bound = float(max(self.init_c_ext, self.last_c_ext)) if c_max_bound is None else float(c_max_bound)
        if not math.isfinite(c_bound):
            nonfinite_violation = max(nonfinite_violation, 1.0)
        p_bound = float(max(self.init_p_ext, self.last_p_ext)) if p_max_bound is None else float(p_max_bound)
        if not math.isfinite(p_bound):
            nonfinite_violation = max(nonfinite_violation, 1.0)

        v_fin = v_n - v_nf
        rp_fin = rp_n - rp_nf
        rd_fin = rd_n - rd_nf
        neg_vmax_frac = float(v_neg / v_fin) if v_fin > 0 else 0.0
        neg_rate_frac = (
            (float(rp_neg / rp_fin) if rp_fin > 0 else 0.0)
            + (float(rd_neg / rd_fin) if rd_fin > 0 else 0.0)
        )

        tol_f = float(tol)
        if (c_n - c_nf) > 0 and math.isfinite(c_bound) and math.isfinite(c_max):
            if c_bound <= 1e-8:
                nutrient_excess = max(0.0, c_max - max(0.0, c_bound) - tol_f)
            else:
                nutrient_excess = max(0.0, (c_max / c_bound) - 1.0 - tol_f)
        else:
            nutrient_excess = 0.0

        if (p_n - p_nf) > 0 and math.isfinite(p_bound) and math.isfinite(p_max):
            if p_bound <= 1e-8:
                drug_excess = max(0.0, p_max - max(0.0, p_bound) - tol_f)
            else:
                drug_excess = max(0.0, (p_max / p_bound) - 1.0 - tol_f)
        else:
            drug_excess = 0.0

        c_min_eff = c_min if math.isfinite(c_min) else 0.0
        p_min_eff = p_min if math.isfinite(p_min) else 0.0
        positivity_violation = float(max(0.0, -c_min_eff, -p_min_eff))

        r_cons = float(
            nonfinite_violation
            + neg_vmax_frac
            + neg_rate_frac
            + nutrient_excess
            + drug_excess
            + positivity_violation
        )
        return {
            "R_cons": r_cons,
            "nonfinite_violation": float(nonfinite_violation),
            "neg_vmax_frac": float(neg_vmax_frac),
            "neg_rate_frac": float(neg_rate_frac),
            "nutrient_excess": float(nutrient_excess),
            "drug_excess": float(drug_excess),
            "positivity_violation": float(positivity_violation),
        }


def verify_pytorch_parity(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_REL,
    n_cells: int = 4096,
    n_steps: int = 10,
    dt: float = 0.25,
    tol: float = 1e-5,
) -> Dict[str, Any]:
    """Compare PyTorch `M3TANCell.forward_step` vs `step_m3_soa_numba` over 10 autoregressive
    `(z, H)` steps on identical coupled `u_t` sequences for both `exp_euler` and `euler`.
    """
    import torch
    from src.tan_tissue.config import SimConfig
    from src.tan_tissue.models import M3TANCell

    resolved_path, rel_path = _resolve_checkpoint_path(checkpoint_path)
    ckpt = torch.load(resolved_path, map_location="cpu", weights_only=False)
    cfg = SimConfig()

    # Generate realistic coupled u_t trajectory [n_steps, 4, n_cells] via MillionCellTissueEngine
    engine = MillionCellTissueEngine(
        n_cells=n_cells,
        checkpoint_path=resolved_path,
        latent_integrator="exp_euler",
        cfg=cfg,
    )
    engine.init_spheroid(radius=0.57 * engine.L, c_ext=1.0, p_ext=0.25, seed=42)
    engine.warmup()

    u_seq = np.zeros((n_steps, 4, n_cells), dtype=np.float32)
    for t_idx in range(n_steps):
        engine.step(c_ext=1.0, p_ext=0.25, dt=dt)
        u_seq[t_idx] = np.ascontiguousarray(engine.H[4, :, :], dtype=np.float32)

    coupled_res = engine.compute_conservation_residual()

    rng = np.random.default_rng(12345)
    z0_np = rng.normal(0.0, 0.25, size=(4, n_cells)).astype(np.float32)
    H0_np = np.clip(rng.normal(0.4, 0.15, size=(5, 4, n_cells)), 0.0, 2.0).astype(np.float32)

    results_by_integrator: Dict[str, Any] = {}
    all_passed = coupled_res["R_cons"] == 0.0

    for integrator in ("exp_euler", "euler"):
        weights = extract_frozen_m3_weights(
            checkpoint_path=resolved_path,
            latent_integrator=integrator,
            cfg=cfg,
        )
        pt_model = M3TANCell(cfg=cfg, latent_integrator=integrator)
        pt_model.load_state_dict(ckpt["state_dict"], strict=True)
        pt_model.eval()

        # PyTorch rollout: [N, 4], [N, 5, 4]
        z_pt = torch.from_numpy(np.ascontiguousarray(z0_np.T)).clone()
        H_pt = torch.from_numpy(np.ascontiguousarray(np.transpose(H0_np, (2, 0, 1)))).clone()

        # Numba SoA rollout: (4, N), (5, 4, N)
        z_nb = np.ascontiguousarray(z0_np.copy(), dtype=np.float32)
        H_nb = np.ascontiguousarray(H0_np.copy(), dtype=np.float32)
        vm_nb = np.zeros((n_cells,), dtype=np.float32)
        rp_nb = np.zeros((n_cells,), dtype=np.float32)
        rd_nb = np.zeros((n_cells,), dtype=np.float32)
        chi_nb = np.zeros((n_cells,), dtype=np.float32)
        use_exp = integrator == "exp_euler"

        max_err_z = 0.0
        max_err_H = 0.0
        max_err_vm = 0.0
        max_err_rp = 0.0
        max_err_rd = 0.0
        max_err_chi = 0.0

        with torch.no_grad():
            for t_idx in range(n_steps):
                u_step_nb = np.ascontiguousarray(u_seq[t_idx], dtype=np.float32)
                u_step_pt = torch.from_numpy(np.ascontiguousarray(u_step_nb.T))

                z_pt, H_pt, out_pt = pt_model.forward_step(u_step_pt, z_pt, H_pt, dt)

                step_m3_soa_numba(
                    u_step_nb,
                    z_nb,
                    H_nb,
                    weights.flat_weights,
                    dt,
                    use_exp,
                    weights.V_max_cap,
                    weights.r_prol_cap,
                    weights.r_death_cap,
                    weights.chi_cap,
                    z_nb,
                    H_nb,
                    vm_nb,
                    rp_nb,
                    rd_nb,
                    chi_nb,
                )

                err_z = float(np.max(np.abs(z_pt.numpy().T - z_nb)))
                err_H = float(np.max(np.abs(np.transpose(H_pt.numpy(), (1, 2, 0)) - H_nb)))
                err_vm = float(np.max(np.abs(out_pt["V_max"].numpy() - vm_nb)))
                err_rp = float(np.max(np.abs(out_pt["r_prol"].numpy() - rp_nb)))
                err_rd = float(np.max(np.abs(out_pt["r_death"].numpy() - rd_nb)))
                err_chi = float(np.max(np.abs(out_pt["chi"].numpy() - chi_nb)))

                max_err_z = max(max_err_z, err_z)
                max_err_H = max(max_err_H, err_H)
                max_err_vm = max(max_err_vm, err_vm)
                max_err_rp = max(max_err_rp, err_rp)
                max_err_rd = max(max_err_rd, err_rd)
                max_err_chi = max(max_err_chi, err_chi)

        overall_err = max(max_err_z, max_err_H, max_err_vm, max_err_rp, max_err_rd, max_err_chi)
        passed = bool(overall_err < tol and math.isfinite(overall_err))
        all_passed = all_passed and passed
        results_by_integrator[integrator] = {
            "max_abs_err": float(overall_err),
            "by_field": {
                "z": float(max_err_z),
                "H": float(max_err_H),
                "V_max": float(max_err_vm),
                "r_prol": float(max_err_rp),
                "r_death": float(max_err_rd),
                "chi": float(max_err_chi),
            },
            "passed": passed,
        }

    return {
        "checkpoint": rel_path,
        "n_cells": int(n_cells),
        "n_steps": int(n_steps),
        "exp_euler": results_by_integrator["exp_euler"],
        "euler": results_by_integrator["euler"],
        "coupled_R_cons": float(coupled_res["R_cons"]),
        "passed": bool(all_passed),
    }


__all__ = [
    "WEIGHT_LAYOUT",
    "FrozenM3Weights",
    "MillionCellTissueEngine",
    "build_cell_list_numba",
    "cic_splat_numba",
    "compute_crowding_and_forces_numba",
    "compute_grad_c_numba",
    "extract_frozen_m3_weights",
    "step_m3_coupled_soa_numba",
    "step_m3_soa_numba",
    "step_pde_patankar_imex_numba",
    "update_biomass_debris_numba",
    "update_positions_numba",
    "verify_pytorch_parity",
]
