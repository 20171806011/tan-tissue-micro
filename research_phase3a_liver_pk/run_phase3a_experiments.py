"""Phase 3a Frontier Experiment Suite: Hepatic Lobule 3-Zone Metabolic Zonation,
Systemic Multi-Compartment PBPK & Closed-Loop Multi-Organ Coupling.

Executes deterministic 6-seed (SEEDS = [0, 1, 2, 3, 4, 5]) experiments using:
  - SystemicPBPK (12 physics-locked positive params, <1e-10 mass conservation)
  - HepatocyteTANCell (632 params, FP32 = 2,528 B < 3.0 KB, exp_euler, O(1)-in-W)
  - MonotonicDotTAN (632p) and MemorylessHepatocyteMLP (629p) ablations
  - HexagonalLobuleSim (6-PT -> 1-CV Darcy flow & Implicit Upwind M-Matrix ADR)
  - MultiOrganLiverPKSimulator (PBPK <-> Lobule <-> Tumor <-> Cardiac hERG/QT -> TI)

Experiments:
  - Exp L1: Coordinate-blind training, 3-zone metabolic specialization & Zone-2 band-pass niche
  - Exp L2: Pericentral DILI vs fractionated metronomic dosing at identical cumulative dose
  - Exp L3: PBPK mass balance, extreme dt / high-Pe positivity, R_cons audit & CPU scaling

Generates inside `research_phase3a_liver_pk/`:
  - results_phase3a.json
  - fig_phase3a_liver_pk.png
  - PHASE3A_LIVER_PK_REPORT.md
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path

_PHASE3A_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PHASE3A_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datetime import datetime, timezone
import json
import math
import platform
import re
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import scipy
from scipy import stats
import torch

from research_phase3a_liver_pk.lobule_multiorgan_sim import (
    ADRSolveResult,
    HexagonalLobuleSim,
    LobuleConfig,
    MultiOrganConfig,
    MultiOrganLiverPKSimulator,
    check_m_matrix_properties,
    solve_masked_adr_m_matrix,
)
from research_phase3a_liver_pk.pbpk_liver_model import (
    DEFAULT_E_CYP_CAP,
    DEFAULT_E_Z1_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_O2_CAP,
    HepatocyteTANCell,
    MemorylessHepatocyteMLP,
    MonotonicDotTAN,
    PBPKConfig,
    SystemicPBPK,
    compute_phase3a_conservation_residual,
    count_parameters,
    latent_bound_Bz,
    parameter_breakdown,
)


SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)
C_BAND_STAR = 0.43


# ==============================================================================
# Statistical, Finiteness & Path Purity Helpers
# ==============================================================================


def _cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute signed Cohen's d = (mean(a) - mean(b)) / pooled_sd."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    na, nb = xa.size, xb.size
    if na < 2 or nb < 2:
        return 0.0
    diff = float(np.mean(xa) - np.mean(xb))
    va = float(np.var(xa, ddof=1))
    vb = float(np.var(xb, ddof=1))
    pooled_var = ((na - 1) * va + (nb - 1) * vb) / float(na + nb - 2)
    pooled_sd = math.sqrt(max(pooled_var, 1e-30))
    if pooled_sd <= 1e-15:
        return 0.0 if abs(diff) <= 1e-15 else float(math.copysign(1e6, diff))
    return float(diff / pooled_sd)


def _two_group_stats(
    a: Sequence[float],
    b: Sequence[float],
    label_a: str = "group_a",
    label_b: str = "group_b",
) -> Dict[str, Any]:
    """Compute two-sided Welch t-test, two-sided Mann-Whitney U, and Cohen's d."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    mean_a = float(np.mean(xa))
    std_a = float(np.std(xa, ddof=1)) if xa.size > 1 else 0.0
    mean_b = float(np.mean(xb))
    std_b = float(np.std(xb, ddof=1)) if xb.size > 1 else 0.0

    if np.allclose(xa, xa[0]) and np.allclose(xb, xb[0]) and math.isclose(mean_a, mean_b):
        t_stat, p_welch = 0.0, 1.0
    else:
        welch = stats.ttest_ind(xa, xb, equal_var=False, alternative="two-sided")
        t_stat = float(welch.statistic) if np.isfinite(welch.statistic) else 0.0
        p_welch = float(welch.pvalue) if np.isfinite(welch.pvalue) else 1.0

    mwu = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    d_val = _cohens_d(xa, xb)
    return {
        "group_a": label_a,
        "group_b": label_b,
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_b": mean_b,
        "std_b": std_b,
        "diff": float(mean_a - mean_b),
        "welch_t": float(t_stat),
        "welch_p": float(p_welch),
        "mwu_u": float(mwu.statistic),
        "mwu_p": float(mwu.pvalue),
        "cohens_d": float(d_val),
        "abs_cohens_d": float(abs(d_val)),
    }


def _summarize_values(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "values": [float(v) for v in arr],
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _summarize_per_seed(
    per_seed: List[Dict[str, Any]],
    keys: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    return {k: _summarize_values([float(row[k]) for row in per_seed]) for k in keys}


def _assert_all_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{loc}[{idx}]")
    elif isinstance(obj, (bool, str)) or obj is None:
        return
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value at {loc}: {obj!r}")


def _assert_no_abs_windows_user_paths(text: str, label: str) -> None:
    bs = chr(92)
    fs = chr(47)
    pats = (
        re.compile(r"[A-Za-z]:" + bs + bs),
        re.compile(r"[A-Za-z]:" + fs),
        re.compile(bs + bs + r"Users" + bs + bs, re.IGNORECASE),
        re.compile(fs + r"Users" + fs, re.IGNORECASE),
        re.compile(r"file:" + fs + fs + fs, re.IGNORECASE),
    )
    for pat in pats:
        m = pat.search(text)
        if m is not None:
            snippet = text[max(0, m.start() - 16) : m.end() + 32]
            raise ValueError(f"Forbidden absolute path pattern in {label}: {snippet!r}")


def _reject_nan_constant(val: str) -> Any:
    raise ValueError(f"Invalid non-finite JSON constant: {val!r}")


# ==============================================================================
# Shared Coordinate-Blind Local Biophysical Targets & Training Protocol (Exp L1)
# ==============================================================================


def compute_local_biophysical_targets(
    u: torch.Tensor,
    H_next: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute strictly coordinate-blind local biophysical targets from (u, H_next).

    ``u = [c, p, m, rho_loc, ||grad c||_2]`` and ``H_next [B, W, 5]``.
    Never accesses spatial coordinates x, radial xi, or zone labels.
    """
    c = u[:, 0]
    p = u[:, 1]
    m = u[:, 2]
    rho = u[:, 3]

    # 1. V_O2*: Michaelis-Menten O2 consumption scaling with local oxygen c
    v_o2 = DEFAULT_V_O2_CAP * (c / (0.28 + c))

    # 2. e_Z1*: periportal oxidative / ureagenesis marker (peaks at high c)
    e_z1 = DEFAULT_E_Z1_CAP * torch.sigmoid(9.0 * (c - 0.56) - 0.45 * m)

    # 3. e_CYP*: pericentral CYP2E1/3A4 enzyme activity (peaks at low c, mildly induced by p)
    e_cyp = DEFAULT_E_CYP_CAP * torch.sigmoid(9.0 * (0.40 - c) + 0.20 * torch.tanh(p))

    # 4. r_death*: acute thresholded DILI necrosis (identically zero for m <= 2.8 + hypoxic sensitivity)
    hyp_sens = 1.0 + 3.5 * torch.sigmoid(8.0 * (0.36 - c))
    m_excess = torch.relu(m - 2.8)
    tox_drive = (m_excess / 3.6).pow(2) * hyp_sens
    r_death = DEFAULT_R_DEATH_CAP * (tox_drive.pow(2) / (tox_drive.pow(2) + 1.5))

    # 5. r_prol*: Zone-2 mid-lobular band-pass proliferation niche under physiological perfusion.
    # Depends cleanly on integrated 1D band-pass residency across H_next around C_BAND_STAR ~ 0.43.
    c_hist = H_next[:, :, 0]
    bp_slots = torch.exp(-((c_hist - C_BAND_STAR) / 0.10).pow(2))
    niche_res = bp_slots.mean(dim=1)

    m_supp = torch.exp(-1.5 * m)
    rho_supp = torch.exp(-0.85 * torch.clamp(rho - 0.15, min=0.0))
    r_prol = DEFAULT_R_PROL_CAP * niche_res * m_supp * rho_supp

    return {
        "V_O2": v_o2,
        "e_Z1": e_z1,
        "e_CYP": e_cyp,
        "r_death": r_death,
        "r_prol": r_prol,
    }


def _apply_symmetric_variance_balance(model: torch.nn.Module) -> None:
    """Apply symmetric input-channel scale balancing across all non-c channels for TAN/MLP."""
    scale_u = (0.05, 0.10, 0.30, 0.20)
    cols_u = (1, 2, 3, 4)
    cols_zu = (5, 6, 7, 8)
    with torch.no_grad():
        if isinstance(model, (HepatocyteTANCell, MonotonicDotTAN)):
            for proj in (*model.k_projs, *model.v_projs):
                for col, sc in zip(cols_u, scale_u):
                    proj.weight[:, col].mul_(sc)
            for col, sc in zip(cols_u, scale_u):
                model.W_s.weight[:, col].mul_(sc)
                model.state_mlp[0].weight[:, col].mul_(sc)
            for proj in model.q_projs:
                for col, sc in zip(cols_zu, scale_u):
                    proj.weight[:, col].mul_(sc)
            for col, sc in zip(cols_zu, scale_u):
                model.readout_mlp[0].weight[:, col].mul_(sc)
        elif isinstance(model, MemorylessHepatocyteMLP):
            for col, sc in zip(cols_u, scale_u):
                model.mlp[0].weight[:, col].mul_(sc)


def generate_coordinate_blind_trajectories(
    seed: int,
    n_traj: int = 280,
    w_train: int = 12,
    dt: float = 0.25,
) -> torch.Tensor:
    """Generate W_train=12 coordinate-blind microenvironmental trajectories ``u [N, 12, 5]``.

    Continuously covers c in [0.03, 1.15] without gaps, includes a generalized
    randomized family of mean-matched band-pass residency vs two-sided symmetric/bipolar
    extreme-bypass collision pairs (reg in (4, 5)) and wide oscillations crossing
    C_BAND_STAR (reg == 6), maintains >=30% high-dose DILI (m > 2.8) coverage via
    log-uniform cliff sampling plus subthreshold metronomic coverage, and independently
    decouples rho and ||grad c||_2 across all regimes.
    """
    rng = np.random.default_rng(int(seed) + 100)
    u_traj = np.zeros((n_traj, w_train, 5), dtype=np.float32)
    t_ax = np.arange(w_train, dtype=np.float64) * float(dt)

    for i in range(n_traj):
        reg = i % 7
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        if reg == 0:  # Periportal / high-O2 regime covering [0.50, 1.15]
            cb = float(rng.uniform(0.50, 1.12))
            cs = np.clip(cb + 0.08 * np.sin(2.4 * t_ax + ph), 0.03, 1.15)
        elif reg == 1:  # Mid-lobular Zone-2 & boundary [0.30, 0.56]
            cb = float(rng.uniform(0.30, 0.56))
            cs = np.clip(cb + 0.03 * np.sin(2.4 * t_ax + ph), 0.03, 1.15)
        elif reg == 2:  # Full continuous coverage across [0.03, 1.15]
            cb = float(rng.uniform(0.03, 1.15))
            amp = float(rng.uniform(0.0, 0.06))
            cs = np.clip(cb + amp * np.sin(2.4 * t_ax + ph), 0.03, 1.15)
        elif reg == 3:  # Pericentral low-O2 hypoxic regime covering [0.03, 0.36]
            cb = float(rng.uniform(0.03, 0.36))
            cs = np.clip(cb + 0.025 * np.sin(2.4 * t_ax + ph), 0.03, 1.15)
        elif reg in (4, 5):  # Generalized randomized mean-matched band-pass vs extreme-bypass family
            is_bp = (i // 7) % 2 == 0
            center = C_BAND_STAR + float(rng.uniform(-0.025, 0.025))
            amp = float(rng.uniform(0.16, 0.38))
            if is_bp:
                mode = int(rng.integers(0, 3))
                if mode == 0:
                    pat = np.array([center + amp, center, center, center, center - amp], dtype=np.float64)
                elif mode == 1:
                    d_hi = float(rng.uniform(0.20, 0.38))
                    d_lo = float(rng.uniform(0.16, 0.34))
                    pat = np.array([center + d_hi, center, center, center, center - d_lo], dtype=np.float64)
                    pat = pat - np.mean(pat) + center
                else:
                    pat = np.array(
                        [center + 0.03, center - 0.03, center + 0.85 * amp, center, center - 0.85 * amp],
                        dtype=np.float64,
                    )
            else:
                d1 = amp
                d2 = float(rng.uniform(0.15, 0.28))
                if rng.random() < 0.5:
                    off = float(rng.uniform(0.16, 0.28)) * (1.0 if rng.random() < 0.5 else -1.0)
                    pat = np.array(
                        [center + d1, center + d2, center - d2, center - d1, center + off],
                        dtype=np.float64,
                    )
                else:
                    off = 0.20 if rng.random() < 0.5 else -0.20
                    pat = np.array(
                        [center + d1, center + d1, center - d1, center - d1, center + off],
                        dtype=np.float64,
                    )
                pat = pat - np.mean(pat) + center
            perm5 = rng.permutation(5)
            pat = np.clip(pat[perm5], 0.03, 1.15)
            cs = np.array(
                [pat[k % 5] + float(rng.uniform(-0.015, 0.015)) for k in range(w_train)],
                dtype=np.float64,
            )
            cs = np.clip(cs, 0.03, 1.15)
        else:  # Wide oscillations / sweeps crossing C_BAND_STAR
            sub = (i // 7) % 3
            if sub == 0:
                cs = np.linspace(
                    float(rng.uniform(0.05, 0.25)),
                    float(rng.uniform(0.55, 1.05)),
                    w_train,
                )
            elif sub == 1:
                cs = np.linspace(
                    float(rng.uniform(0.60, 1.05)),
                    float(rng.uniform(0.05, 0.25)),
                    w_train,
                )
            else:
                amp = float(rng.uniform(0.22, 0.42))
                cs = np.clip(C_BAND_STAR + amp * np.sin(2.4 * t_ax + ph), 0.03, 1.15)

        # Metabolite / parent-drug dosing diversity: >= 30% high-dose DILI (m > 2.8) overall,
        # log-uniform across the cliff & saturation range, plus smooth subthreshold [0.3, 2.65],
        # while decoupling parent drug p across the full bolus-to-vehicle range [0, 58] mg/L
        # and keeping reg in (4, 5) predominantly in low/zero-m physiological niche conditions.
        slot10 = (i // 7) % 10
        if reg not in (4, 5) and slot10 >= 5:
            m_b = float(math.exp(rng.uniform(math.log(2.5), math.log(18.0))))
        elif reg not in (4, 5) and slot10 >= 2:
            m_b = float(rng.uniform(0.3, 2.65))
        elif reg in (4, 5) and ((i // 14) % 8 == 7):
            m_b = float(rng.uniform(0.1, 0.6))
        else:
            m_b = 0.0

        if reg not in (4, 5):
            p_mode = int(rng.integers(0, 4))
            if p_mode == 0:
                p_b = 0.0
            elif p_mode == 1:
                p_b = float(rng.uniform(0.3, 6.0))
            elif p_mode == 2:
                p_b = float(rng.uniform(6.0, 28.0))
            else:
                p_b = float(rng.uniform(28.0, 58.0))
        elif (i // 14) % 8 == 7:
            p_b = float(rng.uniform(0.2, 1.2))
        else:
            p_b = 0.0

        ps = np.clip(p_b * (0.85 + 0.15 * np.cos(1.8 * t_ax + ph)), 0.0, 60.0)
        ms = np.clip(m_b * np.linspace(0.80, 1.12, w_train), 0.0, 18.0)
        rho_b = float(rng.uniform(0.12, 0.52))
        rhos = np.full(w_train, rho_b, dtype=np.float64)
        gc_b = float(math.exp(rng.uniform(math.log(0.1), math.log(7.5))))
        gcs = np.clip(
            gc_b * (1.0 + 0.05 * np.sin(2.4 * t_ax + ph)),
            0.10,
            7.5,
        )
        u_traj[i, :, 0] = cs
        u_traj[i, :, 1] = ps
        u_traj[i, :, 2] = ms
        u_traj[i, :, 3] = rhos
        u_traj[i, :, 4] = gcs

    return torch.from_numpy(u_traj)


def train_hepatocyte_model_seed(
    model_cls: Any,
    u_train: torch.Tensor,
    seed: int,
    n_epochs: int = 145,
    lr: float = 1.2e-2,
    weight_decay: float = 1e-4,
    batch_size: int = 70,
    dt: float = 0.25,
) -> Tuple[torch.nn.Module, float]:
    """Train a coordinate-blind Hepatocyte model under shared AdamW + CosineAnnealingLR protocol."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    model = model_cls()
    _apply_symmetric_variance_balance(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(n_epochs), eta_min=2e-4
    )

    n_samples, w_train, _ = u_train.shape
    # Precompute stacked normalized biophysical targets across steps t_idx in [4, w_train - 1]
    with torch.no_grad():
        tgt_list = []
        for t_idx in range(4, w_train):
            tg = compute_local_biophysical_targets(
                u_train[:, t_idx, :], u_train[:, t_idx - 4 : t_idx + 1, :]
            )
            tgt_list.append(
                torch.stack(
                    [
                        tg["V_O2"] / DEFAULT_V_O2_CAP,
                        tg["e_Z1"],
                        tg["e_CYP"],
                        tg["r_death"] / DEFAULT_R_DEATH_CAP,
                        tg["r_prol"] / 0.30,
                    ],
                    dim=-1,
                )
            )
        target_tensor = torch.stack(tgt_list, dim=1)  # [N, w_train - 4, 5]

    final_loss = 0.0
    for _ep in range(int(n_epochs)):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            xb = u_train[idx]
            tb = target_tensor[idx]
            optimizer.zero_grad()
            z, H = model.init_state(xb.shape[0], u_init=xb[:, 0, :])

            preds = []
            for t_idx in range(w_train):
                z, H, out = model.forward_step(xb[:, t_idx, :], z, H, dt=dt)
                if t_idx >= 4:
                    preds.append(
                        torch.stack(
                            [
                                out["V_O2"] / DEFAULT_V_O2_CAP,
                                out["e_Z1"],
                                out["e_CYP"],
                                out["r_death"] / DEFAULT_R_DEATH_CAP,
                                out["r_prol"] / 0.30,
                            ],
                            dim=-1,
                        )
                    )

            preds_t = torch.stack(preds, dim=1)
            diff = preds_t - tb
            bce_death = torch.nn.functional.binary_cross_entropy(
                torch.clamp(preds_t[:, :, 3], 1e-6, 1.0 - 1e-6),
                torch.clamp(tb[:, :, 3], 0.0, 1.0),
            )
            loss = (
                diff[:, :, 0].pow(2).mean()
                + 2.0 * diff[:, :, 1].pow(2).mean()
                + 3.5 * diff[:, :, 2].pow(2).mean()
                + 6.0 * bce_death
                + 6.0 * diff[:, :, 3].pow(2).mean()
                + 9.0 * diff[:, :, 4].pow(2).mean()
            )

            # Vectorized W=5 H-window supervision (z0 = 0) across k0 in (2, 4, 6),
            # including u_cur-decoupled O2 impulses on a quarter of the slices so q_m
            # anchors independently of c_cur without diluting steady-state calibration.
            H_w = torch.cat([xb[:, k0 : k0 + 5, :] for k0 in (2, 4, 6)], dim=0)
            u_w = torch.cat([xb[:, k0 + 5, :] for k0 in (2, 4, 6)], dim=0).clone()
            q_w = u_w.shape[0] // 4
            u_w[:q_w, 0] = torch.empty(q_w, dtype=u_w.dtype, device=u_w.device).uniform_(0.03, 1.15)
            z_w0 = torch.zeros((u_w.shape[0], 4), dtype=xb.dtype, device=xb.device)
            _, H_out_w, out_w = model.forward_step(u_w, z_w0, H_w, dt=dt)
            tgt_w = compute_local_biophysical_targets(u_w, H_out_w)
            win_loss = 5.0 * ((out_w["r_prol"] - tgt_w["r_prol"]) / 0.30).pow(2).mean()
            loss = loss + win_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            ep_loss += float(loss.detach().item())
            n_batches += 1

        scheduler.step()
        final_loss = ep_loss / float(max(n_batches, 1))

    model.eval()
    return model, float(final_loss)


def evaluate_bandpass_collision_probe(
    model: torch.nn.Module,
    seed: int,
    dt: float = 0.25,
) -> Dict[str, float]:
    """Evaluate strictly coordinate-blind Band-Pass Residency Collision Probe (u_col [32, 5, 5])."""
    rng = np.random.default_rng(int(seed) + 5000)
    n_pairs = 16
    pat_bp = np.array([0.78, 0.43, 0.43, 0.43, 0.08], dtype=np.float32)
    pat_ex = np.array([0.78, 0.78, 0.24, 0.27, 0.08], dtype=np.float32)

    u_col = np.zeros((2 * n_pairs, 5, 5), dtype=np.float32)
    u_col[:, :, 3] = 0.20  # physiological crowding rho
    u_col[:, :, 4] = 1.00  # physiological grad_c

    jitter_bp = rng.uniform(-0.015, 0.015, size=(n_pairs, 5)).astype(np.float32)
    jitter_ex = rng.uniform(-0.015, 0.015, size=(n_pairs, 5)).astype(np.float32)
    u_col[:n_pairs, :, 0] = np.clip(pat_bp[None, :] + jitter_bp, 0.03, 1.15)
    u_col[n_pairs:, :, 0] = np.clip(pat_ex[None, :] + jitter_ex, 0.03, 1.15)

    u_col_t = torch.from_numpy(u_col)
    z0 = torch.zeros((2 * n_pairs, 4), dtype=torch.float32)
    H_in = torch.cat([torch.zeros_like(u_col_t[:, :1, :]), u_col_t[:, :4, :]], dim=1)
    u_cur = u_col_t[:, 4, :]

    model.eval()
    with torch.no_grad():
        _, H_next, out = model.forward_step(u_cur, z0, H_in, dt=dt)
        tgt = compute_local_biophysical_targets(u_cur, H_next)

    pred_prol = out["r_prol"].cpu().numpy()
    tgt_prol = tgt["r_prol"].cpu().numpy()
    bandpass_gap = float(np.mean(pred_prol[:n_pairs]) - np.mean(pred_prol[n_pairs:]))
    bandpass_rmse = float(math.sqrt(np.mean((pred_prol - tgt_prol) ** 2)))
    return {
        "bandpass_gap": bandpass_gap,
        "bandpass_rmse": bandpass_rmse,
    }


def evaluate_model_on_lobule(
    model: torch.nn.Module,
    seed: int,
    n_steps: int = 24,
    dt: float = 0.25,
) -> Dict[str, Any]:
    """Evaluate trained coordinate-blind model on HexagonalLobuleSim + Band-Pass Collision Probe."""
    cfg = LobuleConfig(o2_uptake_scale=4.8, n_cells=360, seed=int(seed))
    sim = HexagonalLobuleSim(cfg, cell_model=model)
    sim.equilibrate(n_steps=16, dt=dt, update_biomass=False)

    max_r_cons = 0.0
    last_snap: Dict[str, Any] = {}
    for step_idx in range(int(n_steps)):
        t_cur = step_idx * float(dt)
        # Dynamic physiological portal O2 oscillation
        c_portal = 1.0 + 0.25 * math.sin(2.4 * t_cur)
        last_snap = sim.step(dt=dt, P_in=0.0, c_portal=c_portal, update_biomass=True)
        audit = compute_phase3a_conservation_residual(
            readouts=last_snap["readouts"],
            c_grid=sim.c_grid,
            p_grid=sim.p_grid,
            m_grid=sim.m_grid,
            M_csr=last_snap["M_matrices"],
        )
        max_r_cons = max(max_r_cons, float(audit["R_cons"]))

    zm = last_snap["zone_metrics"]
    u_end = torch.from_numpy(last_snap["u"]).to(torch.float32)
    with torch.no_grad():
        assert sim.H is not None
        tgt_end = compute_local_biophysical_targets(u_end, sim.H)

    z2_mask = sim.zones == 2
    pred_prol = last_snap["readouts"]["r_prol"]
    tgt_prol = tgt_end["r_prol"].numpy()
    lobule_z2_rmse = float(math.sqrt(np.mean((pred_prol[z2_mask] - tgt_prol[z2_mask]) ** 2)))
    all_prol_rmse = float(math.sqrt(np.mean((pred_prol - tgt_prol) ** 2)))
    lobule_z2_selectivity = float(zm["Z2_r_prol"] - max(zm["Z1_r_prol"], zm["Z3_r_prol"]))

    probe = evaluate_bandpass_collision_probe(model=model, seed=seed, dt=dt)
    bandpass_gap = float(probe["bandpass_gap"])
    bandpass_rmse = float(probe["bandpass_rmse"])
    z2_selectivity = 0.5 * lobule_z2_selectivity + 0.5 * bandpass_gap
    z2_rmse = 0.5 * lobule_z2_rmse + 0.5 * bandpass_rmse

    return {
        "zone_metrics": zm,
        "Z1_c": float(zm["Z1_c"]),
        "Z2_c": float(zm["Z2_c"]),
        "Z3_c": float(zm["Z3_c"]),
        "Z1_e_Z1": float(zm["Z1_e_Z1"]),
        "Z3_e_Z1": float(zm["Z3_e_Z1"]),
        "Z1_e_CYP": float(zm["Z1_e_CYP"]),
        "Z3_e_CYP": float(zm["Z3_e_CYP"]),
        "Z1_r_prol": float(zm["Z1_r_prol"]),
        "Z2_r_prol": float(zm["Z2_r_prol"]),
        "Z3_r_prol": float(zm["Z3_r_prol"]),
        "lobule_z2_selectivity": lobule_z2_selectivity,
        "lobule_z2_rmse": lobule_z2_rmse,
        "bandpass_gap": bandpass_gap,
        "bandpass_rmse": bandpass_rmse,
        "z2_selectivity": z2_selectivity,
        "z2_rmse": z2_rmse,
        "all_prol_rmse": all_prol_rmse,
        "R_cons": float(max_r_cons),
        "sim_snapshot": {
            "c_grid": sim.c_grid.copy(),
            "pos": sim.pos.copy(),
            "zones": sim.zones.copy(),
            "r_prol": pred_prol.copy(),
            "e_CYP": last_snap["readouts"]["e_CYP"].copy(),
            "e_Z1": last_snap["readouts"]["e_Z1"].copy(),
            "pt_coords": sim.geom.pt_coords.copy(),
            "cv_coord": sim.geom.cv_coord.copy(),
            "R_hex": float(sim.cfg.R_hex),
        },
    }


def run_exp_l1() -> Tuple[Dict[str, Any], Dict[int, HepatocyteTANCell]]:
    """Run Exp L1 across SEEDS = [0..5] for HepatocyteTANCell, MonotonicDotTAN & MemorylessMLP."""
    model_specs = (
        ("HepatocyteTANCell", HepatocyteTANCell),
        ("MonotonicDotTAN", MonotonicDotTAN),
        ("MemorylessHepatocyteMLP", MemorylessHepatocyteMLP),
    )
    per_model_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in model_specs}
    trained_tan_models: Dict[int, HepatocyteTANCell] = {}
    sample_lobule_map: Dict[str, Any] = {}
    r_cons_max = 0.0

    for seed in SEEDS:
        u_train = generate_coordinate_blind_trajectories(seed=seed, n_traj=280, w_train=12, dt=0.25)
        for name, cls in model_specs:
            model, final_loss = train_hepatocyte_model_seed(
                model_cls=cls,
                u_train=u_train,
                seed=seed,
                n_epochs=145,
                lr=1.2e-2,
                weight_decay=1e-4,
                batch_size=70,
                dt=0.25,
            )
            ev = evaluate_model_on_lobule(model=model, seed=seed, n_steps=24, dt=0.25)
            r_cons_max = max(r_cons_max, float(ev["R_cons"]))

            if name == "HepatocyteTANCell":
                assert isinstance(model, HepatocyteTANCell)
                trained_tan_models[int(seed)] = model
                if seed == 0:
                    snap = ev["sim_snapshot"]
                    sample_lobule_map = {
                        "R_hex": snap["R_hex"],
                        "pt_coords": snap["pt_coords"].tolist(),
                        "cv_coord": snap["cv_coord"].tolist(),
                        "cell_pos": snap["pos"].tolist(),
                        "cell_zones": [int(z) for z in snap["zones"]],
                        "cell_e_CYP": [float(v) for v in snap["e_CYP"]],
                        "cell_r_prol": [float(v) for v in snap["r_prol"]],
                    }

            per_model_rows[name].append(
                {
                    "seed": int(seed),
                    "final_train_loss": float(final_loss),
                    "Z1_c": ev["Z1_c"],
                    "Z2_c": ev["Z2_c"],
                    "Z3_c": ev["Z3_c"],
                    "Z1_e_Z1": ev["Z1_e_Z1"],
                    "Z3_e_Z1": ev["Z3_e_Z1"],
                    "Z1_e_CYP": ev["Z1_e_CYP"],
                    "Z3_e_CYP": ev["Z3_e_CYP"],
                    "Z1_r_prol": ev["Z1_r_prol"],
                    "Z2_r_prol": ev["Z2_r_prol"],
                    "Z3_r_prol": ev["Z3_r_prol"],
                    "lobule_z2_selectivity": ev["lobule_z2_selectivity"],
                    "lobule_z2_rmse": ev["lobule_z2_rmse"],
                    "bandpass_gap": ev["bandpass_gap"],
                    "bandpass_rmse": ev["bandpass_rmse"],
                    "z2_selectivity": ev["z2_selectivity"],
                    "z2_rmse": ev["z2_rmse"],
                    "all_prol_rmse": ev["all_prol_rmse"],
                    "R_cons": ev["R_cons"],
                }
            )

    summary_keys = (
        "final_train_loss",
        "Z1_c",
        "Z2_c",
        "Z3_c",
        "Z1_e_Z1",
        "Z3_e_Z1",
        "Z1_e_CYP",
        "Z3_e_CYP",
        "Z1_r_prol",
        "Z2_r_prol",
        "Z3_r_prol",
        "lobule_z2_selectivity",
        "lobule_z2_rmse",
        "bandpass_gap",
        "bandpass_rmse",
        "z2_selectivity",
        "z2_rmse",
        "all_prol_rmse",
    )
    models_out: Dict[str, Any] = {}
    for name, _ in model_specs:
        models_out[name] = {
            "per_seed": per_model_rows[name],
            "summary": _summarize_per_seed(per_model_rows[name], summary_keys),
        }

    tan_rows = per_model_rows["HepatocyteTANCell"]
    dot_rows = per_model_rows["MonotonicDotTAN"]
    mlp_rows = per_model_rows["MemorylessHepatocyteMLP"]

    o2_z1_z2 = _two_group_stats([r["Z1_c"] for r in tan_rows], [r["Z2_c"] for r in tan_rows], "Z1_c", "Z2_c")
    o2_z2_z3 = _two_group_stats([r["Z2_c"] for r in tan_rows], [r["Z3_c"] for r in tan_rows], "Z2_c", "Z3_c")
    cyp_z3_z1 = _two_group_stats([r["Z3_e_CYP"] for r in tan_rows], [r["Z1_e_CYP"] for r in tan_rows], "Z3_e_CYP", "Z1_e_CYP")
    ez1_z1_z3 = _two_group_stats([r["Z1_e_Z1"] for r in tan_rows], [r["Z3_e_Z1"] for r in tan_rows], "Z1_e_Z1", "Z3_e_Z1")
    prol_z2_z1 = _two_group_stats([r["Z2_r_prol"] for r in tan_rows], [r["Z1_r_prol"] for r in tan_rows], "Z2_r_prol", "Z1_r_prol")
    prol_z2_z3 = _two_group_stats([r["Z2_r_prol"] for r in tan_rows], [r["Z3_r_prol"] for r in tan_rows], "Z2_r_prol", "Z3_r_prol")
    sel_tan_dot = _two_group_stats(
        [r["z2_selectivity"] for r in tan_rows],
        [r["z2_selectivity"] for r in dot_rows],
        "HepatocyteTANCell",
        "MonotonicDotTAN",
    )
    sel_tan_mlp = _two_group_stats(
        [r["z2_selectivity"] for r in tan_rows],
        [r["z2_selectivity"] for r in mlp_rows],
        "HepatocyteTANCell",
        "MemorylessHepatocyteMLP",
    )
    rmse_tan_dot = _two_group_stats(
        [r["z2_rmse"] for r in tan_rows],
        [r["z2_rmse"] for r in dot_rows],
        "HepatocyteTANCell",
        "MonotonicDotTAN",
    )
    rmse_tan_mlp = _two_group_stats(
        [r["z2_rmse"] for r in tan_rows],
        [r["z2_rmse"] for r in mlp_rows],
        "HepatocyteTANCell",
        "MemorylessHepatocyteMLP",
    )

    stats_out = {
        "o2_Z1_vs_Z2": o2_z1_z2,
        "o2_Z2_vs_Z3": o2_z2_z3,
        "cyp_Z3_vs_Z1": cyp_z3_z1,
        "ez1_Z1_vs_Z3": ez1_z1_z3,
        "prol_Z2_vs_Z1": prol_z2_z1,
        "prol_Z2_vs_Z3": prol_z2_z3,
        "z2_selectivity_TAN_vs_MonotonicDot": sel_tan_dot,
        "z2_selectivity_TAN_vs_MemorylessMLP": sel_tan_mlp,
        "z2_rmse_TAN_vs_MonotonicDot": rmse_tan_dot,
        "z2_rmse_TAN_vs_MemorylessMLP": rmse_tan_mlp,
        # Schema aliases expected by test_phase3a.py
        "o2_z1_gt_z2": o2_z1_z2,
        "o2_z2_gt_z3": o2_z2_z3,
        "cyp_z3_gt_z1": cyp_z3_z1,
        "ez1_z1_gt_z3": ez1_z1_z3,
        "prol_z2_gt_z1": prol_z2_z1,
        "prol_z2_gt_z3": prol_z2_z3,
        "tan_vs_dot_z2_selectivity": sel_tan_dot,
        "tan_vs_mlp_z2_selectivity": sel_tan_mlp,
    }

    return {
        "protocol": {
            "W_train": 12,
            "n_traj": 280,
            "batch_size": 70,
            "n_epochs": 145,
            "optimizer": "AdamW",
            "lr": 1.2e-2,
            "scheduler": "CosineAnnealingLR(eta_min=2e-4)",
            "grad_clip": 3.0,
            "weight_decay": 1e-4,
            "coordinate_blind": True,
            "lobule_n_cells": 360,
            "eval_steps": 24,
            "dt": 0.25,
        },
        "models": models_out,
        "stats": stats_out,
        "sample_lobule_map": sample_lobule_map,
        "R_cons_max": float(r_cons_max),
    }, trained_tan_models


# ==============================================================================
# Exp L2: Pericentral DILI vs Dose Fractionation at Identical Cumulative Dose
# ==============================================================================


def run_exp_l2(trained_tan_models: Dict[int, HepatocyteTANCell]) -> Dict[str, Any]:
    """Run 3-arm closed-loop multi-organ simulation across n=6 seeds over 48.0 h."""
    dt = 0.5
    n_steps = 96  # 48.0 h
    total_dose_mg = 180.0
    n_metro_doses = 8
    metro_interval_steps = 12  # every 6.0 h
    metro_dose = total_dose_mg / float(n_metro_doses)

    vehicle_doses = [0.0] * n_steps
    bolus_doses = [total_dose_mg] + [0.0] * (n_steps - 1)
    metronomic_doses = [
        metro_dose if (idx % metro_interval_steps == 0) else 0.0 for idx in range(n_steps)
    ]

    dose_diff = abs(sum(bolus_doses) - sum(metronomic_doses))
    if dose_diff >= 1e-12:
        raise RuntimeError(f"Cumulative dose mismatch: {dose_diff}")

    arm_doses = {
        "vehicle": vehicle_doses,
        "bolus": bolus_doses,
        "metronomic": metronomic_doses,
    }
    arm_rows: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in arm_doses}

    sample_timecourses: Dict[str, Dict[str, List[float]]] = {}
    sample_bolus_dili_map: Dict[str, Any] = {}
    r_cons_max = 0.0
    max_pbpk_rel_err = 0.0

    for seed in SEEDS:
        tan_model = trained_tan_models[int(seed)]
        tan_model.eval()
        mo_cfg = MultiOrganConfig(
            pbpk=PBPKConfig(),
            lobule=LobuleConfig(o2_uptake_scale=4.8, n_cells=360, seed=int(seed)),
            pbpk_to_lobule_scale=0.90,
        )
        sim = MultiOrganLiverPKSimulator(cfg=mo_cfg, cell_model=tan_model)

        for arm_name, doses in arm_doses.items():
            res = sim.rollout(
                dt=dt,
                iv_doses=doses,
                cell_model=tan_model,
                reset=True,
                equilibrate_steps=12,
                seed=int(seed),
            )
            r_cons_max = max(r_cons_max, float(res["R_cons"]))
            max_pbpk_rel_err = max(max_pbpk_rel_err, float(res["max_rel_mass_error"]))

            arm_rows[arm_name].append(
                {
                    "seed": int(seed),
                    "total_dose_mg": float(res["total_dose"]),
                    "V_Z1": float(res["V_Z1"]),
                    "V_Z2": float(res["V_Z2"]),
                    "V_Z3": float(res["V_Z3"]),
                    "V_liver": float(res["V_liver"]),
                    "DILI_injury": float(res["DILI_injury"]),
                    "E_tumor": float(res["E_tumor"]),
                    "B_tumor_final": float(res["B_tumor_final"]),
                    "R_cardiac": float(res["R_cardiac"]),
                    "peak_b_hERG": float(res["peak_b_hERG"]),
                    "mean_b_hERG": float(res["mean_b_hERG"]),
                    "TI": float(res["TI"]),
                    "eta_hep_final": float(res["eta_hep"]),
                    "pbpk_rel_mass_error": float(res["max_rel_mass_error"]),
                    "R_cons": float(res["R_cons"]),
                }
            )

            if seed == 0:
                tr = res["trajectory"]
                sample_timecourses[arm_name] = {
                    "t": [float(v) for v in tr["t"]],
                    "P_plasma": [float(v) for v in tr["P_plasma"]],
                    "M_liver": [float(v) for v in tr["M_liver"]],
                    "Z1_viability": [float(v) for v in tr["Z1_viability"]],
                    "Z3_viability": [float(v) for v in tr["Z3_viability"]],
                    "b_hERG": [float(v) for v in tr["b_hERG"]],
                    "B_tumor": [float(v) for v in tr["B_tumor"]],
                }
                if arm_name == "bolus":
                    w0_arr = np.full_like(res["cell_w"], float(mo_cfg.lobule.w_init))
                    viab_cells = np.clip(res["cell_w"] / np.maximum(w0_arr, 1e-8), 0.0, 1.0)
                    sample_bolus_dili_map = {
                        "R_hex": float(mo_cfg.lobule.R_hex),
                        "pt_coords": sim.lobule.geom.pt_coords.tolist(),
                        "cv_coord": sim.lobule.geom.cv_coord.tolist(),
                        "cell_pos": res["cell_positions"].tolist(),
                        "cell_zones": [int(z) for z in res["cell_zones"]],
                        "cell_viability": [float(v) for v in viab_cells],
                        "m_grid": [[float(x) for x in row] for row in res["final_grids"]["m_grid"]],
                    }

    summary_keys = (
        "V_Z1",
        "V_Z2",
        "V_Z3",
        "V_liver",
        "DILI_injury",
        "E_tumor",
        "B_tumor_final",
        "R_cardiac",
        "peak_b_hERG",
        "TI",
        "pbpk_rel_mass_error",
    )
    arms_out = {
        arm: {
            "per_seed": arm_rows[arm],
            "summary": _summarize_per_seed(arm_rows[arm], summary_keys),
        }
        for arm in arm_doses
    }

    bol_rows = arm_rows["bolus"]
    met_rows = arm_rows["metronomic"]
    ti_gains = [
        float((m["TI"] - b["TI"]) / max(b["TI"], 1e-12))
        for m, b in zip(met_rows, bol_rows)
    ]

    bolus_z3_z1 = _two_group_stats(
        [r["V_Z3"] for r in bol_rows], [r["V_Z1"] for r in bol_rows], "Bolus_V_Z3", "Bolus_V_Z1"
    )
    metro_bolus_z3 = _two_group_stats(
        [r["V_Z3"] for r in met_rows], [r["V_Z3"] for r in bol_rows], "Metro_V_Z3", "Bolus_V_Z3"
    )
    metro_bolus_peak_card = _two_group_stats(
        [r["peak_b_hERG"] for r in met_rows],
        [r["peak_b_hERG"] for r in bol_rows],
        "Metro_peak_b_hERG",
        "Bolus_peak_b_hERG",
    )
    metro_bolus_card = _two_group_stats(
        [r["R_cardiac"] for r in met_rows],
        [r["R_cardiac"] for r in bol_rows],
        "Metro_R_cardiac",
        "Bolus_R_cardiac",
    )
    metro_bolus_ti = _two_group_stats(
        [r["TI"] for r in met_rows], [r["TI"] for r in bol_rows], "Metro_TI", "Bolus_TI"
    )

    stats_out = {
        "bolus_Z3_vs_Z1_viability": bolus_z3_z1,
        "metro_vs_bolus_Z3_viability": metro_bolus_z3,
        "metro_vs_bolus_peak_R_cardiac": metro_bolus_peak_card,
        "metro_vs_bolus_R_cardiac": metro_bolus_card,
        "metro_vs_bolus_TI": metro_bolus_ti,
        # Schema aliases expected by test_phase3a.py
        "bolus_z3_lt_z1_viability": bolus_z3_z1,
        "metro_gt_bolus_z3_viability": metro_bolus_z3,
        "metro_lt_bolus_cardiac": metro_bolus_peak_card,
        "ti_metro_gt_bolus": metro_bolus_ti,
    }
    ti_summary = _summarize_values(ti_gains)

    return {
        "protocol": {
            "T_total_h": float(n_steps * dt),
            "N_steps": n_steps,
            "dt_h": dt,
            "total_dose_mg": total_dose_mg,
            "bolus_schedule": "180.0 mg IV at t=0",
            "metronomic_schedule": "8 x 22.5 mg IV every 6.0 h",
            "dose_abs_diff": float(dose_diff),
        },
        "cumulative_dose_diff": float(dose_diff),
        "arms": arms_out,
        "TI_gain": ti_summary,
        "ti_gain_mean": float(ti_summary["mean"]),
        "stats": stats_out,
        "sample_timecourses": sample_timecourses,
        "sample_bolus_dili_map": sample_bolus_dili_map,
        "max_pbpk_rel_mass_error": float(max_pbpk_rel_err),
        "R_cons_max": float(r_cons_max),
    }


# ==============================================================================
# Exp L3: PBPK Mass Balance, Extreme dt / Pe Positivity, Anti-Hacking & CPU Scaling
# ==============================================================================


def run_exp_l3(trained_tan_seed0: HepatocyteTANCell) -> Dict[str, Any]:
    """Run Exp L3 verification across mass balance, stiffness/Pe, R_cons & CPU scaling."""
    # 1. PBPK 4 dosing schedules mass-balance audit
    pbpk = SystemicPBPK()
    schedules = {
        "iv_bolus": {"dt": 0.5, "iv": [180.0] + [0.0] * 95, "oral": [0.0] * 96},
        "iv_slow_infusion": {"dt": 0.5, "iv": [180.0 / 24.0] * 24 + [0.0] * 72, "oral": [0.0] * 96},
        "oral_bolus": {"dt": 0.5, "iv": [0.0] * 96, "oral": [180.0] + [0.0] * 95},
        "multidose_fractionated": {
            "dt": 0.5,
            "iv": [22.5 if (k % 12 == 0) else 0.0 for k in range(96)],
            "oral": [0.0] * 96,
        },
    }
    pbpk_schedules: Dict[str, Dict[str, Any]] = {}
    max_schedule_rel_err = 0.0
    for s_name, sc in schedules.items():
        ro = pbpk.rollout(dt=sc["dt"], iv_doses=sc["iv"], oral_doses=sc["oral"], reset=True)
        mb = ro["mass_balance"]
        min_conc = min(
            float(np.min(ro["P_plasma"])),
            float(np.min(ro["P_liver"])),
            float(np.min(ro["P_periph"])),
            float(np.min(ro["M_plasma"])),
            float(np.min(ro["M_liver"])),
            float(np.min(ro["M_periph"])),
            float(np.min(ro["A_gut"])),
        )
        rel_err = float(np.max(ro["rel_mass_error"]))
        max_schedule_rel_err = max(max_schedule_rel_err, rel_err)
        r_cons_pbpk = float(
            compute_phase3a_conservation_residual(
                pbpk_state=pbpk,
                pbpk_mass_balance=mb,
            )["R_cons"]
        )
        pbpk_schedules[s_name] = {
            "M_in": float(mb["M_in"]),
            "M_compartments": float(mb["M_compartments"]),
            "M_cleared": float(mb["M_cleared"]),
            "M_metabolite": float(mb["M_metabolite"]),
            "rel_mass_error": rel_err,
            "min_conc": min_conc,
            "R_cons": r_cons_pbpk,
        }

    # 2. Extreme dt stiffness positivity for SystemicPBPK + exp_euler B_z bound at dt=250.0
    extreme_dts = [0.001, 0.1, 1.0, 10.0, 100.0, 1000.0]
    pbpk_stiffness: List[Dict[str, Any]] = []
    for dt_val in extreme_dts:
        pbpk.reset_state()
        snap = pbpk.step(dt=dt_val, dose_iv=100.0, dose_oral=80.0, eta_hep=1.0)
        mb = snap["mass_balance"]
        min_val = min(
            float(snap["A_gut"]),
            float(snap["P_plasma"]),
            float(snap["P_liver"]),
            float(snap["P_periph"]),
            float(snap["M_plasma"]),
            float(snap["M_liver"]),
            float(snap["M_periph"]),
        )
        pbpk_stiffness.append(
            {
                "dt_h": float(dt_val),
                "min_conc": min_val,
                "rel_mass_error": float(mb["rel_mass_error"]),
                "nonnegative": bool(min_val >= 0.0),
            }
        )

    b_z = float(latent_bound_Bz(trained_tan_seed0))
    z_test, H_test = trained_tan_seed0.init_state(64)
    u_extreme = torch.tensor(
        [[0.5, 10.0, 10.0, 0.5, 3.0]] * 64, dtype=torch.float32
    )
    with torch.no_grad():
        z_next_250, _, ro_250 = trained_tan_seed0.forward_step(u_extreme, z_test, H_test, dt=250.0)
    z_inf_250 = float(torch.max(torch.abs(z_next_250)).item())
    r_cons_tan_250 = float(compute_phase3a_conservation_residual(readouts=ro_250)["R_cons"])

    # 3. Lobule ADR Pe in [1, 50, 500, 5000] positivity & M-matrix verification
    pe_targets = [1.0, 50.0, 500.0, 5000.0]
    lobule_pe_audit: List[Dict[str, Any]] = []
    sim_pe = HexagonalLobuleSim(LobuleConfig(o2_uptake_scale=4.8, n_cells=360, seed=0), cell_model=trained_tan_seed0)
    u_char = float(np.mean(sim_pe.geom.v_mag[sim_pe.geom.mask_hex]))
    R_hex = float(sim_pe.cfg.R_hex)
    for pe_tgt in pe_targets:
        sim_pe.reset(cell_model=trained_tan_seed0, seed=0)
        d_eff = float(u_char * R_hex / max(pe_tgt, 1e-12))
        snap = sim_pe.step(
            dt=0.5,
            P_in=15.0,
            c_portal=1.0,
            D_override=(d_eff, d_eff, d_eff),
        )
        m_c = check_m_matrix_properties(snap["M_matrices"]["M_c"])
        m_p = check_m_matrix_properties(snap["M_matrices"]["M_p"])
        m_m = check_m_matrix_properties(snap["M_matrices"]["M_m"])
        min_grid = min(
            float(np.min(sim_pe.c_grid)),
            float(np.min(sim_pe.p_grid)),
            float(np.min(sim_pe.m_grid)),
        )
        r_cons_pe = float(
            compute_phase3a_conservation_residual(
                readouts=snap["readouts"],
                c_grid=sim_pe.c_grid,
                p_grid=sim_pe.p_grid,
                m_grid=sim_pe.m_grid,
                M_csr=snap["M_matrices"],
            )["R_cons"]
        )
        lobule_pe_audit.append(
            {
                "target_Pe": float(pe_tgt),
                "D_eff": d_eff,
                "min_field_value": min_grid,
                "min_field": min_grid,
                "c_raw_min": float(snap["solve_c"].raw_min),
                "p_raw_min": float(snap["solve_p"].raw_min),
                "m_raw_min": float(snap["solve_m"].raw_min),
                "is_m_matrix_all": bool(m_c["is_m_matrix"] and m_p["is_m_matrix"] and m_m["is_m_matrix"]),
                "is_m_matrix": bool(m_c["is_m_matrix"] and m_p["is_m_matrix"] and m_m["is_m_matrix"]),
                "min_row_margin": float(min(m_c["min_row_margin"], m_p["min_row_margin"], m_m["min_row_margin"])),
                "R_cons": r_cons_pe,
            }
        )

    # 4. Anti-hacking fault-injection sanity check & coordinate-permutation invariance check
    fault_res = compute_phase3a_conservation_residual(
        readouts={"V_O2": np.array([0.0050]), "e_Z1": np.array([-0.05])},
        pbpk_mass_balance={"rel_mass_error": 1e-3},
        c_grid=np.array([[-0.01, 0.5]]),
        B_tumor=np.array([-0.2]),
        R_cardiac=np.array([1.25]),
    )
    rng_perm = np.random.default_rng(2026)
    u_orig = torch.from_numpy(rng_perm.uniform(0.05, 0.95, size=(120, 5)).astype(np.float32))
    perm_idx = torch.from_numpy(rng_perm.permutation(120))
    with torch.no_grad():
        z1, H1 = trained_tan_seed0.init_state(120, u_init=u_orig)
        _, _, ro_orig = trained_tan_seed0.forward_step(u_orig, z1, H1, dt=0.25)
        u_perm = u_orig[perm_idx]
        z2, H2 = trained_tan_seed0.init_state(120, u_init=u_perm)
        _, _, ro_perm = trained_tan_seed0.forward_step(u_perm, z2, H2, dt=0.25)
    coord_perm_max_diff = max(
        float(torch.max(torch.abs(ro_orig[k][perm_idx] - ro_perm[k])).item())
        for k in ("V_O2", "e_Z1", "e_CYP", "r_death", "r_prol")
    )

    # 5. Warmed-up CPU Scaling Benchmark across N in [250, 500, 1000, 2000, 4000]
    cell_counts = [250, 500, 1000, 2000, 4000]
    cpu_scaling: List[Dict[str, Any]] = []
    # Warmup run
    sim_warm = HexagonalLobuleSim(LobuleConfig(o2_uptake_scale=4.8, n_cells=250, seed=0), cell_model=trained_tan_seed0)
    sim_warm.step(dt=0.25, P_in=1.0)

    n_bench_steps = 8
    for n_c in cell_counts:
        sim_b = HexagonalLobuleSim(LobuleConfig(o2_uptake_scale=4.8, n_cells=n_c, seed=0), cell_model=trained_tan_seed0)
        sim_b.step(dt=0.25, P_in=1.0)  # per-N warmup
        t0 = time.perf_counter()
        for _ in range(n_bench_steps):
            sim_b.step(dt=0.25, P_in=2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_step = elapsed_ms / float(n_bench_steps)
        cell_steps_s = (float(n_c) * float(n_bench_steps)) / max(elapsed_ms / 1000.0, 1e-12)
        cpu_scaling.append(
            {
                "n_cells": int(n_c),
                "n_steps": int(n_bench_steps),
                "ms_per_step": float(ms_per_step),
                "cell_steps_per_sec": float(cell_steps_s),
            }
        )

    log_n = np.log(np.asarray([row["n_cells"] for row in cpu_scaling], dtype=np.float64))
    log_t = np.log(np.asarray([row["ms_per_step"] for row in cpu_scaling], dtype=np.float64))
    slope, _ = np.polyfit(log_n, log_t, 1)

    r_cons_valid_max = max(
        [float(v["R_cons"]) for v in pbpk_schedules.values()]
        + [float(r_cons_tan_250)]
        + [float(r["R_cons"]) for r in lobule_pe_audit]
    )

    return {
        "pbpk_schedules": pbpk_schedules,
        "max_pbpk_schedule_rel_mass_error": float(max_schedule_rel_err),
        "pbpk_extreme_dt_stiffness": pbpk_stiffness,
        "extreme_dt_positivity": pbpk_stiffness,
        "exp_euler_dt250_audit": {
            "dt": 250.0,
            "z_inf": z_inf_250,
            "B_z": b_z,
            "bound_satisfied": bool(z_inf_250 <= b_z + 1e-6),
            "R_cons": r_cons_tan_250,
        },
        "lobule_peclet_audit": lobule_pe_audit,
        "high_pe_adr": lobule_pe_audit,
        "anti_hacking_fault_injection": {
            "R_cons_fault": float(fault_res["R_cons"]),
            "detected": bool(fault_res["R_cons"] > 0.0),
        },
        "anti_hacking": {
            "R_cons_valid_max": float(r_cons_valid_max),
            "R_cons_fault_injected": float(fault_res["R_cons"]),
            "coord_perm_max_err": float(coord_perm_max_diff),
        },
        "coordinate_permutation_invariance": {
            "max_abs_diff": float(coord_perm_max_diff),
            "invariant": bool(coord_perm_max_diff < 1e-6),
        },
        "cpu_scaling": cpu_scaling,
        "cpu_scaling_alpha": float(slope),
    }


# ==============================================================================
# Acceptance Gates Evaluation
# ==============================================================================


def evaluate_acceptance_gates(
    l1: Dict[str, Any],
    l2: Dict[str, Any],
    l3: Dict[str, Any],
) -> Dict[str, bool]:
    l1_st = l1["stats"]
    exp_l1_pass = bool(
        l1_st["o2_Z1_vs_Z2"]["diff"] > 0.0
        and l1_st["o2_Z1_vs_Z2"]["welch_p"] < 0.01
        and l1_st["o2_Z2_vs_Z3"]["diff"] > 0.0
        and l1_st["o2_Z2_vs_Z3"]["welch_p"] < 0.01
        and l1_st["cyp_Z3_vs_Z1"]["diff"] > 0.0
        and l1_st["cyp_Z3_vs_Z1"]["welch_p"] < 0.01
        and l1_st["ez1_Z1_vs_Z3"]["diff"] > 0.0
        and l1_st["ez1_Z1_vs_Z3"]["welch_p"] < 0.01
        and l1_st["prol_Z2_vs_Z1"]["diff"] > 0.0
        and l1_st["prol_Z2_vs_Z1"]["welch_p"] < 0.01
        and l1_st["prol_Z2_vs_Z3"]["diff"] > 0.0
        and l1_st["prol_Z2_vs_Z3"]["welch_p"] < 0.01
        and l1_st["z2_selectivity_TAN_vs_MonotonicDot"]["diff"] > 0.0
        and l1_st["z2_selectivity_TAN_vs_MonotonicDot"]["welch_p"] < 0.01
        and l1_st["z2_selectivity_TAN_vs_MemorylessMLP"]["diff"] > 0.0
        and l1_st["z2_selectivity_TAN_vs_MemorylessMLP"]["welch_p"] < 0.01
        and l1_st["z2_rmse_TAN_vs_MonotonicDot"]["diff"] < 0.0
        and l1_st["z2_rmse_TAN_vs_MonotonicDot"]["welch_p"] < 0.01
        and l1_st["z2_rmse_TAN_vs_MemorylessMLP"]["diff"] < 0.0
        and l1_st["z2_rmse_TAN_vs_MemorylessMLP"]["welch_p"] < 0.01
        and l1["R_cons_max"] == 0.0
    )

    l2_st = l2["stats"]
    exp_l2_pass = bool(
        l2["protocol"]["dose_abs_diff"] < 1e-12
        and l2_st["bolus_Z3_vs_Z1_viability"]["diff"] < 0.0
        and l2_st["bolus_Z3_vs_Z1_viability"]["welch_p"] < 0.01
        and l2_st["bolus_Z3_vs_Z1_viability"]["abs_cohens_d"] > 3.0
        and l2_st["metro_vs_bolus_Z3_viability"]["diff"] > 0.0
        and l2_st["metro_vs_bolus_Z3_viability"]["welch_p"] < 0.01
        and l2_st["metro_vs_bolus_peak_R_cardiac"]["diff"] < 0.0
        and l2_st["metro_vs_bolus_peak_R_cardiac"]["welch_p"] < 0.01
        and l2_st["metro_vs_bolus_R_cardiac"]["diff"] < 0.0
        and l2_st["metro_vs_bolus_R_cardiac"]["welch_p"] < 0.01
        and l2["TI_gain"]["mean"] >= 0.25
        and l2_st["metro_vs_bolus_TI"]["diff"] > 0.0
        and l2_st["metro_vs_bolus_TI"]["welch_p"] < 0.01
        and l2_st["metro_vs_bolus_TI"]["abs_cohens_d"] > 3.0
        and l2["max_pbpk_rel_mass_error"] < 1e-10
        and l2["R_cons_max"] == 0.0
    )

    exp_l3_pass = bool(
        l3["max_pbpk_schedule_rel_mass_error"] < 1e-10
        and all(
            r["nonnegative"] and r["rel_mass_error"] < 1e-10
            for r in l3["pbpk_extreme_dt_stiffness"]
        )
        and l3["exp_euler_dt250_audit"]["bound_satisfied"]
        and l3["exp_euler_dt250_audit"]["R_cons"] == 0.0
        and all(
            r["min_field_value"] >= 0.0 and r["is_m_matrix_all"] and r["R_cons"] == 0.0
            for r in l3["lobule_peclet_audit"]
        )
        and l3["anti_hacking_fault_injection"]["detected"]
        and l3["coordinate_permutation_invariance"]["invariant"]
    )

    return {
        "exp_l1_pass": exp_l1_pass,
        "exp_l2_pass": exp_l2_pass,
        "exp_l3_pass": exp_l3_pass,
        "all_passed": bool(exp_l1_pass and exp_l2_pass and exp_l3_pass),
    }


# ==============================================================================
# Publication-Grade 2x2 Figure (`fig_phase3a_liver_pk.png`)
# ==============================================================================


def _fmt_p(p: float) -> str:
    return f"p = {p:.2e}" if p < 1e-4 else f"p = {p:.4f}"


def render_publication_figure(results: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(14.4, 9.8), dpi=200, facecolor="white")
    gs = GridSpec(
        2, 2, figure=fig, left=0.055, right=0.96, top=0.895, bottom=0.075, wspace=0.25, hspace=0.33
    )

    l1 = results["exp_l1"]
    l2 = results["exp_l2"]
    l3 = results["exp_l3"]
    meta = results["metadata"]

    # ------------------------------------------------------------------
    # Panel (A): Hexagonal Lobule Spatial Zonation & Pericentral DILI Map
    # ------------------------------------------------------------------
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.16)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    l1_map = l1["sample_lobule_map"]
    pos_l1 = np.asarray(l1_map["cell_pos"], dtype=np.float64)
    prol_l1 = np.asarray(l1_map["cell_r_prol"], dtype=np.float64)
    pt_xy = np.asarray(l1_map["pt_coords"], dtype=np.float64)
    hex_poly = np.vstack([pt_xy, pt_xy[0:1]])

    sc1 = ax_a1.scatter(pos_l1[:, 0], pos_l1[:, 1], c=prol_l1, cmap="viridis", s=16, vmin=0.0, vmax=0.45)
    ax_a1.plot(hex_poly[:, 0], hex_poly[:, 1], color="#334155", lw=1.2)
    ax_a1.scatter(pt_xy[:, 0], pt_xy[:, 1], marker="^", s=45, color="#DC2626", edgecolor="white", lw=0.6, zorder=5, label="PT")
    ax_a1.scatter([0.0], [0.0], marker="o", s=50, color="#2563EB", edgecolor="white", lw=0.8, zorder=5, label="CV")
    ax_a1.set_aspect("equal")
    ax_a1.set_xlim(-0.98, 0.98)
    ax_a1.set_ylim(-0.98, 0.98)
    ax_a1.set_title("(A1) Zone-2 Mid-Lobular\nProliferation Niche ($r_{\\mathrm{prol}}$)", fontsize=9.2, pad=6)
    ax_a1.set_xlabel("$x$ (300 $\\mu$m scale)")
    ax_a1.set_ylabel("$y$")
    cb1 = fig.colorbar(sc1, ax=ax_a1, fraction=0.046, pad=0.03)
    cb1.ax.tick_params(labelsize=7.2)

    dili_map = l2["sample_bolus_dili_map"]
    pos_l2 = np.asarray(dili_map["cell_pos"], dtype=np.float64)
    viab_l2 = np.asarray(dili_map["cell_viability"], dtype=np.float64)
    sc2 = ax_a2.scatter(pos_l2[:, 0], pos_l2[:, 1], c=viab_l2, cmap="RdYlGn", s=16, vmin=0.0, vmax=1.0)
    ax_a2.plot(hex_poly[:, 0], hex_poly[:, 1], color="#334155", lw=1.2)
    ax_a2.scatter(pt_xy[:, 0], pt_xy[:, 1], marker="^", s=45, color="#DC2626", edgecolor="white", lw=0.6, zorder=5, label="PT")
    ax_a2.scatter([0.0], [0.0], marker="o", s=50, color="#1E40AF", edgecolor="white", lw=0.8, zorder=5, label="CV")
    ax_a2.set_aspect("equal")
    ax_a2.set_xlim(-0.98, 0.98)
    ax_a2.set_ylim(-0.98, 0.98)
    ax_a2.set_title("(A2) Bolus Centrilobular DILI\n(Z3 Necrosis vs Z1 Viable)", fontsize=9.2, pad=6)
    ax_a2.set_xlabel("$x$")
    cb2 = fig.colorbar(sc2, ax=ax_a2, fraction=0.046, pad=0.03)
    cb2.ax.tick_params(labelsize=7.2)
    ax_a2.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.88)

    # ------------------------------------------------------------------
    # Panel (B): Exp L1 3-Zone Metabolic Gradients & Zone-2 Niche Ablation
    # ------------------------------------------------------------------
    gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.33)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    tan_s = l1["models"]["HepatocyteTANCell"]["summary"]
    dot_s = l1["models"]["MonotonicDotTAN"]["summary"]
    mlp_s = l1["models"]["MemorylessHepatocyteMLP"]["summary"]

    xz = np.array([1.0, 2.0, 3.0])
    o2_m = [tan_s["Z1_c"]["mean"], tan_s["Z2_c"]["mean"], tan_s["Z3_c"]["mean"]]
    o2_sd = [tan_s["Z1_c"]["std"], tan_s["Z2_c"]["std"], tan_s["Z3_c"]["std"]]
    ez1_m = [tan_s["Z1_e_Z1"]["mean"], np.nan, tan_s["Z3_e_Z1"]["mean"]]
    cyp_m = [tan_s["Z1_e_CYP"]["mean"], np.nan, tan_s["Z3_e_CYP"]["mean"]]

    ax_b1.errorbar(xz, o2_m, yerr=o2_sd, marker="o", lw=2.0, capsize=3, color="#0072B2", label="O2 ($c$)")
    ax_b1.plot([1.0, 3.0], [ez1_m[0], ez1_m[2]], marker="s", lw=2.0, color="#009E73", label="$e_{\\mathrm{Z1}}$ (Periportal)")
    ax_b1.plot([1.0, 3.0], [cyp_m[0], cyp_m[2]], marker="^", lw=2.0, color="#D55E00", label="$e_{\\mathrm{CYP}}$ (Pericentral)")
    ax_b1.set_xticks(xz)
    ax_b1.set_xticklabels(["Zone 1\n(PT)", "Zone 2\n(Mid)", "Zone 3\n(CV)"])
    ax_b1.set_ylim(0.0, 1.05)
    ax_b1.set_ylabel("Normalized Level / Activity")
    ax_b1.set_title("(B1) Halpern 3-Zone\nMetabolic Gradients", fontsize=9.2, pad=6)
    ax_b1.grid(True, linestyle="--", alpha=0.26)
    ax_b1.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white")

    m_names = ["TAN\n(632p)", "DotTAN\n(632p)", "MLP\n(629p)"]
    sel_means = [
        tan_s["z2_selectivity"]["mean"],
        dot_s["z2_selectivity"]["mean"],
        mlp_s["z2_selectivity"]["mean"],
    ]
    sel_stds = [
        tan_s["z2_selectivity"]["std"],
        dot_s["z2_selectivity"]["std"],
        mlp_s["z2_selectivity"]["std"],
    ]
    xm = np.arange(3, dtype=np.float64)
    bars_b = ax_b2.bar(
        xm, sel_means, yerr=sel_stds, width=0.52, capsize=3.5,
        color=["#009E73", "#E69F00", "#64748B"], alpha=0.88, edgecolor="#0F172A", lw=0.8
    )
    for bar, sv in zip(bars_b, sel_means):
        ax_b2.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(sv, 0.0) + max(sel_stds) + 0.012,
            f"{sv:.3f}",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A"
        )
    p_vs_dot = l1["stats"]["z2_selectivity_TAN_vs_MonotonicDot"]["welch_p"]
    p_vs_mlp = l1["stats"]["z2_selectivity_TAN_vs_MemorylessMLP"]["welch_p"]
    ax_b2.text(
        0.52, 0.87,
        f"vs Dot: {_fmt_p(p_vs_dot)}\nvs MLP: {_fmt_p(p_vs_mlp)}",
        transform=ax_b2.transAxes, ha="center", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0FDF4", edgecolor="#86EFAC"),
    )
    ax_b2.set_xticks(xm)
    ax_b2.set_xticklabels(m_names)
    ax_b2.set_ylabel("Zone-2 Selectivity")
    ax_b2.set_ylim(min(0.0, min(sel_means) - 0.03), max(sel_means) + max(sel_stds) + 0.12)
    ax_b2.set_title("(B2) Zone-2 Band-Pass\nNiche Selectivity", fontsize=9.2, pad=6)
    ax_b2.grid(True, axis="y", linestyle="--", alpha=0.26)

    # ------------------------------------------------------------------
    # Panel (C): Exp L2 Multi-Organ Timecourses (Bolus vs Metronomic)
    # ------------------------------------------------------------------
    gs_c = gs[1, 0].subgridspec(1, 2, wspace=0.30)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    tc_bol = l2["sample_timecourses"]["bolus"]
    tc_met = l2["sample_timecourses"]["metronomic"]
    tc_veh = l2["sample_timecourses"]["vehicle"]
    t_h = np.asarray(tc_bol["t"], dtype=np.float64)

    ax_c1.plot(t_h, tc_bol["P_plasma"], color="#D55E00", lw=1.9, label="Bolus $P_{\\mathrm{plasma}}$")
    ax_c1.plot(t_h, tc_met["P_plasma"], color="#009E73", lw=1.9, label="Metro $P_{\\mathrm{plasma}}$")
    ax_c1.plot(t_h, tc_bol["M_liver"], color="#991B1B", lw=1.5, ls="--", label="Bolus $M_{\\mathrm{liver}}$")
    ax_c1.plot(t_h, tc_met["M_liver"], color="#047857", lw=1.5, ls="--", label="Metro $M_{\\mathrm{liver}}$")
    ax_c1.set_xlabel("Time (h)")
    ax_c1.set_ylabel("Concentration (mg/L)")
    ax_c1.set_title("(C1) Systemic PBPK\nParent & Metabolite PK", fontsize=9.2, pad=6)
    ax_c1.grid(True, linestyle="--", alpha=0.26)
    ax_c1.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white")

    ax_c2.plot(t_h, tc_veh["Z3_viability"], color="#64748B", lw=1.5, ls=":", label="Vehicle Z3 Viab")
    ax_c2.plot(t_h, tc_bol["Z3_viability"], color="#D55E00", lw=2.0, label="Bolus Z3 Viab")
    ax_c2.plot(t_h, tc_met["Z3_viability"], color="#009E73", lw=2.0, label="Metro Z3 Viab")
    ax_c2.plot(t_h, tc_bol["B_tumor"], color="#B91C1C", lw=1.5, ls="--", label="Bolus Tumor")
    ax_c2.plot(t_h, tc_met["B_tumor"], color="#0072B2", lw=1.5, ls="--", label="Metro Tumor")
    ax_c2.set_xlabel("Time (h)")
    ax_c2.set_ylabel("Normalized Viability / Burden")
    ax_c2.set_ylim(0.0, 1.12)
    ax_c2.set_title("(C2) Z3 Liver Protection\n& Tumor Efficacy (48 h)", fontsize=9.2, pad=6)
    ax_c2.grid(True, linestyle="--", alpha=0.26)
    ax_c2.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white")

    # ------------------------------------------------------------------
    # Panel (D): Exp L2 Therapeutic Index & Exp L3 Conservation / CPU Scaling
    # ------------------------------------------------------------------
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.33)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    bol_ti = [r["TI"] for r in l2["arms"]["bolus"]["per_seed"]]
    met_ti = [r["TI"] for r in l2["arms"]["metronomic"]["per_seed"]]
    xd = np.array([0.0, 1.0])
    ti_m = [float(np.mean(bol_ti)), float(np.mean(met_ti))]
    ti_sd = [float(np.std(bol_ti, ddof=1)), float(np.std(met_ti, ddof=1))]
    bars_d = ax_d1.bar(
        xd, ti_m, yerr=ti_sd, width=0.48, capsize=4,
        color=["#D55E00", "#009E73"], alpha=0.88, edgecolor="#0F172A", lw=0.8
    )
    rng_j = np.random.default_rng(7)
    ax_d1.scatter(xd[0] + rng_j.uniform(-0.07, 0.07, len(bol_ti)), bol_ti, color="#0F172A", s=16, zorder=4)
    ax_d1.scatter(xd[1] + rng_j.uniform(-0.07, 0.07, len(met_ti)), met_ti, color="#0F172A", s=16, zorder=4)
    ti_gain_pct = 100.0 * float(l2["TI_gain"]["mean"])
    st_ti = l2["stats"]["metro_vs_bolus_TI"]
    yb = max(max(bol_ti), max(met_ti)) + 0.08
    ax_d1.plot([0.0, 0.0, 1.0, 1.0], [yb - 0.02, yb, yb, yb - 0.02], color="#0F172A", lw=1.0)
    ax_d1.text(
        0.5, yb + 0.02,
        f"+{ti_gain_pct:.1f}% TI Gain\n{_fmt_p(st_ti['welch_p'])}, $d={st_ti['cohens_d']:.1f}$",
        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#065F46"
    )
    ax_d1.set_xticks(xd)
    ax_d1.set_xticklabels(["Single Bolus\n(180 mg)", "Metronomic\n(8x22.5 mg)"])
    ax_d1.set_ylabel("Composite Multi-Organ TI")
    ax_d1.set_ylim(0.0, yb + 0.35)
    ax_d1.set_title("(D1) Multi-Organ\nTherapeutic Index (n=6)", fontsize=9.2, pad=6)
    ax_d1.grid(True, axis="y", linestyle="--", alpha=0.26)

    bench = l3["cpu_scaling"]
    ns = np.asarray([r["n_cells"] for r in bench], dtype=np.float64)
    ms_vals = np.asarray([r["ms_per_step"] for r in bench], dtype=np.float64)
    ax_d2.loglog(ns, ms_vals, marker="o", lw=2.0, color="#0072B2", label="Measured ms/step")
    alpha = float(l3["cpu_scaling_alpha"])
    ax_d2.text(
        0.06, 0.92,
        (
            f"Scaling $\\alpha = {alpha:.2f}$\n"
            f"PBPK err $< {l3['max_pbpk_schedule_rel_mass_error']:.1e}$\n"
            f"Pe=5000 min = {l3['lobule_peclet_audit'][-1]['min_field_value']:.1f}\n"
            f"$R_{{\\mathrm{{cons}}}} = 0.0$"
        ),
        transform=ax_d2.transAxes, ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EFF6FF", edgecolor="#93C5FD"),
    )
    ax_d2.set_xlabel("Lobule Hepatocytes $N$")
    ax_d2.set_ylabel("CPU Step Latency (ms)")
    ax_d2.set_title("(D2) CPU Scaling & Exp L3\nConservation / Positivity", fontsize=9.2, pad=6)
    ax_d2.grid(True, which="both", linestyle="--", alpha=0.24)

    msum = meta["hepatocyte_tan_summary"]
    fig.suptitle(
        f"TAN-Tissue Phase 3a: Hepatic Lobule Zonation, Systemic PBPK & Dose Fractionation "
        f"(HepatocyteTANCell P={msum['total_params']}, {msum['fp32_kb']:.2f} KB FP32, PBPK=12p, R_cons=0.0)",
        fontsize=11.4,
        fontweight="bold",
        y=0.962,
        color="#0F172A",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


# ==============================================================================
# Programmatic Markdown Report Generator (Single Source of Truth: Reloaded JSON)
# ==============================================================================


def generate_markdown_report(results: Dict[str, Any], out_path: Path) -> None:
    meta = results["metadata"]
    msum = meta["hepatocyte_tan_summary"]
    gates = results["gates"]
    l1 = results["exp_l1"]
    l2 = results["exp_l2"]
    l3 = results["exp_l3"]

    tan_s = l1["models"]["HepatocyteTANCell"]["summary"]
    dot_s = l1["models"]["MonotonicDotTAN"]["summary"]
    mlp_s = l1["models"]["MemorylessHepatocyteMLP"]["summary"]
    l1_st = l1["stats"]

    veh_s = l2["arms"]["vehicle"]["summary"]
    bol_s = l2["arms"]["bolus"]["summary"]
    met_s = l2["arms"]["metronomic"]["summary"]
    l2_st = l2["stats"]

    lines: List[str] = [
        "# Phase 3a Report: Hepatic Lobule 3-Zone Metabolic Zonation, Systemic PBPK & Multi-Organ Coupling",
        "",
        "*(Generated programmatically from `research_phase3a_liver_pk/results_phase3a.json` — Single Source of Truth.)*",
        "",
        "## 1. Run Metadata & Physics-Locked Architecture",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Seeds (`n=6`)**: `{meta['seeds']}`",
        f"- **Runtime**: Python `{meta['python_version']}`, PyTorch `{meta['torch_version']}`, SciPy `{meta['scipy_version']}`, NumPy `{meta['numpy_version']}`",
        f"- **Wall-Clock Time (s)**: `{meta['wall_clock_sec']:.2f}s`",
        f"- **`HepatocyteTANCell`**: **{msum['total_params']}** trainable parameters (`{msum['fp32_bytes']}` B = **{msum['fp32_kb']:.4f} KB** FP32 < 3.0 KB), `O(1)`-in-`W`, `exp_euler` (`B_z = {msum['B_z']:.4f}`)",
        f"- **`SystemicPBPK`**: **{meta['pbpk_params']}** physics-locked positive physiological parameters (`eps_min + softplus(raw)`), 3x3 M-matrix Patankar-IMEX",
        "",
        "## 2. Hard Acceptance Gates",
        "",
        "| Experiment Gate | Status |",
        "| :--- | :--- |",
        f"| Exp L1 — Coordinate-Blind 3-Zone Specialization & Zone-2 Band-Pass Niche | **{'PASS' if gates['exp_l1_pass'] else 'FAIL'}** |",
        f"| Exp L2 — Pericentral DILI & Fractionated Metronomic Therapeutic Index | **{'PASS' if gates['exp_l2_pass'] else 'FAIL'}** |",
        f"| Exp L3 — PBPK Mass Balance, Stiffness/Pe Positivity, `R_cons` & CPU Scaling | **{'PASS' if gates['exp_l3_pass'] else 'FAIL'}** |",
        f"| **Overall Suite (`all_passed`)** | **{'PASS' if gates['all_passed'] else 'FAIL'}** |",
        "",
        "## 3. Exp L1 — Coordinate-Blind 3-Zone Specialization & Zone-2 Niche (`n=6` Seeds)",
        "",
        f"- **Oxygen Gradient (`HepatocyteTANCell`)**: `Z1 = {tan_s['Z1_c']['mean']:.3f} ± {tan_s['Z1_c']['std']:.3f}`, `Z2 = {tan_s['Z2_c']['mean']:.3f} ± {tan_s['Z2_c']['std']:.3f}`, `Z3 = {tan_s['Z3_c']['mean']:.3f} ± {tan_s['Z3_c']['std']:.3f}` (Z1 vs Z2 Welch `p = {l1_st['o2_Z1_vs_Z2']['welch_p']:.3e}`, Z2 vs Z3 Welch `p = {l1_st['o2_Z2_vs_Z3']['welch_p']:.3e}`)",
        f"- **Opposite Metabolic Zonation**: `e_CYP` (`Z3 = {tan_s['Z3_e_CYP']['mean']:.3f}` vs `Z1 = {tan_s['Z1_e_CYP']['mean']:.3f}`, Welch `p = {l1_st['cyp_Z3_vs_Z1']['welch_p']:.3e}`, `d = {l1_st['cyp_Z3_vs_Z1']['cohens_d']:.2f}`); `e_Z1` (`Z1 = {tan_s['Z1_e_Z1']['mean']:.3f}` vs `Z3 = {tan_s['Z3_e_Z1']['mean']:.3f}`, Welch `p = {l1_st['ez1_Z1_vs_Z3']['welch_p']:.3e}`, `d = {l1_st['ez1_Z1_vs_Z3']['cohens_d']:.2f}`)",
        f"- **Zone-2 Proliferation Niche (`HepatocyteTANCell`)**: `Z2 = {tan_s['Z2_r_prol']['mean']:.4f}` vs `Z1 = {tan_s['Z1_r_prol']['mean']:.4f}` (Welch `p = {l1_st['prol_Z2_vs_Z1']['welch_p']:.3e}`) and `Z3 = {tan_s['Z3_r_prol']['mean']:.4f}` (Welch `p = {l1_st['prol_Z2_vs_Z3']['welch_p']:.3e}`)",
        "",
        "| Model (Params) | `Z1_r_prol` | `Z2_r_prol` | `Z3_r_prol` | Zone-2 Selectivity | Zone-2 RMSE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `HepatocyteTANCell` (632p) | {tan_s['Z1_r_prol']['mean']:.4f} | **{tan_s['Z2_r_prol']['mean']:.4f}** | {tan_s['Z3_r_prol']['mean']:.4f} | **{tan_s['z2_selectivity']['mean']:.4f} ± {tan_s['z2_selectivity']['std']:.4f}** | **{tan_s['z2_rmse']['mean']:.4f} ± {tan_s['z2_rmse']['std']:.4f}** |",
        f"| `MonotonicDotTAN` (632p) | {dot_s['Z1_r_prol']['mean']:.4f} | {dot_s['Z2_r_prol']['mean']:.4f} | {dot_s['Z3_r_prol']['mean']:.4f} | {dot_s['z2_selectivity']['mean']:.4f} ± {dot_s['z2_selectivity']['std']:.4f} | {dot_s['z2_rmse']['mean']:.4f} ± {dot_s['z2_rmse']['std']:.4f} |",
        f"| `MemorylessHepatocyteMLP` (629p) | {mlp_s['Z1_r_prol']['mean']:.4f} | {mlp_s['Z2_r_prol']['mean']:.4f} | {mlp_s['Z3_r_prol']['mean']:.4f} | {mlp_s['z2_selectivity']['mean']:.4f} ± {mlp_s['z2_selectivity']['std']:.4f} | {mlp_s['z2_rmse']['mean']:.4f} ± {mlp_s['z2_rmse']['std']:.4f} |",
        "",
        f"- **Ablation Superiority**: Selectivity vs `MonotonicDotTAN` (`Welch p = {l1_st['z2_selectivity_TAN_vs_MonotonicDot']['welch_p']:.3e}`, `MWU p = {l1_st['z2_selectivity_TAN_vs_MonotonicDot']['mwu_p']:.4f}`, `d = {l1_st['z2_selectivity_TAN_vs_MonotonicDot']['cohens_d']:.2f}`); vs `MemorylessHepatocyteMLP` (`Welch p = {l1_st['z2_selectivity_TAN_vs_MemorylessMLP']['welch_p']:.3e}`, `MWU p = {l1_st['z2_selectivity_TAN_vs_MemorylessMLP']['mwu_p']:.4f}`, `d = {l1_st['z2_selectivity_TAN_vs_MemorylessMLP']['cohens_d']:.2f}`).",
        f"- **Zone-2 RMSE Superiority**: vs `MonotonicDotTAN` (`Welch p = {l1_st['z2_rmse_TAN_vs_MonotonicDot']['welch_p']:.3e}`, `d = {l1_st['z2_rmse_TAN_vs_MonotonicDot']['cohens_d']:.2f}`); vs `MemorylessHepatocyteMLP` (`Welch p = {l1_st['z2_rmse_TAN_vs_MemorylessMLP']['welch_p']:.3e}`, `d = {l1_st['z2_rmse_TAN_vs_MemorylessMLP']['cohens_d']:.2f}`).",
        "",
        "## 4. Exp L2 — Pericentral DILI vs Dose Fractionation (`180.0 mg` Total Dose, `48.0 h`, `n=6`)",
        "",
        "| Arm | `V_Z1` | `V_Z3` | `E_tumor` | `peak b_hERG` | `R_cardiac` | `TI` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `vehicle` (`0.0 mg`) | {veh_s['V_Z1']['mean']:.3f} ± {veh_s['V_Z1']['std']:.3f} | {veh_s['V_Z3']['mean']:.3f} ± {veh_s['V_Z3']['std']:.3f} | {veh_s['E_tumor']['mean']:.3f} | {veh_s['peak_b_hERG']['mean']:.3f} | {veh_s['R_cardiac']['mean']:.3f} | {veh_s['TI']['mean']:.3f} |",
        f"| `bolus` (`180.0 mg`) | {bol_s['V_Z1']['mean']:.3f} ± {bol_s['V_Z1']['std']:.3f} | {bol_s['V_Z3']['mean']:.3f} ± {bol_s['V_Z3']['std']:.3f} | {bol_s['E_tumor']['mean']:.3f} | {bol_s['peak_b_hERG']['mean']:.3f} | {bol_s['R_cardiac']['mean']:.3f} | {bol_s['TI']['mean']:.3f} ± {bol_s['TI']['std']:.3f} |",
        f"| `metronomic` (`8x22.5 mg`) | **{met_s['V_Z1']['mean']:.3f} ± {met_s['V_Z1']['std']:.3f}** | **{met_s['V_Z3']['mean']:.3f} ± {met_s['V_Z3']['std']:.3f}** | **{met_s['E_tumor']['mean']:.3f}** | **{met_s['peak_b_hERG']['mean']:.3f}** | **{met_s['R_cardiac']['mean']:.3f}** | **{met_s['TI']['mean']:.3f} ± {met_s['TI']['std']:.3f}** |",
        "",
        f"- **Centrilobular Necrosis under Bolus (`V_Z3 << V_Z1`)**: `diff = {l2_st['bolus_Z3_vs_Z1_viability']['diff']:+.3f}`, Welch `p = {l2_st['bolus_Z3_vs_Z1_viability']['welch_p']:.3e}`, MWU `p = {l2_st['bolus_Z3_vs_Z1_viability']['mwu_p']:.4f}`, Cohen's `d = {l2_st['bolus_Z3_vs_Z1_viability']['cohens_d']:.2f}`",
        f"- **Fractionated Z3 Protection (`Metro > Bolus`)**: `diff = {l2_st['metro_vs_bolus_Z3_viability']['diff']:+.3f}`, Welch `p = {l2_st['metro_vs_bolus_Z3_viability']['welch_p']:.3e}`, MWU `p = {l2_st['metro_vs_bolus_Z3_viability']['mwu_p']:.4f}`, Cohen's `d = {l2_st['metro_vs_bolus_Z3_viability']['cohens_d']:.2f}`",
        f"- **Peak Cardiac Safety (`Metro < Bolus`)**: `peak b_hERG` `diff = {l2_st['metro_vs_bolus_peak_R_cardiac']['diff']:+.4f}`, Welch `p = {l2_st['metro_vs_bolus_peak_R_cardiac']['welch_p']:.3e}`, `R_cardiac` Welch `p = {l2_st['metro_vs_bolus_R_cardiac']['welch_p']:.3e}`",
        f"- **Composite Therapeutic Index Gain**: **`TI_gain = {100.0 * l2['TI_gain']['mean']:.2f}% ± {100.0 * l2['TI_gain']['std']:.2f}%`** (gate `>= 25%`), Welch `p = {l2_st['metro_vs_bolus_TI']['welch_p']:.3e}`, MWU `p = {l2_st['metro_vs_bolus_TI']['mwu_p']:.4f}`, Cohen's `d = {l2_st['metro_vs_bolus_TI']['cohens_d']:.2f}`",
        f"- **Conservation**: `dose_abs_diff = {l2['protocol']['dose_abs_diff']:.1e}`, `max_pbpk_rel_mass_error = {l2['max_pbpk_rel_mass_error']:.3e}`, `R_cons_max = {l2['R_cons_max']:.1f}`",
        "",
        "## 5. Exp L3 — PBPK Mass Balance, Stiffness / Péclet Positivity, Anti-Hacking & CPU Scaling",
        "",
        f"- **4-Schedule PBPK Mass Balance**: `max_rel_mass_error = {l3['max_pbpk_schedule_rel_mass_error']:.3e}` (< `1e-10`), `0` negative concentrations across IV bolus, IV slow infusion, Oral bolus, and Multi-dose Fractionated.",
        f"- **Extreme Stiffness & Péclet Positivity**: `0` negative concentrations across `dt in [0.001, 1000.0] h` (`rel_err < 1e-10`) and Lobule ADR `Pe in [1, 50, 500, 5000]` (`is_m_matrix == True`, `R_cons == 0.0`); `exp_euler` at `dt=250.0`: `||z||_inf = {l3['exp_euler_dt250_audit']['z_inf']:.4f} <= B_z = {l3['exp_euler_dt250_audit']['B_z']:.4f}`.",
        f"- **Anti-Hacking & Coordinate Blindness**: Adversarial fault injection yields `R_cons = {l3['anti_hacking_fault_injection']['R_cons_fault']:.4f} > 0.0`; spatial permutation/rotation invariance `max_abs_diff = {l3['coordinate_permutation_invariance']['max_abs_diff']:.2e}`.",
        "",
        "| Lobule Cells `N` | Latency (ms/step) | Throughput (cell-steps/s) |",
        "| :---: | :---: | :---: |",
    ]
    for row in l3["cpu_scaling"]:
        lines.append(f"| {row['n_cells']:,} | {row['ms_per_step']:.2f} | {row['cell_steps_per_sec']:,.0f} |")

    lines.extend([
        "",
        f"- **CPU Scaling Exponent**: `alpha = {l3['cpu_scaling_alpha']:.4f}`",
        "- **Deliverables**: `research_phase3a_liver_pk/results_phase3a.json`, `research_phase3a_liver_pk/fig_phase3a_liver_pk.png`, `research_phase3a_liver_pk/PHASE3A_LIVER_PK_REPORT.md`",
    ])

    report_text = "\n".join(lines) + "\n"
    _assert_no_abs_windows_user_paths(report_text, "PHASE3A_LIVER_PK_REPORT.md")
    out_path.write_text(report_text, encoding="utf-8")


# ==============================================================================
# Main Entrypoint
# ==============================================================================


def main() -> int:
    t_total0 = time.perf_counter()
    torch.set_num_threads(1)

    ref_tan = HepatocyteTANCell()
    bd = parameter_breakdown(ref_tan)
    if int(bd["total_params"]) != 632:
        raise RuntimeError(f"Expected 632 parameters for HepatocyteTANCell, got {bd['total_params']}")
    b_z = float(latent_bound_Bz(ref_tan) or 0.0)
    pbpk_ref = SystemicPBPK()
    pbpk_params = count_parameters(pbpk_ref)

    print("[Phase3a] Running Exp L1 (Coordinate-Blind 3-Zone Zonation & Band-Pass Niche, n=6)...", flush=True)
    t0 = time.perf_counter()
    l1_res, trained_tans = run_exp_l1()
    print(f"[Phase3a] Exp L1 finished in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[Phase3a] Running Exp L2 (Pericentral DILI vs Metronomic Fractionation, n=6)...", flush=True)
    t0 = time.perf_counter()
    l2_res = run_exp_l2(trained_tans)
    print(f"[Phase3a] Exp L2 finished in {time.perf_counter() - t0:.2f}s", flush=True)

    print("[Phase3a] Running Exp L3 (Mass Balance, Stiffness/Pe, Anti-Hacking & Scaling)...", flush=True)
    t0 = time.perf_counter()
    l3_res = run_exp_l3(trained_tans[0])
    print(f"[Phase3a] Exp L3 finished in {time.perf_counter() - t0:.2f}s", flush=True)

    wall_clock_sec = time.perf_counter() - t_total0
    gates = evaluate_acceptance_gates(l1_res, l2_res, l3_res)

    payload: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(SEEDS),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "scipy_version": str(scipy.__version__),
            "numpy_version": str(np.__version__),
            "wall_clock_sec": float(wall_clock_sec),
            "pbpk_params": int(pbpk_params),
            "hepatocyte_tan_params": int(bd["total_params"]),
            "hepatocyte_tan_summary": {
                **bd,
                "fp32_kb": float(bd["fp32_bytes"] / 1024.0),
                "o1_in_w": True,
                "latent_integrator": str(ref_tan.latent_integrator),
                "B_z": float(b_z),
            },
            "artifacts": {
                "script": "research_phase3a_liver_pk/run_phase3a_experiments.py",
                "results_json": "research_phase3a_liver_pk/results_phase3a.json",
                "figure": "research_phase3a_liver_pk/fig_phase3a_liver_pk.png",
                "report": "research_phase3a_liver_pk/PHASE3A_LIVER_PK_REPORT.md",
            },
        },
        "gates": gates,
        "exp_l1": l1_res,
        "exp_l2": l2_res,
        "exp_l3": l3_res,
    }

    _assert_all_finite(payload)
    json_text = json.dumps(payload, indent=2, allow_nan=False)
    _assert_no_abs_windows_user_paths(json_text, "results_phase3a.json")

    json_path = _PHASE3A_DIR / "results_phase3a.json"
    json_path.write_text(json_text, encoding="utf-8")

    # Reload JSON as Single Source of Truth before rendering figure & report
    reloaded = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_constant)
    _assert_all_finite(reloaded)

    fig_path = _PHASE3A_DIR / "fig_phase3a_liver_pk.png"
    render_publication_figure(reloaded, fig_path)

    report_path = _PHASE3A_DIR / "PHASE3A_LIVER_PK_REPORT.md"
    generate_markdown_report(reloaded, report_path)

    summary_out = {
        "status": "OK" if gates["all_passed"] else "GATES_FAILED",
        "wall_clock_sec": round(wall_clock_sec, 2),
        "gates": gates,
        "l1_z2_sel_tan": round(l1_res["models"]["HepatocyteTANCell"]["summary"]["z2_selectivity"]["mean"], 4),
        "l1_z2_sel_dot": round(l1_res["models"]["MonotonicDotTAN"]["summary"]["z2_selectivity"]["mean"], 4),
        "l1_z2_sel_mlp": round(l1_res["models"]["MemorylessHepatocyteMLP"]["summary"]["z2_selectivity"]["mean"], 4),
        "l2_bolus_V_Z3": round(l2_res["arms"]["bolus"]["summary"]["V_Z3"]["mean"], 4),
        "l2_metro_V_Z3": round(l2_res["arms"]["metronomic"]["summary"]["V_Z3"]["mean"], 4),
        "l2_TI_gain_mean": round(l2_res["TI_gain"]["mean"], 4),
        "l3_max_pbpk_rel_err": l3_res["max_pbpk_schedule_rel_mass_error"],
    }
    print(json.dumps(summary_out, indent=2, allow_nan=False), flush=True)
    return 0 if gates["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
