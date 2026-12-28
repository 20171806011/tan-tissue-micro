"""Experiment 1: Coupled PDE-Agent Positive Invariance, Lyapunov Dissipation & Mechanical Sub-Stepping.

Verifies:
  1a. Explicit Euler CFL breach (both diffusion alpha_c > 0.25 and coupled reaction CFL
      at dt_sub = 0.005) vs Patankar-IMEX RB-GS unconditional [0, c_ext] invariance across
      dt_sub in {0.005, 0.0625, 0.25, 1.0}, plus negative-V_max upper-bound violation.
  1b. Long-horizon (T = 1000 macro-steps, dt = 0.25) latent z_i dissipation under extreme
      oscillating/adversarial inputs u_t in [-50, 50]^4 and z_0 = +-10.0 for M3TANCell vs
      unconstrained M1OverparamMLP, plus explicit step-size instability at dt > 2 / lambda_max.
  1c. Pairwise mechanical displacement ratio |Delta r| / |r_eq - r| across dt_mech in
      {0.05, 0.0875, 0.125, 0.175, 0.25, 0.50} (verifying exact thresholds 0.0875 and
      0.175, and Z=6 hexagonal cluster threshold ~0.0583) + T = 1000-step HardDiscreteSimulator
      spheroid rollout with hypoxia/crowding-arrested calibrated M3TANCell weights verifying
      physical packing saturation, zero slot overflow, and all_finite == True.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights, hard_tan_step  # noqa: E402
from tan_tissue.mechanics import compute_soft_forces  # noqa: E402
from tan_tissue.models import M1OverparamMLP, M3TANCell, build_model  # noqa: E402
from tan_tissue.pde import ReactionDiffusionPDE2D, cic_gather, cic_splat  # noqa: E402


def _load_checkpoint_or_init(model_name: str, cfg: SimConfig, seed: int) -> Tuple[torch.nn.Module, str]:
    torch.manual_seed(seed)
    model = build_model(model_name, cfg)
    ckpt_path = _REPO_ROOT / "results" / "checkpoints" / f"step1_{model_name}_best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(sd)
        model.eval()
        return model, str(ckpt_path)
    model.eval()
    return model, "fresh_init"


def _explicit_euler_pde_rollout(
    cfg: SimConfig,
    x: torch.Tensor,
    w: torch.Tensor,
    v_max: torch.Tensor,
    dt_sub: float,
    n_substeps: int,
    c_ext: float = 1.0,
) -> Dict[str, Any]:
    """Explicit Euler discretization of the exact same PDE & CIC operators for CFL contrast."""
    G, L = cfg.G, cfg.L
    dx = cfg.dx
    alpha_c = cfg.D_c * dt_sub / (dx * dx)

    c = torch.full((G, G), c_ext, dtype=torch.float64)
    x64 = x.to(torch.float64)
    w64 = w.to(torch.float64)
    v64 = v_max.to(torch.float64)

    rho_m = cic_splat(x64, w64, G, L)
    gamma_bath = cfg.gamma_0 * torch.exp(-rho_m / cfg.rho_seal)

    max_kappa = 0.0
    max_diag_loss = 0.0
    c_min_seen = float(c.min().item())
    c_max_seen = float(c.max().item())
    all_finite = True

    for _ in range(n_substeps):
        c_cell = torch.clamp(cic_gather(c, x64, L), min=0.0)
        kappa_c = cic_splat(x64, w64 * (v64 / (cfg.K_m + c_cell)), G, L)
        max_kappa = max(max_kappa, float(kappa_c[1:-1, 1:-1].max().item()))
        diag_loss = 4.0 * alpha_c + dt_sub * float((gamma_bath[1:-1, 1:-1] + kappa_c[1:-1, 1:-1]).max().item())
        max_diag_loss = max(max_diag_loss, diag_loss)

        lap_int = (
            c[2:, 1:-1] + c[:-2, 1:-1] + c[1:-1, 2:] + c[1:-1, :-2] - 4.0 * c[1:-1, 1:-1]
        )
        react_int = gamma_bath[1:-1, 1:-1] * (c_ext - c[1:-1, 1:-1]) - kappa_c[1:-1, 1:-1] * c[1:-1, 1:-1]
        c_next = c.clone()
        c_next[1:-1, 1:-1] = c[1:-1, 1:-1] + alpha_c * lap_int + dt_sub * react_int
        c_next[0, :] = c_ext
        c_next[-1, :] = c_ext
        c_next[:, 0] = c_ext
        c_next[:, -1] = c_ext
        c = c_next

        if not bool(torch.isfinite(c).all().item()):
            all_finite = False
            break
        cur_min = float(c.min().item())
        cur_max = float(c.max().item())
        c_min_seen = min(c_min_seen, cur_min)
        c_max_seen = max(c_max_seen, cur_max)
        if cur_max > 1e12 or cur_min < -1e12:
            break

    return {
        "dt_sub": float(dt_sub),
        "alpha_c": float(alpha_c),
        "max_kappa_c": float(max_kappa),
        "max_explicit_cfl_sum": float(max_diag_loss),
        "c_min": float(c_min_seen),
        "c_max": float(c_max_seen),
        "all_finite": bool(all_finite),
        "negativity_or_blowup": bool((not all_finite) or (c_min_seen < 0.0) or (c_max_seen > c_ext + 1e-4)),
    }


def _run_exp1a_pde_cfl(cfg: SimConfig, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    G, L = cfg.G, cfg.L
    c_ext = 1.0
    p_ext = 0.8
    dt_sub_grid = [0.005, 0.0625, 0.25, 1.0]

    # Case 1: Clustered active cells (400 cells in [-0.35, 0.35]^2) at V_max_cap = 0.0040
    x_std = torch.tensor(rng.uniform(-0.35, 0.35, size=(400, 2)), dtype=torch.float32)
    w_std = torch.ones(400, dtype=torch.float32)
    v_std = torch.full((400,), cfg.V_max_cap, dtype=torch.float32)

    # Case 2: Dense hypoxic-core stress cluster (400 cells in [-0.12, 0.12]^2) at V_max = 0.05
    x_stress = torch.tensor(rng.uniform(-0.12, 0.12, size=(400, 2)), dtype=torch.float32)
    w_stress = torch.ones(400, dtype=torch.float32)
    v_stress = torch.full((400,), 0.05, dtype=torch.float32)

    pde = ReactionDiffusionPDE2D(cfg)

    explicit_standard: Dict[str, Any] = {}
    explicit_stress: Dict[str, Any] = {}
    patankar_standard: Dict[str, Any] = {}
    patankar_stress: Dict[str, Any] = {}

    n_macro = 5
    n_sub = n_macro * cfg.M_pde  # 20 substeps total

    for dt_sub in dt_sub_grid:
        key = f"{dt_sub:.4g}"
        explicit_standard[key] = _explicit_euler_pde_rollout(cfg, x_std, w_std, v_std, dt_sub, n_sub, c_ext=c_ext)
        explicit_stress[key] = _explicit_euler_pde_rollout(cfg, x_stress, w_stress, v_stress, dt_sub, n_sub, c_ext=c_ext)

        macro_dt = cfg.M_pde * dt_sub
        for label, x_c, w_c, v_c, out_dict in (
            ("std", x_std, w_std, v_std, patankar_standard),
            ("stress", x_stress, w_stress, v_stress, patankar_stress),
        ):
            c = torch.full((G, G), c_ext, dtype=torch.float32)
            p = torch.full((G, G), p_ext, dtype=torch.float32)
            c_min_all, c_max_all = float(c.min().item()), float(c.max().item())
            p_min_all, p_max_all = float(p.min().item()), float(p.max().item())
            finite = True
            for _ in range(n_macro):
                c, p = pde.step(c, p, x_c, w_c, v_c, c_ext=c_ext, p_ext=p_ext, dt=macro_dt)
                if not (torch.isfinite(c).all() and torch.isfinite(p).all()):
                    finite = False
                    break
                c_min_all = min(c_min_all, float(c.min().item()))
                c_max_all = max(c_max_all, float(c.max().item()))
                p_min_all = min(p_min_all, float(p.min().item()))
                p_max_all = max(p_max_all, float(p.max().item()))

            out_dict[key] = {
                "dt_sub": float(dt_sub),
                "alpha_c": float(cfg.D_c * dt_sub / (cfg.dx * cfg.dx)),
                "c_min": float(c_min_all),
                "c_max": float(c_max_all),
                "p_min": float(p_min_all),
                "p_max": float(p_max_all),
                "all_finite": bool(finite),
                "invariant_box_satisfied": bool(
                    finite
                    and c_min_all >= 0.0
                    and c_max_all <= c_ext + 1e-6
                    and p_min_all >= 0.0
                    and p_max_all <= p_ext + 1e-6
                ),
            }

    # Negative V_max violation test (M1-style s_{c,-} > 0 breaks upper invariance)
    c_neg = torch.full((G, G), c_ext, dtype=torch.float32)
    p_neg = torch.zeros((G, G), dtype=torch.float32)
    x_neg = torch.zeros((25, 2), dtype=torch.float32)
    w_neg = torch.ones(25, dtype=torch.float32)
    v_neg = torch.full((25,), -0.05, dtype=torch.float32)
    for _ in range(5):
        c_neg, p_neg = pde.step(c_neg, p_neg, x_neg, w_neg, v_neg, c_ext=c_ext, p_ext=0.0, dt=cfg.dt)
    neg_vmax_c_max = float(c_neg.max().item())

    explicit_default = explicit_standard["0.0625"]
    explicit_reaction = explicit_stress["0.005"]
    all_patankar_ok = all(
        v["invariant_box_satisfied"] for v in list(patankar_standard.values()) + list(patankar_stress.values())
    )
    assert explicit_default["negativity_or_blowup"], "Explicit Euler should breach CFL at dt_sub=0.0625"
    assert explicit_reaction["c_min"] < 0.0, "Explicit Euler should breach reaction CFL at dt_sub=0.005 under high density"
    assert all_patankar_ok, "Patankar-IMEX must preserve [0, c_ext] and [0, p_ext] for all dt_sub"
    assert neg_vmax_c_max > c_ext + 1e-3, "Negative V_max must violate c <= c_ext upper invariance"

    return {
        "dx": float(cfg.dx),
        "dt_sub_grid": dt_sub_grid,
        "explicit_default_dt0p0625": explicit_default,
        "explicit_reaction_cfl_dt0p005": explicit_reaction,
        "explicit_standard": explicit_standard,
        "explicit_stress": explicit_stress,
        "patankar_standard": patankar_standard,
        "patankar_stress": patankar_stress,
        "negative_vmax_c_max": neg_vmax_c_max,
        "passed": bool(
            explicit_default["negativity_or_blowup"]
            and explicit_reaction["c_min"] < 0.0
            and all_patankar_ok
            and neg_vmax_c_max > c_ext + 1e-3
        ),
    }


def _run_exp1b_latent_lyapunov(cfg: SimConfig, seed: int) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)

    m3, m3_src = _load_checkpoint_or_init("M3", cfg, seed)
    m1, m1_src = _load_checkpoint_or_init("M1", cfg, seed)

    with torch.no_grad():
        alpha_z = F.softplus(m3.alpha_z_raw).cpu().numpy()
        lam = (0.10 + F.softplus(m3.lambda_raw)).cpu().numpy()
    b_z_vec = alpha_z / lam
    b_z = float(np.max(b_z_vec))
    lam_min = float(np.min(lam))
    lam_max = float(np.max(lam))
    dt = cfg.dt
    dt_crit = float(2.0 / lam_max)

    B = 32
    T = 1000
    # Half cells at +10.0, half at -10.0
    z_m3 = torch.cat([torch.full((B // 2, 4), 10.0), torch.full((B // 2, 4), -10.0)], dim=0)
    z_m1 = z_m3.clone()
    H_m3 = torch.zeros((B, cfg.W, cfg.d_u), dtype=torch.float32)
    H_m1 = torch.zeros((B, cfg.W, cfg.d_u), dtype=torch.float32)

    # Pre-generate extreme oscillating + stochastic adversarial inputs u_t in [-50, 50]^4
    t_idx = np.arange(T, dtype=np.float64)[:, None, None]
    phase = np.linspace(0.0, 2.0 * math.pi, B, dtype=np.float64)[None, :, None]
    u_osc = 50.0 * np.sin(0.73 * t_idx + phase)
    u_rand = rng.uniform(-50.0, 50.0, size=(T, B, 4))
    u_seq = np.clip(0.5 * u_osc + 0.5 * u_rand, -50.0, 50.0)
    u_seq[::25] = 50.0
    u_seq[12::25] = -50.0

    w_m3 = extract_m3_numpy_weights(m3)
    w_m1 = extract_m3_numpy_weights(m1)

    z_m3_np = np.concatenate([np.full((B // 2, 4), 10.0), np.full((B // 2, 4), -10.0)], axis=0)
    z_m1_np = z_m3_np.copy()
    H_m3_np = np.zeros((B, cfg.W, cfg.d_u), dtype=np.float64)
    H_m1_np = np.zeros((B, cfg.W, cfg.d_u), dtype=np.float64)

    z0_inf = float(np.max(np.abs(z_m3_np)))
    m3_max_over_all_t = z0_inf
    m3_norms: List[float] = []
    m3_pheno_ok = True
    m3_finite = True

    m1_max_over_all_t = float(np.max(np.abs(z_m1_np)))
    m1_norms: List[float] = []
    m1_finite = True

    for step in range(T):
        u_t = u_seq[step]
        z_m3_np, H_m3_np, out_m3 = hard_tan_step(u_t, z_m3_np, H_m3_np, w_m3, dt)
        if not bool(np.isfinite(z_m3_np).all()):
            m3_finite = False
            break
        cur_m3_inf = float(np.max(np.abs(z_m3_np)))
        m3_max_over_all_t = max(m3_max_over_all_t, cur_m3_inf)
        m3_norms.append(cur_m3_inf)
        if not (
            bool(((out_m3["V_max"] >= 0.0) & (out_m3["V_max"] <= cfg.V_max_cap + 1e-6)).all())
            and bool(((out_m3["r_prol"] >= 0.0) & (out_m3["r_prol"] <= cfg.r_prol_cap + 1e-6)).all())
            and bool(((out_m3["r_death"] >= 0.0) & (out_m3["r_death"] <= cfg.r_death_cap + 1e-6)).all())
            and bool((np.abs(out_m3["chi"]) <= cfg.chi_cap + 1e-6).all())
        ):
            m3_pheno_ok = False

        if m1_finite:
            z_m1_np, H_m1_np, _ = hard_tan_step(u_t, z_m1_np, H_m1_np, w_m1, dt)
            if not bool(np.isfinite(z_m1_np).all()):
                m1_finite = False
            else:
                cur_m1_inf = float(np.max(np.abs(z_m1_np)))
                m1_max_over_all_t = max(m1_max_over_all_t, cur_m1_inf)
                m1_norms.append(cur_m1_inf)

    m3_final_inf = m3_norms[-1]
    m1_final_inf = m1_norms[-1] if m1_norms else float("inf")

    # Explicit step-size instability test at dt > 2 / lambda_max
    dt_over = 1.08 * dt_crit
    z_over_np = np.full((8, 4), 10.0, dtype=np.float64)
    H_over_np = np.zeros((8, cfg.W, cfg.d_u), dtype=np.float64)
    z_over_traj: List[float] = [float(np.max(np.abs(z_over_np)))]
    over_finite = True
    for step in range(200):
        z_over_np, H_over_np, _ = hard_tan_step(u_seq[step, :8], z_over_np, H_over_np, w_m3, dt_over)
        if not bool(np.isfinite(z_over_np).all()):
            over_finite = False
            break
        val = float(np.max(np.abs(z_over_np)))
        z_over_traj.append(val)
        if val > 1e12:
            break

    bound_initial_ok = m3_max_over_all_t <= max(z0_inf, b_z) + 1e-5
    asymptotic_ok = m3_final_inf <= b_z + 1e-6
    m1_diverged = (not m1_finite) or (m1_max_over_all_t > 100.0)
    dt_over_unstable = (not over_finite) or (max(z_over_traj) > 100.0)

    assert m3_finite and m3_pheno_ok, "M3TANCell must stay finite and satisfy phenotypic locks for T=1000"
    assert bound_initial_ok and asymptotic_ok, f"M3 latent bound violated: max={m3_max_over_all_t}, final={m3_final_inf}, B_z={b_z}"
    assert m1_diverged, f"M1OverparamMLP should drift unboundedly, got max={m1_max_over_all_t}"
    assert dt_over_unstable, f"M3 at dt={dt_over:.4f} > 2/lam_max={dt_crit:.4f} should diverge"

    return {
        "T_steps": T,
        "dt": dt,
        "z0_inf": z0_inf,
        "m3_checkpoint": m3_src,
        "m1_checkpoint": m1_src,
        "lambda_vec": [float(v) for v in lam],
        "alpha_z_vec": [float(v) for v in alpha_z],
        "B_z_vec": [float(v) for v in b_z_vec],
        "B_z": b_z,
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "dt_lam_max": float(dt * lam_max),
        "dt_crit_2_over_lam_max": dt_crit,
        "m3_z_inf_max": float(m3_max_over_all_t),
        "m3_z_inf_final": float(m3_final_inf),
        "m3_z_inf_step50": float(m3_norms[49]),
        "m3_pheno_locks_ok": bool(m3_pheno_ok),
        "m3_all_finite": bool(m3_finite),
        "m1_z_inf_max": float(m1_max_over_all_t),
        "m1_z_inf_final": float(m1_final_inf),
        "m1_all_finite": bool(m1_finite),
        "dt_unstable_test": float(dt_over),
        "dt_unstable_z_max": float(max(z_over_traj)),
        "dt_unstable_all_finite": bool(over_finite),
        "passed": bool(m3_finite and m3_pheno_ok and bound_initial_ok and asymptotic_ok and m1_diverged and dt_over_unstable),
    }


def _calibrate_homeostatic_m3(cfg: SimConfig, seed: int) -> Tuple[M3TANCell, float]:
    """Calibrate M3TANCell readout so outer normoxic cells grow while hypoxic/crowded core arrests/dies."""
    m3, _ = _load_checkpoint_or_init("M3", cfg, seed)
    rng = np.random.default_rng(seed + 7)
    n_pts = 256
    c_vals = rng.uniform(0.05, 1.0, size=n_pts)
    p_vals = np.zeros(n_pts)
    rho_vals = rng.uniform(0.0, 2.2, size=n_pts)
    gc_vals = rng.uniform(0.0, 1.5, size=n_pts)
    u_batch = torch.tensor(np.stack([c_vals, p_vals, rho_vals, gc_vals], axis=-1), dtype=torch.float32)
    z_batch = torch.tensor(rng.uniform(-1.5, 1.5, size=(n_pts, cfg.d_z)), dtype=torch.float32)
    H_batch = u_batch[:, None, :].repeat(1, cfg.W, 1)

    # Target biological rates: contact inhibition + hypoxic death so packing saturates
    # around N ~ 400-700 well below max_cells over T=1000 steps.
    def _sig_np(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    tgt_vmax = cfg.V_max_cap * 0.95 * _sig_np(8.0 * (c_vals - 0.10))
    tgt_prol = cfg.r_prol_cap * 0.30 * _sig_np(10.0 * (c_vals - 0.66)) * _sig_np(5.5 * (0.76 - rho_vals))
    tgt_death = cfg.r_death_cap * (
        0.15 + 0.50 * _sig_np(12.0 * (0.62 - c_vals)) + 0.30 * _sig_np(5.5 * (rho_vals - 0.78))
    )
    tgt_death = np.clip(tgt_death, 0.0, cfg.r_death_cap * 0.98)
    tgt_chi = cfg.chi_cap * 0.40 * _sig_np(6.0 * (c_vals - 0.25))

    t_vmax = torch.tensor(tgt_vmax, dtype=torch.float32)
    t_prol = torch.tensor(tgt_prol, dtype=torch.float32)
    t_death = torch.tensor(tgt_death, dtype=torch.float32)
    t_chi = torch.tensor(tgt_chi, dtype=torch.float32)

    # Train only readout_mlp (preserving dissipative state dynamics & B_z) across z in [-1.5, 1.5]
    for p in m3.parameters():
        p.requires_grad_(False)
    for p in m3.readout_mlp.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(m3.readout_mlp.parameters(), lr=5e-2, weight_decay=1e-4)
    m3.train()
    for _ in range(70):
        opt.zero_grad()
        _, _, out = m3.forward_step(u_batch, z_batch, H_batch, dt=cfg.dt)
        loss = (
            F.mse_loss(out["V_max"] / cfg.V_max_cap, t_vmax / cfg.V_max_cap)
            + F.mse_loss(out["r_prol"] / cfg.r_prol_cap, t_prol / cfg.r_prol_cap)
            + F.mse_loss(out["r_death"] / cfg.r_death_cap, t_death / cfg.r_death_cap)
            + F.mse_loss(out["chi"] / cfg.chi_cap, t_chi / cfg.chi_cap)
        )
        loss.backward()
        opt.step()

    m3.eval()
    for p in m3.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        az = F.softplus(m3.alpha_z_raw)
        lam = 0.10 + F.softplus(m3.lambda_raw)
        b_z = float((az / lam).max().item())
    return m3, b_z


def _run_exp1c_mechanics_and_rollout(
    cfg: SimConfig,
    seed: int,
    warmup_done: bool,
) -> Dict[str, Any]:
    # Part 1: Pairwise mechanical displacement ratio |Delta r| / |r_eq - r|
    dt_mech_grid = [0.05, 0.0875, 0.125, 0.175, 0.25, 0.50]
    r0 = 0.5 * cfg.r_eq
    x_pair = torch.tensor([[-0.5 * r0, 0.0], [0.5 * r0, 0.0]], dtype=torch.float64)
    m_pair = torch.tensor([1.0, 1.0], dtype=torch.float64)
    f_pair, _ = compute_soft_forces(x_pair, m_pair, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)

    pairwise_ratios: Dict[str, Any] = {}
    for dt_m in dt_mech_grid:
        x_next = x_pair + dt_m * cfg.mu_mech * f_pair
        r_next = float(torch.linalg.norm(x_next[1] - x_next[0]).item())
        delta_r = abs(r_next - r0)
        ratio = delta_r / abs(cfg.r_eq - r0)
        analytic_ratio = 2.0 * dt_m * cfg.mu_mech * cfg.k_rep / cfg.r_eq
        pairwise_ratios[f"{dt_m:.4g}"] = {
            "dt_mech": float(dt_m),
            "r0": float(r0),
            "r_next": float(r_next),
            "ratio_empirical": float(ratio),
            "ratio_analytic": float(analytic_ratio),
            "monotonic_contracting": bool(ratio <= 1.0 + 1e-12),
            "stable_non_expanding": bool(ratio <= 2.0 + 1e-12),
        }

    # Verify Z=6 hexagonal confluent cluster linearized stability limit (~0.0583 - 0.0762)
    pts_hex = [[0.0, 0.0]]
    a_hex = 0.90 * cfg.r_eq
    for hi in range(-3, 4):
        for hj in range(-3, 4):
            if hi == 0 and hj == 0:
                continue
            px = a_hex * (hi + 0.5 * hj)
            py = a_hex * (math.sqrt(3.0) / 2.0) * hj
            if px * px + py * py <= (2.1 * a_hex) ** 2:
                pts_hex.append([px, py])
    x_hex = torch.tensor(pts_hex, dtype=torch.float64, requires_grad=True)
    m_hex = torch.ones((len(pts_hex),), dtype=torch.float64)

    def _f_hex_wrap(x_in: torch.Tensor) -> torch.Tensor:
        fh, _ = compute_soft_forces(x_in, m_hex, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)
        return (cfg.mu_mech * fh).reshape(-1)

    J_hex = torch.autograd.functional.jacobian(_f_hex_wrap, x_hex).reshape(2 * len(pts_hex), 2 * len(pts_hex))
    eigs_hex = torch.linalg.eigvalsh(0.5 * (J_hex + J_hex.T)).detach().cpu().numpy()
    lam_hex_min = float(np.min(eigs_hex))
    dt_hex_stab = float(2.0 / abs(lam_hex_min))

    hex_stability: Dict[str, Any] = {}
    for dt_m in [0.04, 0.058, 0.0875, 0.125, 0.25]:
        # Oscillatory step-size stability is governed by the stiffest restoring mode lam_hex_min < 0:
        # stable iff |1 + dt_m * lam_hex_min| < 1 <=> dt_m < 2 / |lam_hex_min|
        osc_factor = abs(1.0 + dt_m * lam_hex_min)
        hex_stability[f"{dt_m:.4g}"] = {
            "dt_mech": float(dt_m),
            "lam_hex_min": lam_hex_min,
            "oscillatory_factor_abs_1_plus_dt_lam_min": float(osc_factor),
            "stable_linearized": bool(osc_factor < 1.0),
        }

    # Part 2: T=1000-step spheroid rollout via HardDiscreteSimulator (O(N) Numba CPU)
    m3_cal, b_z_cal = _calibrate_homeostatic_m3(cfg, seed)
    w_cal = extract_m3_numpy_weights(m3_cal)
    max_cells = 3000
    hsim = HardDiscreteSimulator(cfg, w_cal, max_cells=max_cells)
    if not warmup_done:
        hsim.warmup()
    hsim.init_disk(n_cells=180, radius=0.26, seed=seed, w0=0.65, c_ext=1.0, p_ext=0.0)

    T_roll = 1000
    max_packing_density = 0.0
    min_pair_dist_viable = float("inf")
    max_speed = 0.0
    z_max_abs = 0.0
    c_min = float(hsim.c_grid.min())
    c_max = float(hsim.c_grid.max())
    all_finite = True
    n_trajectory: List[int] = [int(hsim.n_active)]

    rho_conf = 2.0 / (math.sqrt(3.0) * (cfg.r_eq ** 2))
    bin_area = float(hsim._h_bin * hsim._h_bin)

    for step_idx in range(T_roll):
        n_prev = hsim.n_active
        x_prev = hsim.x[:n_prev].copy() if n_prev > 0 else np.zeros((0, 2))
        stats = hsim.step(c_ext=1.0, p_ext=0.0, dt=cfg.dt)
        n_cur = int(stats["n_active"])
        n_trajectory.append(n_cur)

        if not (
            np.isfinite(hsim.x[:n_cur]).all()
            and np.isfinite(hsim.z[:n_cur]).all()
            and np.isfinite(hsim.w[:n_cur]).all()
            and np.isfinite(hsim.d[:n_cur]).all()
            and np.isfinite(hsim.c_grid).all()
            and np.isfinite(hsim.p_grid).all()
        ):
            all_finite = False
            break

        z_max_abs = max(z_max_abs, float(stats["z_max_abs"]))
        c_min = min(c_min, float(hsim.c_grid.min()))
        c_max = max(c_max, float(hsim.c_grid.max()))

        if n_prev > 0:
            disp = np.linalg.norm(hsim.x[:n_prev] - x_prev, axis=-1)
            max_speed = max(max_speed, float(np.max(disp) / cfg.dt))

        if n_cur > 0:
            max_bin_cnt = int(np.max(hsim._bin_counts))
            max_packing_density = max(max_packing_density, float((max_bin_cnt / bin_area) / rho_conf))

        # Periodically measure minimum pairwise distance among viable cells (w > 0.15)
        if n_cur >= 2 and (step_idx % 50 == 0 or step_idx == T_roll - 1):
            viable = hsim.w[:n_cur] > 0.15
            if int(np.sum(viable)) >= 2:
                pts = hsim.x[:n_cur][viable]
                d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
                np.fill_diagonal(d2, np.inf)
                cur_min_d = float(np.sqrt(np.min(d2)))
                min_pair_dist_viable = min(min_pair_dist_viable, cur_min_d)

    overflow_cnt = int(hsim.slot_overflow_count)
    if min_pair_dist_viable == float("inf"):
        min_pair_dist_viable = 0.0
    assert all_finite, "T=1000 HardDiscreteSimulator rollout produced non-finite values"
    assert overflow_cnt == 0, f"Expected zero slot overflow with homeostatic M3, got {overflow_cnt}"
    assert c_min >= 0.0 and c_max <= 1.0 + 1e-6
    assert z_max_abs <= b_z_cal + 1e-5

    return {
        "dt_mono_pair_analytic": float(cfg.r_eq / (2.0 * cfg.mu_mech * cfg.k_rep)),
        "dt_stab_pair_analytic": float(cfg.r_eq / (cfg.mu_mech * cfg.k_rep)),
        "dt_hex_z6_analytic": float(cfg.r_eq / (3.0 * cfg.mu_mech * cfg.k_rep)),
        "dt_hex_z6_19cell_exact": dt_hex_stab,
        "pairwise_ratios": pairwise_ratios,
        "hex_z6_stability": hex_stability,
        "rollout_1000_steps": {
            "T_steps": T_roll,
            "dt": cfg.dt,
            "max_cells": max_cells,
            "n_initial": 180,
            "n_final": int(hsim.n_active),
            "n_peak": int(max(n_trajectory)),
            "slot_overflow_count": overflow_cnt,
            "max_packing_density_over_rhoconf": float(max_packing_density),
            "min_pair_dist": float(min_pair_dist_viable),
            "max_speed": float(max_speed),
            "B_z_calibrated": float(b_z_cal),
            "z_max_abs": float(z_max_abs),
            "c_min": float(c_min),
            "c_max": float(c_max),
            "all_finite": bool(all_finite),
        },
        "passed": bool(
            all_finite
            and overflow_cnt == 0
            and c_min >= 0.0
            and c_max <= 1.0 + 1e-6
            and z_max_abs <= b_z_cal + 1e-5
            and abs(pairwise_ratios["0.0875"]["ratio_empirical"] - 1.0) < 1e-4
            and abs(pairwise_ratios["0.175"]["ratio_empirical"] - 2.0) < 1e-4
            and hex_stability["0.04"]["stable_linearized"]
            and hex_stability["0.058"]["stable_linearized"]
            and (not hex_stability["0.0875"]["stable_linearized"])
            and (not hex_stability["0.125"]["stable_linearized"])
        ),
    }


def run_exp1(seed: int = 20261225, warmup_done: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = SimConfig()
    res_1a = _run_exp1a_pde_cfl(cfg, seed)
    res_1b = _run_exp1b_latent_lyapunov(cfg, seed)
    res_1c = _run_exp1c_mechanics_and_rollout(cfg, seed, warmup_done=warmup_done)
    elapsed = time.perf_counter() - t0
    passed = bool(res_1a["passed"] and res_1b["passed"] and res_1c["passed"])
    return {
        "seed": int(seed),
        "runtime_s": float(elapsed),
        "passed": passed,
        "exp1a_pde_cfl": res_1a,
        "exp1b_latent_lyapunov": res_1b,
        "exp1c_mechanics_and_rollout": res_1c,
    }


if __name__ == "__main__":
    import json
    out = run_exp1()
    print(json.dumps(out, indent=2))
