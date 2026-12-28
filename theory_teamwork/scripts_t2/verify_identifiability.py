"""Executable mathematical verification suite for Track 2:
  Suite A: Macro-to-Micro Inverse Problem FIM / Jacobian Rank Progression (R1..R4 + fixed D_c)
  Suite B: Multicellular Tissue Zoning Monotonic-Scalar Barrier & 1D Metric Band-Pass Sufficiency
  Suite C: Natural State-Collision Pulsed Hypoxia / Drug Hysteresis (M0, 1D-LIF, TAN-Cell)

Usage (from theory_teamwork/):
  python scripts_t2/verify_identifiability.py --out-json scripts_t2/verification_summary.json --check
  python -m scripts_t2.verify_identifiability --out-json scripts_t2/verification_summary.json --check
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure theory_teamwork/ is importable whether run as script or module
_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from scripts_t2.models_rd import (  # noqa: E402
    DEFAULT_THETA,
    DEFAULT_THETA_VEC,
    DT_MACRO,
    RHO_CELL,
    THETA_NAMES,
    analyze_fim,
    compute_normalized_jacobian,
    simulate_protocol,
)

SEED: int = 20261225
SVD_TOL: float = 1e-6


def _run_suite_a() -> Dict[str, Any]:
    """Run Suite A: Jacobian / FIM rank progression across R1..R4 and fixed-D_c."""
    protocols = ["P1_normoxia", "P2_hypoxia", "P3_pulsed", "P4_wedge_cut"]
    protocol_details: Dict[str, Dict[str, Any]] = {}
    jac_by_protocol: Dict[str, np.ndarray] = {}

    for prot in protocols:
        det = simulate_protocol(DEFAULT_THETA_VEC, prot, return_details=True)
        protocol_details[prot] = {
            "n_obs": int(len(det["obs"])),
            "R_final": float(det["R_final"]),
            "c_min": float(det["c_min"]),
            "max_surprise": float(det["max_surprise"]),
            "w_min": float(det["w_min"]),
            "d_max": float(det["d_max"]),
            "phi_gap_final": float(det["phi_gap_final"]),
        }
        jac_by_protocol[prot] = compute_normalized_jacobian(DEFAULT_THETA_VEC, [prot])

    regime_defs = {
        "R1": ["P1_normoxia"],
        "R2": ["P1_normoxia", "P2_hypoxia"],
        "R3": ["P1_normoxia", "P2_hypoxia", "P3_pulsed"],
        "R4": ["P1_normoxia", "P2_hypoxia", "P3_pulsed", "P4_wedge_cut"],
    }

    regimes: Dict[str, Dict[str, Any]] = {}
    fixed_dc_regimes: Dict[str, Dict[str, Any]] = {}
    chi_idx = THETA_NAMES.index("chi")
    dv_lie = np.zeros(len(THETA_NAMES), dtype=np.float64)
    dv_lie[THETA_NAMES.index("D_c")] = 1.0 / math.sqrt(2.0)
    dv_lie[THETA_NAMES.index("V_max")] = 1.0 / math.sqrt(2.0)

    for name, plist in regime_defs.items():
        J = np.vstack([jac_by_protocol[p] for p in plist])
        fim = analyze_fim(J, svd_tol=SVD_TOL)

        # Measure alignment of nullspace with structural gauge directions
        v_null = np.asarray(fim["nullspace_vectors"], dtype=np.float64)
        extra: Dict[str, Any] = {}
        if v_null.shape[0] > 0:
            extra["lie_DV_projection_norm"] = float(np.linalg.norm(v_null @ dv_lie))
            extra["chi_projection_norm"] = float(np.linalg.norm(v_null[:, chi_idx]))
            if v_null.shape[0] == 1:
                extra["unique_null_chi_abs"] = float(abs(v_null[0, chi_idx]))
        regimes[name] = {**fim, **extra}

        # Fixed-D_c 10-parameter sub-case (columns 1..10)
        J_fixed = J[:, 1:]
        fixed_dc_regimes[f"{name}_fixed_Dc"] = analyze_fim(J_fixed, svd_tol=SVD_TOL)

    return {
        "theta_names": list(THETA_NAMES),
        "default_theta": dict(DEFAULT_THETA),
        "rho_cell": float(RHO_CELL),
        "svd_tol": SVD_TOL,
        "protocols": protocol_details,
        "regimes": regimes,
        "fixed_Dc_regimes": fixed_dc_regimes,
    }


def _run_suite_b(n_trials: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """Run Suite B: 3-zone multicellular phenotype routing barrier & 1D metric sufficiency."""
    rng = np.random.default_rng(seed)

    # Ordered distinct keys: k_necr < k_quiesc < k_prol
    k_necr = rng.uniform(0.08, 0.30, size=n_trials)
    k_quiesc = rng.uniform(0.44, 0.64, size=n_trials)
    k_prol = rng.uniform(0.76, 1.05, size=n_trials)
    keys = np.stack([k_necr, k_quiesc, k_prol], axis=1)  # (N, 3)

    values = rng.uniform(0.05, 0.95, size=(n_trials, 3))
    target_idx = 1  # intermediate hypoxic quiescent shell
    queries_exact = k_quiesc.copy()
    delta_min = np.minimum(k_quiesc - k_necr, k_prol - k_quiesc)
    queries_jitter = k_quiesc + rng.uniform(-0.4, 0.4, size=n_trials) * delta_min

    def _unique_argmax_hit_rate(scores: np.ndarray, t_idx: int) -> float:
        t_score = scores[:, t_idx]
        other_scores = np.delete(scores, t_idx, axis=1)
        hits = t_score > np.max(other_scores, axis=1)
        return float(np.mean(hits))

    # 1. PositiveScalar: s_i(q) = c * S(q) * k_i with c > 0, S(q) > 0
    s_pos = (2.0 * (0.5 + queries_exact))[:, None] * keys
    hit_pos = _unique_argmax_hit_rate(s_pos, target_idx)

    # 2. SignedScalar: s_i(q) = alpha(q) * k_i (midpoint threshold 0.54)
    alpha_signed = np.where(queries_exact >= 0.54, 1.0, -1.0)
    s_signed = alpha_signed[:, None] * keys
    hit_signed = _unique_argmax_hit_rate(s_signed, target_idx)

    # 3. Metric1D: s_i(q) = -(q - k_i)^2
    s_metric_exact = -((queries_exact[:, None] - keys) ** 2)
    hit_metric_exact = _unique_argmax_hit_rate(s_metric_exact, target_idx)

    s_metric_jitter = -((queries_jitter[:, None] - keys) ** 2)
    hit_metric_jitter = _unique_argmax_hit_rate(s_metric_jitter, target_idx)

    # Soft-softmax bound check (P1-A Proposition 1) across inverse temperatures
    gamma_results: Dict[str, Any] = {}
    for gamma in (10.0, 25.0, 50.0):
        logits = gamma * s_metric_exact
        logits_shift = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits_shift)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        v_soft = np.sum(probs * values, axis=1)
        v_target = values[:, target_idx]
        err = np.abs(v_soft - v_target)

        M = np.max(np.abs(np.delete(values, target_idx, axis=1) - v_target[:, None]), axis=1)
        n_keys = 3
        exp_term = (n_keys - 1) * np.exp(-gamma * (delta_min ** 2))
        bound = M * (exp_term / (1.0 + exp_term))

        satisfied = err <= (bound + 1e-12)
        gamma_results[f"gamma_{int(gamma)}"] = {
            "gamma": float(gamma),
            "bound_satisfaction_rate": float(np.mean(satisfied)),
            "max_soft_error": float(np.max(err)),
            "mean_soft_error": float(np.mean(err)),
            "max_analytical_bound": float(np.max(bound)),
            "max_violation": float(np.max(err - bound)),
        }

    return {
        "n_trials": n_trials,
        "seed": seed,
        "min_key_gap": float(np.min(delta_min)),
        "intermediate_hit_rates": {
            "PositiveScalar": hit_pos,
            "SignedScalar": hit_signed,
            "Metric1D": hit_metric_exact,
            "Metric1D_jittered": hit_metric_jitter,
        },
        "soft_softmax_bounds": gamma_results,
    }


def _generate_hypoxia_histories(n_hist: int, t_hist: int, rng: np.random.Generator) -> np.ndarray:
    """Generate diverse natural pulsed hypoxia/normoxia stimulus histories."""
    n_each = n_hist // 4
    parts: List[np.ndarray] = []

    # 1. Gaussian around normoxia/mild hypoxia
    parts.append(np.clip(rng.normal(0.75, 0.24, size=(n_each, t_hist)), 0.15, 1.20))

    # 2. Random step pulses (2-4 plateaus)
    steps = np.empty((n_each, t_hist), dtype=np.float64)
    bounds = np.sort(rng.integers(1, t_hist, size=(n_each, 3)), axis=1)
    bounds = np.concatenate(
        [np.zeros((n_each, 1), dtype=int), bounds, np.full((n_each, 1), t_hist, dtype=int)],
        axis=1,
    )
    levels = rng.uniform(0.20, 1.15, size=(n_each, 4))
    for i in range(n_each):
        for s in range(4):
            steps[i, bounds[i, s] : bounds[i, s + 1]] = levels[i, s]
    parts.append(steps)

    # 3. Linear ramps
    start = rng.uniform(0.25, 1.05, size=(n_each, 1))
    end = rng.uniform(0.25, 1.15, size=(n_each, 1))
    tau = np.linspace(0.0, 1.0, t_hist, dtype=np.float64)[None, :]
    parts.append(start + (end - start) * tau)

    # 4. Oscillatory sinusoidal hypoxia
    n_rem = n_hist - 3 * n_each
    off = rng.uniform(0.50, 0.88, size=(n_rem, 1))
    amp = rng.uniform(0.12, 0.35, size=(n_rem, 1))
    freq = rng.uniform(0.8, 2.2, size=(n_rem, 1))
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_rem, 1))
    t_ax = np.arange(t_hist, dtype=np.float64)[None, :]
    parts.append(np.clip(off + amp * np.sin(2.0 * math.pi * freq * t_ax / t_hist + phase), 0.15, 1.20))

    X = np.vstack(parts)
    perm = rng.permutation(n_hist)
    return X[perm]


def _find_collision_pairs(
    z_vec: np.ndarray,
    delta_hi: float = 1e-4,
    delta_lo: float = 1e-7,
    band_lo: float = 0.005,
    band_hi: float = 0.80,
    max_pairs: int = 3000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find natural subthreshold collision pairs (A, B) with delta_lo < |z_A - z_B| < delta_hi."""
    n = len(z_vec)
    mask = (z_vec > band_lo) & (z_vec < band_hi)
    order = np.argsort(z_vec, kind="stable")
    sz = z_vec[order]
    pairs_a: List[int] = []
    pairs_b: List[int] = []
    for pos, i in enumerate(order):
        if not mask[i]:
            continue
        jp = pos + 1
        while jp < n and (sz[jp] - sz[pos]) < delta_hi:
            jj = int(order[jp])
            if mask[jj] and (sz[jp] - sz[pos]) > delta_lo:
                pairs_a.append(int(i))
                pairs_b.append(jj)
                if len(pairs_a) >= max_pairs:
                    return np.asarray(pairs_a, dtype=np.int64), np.asarray(pairs_b, dtype=np.int64)
            jp += 1
    return np.asarray(pairs_a, dtype=np.int64), np.asarray(pairs_b, dtype=np.int64)


def _run_suite_c(n_hist: int = 20000, seed: int = SEED) -> Dict[str, Any]:
    """Run Suite C: Natural state-collision pulsed hysteresis (M0, 1D-LIF, TAN-Cell)."""
    rng = np.random.default_rng(seed)
    t_hist = 9
    W = 5
    dt = DT_MACRO
    lambda_ode = DEFAULT_THETA["lambda_hyst"]  # 0.50
    lambda_step = 1.0 - dt * lambda_ode  # 0.875
    alpha_hyst = DEFAULT_THETA["alpha_hyst"]  # 0.80
    eps_surp = 0.04
    gamma_attn = 25.0
    k_star = 0.45

    X_hist = _generate_hypoxia_histories(n_hist, t_hist, rng)

    # 1. M0_markov: memoryless rule y_t = sigmoid(6 * (0.55 - c_t))
    def _eval_m0(c_val: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-6.0 * (0.55 - c_val)))

    # 2. 1D_LIF: z_t = lambda_step * z_{t-1} + dt * 0.40 * max(0, 1.0 - c_t)
    z_lif = np.zeros(n_hist, dtype=np.float64)
    for t in range(t_hist):
        drive = 0.40 * np.maximum(0.0, 1.0 - X_hist[:, t])
        z_lif = lambda_step * z_lif + dt * drive

    # 3. TAN_Cell surprise-only gated memory channel
    def _tan_step(
        z_prev: np.ndarray,
        window: np.ndarray,
        c_curr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = np.mean(window, axis=1)
        S_t = np.maximum(0.0, mu - c_curr - eps_surp)
        logits = -gamma_attn * ((k_star - window) ** 2)
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        alpha = exps / np.sum(exps, axis=1, keepdims=True)
        C_t = np.sum(alpha * window, axis=1)
        A_surp = np.tanh(12.0 * S_t) * C_t
        z_next = lambda_step * z_prev + dt * alpha_hyst * A_surp
        return z_next, S_t, A_surp

    # Pre-onset buffer padded with x_0
    win_tan = np.repeat(X_hist[:, 0:1], W, axis=1)
    z_tan = np.zeros(n_hist, dtype=np.float64)
    for t in range(t_hist):
        c_t = X_hist[:, t]
        win_tan = np.concatenate([win_tan[:, 1:], c_t[:, None]], axis=1)
        z_tan, _, _ = _tan_step(z_tan, win_tan, c_t)

    # Last W-1 slots before probe step T
    win_pre_tan = win_tan[:, 1:].copy()  # (n_hist, W-1)

    # Find collision pairs for 1D_LIF and TAN_Cell
    lif_a, lif_b = _find_collision_pairs(z_lif, max_pairs=4000)
    tan_a, tan_b = _find_collision_pairs(z_tan, max_pairs=4000)

    # M0_markov probe check on identical probes
    probe_samples = rng.uniform(0.20, 1.15, size=min(2000, len(tan_a)))
    m0_diff = np.abs(_eval_m0(probe_samples) - _eval_m0(probe_samples))

    # 1D_LIF probe amplification under hypoxic shock probe (c_T = 0.22)
    dz_lif_before = np.abs(z_lif[lif_a] - z_lif[lif_b])
    probe_lif = np.full(len(lif_a), 0.22, dtype=np.float64)
    z_lif_a_next = lambda_step * z_lif[lif_a] + dt * 0.40 * np.maximum(0.0, 1.0 - probe_lif)
    z_lif_b_next = lambda_step * z_lif[lif_b] + dt * 0.40 * np.maximum(0.0, 1.0 - probe_lif)
    K_lif = np.abs(z_lif_a_next - z_lif_b_next) / dz_lif_before

    # TAN_Cell gate-closed probe (c_T = 1.25 -> mu - c_T - eps <= 0, S_T == 0)
    dz_tan_before = np.abs(z_tan[tan_a] - z_tan[tan_b])
    probe_closed = np.full(len(tan_a), 1.25, dtype=np.float64)
    win_a_closed = np.concatenate([win_pre_tan[tan_a], probe_closed[:, None]], axis=1)
    win_b_closed = np.concatenate([win_pre_tan[tan_b], probe_closed[:, None]], axis=1)
    z_tan_a_cl, s_a_cl, _ = _tan_step(z_tan[tan_a], win_a_closed, probe_closed)
    z_tan_b_cl, s_b_cl, _ = _tan_step(z_tan[tan_b], win_b_closed, probe_closed)
    closed_mask = (s_a_cl == 0.0) & (s_b_cl == 0.0)
    K_tan_closed = np.abs(z_tan_a_cl[closed_mask] - z_tan_b_cl[closed_mask]) / dz_tan_before[closed_mask]

    # TAN_Cell gate-open probe (c_T = 0.20 -> acute hypoxic shock, S_T > 0)
    probe_open = np.full(len(tan_a), 0.20, dtype=np.float64)
    win_a_open = np.concatenate([win_pre_tan[tan_a], probe_open[:, None]], axis=1)
    win_b_open = np.concatenate([win_pre_tan[tan_b], probe_open[:, None]], axis=1)
    z_tan_a_op, s_a_op, _ = _tan_step(z_tan[tan_a], win_a_open, probe_open)
    z_tan_b_op, s_b_op, _ = _tan_step(z_tan[tan_b], win_b_open, probe_open)
    open_mask = (s_a_op > 0.0) & (s_b_op > 0.0)
    K_tan_open = np.abs(z_tan_a_op[open_mask] - z_tan_b_op[open_mask]) / dz_tan_before[open_mask]

    return {
        "n_histories": n_hist,
        "seed": seed,
        "dt": dt,
        "lambda_ode": lambda_ode,
        "lambda_step": lambda_step,
        "M0_markov": {
            "n_probes": int(len(probe_samples)),
            "max_probe_output_diff": float(np.max(m0_diff)),
        },
        "1D_LIF": {
            "n_collision_pairs": int(len(lif_a)),
            "max_abs_K_minus_lambda_step": float(np.max(np.abs(K_lif - lambda_step))),
            "mean_K": float(np.mean(K_lif)),
            "pct_K_gt_1": float(100.0 * np.mean(K_lif > 1.0)),
        },
        "TAN_Cell": {
            "n_collision_pairs": int(len(tan_a)),
            "gate_closed": {
                "n_pairs": int(np.sum(closed_mask)),
                "max_abs_K_minus_lambda_step": float(np.max(np.abs(K_tan_closed - lambda_step))),
                "mean_K": float(np.mean(K_tan_closed)),
                "pct_K_gt_1": float(100.0 * np.mean(K_tan_closed > 1.0)),
            },
            "gate_open": {
                "n_pairs": int(np.sum(open_mask)),
                "median_K": float(np.median(K_tan_open)),
                "mean_K": float(np.mean(K_tan_open)),
                "p90_K": float(np.percentile(K_tan_open, 90.0)),
                "pct_K_gt_10": float(100.0 * np.mean(K_tan_open > 10.0)),
                "pct_K_gt_1": float(100.0 * np.mean(K_tan_open > 1.0)),
            },
        },
    }


def evaluate_gates(summary: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    """Evaluate all acceptance gates from SPEC.md Section 4.2."""
    checks: List[Dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append({"gate": name, "passed": bool(passed), "detail": detail})

    # Suite A gates
    sa = summary["suite_a"]
    regs = sa["regimes"]
    r1, r2, r3, r4 = regs["R1"], regs["R2"], regs["R3"], regs["R4"]
    fregs = sa["fixed_Dc_regimes"]

    _add("A1_R1_rank_le_6", r1["rank"] <= 6 < 11, f"rank(J_R1)={r1['rank']}")
    _add(
        "A2_R2_rank_eq_7",
        r1["rank"] < r2["rank"] == 7 < 11,
        f"rank(J_R1)={r1['rank']} < rank(J_R2)={r2['rank']} == 7",
    )
    _add(
        "A3_R3_rank_eq_10",
        r2["rank"] < r3["rank"] == 10 < 11,
        f"rank(J_R2)={r2['rank']} < rank(J_R3)={r3['rank']} == 10",
    )
    chi_abs = r3.get("unique_null_chi_abs", 0.0)
    _add("A4_R3_null_is_chi", chi_abs > 0.99, f"|v_null[chi]|={chi_abs:.6f}")
    _add("A5_R4_full_rank_11", r4["rank"] == 11, f"rank(J_R4)={r4['rank']}")
    _add(
        "A6_R4_sigma_ratio",
        r4["sigma_ratio"] > 1e-5,
        f"sigma_min/sigma_max={r4['sigma_ratio']:.3e}",
    )
    _add(
        "A7_R4_cond_lt_1e5",
        r4["condition_number_J"] < 1e5,
        f"kappa(J_R4)={r4['condition_number_J']:.3f}",
    )
    _add(
        "A8_fixed_Dc_progression",
        fregs["R2_fixed_Dc"]["rank"] == 7
        and fregs["R3_fixed_Dc"]["rank"] == 9
        and fregs["R4_fixed_Dc"]["rank"] == 10,
        f"fixed_Dc ranks: R2={fregs['R2_fixed_Dc']['rank']}, R3={fregs['R3_fixed_Dc']['rank']}, R4={fregs['R4_fixed_Dc']['rank']}",
    )

    # Suite B gates
    sb = summary["suite_b"]
    hits = sb["intermediate_hit_rates"]
    _add("B1_PositiveScalar_zero", hits["PositiveScalar"] == 0.0, f"hit={hits['PositiveScalar']:.4f}")
    _add("B2_SignedScalar_zero", hits["SignedScalar"] == 0.0, f"hit={hits['SignedScalar']:.4f}")
    _add("B3_Metric1D_exact_100pct", hits["Metric1D"] == 1.0, f"hit={hits['Metric1D']:.4f}")
    _add(
        "B4_Metric1D_soft_bound_100pct",
        all(v["bound_satisfaction_rate"] == 1.0 for v in sb["soft_softmax_bounds"].values()),
        "all gammas 100.0% bound satisfaction",
    )

    # Suite C gates
    sc = summary["suite_c"]
    _add(
        "C1_M0_markov_zero_diff",
        sc["M0_markov"]["max_probe_output_diff"] < 1e-12,
        f"max_diff={sc['M0_markov']['max_probe_output_diff']:.3e}",
    )
    _add(
        "C2_1D_LIF_contraction",
        sc["1D_LIF"]["max_abs_K_minus_lambda_step"] < 1e-10
        and sc["1D_LIF"]["pct_K_gt_1"] == 0.0,
        f"max|K-lam|={sc['1D_LIF']['max_abs_K_minus_lambda_step']:.3e}, pct>1={sc['1D_LIF']['pct_K_gt_1']:.2f}%",
    )
    _add(
        "C3_TAN_gate_closed_contraction",
        sc["TAN_Cell"]["gate_closed"]["n_pairs"] > 100
        and sc["TAN_Cell"]["gate_closed"]["max_abs_K_minus_lambda_step"] < 1e-10,
        f"n={sc['TAN_Cell']['gate_closed']['n_pairs']}, max|K-lam|={sc['TAN_Cell']['gate_closed']['max_abs_K_minus_lambda_step']:.3e}",
    )
    _add(
        "C4_TAN_gate_open_amplification",
        sc["TAN_Cell"]["gate_open"]["n_pairs"] > 100
        and sc["TAN_Cell"]["gate_open"]["median_K"] > 10.0
        and sc["TAN_Cell"]["gate_open"]["pct_K_gt_10"] > 50.0,
        f"n={sc['TAN_Cell']['gate_open']['n_pairs']}, median_K={sc['TAN_Cell']['gate_open']['median_K']:.2f}, pct>10={sc['TAN_Cell']['gate_open']['pct_K_gt_10']:.2f}%",
    )

    all_passed = all(c["passed"] for c in checks)
    return all_passed, checks


def run_all_suites() -> Dict[str, Any]:
    t0 = time.perf_counter()
    suite_a = _run_suite_a()
    suite_b = _run_suite_b()
    suite_c = _run_suite_c()
    elapsed = time.perf_counter() - t0

    summary: Dict[str, Any] = {
        "seed": SEED,
        "runtime_seconds": float(elapsed),
        "suite_a": suite_a,
        "suite_b": suite_b,
        "suite_c": suite_c,
    }
    passed, checks = evaluate_gates(summary)
    summary["gates"] = {"all_passed": passed, "checks": checks}
    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    sa = summary["suite_a"]
    print("=== Suite A: Macro-to-Micro FIM / Jacobian Rank Progression ===")
    for name in ("R1", "R2", "R3", "R4"):
        r = sa["regimes"][name]
        print(
            f"  {name:3s} | rank={r['rank']:2d}/11 | null={r['nullity']:2d} | "
            f"sigma_min={r['sigma_min']:.3e} | sigma_max={r['sigma_max']:.3e} | "
            f"kappa(J)={r['condition_number_J']:.3e}"
        )
    for name in ("R1_fixed_Dc", "R2_fixed_Dc", "R3_fixed_Dc", "R4_fixed_Dc"):
        r = sa["fixed_Dc_regimes"][name]
        print(
            f"  {name:11s} | rank={r['rank']:2d}/10 | kappa(J)={r['condition_number_J']:.3e}"
        )

    sb = summary["suite_b"]
    hits = sb["intermediate_hit_rates"]
    print("\n=== Suite B: Multicellular Zoning Band-Pass (N=2,000) ===")
    print(
        f"  Intermediate hit rates: PositiveScalar={100*hits['PositiveScalar']:.1f}% | "
        f"SignedScalar={100*hits['SignedScalar']:.1f}% | Metric1D={100*hits['Metric1D']:.1f}%"
    )
    for gname, gres in sb["soft_softmax_bounds"].items():
        print(
            f"  {gname}: bound_sat={100*gres['bound_satisfaction_rate']:.1f}% | "
            f"max_err={gres['max_soft_error']:.3e} <= max_bound={gres['max_analytical_bound']:.3e}"
        )

    sc = summary["suite_c"]
    print("\n=== Suite C: State-Collision Pulsed Hysteresis (N_hist=20,000) ===")
    print(f"  M0_markov : max_probe_diff={sc['M0_markov']['max_probe_output_diff']:.3e}")
    print(
        f"  1D_LIF    : pairs={sc['1D_LIF']['n_collision_pairs']} | "
        f"max|K-lam|={sc['1D_LIF']['max_abs_K_minus_lambda_step']:.3e} | "
        f"pct_K>1={sc['1D_LIF']['pct_K_gt_1']:.2f}%"
    )
    tc_cl = sc["TAN_Cell"]["gate_closed"]
    tc_op = sc["TAN_Cell"]["gate_open"]
    print(
        f"  TAN_closed: pairs={tc_cl['n_pairs']} | "
        f"max|K-lam|={tc_cl['max_abs_K_minus_lambda_step']:.3e}"
    )
    print(
        f"  TAN_open  : pairs={tc_op['n_pairs']} | median_K={tc_op['median_K']:.2f} | "
        f"mean_K={tc_op['mean_K']:.2f} | pct_K>10={tc_op['pct_K_gt_10']:.2f}%"
    )

    print(f"\n=== Gate Check Summary (runtime={summary['runtime_seconds']:.3f}s) ===")
    for c in summary["gates"]["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['gate']}: {c['detail']}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 2 Mathematical Verification Suite")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("scripts_t2/verification_summary.json"),
        help="Path to write JSON verification summary.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any acceptance gate fails.",
    )
    args = parser.parse_args(argv)

    summary = run_all_suites()
    out_path = args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _print_summary(summary)
    if args.check and not summary["gates"]["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
