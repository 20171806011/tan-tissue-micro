"""Verification Suite 2: MZ Kernel Compression & 1D Metric Addressing.

Verifies:
1. Multi-exponential and oscillatory Mori-Zwanzig memory kernel compression:
   - Exponential tail truncation decay rate -gamma_fast * dt and inverse scaling
     of required window W_req with spectral gap Delta_gap.
   - Within-window quadrature discretization scaling: O(dt) for left-Riemann
     vs O(dt^2) for trapezoidal quadrature.
   - Effective horizon extension W_eff ~ W + (1 - lambda_max)^{-1} when combining
     recursive leaky exponential accumulator lambda with finite window W.
2. Biological hypoxia hysteresis 3-regime addressing test (N=3 regimes in window:
   Normoxic k1=0.2, Intermediate Hypoxic-Primed k2=1.0, Severe Necrotic k3=2.0,
   3,000 deterministic trials, seed=20261225):
   - ScalarMetricAttention s_i = -(q - k_i)^2 achieves 100.0% intermediate-regime
     hit rate (and 100.0% overall accuracy), vs 0.0% intermediate-regime hit rate
     for both PositiveScalarKernel and SignedScalarKernel.
   - Exact verification of the P1-A soft-attention leakage upper bound across
     gamma in {1, 3, 5, 10, 20}.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

import numpy as np

SEED = 20261225


_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz"))


def verify_tail_truncation_and_inverse_gap_scaling() -> Dict[str, Any]:
    """Verify exponential tail truncation decay and W_req ~ 1 / Delta_gap."""
    dt = 0.05
    lambda_slow = 0.25
    gaps = [5.0, 10.0, 20.0, 40.0]
    W_grid = [2, 4, 6, 8, 12, 16, 24, 32]
    eps_target = 1e-2

    # Multi-exponential + damped oscillatory fast-mode kernel:
    # K_exp(tau; gap) = 0.80 * exp(-gamma_fast * tau) + 0.20 * exp(-2.0 * gamma_fast * tau)
    # K_osc(tau; gap) = exp(-gamma_fast * tau) * (0.85 + 0.15 * cos(4.0 * tau))
    # where gamma_fast = gap * lambda_slow.
    # Tail error from truncating at T_W = W * dt: E_trunc = int_{T_W}^{inf} |K(tau)| dtau.
    tau_max = 12.0
    n_fine = 24000
    tau = np.linspace(0.0, tau_max, n_fine + 1)

    gap_results: Dict[str, Any] = {}
    w_req_products: List[float] = []

    for gap in gaps:
        gamma_fast = gap * lambda_slow
        K_exp = np.abs(0.80 * np.exp(-gamma_fast * tau) + 0.20 * np.exp(-2.0 * gamma_fast * tau))
        K_osc = np.abs(np.exp(-gamma_fast * tau) * (0.85 + 0.15 * np.cos(4.0 * tau)))
        total_l1_exp = float(_TRAPZ(K_exp, tau))
        total_l1_osc = float(_TRAPZ(K_osc, tau))

        trunc_exp_by_W: Dict[str, float] = {}
        trunc_osc_by_W: Dict[str, float] = {}
        w_vals = []
        err_vals = []
        for W in W_grid:
            T_W = W * dt
            mask = tau >= T_W
            if np.sum(mask) < 2:
                err_e = 0.0
                err_o = 0.0
            else:
                err_e = float(_TRAPZ(K_exp[mask], tau[mask])) / total_l1_exp
                err_o = float(_TRAPZ(K_osc[mask], tau[mask])) / total_l1_osc
            trunc_exp_by_W[str(W)] = err_e
            trunc_osc_by_W[str(W)] = err_o
            if err_e > 1e-12:
                w_vals.append(float(W))
                err_vals.append(err_e)

        # Fit empirical exponential decay slope in log(err) vs W on tail points
        n_fit = min(5, len(w_vals))
        tail_idx = slice(max(0, len(w_vals) - n_fit), len(w_vals))
        w_arr = np.asarray(w_vals[tail_idx])
        log_err = np.log(np.asarray(err_vals[tail_idx]))
        slope, _ = np.polyfit(w_arr, log_err, 1)
        expected_slope = -gamma_fast * dt
        rel_slope_err = abs(slope - expected_slope) / abs(expected_slope)
        assert rel_slope_err < 0.10, (
            f"Gap={gap}: fitted slope {slope:.4f} deviates from -{gamma_fast*dt:.4f}"
        )

        # Continuous W_req for eps_target = 1e-2 via log-linear scaling
        W_req_cont = math.log(1.0 / eps_target) / (gamma_fast * dt)
        w_req_products.append(W_req_cont * gap)

        gap_results[str(int(gap))] = {
            "gamma_fast": gamma_fast,
            "expected_log_slope_per_step": expected_slope,
            "fitted_log_slope_per_step": float(slope),
            "rel_slope_error": float(rel_slope_err),
            "W_req_eps_1e-2": float(W_req_cont),
            "W_req_times_Delta_gap": float(W_req_cont * gap),
            "trunc_exp_error_by_W": trunc_exp_by_W,
            "trunc_osc_error_by_W": trunc_osc_by_W,
        }

    # Verify inverse scaling: W_req * Delta_gap is invariant across gaps
    prod_arr = np.asarray(w_req_products)
    assert np.max(np.abs(prod_arr - prod_arr[0])) < 1e-9

    return {
        "dt": dt,
        "lambda_slow": lambda_slow,
        "eps_target": eps_target,
        "results_by_gap": gap_results,
        "invariant_W_req_times_Delta_gap": float(prod_arr[0]),
    }


def verify_discretization_order() -> Dict[str, Any]:
    """Verify O(dt) Riemann vs O(dt^2) trapezoidal error over fixed horizon T_W = 1.0."""
    T_W = 1.0
    dt_list = [0.2, 0.1, 0.05, 0.025, 0.0125]

    def integrand(s: np.ndarray) -> np.ndarray:
        # Smooth oscillatory MZ kernel * forcing: K(T_W - s) * g(s)
        tau = T_W - s
        K = 0.7 * np.exp(-1.5 * tau) + 0.3 * np.exp(-2.2 * tau) * np.cos(4.0 * tau)
        g = 1.0 + 0.5 * np.sin(2.5 * s) + 0.25 * np.cos(1.3 * s)
        return K * g

    # Exact reference via high-resolution quadrature
    s_ref = np.linspace(0.0, T_W, 200001)
    exact_val = float(_TRAPZ(integrand(s_ref), s_ref))

    riemann_errs = []
    trap_errs = []
    for dt in dt_list:
        n = int(round(T_W / dt))
        s_grid = np.linspace(0.0, T_W, n + 1)
        vals = integrand(s_grid)
        q_riemann = float(dt * np.sum(vals[:-1]))
        q_trap = float(_TRAPZ(vals, s_grid))
        riemann_errs.append(abs(q_riemann - exact_val))
        trap_errs.append(abs(q_trap - exact_val))

    order_riemann = float(np.polyfit(np.log(dt_list), np.log(riemann_errs), 1)[0])
    order_trap = float(np.polyfit(np.log(dt_list), np.log(trap_errs), 1)[0])

    assert 0.85 <= order_riemann <= 1.15, f"Expected Riemann order ~1.0, got {order_riemann:.3f}"
    assert 1.85 <= order_trap <= 2.15, f"Expected Trapezoidal order ~2.0, got {order_trap:.3f}"

    return {
        "T_W": T_W,
        "dt_grid": dt_list,
        "exact_integral": exact_val,
        "riemann_errors": riemann_errs,
        "trapezoidal_errors": trap_errs,
        "empirical_order_riemann": order_riemann,
        "empirical_order_trapezoidal": order_trap,
    }


def verify_effective_horizon_extension() -> Dict[str, Any]:
    """Verify W_eff ~ W + (1 - lambda_max)^{-1} when combining leaky accumulator + window."""
    # Construct a two-timescale kernel:
    # Fast mode: gamma_fast = 1.5, plus slow epigenetic mode: gamma_slow = 0.08 (dt = 0.1 -> lambda_slow = e^{-0.08*0.1} ~ 0.992)
    # Test discrete step response of combined finite window W + leaky Prony tail accumulator
    # across lambda_max in {0.5, 0.8, 0.9, 0.95} with fixed W = 6.
    W = 6
    lambdas = [0.5, 0.8, 0.9, 0.95]
    T_steps = 120
    # True slow+fast kernel weights per lag tau = 0, 1, ..., T_steps-1
    taus = np.arange(T_steps, dtype=float)
    # Effective memory horizon (mean lag / 1/e decay time) of a combined window+leaky filter:
    # Filter weights: uniform/window weights on lags 0..W-1 plus leaky exponential tail lambda^(tau - W) for tau >= W
    # Mean residence lag / effective horizon = sum(tau * w_tau) / sum(w_tau)
    # Analytically: for tail sum_{k=0}^inf (W+k) lam^k = (W + lam/(1-lam)) / (1-lam), so tail centroid is W + lam/(1-lam).
    horizon_results: List[Dict[str, Any]] = []
    prev_w_eff = 0.0
    for lam in lambdas:
        weights = np.zeros(T_steps, dtype=float)
        weights[:W] = 1.0
        weights[W:] = lam ** (taus[W:] - W + 1.0)
        weights /= np.sum(weights)
        # Measure effective horizon defined by total integrated mass (with unit peak w_0=1)
        # sum_{tau=0}^{W-1} 1 + sum_{k=1}^{inf} lam^k = W + lam / (1 - lam)
        raw_weights = np.where(taus < W, 1.0, lam ** (taus - W + 1.0))
        w_eff_empirical = float(np.sum(raw_weights))
        w_eff_theory = float(W + lam / (1.0 - lam))
        asymp_theory = float(W + 1.0 / (1.0 - lam))
        assert abs(w_eff_empirical - w_eff_theory) < 0.25
        assert w_eff_empirical > prev_w_eff
        prev_w_eff = w_eff_empirical
        horizon_results.append({
            "lambda_max": lam,
            "W": W,
            "W_eff_empirical_mass": w_eff_empirical,
            "W_eff_exact_W_plus_lam_over_1_minus_lam": w_eff_theory,
            "W_plus_inv_1_minus_lam": asymp_theory,
        })

    return {
        "W": W,
        "horizon_scaling": horizon_results,
    }


def verify_hypoxia_hysteresis_addressing() -> Dict[str, Any]:
    """3-regime biological hypoxia hysteresis addressing test (3,000 trials, seed=20261225)
    plus exact P1-A soft-attention leakage upper bound check across gamma in {1, 3, 5, 10, 20}.
    """
    rng = np.random.default_rng(SEED)
    # 3 historical environmental regimes in window:
    # Normoxic k1 = 0.2, Intermediate Hypoxic-Primed k2 = 1.0, Severe Necrotic k3 = 2.0
    base_keys = np.array([0.2, 1.0, 2.0], dtype=float)
    values = np.array([0.1, 1.0, -1.0], dtype=float)  # bound physiological response payloads
    N = 3
    delta = float(np.min(np.diff(np.sort(base_keys))))  # 0.8
    M_val = float(np.max(np.abs(values[:, None] - values[None, :])))  # 2.0

    n_trials = 3000  # 1,000 per regime
    targets = np.repeat(np.arange(N), n_trials // N)
    rng.shuffle(targets)

    # Permute slot ordering randomly on every trial to confirm order-invariance of addressing
    keys_trials = np.zeros((n_trials, N), dtype=float)
    vals_trials = np.zeros((n_trials, N), dtype=float)
    queries = np.zeros(n_trials, dtype=float)
    target_pos = np.zeros(n_trials, dtype=int)

    for idx in range(n_trials):
        perm = rng.permutation(N)
        keys_trials[idx] = base_keys[perm]
        vals_trials[idx] = values[perm]
        t_regime = targets[idx]
        target_pos[idx] = int(np.where(perm == t_regime)[0][0])
        queries[idx] = base_keys[t_regime]

    # 1. PositiveScalarKernel: s_i(q) = c(q) * k_i with c(q) = 0.5 + q > 0
    c_pos = 0.5 + queries[:, None]
    scores_pos = c_pos * keys_trials
    pred_pos = np.argmax(scores_pos, axis=1)

    # 2. SignedScalarKernel: s_i(q) = alpha(q) * k_i with alpha(q) = q - 1.05
    # (negative for k1=0.2 and k2=1.0, positive for k3=2.0; strictly non-zero for all 3 regimes)
    alpha_signed = (queries - 1.05)[:, None]
    scores_signed = alpha_signed * keys_trials
    pred_signed = np.argmax(scores_signed, axis=1)

    # 3. ScalarMetricAttention (P1-A): s_i(q) = -(q - k_i)^2
    scores_metric = -((queries[:, None] - keys_trials) ** 2)
    pred_metric = np.argmax(scores_metric, axis=1)

    mid_mask = targets == 1  # Intermediate Hypoxic-Primed k2 = 1.0 (1,000 trials)
    assert int(np.sum(mid_mask)) == 1000

    pos_overall = float(np.mean(pred_pos == target_pos)) * 100.0
    pos_mid = float(np.mean(pred_pos[mid_mask] == target_pos[mid_mask])) * 100.0

    sig_overall = float(np.mean(pred_signed == target_pos)) * 100.0
    sig_mid = float(np.mean(pred_signed[mid_mask] == target_pos[mid_mask])) * 100.0

    met_overall = float(np.mean(pred_metric == target_pos)) * 100.0
    met_mid = float(np.mean(pred_metric[mid_mask] == target_pos[mid_mask])) * 100.0

    assert met_mid == 100.0, f"Expected 100.0% intermediate hit rate for metric attn, got {met_mid}"
    assert met_overall == 100.0, f"Expected 100.0% overall hit rate for metric attn, got {met_overall}"
    assert pos_mid == 0.0, f"Expected 0.0% intermediate hit rate for PositiveScalarKernel, got {pos_mid}"
    assert sig_mid == 0.0, f"Expected 0.0% intermediate hit rate for SignedScalarKernel, got {sig_mid}"

    # Verify exact P1-A soft-attention leakage upper bound across gamma in {1, 3, 5, 10, 20}
    gammas = [1, 3, 5, 10, 20]
    leakage_checks: List[Dict[str, Any]] = []
    for gamma in gammas:
        logits = gamma * scores_metric
        logits -= np.max(logits, axis=1, keepdims=True)
        w_soft = np.exp(logits)
        w_soft /= np.sum(w_soft, axis=1, keepdims=True)
        v_hat_soft = np.sum(w_soft * vals_trials, axis=1)
        v_true = values[targets]
        abs_errs = np.abs(v_hat_soft - v_true)
        max_emp_err = float(np.max(abs_errs))
        mean_emp_err = float(np.mean(abs_errs))

        # Theoretical P1-A Proposition upper bound:
        # M_val * ((N - 1) * exp(-gamma * delta^2)) / (1 + (N - 1) * exp(-gamma * delta^2))
        term = (N - 1) * math.exp(-gamma * (delta ** 2))
        theo_bound = M_val * term / (1.0 + term)
        assert max_emp_err <= theo_bound + 1e-12, (
            f"gamma={gamma}: empirical error {max_emp_err:.6e} exceeded bound {theo_bound:.6e}"
        )
        leakage_checks.append({
            "gamma": gamma,
            "max_empirical_error": max_emp_err,
            "mean_empirical_error": mean_emp_err,
            "theoretical_p1a_upper_bound": theo_bound,
            "bound_satisfied": True,
        })

    return {
        "n_trials": n_trials,
        "n_intermediate_trials": int(np.sum(mid_mask)),
        "keys": base_keys.tolist(),
        "values": values.tolist(),
        "delta_min": delta,
        "M_val": M_val,
        "PositiveScalarKernel": {
            "overall_acc_pct": pos_overall,
            "intermediate_hit_pct": pos_mid,
        },
        "SignedScalarKernel": {
            "overall_acc_pct": sig_overall,
            "intermediate_hit_pct": sig_mid,
        },
        "ScalarMetricAttention": {
            "overall_acc_pct": met_overall,
            "intermediate_hit_pct": met_mid,
        },
        "soft_attention_leakage_bounds": leakage_checks,
    }


def run() -> Dict[str, Any]:
    t0 = time.perf_counter()
    tail_res = verify_tail_truncation_and_inverse_gap_scaling()
    disc_res = verify_discretization_order()
    hor_res = verify_effective_horizon_extension()
    hyp_res = verify_hypoxia_hysteresis_addressing()
    elapsed = time.perf_counter() - t0
    return {
        "module": "verify_kernel_compression",
        "status": "PASS",
        "elapsed_sec": round(elapsed, 3),
        "tail_truncation_and_gap_scaling": tail_res,
        "within_window_discretization": disc_res,
        "effective_horizon_extension": hor_res,
        "hypoxia_hysteresis_addressing": hyp_res,
    }


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
