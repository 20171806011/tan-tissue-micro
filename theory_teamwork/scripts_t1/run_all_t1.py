"""Master Runner for Track 1 Verification Suite (M1).

Executes:
1. verify_mori_zwanzig.py
2. verify_kernel_compression.py
3. verify_tan_cell_budget.py

Validates all assertions, prints concise summary, and writes deterministic
machine-readable output to t1_results_summary.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_kernel_compression
import verify_mori_zwanzig
import verify_tan_cell_budget


def main() -> int:
    t_start = time.perf_counter()

    res_mz = verify_mori_zwanzig.run()
    res_kc = verify_kernel_compression.run()
    res_tb = verify_tan_cell_budget.run()

    assert res_mz["status"] == "PASS"
    assert res_kc["status"] == "PASS"
    assert res_tb["status"] == "PASS"

    total_elapsed = round(time.perf_counter() - t_start, 3)

    summary = {
        "seed": 20261225,
        "overall_status": "PASS",
        "total_elapsed_sec": total_elapsed,
        "verify_mori_zwanzig": res_mz,
        "verify_kernel_compression": res_kc,
        "verify_tan_cell_budget": res_tb,
    }

    out_path = SCRIPTS_DIR / "t1_results_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp verification summary
    print("=" * 72)
    print("Track 1 Verification Suite (M1): ALL CHECKS PASSED")
    print("=" * 72)
    lin = res_mz["linear_ode_vs_mz_equivalence"]
    print(f"[1a] Symbolic SymPy MZ residual = {res_mz['symbolic_mz']['symbolic_ds1_df2_laplace_residual']}")
    print(f"[1b] Linear ODE vs MZ convolution max abs err = {lin['max_abs_error']:.3e}")
    for gap, gres in res_mz["nonlinear_fast_slow_benchmark"]["results_by_gap"].items():
        print(
            f"[1c] Nonlinear MZ (gap={gap}): Markov RMSE={gres['markov_rmse']:.5f}, "
            f"Leaky RMSE={gres['leaky_rmse']:.5f}, "
            f"TAN(W=16) RMSE={gres['tan_rmse_by_W']['16']:.5f} "
            f"(-{gres['tan_w16_reduction_vs_markov_pct']:.1f}%)"
        )
    col = res_mz["nonlinear_fast_slow_benchmark"]["natural_collision"]
    print(
        f"[1d] Natural collision ratio: K_mean={col['K_collision_mean']:.2f}, "
        f"K_median={col['K_collision_median']:.2f} vs Markov K_mean={col['K_markov_mean']:.2f}"
    )

    hyp = res_kc["hypoxia_hysteresis_addressing"]
    print(
        f"[2a] Kernel discretization orders: Riemann={res_kc['within_window_discretization']['empirical_order_riemann']:.3f}, "
        f"Trapezoidal={res_kc['within_window_discretization']['empirical_order_trapezoidal']:.3f}"
    )
    print(
        f"[2b] 3-Regime Hypoxia Addressing (3,000 trials): "
        f"1D-Metric mid={hyp['ScalarMetricAttention']['intermediate_hit_pct']:.1f}% | "
        f"PosScalar mid={hyp['PositiveScalarKernel']['intermediate_hit_pct']:.1f}% | "
        f"SignedScalar mid={hyp['SignedScalarKernel']['intermediate_hit_pct']:.1f}%"
    )

    pa = res_tb["parameter_accounting"]
    mcts = res_tb["radial_mcts_five_checks"]
    print(
        f"[3a] TAN-Cell canonical params: explicit={pa['P_explicit']}, "
        f"formula={pa['P_closed_form']} (viable sweep configs: {pa['sweep_viable_in_300_1200']}/{pa['sweep_total_configs']})"
    )
    print(
        f"[3b] 1D Radial MCTS 5 checks: zones={mcts['check1_metabolic_zoning']['zone_shell_counts']}, "
        f"min_c={mcts['check2_michaelis_menten_positivity']['min_concentration_all_shells_steps']:.3e}, "
        f"hyst_gap={mcts['check4_hypoxia_hysteresis_vs_markov_collapse']['tan_pi_l2_gap']:.3f} "
        f"(Markov={mcts['check4_hypoxia_hysteresis_vs_markov_collapse']['markov_ablation_pi_l2_gap']:.1e})"
    )
    print(f"Summary saved to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
