"""Unified Runner for Track 3 Executable Numerical Verification Suite (scripts_t3).

Runs:
  - One-time HardDiscreteSimulator Numba warmup
  - Exp 1: Coupled PDE-Agent Positive Invariance, Lyapunov Dissipation & Sub-Stepping
  - Exp 2: Soft-Biomass <-> Hard-Discrete O(N) W_1 Scaling & Breakdown Regimes
  - Exp 3: Anti-Reward-Hacking Bounds & Verifier Trust Diagnostics

Usage:
  python theory_teamwork/scripts_t3/run_all_t3.py --out-json theory_teamwork/scripts_t3/t3_verification_results.json
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for p in (str(_SCRIPT_DIR), str(_SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp1_pde_lyapunov_cfl import run_exp1  # noqa: E402
from exp2_soft_to_discrete_w1 import run_exp2  # noqa: E402
from exp3_anti_reward_hacking import run_exp3  # noqa: E402
from tan_tissue.config import SimConfig  # noqa: E402
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights  # noqa: E402
from tan_tissue.models import M0MarkovMLP, M1OverparamMLP, M3TANCell  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


def _default_out_json() -> str:
    return str(_SCRIPT_DIR / "t3_verification_results.json")


def _warmup_numba_kernels(cfg: SimConfig) -> float:
    t0 = time.perf_counter()
    for cls in (M3TANCell, M0MarkovMLP, M1OverparamMLP):
        m = cls(cfg)
        m.eval()
        sim = HardDiscreteSimulator(cfg, extract_m3_numpy_weights(m), max_cells=64)
        sim.warmup()
    return float(time.perf_counter() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 3 Verification Suite (exp1, exp2, exp3).")
    parser.add_argument("--out-json", type=str, default=_default_out_json(), help="Path to output JSON artifact.")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic RNG seed.")
    args = parser.parse_args()

    t_total_start = time.perf_counter()
    cfg = SimConfig()

    print(f"[Track 3] Starting verification suite (seed={args.seed})...", flush=True)
    warmup_s = _warmup_numba_kernels(cfg)
    print(f"[Track 3] Numba warmup complete in {warmup_s:.2f}s", flush=True)

    print("[Track 3] Running Exp 1 (PDE CFL, Lyapunov Dissipation & Mechanics)...", flush=True)
    res_exp1 = run_exp1(seed=args.seed, warmup_done=True)
    print(
        f"  -> Exp 1: passed={res_exp1['passed']} ({res_exp1['runtime_s']:.2f}s) | "
        f"M3_z_final={res_exp1['exp1b_latent_lyapunov']['m3_z_inf_final']:.4f} <= B_z={res_exp1['exp1b_latent_lyapunov']['B_z']:.4f} | "
        f"1000-step N={res_exp1['exp1c_mechanics_and_rollout']['rollout_1000_steps']['n_final']} "
        f"overflow={res_exp1['exp1c_mechanics_and_rollout']['rollout_1000_steps']['slot_overflow_count']}",
        flush=True,
    )

    print("[Track 3] Running Exp 2 (O(N) Soft-to-Discrete W_1 & Failure Regimes)...", flush=True)
    res_exp2 = run_exp2(seed=args.seed)
    e2a = res_exp2["exp2a_w1_scaling"]
    print(
        f"  -> Exp 2: passed={res_exp2['passed']} ({res_exp2['runtime_s']:.2f}s) | "
        f"beta_radial={e2a['fitted_beta_radial_w1']:.3f}, beta_s2d={e2a['fitted_beta_sliced_2d_w1']:.3f}, "
        f"delta_split={e2a['synchronous_wdiv_splitting_floor']['delta_split_biomass_max_over_N0']:.4f}",
        flush=True,
    )

    print("[Track 3] Running Exp 3 (Anti-Reward-Hacking & Trust Diagnostics)...", flush=True)
    res_exp3 = run_exp3(seed=args.seed)
    p_res = res_exp3["primary_frozen_verifier_search"]
    diag = res_exp3["verifier_trust_diagnostics"]
    print(
        f"  -> Exp 3: passed={res_exp3['passed']} ({res_exp3['runtime_s']:.2f}s) | "
        f"Delta_hack(M3={p_res['M3']['exploitation_gap_Delta_hack']:.2f}, "
        f"M1={p_res['M1']['exploitation_gap_Delta_hack']:.2f}, "
        f"LargeMLP={p_res['LargeBlackBoxMLP']['exploitation_gap_Delta_hack']:.2f}) | "
        f"AUROC(D_OOD={diag['auroc']['D_OOD_m3_extreme_ood_vs_id']:.3f}, "
        f"R_cons={diag['auroc']['R_cons_blackbox_hack_vs_id']:.3f})",
        flush=True,
    )

    total_runtime_s = float(time.perf_counter() - t_total_start)
    all_passed = bool(res_exp1["passed"] and res_exp2["passed"] and res_exp3["passed"])

    payload: Dict[str, Any] = {
        "meta": {
            "seed": int(args.seed),
            "warmup_s": warmup_s,
            "total_runtime_s": total_runtime_s,
            "all_passed": all_passed,
        },
        "exp1": res_exp1,
        "exp2": res_exp2,
        "exp3": res_exp3,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Track 3] Saved JSON to {out_path} | total_runtime_s={total_runtime_s:.2f}s | ALL_PASSED={all_passed}",
        flush=True,
    )
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
