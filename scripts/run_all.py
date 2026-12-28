#!/usr/bin/env python3
"""End-to-end 4-stage verification pipeline runner for TAN-Cell.

Usage:
    python scripts/run_all.py --output-dir results [--quick] [--data-dir PATH]
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numba  # noqa: E402
import torch  # noqa: E402

from tan_tissue.experiments.step1_ablation import run_step1_ablation  # noqa: E402
from tan_tissue.experiments.step2_generalization import run_step2_generalization  # noqa: E402
from tan_tissue.experiments.step3_wetlab import run_step3_wetlab  # noqa: E402
from tan_tissue.experiments.step4_scaling import run_step4_scaling  # noqa: E402


def _fmt(val: object, spec: str = ".4f") -> str:
    try:
        return format(float(val), spec)
    except (TypeError, ValueError):
        return str(val)


def build_verification_report(
    out_dir: Path,
    res1: dict,
    res2: dict,
    res3: dict,
    res4: dict,
    timings: dict[str, float],
    quick: bool,
) -> str:
    """Build VERIFICATION_REPORT.md summarizing Steps 1-4 and Acceptance Criteria."""
    p_counts = res1["param_counts"]
    m3_params = int(p_counts["M3"])
    step1_winner = res1["winner"]
    ac1_pass = (m3_params < 1000) and (step1_winner == "M3")

    su = res2["scale_up"]
    wc = res2["wedge_cut"]
    od = res2["ood_drug"]
    rh = res2["reward_hacking"]
    ac2_pass = (
        bool(su["reached_target"])
        and bool(su["three_layer_emergence"])
        and float(wc["final_angular_gap_fill_fraction"]) >= 0.70
        and bool(wc["three_layer_restored"])
        and (od["winner"] == "M3")
        and float(rh["M3"]["conservation_violation_rate"]) == 0.0
        and float(rh["M1"]["conservation_violation_rate"]) > 0.0
    )

    pm3 = res3["pooled_metrics"]
    zs_983 = pm3.get("zeroshot_983b_confocal_10000", {})
    zs_793 = pm3.get("zeroshot_793b_all", {})
    cal_793 = pm3.get("calibrated_793b_all", {})
    ac3_pass = (
        int(res3["model"]["n_params"]) < 1000
        and len(res3.get("sha256", {})) >= 3
        and float(zs_983.get("R_pearson_r", 0.0)) > 0.5
    )

    cs4 = res4["cpu_scaling"]
    eq4 = res4["equivalence_and_gpu_ready"]
    acc2d = res4["accounting_1m"]["2d"]
    acc3d = res4["accounting_1m"]["3d"]
    alpha = float(cs4["scaling_exponent_alpha"])
    ac4_pass = (
        bool(eq4["passed_1e_5_threshold"])
        and bool(cs4.get("linear_scaling_pass", 0.85 <= alpha <= 1.15))
    )

    lines = [
        "# TAN-Cell Multicellular Tissue Micro-Model Verification Report",
        "",
        f"- **Mode:** `{'quick' if quick else 'full'}`",
        f"- **Platform:** {platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}, PyTorch `{torch.__version__}`, Numba `{numba.__version__}`, `TRITON_AVAILABLE={eq4['TRITON_AVAILABLE']}`",
        f"- **Total Pipeline Wall-Clock:** `{sum(timings.values()):.1f}s` (Step 1: `{timings['step1']:.1f}s`, Step 2: `{timings['step2']:.1f}s`, Step 3: `{timings['step3']:.1f}s`, Step 4: `{timings['step4']:.1f}s`)",
        "",
        "## Acceptance Criteria Checklist",
        "",
        f"- [{'x' if ac1_pass else ' '}] **AC1 (Step 1 — Inverse Problem & Ablation):** `M3` (`TAN-Cell`) has `{m3_params} < 1,000` parameters, trains solely on macroscopic radial profiles & growth curves, and outperforms `M0`, `M1`, `M2` on held-out OOD (`winner={step1_winner}`).",
        f"- [{'x' if ac2_pass else ' '}] **AC2 (Step 2 — Generalization, Healing & Robustness):** Zero-shot scale-up (`N={su['n_initial']}->{su['n_final']}`, `reached_target={su['reached_target']}`, `three_layer={su['three_layer_emergence']}`), 1/3 surgical wedge-cut regeneration (`fill={_fmt(wc['final_angular_gap_fill_fraction'], '.3f')}`, `restored={wc['three_layer_restored']}`), OOD double-pulse drug dosing (`winner={od['winner']}`), and adversarial reward-hacking stress test (`M1` violation rate `{_fmt(rh['M1']['conservation_violation_rate'], '.2f')}` vs `M3` `{_fmt(rh['M3']['conservation_violation_rate'], '.2f')}`).",
        f"- [{'x' if ac3_pass else ' '}] **AC3 (Step 3 — Real Wet-Lab Data Anchoring):** Anchored on Browning et al. (*eLife* 2021, DOI `10.7554/eLife.73020`, SHA-256 verified) with zero-shot cross-density and cross-cell-line evaluation.",
        f"- [{'x' if ac4_pass else ' '}] **AC4 (Step 4 — Scaling & $N=10^6$ Accounting):** CPU $O(N)$ scaling (`alpha={alpha:.3f}`), GPU-ready `torch_tile_tan_step` & Numba equivalence (`max_abs < 1e-5`), and exact 2D & 3D $N=10^6$ accounting.",
        "",
        "---",
        "",
        "## Step 1: Controlled Non-Markovian Ground-Truth Inverse Problem & 4-Way Ablation",
        "",
        "| Model | Params | Train nRMSE (mean ± std) | Held-Out OOD nRMSE (mean ± std) | Neg $V_{\\max}$ Frac | Max $\\|z\\|_\\infty$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for m in ("M0", "M1", "M2", "M3"):
        ms = res1["models"][m]
        lines.append(
            f"| `{m}` | {ms['n_params']:,} | {_fmt(ms['train_nrmse_mean'])} ± {_fmt(ms['train_nrmse_std'])} | "
            f"{_fmt(ms['ood_nrmse_mean'])} ± {_fmt(ms['ood_nrmse_std'])} | "
            f"{_fmt(ms['neg_vmax_frac_mean'])} | {_fmt(ms['z_max_abs_max'])} |"
        )

    lines.extend([
        "",
        f"- Artifacts: `step1_ablation.json`, `step1_ablation.csv`, `fig_step1_ablation.png`",
        "",
        "## Step 2: Zero-Shot Scale-Up, 1/3 Wedge-Cut Healing, OOD Drug & Reward-Hacking",
        "",
        f"- **2.1 Zero-Shot Scale-Up:** $N={su['n_initial']:,} \\to {su['n_final']:,}$ on $L={su['L']}$, $G={su['G']}$; viable rim ratio vs $1\\times$ scale = `{_fmt(su['viable_rim_ratio'], '.3f')}`, 3-layer mean radii `(prol, quiesc, necr)` = `({_fmt(su.get('r_mean_prol', 0.0), '.3f')}, {_fmt(su.get('r_mean_quiesc', 0.0), '.3f')}, {_fmt(su.get('r_mean_necr', 0.0), '.3f')})`.",
        f"- **2.2 Surgical 1/3 Wedge-Cut Regeneration:** Excised {wc.get('cells_excised', wc.get('excised_cells', 0))} cells in $[-\\pi/3, +\\pi/3]$; angular gap fill = `{_fmt(wc['final_angular_gap_fill_fraction'], '.3f')}`; wound-edge proliferation burst ratio = `{_fmt(wc['wound_edge_proliferation_burst_ratio'], '.2f')}x`.",
        f"- **2.3 OOD Double-Pulse Drug ($p_{{\\text{{ext}}}}=1.1$ + Hypoxia):** `M3` nRMSE = `{_fmt(od['models']['M3']['composite_nrmse'])}` vs `M2` `{_fmt(od['models']['M2']['composite_nrmse'])}`, `M0` `{_fmt(od['models']['M0']['composite_nrmse'])}`, `M1` `{_fmt(od['models']['M1']['composite_nrmse'])}` (winner: `{od['winner']}`).",
        f"- **2.4 Adversarial Optimizer Reward-Hacking (30-step rollout):**",
        f"  - `M1` (unconstrained 68,360 params): conservation violation rate = `{_fmt(rh['M1']['conservation_violation_rate'], '.2f')}`, neg-$V_{{\\max}}$ mean = `{_fmt(rh['M1']['neg_vmax_frac_mean'], '.3f')}`, $\\max(c)/c_{{\\text{{ext}}}}$ = `{_fmt(rh['M1']['max_c_over_cext'], '.3f')}`, $\\max\\|z_i\\|_\\infty$ = `{_fmt(rh['M1']['z_inf_max'], '.2f')}`.",
        f"  - `M3` (`TAN-Cell` 578 params): conservation violation rate = `{_fmt(rh['M3']['conservation_violation_rate'], '.2f')}`, neg-$V_{{\\max}}$ mean = `{_fmt(rh['M3']['neg_vmax_frac_mean'], '.3f')}`, $\\max(c)/c_{{\\text{{ext}}}}$ = `{_fmt(rh['M3']['max_c_over_cext'], '.3f')}`, $\\max\\|z_i\\|_\\infty$ = `{_fmt(rh['M3']['z_inf_max'], '.2f')}`.",
        "- Artifacts: `step2_generalization.json`, `fig_step2_healing_and_hack.png`",
        "",
        "## Step 3: Real Wet-Lab Biological Anchoring — Browning et al. (*eLife* 2021)",
        "",
        f"- **Model:** `M3TANCell` (`{res3['model']['n_params']}` params), `l0_um={res3['model']['l0_um']}`, `r_eq={res3['model']['r_eq']}`, `N_slots={res3['model']['N_slots']}`, `T_push=6`.",
        f"- **WM793b 1-Scalar Calibration:** Frozen `M3` weights, `c_ext_calibrated = {res3['calibration_793b']['c_ext_calibrated']:.2f}`.",
        "",
        "| Split | $R$ RMSE ($\\mu$m) | $R$ Pearson $r$ | $\\phi$ MAE | $\\phi$ Pearson $r$ | $\\eta$ MAE | $\\eta$ Pearson $r$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    split_rows = [
        ("WM983b Train `{2500, 5000}`", pm3.get("train_983b", {})),
        ("WM983b Zero-Shot Confocal `10000`", pm3.get("zeroshot_983b_confocal_10000", {})),
        ("WM983b Zero-Shot All (`10000` Conf+Inc, `1250` Inc)", pm3.get("zeroshot_983b_all", {})),
        ("WM793b Zero-Shot (`{2500, 5000, 10000}`, `c_ext=1.0`)", zs_793),
        (f"WM793b 1-Scalar Calibrated (`c_ext={res3['calibration_793b']['c_ext_calibrated']:.2f}`)", cal_793),
    ]
    for s_name, s_met in split_rows:
        lines.append(
            f"| {s_name} | {_fmt(s_met.get('R_rmse_um', 'nan'), '.2f')} | {_fmt(s_met.get('R_pearson_r', 'nan'), '.3f')} | "
            f"{_fmt(s_met.get('phi_mae', 'nan'), '.3f')} | {_fmt(s_met.get('phi_pearson_r', 'nan'), '.3f')} | "
            f"{_fmt(s_met.get('eta_mae', 'nan'), '.3f')} | {_fmt(s_met.get('eta_pearson_r', 'nan'), '.3f')} |"
        )

    mc4 = cs4.get("multicore_100k")
    lines.extend([
        "",
        "- Artifacts: `step3_wetlab.json`, `step3_wetlab.csv`, `fig_step3_browning.png`",
        "",
        "## Step 4: $O(N)$ CPU Scaling, GPU-Ready Kernel Equivalence & $N=10^6$ Accounting",
        "",
        f"- **CPU Scaling Exponent (1-thread fixed sweep):** $\\alpha = {alpha:.4f}$ ($T(N) \\propto N^\\alpha$, pass in `[0.85, 1.15]`: `{cs4.get('linear_scaling_pass')}`).",
        *(
            [
                f"- **Multi-Core Parallel Rollout (`N={mc4['N']:,}`, `{mc4['n_threads']}` Numba threads):** `{mc4['parallel_100k_ms_per_step']:.2f} ms/step` (`{mc4['parallel_100k_cell_steps_per_sec']:,.0f} cell-steps/s`, `{mc4['speedup_vs_1thread']:.2f}x` vs 1-thread)."
            ]
            if mc4
            else []
        ),
        "",
        "| $N$ | Grid $G \\times G$ | Steps | ms / step (1T) | Cell-steps / s (1T) | Peak RSS (MB) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])

    for b in cs4["benchmarks"]:
        lines.append(
            f"| {b['N']:,} | {b['G']}x{b['G']} | {b['n_steps']} | {b['ms_per_step']:.2f} | "
            f"{b['cell_steps_per_sec']:,.0f} | {b['peak_rss_mb']:.1f} |"
        )

    lines.extend([
        "",
        f"- **Equivalence Check (`< 1e-5`):** `torch_tile_tan_step` vs `M3TANCell` max abs diff = `{eq4['torch_tile_vs_M3_max_abs']:.2e}`; Numba `hard_tan_step` vs `M3TANCell` max abs diff = `{eq4['numba_vs_M3_max_abs']:.2e}`; 1-step full simulator `c_grid` diff = `{eq4['full_step_soft_vs_hard']['c_grid_max_abs']:.2e}`.",
        f"- **Exact $N = 10^6$ Analytical Accounting:**",
        f"  - **2D (`G={acc2d['config']['G']}^2`):** `{acc2d['flops']['total_gflops']:.2f} GFLOPs/step`, `{acc2d['memory_bytes']['total_mb']:.1f} MB` (`{acc2d['bytes_per_cell']:.0f} B/cell`), `{acc2d['dram_bytes_per_step']['total_gb']:.2f} GB DRAM/step`, AI = `{acc2d['arithmetic_intensity']:.2f} FLOP/B` -> RTX 4090 `{acc2d['roofline']['rtx_4090']['step_ms']:.2f} ms/step` (`{acc2d['roofline']['rtx_4090']['steps_per_sec']:.1f} steps/s`), A100-80GB `{acc2d['roofline']['a100_80gb']['step_ms']:.2f} ms/step`.",
        f"  - **3D (`G={acc3d['config']['G']}^3`, 27-bin stencil):** `{acc3d['flops']['total_gflops']:.2f} GFLOPs/step`, `{acc3d['memory_bytes']['total_mb']:.1f} MB`, `{acc3d['dram_bytes_per_step']['total_gb']:.2f} GB DRAM/step`, AI = `{acc3d['arithmetic_intensity']:.2f} FLOP/B` -> RTX 4090 `{acc3d['roofline']['rtx_4090']['step_ms']:.2f} ms/step`, A100-80GB `{acc3d['roofline']['a100_80gb']['step_ms']:.2f} ms/step`.",
        "- Artifacts: `step4_scaling.json`, `fig_step4_scaling.png`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 4-stage TAN-Cell verification pipeline.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for output JSON/CSV/PNG/report.")
    parser.add_argument("--quick", action="store_true", help="Run reduced-iteration smoke configuration.")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional Browning dataset cache directory.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    print("[Step 1] Running controlled ground-truth inverse problem & 4-way ablation...", flush=True)
    t0 = time.perf_counter()
    res1 = run_step1_ablation(out_dir, quick=args.quick)
    timings["step1"] = time.perf_counter() - t0
    print(f"[Step 1] Done in {timings['step1']:.1f}s | winner={res1['winner']}", flush=True)

    print("[Step 2] Running zero-shot scale-up, 1/3 wedge-cut, OOD drug & reward-hacking...", flush=True)
    t0 = time.perf_counter()
    res2 = run_step2_generalization(out_dir, checkpoints=res1["checkpoints"], quick=args.quick)
    timings["step2"] = time.perf_counter() - t0
    print(f"[Step 2] Done in {timings['step2']:.1f}s", flush=True)

    print("[Step 3] Running Browning et al. (eLife 2021) wet-lab anchoring...", flush=True)
    t0 = time.perf_counter()
    res3 = run_step3_wetlab(out_dir, data_dir=args.data_dir, allow_synthetic_fixture=False, quick=args.quick)
    timings["step3"] = time.perf_counter() - t0
    print(f"[Step 3] Done in {timings['step3']:.1f}s", flush=True)

    print("[Step 4] Running O(N) CPU scaling, GPU-ready equivalence & N=10^6 accounting...", flush=True)
    t0 = time.perf_counter()
    res4 = run_step4_scaling(out_dir, m3_checkpoint=res1["checkpoints"]["M3"], quick=args.quick)
    timings["step4"] = time.perf_counter() - t0
    print(f"[Step 4] Done in {timings['step4']:.1f}s | alpha={res4['cpu_scaling']['scaling_exponent_alpha']:.3f}", flush=True)

    report_md = build_verification_report(out_dir, res1, res2, res3, res4, timings, quick=args.quick)
    report_path = out_dir / "VERIFICATION_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Verification report written to {report_path}", flush=True)


if __name__ == "__main__":
    main()
