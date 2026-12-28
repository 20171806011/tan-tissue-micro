# Spatial Clonal Evolution & Adaptive Therapy (`research_evolutionary_resistance/`)

Physics-locked 2D spatial clonal evolution (`S` drug-sensitive vs `R` drug-resistant), competitive release under continuous Maximum Tolerated Dose (MTD), and ecological-brake adaptive therapy built on `ClonalEvolutionTANCell` and an unconditionally positive 2-field Patankar-IMEX PDE solver (`c >= 0`, `p >= 0`, `R_cons == 0.0`).

## Architecture Overview

- **`evolution_tan_model.py`**: Defines `ClonalEvolutionTANCell` (**690** trainable parameters, `2760 B` FP32 < 3.5 KB, `O(1)`-in-`W`, `exp_euler` dissipative latent ODE with `||z||_inf <= B_z = 2.1633`, branchless FiLM conditioning over `clone_type in {0: S, 1: R}`), `UnconstrainedEvolutionBaseline` (`68,552` params), `compute_evolution_conservation_residual`, and the Numba-accelerated `SpatialEvolutionSimulator` supporting `untreated`, `mtd_continuous`, `metronomic_fixed`, and `adaptive_therapy`.
- **`run_evolution_experiments.py`**: Runs Exp R1 (`n = 6` seeds across 4 controllers), Exp R2 (4 x 4 = 16-point 2D phase diagram), and Exp R3 (budget, parity, and OOD conservation audit), writes `results_evolution.json` (`allow_nan=False`), and renders `fig_evolutionary_resistance.png`, `EVOLUTION_RESISTANCE_REPORT.md`, and `README.md` from reloaded JSON.
- **`test_evolution.py`**: 30-test black-box pytest suite covering architecture locks, PyTorch-vs-Numba parity, FVM conservation & tamper detection, statistical/phase gates, and path hygiene.

## Reproducible Commands (Windows PowerShell)

Run the full 6-seed experimental campaign and regenerate all artifacts:

```powershell
python -B research_evolutionary_resistance/run_evolution_experiments.py
```

Re-render only the figure, report, and README from an existing `results_evolution.json`:

```powershell
python -B research_evolutionary_resistance/run_evolution_experiments.py --render-only
```

Run the complete 30-test acceptance oracle without bytecode or pytest cache:

```powershell
python -B -m pytest -p no:cacheprovider research_evolutionary_resistance/test_evolution.py -v
```

## Key Verified Results (`all_passed = True`)

| Metric | Value | Gate |
|---|---:|---:|
| Parameter Budget (`ClonalEvolutionTANCell`) | 690 params (2760 B) | 600–850 params, < 3,584 B |
| 10-Step PyTorch-vs-Numba Parity | `max_abs_diff = 3.072e-07` | `< 1e-5` |
| Global Conservation & Finiteness | `max_R_cons = 0.0`, `nan_count = 0` | `0.0`, `0` |
| Exp R1 MTD Competitive Release | `S_end = 0.0000`, `R_end = 1.0000` | `S < 0.05`, `R > 0.85` |
| Exp R1 Adaptive Therapy TTP Gain | **3.93x** (`80.00` vs `20.38`) | `>= 2.0x`, `p < 1e-4`, `d > 4.0` |
| Exp R1 Adaptive Welch $p$ / Cohen's $d$ | `p = 2.87e-09`, `d = 53.13` | `p < 1e-4`, `|d| > 4.0` |
| Exp R1 Cumulative Dose Reduction | **-82.5%** (Welch `p = 0.00e+00`) | `<= 0.75x` MTD, `p < 1e-4` |
| Exp R3 OOD Audit (TAN vs Unconstrained MLP) | `R_cons = 0.0` vs `0.911` (`viol = 100%`) | TAN `0.0`, MLP `> 50%` |

## Artifact Guide

- `research_evolutionary_resistance/results_evolution.json` — Single-source-of-truth metrics, per-seed data, 4x4 phase matrix, and gates (`all_passed = True`).
- `research_evolutionary_resistance/fig_evolutionary_resistance.png` — 2x2 publication-grade figure (240 DPI) rendered from `results_evolution.json`.
- `research_evolutionary_resistance/EVOLUTION_RESISTANCE_REPORT.md` — Comprehensive quantitative scientific & engineering report.
- `research_evolutionary_resistance/README.md` — Module documentation and reproducible execution guide.
