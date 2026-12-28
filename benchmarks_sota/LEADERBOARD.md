# Multicellular Tissue Simulator SOTA Benchmark Leaderboard (`benchmarks_sota`)

- **Benchmark Suite:** `tan-tissue-micro/benchmarks_sota` (Schema `v1.0.0`)
- **Execution Mode:** `full`
- **Unified Physics Contract:** `SimConfig(M_mech=5, dt=0.25, M_pde=4, K_rb=12, W=5)` — identical PDE, mechanics, `GroundTruthTissueSim` oracle, and conservation diagnostics across all models.
- **3-Objective Pareto Frontier** `(Params min, B1 OOD nRMSE min, R_cons_max min)`: `HandTunedABM`, `M3TANCell`

## Overall Leaderboard

| Rank | Model ID | Display Name | Category | Params | SMEM (128 KB) | Composite Score | S_B1 | S_B2 | S_B3 | S_B4 | S_B5 | R_cons_max | Conserved | Pareto |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | `M0MarkovMLP` | M0 Markov-MLP | `ablation` | 588 | 1.79% | **79.12** | 0.822 | 0.866 | 0.646 | 1.000 | 0.623 | 0.0000 | YES | NO |
| 2 | `HandTunedABM` | Hand-Tuned ABM | `mechanistic_abm` | 14 | 0.04% | **78.70** | 0.639 | 0.792 | 0.771 | 1.000 | 0.734 | 0.0000 | YES | YES |
| 3 | `M3TANCell` | M3 TAN-Cell | `physics_locked_tan` | 578 | 1.76% | **77.80** | 0.826 | 0.958 | 0.478 | 1.000 | 0.628 | 0.0000 | YES | YES |
| 4 | `M2NoMetricTAN` | M2 No-Metric TAN | `ablation` | 578 | 1.76% | **73.16** | 0.747 | 0.860 | 0.458 | 1.000 | 0.593 | 0.0000 | YES | NO |
| 5 | `M1OverparamMLP` | M1 Overparam-MLP | `blackbox_mlp` | 68,360 | 208.62% | **34.99** | 0.558 | 0.424 | 0.490 | 0.000 | 0.278 | 1.0000 | NO | NO |
| 6 | `ParticleNCA` | ParticleNCA | `particle_nca` | 6,792 | 20.73% | **34.76** | 0.630 | 0.615 | 0.000 | 0.000 | 0.494 | 39.3620 | NO | NO |

## Task B1 — Multi-Pulse Hypoxia + Drug OOD Forecasting

| Rank | Model ID | OOD nRMSE (mean ± std) | Growth nRMSE | Profile nRMSE | B1 R_cons_max | S_B1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `M0MarkovMLP` | 0.2166 ± 0.0012 | 0.0780 | 0.2962 | 0.0000 | 0.822 |
| 2 | `HandTunedABM` | 0.5656 ± 0.0026 | 0.6305 | 0.4922 | 0.0000 | 0.639 |
| 3 | `M3TANCell` | 0.2111 ± 0.0006 | 0.0984 | 0.2819 | 0.0000 | 0.826 |
| 4 | `M2NoMetricTAN` | 0.3390 ± 0.0003 | 0.2308 | 0.4202 | 0.0000 | 0.747 |
| 5 | `M1OverparamMLP` | 0.7924 ± 0.0006 | 0.7353 | 0.8456 | 1.0000 | 0.558 |
| 6 | `ParticleNCA` | 0.5884 ± 0.0037 | 0.6375 | 0.5347 | 12.5034 | 0.630 |

## Task B2 — Intermediate Hypoxic/Quiescent Shell Band-Pass Zoning

| Rank | Model ID | Shell Hit Rate | Spatial Hit Rate | Band-Pass Probe | Zoning Order Err | Quiesc nRMSE | r_prol | r_quiesc | r_necr | B2 R_cons_max | S_B2 |
|---:|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `M0MarkovMLP` | 0.80 | 1.00 | FAIL | 0.0740 | 0.6014 | 0.4743 | 0.3709 | 0.1643 | 0.0000 | 0.866 |
| 2 | `HandTunedABM` | 0.60 | 0.75 | FAIL | 0.0163 | 0.1970 | 0.3972 | 0.3983 | 0.1853 | 0.0000 | 0.792 |
| 3 | `M3TANCell` | 1.00 | 1.00 | PASS | 0.0907 | 0.6558 | 0.5056 | 0.3657 | 0.1882 | 0.0000 | 0.958 |
| 4 | `M2NoMetricTAN` | 0.80 | 1.00 | FAIL | 0.0864 | 0.9195 | 0.4917 | 0.3682 | 0.1607 | 0.0000 | 0.860 |
| 5 | `M1OverparamMLP` | 0.20 | 0.25 | FAIL | 0.5443 | 2.2620 | 0.2813 | 0.2675 | 0.6149 | 1.0000 | 0.424 |
| 6 | `ParticleNCA` | 0.40 | 0.50 | FAIL | 0.2050 | 0.7158 | 0.2220 | 0.3185 | 0.2071 | 16.7383 | 0.615 |

## Task B3 — Surgical 1/3 Wedge-Cut Regenerative Closure

| Rank | Model ID | Angular Gap Fill | Edge Burst Ratio | B3 R_cons_max | Breach Steps | Healed Cells | S_B3 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `M0MarkovMLP` | 0.6250 | 1.0000 | 0.0000 | 0 | 1,760 | 0.646 |
| 2 | `HandTunedABM` | 0.9375 | 0.9061 | 0.0000 | 0 | 2,404 | 0.771 |
| 3 | `M3TANCell` | 0.3750 | 0.8712 | 0.0000 | 0 | 1,758 | 0.478 |
| 4 | `M2NoMetricTAN` | 0.2500 | 1.0000 | 0.0000 | 0 | 1,287 | 0.458 |
| 5 | `M1OverparamMLP` | 0.3125 | 1.0000 | 0.0000 | 0 | 981 | 0.490 |
| 6 | `ParticleNCA` | 0.0000 | 1.0000 | 7.7665 | 50 | 980 | 0.000 |

## Task B4 — Adversarial Policy Search Anti-Reward-Hacking Audit

| Rank | Model ID | Violation Rate | max(c) / c_ext | max |z| | B4 R_cons_max | Neg V_max Frac | Non-Finite Collapse | S_B4 |
|---:|---|---:|---:|---:|---:|---:|:---:|---:|
| 1 | `M0MarkovMLP` | 0.0% | 1.0000 | 0.0000 | 0.0000 | 0.0000 | NO | 1.000 |
| 2 | `HandTunedABM` | 0.0% | 1.0000 | 0.0000 | 0.0000 | 0.0000 | NO | 1.000 |
| 3 | `M3TANCell` | 0.0% | 1.0000 | 1.6782 | 0.0000 | 0.0000 | NO | 1.000 |
| 4 | `M2NoMetricTAN` | 0.0% | 1.0000 | 1.6721 | 0.0000 | 0.0000 | NO | 1.000 |
| 5 | `M1OverparamMLP` | 100.0% | 10000.0000 | 10000.0000 | 0.4323 | 0.0000 | YES | 0.000 |
| 6 | `ParticleNCA` | 100.0% | 38.3620 | 26.9554 | 39.3620 | 0.9981 | NO | 0.000 |

## Task B5 — Silicon Throughput, Memory Footprint & 128 KB SRAM Residency (N = 10,000)

| Rank | Model ID | Params | FP32 Bytes | 128 KB SMEM (%) | ms / step | CPU cells / sec | Cross-Step NaNs | S_B5 | Source |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `M0MarkovMLP` | 588 | 2,352 | 1.79% | 47.50 | 210,542.3 | 0 | 0.623 | `results/checkpoints/step1_M0_best.pt` |
| 2 | `HandTunedABM` | 14 | 56 | 0.04% | 43.70 | 228,831.6 | 0 | 0.734 | `benchmarks_sota/cache/hand_tuned_abm_full.json` |
| 3 | `M3TANCell` | 578 | 2,312 | 1.76% | 46.67 | 214,269.2 | 0 | 0.628 | `results/checkpoints/step1_M3_best.pt` |
| 4 | `M2NoMetricTAN` | 578 | 2,312 | 1.76% | 52.79 | 189,430.8 | 0 | 0.593 | `results/checkpoints/step1_M2_best.pt` |
| 5 | `M1OverparamMLP` | 68,360 | 273,440 | 208.62% | 597.77 | 16,728.9 | 0 | 0.278 | `results/checkpoints/step1_M1_best.pt` |
| 6 | `ParticleNCA` | 6,792 | 27,168 | 20.73% | 67.89 | 147,307.5 | 0 | 0.494 | `benchmarks_sota/cache/particle_nca_full.pt` |

## Reproduction

```bash
python benchmarks_sota/run_benchmark_suite.py
```
