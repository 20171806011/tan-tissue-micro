# 3D Stem-Cell Organoid Morphogenesis — Quantitative Scientific Report

## 1. Executive Summary & Acceptance Gate Status

- **Overall Acceptance (`all_passed`)**: `True` (O1: `True`, O2: `True`, O3: `True`)
- **Cell Micro-Model**: `OrganoidTANCell` with **772** trainable parameters (`3088 B` = `3.016 KB` FP32 < 3.5 KB), `exp_euler` dissipative latent ODE (`||z||_inf <= B_z = 1.4849`), and branchless FiLM conditioning across $K = 3$ developmental fates (`Lgr5_Stem, Transit_Amplifying, Differentiated_Epithelial`).
- **O(1)-in-W Invariance**: Verified identical parameter count `772` across $W \in \{5, 10, 20\}$ (`{'5': 772, '10': 772, '20': 772}`).
- **Conservation & Finiteness Across All 18 Runs ($3 \text{ regimes} \times 6 \text{ seeds}, T = 80 \text{ steps}, \Delta t = 0.25$)**: `max_R_cons = 0.0`, `nan_count = 0`, `min_c = 0.108072 >= 0.0`, `min_w = 0.002933 >= 0.0`, `max_z_inf = 1.405228 <= B_z = 1.484943`.

## 2. Exp O1 — Spontaneous Symmetry Breaking & Crypt Budding vs Uniform-Wnt Cyst ($n = 6$)

| Metric | `physiological_budding` (mean ± SD) | `uniform_wnt_cyst` (mean ± SD) | Welch $t$ | Welch $p$ | Mann-Whitney $p$ | Cohen's $d$ |
|---|---:|---:|---:|---:|---:|---:|
| `budding_index` | 0.7003 ± 0.0742 | 0.0268 ± 0.0024 | 22.235 | 3.348e-06 | 0.0022 | 12.837 |
| `lumen_cavitation_ratio` | 0.7255 ± 0.3179 | 0.9888 ± 0.0046 | — | — | — | — |
| `asphericity` | 0.1544 ± 0.0560 | 0.0003 ± 0.0001 | — | — | — | — |
| `tip_stem_frac` | 0.8134 ± 0.0518 | 0.9873 ± 0.0064 | — | — | — | — |
| `body_stem_frac` | 0.0358 ± 0.0141 | 0.9874 ± 0.0053 | — | — | — | — |
| `tip_stem_enrichment` | 0.7777 ± 0.0386 | -0.0002 ± 0.0078 | 48.447 | 2.421e-08 | 0.0022 | 27.971 |

- **Budding Ratio (`physiological_budding / uniform_wnt_cyst`)**: **26.1139x** (gate `>= 1.8x`).
- **Spatial Stem-Tip Enrichment inside `physiological_budding`** (`tip_stem_frac` = 0.8134 vs `body_stem_frac` = 0.0358): Welch $t = 35.475$, Welch $p = 6.045e-08$, Cohen's $d = 20.482$ (paired $p = 6.416e-08$).
- **Central Lumen Cavitation**: Both `physiological_budding` (`0.7255`) and `uniform_wnt_cyst` (`0.9888`) exceed `0.50`, demonstrating hypoxia-driven core cavitation decoupled from Wnt.

## 3. Exp O2 — Wnt Niche Perturbation & Developmental Plasticity ($n = 6$)

| Metric | `physiological_budding` (mean ± SD) | `wnt_withdrawal_collapse` (mean ± SD) | Welch $t$ | Welch $p$ | Mann-Whitney $p$ | Cohen's $d$ |
|---|---:|---:|---:|---:|---:|---:|
| `lgr5_stem_frac` | 0.2309 ± 0.0236 | 0.0010 ± 0.0016 | -23.842 | 2.208e-06 | 0.0043 | -13.765 |
| `differentiated_frac` | 0.6851 ± 0.0275 | 0.9984 ± 0.0017 | 27.901 | 1.021e-06 | 0.0047 | 16.109 |
| `organoid_expansion` | 1.2817 ± 0.0417 | 0.6566 ± 0.0040 | -36.533 | 2.330e-07 | 0.0022 | -21.092 |
| `n_active` | 559.33 ± 7.66 | 321.83 ± 0.75 | -75.589 | 5.688e-09 | 0.0046 | -43.641 |

- Under `wnt_withdrawal_collapse`, Lgr5+ stem cells drop sharply to `0.0010`, terminal differentiation (`differentiated_frac`) surges to `0.9984`, and viable organoid expansion arrests at `0.6566x` vs `1.2817x` in `physiological_budding`.

## 4. Exp O3 — Model Budget, PyTorch-vs-Numba Parity & 3D VTK Deliverable

- **Parameter Footprint**: `772` trainable parameters (`3088 B`, `3.016 KB` FP32).
- **10-Step Autoregressive PyTorch-vs-Numba Parity**: `passed = True`, `fp64_max_diff = 4.441e-16`, `fp32_max_diff = 1.635e-07`, `max_abs_diff = 1.635e-07` (gate `< 1e-5`).
- **3D ParaView Export**: `research_organoid_morphogenesis/organoid_budding_3d.vtk` (`DATASET POLYDATA`, `573` points, scalars: `cell_fate, wnt, oxygen, radius`) generated from `physiological_budding` seed 0 final state.
- **Publication Figure**: `research_organoid_morphogenesis/fig_organoid_morphogenesis.png` rendered directly from reloaded `research_organoid_morphogenesis/results_organoid.json`.
