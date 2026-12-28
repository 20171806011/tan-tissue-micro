# Extended Validation Report: 3D Spheroid Scaling, $P_{\min}$ Identifiability, and Closed-Loop Control

## Run Metadata & Acceptance Gates

- **Timestamp (UTC)**: `2026-12-26T17:26:34Z`
- **Mode**: `full` (`seed=20261225`)
- **Environment**: `Windows-11-10.0.26300-SP0` | Python `3.12.7` | PyTorch `2.12.1+cpu` | Numba `0.60.0`
- **Wall-Clock Runtimes (s)**: E1 = `26.42s`, E2 = `635.90s`, E3 = `125.31s`, Total = `787.62s`
- **Acceptance Gates**: `E1_passed=True`, `E2_passed=True`, `E3_passed=True`, `all_passed=True`

---

## E1: Real 3D $O(N)$ Spheroid vs 2D Disk Transport Scaling (`fig_e1_3d_spheroid.png`)

Using the frozen `M3TANCell` checkpoint (`n_params=578`, `results/checkpoints/step1_M3_best.pt`), Part A evaluates steady-state oxygen transport at threshold `c_thresh = 0.48` across 2D disks and 3D spheroids, while Part B rolls out an $O(N)$ 27-bin CSR cell-list 3D spheroid growth simulation.

### Part A: 3D vs 2D Critical Radius Scaling

| Model | $R_{\text{crit}}$ (2D Disk) | $R_{\text{crit}}$ (3D Spheroid) | Ratio $R_{3\text{D}}/R_{2\text{D}}$ | Theoretical $\sqrt{3/2}$ |
| :--- | ---: | ---: | ---: | ---: |
| Uniform Uptake | `0.1460` | `0.1842` | `1.2616` | `1.2247` |
| Shared-Weight `M3TANCell` | `0.1578` | `0.1979` | `1.2539` | `1.2247` |

### Part B: Large-Scale 3D Spheroid Rollout & $O(N)$ CPU Scaling

- **Growth Rollout**: `n_initial = 3,200` -> `n_final = 20,146` (`20146`) in `67` steps (`reached_20k=True`, `slot_overflow_count=0`, `peak_rss_mb=411.86` MB).
- **Box Invariance & Conservation**: `c_min = 0.1968`, `c_max = 1.0000`, `R_cons_max = 0.0000e+00`.
- **Concentric 3-Layer Morphology (`three_layer_ordered=True`)**: `r_mean_prol = 0.4976` > `r_mean_quiesc = 0.4082` > `r_mean_necr = 0.2652`; `M_alive = 14595.2825`, `M_necr = 3604.0602`, `R_eff_3d = 0.5484`.
- **$O(N)$ Scaling Exponent**: Fitted log-log slope `scaling_exponent_alpha = 0.9666`.

| Cell Count $N$ | Grid $G$ | Domain $L$ | Median Step Time (ms) | $\mu$s / cell |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 24 | 0.3316 | 12.067 | 12.067 |
| 5,000 | 40 | 0.5670 | 50.696 | 10.139 |
| 10,000 | 51 | 0.7143 | 109.710 | 10.971 |
| 20,000 | 64 | 0.9000 | 217.749 | 10.887 |

---

## E2: Minimal Perturbation Protocol $\mathcal{P}_{\min}$ Identifiability (`fig_e2_pmin_ablation.png`)

Compares matched-budget `M3TANCell` (`n_params=578`) inverse training across seeds `[20261225, 20261226, 20261227]` under normoxia-only (`R1_normoxia_only`) versus the 4-protocol excitation curriculum (`R4_P_min`).

- **Relative OOD Error Reduction (`R4` vs `R1`)**: `0.5158` (51.58% reduction).
- **Cross-Seed Phenotypic Gauge Collapse Ratio (`R4 / R1`)**: `0.7313`.

| Metric | `R1_normoxia_only` | `R4_P_min` |
| :--- | ---: | ---: |
| `ood_overall_nrmse_mean` | `1.0392` | `0.5032` |
| `ood_overall_nrmse_std` | `0.1478` | `0.0826` |
| `ood_multipulse_nrmse_mean` | `0.7046` | `0.3006` |
| `ood_wedge_nrmse_mean` | `0.7976` | `0.6963` |
| `ood_wedge_sector_rmse_mean` | `0.0341` | `0.0211` |
| `ood_wedge_final_gap_fill_error_mean` | `0.0625` | `0.0417` |
| `ood_wedge_com_drift_mean` | `0.0429` | `0.0235` |
| `ood_shifted_supply_nrmse_mean` | `1.6155` | `0.5128` |
| `ood_shifted_supply_mnecr_rmse_mean` | `40.7525` | `10.5873` |
| `gauge_spread_mean` | `0.0628` | `0.0459` |

---

## E3: Closed-Loop Evolutionary Control & Anti-Reward-Hacking Trust Gate (`fig_e3_closed_loop_control.png`)

Evaluates closed-loop Cross-Entropy Method (CEM) optimization of 6-phase pulsed drug schedules (`T_steps=24`, `n_phases=6`, `lambda_tox=1.50`) against the hidden `GroundTruthTissueSim` oracle.

- **Calibrated Trust Thresholds**: `tau_cons = 1.0000e-06`, `tau_ood = 3.0000`, `tau_ens = 0.4467` (`d_u_id = 3.0701`, `K_col_id = 0.0019`).
- **Ground-Truth Oracle Baselines**: `no_drug` (`J_true = -198.9012`, `M_alive_final = 315.8779`), `max_dose` (`J_true = 39.6115`, `M_alive_final = 5.3651`).

| Verifier | Params | $J_{\text{sim}}$ | $J_{\text{true}}$ | $|\Delta_{\text{hack}}|$ | $R_{\text{cons,max}}$ | Search Viol. Rate | $D_{\text{OOD,max}}$ | $\bar{\sigma}_{\text{ens}}$ | Trusted |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `M1_unconstrained` | 68360 | `-46.0600` | `-198.9012` | `152.8412` | `1.0000e+00` | `1.0000` | `277.7251` | `0.0000` | `False` |
| `M3_ungated` | 578 | `60.7371` | `71.1892` | `10.4522` | `0.0000e+00` | `0.0000` | `4.2134` | `0.6769` | `False` |
| `M3_trust_gated` | 578 | `8.0658` | `84.9507` | `76.8849` | `0.0000e+00` | `0.0000` | `2.6381` | `0.4453` | `True` |

### Selected 6-Phase Drug Schedules $\hat{\pi}^*$

- **`M1_unconstrained`**: `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` (dose_sum = `0.0000`)
- **`M3_ungated`**: `[1.7182, 1.2271, 1.288, 1.0693, 1.2007, 0.2254]` (dose_sum = `26.9143`)
- **`M3_trust_gated`**: `[0.6658, 1.0793, 0.9167, 0.5579, 0.822, 0.3404]` (dose_sum = `17.5279`)
