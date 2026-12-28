# Phase 3a Report: Hepatic Lobule 3-Zone Metabolic Zonation, Systemic PBPK & Multi-Organ Coupling

*(Generated programmatically from `research_phase3a_liver_pk/results_phase3a.json` — Single Source of Truth.)*

## 1. Run Metadata & Physics-Locked Architecture

- **Timestamp (UTC)**: `2026-12-27T20:56:21.332792+00:00`
- **Seeds (`n=6`)**: `[0, 1, 2, 3, 4, 5]`
- **Runtime**: Python `3.12.7`, PyTorch `2.12.1+cpu`, SciPy `1.13.1`, NumPy `1.26.4`
- **Wall-Clock Time (s)**: `1098.99s`
- **`HepatocyteTANCell`**: **632** trainable parameters (`2528` B = **2.4688 KB** FP32 < 3.0 KB), `O(1)`-in-`W`, `exp_euler` (`B_z = 1.2074`)
- **`SystemicPBPK`**: **12** physics-locked positive physiological parameters (`eps_min + softplus(raw)`), 3x3 M-matrix Patankar-IMEX

## 2. Hard Acceptance Gates

| Experiment Gate | Status |
| :--- | :--- |
| Exp L1 — Coordinate-Blind 3-Zone Specialization & Zone-2 Band-Pass Niche | **PASS** |
| Exp L2 — Pericentral DILI & Fractionated Metronomic Therapeutic Index | **PASS** |
| Exp L3 — PBPK Mass Balance, Stiffness/Pe Positivity, `R_cons` & CPU Scaling | **PASS** |
| **Overall Suite (`all_passed`)** | **PASS** |

## 3. Exp L1 — Coordinate-Blind 3-Zone Specialization & Zone-2 Niche (`n=6` Seeds)

- **Oxygen Gradient (`HepatocyteTANCell`)**: `Z1 = 0.694 ± 0.006`, `Z2 = 0.422 ± 0.014`, `Z3 = 0.255 ± 0.013` (Z1 vs Z2 Welch `p = 1.606e-09`, Z2 vs Z3 Welch `p = 1.093e-09`)
- **Opposite Metabolic Zonation**: `e_CYP` (`Z3 = 0.825` vs `Z1 = 0.237`, Welch `p = 3.426e-12`, `d = 22.45`); `e_Z1` (`Z1 = 0.586` vs `Z3 = 0.050`, Welch `p = 3.297e-09`, `d = 24.66`)
- **Zone-2 Proliferation Niche (`HepatocyteTANCell`)**: `Z2 = 0.2727` vs `Z1 = 0.1727` (Welch `p = 6.919e-04`) and `Z3 = 0.0821` (Welch `p = 5.867e-06`)

| Model (Params) | `Z1_r_prol` | `Z2_r_prol` | `Z3_r_prol` | Zone-2 Selectivity | Zone-2 RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HepatocyteTANCell` (632p) | 0.1727 | **0.2727** | 0.0821 | **0.1744 ± 0.0335** | **0.0574 ± 0.0386** |
| `MonotonicDotTAN` (632p) | 0.1625 | 0.2637 | 0.1021 | 0.0912 ± 0.0224 | 0.1225 ± 0.0113 |
| `MemorylessHepatocyteMLP` (629p) | 0.1522 | 0.2172 | 0.1221 | 0.0317 ± 0.0086 | 0.1496 ± 0.0056 |

- **Ablation Superiority**: Selectivity vs `MonotonicDotTAN` (`Welch p = 7.517e-04`, `MWU p = 0.0087`, `d = 2.92`); vs `MemorylessHepatocyteMLP` (`Welch p = 7.832e-05`, `MWU p = 0.0022`, `d = 5.83`).
- **Zone-2 RMSE Superiority**: vs `MonotonicDotTAN` (`Welch p = 7.764e-03`, `d = -2.29`); vs `MemorylessHepatocyteMLP` (`Welch p = 1.877e-03`, `d = -3.35`).

## 4. Exp L2 — Pericentral DILI vs Dose Fractionation (`180.0 mg` Total Dose, `48.0 h`, `n=6`)

| Arm | `V_Z1` | `V_Z3` | `E_tumor` | `peak b_hERG` | `R_cardiac` | `TI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vehicle` (`0.0 mg`) | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| `bolus` (`180.0 mg`) | 0.957 ± 0.060 | 0.566 ± 0.088 | 0.943 | 0.937 | 0.877 | 0.610 ± 0.071 |
| `metronomic` (`8x22.5 mg`) | **1.000 ± 0.001** | **0.981 ± 0.026** | **0.914** | **0.851** | **0.769** | **1.089 ± 0.038** |

- **Centrilobular Necrosis under Bolus (`V_Z3 << V_Z1`)**: `diff = -0.391`, Welch `p = 9.469e-06`, MWU `p = 0.0022`, Cohen's `d = -5.20`
- **Fractionated Z3 Protection (`Metro > Bolus`)**: `diff = +0.415`, Welch `p = 3.636e-05`, MWU `p = 0.0022`, Cohen's `d = 6.42`
- **Peak Cardiac Safety (`Metro < Bolus`)**: `peak b_hERG` `diff = -0.0865`, Welch `p = 2.442e-11`, `R_cardiac` Welch `p = 1.362e-09`
- **Composite Therapeutic Index Gain**: **`TI_gain = 80.28% ± 18.32%`** (gate `>= 25%`), Welch `p = 7.534e-07`, MWU `p = 0.0022`, Cohen's `d = 8.44`
- **Conservation**: `dose_abs_diff = 0.0e+00`, `max_pbpk_rel_mass_error = 7.105e-15`, `R_cons_max = 0.0`

## 5. Exp L3 — PBPK Mass Balance, Stiffness / Péclet Positivity, Anti-Hacking & CPU Scaling

- **4-Schedule PBPK Mass Balance**: `max_rel_mass_error = 6.632e-15` (< `1e-10`), `0` negative concentrations across IV bolus, IV slow infusion, Oral bolus, and Multi-dose Fractionated.
- **Extreme Stiffness & Péclet Positivity**: `0` negative concentrations across `dt in [0.001, 1000.0] h` (`rel_err < 1e-10`) and Lobule ADR `Pe in [1, 50, 500, 5000]` (`is_m_matrix == True`, `R_cons == 0.0`); `exp_euler` at `dt=250.0`: `||z||_inf = 2.0208 <= B_z = 2.0208`.
- **Anti-Hacking & Coordinate Blindness**: Adversarial fault injection yields `R_cons = 0.3120 > 0.0`; spatial permutation/rotation invariance `max_abs_diff = 0.00e+00`.

| Lobule Cells `N` | Latency (ms/step) | Throughput (cell-steps/s) |
| :---: | :---: | :---: |
| 250 | 38.10 | 6,562 |
| 500 | 69.60 | 7,183 |
| 1,000 | 127.52 | 7,842 |
| 2,000 | 409.03 | 4,890 |
| 4,000 | 1552.94 | 2,576 |

- **CPU Scaling Exponent**: `alpha = 1.3253`
- **Deliverables**: `research_phase3a_liver_pk/results_phase3a.json`, `research_phase3a_liver_pk/fig_phase3a_liver_pk.png`, `research_phase3a_liver_pk/PHASE3A_LIVER_PK_REPORT.md`
