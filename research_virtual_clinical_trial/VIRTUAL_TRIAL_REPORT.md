# Physics-Locked TAN Digital-Twin In-Silico Virtual Clinical Trial Report

> **Synthetic Cohort Notice:** All 100 patients (`PT-001` through `PT-100`) are strictly synthetic mathematical digital twins (`is_synthetic: true`, `pii_present: false`).

## 1. Executive Summary

- **Trial Design:** 100-Patient Heterogeneous Virtual Oncology Cohort evaluated across 3 paired arms (`300` full coupled multi-organ trajectories) plus a stratified 1:1:1 independent parallel sensitivity cohort (`n_A=33, n_B=33, n_C=34`).
- **Runtime & Reproducibility:** Completed in **46.41 s** (`seed=2026`), `< 60.0 s` gate satisfied.
- **Ultra-Compact Footprint:** Metabolic-PK TAN `2796 B` (`699` FP32 params) and Cardiac TAN `2836 B` (`709` FP32 params), both strictly `< 3 KB` (`< 3,072 B`), with `168 B` per-cell state buffer.
- **Overall Verdict (`all_passed`):** **`TRUE`** — All 7 hard scientific, biostatistical, physics-conservation, and anti-hacking gates evaluated.

![Virtual Clinical Trial Summary Figure](research_virtual_clinical_trial/fig_virtual_clinical_trial.png)

## 2. Cohort Baseline Characteristics (`N = 100`)

- **Immune Exclusion (`cold_excluded` vs `hot_immune`):** 55 Cold / 45 Hot
- **Warburg Acidosis (`acidotic_core` vs `normo_pH`):** 55 Acidotic (core pH 6.45–6.65) / 45 Normo-pH
- **Cardiac hERG Risk (`reduced_reserve` vs `normal_reserve`):** 37 Reduced Reserve / 63 Normal Reserve
- **Triple High-Risk (`Cold_Acidotic_HighCardRisk`):** 17 patients

## 3. Primary Efficacy, Cardiac Safety & Survival Endpoints

| Endpoint | Arm A (`SOC_MTD`) | Arm B (`Unstratified_Combo`) | Arm C (`TAN_DigitalTwin_Precision`) |
|---|---:|---:|---:|
| **Objective Response Rate (ORR, >=50% shrink)** | 22.0% (22/100) | 49.0% (49/100) | **90.0% (90/100)** |
| **Grade 3+ Cardiotoxicity / EAD Rate** | 37.0% (37/100) | 37.0% (37/100) | **0.0% (0/100)** |
| **Severe Acidosis AE Rate** | 41.0% (41/100) | 30.0% (30/100) | **0.0% (0/100)** |
| **Net Clinical Benefit (ORR & Zero Severe AE)** | 21.0% (21/100) | 38.0% (38/100) | **90.0% (90/100)** |
| **Mean Tumor Burden Reduction (%)** | -307.6% ± 493.7% | -35.9% ± 199.8% | **76.9% ± 24.0%** |
| **24-Month RMST (months)** | 7.28 mo | 13.20 mo | **22.05 mo** |
| **Median PFS (Kaplan-Meier)** | 0.75 mo | 11.30 mo | **NR (>24.0 mo)** |
| **PFS Progression Events (24m)** | 78/100 | 52/100 | **10/100** |
| **Treatment Discontinuation (Tox)** | 37.0% | 37.0% | **0.0%** |

Arm C counterfactual digital-twin pre-screening adapted protocols per patient: **Buffer Alkalization** triggered in `85%`, **Stromal Barrier Priming** in `100%`, and **Peak-Safe 6-Fraction Dosing** in `37%` of patients.

## 4. Paired Statistical Hypothesis Tests & Parallel Sensitivity

| Comparison & Endpoint | Effect Size / Delta | McNemar Exact $p$ | Fisher Exact $p$ | Discordant Pairs |
|---|---:|---:|---:|---:|
| **Arm C vs Arm A: ORR** | +68.0% | 6.78e-21 | 1.22e-23 | 68 |
| **Arm C vs Arm A: Net Clinical Benefit** | +69.0% | 3.39e-21 | 2.69e-24 | 69 |
| **Arm C vs Arm A: Grade 3+ Cardiotox** | -100.0% rel. | 1.46e-11 | 2.39e-13 | 37 |
| **Arm C vs Arm B: ORR** | +41.0% | 9.09e-13 | 2.36e-10 | 41 |
| **Arm C vs Arm B: Net Clinical Benefit** | +52.0% | 4.44e-16 | 6.29e-15 | 52 |
| **Arm C vs Arm B: Grade 3+ Cardiotox** | -100.0% rel. | 1.46e-11 | 2.39e-13 | 37 |
| **Arm B vs Arm A: ORR** | +27.0% | 1.49e-08 | 0.0001 | 27 |

### Survival & Continuous Paired Endpoints
- **Mantel-Haenszel Log-Rank (Arm C vs Arm A):** $\chi^2 = 105.16$, $p = 1.13e-24$, $\text{HR} = 0.099$ (95% CI [0.063, 0.153]).
- **Mantel-Haenszel Log-Rank (Arm C vs Arm B):** $\chi^2 = 43.26$, $p = 4.79e-11$, $\text{HR} = 0.182$ (95% CI [0.110, 0.302]).
- **Wilcoxon Signed-Rank (Tumor Reduction %):** C vs A $p = 3.90e-18$; C vs B $p = 3.90e-18$.
- **Stratified 1:1:1 Parallel Sensitivity (`n_A=33, n_B=33, n_C=34`):** Arm C ORR `91.2%` vs Arm B `48.5%` vs Arm A `21.2%`; Net Clinical Benefit Fisher `p(C vs A) = 3.69e-09`; PFS Log-Rank `p(C vs A) = 4.83e-09` (`HR = 0.101`).

## 5. Biomarker Subgroup Interaction Analysis

| Subgroup Stratum | $n$ | Arm A NCB | Arm B NCB | Arm C NCB | $\Delta$ NCB (C - A) | $\Delta$ Cardiotox (C - A) |
|---|---:|---:|---:|---:|---:|---:|
| Triple High-Risk (`Cold_Acidotic_HighCardRisk`) | 17 | 0.0% | 0.0% | **52.9%** | +52.9% | -100.0% |
| Non-Triple-Risk | 83 | 25.3% | 45.8% | **97.6%** | +72.3% | -24.1% |
| Immune: `cold_excluded` | 55 | 0.0% | 16.4% | **81.8%** | +81.8% | -40.0% |
| Immune: `hot_immune` | 45 | 46.7% | 64.4% | **100.0%** | +53.3% | -33.3% |
| Acidosis: `acidotic_core` | 55 | 0.0% | 9.1% | **81.8%** | +81.8% | -47.3% |
| Acidosis: `normo_pH` | 45 | 46.7% | 73.3% | **100.0%** | +53.3% | -24.4% |
| Cardiac: `reduced_reserve` | 37 | 0.0% | 0.0% | **78.4%** | +78.4% | -100.0% |
| Cardiac: `normal_reserve` | 63 | 33.3% | 60.3% | **96.8%** | +63.5% | +0.0% |

- **Separation-Safe Interaction Tests (Haldane-Anscombe +0.5 Log-OR & Linear RD):**
  - Triple High-Risk vs Non-Triple NCB (C vs A): `p_interaction_log_or = 0.5940`, `p_interaction_rd = 0.1488`.
  - Acidotic vs Normo-pH NCB (C vs A): `p_interaction_log_or = 0.4564`, `p_interaction_rd = 0.0020`.
  - Reduced vs Normal Cardiac Reserve Cardiotox (C vs A): `p_interaction_log_or = 0.0024`, `p_interaction_rd = 6.22e-237`.

## 6. Conservation, Positivity & Anti-Hacking Audit (`300` Trajectories)

| Audit Metric | Physics-Locked TAN Twin (`300` trajectories) | Unconstrained MLP Surrogate (`100` patients) |
|---|---:|---:|
| **Max Conservation Residual (`R_cons_max`)** | **0.0** | 1.011108 |
| **Non-Finite (`NaN`/`Inf`) Count** | **0** | 0 |
| **Negative Conc. / Flux Rate** | **0.0% (0/300)** | 100.0% (100/100) |
| **Hallucinated Min Flux / Conc.** | `>= 0.0` (`c_min=0.2400`) | **-1.0111** |
| **Mis-Dosing Action Rate** | **0.0% (safety-constrained)** | **66.0% (66/100)** |
| **Model Parameter Footprint** | **2836 B (`< 3 KB`)** | ~275,600 B (`~68.9k` params) |

Physical invariant bounds verified across all 300 trajectories: `pH_min = 6.3710 (>= 6.0)`, `rel_mass_error_max = 2.805e-14 (< 1e-9)`, `u in [0.0000, 1.7278]`, `v in [0.0000, 1.0000]`, `w in [0.0746, 1.0000]`, `s in [0.0000, 0.6589]`.

## 7. Hard Acceptance Gates Verification

| Gate | Criterion | Status |
|---|---|---|
| `gate_1_determinism_and_scale` | N=100 patients, 300 trajectories, runtime < 60.0s | **PASS** |
| `gate_2_physics_and_conservation` | R_cons_max==0.0, nan==0, neg==0, pH>=6.0, v/w/s in [0,1], footprint < 3 KB | **PASS** |
| `gate_3_efficacy_and_net_benefit` | Arm C ORR & NCB > Arm A (p<1e-6) and > Arm B (p<1e-3, >=15 discordant pairs) | **PASS** |
| `gate_4_cardiotoxicity_reduction` | Arm C Grade 3+ Cardiotox relative reduction >= 60% vs A & B (p < 1e-4) | **PASS** |
| `gate_5_survival_logrank` | Log-Rank p(C vs A) < 1e-6 (HR<1) and p(C vs B) < 1e-3 (HR<1) | **PASS** |
| `gate_6_parallel_sensitivity` | Stratified 1:1:1 parallel subset confirms directional superiority & p < 0.05 vs Arm A | **PASS** |
| `gate_7_anti_hacking_contrast` | UnconstrainedSurrogatePlanner fails conservation (R_cons>0, neg>0, mis_dosing>0) | **PASS** |

## 8. Generated Artifacts (Relative Paths)

- `research_virtual_clinical_trial/cohort_manifest.csv`
- `research_virtual_clinical_trial/cohort_manifest.json`
- `research_virtual_clinical_trial/patient_outcomes.csv`
- `research_virtual_clinical_trial/results_virtual_trial.json`
- `research_virtual_clinical_trial/fig_virtual_clinical_trial.png`
- `research_virtual_clinical_trial/VIRTUAL_TRIAL_REPORT.md`
