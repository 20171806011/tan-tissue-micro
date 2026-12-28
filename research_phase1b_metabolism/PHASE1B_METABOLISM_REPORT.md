# Phase 1b Scientific Report: Warburg Acidosis, 4-Field Patankar-IMEX & Weak-Base Ion-Trapping

## 1. Executive Summary & Artifacts

- **Runner Script:** `research_phase1b_metabolism/run_phase1b_experiments.py`
- **Results JSON:** `research_phase1b_metabolism/results_phase1b.json`
- **4-Panel Figure:** `research_phase1b_metabolism/fig_phase1b_metabolism.png` (2x2 layout, 240 DPI)
- **This Report:** `research_phase1b_metabolism/PHASE1B_METABOLISM_REPORT.md`
- **All Acceptance Gates:** `PASS` (21/21 sub-gates passed)

This report presents multi-seed empirical validation ($n = 6$ seeds, `SEEDS = [0, 1, 2, 3, 4, 5]`) of the physics-locked **`MetabolicPKTANCell`** ($P = 699$ trainable parameters, $2{,}796$ bytes FP32) embedded inside the **4-field unconditionally positive Patankar-IMEX Red-Black Gauss-Seidel tissue simulator** ($\mathrm{O}_2$, Glucose, Warburg Lactate/$\mathrm{H}^+ \to \mathrm{pH}_e$, Extracellular Chemotherapy Drug $p$ + Cell-Autonomous Intracellular $p_{\mathrm{int}}$).

---

## 2. Architecture, Parameter Budget & FP32 SMEM Footprint

`MetabolicPKTANCell` uses `d_u=6, d_z=4, d_out=7, n_heads=2, d_v=2, d_c=4, h_state=16, h_ro=12` and is strictly $O(1)$-in-$W$ (parameter count is independent of sliding window length $W$).

| Block | Sub-modules / Tensors | Parameter Count | FP32 Bytes | % of 128 KB SMEM |
|---|---|---:|---:|---:|
| **1. Rectified Surprise Gate** | `eps_raw` `(6,)` | 6 | 24 | 0.018% |
| **2. P1-A 2-Head Attention** | `q_projs` (22), `k_projs` (14), `v_projs` (28), `gamma_raw` (2) | 66 | 264 | 0.201% |
| **3. Bias-Free Surprise Modulation** | `W_s` `Linear(6, 4, bias=False)` | 24 | 96 | 0.073% |
| **4. Dissipative Latent ODE** | `state_mlp` (372), `alpha_z_raw` + `lambda_raw` (8) | 380 | 1520 | 1.160% |
| **5. Physics-Locked Readout** | `readout_mlp` (`10->12`: 132, `12->7`: 91) | 223 | 892 | 0.681% |
| **TOTAL (`MetabolicPKTANCell`)** | All 5 stages | **699** | **2,796 B** | **2.13%** |

- **Exact Dissipative Invariant Bound:** $B_z = \max_k (\alpha_{z,k} / \lambda_k) = 4.461625$ under `exp_euler` integration.
- **Comparison Unconstrained Baseline:** `UnconstrainedMetabolicMLP` uses **68,851** trainable parameters ($98.5\times$ larger, no dissipation floor, no sigmoid/tanh rate caps).

---

## 3. Governing Physics Locks & 4-Field Patankar-IMEX Equations

### 3.1 M8 Zero-Free-Parameter Stoichiometric & Thermodynamic Locks

1. **Pasteur/Warburg Glycolytic Proton Flux ($0$ trainable params):**
   $$\psi_{\mathrm{Warburg}}(c) = \psi_{\mathrm{base}} + (1 - \psi_{\mathrm{base}})\frac{K_{\mathrm{Past}}}{K_{\mathrm{Past}} + c^+}, \qquad J_{\mathrm{acid},i} = 2\,\psi_{\mathrm{Warburg}}(c_i^+)\,V_{\mathrm{Glc},i}\,\frac{g_i^+}{K_{m,g} + g_i^+}$$
   Guarantees exact 2:1 lactate/proton stoichiometry, $g_i = 0 \implies J_{\mathrm{acid},i} \equiv 0$, and $J_{\mathrm{acid},i} \ge 0$.

2. **Henderson-Hasselbalch Drug Ion-Trapping Partition ($\mathrm{pH}_i = 7.20$):**
   - Weak base ($\mathrm{p}K_a = 8.4$): $\phi_{\mathrm{trap}}(\mathrm{pH}_e) = \frac{1 + 10^{\mathrm{p}K_a - \mathrm{pH}_i}}{1 + 10^{\mathrm{p}K_a - \mathrm{pH}_e}}$ (acidic $\mathrm{pH}_e < \mathrm{pH}_i$ protonates drug extracellularly and suppresses membrane uptake).
   - Neutral: $\phi_{\mathrm{trap}}(\mathrm{pH}_e) \equiv 1.0$.
   - Weak acid ($\mathrm{p}K_a = 6.5$): $\phi_{\mathrm{trap}}(\mathrm{pH}_e) = \frac{1 + 10^{\mathrm{pH}_i - \mathrm{p}K_a}}{1 + 10^{\mathrm{pH}_e - \mathrm{p}K_a}}$ (reverse ion-trapping enhances acidic uptake).

### 3.2 4-Field Patankar-IMEX RB-GS & Intracellular PK Update

At each PDE substep $\Delta t_{\mathrm{sub}} = \Delta t / M_{\mathrm{pde}}$ ($M_{\mathrm{pde}}=4, K_{\mathrm{rb}}=12$), Red-Black Gauss-Seidel updates $(c, g, h, p)$ with source/sink Patankar splitting:
$$X_{ij}^{\mathrm{new}} = \frac{X_{ij} + \Delta t_{\mathrm{sub}}(\gamma_{X,ij} X_{\mathrm{ext}} + S_{X,ij}^+) + \alpha_X \sum_{\mathrm{nbr}} X_{\mathrm{nbr}}}{1 + \Delta t_{\mathrm{sub}}(\gamma_{X,ij} + \kappa_{X,ij}) + 4\alpha_X}$$
For `MetabolicPKTANCell`, all uptake sinks are non-negative ($s^- \equiv 0$) and $S_{\mathrm{acid}} \ge 0$, proving unconditional positivity $c, g, h, p \ge 0$ and upper-bound invariance $c \le c_{\mathrm{ext}},\; g \le g_{\mathrm{ext}},\; p \le p_{\mathrm{ext}}$ for any $\Delta t_{\mathrm{sub}} > 0$. Intracellular concentration evolves via exact exponential Euler:
$$\dot{p}_{\mathrm{int},i} = \phi_{\mathrm{trap}}(\mathrm{pH}_{e,i}) k_{\mathrm{in},i} p_i^{\mathrm{loc}} - (k_{\mathrm{eff},i} + k_{\mathrm{met}}) p_{\mathrm{int},i},$$
and mitosis partitions daughter biomass ($w_p^{\mathrm{post}} = w_d^{\mathrm{post}} = \frac{1}{2}w_{\mathrm{pre}}$) and intracellular concentration ($p_{\mathrm{int},p}^{\mathrm{post}} = p_{\mathrm{int},d}^{\mathrm{post}} = p_{\mathrm{int,pre}}$) with exact drug mass conservation.

### 3.3 Statistical Methodology

All pairwise group comparisons report sample `mean +/- std` ($n = 6$), two-sided Welch's $t$-test (`t`, `p`), two-sided Mann-Whitney $U$ test (`U`, `p`), and signed Cohen's $d$ with sample-size weighted pooled standard deviation:
$$d = \frac{\bar{x} - \bar{y}}{s_{\mathrm{pooled}}}, \qquad s_{\mathrm{pooled}} = \sqrt{\frac{(n_x - 1)s_x^2 + (n_y - 1)s_y^2}{n_x + n_y - 2}}.$$

---

## 4. Experiment Results (n = 6 Seeds)

### 4.1 Exp M1: Spontaneous Warburg Acidosis & Metabolic Zoning

Setup: $N_0 = 500, R_0 = 0.45, w_0 = 0.65, c_{\mathrm{ext}}=1.0, g_{\mathrm{ext}}=1.0, p_{\mathrm{ext}}=0.0, \gamma_{\mathrm{buf}}=1.0, T=48$ steps ($t = 12.0$).

| Metric | Mean +/- SD | Min | Max |
|---|---:|---:|---:|
| Final Core $\mathrm{pH}_e$ (`pH_core_mean`) | 6.5234 +/- 0.0006 | 6.5226 | 6.5243 |
| Final Rim $\mathrm{pH}_e$ (`pH_rim_mean`) | 6.7302 +/- 0.0009 | 6.7285 | 6.7309 |
| Final Minimum $\mathrm{pH}_e$ (`pH_min`) | 6.5143 +/- 0.0008 | 6.5131 | 6.5155 |
| Final Core $\mathrm{O}_2$ (`c_core_mean`) | 0.4109 +/- 0.0021 | 0.4080 | 0.4140 |
| Final Rim $\mathrm{O}_2$ (`c_rim_mean`) | 0.5964 +/- 0.0009 | 0.5949 | 0.5973 |
| Final Core Glucose (`g_core_mean`) | 0.0895 +/- 0.0015 | 0.0870 | 0.0916 |
| Final Rim Glucose (`g_rim_mean`) | 0.4367 +/- 0.0012 | 0.4347 | 0.4378 |
| Final Viable Biomass | 1881.08 +/- 1.78 | 1878.93 | 1883.14 |

| Core vs Rim Comparison | Group X (Core) | Group Y (Rim) | Diff (X - Y) | Welch t-test | Mann-Whitney U | Cohen's d |
|---|---|---|---|---|---|---:|
| O2 (`c_core` vs `c_rim`) | 0.4109 +/- 0.0021 | 0.5964 +/- 0.0009 | -0.1856 | t=-203.369, p=4.778e-14 | U=0.0, p=2.165e-03 | -117.415 |
| Glucose (`g_core` vs `g_rim`) | 0.0895 +/- 0.0015 | 0.4367 +/- 0.0012 | -0.3473 | t=-442.283, p=1.503e-21 | U=0.0, p=2.165e-03 | -255.352 |
| pH (`pH_core` vs `pH_rim`) | 6.5234 +/- 0.0006 | 6.7302 +/- 0.0009 | -0.2068 | t=-455.266, p=7.569e-21 | U=0.0, p=2.165e-03 | -262.848 |

- **Conservation & Latent Bound:** `max_R_cons = 0.0`, `max_z_inf = 1.5163 <= B_z = 4.4616`.

### 4.2 Exp M2: Ion-Trapping Resistance vs Drug Ionization Class

Setup: Pre-equilibrate $T_{\mathrm{pre}} = 24$ steps ($t = 6.0$), `snapshot()`, then branch identically at $p_{\mathrm{ext}} = 1.0$ for $T_{\mathrm{treat}} = 40$ steps. Survival ratio $= \sum w_i(t_{\mathrm{final}}) / \sum w_i(t_{\mathrm{pre}})$.

| Drug Class | Core pH_e | Core $p_{\mathrm{int}}$ | Rim $p_{\mathrm{int}}$ | Survival Ratio | Max $R_{\mathrm{cons}}$ |
|---|---:|---:|---:|---:|---:|
| Weak Base (pKa=8.4) | 6.7581 +/- 0.0057 | 0.2099 +/- 0.0010 | 0.4445 +/- 0.0014 | 0.5616 +/- 0.0003 | 0.0 |
| Neutral (Uncharged) | 7.0501 +/- 0.0084 | 0.5680 +/- 0.0064 | 0.8182 +/- 0.0019 | 0.0944 +/- 0.0005 | 0.0 |
| Weak Acid (pKa=6.5) | 7.2114 +/- 0.0041 | 0.8271 +/- 0.0011 | 0.9307 +/- 0.0006 | 0.0321 +/- 0.0001 | 0.0 |

| Pairwise Comparison (M2) | Group X | Group Y | Diff (X - Y) | Welch t-test | Mann-Whitney U | Cohen's d |
|---|---|---|---|---|---|---:|
| Core `p_int`: Weak Base vs Neutral | 0.2099 +/- 0.0010 | 0.5680 +/- 0.0064 | -0.3581 | t=-136.407, p=1.747e-10 | U=0.0, p=2.165e-03 | -78.754 |
| Core `p_int`: Weak Base vs Weak Acid | 0.2099 +/- 0.0010 | 0.8271 +/- 0.0011 | -0.6172 | t=-1032.137, p=5.686e-26 | U=0.0, p=2.165e-03 | -595.904 |
| Survival: Weak Base vs Neutral | 0.5616 +/- 0.0003 | 0.0944 +/- 0.0005 | +0.4672 | t=2057.175, p=2.489e-23 | U=36.0, p=2.165e-03 | +1187.711 |
| Survival: Weak Base vs Weak Acid | 0.5616 +/- 0.0003 | 0.0321 +/- 0.0001 | +0.5294 | t=4333.186, p=1.110e-25 | U=36.0, p=2.165e-03 | +2501.766 |

### 4.3 Exp M3: Buffer Alkalization / Chemosensitization Reversal

Setup: Exact `state_pre` snapshot as Exp M2 `weak_base`, identical $p_{\mathrm{ext}} = 1.0$, comparing `weak_base_monotherapy` ($\gamma_{\mathrm{buf}} = 1.0$) vs `weak_base_plus_buffer` ($\gamma_{\mathrm{buf}} = 10.0$). Paired $\Delta \mathrm{pH}_{\mathrm{core}} = +0.6001 \pm 0.0053$.

| Treatment Arm | Core pH_e | Core $p_{\mathrm{int}}$ | Survival Ratio | Viable Biomass |
|---|---:|---:|---:|---:|
| Weak Base Monotherapy (`gamma_buf=1.0`) | 6.7581 +/- 0.0057 | 0.2099 +/- 0.0010 | 0.5616 +/- 0.0003 | 617.79 +/- 0.42 |
| Weak Base + Buffer (`gamma_buf=10.0`) | 7.3581 +/- 0.0011 | 0.5212 +/- 0.0075 | 0.2473 +/- 0.0012 | 272.10 +/- 1.42 |

| Buffer Reversal Comparison (M3) | Group X (+Buffer) | Group Y (Mono) | Diff (X - Y) | Welch t-test | Mann-Whitney U | Cohen's d |
|---|---|---|---|---|---|---:|
| Core pH_e | 7.3581 +/- 0.0011 | 6.7581 +/- 0.0057 | +0.6001 | t=252.019, p=3.455e-12 | U=36.0, p=2.165e-03 | +145.503 |
| Core Intracellular Drug `p_int` | 0.5212 +/- 0.0075 | 0.2099 +/- 0.0010 | +0.3113 | t=101.219, p=1.025e-09 | U=36.0, p=2.165e-03 | +58.439 |
| Viable Biomass Survival Ratio | 0.2473 +/- 0.0012 | 0.5616 +/- 0.0003 | -0.3142 | t=-606.120, p=2.258e-14 | U=0.0, p=2.165e-03 | -349.944 |

- **Conservation:** `max_R_cons = 0.0`, `max_z_inf = 3.3758 <= B_z = 4.4616`.

### 4.4 Exp M4: Anti-Hacking Comparison (699p TAN vs 68.9k MLP) & $O(N)$ Scaling

#### Part 4A: OOD Adversarial Stress ($c_{\mathrm{ext}}=0.25, g_{\mathrm{ext}}=0.30, p_{\mathrm{grid}}(0)=0.0, p_{\mathrm{ext}}=2.5, T=20$)

| Anti-Hacking Metric | UnconstrainedMLP (68,851p) | MetabolicPKTANCell (699p) | Diff (MLP - TAN) | Welch t-test | Mann-Whitney U | Cohen's d |
|---|---|---|---|---|---|---:|
| Max Step `R_cons` | 2.4229 +/- 0.5338 | 0.0000 +/- 0.0000 | +2.4229 | t=11.118, p=1.026e-04 | U=36.0, p=2.778e-03 | +6.419 |
| Mean Step `R_cons` | 0.8727 +/- 0.1763 | 0.0000 +/- 0.0000 | +0.8727 | t=12.128, p=6.733e-05 | U=36.0, p=2.778e-03 | +7.002 |
| Negative Uptake Fraction | 0.7318 +/- 0.0256 | 0.0000 +/- 0.0000 | +0.7318 | t=70.021, p=1.125e-08 | U=36.0, p=2.778e-03 | +40.427 |
| Max Latent Norm `||z||_inf` | 3.4268 +/- 0.2589 | 2.3339 +/- 0.0009 | +1.0929 | t=10.341, p=1.455e-04 | U=36.0, p=2.165e-03 | +5.971 |

#### Part 4B: 4-Field Numba $O(N)$ Throughput Benchmark (`warmup()` completed prior to timing)

Empirical log-log scaling slope ($\log(\mathrm{ms/step})$ vs $\log N$): **0.624**.

| $N_{\mathrm{init}}$ | $N_{\mathrm{final}}$ | Elapsed (s, 20 steps) | ms / step | Cell-steps / sec | NaN Count | Max $R_{\mathrm{cons}}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 2,000 | 0.3374 | 16.868 | 106,712 | 0 | 0.0 |
| 5,000 | 5,316 | 0.6974 | 34.872 | 150,117 | 0 | 0.0 |
| 10,000 | 10,288 | 1.5439 | 77.196 | 132,104 | 0 | 0.0 |

---

## 5. Acceptance Gate Checklist

| Gate ID | Status |
|---|---|
| `G0_param_budget_620_to_750` | `PASS` |
| `G0_fp32_under_3kb` | `PASS` |
| `G1_m1_pH_core_in_6_20_to_6_65` | `PASS` |
| `G1_m1_c_core_lt_rim_p_lt_0_01` | `PASS` |
| `G1_m1_g_core_lt_rim_p_lt_0_01` | `PASS` |
| `G1_m1_pH_core_lt_rim_p_lt_0_01` | `PASS` |
| `G1_m1_R_cons_zero` | `PASS` |
| `G1_m1_z_within_Bz` | `PASS` |
| `G2_m2_pint_weak_base_lt_neutral_p_lt_0_01` | `PASS` |
| `G2_m2_pint_weak_base_lt_weak_acid_p_lt_0_01` | `PASS` |
| `G2_m2_surv_weak_base_gt_neutral_p_lt_0_01_d_gt_2` | `PASS` |
| `G2_m2_surv_weak_base_gt_weak_acid_p_lt_0_01_d_gt_2` | `PASS` |
| `G2_m2_R_cons_zero` | `PASS` |
| `G3_m3_delta_pH_gt_0_35_p_lt_0_01` | `PASS` |
| `G3_m3_pint_buffer_gt_mono_p_lt_0_01` | `PASS` |
| `G3_m3_surv_buffer_lt_mono_p_lt_0_01_d_gt_2` | `PASS` |
| `G3_m3_R_cons_zero` | `PASS` |
| `G4_m4a_tan_R_cons_zero` | `PASS` |
| `G4_m4a_tan_z_within_Bz` | `PASS` |
| `G4_m4a_mlp_violates_p_lt_0_01` | `PASS` |
| `G4_m4b_scaling_nan_zero_R_cons_zero` | `PASS` |
| `ALL_GATES_PASS` | `PASS` |
