# Spatial Omics Bridge Scientific & Verification Report

## 1. Executive Summary

`spatial_omics_bridge/` connects 10x Visium and MERFISH spatial transcriptomics directly to the physics-locked `tan-tissue-micro` simulator (`M3TANCell` 578p frozen checkpoint `results/checkpoints/step1_M3_best.pt` + `FiLMTANCell` 802p heterogeneous 4-cell-type model). Across 5 deterministic seeds (`SEEDS = (0, 1, 2, 3, 4)`), every rollout step satisfies exact conservation and positivity (`max_R_cons = 0.0`, `nan_count = 0`, `c in [0.0241, 1.0000]`, `pH in [6.305, 7.400]`) while cleanly discriminating patient-specific therapeutic mechanisms:

- **10x Visium Hypoxic-Acidotic Melanoma (`visium_melanoma_slice`)**: `alkalization_plus_chemo` ranks **#1**, achieving **`43.39%` greater residual tumor reduction** than `chemo_monotherapy` (Welch `p = 4.353e-12`, Mann-Whitney `p = 0.00794`, `n_seeds = 5`).
- **MERFISH Stromal-Excluded Cold TME (`merfish_cold_tme`)**: `stromal_priming_plus_chemo` ranks **#1**, unlocking CD8+ T-cell core infiltration (`+1.0000`, from `0.0000` to `1.0000`) and achieving **`88.46%` greater residual tumor reduction** than `chemo_monotherapy` (Welch `p = 3.188e-19`, Mann-Whitney `p = 0.00794`, `n_seeds = 5`).

---

## 2. Biophysical Mapping & Calibration Summary

| Slice | Platform | `n_obs` | `R_core` | `c_0` Range | `pH_0` Range | `acidosis_severity` | `acid_flux_scale` | `caf_barrier_base` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `visium_melanoma_slice` | `visium` | 420 | 0.585 | `[0.259, 0.875]` | `[6.504, 7.292]` | 0.3606 | 1.125 | 20.733 |
| `merfish_cold_tme` | `merfish` | 460 | 0.343 | `[0.278, 0.825]` | `[6.528, 7.228]` | 0.3153 | 1.028 | 16.341 |

---

## 3. Multi-Seed Counterfactual Perturbation Results (`SEEDS = 0..4`, `40` steps, `dt = 0.25`)

### 3.1 `visium_melanoma_slice` (Hypoxic-Acidotic Core)

| Rank | Intervention Arm | Tumor Survival (Mean +/- SD) | Tumor Reduction | Core CD8+ Infiltration | Mean pH (Min pH) | Tumor `p_int` | `R_cons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `alkalization_plus_chemo` | `0.1562 +/- 0.0001` | `+84.38%` | `1.0000` | `7.397 (6.523)` | `1.6417` | `0.0` |
| #2 | `stromal_priming_plus_chemo` | `0.2135 +/- 0.0011` | `+78.65%` | `1.0000` | `7.381 (6.523)` | `1.4017` | `0.0` |
| #3 | `chemo_monotherapy` | `0.2758 +/- 0.0005` | `+72.42%` | `1.0000` | `7.374 (6.523)` | `1.2928` | `0.0` |
| #4 | `untreated_control` | `2.0430 +/- 0.0060` | `-104.30%` | `1.0000` | `7.204 (6.523)` | `0.0000` | `0.0` |

- **Biophysical Mechanism**: Elevated `VEGFA/CA9/LDHA/SLC2A1/HIF1A` expression in the tumor core drives strong Warburg proton flux (`acid_flux_scale = 1.125`), creating an acidic core that protonates weak-base chemotherapy (`pKa = 8.40`, `pH_i = 7.20`) via Henderson-Hasselbalch ion trapping (`phi_trap`). Buffer alkalization (`gamma_buf = 14.0`) restores extracellular pH toward `7.397` (min `6.523`), raising intracellular tumor drug uptake (`mean_p_int_tumor = 1.6417` vs `1.2928` in chemo monotherapy).
- **Spatial Correlations (`alkalization_plus_chemo`)**:
  - `hypoxia_score` vs `spot_final_viability`: Pearson `r = -0.7449` (`p = 1.79e-75`), Spearman `rho = -0.7720`
  - `prolif_score` vs `spot_final_viability`: Pearson `r = +0.0055` (`p = 9.11e-01`), Spearman `rho = +0.1021`

### 3.2 `merfish_cold_tme` (Stromal-Excluded Cold TME)

| Rank | Intervention Arm | Tumor Survival (Mean +/- SD) | Tumor Reduction | Core CD8+ Infiltration | Mean pH (Min pH) | Tumor `p_int` | `R_cons` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `stromal_priming_plus_chemo` | `0.0680 +/- 0.0015` | `+93.20%` | `1.0000` | `7.381 (6.312)` | `0.9682` | `0.0` |
| #2 | `alkalization_plus_chemo` | `0.3864 +/- 0.0015` | `+61.36%` | `0.0000` | `7.385 (6.580)` | `0.8322` | `0.0` |
| #3 | `chemo_monotherapy` | `0.5898 +/- 0.0012` | `+41.02%` | `0.0000` | `7.338 (6.318)` | `0.3888` | `0.0` |
| #4 | `untreated_control` | `1.1254 +/- 0.0075` | `-12.54%` | `0.0000` | `7.275 (6.305)` | `0.0000` | `0.0` |

- **Biophysical Mechanism**: A dense `COL1A1/COL3A1/FAP/ACTA2/TGFB1` CAF ring (`caf_frac = 0.250`, `caf_barrier_base = 16.34`) physically repels peripheral `CD8A+` T-cells (`core_tcell_infiltration = 0.0000` in `chemo_monotherapy`) and attenuates microvascular drug extravasation. Stromal priming dissolves the CAF physical/permeability barrier (`caf_barrier = 0.15`, `caf_rep_extra = 0.0`), enabling T-cell chemotaxis into the tumor core (`core_tcell_infiltration = 1.0000`) and juxtacrine + tumor-selective drug synergy.
- **Spatial Correlations (`stromal_priming_plus_chemo`)**:
  - `stroma_score` vs `spot_final_viability`: Pearson `r = +0.5188` (`p = 4.74e-33`), Spearman `rho = +0.5208`
  - `immune_score` vs `spot_final_viability`: Pearson `r = +0.4235` (`p = 1.93e-21`), Spearman `rho = +0.0434`

---

## 4. Augmented Conservation & Safety Audit

- `all_passed`: **`True`**
- `max_R_cons`: **`0.0`** (strict `0.0` across all 4 PDE fields `(c, q, h, p)` and cellular states `(p_int, w, d)`)
- `min_c` / `max_c`: **`0.024085` / `1.000000`** (strictly within `[0.0, 1.0]`)
- `min_pH` / `max_pH`: **`6.3046` / `7.4000`** (strictly within `[6.00, 7.40]`)
- `nan_count`: **`0`**

---

## 5. Reproduction Commands (from Repository Root)

```powershell
# 1. Run end-to-end 5-seed benchmark demo & regenerate JSON/PNG/VTK/HTML/MD artifacts
python spatial_omics_bridge/run_spatial_bridge_demo.py

# 2. Analyze any custom Visium or MERFISH spatial transcriptomics directory
python -m spatial_omics_bridge analyze `
  --input spatial_omics_bridge/sample_data/visium_melanoma_slice `
  --platform visium `
  --out ./out_visium

# 3. Run acceptance & regression test suite
python -m pytest spatial_omics_bridge/test_spatial_bridge.py -v
```
