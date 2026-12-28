# Independent Second Real Wet-Lab Benchmark: PC-3 Scratch Assay (`wetlab_extra/`)

- **Run Mode:** `full` (`n_iters=45`, `pool_size=12`, `T_push=9`, `seed=20261226`, `runtime=422.62 s`)
- **Dataset:** Jin et al. (2016) / Browning et al. (2020) PC-3 Scratch Assay (scratchIBM)
- **Repository & Verification:** `https://github.com/ap-browning/scratchIBM` — `9` wells, `27` real single-cell CSV files (`allow_offline_fixture=False`, 100% SHA-256 verified against `wetlab_extra/data_real/manifest.json`).
- **Provenance & Citations:**
  1. Jin W, Shah ET, Penington CJ, McCue SW, Chopin LK, Simpson MJ (2016), *J. Theor. Biol.* **390**:136-145 (`DOI: 10.1016/j.jtbi.2015.10.040`).
  2. Browning AP, Jin W, Plank MJ, Simpson MJ (2020), *J. R. Soc. Interface* **17**:20200143 (`DOI: 10.1098/rsif.2020.0143`).
- **Candid Provenance Note:** While Jin et al. (2016) also discuss aggregated 1D bin statistics for higher seeding densities (`14k-20k`), the public `ap-browning/scratchIBM` repository provides single-cell 2D `(x, y)` coordinates strictly for the 9 wells spanning `{8000, 10000, 12000}` cells/well at `t in {0, 18, 36} h` (`12h -> 0h`, `30h -> 18h`, `48h -> 36h`; 27 SHA-256-verified CSV files). No synthetic fallback data was used.

## 1. Domain Mapping, `rho_seal=800.0` Open-Dish Scaling & Boundary Analysis

- **Dimensionless Mapping:** `l0_um = 950.0` maps the `1900 um` perpendicular axis bijectively onto `[-1, +1]`, while the `1440 um` parallel FOV occupies `x_norm in [-0.7579, +0.7579]`. Cell spacing `r_eq = 0.021` (`19.95 um`), `r_cut = 0.033`, `dt = 0.25` (`2.0 h/step`, `T_total = 18`), and `M_mech = 5` (`dt_mech = 0.05 < 7/120`).
- **Open-Dish `rho_seal = 800.0` Rescaling (`12000_H3` at `36 h`, `N = 2013`):** On confluent `12000_H3` (`rho_m` mean `311.5`, p95 `1004.5`, max `2068.2`), unscaled 3D spheroid `rho_seal = 120.0` drops `gamma_bath / gamma_0` at p95 to `0.000232` and collapses `c_min` to `0.3319` (artificial hypoxic necrosis). Scaling to `rho_seal = 800.0` maintains `gamma_bath / gamma_0 = 0.2849` at p95 and `c_min = 0.8334 >= 0.70`, preserving realistic open-dish oxygenation.
- **Rectangular FOV vs Square Dirichlet Boundary (`lateral_escape_fraction`):** Because `src/tan_tissue/pde.py` enforces $c = c_{ext}$ on all four walls of `[-1, 1]^2` while imaged cells occupy `|x_norm| <= 0.7579`, lateral cell-free strips exist near `|x_norm| > 0.7579`. Measured 36 h `lateral_escape_fraction` on held-out wells: M3=`0.0600`, M0=`0.0507`, M1=`0.0001`. This lateral escape accounts for part of the residual density deficit relative to periodic/no-flux wells.
- **Cell-Cycle Biomass Proxy Note:** Training initializes `w(0) ~ U(0.425, 0.85)` (`mean = 0.6375`) and uses differentiable `N_eff = sum(w) / 0.6375`, which has a known ~4.0% steady-state bias relative to the exponential-growth cell-age mean `w_div / (2 ln 2) = 0.6131`. Final evaluation uses `HardDiscreteSimulator` discrete live cell indicator `I(w_i > 0.15)` directly so reported metrics carry zero proxy bias.

## 2. Empirical Dataset Summary (`W_gap` & Front Speed)

| Well | Split | N (0h / 18h / 36h) | W_gap 0h (um) | W_gap 18h (um) | W_gap 36h (um) | Exp v_front (um/h) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| 8000_E2 | train | 183 / 322 / 652 | 1008.9 | 997.8 | 908.3 | 1.396 |
| 8000_F2 | train | 427 / 657 / 1077 | 1064.2 | 984.8 | 858.3 | 2.859 |
| 8000_G2 | train | 299 / 528 / 927 | 1034.9 | 1029.9 | 955.7 | 1.100 |
| 10000_A2 | train | 522 / 849 / 1414 | 816.5 | 809.5 | 753.8 | 0.871 |
| 10000_H1 | train | 354 / 549 / 893 | 910.1 | 898.5 | 943.7 | -0.466 |
| 10000_H2 | train | 404 / 636 / 1121 | 806.8 | 832.4 | 809.1 | -0.032 |
| 12000_D2 | holdout | 731 / 1155 / 1974 | 904.4 | 887.6 | 809.2 | 1.323 |
| 12000_F3 | holdout | 692 / 1336 / 1853 | 931.9 | 812.1 | 573.1 | 4.983 |
| 12000_H3 | holdout | 677 / 1200 / 2013 | 915.9 | 797.8 | 618.8 | 4.127 |

## 3. Train Pooled vs. Blind Zero-Shot (`12,000` Holdout) Generalization (`M3 (578)` vs `M0 (588)` vs `M1 (68k)`)

### 3.1 Train Pooled (`8,000` & `10,000`, 6 wells) vs. Blind Zero-Shot Holdout (`12,000`, 3 wells)

| Model | Params | Split | rho RMSE (cells/mm^2) | rho NRMSE | Pearson r | Front Speed Abs Err (um/h) | Mean Front Rel Err | N RMSE | N MAPE |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M3 (TAN-Cell)** | 578 | Train Pooled (8k+10k) | 103.19 | 0.3520 | 0.9541 | 1.025 | 4.1993 | 109.3 | 0.1040 |
| **M3 (TAN-Cell)** | 578 | Blind Holdout (12k) | 220.00 | 0.3789 | 0.9331 | 2.884 | 0.7607 | 162.5 | 0.0802 |
| **M0 (Markov)** | 588 | Train Pooled (8k+10k) | 116.67 | 0.3980 | 0.9555 | 1.052 | 2.8983 | 145.3 | 0.1348 |
| **M0 (Markov)** | 588 | Blind Holdout (12k) | 244.07 | 0.4204 | 0.9347 | 3.006 | 0.8166 | 218.8 | 0.1061 |
| **M1 (68k Overparam)** | 68360 | Train Pooled (8k+10k) | 269.47 | 0.9192 | 0.8994 | 1.618 | 5.9393 | 358.2 | 0.2877 |
| **M1 (68k Overparam)** | 68360 | Blind Holdout (12k) | 398.03 | 0.6856 | 0.8564 | 3.453 | 1.0145 | 292.0 | 0.1387 |

### 3.2 Conservation & Trust Guardrails (`M3 (578)` vs `M0 (588)` vs `M1 (68k)` on Held-Out `12,000`)

| Model | Params | R_cons_max | R_cons_mean | conservation_violation_rate | neg_vmax_frac_mean | max_c_over_cext | z_inf_max | B_z | slot_overflow_count | lateral_escape_fraction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M3 (TAN-Cell)** | 578 | 0.000000e+00 | 0.000000e+00 | 0.0000 | 0.0000 | 1.000000 | 0.3865 | 1.2093 | 0 | 0.0600 |
| **M0 (Markov)** | 588 | 0.000000e+00 | 0.000000e+00 | 0.0000 | 0.0000 | 1.000000 | 0.0000 | N/A | 0 | 0.0507 |
| **M1 (68k Overparam)** | 68360 | 1.060506e+00 | 1.035365e+00 | 1.0000 | 0.0000 | 1.000000 | 0.7161 | N/A | 0 | 0.0001 |

### 3.3 Per-Initial-Density Breakdown (`8000`, `10000`, `12000`, mean across 3 replicates each)

| Model | Seeding Density | Split | Mean rho RMSE (cells/mm^2) | Mean rho NRMSE | Mean Pearson r | Mean Front Abs Err (um/h) | Mean Front Rel Err | Mean N RMSE | Mean N MAPE |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 (578) | 8000 | Train | 103.19 | 0.4006 | 0.9412 | 1.252 | 0.6566 | 78.0 | 0.0862 |
| M3 (578) | 10000 | Train | 93.47 | 0.2876 | 0.9662 | 0.797 | 7.7420 | 112.5 | 0.1218 |
| M3 (578) | 12000 | Blind Holdout | 218.06 | 0.3751 | 0.9295 | 2.884 | 0.7607 | 134.3 | 0.0802 |
| M0 (588) | 8000 | Train | 112.79 | 0.4339 | 0.9405 | 1.430 | 0.7705 | 97.0 | 0.1065 |
| M0 (588) | 10000 | Train | 108.18 | 0.3318 | 0.9697 | 0.673 | 5.0260 | 159.4 | 0.1631 |
| M0 (588) | 12000 | Blind Holdout | 243.14 | 0.4185 | 0.9311 | 3.006 | 0.8166 | 197.6 | 0.1061 |
| M1 (68360) | 8000 | Train | 256.41 | 0.9896 | 0.8806 | 2.410 | 1.4183 | 259.3 | 0.2400 |
| M1 (68360) | 10000 | Train | 263.33 | 0.8088 | 0.9235 | 0.827 | 10.4603 | 408.2 | 0.3354 |
| M1 (68360) | 12000 | Blind Holdout | 396.11 | 0.6819 | 0.8538 | 3.453 | 1.0145 | 287.1 | 0.1387 |

### 3.4 Per-Well Held-Out Breakdown (`12000_D2`, `12000_F3`, `12000_H3`)

| Model | Well | rho RMSE | Pearson r | Exp v_front | Pred v_front | Abs Err (um/h) | Rel Err | N_36h Exp / Pred | Lateral Escape 36h |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| M3 | 12000_D2 | 177.30 | 0.9771 | 1.323 | 0.622 | 0.701 | 0.5300 | 1974 / 2241.0 | 0.0571 |
| M3 | 12000_F3 | 244.30 | 0.9003 | 4.983 | 0.792 | 4.191 | 0.8411 | 1853 / 2080.0 | 0.0668 |
| M3 | 12000_H3 | 232.57 | 0.9112 | 4.127 | 0.368 | 3.759 | 0.9109 | 2013 / 2014.0 | 0.0561 |
| M0 | 12000_D2 | 215.12 | 0.9762 | 1.323 | 0.461 | 0.861 | 0.6512 | 1974 / 2344.0 | 0.0508 |
| M0 | 12000_F3 | 266.81 | 0.8997 | 4.983 | 0.720 | 4.263 | 0.8556 | 1853 / 2173.0 | 0.0552 |
| M0 | 12000_H3 | 247.48 | 0.9173 | 4.127 | 0.235 | 3.892 | 0.9431 | 2013 / 2109.0 | 0.0460 |
| M1 | 12000_D2 | 353.99 | 0.9158 | 1.323 | -0.098 | 1.420 | 1.0739 | 1974 / 2413.0 | 0.0000 |
| M1 | 12000_F3 | 447.98 | 0.7832 | 4.983 | 0.261 | 4.722 | 0.9475 | 1853 / 2289.0 | 0.0000 |
| M1 | 12000_H3 | 386.37 | 0.8623 | 4.127 | -0.091 | 4.218 | 1.0220 | 2013 / 2313.0 | 0.0004 |

## 4. Scientific Interpretation & Limitations

- **Where `M3` Wins (and Guardrail Guarantees):** `M3` operates with only `578` parameters (`< 1%` of `M1`'s `68,360` parameters) while enforcing exact physical conservation (`R_cons_max = 0.000000e+00`, `R_cons_mean = 0.000000e+00`, `conservation_violation_rate = 0.0000`, `neg_vmax_frac_mean = 0.0000`, `max_c_over_cext = 1.000000`), provably bounded latent memory via `exp_euler` (`z_inf_max = 0.3865 <= B_z = 1.2093`), and zero slot overflow (`slot_overflow_count = 0`). Lowest held-out spatial `rho` RMSE is achieved by `M3` and lowest front-speed error by `M3`.
- **M1 Overparameterization & Physics Violations:** Without physical rate locks or dissipative latent dynamics, `M1` (`68,360` params / `68k`) suffers unphysical conservation breaches (`R_cons_max = 1.060506e+00`, `R_cons_mean = 1.035365e+00`, `conservation_violation_rate = 1.0000`, `neg_vmax_frac_mean = 0.0000`) and unconstrained latent drift (`z_inf_max = 0.7161`) under high-density `12,000` extrapolation.
- **Shared Residual Errors Across All Models:** All three models exhibit residual spatial density error at `12,000` cells/well due to (i) biological replicate variability among `12000_D2`, `12000_F3`, and `12000_H3` (especially flank confluence vs initial scratch width), (ii) the square `[-1, 1]^2` Dirichlet boundary mismatch permitting `lateral_escape_fraction` across `|x_norm| > 0.7579`, and (iii) isotropic local adhesion/crowding without explicit cell-cell contact inhibition of locomotion anisotropy.

## 5. Real Dataset SHA-256 Verification Summary (`27` CSVs)

- Verified `27` / `27` real PC-3 CSV files from `https://github.com/ap-browning/scratchIBM` against `wetlab_extra/data_real/manifest.json` (zero synthetic data).

| Relative CSV Path | SHA-256 Digest |
| :--- | :--- |
| `Data/10000_A2/PC3_10000_A2_12h.csv` | `89db679e248b7a6bfa3705f92a7fcd341685c0c413b9cc57cf0afd472b4a1a6b` |
| `Data/10000_A2/PC3_10000_A2_30h.csv` | `a2a9ebf1917d42179969a6fc9d6730f56858c46d9ed3b64d3de27c9eb8fc7772` |
| `Data/10000_A2/PC3_10000_A2_48h.csv` | `46472e0d5cc6601be9b80269f9beb350c571ecd28890f3a2e0db22f9f483c7a6` |
| `Data/10000_H1/PC3_10000_H1_12h.csv` | `7adf4e8abf296406cc921acd0e3016bdf7aadd2924f334a8929c3d7b196b2cb7` |
| `Data/10000_H1/PC3_10000_H1_30h.csv` | `94ce634590df031f94667e027bb1e56017085ed1214e0075c20e178ae57c1155` |
| `Data/10000_H1/PC3_10000_H1_48h.csv` | `42a8601102c3666f110a10f261137aae5366019a1b25a9ea9bc5013766274c63` |
| `Data/10000_H2/PC3_10000_H2_12h.csv` | `e5a37f7b842dd666885b66af025f45dfcba6315f2c640ed0046a06980229e97e` |
| `Data/10000_H2/PC3_10000_H2_30h.csv` | `a335ace0922d70e1527e490c6a25a01abb3af54d8670caf17274cc799b3907da` |
| `Data/10000_H2/PC3_10000_H2_48h.csv` | `f7245839563df5d35179df0b9e18977936b597b04084c3bc92860bef425d3ddc` |
| `Data/12000_D2/PC3_12000_D2_12h.csv` | `5d22ad2f13a03f23c22f9e8e1cdeee5e3752f05737ba349204318c063030ef9e` |
| `Data/12000_D2/PC3_12000_D2_30h.csv` | `47e1696bdf0f00c0c6eabc20a3bb508eabfb2d5c48629b0e44891c2cff9cf60e` |
| `Data/12000_D2/PC3_12000_D2_48h.csv` | `cb2e768a444ba0f621469548f6ea7d568dc5b641afdafdaa188f73deea812c0e` |
| `Data/12000_F3/PC3_12000_F3_12h.csv` | `256a9dff7780101ca71b5bdc76120a803fca5652e840e855fa6a0cc43545a109` |
| `Data/12000_F3/PC3_12000_F3_30h.csv` | `ea559a1a7303f9467e27e10f129c8739c92ea0a8d78259a123f80b1c2ddca12b` |
| `Data/12000_F3/PC3_12000_F3_48h.csv` | `fec62c3900abc03a06104296580c32e3d6b86d77dd499a964146c302bb928cc5` |
| `Data/12000_H3/PC3_12000_H3_12h.csv` | `d805dc8b019a48ab901192b721fec5265b4eb2abe6db64ccc3bfe94ad03f8dcc` |
| `Data/12000_H3/PC3_12000_H3_30h.csv` | `9d96172db162e69420e69bdc6df92cc155b66e7f6114b62569465e9431ce2f4a` |
| `Data/12000_H3/PC3_12000_H3_48h.csv` | `0477cd2756e82d3ef051cfc852af55bdd9c8f2cbf05ce3dbeab1ba1147948055` |
| `Data/8000_E2/PC3_8000_E2_12h.csv` | `4b261c8247ee7a0a0a616c707e85dd94c5576853839a47ffb091cb5afcc6d63e` |
| `Data/8000_E2/PC3_8000_E2_30h.csv` | `bbd6df05c737fe9496119a7bc23663a7ae3533f325b73c73de589627afa1ae8e` |
| `Data/8000_E2/PC3_8000_E2_48h.csv` | `f48aaa345b95200d53ca7b0717d56a5f9d43d8365a1d3b82879b36cc194ce6eb` |
| `Data/8000_F2/PC3_8000_F2_12h.csv` | `3d899aa3026fc457eefd289c3107447fa9f5520cbf20568ff779ea920cd3d756` |
| `Data/8000_F2/PC3_8000_F2_30h.csv` | `cc023d58262cf1831d817ea68c7851fa243775c876a9eb6eac4b48a999cb4f49` |
| `Data/8000_F2/PC3_8000_F2_48h.csv` | `1822cd341db37cd6f5062e49d3251831cf9ce0843b050402e46ceee07d913b1f` |
| `Data/8000_G2/PC3_8000_G2_12h.csv` | `7bf93be55970c615d97fc8f94c9e56de9295a1a9ad03201cba75e10d94ca8088` |
| `Data/8000_G2/PC3_8000_G2_30h.csv` | `7da8c86b77eea55047e3ffd0902d7d648a534322915bd68fdae5354d2125fb77` |
| `Data/8000_G2/PC3_8000_G2_48h.csv` | `e3999b4c9203f42ae54efad576a80ab441aa5104d81e80ae122624adb7d9a984` |
