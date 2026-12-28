# Phase 3b Report: Multi-Scale Cardiac Electro-Mechanics (4V BOCF + `CardiacTANCell` + 16-Brick Tiling)

*(Generated programmatically from `research_phase3_cardiac_bocf/results_cardiac.json` — Single Source of Truth.)*

## 1. Run Metadata & Model Summary

- **Timestamp (UTC)**: `2026-12-26T17:20:05.819862+00:00`
- **Seeds (`n=6`)**: `[0, 1, 2, 3, 4, 5]`
- **Runtime**: Python `3.12.7`, PyTorch `2.12.1+cpu`, Numba `0.60.0`, SciPy `1.13.1`
- **Wall-Clock Time (s)**: `319.86s`
- **Model**: `CardiacTANCell` | Total Parameters = **709** (`2836` B = **2.7695 KB** FP32 < 3.0 KB) | `O(1)`-in-`W` = `True` | Latent Integrator = `exp_euler` | `B_z` = `1.753212`

## 2. Hard Acceptance Gates

| Gate | Status |
| :--- | :--- |
| Exp C1 — Anisotropic Myofibril Conduction & AP Validation | **PASS** |
| Exp C2 — hERG Blockade, EAD Induction & S1-S2 Spiral Reentry | **PASS** |
| Exp C3 — 16-Brick Cache Tiling & 1M GPU L2-Brick Accounting | **PASS** |
| **Overall Suite (`all_passed`)** | **PASS** |

## 3. Exp C1 — Anisotropic Conduction & Action Potential Validation (`n=6` Seeds)

- **APD90 (Mean ± SD)**: `255.45 ± 2.02 ms` (range `[251.90, 257.64] ms`, gate `[220, 340] ms`)
- **Conduction Velocity (`80x80`, `dx=0.015 cm`)**: `CV_parallel = 90.81 ± 0.28 cm/s`, `CV_perp = 42.39 ± 0.37 cm/s`
- **Anisotropy Ratio `CV_parallel / CV_perp`**: `2.1424 ± 0.0232` (range `[2.1132, 2.1685]`, gate `[1.75, 2.25]`)
- **Gating & CSR Invariants**: `v in [0.0000, 1.0000]`, `w in [0.1169, 1.0000]`, `s in [0.0000, 0.5059]`, `u in [0.0000, 1.6732]`, `lap_rowsum_max = 8.882e-15`, `lap_sym_err_max = 0.000e+00`, `lap_offdiag_min = 0.000e+00`, `nan_count = 0`, `R_cons_max = 0.000e+00`

## 4. Exp C2 — Drug-Induced hERG Blockade, EADs & S1-S2 Spiral-Wave Reentry (`n=6` Paired Seeds)

| Arm | `g_Kr` Factor | `g_CaL` Factor | `D_fib` Factor | `APD90` (ms) | EAD Rate | EAD Amp | Reentry Active Frac | Sustained Reentry Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `healthy_control` | 1.001 ± 0.008 | 0.997 ± 0.009 | 0.961 ± 0.004 | 255.11 ± 1.25 | 0.00 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.00 |
| `proarrhythmic_herg_block` | 0.308 ± 0.006 | 1.533 ± 0.008 | 0.219 ± 0.019 | **469.43 ± 0.63** | **1.00** | **0.0869 ± 0.0077** | **0.5192 ± 0.0985** | **1.00** |

- **APD90 Prolongation**: `delta_APD90 = +214.32 ms` (> `+60.0 ms`), Welch `t = 375.330`, Welch `p = 4.029e-17`, MWU `p = 0.00216`, Cohen's `d = 216.697`
- **EAD Amplitude Separation**: `diff = +0.0869`, Welch `p = 1.167e-06`, MWU `p = 0.00278`, Cohen's `d = 15.938`
- **Reentry Active Fraction Separation**: `diff = +0.5192`, Welch `p = 4.968e-05`, MWU `p = 0.00278`, Cohen's `d = 7.453`
- **Arrhythmia Risk Classification AUROC**: **`1.0000`** (gate `>= 0.90`)
- **Coupled Invariants**: `R_cons_max = 0.0`, `nan_count = 0`, `z_inf_max = 0.736624 <= B_z = 1.753212`

## 5. Exp C3 — 16-Brick Cache-Tiling Benchmark & Analytical 1M GPU L2-Brick Accounting

### 5.1 CPU Benchmark (`n_steps = 100`, `k_halo = 4`)

| Grid `G` | Cells `N` | Untiled (ms) | 16-Brick Tiled (ms) | CPU Speedup | Untiled (Mcell-steps/s) | Tiled (Mcell-steps/s) | `max_abs_err` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 64x64 | 4,096 | 61.38 | 42.89 | 1.43x | 6.67 | 9.55 | `0.000e+00` |
| 128x128 | 16,384 | 140.14 | 101.66 | 1.38x | 11.69 | 16.12 | `0.000e+00` |
| 256x256 | 65,536 | 632.10 | 550.14 | 1.15x | 10.37 | 11.91 | `0.000e+00` |

- **Max Numerical Parity Error Across Grids**: `0.000e+00` (< `1e-5`)

### 5.2 Analytical $N = 1{,}000{,}000$ GPU L2-Brick Accounting (Track 5 Mode 6)

- **Working Set**: `208 B/cell` (`192 B` CSR + `16 B` 4V state) -> `208.0 MB` total vs **`16` L2 Bricks (`13.0 MB/brick` < `40 MB` A100 L2 & < `72 MB` RTX 4090 L2)**
- **Cardiac Burst DRAM Traffic (`2,000 ms`, `40,000` substeps)**: Untiled `8,320.0 GB/step` -> 16-Brick Tiled `4.16 GB/step` (**`2,000x` reduction**)
- **Analytical GPU Roofline Speedup**: RTX 4090 `8241.7 ms` -> `53.39 ms` (**`154.38x`**); A100-80GB `4162.1 ms` -> `226.14 ms` (**`18.40x`**)

## 6. Conservation & Purity Audit

- `Exp C1 R_cons_max`: `0.000e+00`, `nan_count`: `0`
- `Exp C2 R_cons_max`: `0.000e+00`, `nan_count`: `0`
- `Exp C3 max_abs_err_across_grids`: `0.000e+00`
- Artifacts: `results_cardiac.json`, `fig_cardiac_bocf.png`, `CARDIAC_BOCF_REPORT.md`
