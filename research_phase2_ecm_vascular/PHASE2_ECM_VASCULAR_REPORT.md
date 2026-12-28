# Phase 2 / Phase 3a Report: 3D Nematic ECM $Q_{ij}$ & High-Péclet Vascular Perfusion

*(Generated programmatically from `research_phase2_ecm_vascular/results_phase2.json` — Single Source of Truth.)*

## 1. Run Metadata & RG Envelope Summary

- **Timestamp (UTC)**: `2026-12-26T15:03:43.992415+00:00`
- **Seeds (`n=6`)**: `[0, 1, 2, 3, 4, 5]`
- **Runtime**: Python `3.12.7`, PyTorch `2.12.1+cpu`, Numba `0.60.0`, SciPy `1.13.1`
- **Wall-Clock Time (s)**: V1=`19.16s`, V2=`0.35s`, V3=`20.81s`, Total=`46.83s`
- **Model**: `ECMVascularTANCell` | Total Parameters = **692** (`2768` B = **2.7031 KB** FP32 < 3.0 KB) | `O(1)`-in-`W` = `True` | Latent Integrator = `exp_euler`

## 2. Hard Acceptance Gates

| Gate | Status |
| :--- | :--- |
| Exp V1 — 3D Antiparallel ECM Contact Guidance | **PASS** |
| Exp V2 — High-Péclet & Lobule Perfusion (`CFL=81,000`) | **PASS** |
| Exp V3 — Coupled 3D Vascular Spheroid & CPU Scaling | **PASS** |
| **Overall Suite (`all_passed`)** | **PASS** |

## 3. Exp V1 — 3D Antiparallel Collagen Bundle Contact Guidance

### 3.1 Pure Antiparallel Algebraic Proof (`±e_x` Bundles)
- Naive Vector Averaging `max ||v_naive||`: `7.716e-17` (< `1e-12`, complete signal cancellation)
- Nematic $Q_{ij}$ Mean Scalar Order `S_ECM`: `1.0000000000` (> `0.999999`)
- Nematic Principal Director Alignment `|<e_max, e_x>|`: `1.0000000000`
- Max `|Tr(Q)|`: `0.000e+00`

### 3.2 3D Spheroid Invasion (`n=6` Seeds)

| Condition | Aspect Ratio `x / yz` (Mean ± SD) | `S_ECM` Mean | Naive Vec Norm | Max `R_cons` |
| :--- | :---: | :---: | :---: | :---: |
| `isotropic_ecm` | 0.9712 ± 0.0272 | 0.1975 | 0.4259 | 0.0 |
| `naive_vector_antiparallel` | 1.1862 ± 0.0389 | 0.1890 | 0.3870 | 0.0 |
| `nematic_q_antiparallel` | **3.5187 ± 0.1173** | **0.9816** | 0.3870 | 0.0 |

- **Nematic Q vs Naive Vector**: Welch `p = 5.481e-09`, MWU `p = 0.00216`, Cohen's `d = 26.696`
- **Nematic Q vs Isotropic**: Welch `p = 1.178e-08`, MWU `p = 0.00216`, Cohen's `d = 29.924`

## 4. Exp V2 — High-Péclet Hepatic Lobule Perfusion (`CFL_adv = 81,000`)

### 4.1 Lean 4 Explicit CFL Breakdown Witness
- Parameters: `U = 300.0 um/s`, `dt_sub = 5400.0 s`, `dx = 20.0 um` -> **`CFL_adv = 81,000.0`**
- Single Explicit Upwind Step: **`c_next = -80,999.0 < 0`** (exact Lean 4 theorem match)

### 4.2 Solver Benchmark Sweep Summary (`CFL_adv = 81,000` across `Pe in [1, 10000]`)

| Method | Max Rel Residual at CFL=81,000 | All Box Invariant |
| :--- | :---: | :---: |
| `rb_gs` | `8.467e-01` | `True` |
| `bicgstab_jacobi` | `1.005e-02` | `True` |
| `bicgstab_ilu` | `7.912e-13` | `True` |
| `splu` | `3.404e-15` | `True` |

### 4.3 Hepatic Lobule Zonation (`CFL_adv = 81,000`, `Pe = 75.0`, `Da = 1.2`, `n=6`)

| Solver | Zone 1 (Periportal) | Zone 2 (Mid-Lobular) | Zone 3 (Pericentral) | Box Invariant |
| :--- | :---: | :---: | :---: | :---: |
| `implicit_upwind` | **0.8200 ± 0.0006** | **0.5551 ± 0.0011** | **0.3729 ± 0.0010** | `True` (`[0, 1]`) |
| `rb_gs` (12 sweeps) | 0.5106 ± 0.0002 | 0.0023 ± 0.0000 | 0.0000 ± 0.0000 | `True` |

- **Implicit Zone 1 vs Zone 3**: Welch `p = 4.654e-22`, MWU `p = 0.00216`, Cohen's `d = 529.457`
- **Zone 2 Implicit vs RB-GS**: Welch `p = 5.706e-15`, Cohen's `d = 734.209`
- **Explicit Upwind Finite Breakdown Log**: `went_negative=True` at step `1`, `exploded_nonfinite=True` at step `27`, `last_finite_c_min=-5.425e+147`

## 5. Exp V3 — Coupled 3D Perfused Vascularized Tumor Spheroid & CPU Scaling

### 5.1 Avascular vs Vascular Perfused 3D Spheroid (`n=6` Seeds)

| Condition | Viable Fraction (Mean ± SD) | Core $O_2$ Mean (Mean ± SD) | Max `R_cons` |
| :--- | :---: | :---: | :---: |
| `avascular_diffusion_only` | 0.5328 ± 0.0010 | 0.2477 ± 0.0101 | 0.0 |
| `vascular_perfused` | **0.6738 ± 0.0003** | **0.9035 ± 0.0010** | 0.0 |

- **Viable Fraction Separation**: Welch `p = 3.749e-14`, MWU `p = 0.00216`, Cohen's `d = 189.936`
- **Core $O_2$ Separation**: Welch `p = 1.349e-10`, Cohen's `d = 91.107`

### 5.2 $O(N)$ 3D Cell-List + Implicit Upwind ADR + Patankar ECM CPU Scaling

| `N` Cells | Grid `G` | `ms / step` | `cells / sec` | `nan_count` | `R_cons_max` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 15 | 13.695 | 73,017.5 | 0 | 0.0 |
| 2,000 | 19 | 23.009 | 86,922.7 | 0 | 0.0 |
| 4,000 | 24 | 45.420 | 88,066.3 | 0 | 0.0 |
| 8,000 | 30 | 100.826 | 79,344.4 | 0 | 0.0 |

- **Fitted Scaling Exponent**: $\alpha = 0.9621$ (near-linear $O(N)$ inside `[0.70, 1.30]`)

## 6. Conservation & Purity Audit

- `V1 max_R_cons`: `0.0`
- `V2 max_R_cons`: `0.0`
- `V3 max_R_cons`: `0.0`, `nan_count`: `0`
- Artifacts: `results_phase2.json`, `fig_phase2_ecm_vascular.png`, `PHASE2_ECM_VASCULAR_REPORT.md`
