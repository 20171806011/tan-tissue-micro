# 1,000,000-Cell Physics-Locked TAN Tissue Engine Benchmark Report

## 1. Executive Summary

- **Overall Acceptance Gate (`all_passed`)**: `True`
- **Frozen Checkpoint**: `results/checkpoints/step1_M3_best.pt` (`578` parameters, `2312` bytes FP32, `1.7639%` of 128 KB GPU SMEM)
- **CPU Configuration**: Native Windows NumPy + Numba `@njit(parallel=True)` (`NUMBA_THREADING_LAYER=tbb`, bounded `n_threads=4`)
- **1,000,000-Cell Array Footprint**: `146,966,796` bytes (`140.16 MiB` binary / `146.97 MB` decimal, strictly `< 150.0`)
- **Live 1M Process RSS**: `248.84 MB` (Bench M2) / `247.82 MB` (Bench M3), strictly `< 250.0 MB`
- **O(N) Scaling Exponents**: Coupled `alpha = 0.8721`, Micro-Kernel `alpha = 0.9361` (both inside `[0.80, 1.20]`)
- **1M Peak CPU Throughput**: `4.46 M cells/s` (`224.18 ms/step` fused micro-kernel); `1.325 M cells/s` (`754.98 ms/step` full coupled step)

---

## 2. Bench M1 — 10-Step Autoregressive Parity vs PyTorch `M3TANCell`

Evaluated over `10` coupled autoregressive `(z, H)` rollout steps on `N = 4,096` cells (`dt = 0.25`) in an isolated subprocess:

| Integrator | Max Abs Error (`< 1e-5`) | `z` | `H` | `V_max` | `r_prol` | `r_death` | `chi` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `exp_euler` | `2.980e-07` | `2.980e-07` | `0.000e+00` | `9.313e-10` | `8.941e-08` | `1.192e-07` | `1.118e-08` | `PASS` |
| `euler` | `1.788e-07` | `1.788e-07` | `0.000e+00` | `6.985e-10` | `8.941e-08` | `1.192e-07` | `1.118e-08` | `PASS` |

- **Coupled Physics Residual (`coupled_R_cons`)**: `0.0`

---

## 3. Bench M2 — Live $O(N)$ Scaling Sweep ($N = 10,000 \to 1,000,000$)

| $N$ | $G$ | Micro (ms) | Micro (M cells/s) | Coupled (ms) | Coupled (M cells/s) | Array (MiB / MB) | RSS (MB) | `tracemalloc` Delta (KB) | $R_{\text{cons}}$ | NaNs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 32 | 3.109 | 3.22 | 14.78 | 0.677 | 1.50 / 1.57 | 111.74 | 0.61 | 0.0 | 0 |
| 50,000 | 39 | 12.777 | 3.91 | 37.44 | 1.336 | 7.41 / 7.77 | 117.98 | 0.58 | 0.0 | 0 |
| 100,000 | 56 | 27.830 | 3.59 | 60.17 | 1.662 | 14.82 / 15.54 | 126.75 | 0.55 | 0.0 | 0 |
| 250,000 | 88 | 62.470 | 4.00 | 137.02 | 1.825 | 36.54 / 38.32 | 149.15 | 0.52 | 0.0 | 0 |
| 500,000 | 124 | 120.273 | 4.16 | 402.72 | 1.242 | 71.08 / 74.53 | 182.27 | 0.47 | 0.0 | 0 |
| 1,000,000 | 176 | 224.180 | 4.46 | 754.98 | 1.325 | 140.16 / 146.97 | 248.84 | 0.61 | 0.0 | 0 |

---

## 4. Bench M3 — Live 1,000,000-Cell × 20-Step Tissue Simulation

- **Domain & Numerics**: `N = 1,000,000`, `n_steps = 20`, `L = 31.6228`, `G = 176`, `radius = 18.0`, `dt = 0.25`
- **Execution Time**: `16.25 s` total (`812.48 ms/step`), `RSS = 247.82 MB`
- **Conservation & Positivity**: `R_cons = 0.0`, `neg_conc_count = 0`, `nan_count = 0`

| Region | Mean Oxygen $c$ | Viable Biomass $w$ | Proliferation $r_{\text{prol}}$ | Death $r_{\text{death}}$ |
|---|---:|---:|---:|---:|
| Boundary (`Dirichlet bath`) | `1.0000` | — | — | — |
| Proliferating Rim (`17.0 <= r <= 18.5`) | `0.1066` | `0.1117` | `0.1180` | `0.5807` |
| Hypoxic Core (`r < 4.5`) | `0.0137` | `0.0743` | `0.0886` | `0.6244` |

All physical stratification invariants hold (`c_boundary > c_core >= 0`, `w_rim > w_core`, `r_prol_rim > r_prol_core`, `r_death_core > r_death_rim`).

---

## 5. Bench M4 — Byte-for-Byte Footprint Comparison & GPU Roofline

### 5.1 Model Footprint Comparison ($N = 1,000,000$)

| Model | Parameters | Weight Bytes (FP32) | 128 KB SMEM Residency | Fits in SMEM | FLOPs / Cell | 1M-Cell Total RAM |
|---|---:|---:|---:|:---:|---:|---:|
| **TAN (`M3TANCell`)** | 578 | 2,312 B (2.26 KB) | 1.7639% | Yes | 1,688 | 140.16 MiB (146.97 MB) |
| **M1 (`M1OverparamMLP`)** | 68,360 | 273,440 B (267.03 KB) | 208.6% | No | 137,728 | 2.04 GiB |
| **100M Foundation Model** | 100,000,000 | 400,000,000 B (381.47 MiB) | 305,175.8% | No | 200,000,000 | 4.19 GiB |

### 5.2 GPU Roofline Projections ($N = 1,000,000$)

| Mode | Hardware | Step Time (ms) | Throughput (M cells/s) | Speedup vs CPU | Bottleneck |
|---|---|---:|---:|---:|---|
| Micro-Kernel (1,688 FLOP/cell) | NVIDIA RTX 4090 | 0.2218 | 4,508.9 | 1,010.8x | `memory_bandwidth` |
| Micro-Kernel (1,688 FLOP/cell) | NVIDIA A100-80GB SXM | 0.1120 | 8,928.5 | 2,001.6x | `memory_bandwidth` |
| Micro-Kernel (1,688 FLOP/cell) | NVIDIA H100-SXM5 | 0.0669 | 14,955.2 | 3,352.7x | `memory_bandwidth` |
| Coupled Step (G=176) | NVIDIA RTX 4090 | 0.4973 | 2,011.0 | 1,518.3x | `memory_bandwidth` |
| Coupled Step (G=176) | NVIDIA A100-80GB SXM | 0.2511 | 3,982.3 | 3,006.6x | `memory_bandwidth` |
| Coupled Step (G=176) | NVIDIA H100-SXM5 | 0.1499 | 6,670.3 | 5,036.0x | `memory_bandwidth` |

### 5.3 GPU Kernel Template Validation (Read-Only)

- **CUDA (`research_million_cell_scale/m3_tan_cell_fused.cu`)**: `passed = True` (cooperative `idx += blockDim.x` SMEM load, `2,312 B` = `1.7639%` of 128 KB SMEM)
- **Triton (`research_million_cell_scale/m3_tan_cell_triton.py`)**: `passed = True` (`ast.parse` + `compile`, `tl.arange(0, 1024)` power-of-2 mask, portable math primitives)

---

## 6. Reproducibility Commands

```powershell
python research_million_cell_scale/run_million_scale_bench.py
python -m pytest research_million_cell_scale/test_million_scale.py -v
```
