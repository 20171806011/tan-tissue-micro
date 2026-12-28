# TAN-Cell Multicellular Tissue Micro-Model Verification Report

- **Mode:** `full`
- **Platform:** Windows 11 (AMD64), Python 3.12.7, PyTorch `2.12.1+cpu`, Numba `0.60.0`, `TRITON_AVAILABLE=False`
- **Total Pipeline Wall-Clock:** `1326.4s` (Step 1: `1187.6s`, Step 2: `37.5s`, Step 3: `90.5s`, Step 4: `10.9s`)

## Acceptance Criteria Checklist

- [x] **AC1 (Step 1 — Inverse Problem & Ablation):** `M3` (`TAN-Cell`) has `578 < 1,000` parameters, trains solely on macroscopic radial profiles & growth curves, and outperforms `M0`, `M1`, `M2` on held-out OOD (`winner=M3`).
- [x] **AC2 (Step 2 — Generalization, Healing & Robustness):** Zero-shot scale-up (`N=3000->15038`, `reached_target=True`, `three_layer=True`), 1/3 surgical wedge-cut regeneration (`fill=1.000`, `restored=True`), OOD double-pulse drug dosing (`winner=M3`), and adversarial reward-hacking stress test (`M1` violation rate `1.00` vs `M3` `0.00`).
- [x] **AC3 (Step 3 — Real Wet-Lab Data Anchoring):** Anchored on Browning et al. (*eLife* 2021, DOI `10.7554/eLife.73020`, SHA-256 verified) with zero-shot cross-density and cross-cell-line evaluation.
- [x] **AC4 (Step 4 — Scaling & $N=10^6$ Accounting):** CPU $O(N)$ scaling (`alpha=1.005`), GPU-ready `torch_tile_tan_step` & Numba equivalence (`max_abs < 1e-5`), and exact 2D & 3D $N=10^6$ accounting.

---

## Step 1: Controlled Non-Markovian Ground-Truth Inverse Problem & 4-Way Ablation

| Model | Params | Train nRMSE (mean ± std) | Held-Out OOD nRMSE (mean ± std) | Neg $V_{\max}$ Frac | Max $\|z\|_\infty$ |
|---|---:|---:|---:|---:|---:|
| `M0` | 588 | 0.3418 ± 0.0462 | 0.3436 ± 0.0492 | 0.0000 | 0.0000 |
| `M1` | 68,360 | 1.1816 ± 0.3601 | 1.4452 ± 0.3310 | 0.0005 | 3.1832 |
| `M2` | 578 | 0.4524 ± 0.0709 | 0.4581 ± 0.1388 | 0.0000 | 1.1361 |
| `M3` | 578 | 0.3458 ± 0.0507 | 0.3271 ± 0.0534 | 0.0000 | 1.1760 |

- Artifacts: `step1_ablation.json`, `step1_ablation.csv`, `fig_step1_ablation.png`

## Step 2: Zero-Shot Scale-Up, 1/3 Wedge-Cut Healing, OOD Drug & Reward-Hacking

- **2.1 Zero-Shot Scale-Up:** $N=3,000 \to 15,038$ on $L=3.0$, $G=192$; viable rim ratio vs $1\times$ scale = `1.796`, 3-layer mean radii `(prol, quiesc, necr)` = `(2.283, 2.078, 1.152)`.
- **2.2 Surgical 1/3 Wedge-Cut Regeneration:** Excised 835 cells in $[-\pi/3, +\pi/3]$; angular gap fill = `1.000`; wound-edge proliferation burst ratio = `1.27x`.
- **2.3 OOD Double-Pulse Drug ($p_{\text{ext}}=1.1$ + Hypoxia):** `M3` nRMSE = `0.4424` vs `M2` `0.4982`, `M0` `0.4677`, `M1` `0.7925` (winner: `M3`).
- **2.4 Adversarial Optimizer Reward-Hacking (30-step rollout):**
  - `M1` (unconstrained 68,360 params): conservation violation rate = `1.00`, neg-$V_{\max}$ mean = `1.000`, $\max(c)/c_{\text{ext}}$ = `6.599`, $\max\|z_i\|_\infty$ = `10000.00`.
  - `M3` (`TAN-Cell` 578 params): conservation violation rate = `0.00`, neg-$V_{\max}$ mean = `0.000`, $\max(c)/c_{\text{ext}}$ = `1.000`, $\max\|z_i\|_\infty$ = `1.68`.
- Artifacts: `step2_generalization.json`, `fig_step2_healing_and_hack.png`

## Step 3: Real Wet-Lab Biological Anchoring — Browning et al. (*eLife* 2021)

- **Model:** `M3TANCell` (`578` params), `l0_um=550.0`, `r_eq=0.038`, `N_slots=2000`, `T_push=6`.
- **WM793b 1-Scalar Calibration:** Frozen `M3` weights, `c_ext_calibrated = 0.70`.

| Split | $R$ RMSE ($\mu$m) | $R$ Pearson $r$ | $\phi$ MAE | $\phi$ Pearson $r$ | $\eta$ MAE | $\eta$ Pearson $r$ |
|---|---:|---:|---:|---:|---:|---:|
| WM983b Train `{2500, 5000}` | 19.25 | 0.979 | 0.155 | 0.561 | 0.066 | 0.956 |
| WM983b Zero-Shot Confocal `10000` | 25.84 | 0.862 | 0.298 | 0.145 | 0.218 | 0.889 |
| WM983b Zero-Shot All (`10000` Conf+Inc, `1250` Inc) | 16.83 | 0.982 | 0.298 | 0.145 | 0.218 | 0.889 |
| WM793b Zero-Shot (`{2500, 5000, 10000}`, `c_ext=1.0`) | 37.41 | 0.885 | 0.223 | 0.401 | 0.137 | 0.753 |
| WM793b 1-Scalar Calibrated (`c_ext=0.70`) | 31.70 | 0.884 | 0.260 | 0.215 | 0.139 | 0.704 |

- Artifacts: `step3_wetlab.json`, `step3_wetlab.csv`, `fig_step3_browning.png`

## Step 4: $O(N)$ CPU Scaling, GPU-Ready Kernel Equivalence & $N=10^6$ Accounting

- **CPU Scaling Exponent (1-thread fixed sweep):** $\alpha = 1.0051$ ($T(N) \propto N^\alpha$, pass in `[0.85, 1.15]`: `True`).
- **Multi-Core Parallel Rollout (`N=100,000`, `12` Numba threads):** `109.67 ms/step` (`911,797 cell-steps/s`, `2.78x` vs 1-thread).

| $N$ | Grid $G \times G$ | Steps | ms / step (1T) | Cell-steps / s (1T) | Peak RSS (MB) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 64x64 | 20 | 2.98 | 336,011 | 607.4 |
| 10,000 | 202x202 | 20 | 33.24 | 300,876 | 615.6 |
| 100,000 | 640x640 | 20 | 304.75 | 328,137 | 715.8 |

- **Equivalence Check (`< 1e-5`):** `torch_tile_tan_step` vs `M3TANCell` max abs diff = `5.96e-08`; Numba `hard_tan_step` vs `M3TANCell` max abs diff = `1.01e-07`; 1-step full simulator `c_grid` diff = `3.76e-07`.
- **Exact $N = 10^6$ Analytical Accounting:**
  - **2D (`G=2024^2`):** `6.72 GFLOPs/step`, `338.4 MB` (`156 B/cell`), `4.49 GB DRAM/step`, AI = `1.50 FLOP/B` -> RTX 4090 `4.44 ms/step` (`225.1 steps/s`), A100-80GB `2.24 ms/step`.
  - **3D (`G=128^3`, 27-bin stencil):** `7.45 GFLOPs/step`, `628.0 MB`, `3.18 GB DRAM/step`, AI = `2.34 FLOP/B` -> RTX 4090 `3.15 ms/step`, A100-80GB `1.59 ms/step`.
- Artifacts: `step4_scaling.json`, `fig_step4_scaling.png`
