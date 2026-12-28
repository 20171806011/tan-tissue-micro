# Heterogeneous 4-Cell-Type Tumor-Immune Microenvironment (`immune_tme_demo`) Report

## 1. Executive Summary

This report documents the verification, biophysical outcomes, conservation audit, and CPU scaling of the **Heterogeneous 4-Cell-Type Tumor-Immune Microenvironment (iTME)** prototype (`immune_tme_demo/`). Using **one single shared 802-parameter `FiLMTANCell` model** (`3,208` bytes FP32, occupying **`2.4475%`** of 128 KB GPU Shared Memory) evaluated across all 4 cell lineages (`0=Tumor`, `1=CD8+ T-cell`, `2=Macrophage`, `3=CAF/Stroma`) with **zero `cell_type` conditional branching** (`zero_warp_divergence_branchless_film`), the simulator reproduces three canonical immunological regimes across $n = 6$ seeds each (`seeds = [0, 1, 2, 3, 4, 5]`):

- **Regime A (`hot_inflamed`)**: Strong CXCL9/10 chemokine homing and low CAF barrier allow complete CD8+ T-cell core infiltration (`1.0000 ± 0.0000`), suppressing final tumor survival to **`0.3413 ± 0.0301`**.
- **Regime B (`cold_excluded`)**: A dense peritumoral CAF/stromal ring traps CD8+ T-cells at the invasive margin (`core_tcell_infiltration = 0.0012 ± 0.0029`, `margin_tcell_fraction = 0.9988 ± 0.0029`) despite **identical intrinsic 802-parameter T-cell killing weights**, driving emergent immune escape to **`1.7764 ± 0.0134`** tumor survival (Welch $p = 2.411 \times 10^{-12}$, MWU $p = 0.00216$, Cohen's $d = 61.56$ vs. Hot Inflamed).
- **Regime C (`intervention`)**: Starting from **exact cell-by-cell identical initial conditions** to Regime B, stroma-modulating barrier reduction and chemokine/effector rescue at `step = 4` ($t = 1.0$) flips the cold excluded tumor into complete infiltration (`1.0000 ± 0.0000`), collapsing final tumor survival to **`0.0506 ± 0.0075`** (Welch $p = 5.779 \times 10^{-17}$, MWU $p = 0.00216$, Cohen's $d = 159.37$ vs. Cold Excluded).

All simulations maintain **exact zero conservation residual** ($\mathcal{R}_{\text{cons}} \equiv 0.0$), strict field positivity and bounds ($0 < c \le c_{\text{ext}} = 1.0$, $q \ge 0.0$), bounded latent states ($\max |z| \le 0.8954$), and **`0` NaN/Inf events** up to $N = 10{,}000$ heterogeneous cells (`288,111 cells/s` at $N=10{,}000$, `405,075 cells/s` at $N=5{,}000$).

---

## 2. Shared SRAM-Resident Branchless FiLM Architecture (`802` Parameters)

| Component | Shape / Submodules | Trainable Params | FP32 Bytes | % of 128 KB SMEM |
| :--- | :--- | ---: | ---: | ---: |
| **Shared `M3TANCell` Backbone** | `eps_raw` (4), 2-head attention (50), `W_s` (16), `state_mlp` + ODE rates (348), `readout_mlp` (160) | **578** | 2,312 B | 1.7639% |
| **Branchless FiLM LUT (`K=4, D=28`)** | `film_gamma` `(4, 28)` = 112 + `film_beta` `(4, 28)` = 112 (`56` params/type) | **224** | 896 B | 0.6836% |
| **Non-Trainable Buffers** | `kill_type_mask = [0.0, 1.0, 0.15, 0.0]` (`persistent=True`) | 0 | — | — |
| **Total Trainable Footprint** | `FiLMTANCell(init_preset="tme_biophysical", seed=42)` | **802** | **3,208 B** | **2.4475%** |

### Branchless Invariant (`zero_warp_divergence_branchless_film`)
Inside both `FiLMTANCell.forward_step` (PyTorch) and `_film_tan_step_seq` / `_film_tan_step_par` (Numba `@njit`), cell-type conditioning uses pure indexed gather with **zero `if/else` control flow on `cell_type`**:

```python
tau = torch.clamp(cell_type.to(torch.long), 0, self.num_cell_types - 1)
g_film = self.film_gamma[tau]  # [N, 28]
b_film = self.film_beta[tau]   # [N, 28]
```

This guarantees uniform SIMT execution across mixed heterogeneous cell batches (Tumor, CD8+ T-cell, Macrophage, CAF/Stroma) without warp divergence.

---

## 3. Mathematical & Biophysical Formulation

### 3.1 Single-Cell Sensory Encoding, FiLM Modulation & Exponential Euler Latent ODE
Each cell $i$ receives sensory vector $\mathbf{u}_i = [c_i,\, q_i,\, \rho_{\text{loc}, i},\, \|\mathbf{g}_{\text{drive}, i}\|_2] \in \mathbb{R}^4$ over sliding history window $\mathbf{H}_i \in \mathbb{R}^{W \times 4}$ ($W=5$). After the shared rectified surprise gate $\mathbf{S}_i = \operatorname{ReLU}(\mathbf{u}_i - \bar{\mathbf{H}}_{\text{next}, i} - \boldsymbol{\varepsilon})$ and 2-head temporal attention context $\mathbf{C}_i$, the FiLM-conditioned latent drift and **exact Exponential Euler** update are:

$$\mathbf{h}_{\text{state}, i} = \tanh\!\big(\boldsymbol{\gamma}_{\tau_i, :16} \odot (W_{s0}\mathbf{e}_i + \mathbf{b}_{s0}) + \boldsymbol{\beta}_{\tau_i, :16}\big), \qquad \boldsymbol{\phi}_{e,i} = \tanh(W_{s1}\mathbf{h}_{\text{state}, i} + \mathbf{b}_{s1})$$

$$\mathbf{z}_{\text{next}, i} = e^{-\boldsymbol{\lambda}\Delta t} \odot \mathbf{z}_i + \boldsymbol{\phi}_{\text{scale}}(\boldsymbol{\lambda}, \Delta t) \odot (\boldsymbol{\alpha}_z \odot \boldsymbol{\phi}_{e,i}), \quad \boldsymbol{\lambda} = 0.10 + \operatorname{softplus}(\boldsymbol{\lambda}_{\text{raw}})$$

where $\phi_{\text{scale}}(\lambda, \Delta t) = -\operatorname{expm1}(-\lambda\Delta t)/\lambda$ for $\lambda\Delta t > 10^{-6}$ (with Taylor fallback otherwise), ensuring unconditional contraction toward the dissipative ball $B_z = \max_j (\alpha_{z,j}/\lambda_j)$.

### 3.2 Physics-Locked Phenotypic Readouts
With $\mathbf{h}_{\text{ro}, i} = \tanh(\boldsymbol{\gamma}_{\tau_i, 16:} \odot (W_{r0}[\mathbf{z}_{\text{next},i}, \mathbf{u}_i] + \mathbf{b}_{r0}) + \boldsymbol{\beta}_{\tau_i, 16:})$ and logits $\boldsymbol{\ell}_i = W_{r1}\mathbf{h}_{\text{ro},i} + \mathbf{b}_{r1}$:

- $V_{\max, i} = 0.0040\,\sigma(\ell_{i,0}) \in [0, 0.0040]$ (O$_2$ uptake)
- $r_{\text{prol}, i} = 0.60\,\sigma(\ell_{i,1}) \in [0, 0.60]$ (proliferation)
- $r_{\text{death}, i} = 0.80\,\sigma(\ell_{i,2}) \in [0, 0.80]$ (stress/apoptosis)
- $\chi_i = 0.15\,\tanh(\ell_{i,3}) \in [-0.15, +0.15]$ (directed chemotaxis)
- $r_{\text{kill}, i} = (1.20 \cdot \texttt{kill\_type\_mask}[\tau_i])\,\sigma(\ell_{i,1} - \ell_{i,2}) \in [0, 1.20]$ (`kill_type_mask = [0.0, 1.0, 0.15, 0.0]`)

### 3.3 2-Field Patankar-IMEX RB-GS PDE & $O(N)$ Cell-List Mechanics / Juxtacrine Killing
1. **Oxygen $c(\mathbf{x}, t)$**: Coupled via Cloud-in-Cell (CIC) Michaelis-Menten sink $\kappa_c$ and bath coupling $\gamma_{\text{bath}}$, solved by 12-sweep Red-Black Gauss-Seidel Patankar-IMEX substeps ($M_{\text{pde}}=4$), unconditionally preserving $0 \le c \le c_{\text{ext}} = 1.0$.
2. **Chemokine `CXCL9/10` $q(\mathbf{x}, t)$**: Secreted by tumor cells (hypoxia-amplified by $1 + \beta_{\text{hyp}} K_{\text{hyp}}/(K_{\text{hyp}} + c_i)$) and M1 macrophages with decoupled bath washout ($\gamma_{q,\text{scale}} = 0.0$), establishing a long-range chemotactic gradient ($\ell_q = \sqrt{D_q/\lambda_q} \approx 0.612$) while guaranteeing $q \ge 0.0$ unconditionally.
3. **$O(N)$ Cell-List Barrier & Contact Killing**: Inside a single $3 \times 3$ CSR Cell-List neighbor pass (`r_cut = 0.055`, zero `cell_type` branching), local CAF density $\rho_{\text{caf}, i}$ enforces both amplified CAF–infiltrator repulsion (`caf_rep_extra`), chemotactic damping $\text{mob\_damp}_i = (1 + \text{caf\_barrier\_strength}\cdot \rho_{\text{caf},i} \cdot \mathbb{I}_{\text{inf}}(\tau_i))^{-1}$, and barrier-attenuated juxtacrine tumor killing:
   $$j_{\text{kill}, i} = \frac{\mathbb{I}_{\text{tumor}}(\tau_i)}{1 + 0.5\,\text{caf\_barrier\_strength}\cdot \rho_{\text{caf}, i}} \sum_{j \ne i,\, r_{ij} < r_{\text{cut}}} \text{killing\_boost} \cdot w_j r_{\text{kill}, j}\left(1 - \frac{r_{ij}}{r_{\text{cut}}}\right).$$

---

## 4. Quantitative Regime Outcomes ($n = 6$ Seeds per Regime)

All metrics below are measured directly from `immune_tme_demo/results_tme.json` at final step `step_idx = 40` ($t = 10.0$, $\Delta t = 0.25$):

| Metric (Mean ± SD, $n=6$) | Regime A (`hot_inflamed`) | Regime B (`cold_excluded`) | Regime C (`intervention`) |
| :--- | :---: | :---: | :---: |
| **Tumor Survival** $M_{\text{tumor}}(T)/M_{\text{tumor}}(0)$ | **`0.3413 ± 0.0301`** | **`1.7764 ± 0.0134`** | **`0.0506 ± 0.0075`** |
| **Final Tumor Biomass** | `57.6719 ± 5.0944` | `300.2140 ± 2.2569` | `8.5529 ± 1.2669` |
| **Live Tumor Count** | `180.5 ± 7.5` | `540.5 ± 1.0` | `66.8 ± 8.6` |
| **Core CD8+ T-cell Infiltration** ($r \le 0.25$) | **`1.0000 ± 0.0000`** | **`0.0012 ± 0.0029`** | **`1.0000 ± 0.0000`** |
| **Margin T-cell Fraction** ($r > 0.25$) | `0.0000 ± 0.0000` | `0.9988 ± 0.0029` | `0.0000 ± 0.0000` |
| **Mean CD8+ T-cell Radius** | `0.0594 ± 0.0019` | `0.3453 ± 0.0023` | `0.0587 ± 0.0030` |
| **Mean Oxygen $c$ / Max Chemokine $q$** | `0.9567` / `3.7956` | `0.9033` / `5.4812` | `0.9522` / `3.7138` |

### Statistical Separation Gates (`n_seeds = 6`)

| Comparison | Mean Diff | Two-Sided Welch $t$-test $p$ | Two-Sided Mann-Whitney $U$ $p$ | Cohen's $d$ | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tumor Survival: Cold vs. Hot** | `+1.4352` | **`2.411e-12`** | **`0.00216`** | `61.56` | PASS (`diff > 0.25`, `p < 0.01`) |
| **Tumor Survival: Cold vs. Intervention** | `+1.7258` | **`5.779e-17`** | **`0.00216`** | `159.37` | PASS (`diff > 0.20`, `p < 0.01`) |
| **Core Infiltration: Hot vs. Cold** | `+0.9988` | **`4.565e-14`** | **`0.00182`** | `484.40` | PASS (`diff > 0.15`, `p < 0.01`) |
| **Core Infiltration: Intervention vs. Cold** | `+0.9988` | **`4.565e-14`** | **`0.00182`** | `484.40` | PASS (`diff > 0.15`, `p < 0.01`) |

### Emergent Spatial Exclusion Insight
Isolated single-cell forward passes predict identical cytotoxic readiness ($r_{\text{kill}}$) and chemotactic capacity ($\chi$) for CD8+ T-cells in Regime A and Regime B because both regimes execute the **exact same 802-parameter `FiLMTANCell` weights**. Tumor escape in `cold_excluded` (`177.6%` survival vs. `34.1%` in `hot_inflamed`) emerges purely from multicellular spatial topology: the dense peritumoral CAF ring creates mechanical repulsion and local barrier damping ($\rho_{\text{caf}}$) that prevents T-cells from reaching contact distance $r < r_{\text{cut}}$ of the tumor core. Reversing stromal exclusion at $t = 1.0$ (`intervention`) unlocks T-cell core homing (`100%` core infiltration) and clears `94.9%` of tumor biomass (`5.06%` survival).

Visual comparison across all 3 regimes, survival trajectories, statistical comparisons, and scaling curves is rendered in `immune_tme_demo/fig_immune_tme_regimes.png`.

---

## 5. Conservation, Positivity & Latent Stability Audit

Across all 18 full 40-step rollouts (`3` regimes $\times$ `6` seeds) and all throughput scaling runs:

| Regime / Suite | $\max \mathcal{R}_{\text{cons}}$ | $\min c$ | $\max c$ | $\min q$ | $\max |z|$ | NaN / Inf Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hot_inflamed` (6 seeds) | `0.0` | `0.003084` | `1.0000` | `0.0` | `0.8466` | `0` |
| `cold_excluded` (6 seeds) | `0.0` | `0.000329` | `1.0000` | `0.0` | `0.8954` | `0` |
| `intervention` (6 seeds) | `0.0` | `0.001076` | `1.0000` | `0.0` | `0.8455` | `0` |
| `throughput_benchmark` ($N=1\text{k}\to 10\text{k}$) | `0.0` | — | — | — | — | `0` |

Every step strictly satisfies $\mathcal{R}_{\text{cons}} \equiv 0.0$, $0 \le c \le c_{\text{ext}}$, $q \ge 0.0$, and dissipative Exponential Euler boundedness.

---

## 6. End-to-End Numba CPU Throughput Scaling (`G = 64`)

Measured via `benchmark_tme_throughput(weights, ns=(1000, 5000, 10000), n_steps=5, G=64, seed=0)` on mixed 4-cell-type spheroids (`45%` Tumor, `25%` CD8+ T-cell, `15%` Macrophage, `15%` CAF) with zero per-step Python/PyTorch roundtrips:

| Cell Count $N$ | Grid $G$ | Latency (`ms / step`) | Throughput (`cells / sec`) | $\max \mathcal{R}_{\text{cons}}$ | NaN Count |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1,000** | 64 | `6.98` | `143,177` | `0.0` | `0` |
| **5,000** | 64 | `12.34` | `405,075` | `0.0` | `0` |
| **10,000** | 64 | `34.71` | `288,111` | `0.0` | `0` |

At $N = 10{,}000$, step latency increases by only `4.97x` relative to $N = 1{,}000$ (well under the `< 25x` linear-scaling gate), driven by $O(N)$ CSR Cell-List neighbor search, TBB parallel dispatch above $N > 2048$, and fixed-cost $64 \times 64$ Patankar-IMEX PDE amortization.
