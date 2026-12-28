# Track 2: Macroscopic Inverse Problem Identifiability & `TAN-Cell` Mathematical Expressivity Boundaries

**Deliverable:** `theory_teamwork/track02_identifiability_and_tan_theorems.md`  
**Verified Execution Artifact:** `theory_teamwork/scripts_t2/verification_summary.json` (seed `20261225`, runtime `4.3001 s`, all `16/16` acceptance gates `PASS`)  
**Read-Only Reference Baselines:** `tan_verify_007d0b4` (TAN-I Natural Collisions, Probe-2 / Theorem 5.1, Phase P1-A Propositions 1–2) & `tan-tissue-micro/src/tan_tissue/` (`M0`–`M3`, `GroundTruthMicroModel`, `SoftTissueSimulator`, `observables.py`)

---

## Executive Summary & Main Verdicts

We investigate whether a compact, shared single-cell micro-model (`TAN-Cell`, `M3TANCell`, $P = 578 \lesssim 10^3$ trainable parameters) trained **exclusively on macroscopic multicellular tissue observables**—spheroid radii $R(t), R_{\text{inhib}}(t), R_{\text{necr}}(t)$, biomass totals, and coarse radial phenotype profiles—can uniquely identify underlying microscopic biophysical laws and zero-shot extrapolate to tissues of $10^5\text{--}10^6$ cells and unseen perturbation schedules.

Our first-principles theoretical derivations and executable numerical verifications establish three main results:

1. **Expressivity Necessity & Sufficiency (Theorems 2.1 & 2.2):**
   - **Spatial Zoning Barrier:** Any separable monotonic scalar kernel $E_j(c) = \alpha(c) k_j$ (extending TAN-I Theorem 5.1 and P1-A Proposition 2) and any single-unit affine-monotone response $\sigma(wc + b)$ are structurally incapable of isolating an intermediate concentration band-pass window (the hypoxic quiescent/hormetic shell). Empirically, `PositiveScalar` and `SignedScalar` achieve **$0.0\%$** intermediate-shell hit rate across $2{,}000$ trials, whereas 1D metric compatibility $-(q - k_j)^2$ (`M3TANCell`) achieves **$100.0\%$** hit rate with $O(1)$ parameters ($2$ scalars) and obeys the exact P1-A soft-softmax spillover bound on $100.0\%$ of trials.
   - **Temporal State-Collision Barrier:** Memoryless Markov cell rules (`M0`) yield identically zero divergence ($\Delta y_T = 0.0$) between acute shock and adapted/pre-conditioned trajectories sharing instantaneous cues $u_T^A = u_T^B$, while 1D contracting leaky integrators (`1D_LIF`) strictly contract collision gaps ($K \equiv \lambda_{\text{step}} = 0.875$, $0.0\%$ amplification). Separating independent hypoxic/drug memory channels requires at least $d_{\text{mem}} \ge d_{\text{timescale}}$ dissipative latent modes ($d_z \ge 3$, satisfied by `TAN-Cell`'s $d_z = 4$) plus a receptive-field window $W \ge \lceil \tau_{\text{cond}} / \Delta t \rceil$ ($W = 5$, contributing $W - 1 = 4$ history coordinates on open fibres). Under surprise silence ($S_T = 0$), the surprise-only gated channel restores exact Markov contraction ($K = 0.875$, max deviation $6.495 \times 10^{-11}$); under shock onset ($S_T > 0$), it amplifies colliding trajectories with median $K = 544.43$ ($98.49\%$ of pairs with $K > 10$).
2. **Inverse-Problem Gauge Collapse (Theorem 4.1):**
   - Under the 11-parameter macroscopic reaction-diffusion / Greenspan spheroid forward map $\mathcal{F}: \theta \mapsto Y$, single-protocol normoxic observation (`R1 = [P1_normoxia]`) leaves a **6-dimensional nullspace** ($\operatorname{rank}(J_{R1}) = 5 / 11$) governed by four Lie/structural gauges: ($\mathcal{G}_1$) Consumption–Diffusion–Saturation scaling, ($\mathcal{G}_2$) Proliferation–Death–Clearance steady-radius trade-offs, ($\mathcal{G}_3$) Radial-Symmetry chemotaxis invisibility, and ($\mathcal{G}_4$) Constant-Environment hysteresis invisibility.
   - Adding a hypoxic boundary level (`R2 = P1 + P2`) breaks $K_m$ curvature and zone-turnover gauges ($\operatorname{rank}(J_{R2}) = 7 / 11$, nullity $4$). Adding a dynamic pulsed schedule (`R3 = P1 + P2 + P3`) breaks the $(D_c, V_{\max})$ Lie scaling via $\partial_t c \neq 0$ and excites surprise $S_t > 0$ to identify $(\alpha_{\text{hyst}}, \lambda_{\text{hyst}})$, leaving strictly chemotaxis $\chi$ ($\operatorname{rank}(J_{R3}) = 10 / 11$, $|v_{\text{null}}[\chi]| = 1.000000$). Adding a symmetry-breaking 1/3 surgical wedge-cut (`R4 = P1 + P2 + P3 + P4`) achieves **full rank $11/11$** with well-conditioned normalized Jacobian $\kappa(J_{R4}) = 394.868$ ($\sigma_{\min}/\sigma_{\max} = 2.532 \times 10^{-3}$).
3. **Feasibility Verdict for `TAN-Cell` ($P = 578$):**
   - **Conditionally Feasible — and uniquely positioned at the Expressivity–Identifiability Sweet Spot.** `M0` ($588$ params) and `M2` ($578$ params) hit hard expressivity barriers; `M1` ($68{,}360$ params) suffers massive parameter-space non-identifiability and unbounded rollout instability. `M3TANCell` ($578$ params) enables zero-shot extrapolation to $10^5\text{--}10^6$ cells **if and only if** training spans $\mathcal{P}_{\min}$, exceeds the critical necrotic radius $R_{\text{train}} > R_{\text{crit}}$, preserves intensive local sensing at fixed grid resolution $\Delta x$, and retains physics-locked bounds + $-\Lambda z$ dissipation—subject to hard mathematical limits (diffeomorphism non-uniqueness of latent coordinates $z$, 2D-to-3D geometric scaling $1/r$ vs. $1/r^2$, and unmodeled macro-physics).

---

## 1. Problem Framing & Formal Bridge (`TAN-I`/`P1-A` $\to$ `TAN-Cell`)

### 1.1 Multicellular Tissue Dynamics and Observation Operator

Consider a 2D multicellular tissue domain $\Omega = [-L, L]^2$ discretized on a uniform $G \times G$ PDE grid with spacing $\Delta x = \frac{2L}{G - 1}$ and discrete macro-time step $\Delta t = 0.25$ (with $M_{\text{pde}} = 4$ sub-steps per macro-step; `src/tan_tissue/config.py`). At macro-step $t$, the tissue consists of $N(t)$ active cell slots indexed by $i \in \{1, \dots, N(t)\}$, each carrying:
- Center position $\mathbf{x}_i(t) \in \Omega$, viable biomass fraction $w_i(t) \in [0, 1]$, and necrotic debris fraction $d_i(t) \in [0, 1]$ with total occupancy $m_i(t) = \operatorname{clip}(w_i(t) + d_i(t), 0, 1)$;
- Intracellular latent state $\mathbf{z}_i(t) \in \mathbb{R}^{d_z}$ ($d_z = 4$ for `M3`, `M2`, and `GroundTruthMicroModel`);
- Sliding sensory history window $H_i(t) = [\mathbf{u}_i(t-W+1), \dots, \mathbf{u}_i(t)] \in \mathbb{R}^{W \times d_u}$ ($W = 5$, $d_u = 4$).

Each cell samples a strictly local, translation- and $N$-invariant sensory vector (`src/tan_tissue/soft_sim.py:176-180`):
$$\mathbf{u}_i(t) = \big[c(\mathbf{x}_i, t),\; p(\mathbf{x}_i, t),\; \rho_{\text{loc}}(\mathbf{x}_i, t),\; \|\nabla c(\mathbf{x}_i, t)\|_2\big]^\top \in \mathbb{R}^4,$$
comprising local nutrient/oxygen $c$, local drug concentration $p$, local mechanical neighbor density $\rho_{\text{loc}}$, and local nutrient gradient magnitude $\|\nabla c\|_2$.

**Definition 1.1 (Single-Cell Microscopic Rule $f_\theta$).** A parameterized cell micro-model $f_\theta$ is a discrete-time map
$$f_\theta: (\mathbf{u}_i, \mathbf{z}_i, H_i; \Delta t) \longmapsto \big(\mathbf{z}_{i, t+\Delta t},\; H_{i, t+\Delta t},\; \mathbf{y}_i\big),$$
where $H_{i, t+\Delta t} = [H_i[:, 1:, :], \mathbf{u}_i]$ shifts the sliding window and $\mathbf{y}_i = \big(V_{\max,i},\; r_{\text{prol},i},\; r_{\text{death},i},\; \chi_i\big)^\top$ outputs cellular nutrient consumption rate $V_{\max,i}$, proliferation rate $r_{\text{prol},i}$, death rate $r_{\text{death},i}$, and chemotactic drift coefficient $\chi_i$.

The cellular outputs drive the coupled macroscopic fields and overdamped mechanics (`pde.py`, `soft_sim.py`):
1. **Reaction–Diffusion Fields $(c, p)$:**
   $$\partial_t c = D_c \nabla^2 c + \gamma_{\text{bath}}(\rho_m)(c_{\text{ext}}(t) - c) - \sum_{i} w_i \frac{V_{\max,i}\, c}{K_m + c}\,\delta_{\text{CIC}}(\mathbf{x} - \mathbf{x}_i),$$
   with bath sealing $\gamma_{\text{bath}}(\rho_m) = \gamma_0 \exp(-\rho_m / \rho_{\text{seal}})$ and Dirichlet boundary $c|_{\partial \Omega} = c_{\text{ext}}(t)$ (and analogously for drug $p$ with $D_p, K_{mp}, \lambda_p, V_{p,\max}, p_{\text{ext}}(t)$).
2. **Overdamped Mechanics & Chemotaxis:**
   $$\mathbf{x}_i(t+\Delta t) = \mathbf{x}_i(t) + \Delta t \Big(\mu_{\text{mech}} \mathbf{F}_{\text{mech},i} + w_i \chi_i \frac{\nabla c(\mathbf{x}_i)}{\sqrt{\|\nabla c(\mathbf{x}_i)\|_2^2 + \varepsilon_g^2}}\Big).$$
3. **Biomass, Debris & Mitosis:**
   $$w_i^{\text{pre}} = \operatorname{clip}\!\big(w_i + \Delta t(r_{\text{prol},i} - r_{\text{death},i})w_i,\, 0, 1\big), \quad d_i^{\text{pre}} = \operatorname{clip}\!\big(d_i + \Delta t(\eta_{\text{deb}} r_{\text{death},i} w_i - \lambda_{\text{clr}} d_i),\, 0, 1\big),$$
   followed by symmetric cell division when $w_i^{\text{pre}} \ge w_{\text{div}} = 0.85$.

**Definition 1.2 (Macroscopic Observation Operator $\mathcal{O}$).** During training and inverse identification, the microscopic rule $f_\theta$ and ground-truth latent state $\mathbf{z}_{\text{GT}}$ are completely hidden (`ground_truth.py:165-170`). Only macroscopic population aggregates (`observables.py:30-241`) are observable:
$$\mathcal{O}(\text{state}_t) = \Big(M_{\text{alive}}(t),\; M_{\text{necr}}(t),\; R_{\text{eff}}(t),\; R_{\text{inhib}}(t),\; R_{\text{necr}}(t),\; \boldsymbol{\rho}_{\text{prol}}(t),\; \boldsymbol{\rho}_{\text{quiesc}}(t),\; \boldsymbol{\rho}_{\text{necr}}(t)\Big),$$
where $R_{\text{eff}} = \sqrt{2 \sum_i m_i r_i^2 / M_{\text{tot}} + (r_{\text{eq}}/2)^2}$, $R_{\text{inhib}} = \phi R_{\text{eff}}$ ($\phi = \sqrt{(M_{\text{quiesc}}+M_{\text{necr}})/M_{\text{tot}}}$), $R_{\text{necr}} = \eta R_{\text{eff}}$ ($\eta = \sqrt{M_{\text{necr}}/M_{\text{tot}}}$), and $\boldsymbol{\rho}_{\text{prol}}, \boldsymbol{\rho}_{\text{quiesc}}, \boldsymbol{\rho}_{\text{necr}} \in \mathbb{R}^{12}$ are 12-bin Gaussian-smoothed concentric radial density shells over $r \in [0, 0.90 L]$.

### 1.2 Micro-Model Family & Exact Parameter Budgets

Verified directly via `count_parameters(build_model(name))` in `src/tan_tissue/models.py`:

| Model ID | Class (`models.py`) | Trainable Params $P$ | Memory State $z$ & Window $H$ | Attention Kernel | Physical Output Locks & Dissipation |
|---|---|---|---|---|---|
| **`M3`** | `M3TANCell` | **578** | $d_z = 4$, $W = 5$ | **1D Metric Band-Pass**: $-\gamma_m (q_{i,m} - k_{i,m,\tau})^2$ | $\lambda_k = 0.10 + \operatorname{softplus}(\tilde{\lambda}_k) \ge 0.10$; $V_{\max}\in[0,0.0040]$, $r_{\text{prol}}\in[0,0.60]$, $r_{\text{death}}\in[0,0.80]$, $\chi\in[-0.15,0.15]$ |
| **`M2`** | `M2NoMetricTAN` | **578** | $d_z = 4$, $W = 5$ | **Monotonic Dot-Product**: $+\gamma_m (q_{i,m} k_{i,m,\tau})$ | Identical to `M3` (isolates metric compatibility vs. scalar dot-product) |
| **`M0`** | `M0MarkovMLP` | **588** | $z \equiv \mathbf{0}$, $H$ unused | None (feedforward $4 \to 24 \to 16 \to 4$) | Identical physical output caps (`[0, 0.0040]`, etc.) |
| **`M1`** | `M1OverparamMLP` | **68,360** | $z \in \mathbb{R}^4$, flat $H$ ($28 \to 192 \to 192 \to 128 \to 8$) | None (dense MLP) | **Unconstrained**: no $-\Lambda z$ damping, soft-clamped only at $\pm 20$ ($V_{\max}$ can go negative) |
| **Oracle** | `GroundTruthMicroModel` | Mechanistic (hidden) | $z = [\text{hif}, \text{stress}, \text{hormesis}, \text{rec}]^\top$, $W = 5$ | Explicit $\exp(-25(k_{\text{past}}-0.45)^2)$ hormetic band-pass + surprise drives $s_{\text{hyp}}, s_{\text{drug}}$ | Mechanistic biological bounds matching `SimConfig` caps |

Specifically, `M3TANCell` (`_BaseTANCell`, `models.py:66-95`) allocates its $578$ parameters cleanly as:
- Stage 1 Rectified Surprise Gate (`eps_raw`): $4$ params;
- Stage 2 2-Head Temporal Attention (`q_projs`: $2\times(8+1)\times 1 = 18$; `k_projs`: $2\times(4+1)\times 1 = 10$; `v_projs`: $2\times(4+1)\times 2 = 20$; `gamma_raw`: $2$): $50$ params;
- Stage 3 Bias-Free Surprise Modulation (`W_s`): $4\times 4 = 16$ params;
- Stage 4 Dissipative ODE (`state_mlp` $16\to 16\to 4$: $272 + 68 = 340$; `alpha_z_raw`: $4$; `lambda_raw`: $4$): $348$ params;
- Stage 5 Physics-Locked Readout (`readout_mlp` $8\to 12\to 4$: $108 + 52$): $160$ params. Total: $4 + 50 + 16 + 348 + 160 = 578$.

### 1.3 Formal Structural Mapping from `TAN-I` / `P1-A` Baselines to `TAN-Cell`

| `tan_verify_007d0b4` Baseline Result | Verified Mechanism / Theorem | Exact Mapping to Multicellular `TAN-Cell` |
|---|---|---|
| **TAN-I Theorem 5.1** (`s5_routing_geometry.tex:26-38`, `thm:order`) & **P1-A Prop. 2** (`THEORETICAL_PROPOSITION_1D_METRIC.md:52-71`) | Positive/signed scalar dot-product $E_i(Q) = \alpha(Q) K_i$ preserves or globally reverses ordering; $0.0\%$ hit rate (`0/6,705` on C2) on intermediate keys $k_{(1)} < k_{(m)} < k_{(N)}$. | **Three-Zone Tissue Barrier:** Outer proliferating rim ($c > c_{\text{quiesc}}$) and inner necrotic core ($c < c_{\text{necr}}$) are boundary extrema, whereas the hypoxic quiescent/hormetic shell ($c \in [c_{\text{necr}}, c_{\text{quiesc}}]$, $k_* = 0.45$) is an **intermediate address** unreachable by monotonic dot-product kernels (`M2`). |
| **P1-A Prop. 1** (`THEORETICAL_PROPOSITION_1D_METRIC.md:25-46,82-86`) | 1D metric compatibility $s_i(q) = -(q - k_i)^2$ achieves $100.00\%$ middle-key hit rate and obeys the soft-softmax error bound $|\hat{v}_{\text{soft}} - v_t| \le M\frac{(N-1)e^{-\gamma\delta^2}}{1+(N-1)e^{-\gamma\delta^2}}$. | **Band-Pass Phenotype Routing:** `M3TANCell` uses $-\gamma_m(q_{i,m} - k_{i,m,\tau})^2$ to isolate intermediate hormetic conditioning windows (matching `GroundTruthMicroModel`'s $\exp(-25(k_{\text{past}}-0.45)^2)$) with $O(1)$ parameters per head. |
| **TAN-I Lemma 1** (`PHASE1_NATURAL_COLLISION_REPORT.md:44-69`) | Projection $\pi: (h_t, \bar{X}_t) \mapsto h_t$ is not Kemeny-lumpable on surprise-open fibres $F_h$; minimal Markov order $\ge W-1 = 4$. | **Acute vs. Adapted Hypoxia Collisions:** Memoryless `M0` ($\Delta y_T = 0$) and 1D contracting LIF cells ($K \equiv \lambda_{\text{step}}$) collapse distinct prior shock/conditioning histories that pass through identical $(c_T, p_T, \rho_T)$ or scalar $z_{T-1}$. |
| **TAN-I Prop. 3 & Prop. 4** (`PHASE1_NATURAL_COLLISION_REPORT.md:79-93`) | Under predictive silence $S_T = 0$, TAN restores exact LIF contraction ($K = \lambda = 0.5000000$); when $S_T > 0$, attention amplifies collisions ($K_{\text{mean}} = 2.05\times 10^4$, $r(\text{JSD},\Delta A_{10}) = 0.894$). | **Conditional Non-Markovian Tissue Adaptation:** During stationary normoxia ($S_i = 0$), dissipative $-\Lambda z$ contracts cell memory stably; upon hypoxic/drug shock ($S_i > 0$), attention-gated injection separates acute necrosis from hormetically adapted survival. |

---

## 2. Expressivity & Barrier Theorems for Multicellular Phenotype Routing

### 2.1 Theorem 2.1: Tissue Zoning Monotonic-Scalar Barrier & 1D Metric Band-Pass Sufficiency

Consider a multicellular spheroid supporting a radial nutrient profile $c(r) \in [c_{\min}, c_{\text{ext}}]$ spanning three canonical physiological zones separated by thresholds $0 < c_{\text{necr}} < c_{\text{quiesc}} < c_{\text{ext}}$:
1. **Inner Necrotic Core** ($c < c_{\text{necr}}$): acute anoxic death dominates ($r_{\text{death}} \gg r_{\text{prol}}$);
2. **Intermediate Hypoxic Quiescent / Hormetic Shell** ($c \in [c_{\text{necr}}, c_{\text{quiesc}}]$): growth arrest ($r_{\text{prol}} \approx r_{\text{death}}$) and hormetic pre-conditioning peaking at an interior metabolic value $k_* \in (c_{\text{necr}}, c_{\text{quiesc}})$ (specifically $k_* = 0.45$ in `GroundTruthMicroModel`, `ground_truth.py:80`);
3. **Outer Proliferating Rim** ($c > c_{\text{quiesc}}$): mitosis dominates ($r_{\text{prol}} > r_{\text{death}}$).

Let $\mathcal{M}_{\text{zone}} = \{(k_i, v_i)\}_{i=1}^N$ ($N \ge 3$) represent $N$ ordered zone/memory address keys $k_{(1)} < k_{(2)} < \dots < k_{(N)}$ (for $N=3$: $k_{\text{necr}} < k_{\text{quiesc}} < k_{\text{prol}}$) with minimum pairwise separation $\min_{i\neq j} |k_i - k_j| \ge \delta > 0$ and zone phenotypic payloads $v_i \in \mathbb{R}$.

**Theorem 2.1 (Tissue Zoning Monotonic-Scalar Barrier & 1D Metric Band-Pass Sufficiency).**
*Let $N \ge 3$ ordered scalar zone keys satisfy $k_{(1)} < \dots < k_{(N)}$ with gap $\delta > 0$.*

**(Part A — Monotonic-Scalar & Single-Unit Affine Barriers).**
1. *(Separable Scalar Attention Barrier; extending P1-A Prop. 2 & TAN-I Theorem 5.1)* For **any** separable scalar attention kernel $E_i(c) = \alpha(c) k_i$ with arbitrary scalar multiplier function $\alpha: \mathbb{R} \to \mathbb{R}$ (in particular, `M2NoMetricTAN` when $q_{i,m}(c) = w_q c + b_q$ and $k_{i,m}(c') = w_k c' + b_k$ are affine/monotone with $w_k \neq 0$, giving logits $\gamma_m q_{i,m}(c) k_{i,m} = \tilde{\alpha}(c) c_i' + \text{const}(c)$), there exists **no** $c$ for which any intermediate key $k_{(m)}$ ($1 < m < N$) is the unique maximizer $\arg\max_i E_i(c)$. Rejecting ties, the intermediate quiescent-shell hit rate is **identically $0.0\%$**.
2. *(Single-Unit Affine-Monotone Response Barrier)* Let $r(c) = \sigma(w c + b)$ be any single-unit readout driven by an affine feature of $c$, where $\sigma: \mathbb{R} \to \mathbb{R}$ is monotone (non-decreasing or non-increasing). Then $r(c)$ is **quasimonotone** on $[c_{\min}, c_{\text{ext}}]$: it cannot attain a strict interior local maximum on $(c_{\text{necr}}, c_{\text{quiesc}})$. Isolating an interior band-pass peak requires either multi-unit opponent cancellation ($r_{\text{opp}}(c) = \sigma_1(w_1 c + b_1) - \sigma_2(w_2 c + b_2)$ with $\ge 2$ opposing units and coordinated threshold tuning) or a non-monotonic metric compatibility kernel.

**(Part B — 1D Metric Compatibility Band-Pass Sufficiency & Soft-Softmax Spillover Bound).**
1. *(O(1)-Parameter Band-Pass Isolation)* A single 1D metric compatibility unit
   $$E_i(q) = -\gamma (q - k_i)^2 \quad (\gamma > 0), \qquad \text{or continuous band-pass } b(c) = \exp\!\big(-\gamma(c - k_*)^2\big),$$
   isolates any interior target window $[c_1, c_2]$ around $k_* = \frac{c_1 + c_2}{2}$ using **$O(1)$ parameters ($2$ scalars: center $k_*$ and precision $\gamma$)**. On discrete zone keys $\mathcal{M}_{\text{zone}}$ with query $q = k_t$ ($t \in \{1, \dots, N\}$), the target index $t$ is the unique hard argmax $\hat{w}(q) = \arg\max_i E_i(q) = t$ with strict margin $\Delta E \ge \gamma \delta^2 > 0$, yielding **$100.0\%$ hit rate** across all zones including intermediate $k_{(m)}$. Moreover, for any jittered query $|q - k_t| < \delta / 2$, $\hat{w}(q) = t$ continues to hold identically.
2. *(Exact Soft-Softmax Spillover Bound)* Under soft attention weights $\alpha_i(q) = \frac{\exp(E_i(q))}{\sum_{j=1}^N \exp(E_j(q))}$ at query $q = k_t$, the soft readout $\hat{v}_{\text{soft}}(q) = \sum_{i=1}^N \alpha_i(q) v_i$ satisfies the tight upper bound:
   $$|\hat{v}_{\text{soft}}(q) - v_t| \le M \frac{(N-1)e^{-\gamma \delta^2}}{1 + (N-1)e^{-\gamma \delta^2}}, \qquad M := \max_{i \neq t} |v_i - v_t|.$$

**Proof.**

*Proof of Part A(1):* Fix any $c \in \mathbb{R}$ and evaluate $\alpha(c) \in \mathbb{R}$ across all three sign classes (extending P1-A Prop. 2, `THEORETICAL_PROPOSITION_1D_METRIC.md:59-71`, and TAN-I Theorem 5.1, `s5_routing_geometry.tex:40-45`):
- If $\alpha(c) > 0$, $x \mapsto \alpha(c) x$ is strictly increasing, so $E_{(1)}(c) < E_{(2)}(c) < \dots < E_{(N)}(c)$ and $\arg\max_i E_i(c) = \{(N)\}$.
- If $\alpha(c) < 0$, $x \mapsto \alpha(c) x$ is strictly decreasing, so $E_{(1)}(c) > E_{(2)}(c) > \dots > E_{(N)}(c)$ and $\arg\max_i E_i(c) = \{(1)\}$.
- If $\alpha(c) = 0$, $E_i(c) = 0$ for all $i$, creating an $N$-way tie with no unique maximizer.

In `M2NoMetricTAN` (`models.py:135`), the attention logits are $E_{i,m,\tau} = \gamma_m q_{i,m} k_{i,m,\tau}$. When $k_{i,m,\tau} = w_k c_\tau + b_k$ is affine in the historical cue $c_\tau$, we have
$$E_{i,m,\tau} = (\gamma_m w_k q_{i,m})\, c_\tau + \gamma_m b_k q_{i,m}.$$
Because the additive term $\gamma_m b_k q_{i,m}$ is independent of slot $\tau$, softmax invariance under constant shifts implies that the attention distribution $\boldsymbol{\alpha}_{i,m}$ depends solely on $\alpha(q_{i,m}) c_\tau$ with $\alpha(q_{i,m}) = \gamma_m w_k q_{i,m}$. By the trichotomy above, regardless of how nonlinearly $q_{i,m}(z_i, u_i)$ varies with $c$, `M2` can only attend predominantly to the highest concentration slot ($\tau_{\max}$) or the lowest concentration slot ($\tau_{\min}$), never an intermediate quiescent/hormetic slot $k_{(m)}$. Hence the deterministic intermediate-key hit rate is identically $0.0\%$.

*Proof of Part A(2):* Without loss of generality suppose $\sigma$ is non-decreasing (if non-increasing, replace $\sigma$ by $-\sigma$ and minimum by maximum). Let $c_a < c_* < c_b$ be any triple in $[c_{\min}, c_{\text{ext}}]$. Because $c \mapsto w c + b$ is affine, $w c_* + b$ lies in the closed interval between $w c_a + b$ and $w c_b + b$. By monotonicity of $\sigma$,
$$r(c_*) = \sigma(w c_* + b) \le \max\{\sigma(w c_a + b),\; \sigma(w c_b + b)\} = \max\{r(c_a),\; r(c_b)\}.$$
Thus $r$ is quasiconvex (as well as quasiconcave), so there cannot exist $c_* \in (c_{\text{necr}}, c_{\text{quiesc}})$ with $r(c_*) > \max\{r(c_a), r(c_b)\}$—a strict interior local maximum is impossible. To create an interior peak from monotone units $\sigma_j(w_j c + b_j)$, the model must form at least a signed combination $\sum_{j=1}^K a_j \sigma_j(w_j c + b_j)$ with at least one $a_1 > 0$ and one $a_2 < 0$ ($K \ge 2$ opposing units) whose activation thresholds satisfy $-b_1/w_1 < -b_2/w_2$ (when $w_1, w_2 > 0$).

*Proof of Part B(1):* For continuous band-pass gating $b(c) = \exp(-\gamma(c - k_*)^2)$ with $\gamma > 0$, $b(c)$ is strictly log-concave with unique global maximum $b(k_*) = 1$ at $k_* = \frac{c_1 + c_2}{2}$ and symmetric level set $\{c : b(c) \ge \exp(-\gamma (c_2 - c_1)^2 / 4)\} = [c_1, c_2]$, requiring exactly $2$ scalar parameters $(k_*, \gamma)$. On discrete keys $\mathcal{M}_{\text{zone}}$ at query $q$ with $|q - k_t| < \delta/2$, every non-target key $i \neq t$ satisfies $|q - k_i| \ge |k_t - k_i| - |q - k_t| > \delta - \delta/2 = \delta/2 > |q - k_t|$. Squaring and multiplying by $-\gamma < 0$ yields $E_t(q) > E_i(q)$ strictly for all $i \neq t$. When $q = k_t$, $E_t(k_t) = 0$ while $E_i(k_t) = -\gamma(k_t - k_i)^2 \le -\gamma \delta^2 < 0$, giving margin $\Delta E \ge \gamma \delta^2 > 0$ and unique winner $\hat{w}(q) = t$.

*Proof of Part B(2):* At $q = k_t$, $E_t(k_t) = 0$ and $E_i(k_t) \le -\gamma \delta^2$ for all $i \neq t$. Using $\sum_{i=1}^N \alpha_i = 1$:
$$|\hat{v}_{\text{soft}}(k_t) - v_t| = \left|\sum_{i \neq t} \alpha_i (v_i - v_t)\right| \le M \sum_{i \neq t} \alpha_i = M \frac{\sum_{i \neq t} e^{-\gamma(k_t - k_i)^2}}{1 + \sum_{j \neq t} e^{-\gamma(k_t - k_j)^2}}.$$
Since $g(s) = \frac{s}{1 + s}$ is strictly increasing on $[0, \infty)$ and each of the $N - 1$ non-target terms satisfies $e^{-\gamma(k_t - k_i)^2} \le e^{-\gamma \delta^2}$, setting $s = \sum_{i \neq t} e^{-\gamma(k_t - k_i)^2} \le (N-1)e^{-\gamma \delta^2}$ yields
$$|\hat{v}_{\text{soft}}(k_t) - v_t| \le M \frac{(N-1)e^{-\gamma \delta^2}}{1 + (N-1)e^{-\gamma \delta^2}}. \qquad \blacksquare$$

**Biophysical Connection (`GroundTruthMicroModel` vs. `M3TANCell` vs. `M2NoMetricTAN`):** In `src/tan_tissue/ground_truth.py:78-80`, hormetic pre-conditioning is computed across trailing window slots $H_{\text{next}}[:, :-1, :]$ via $k_{\text{past}} = c_{\text{past}} - 0.35\, p_{\text{past}}$ and
$$\text{bp\_cond} = \frac{1}{W-1}\sum_{\tau=1}^{W-1} \exp\!\big(-25.0\, (k_{\text{past},\tau} - 0.45)^2\big),$$
which boosts survival and proliferation under subsequent hypoxic/drug shocks. This is an exact physical instantiation of Theorem 2.1 Part B with $k_* = 0.45$ and $\gamma = 25.0$. `M3TANCell`'s metric logit $-\gamma_m(q_{i,m} - k_{i,m,\tau})^2$ natively represents this band-pass selector in $O(1)$ parameters per head, whereas `M2NoMetricTAN`'s $+\gamma_m q_{i,m} k_{i,m,\tau}$ collapses to extreme-slot selection (Part A).

---

### 2.2 Theorem 2.2: Natural State-Collision Barrier for Memoryless / 1D-State Cells & Minimal Memory Dimension

Now consider temporal phenotype hysteresis under **pulsed hypoxia and intermittent drug protocols**. Define two stimulus histories $(c_t, p_t)_{t=0}^{T}$ that arrive at an identical instantaneous local microenvironment $\mathbf{u}_T^A = \mathbf{u}_T^B = (c_T, p_T, \rho_T, \|\nabla c\|_T)^\top$ at probe time $T$:
- **Trajectory $A$ (Acute Shock):** sustained normoxia ($c_t = 1.0, p_t = 0$) followed by an abrupt hypoxic/drug drop at $T$ ($c_T = 0.20$, $S_T^A > 0$), triggering acute shock death (`hyp_shock_death` / `drug_shock_death` in `ground_truth.py:121,125`);
- **Trajectory $B$ (Adapted / Pre-Conditioned):** prior sub-lethal hypoxic/hormetic conditioning ($k_{\text{past}} \approx 0.45$) or graded ramp down to the same $(c_T, p_T)$, building `hif`, `hormesis`, and/or `rec` while attenuating acute surprise ($S_T^B \ll S_T^A$).

**Definition 2.1 (Natural State-Collision Fibre & One-Step Amplification).** Let a cell model have observable state $z_t \in \mathbb{R}^{d_z}$ and full state $\mathbf{s}_t = (z_t, \bar{H}_t)$, where $\bar{H}_t = [\mathbf{u}_{t-W+2}, \dots, \mathbf{u}_t]$ denotes the trailing $W-1$ inputs. For a collision band $(z_{\text{lo}}, z_{\text{hi}})$ and threshold $\delta > 0$, a **natural state-collision pair** $(A, B)$ satisfies $|z_{T-1}^A - z_{T-1}^B| < \delta$ (excluding trivial identical resets) while arising from distinct histories $\bar{H}_{T-1}^A \neq \bar{H}_{T-1}^B$. Under an identical probe $\mathbf{u}_T$, the one-step amplification factor is
$$K := \frac{\|\tilde{z}_T^A - \tilde{z}_T^B\|_2}{\|z_{T-1}^A - z_{T-1}^B\|_2},$$
where $\tilde{z}_T$ denotes the continuous post-probe latent update.

**Theorem 2.2 (Natural State-Collision Barrier for Memoryless / 1D-State Cells & Minimal Memory Dimension).**

**(Part A — Memoryless & 1D-State Collision Barrier).**
1. *(Memoryless Markov Failure — `M0`)* Any memoryless rule $\mathbf{y}_t = G(\mathbf{u}_t)$ (including `M0MarkovMLP`) satisfies $\Delta \mathbf{y}_T := \|\mathbf{y}_T^A - \mathbf{y}_T^B\|_2 \equiv 0$ whenever $\mathbf{u}_T^A = \mathbf{u}_T^B$, identically failing to distinguish acute shock from pre-conditioned adaptation.
2. *(1D Contracting Scalar State Failure — `1D_LIF`)* Any 1D contracting scalar state dynamics $z_{t+1} = F(z_t, \mathbf{u}_t)$ with $|\partial F / \partial z| \le \lambda < 1$ (specifically $z_{t+1} = \lambda_{\text{step}} z_t + \Delta t\, I(\mathbf{u}_t)$ with $\lambda_{\text{step}} = 1 - \Delta t \lambda \in (0, 1)$) maps every $\delta$-collision pair under identical probe $\mathbf{u}_T$ into strict contraction:
   $$|z_T^A - z_T^B| \le \lambda_{\text{step}} |z_{T-1}^A - z_{T-1}^B| < \delta \quad \text{and} \quad K = \lambda_{\text{step}} < 1 \text{ identically}.$$
3. *(Fibre Non-Lumpability for General 1D Continuous State Maps; extending TAN-I Lemma 1)* Suppose the true cellular adaptation response $\mathbf{y}_T = \Psi(\mathbf{m}_{T-1}, \mathbf{u}_T)$ depends faithfully on $d_{\text{indep}} \ge 2$ independent history functionals $\mathbf{m}_{T-1} = (m_1, \dots, m_{d_{\text{indep}}})^\top \in \mathcal{U} \subset \mathbb{R}^{d_{\text{indep}}}$ with open interior $\operatorname{int}(\mathcal{U}) \neq \emptyset$ (e.g., acute hypoxic stress vs. hormetic pre-conditioning vs. drug efflux). By **Invariance of Domain**, there exists no continuous injective encoding $E: \mathcal{U} \to \mathbb{R}^1$: every continuous summary $z_{T-1} = E(\mathbf{m}_{T-1}) \in \mathbb{R}^1$ collapses uncountably many distinct histories onto non-trivial 1D level-set fibres $F_z = \{\mathbf{m} \in \mathcal{U} : E(\mathbf{m}) = z\}$. Hence projection $\pi: (\mathbf{m}, \bar{H}) \mapsto z$ is **not Kemeny-lumpable**: generic natural collision pairs $|z_{T-1}^A - z_{T-1}^B| < \delta$ on $F_z$ require divergent responses under an identical probe $\mathbf{u}_T$ that no single-valued map $(z_{T-1}, \mathbf{u}_T) \mapsto (z_T, \mathbf{y}_T)$ can realize.

**(Part B — Minimal Memory Dimension & Conditional Markovianity of `TAN-Cell`).**
1. *(Minimal Memory State & Receptive-Field Order)* To track $d_{\text{timescale}}$ independent decaying intracellular adaptation processes (with distinct decay rates $\lambda_1, \dots, \lambda_{d_{\text{timescale}}}$) together with finite-lag sliding conditioning over timescale $\tau_{\text{cond}}$, a cell model requires:
   $$d_z \ge d_{\text{timescale}} \quad \text{and} \quad W \ge \left\lceil \frac{\tau_{\text{cond}}}{\Delta t} \right\rceil.$$
   For the 4D biological oracle (`hif`, `stress`, `hormesis`, `rec` with $3$ independent timescales/drives plus recovery coupling, and $\tau_{\text{cond}} \approx 1.0\text{--}1.25$ at $\Delta t = 0.25$), this requires $d_z \ge 3$ and $W \ge 4\text{--}5$. `TAN-Cell` satisfies both via **$d_z = 4$ dissipative latent modes** and **$W = 5$** (contributing $W - 1 = 4$ independent history coordinates on open surprise fibres).
2. *(Conditional Markovianity; extending TAN-I Prop. 3)*
   - **(i) Minimal Surprise-Only Gated TAN Channel:** Consider the surprise-only gated channel
     $$z_{t+1} = (1 - \Delta t \lambda) z_t + \Delta t \alpha_{\text{hyst}} A_t^{\text{surp}}, \qquad A_t^{\text{surp}} = \tanh(g_s S_t) \odot C_t,$$
     where $S_t = \operatorname{ReLU}(\mu(H_{\text{next}}) - c_t - \varepsilon)$ (or $\operatorname{ReLU}(u_t - \mu - \varepsilon)$). Whenever the stimulus is predictable within the dead-zone ($S_t = 0$), $\tanh(0) = 0 \implies A_t^{\text{surp}} = 0$ identically, yielding the **exact** Markov contraction
     $$z_{t+1} = \lambda_{\text{step}} z_t, \qquad \lambda_{\text{step}} = 1 - \Delta t \lambda \implies K \equiv \lambda_{\text{step}} < 1.$$
     Conversely, when a shock opens the surprise gate ($S_t > 0$), differences in the $(W-1)$-slot history $H_t^A \neq H_t^B$ enter through both $S_t$ and the 1D metric attention context $C_t$, driving $K \gg 1$ on $\delta$-collision fibres.
   - **(ii) Full `M3TANCell` Qualification:** In full `M3TANCell` (`models.py:146-150`), the vector entering `state_mlp` is $e_i = [u_i, C_i, A_i^{\text{surp}}, z_i]^\top$, so un-gated context $C_i$ and feedback $z_i$ also enter $\phi_{\text{state}}(e_i)$ via $z_{t+\Delta t} = z_t + \Delta t(-\Lambda z_t + \alpha_z \odot \phi_{\text{state}}(e_i))$. Under predictive silence ($S_i = 0$, $A_i^{\text{surp}} = 0$), exact contraction between two colliding cells additionally requires: (a) **matched context** $C_i^A = C_i^B$ (or bounded context gap), and (b) **dissipative dominance** $\alpha_{z,k} L_{\phi, z} < \lambda_{\min} := \min_k \lambda_k$ (with architectural floor $\lambda_k = 0.10 + \operatorname{softplus}(\tilde{\lambda}_k) \ge 0.10$), under which the Jacobian with respect to $z$ satisfies $\|I + \Delta t(-\Lambda + \operatorname{diag}(\alpha_z) \partial_z \phi_{\text{state}})\| < 1$, guaranteeing BIBO stability and contraction on stationary trajectories while reserving strong bifurcation ($K \gg 1$) for $S_i > 0$.

**Proof.**

*Part A(1):* By definition of `M0MarkovMLP`, $\mathbf{y}_T = G(\mathbf{u}_T)$ is a pure function of $\mathbf{u}_T$. Thus $\mathbf{u}_T^A = \mathbf{u}_T^B \implies \mathbf{y}_T^A = \mathbf{y}_T^B \implies \Delta \mathbf{y}_T = 0$.

*Part A(2):* By the Mean Value Theorem applied to $z \mapsto F(z, \mathbf{u}_T)$ with $\mathbf{u}_T^A = \mathbf{u}_T^B = \mathbf{u}_T$, there exists $\xi$ between $z_{T-1}^A$ and $z_{T-1}^B$ such that
$$|z_T^A - z_T^B| = |F(z_{T-1}^A, \mathbf{u}_T) - F(z_{T-1}^B, \mathbf{u}_T)| = \left|\frac{\partial F}{\partial z}(\xi, \mathbf{u}_T)\right| |z_{T-1}^A - z_{T-1}^B| \le \lambda_{\text{step}} |z_{T-1}^A - z_{T-1}^B|.$$
For the linear 1D LIF integrator $z_{t+1} = \lambda_{\text{step}} z_t + \Delta t\, I(\mathbf{u}_t)$, the drive terms $\Delta t\, I(\mathbf{u}_T)$ cancel identically, giving $|z_T^A - z_T^B| / |z_{T-1}^A - z_{T-1}^B| = \lambda_{\text{step}} = 1 - \Delta t \lambda < 1$ for every pair.

*Part A(3):* Suppose for contradiction that a continuous map $E: \mathcal{U} \subset \mathbb{R}^{d_{\text{indep}}} \to \mathbb{R}^1$ ($d_{\text{indep}} \ge 2$) is injective on an open ball $B \subset \operatorname{int}(\mathcal{U})$. By Brouwer's Invariance of Domain Theorem, $E(B)$ must be open in $\mathbb{R}^1$, and $E: B \to E(B)$ would be a homeomorphism. Removing any interior point $\mathbf{m}_0 \in B$ leaves $B \setminus \{\mathbf{m}_0\}$ path-connected (since $d_{\text{indep}} \ge 2$), whereas $E(B) \setminus \{E(\mathbf{m}_0)\}$ is disconnected in $\mathbb{R}^1$—a topological contradiction. Hence $E$ cannot be injective on any open set: every $z \in \operatorname{int}(E(\mathcal{U}))$ has a non-singleton fibre $F_z = E^{-1}(z)$ containing pairs $\mathbf{m}^A \neq \mathbf{m}^B$ with $E(\mathbf{m}^A) = E(\mathbf{m}^B) = z$ (so $|z^A - z^B| = 0 < \delta$). Since $\Psi(\cdot, \mathbf{u}_T)$ distinguishes $\mathbf{m}^A$ and $\mathbf{m}^B$ for open sets of probes $\mathbf{u}_T$, no single-valued function of $(z, \mathbf{u}_T)$ can predict $\Psi(\mathbf{m}^A, \mathbf{u}_T) \neq \Psi(\mathbf{m}^B, \mathbf{u}_T)$, refuting Kemeny lumpability onto $\mathbb{R}^1$ (extending TAN-I Lemma 1, `PHASE1_NATURAL_COLLISION_REPORT.md:44-69`).

*Part B(1):* Suppose a linear/quasi-linear intracellular trajectory responds to $d_{\text{timescale}}$ distinct exponential modes $\sum_{j=1}^{d_{\text{timescale}}} \beta_j e^{-\lambda_j t}$ with distinct decay rates $\lambda_j > 0$. By linear independence of $\{e^{-\lambda_j t}\}_{j=1}^{d_{\text{timescale}}}$ on $\mathbb{R}_{\ge 0}$, the Hankel matrix of the impulse response has rank $d_{\text{timescale}}$, so any minimal Markov state-space realization requires dimension $d_z \ge d_{\text{timescale}}$. Furthermore, to detect an upstream pre-conditioning window spanning duration $\tau_{\text{cond}}$ prior to shock onset $T$ without relying solely on an already-decayed scalar, the sliding buffer $H_t$ must cover at least $W \ge \lceil \tau_{\text{cond}} / \Delta t \rceil$ discrete steps, providing $W - 1$ trailing memory coordinates on open fibres $F_z$.

*Part B(2):* In the surprise-only gated channel, when $S_T = 0$, $A_T^{\text{surp}} = \tanh(g_s \cdot 0) \odot C_T = 0$, so $z_T = (1 - \Delta t \lambda) z_{T-1}$ is identical in form to Part A(2) with $K \equiv \lambda_{\text{step}} = 1 - \Delta t \lambda$. When $S_T > 0$, even if $|z_{T-1}^A - z_{T-1}^B| < \delta$, distinct trailing windows $\bar{H}_{T-1}^A \neq \bar{H}_{T-1}^B$ induce distinct local means $\mu^A \neq \mu^B$ and distinct metric-attention contexts $C_T^A \neq C_T^B$, yielding $|A_T^{\text{surp}, A} - A_T^{\text{surp}, B}| = O(1)$ and amplification $K = \Delta \tilde{z}_T / \Delta z_{T-1} = O(1/\delta) \gg 1$. In full `M3TANCell`, let $L_{\phi,z}$ be the Lipschitz constant of $\phi_{\text{state}}$ with respect to $z$ (bounded because `state_mlp` ends in `Tanh`, whose derivative is in $(0, 1]$). Under $S_i = 0$ and matched $C_i^A = C_i^B$,
$$\|z_T^A - z_T^B\|_2 \le \max_k \big(|1 - \Delta t \lambda_k| + \Delta t \alpha_{z,k} L_{\phi,z}\big) \|z_{T-1}^A - z_{T-1}^B\|_2,$$
which is strictly contractive whenever $\Delta t \lambda_k < 2$ and $\alpha_{z,k} L_{\phi,z} < \lambda_k$ for all $k = 1, \dots, d_z$. $\blacksquare$

---

## 3. Macro-to-Micro Inverse Problem & Gauge Symmetry Analysis

### 3.1 Continuum Forward Map $\mathcal{F}: \theta \mapsto Y$

To analyze structural identifiability from macroscopic tissue observables without neural-parameter confounding, we formulate the reduced-order continuum Greenspan moving-boundary + reaction-diffusion forward operator (`scripts_t2/models_rd.py`) over the **11-dimensional canonical biophysical parameter vector**:
$$\theta = \big(D_c,\; V_{\max},\; K_m,\; r_{\text{prol}},\; r_{\text{death}},\; \lambda_{\text{clr}},\; c_{\text{quiesc}},\; c_{\text{necr}},\; \chi,\; \alpha_{\text{hyst}},\; \lambda_{\text{hyst}}\big)^\top \in \mathbb{R}_{>0}^{11}.$$
(We also explicitly track the **10-parameter fixed-$D_c$ sub-case** $\theta_{-D_c} \in \mathbb{R}_{>0}^{10}$ when extracellular oxygen diffusivity $D_c$ is independently calibrated in cell-free medium.)

On the normalized radial coordinate $\xi = r / R(t) \in [0, 1]$ ($N_r = 41$ nodes, $\Delta \xi = 0.025$), with confluent cell areal density
$$\rho_{\text{cell}} = \frac{2}{\sqrt{3}\, r_{\text{eq}}^2} \approx 942.612684 \quad (r_{\text{eq}} = 0.035,\; \text{matching `pde.py` and `verification\_summary.json`}),$$
the coupled macro-dynamics evolve according to:

1. **Nutrient Reaction–Diffusion PDE** ($c(R(t), t) = c_{\text{ext}}(t)$, $\partial_r c(0, t) = 0$):
   $$\sigma_{\text{dyn}} \partial_t c = D_c \frac{1}{r} \partial_r (r \partial_r c) - \rho_{\text{cell}}\, w(\xi, t)\, \frac{V_{\max}^{\text{eff}}(h_{\text{mem}})\, c}{K_m + c},$$
   where $\sigma_{\text{dyn}} = 0$ in the quasi-steady elliptic regime (`P1_normoxia`, `P2_hypoxia`) and $\sigma_{\text{dyn}} = 1$ in the dynamic parabolic regime (`P3_pulsed`, `P4_wedge_cut`), with $V_{\max}^{\text{eff}} = V_{\max}(1 - 0.18 \tanh(h_{\text{mem}}))$.
2. **Smooth 3-Zone Phenotypic Gates ($\beta_{\text{gate}} = 18.0$):**
   $$g_{\text{prol}}(c) = \sigma\!\big(\beta_{\text{gate}}(c - c_{\text{quiesc}})\big), \qquad g_{\text{necr}}(c) = \sigma\!\big(\beta_{\text{gate}}(c_{\text{necr}} - c)\big)\, q_{\text{cut}}\!\left(\frac{c_{\text{necr}} + \Delta_{\text{cut}} - c}{\Delta_{\text{cut}}}\right),$$
   where $q_{\text{cut}}(u) = u^3(10 - 15u + 6u^2)$ on $[0, 1]$ is a $C^2$-smooth quintic step vanishing identically for $c \ge c_{\text{necr}} + \Delta_{\text{cut}}$ ($\Delta_{\text{cut}} = 0.35$).
3. **Surprise-Gated Hysteresis ODE:**
   $$S_t = g_{\text{gain}} \max\!\big(0,\; \bar{c}_W - c - \varepsilon_{\text{surp}}\big)^3, \qquad h_{\text{mem}}(t + \Delta t) = (1 - \Delta t \lambda_{\text{hyst}}) h_{\text{mem}}(t) + \Delta t \alpha_{\text{hyst}} S_t,$$
   with drift-safe dead-zone $\varepsilon_{\text{surp}} = 0.12$ ($S_t \equiv 0$ identically in `P1`, `P2`, `P4`; $S_t > 0$ only during `P3_pulsed`), modulating $r_{\text{prol}}^{\text{eff}} = r_{\text{prol}} g_{\text{prol}}(1 + 0.35\tanh h_{\text{mem}})$ and $r_{\text{death}}^{\text{eff}} = r_{\text{death}} g_{\text{necr}}(1 + 0.45\tanh h_{\text{mem}})$ (plus basal apoptosis $r_{\text{apop}} = 0.05\, r_{\text{death}}$).
4. **Greenspan Incompressible Viable Fraction $w(\xi, t)$ & Radius $R(t)$:**
   Defining local volumetric net source $s_{\text{vol}}(\xi) = (r_{\text{prol}}^{\text{eff}} - r_{\text{apop}}) w - \lambda_{\text{clr}} (1 - w)$ and radial flux $I(\xi) = \int_0^\xi \xi' s_{\text{vol}}(\xi')\,d\xi'$, global radial growth and relative advection $v_{\text{rel}}/R = I(\xi)/\xi - \xi I(1)$ obey:
   $$\frac{\dot{R}}{R} = I(1) = \int_0^1 \xi\, s_{\text{vol}}(\xi)\,d\xi, \qquad \partial_t w + \frac{v_{\text{rel}}}{R} \partial_\xi w = (1 - w)(r_{\text{prol}}^{\text{eff}} - r_{\text{apop}})w - r_{\text{death}}^{\text{eff}} w + \lambda_{\text{clr}} w(1 - w) + \nu_\xi \partial_\xi^2 w.$$
5. **Symmetry-Broken Angular Gap Closure (`P4_wedge_cut`):** Excising a $1/3$ wedge ($\theta \in [-\pi/3, \pi/3]$) creates an open angular gap $\phi_{\text{gap}}(t) \in [0, 1]$ evolving via
   $$\frac{d\phi_{\text{gap}}}{dt} = -\big(\chi \|\nabla c\|_{\text{edge}}(t) + k_{\text{prol}} r_{\text{prol}}^{\text{edge}}(t)\big)\phi_{\text{gap}}(t), \qquad k_{\text{prol}} = 0.25.$$

Concatenating normalized $O(1)$ macroscopic observables $\big\{R(t)/L_{\text{ref}},\, R_{\text{inhib}}(t)/L_{\text{ref}},\, R_{\text{necr}}(t)/L_{\text{ref}},\, \boldsymbol{\rho}_{\text{prol}},\, \boldsymbol{\rho}_{\text{quiesc}},\, \boldsymbol{\rho}_{\text{necr}},\, \phi_{\text{gap}}(t)\big\}$ over a protocol suite $\mathcal{P}$ defines the deterministic forward map $\mathcal{F}_{\mathcal{P}}(\theta) \in \mathbb{R}^{M_{\text{obs}}}$.

### 3.2 Normalized Log-Parameter Jacobian and Fisher Information Matrix (FIM)

Because biophysical parameters span three orders of magnitude ($V_{\max} = 3.6 \times 10^{-3}$ vs. $\alpha_{\text{hyst}} = 0.80$), we work in dimensionless log-coordinates $\eta = \log \theta \in \mathbb{R}^{11}$ so that a unit perturbation $\delta \eta_j$ represents an equal relative (fractional) perturbation $\delta \theta_j / \theta_j$:

**Definition 3.1 (Normalized Elasticity Jacobian & FIM).**
$$J_{\log}(\theta) := \frac{\partial \mathcal{F}_{\mathcal{P}}(\theta)}{\partial \log \theta} = \left[\theta_1 \frac{\partial \mathcal{F}_{\mathcal{P}}}{\partial \theta_1},\; \dots,\; \theta_{11} \frac{\partial \mathcal{F}_{\mathcal{P}}}{\partial \theta_{11}}\right] \in \mathbb{R}^{M_{\text{obs}} \times d_\theta}.$$
Under additive zero-mean Gaussian observation noise $\mathbf{y} = \mathcal{F}_{\mathcal{P}}(\theta) + \boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \Sigma)$ (with unit-normalized $\Sigma = \sigma_{\text{obs}}^2 I$), the log-parameter Fisher Information Matrix is
$$\mathcal{I}_{\log}(\theta) = \frac{1}{\sigma_{\text{obs}}^2} J_{\log}(\theta)^\top J_{\log}(\theta) \in \mathbb{R}^{d_\theta \times d_\theta}.$$
Let $J_{\log} = U \operatorname{diag}(\sigma_1, \dots, \sigma_{d_\theta}) V^\top$ be its SVD. The eigenvalues of the unit-noise FIM are $\lambda_k(\mathcal{I}_{\log}) = \sigma_k^2$, the parameter vector is **locally structurally identifiable** at $\theta$ if and only if $\operatorname{rank}(J_{\log}) = d_\theta \iff \mathcal{I}_{\log} \succ 0$, and the right singular vectors spanning $\ker(J_{\log}) = \{v \in \mathbb{R}^{d_\theta} : J_{\log} v = 0\}$ are the **exact infinitesimal Lie/gauge symmetries** of $\mathcal{F}_{\mathcal{P}}$.

### 3.3 Analytical Derivation of the Four Structural Gauge Symmetries

Under incomplete macroscopic experimental protocols, $\mathcal{F}_{\mathcal{P}}$ exhibits **four distinct structural gauge symmetries** ($\mathcal{G}_1\text{--}\mathcal{G}_4$):

1. **$\mathcal{G}_1$ — Consumption–Diffusion–Saturation Lie Scaling Gauge:**
   In any quasi-steady protocol ($\sigma_{\text{dyn}} = 0$, e.g., `P1_normoxia` and `P2_hypoxia`), the nutrient profile satisfies
   $$0 = D_c \nabla^2 c - \rho_{\text{cell}} w \frac{V_{\max} c}{K_m + c} \iff 0 = \nabla^2 c - \left(\frac{\rho_{\text{cell}} V_{\max}}{D_c}\right) w \frac{c}{K_m + c}.$$
   Consequently, the 1-parameter Lie group scaling
   $$(D_c, V_{\max}) \longmapsto (e^s D_c,\; e^s V_{\max}) \quad (s \in \mathbb{R})$$
   leaves $c(\xi, t)$ **invariant to machine precision** across all quasi-steady protocols! Its exact normalized tangent vector in $\log \theta$ coordinates is
   $$v_{\mathcal{G}_1} = \frac{1}{\sqrt{2}}\big(\mathbf{e}_{D_c} + \mathbf{e}_{V_{\max}}\big) = \frac{1}{\sqrt{2}}(1, 1, 0, \dots, 0)^\top \in \ker(J_{\text{quasi-steady}}).$$
   Moreover, in the **unsaturated normoxic sub-regime** ($c \gg K_m$ or $c \ll K_m$), sensitivity to $K_m$ collapses or trades off with $V_{\max}$: when $c \ll K_m$, $\frac{V_{\max} c}{K_m + c} \approx \frac{V_{\max}}{K_m} c$, generating a second approximate scaling $(V_{\max}, K_m) \mapsto (e^s V_{\max}, e^s K_m)$; when $c \gg K_m$ (`P1_normoxia`, $c_{\min} = 0.714 \gg K_m = 0.15$), $\frac{c}{K_m + c} \approx 1 - \frac{K_m}{c}$ varies little across space, making $K_m$ strongly collinear with $V_{\max}/D_c$.

2. **$\mathcal{G}_2$ — Proliferation–Death–Clearance Steady-Radius & Unexcited-Core Gauge:**
   In a single normoxic seed growth experiment (`P1_normoxia`, $R_0 = 0.075 \to R_{\text{final}} = 0.1002$, $c_{\min} = 0.7143 > c_{\text{necr}} + \Delta_{\text{cut}} = 0.63$), the necrotic gate vanishes identically ($g_{\text{necr}} \equiv 0$) and debris never forms ($w \equiv 1, d_{\max} = 0$). Hence:
   - $\mathbf{e}_{c_{\text{necr}}}, \mathbf{e}_{\lambda_{\text{clr}}} \in \ker(J_{R1})$ identically (exact zero sensitivity);
   - Volume expansion $\dot{R}/R = \int_0^1 \xi (r_{\text{prol}} g_{\text{prol}} - 0.05\, r_{\text{death}})\, d\xi$ depends on $(r_{\text{prol}}, r_{\text{death}})$ only through the **single scalar net growth rate** $r_{\text{net}} = \bar{g}_{\text{prol}} r_{\text{prol}} - 0.05\, r_{\text{death}}$, yielding an additional rank deficiency whenever $g_{\text{prol}}$ varies weakly across the normoxic spheroid;
   - Even once necrosis forms in a single stationary boundary $O_2$ level, steady-state Greenspan radius $R_\infty$ satisfies $\int_0^1 \xi [(r_{\text{prol}}^{\text{eff}} - r_{\text{apop}})w - \lambda_{\text{clr}}(1 - w)]\,d\xi = 0$, pinning only the ratio of rim growth to core clearance $\lambda_{\text{clr}}$ rather than $(r_{\text{prol}}, r_{\text{death}}, \lambda_{\text{clr}})$ individually.

3. **$\mathcal{G}_3$ — Radial-Symmetry Chemotaxis Gauge:**
   Under $O(2)$-symmetric radial spheroid growth (`P1_normoxia`, `P2_hypoxia`, `P3_pulsed`), cell density and mechanics are purely radial ($\partial_\theta \equiv 0$). In the incompressible Greenspan continuum limit ($w + d = 1$), internal radial chemotactic drift $\chi \partial_r c$ is absorbed by the radial mechanical pressure enforcing constant packing $\rho_{\text{cell}}$, while the outer radius $R(t)$ is governed strictly by mass balance $\dot{R}/R = I(1)$. Thus
   $$\frac{\partial \mathcal{F}_{\text{rad}}}{\partial \log \chi} \equiv \mathbf{0} \implies \mathbf{e}_\chi = (0, \dots, 0, 1, 0, 0)^\top \in \ker(J_{\{P1, P2, P3\}}).$$

4. **$\mathcal{G}_4$ — Constant-Environment Hysteresis Gauge:**
   For any stationary boundary protocol ($c_{\text{ext}}(t) \equiv c_0$ with slow quasi-steady growth drift $|\bar{c}_W - c| < \varepsilon_{\text{surp}}$), the thresholded surprise signal vanishes identically ($S_t \equiv 0$). Consequently $h_{\text{mem}}(t) \equiv 0$ throughout the entire trajectory, so both hysteresis gain and decay decouple from all observables:
   $$\frac{\partial \mathcal{F}_{\text{const}}}{\partial \log \alpha_{\text{hyst}}} \equiv \mathbf{0}, \qquad \frac{\partial \mathcal{F}_{\text{const}}}{\partial \log \lambda_{\text{hyst}}} \equiv \mathbf{0} \implies \operatorname{span}\{\mathbf{e}_{\alpha_{\text{hyst}}}, \mathbf{e}_{\lambda_{\text{hyst}}}\} \subset \ker(J_{\{P1, P2, P4\}}).$$

---

## 4. Minimal Sufficient Experimental Perturbation Set (Theorem 4.1)

We now prove that a **four-protocol Minimal Sufficient Experimental Perturbation Set**
$$\mathcal{P}_{\min} = \big\{\text{P1\_normoxia},\; \text{P2\_hypoxia},\; \text{P3\_pulsed},\; \text{P4\_wedge\_cut}\big\}$$
progressively annihilates every gauge in $\ker(\mathcal{I}_{\log})$ and achieves full parameter identifiability.

**Theorem 4.1 (Collapse of Gauge Nullspace under $\mathcal{P}_{\min}$).**
*Let $\theta \in \mathbb{R}_{>0}^{11}$ be a regular interior biophysical parameter point with $0 < c_{\text{necr}} < c_{\text{quiesc}} < c_{\text{ext}}^{(1)}$ such that `P1_normoxia` remains sub-necrotic while `P2_hypoxia` and `P3_pulsed` cross both $c_{\text{quiesc}}$ and $c_{\text{necr}}$. Consider the nested protocol regimes:*
$$R_1 = \{\text{P1}\},\quad R_2 = \{\text{P1}, \text{P2}\},\quad R_3 = \{\text{P1}, \text{P2}, \text{P3}\},\quad R_4 = \{\text{P1}, \text{P2}, \text{P3}, \text{P4}\}.$$
*Then:*
1. **$R_1$ (Single Normoxia, $c_{\text{ext}} = 1.0$, quasi-steady):** $\operatorname{rank}(J_{R1}) \le 6 < 11$ (numerical rank **$5$**, nullity **$6$**). The nullspace contains $\mathbf{e}_{c_{\text{necr}}}, \mathbf{e}_{\lambda_{\text{clr}}}, \mathbf{e}_\chi, \mathbf{e}_{\alpha_{\text{hyst}}}, \mathbf{e}_{\lambda_{\text{hyst}}}$, and $v_{\mathcal{G}_1} = \frac{1}{\sqrt{2}}(\mathbf{e}_{D_c} + \mathbf{e}_{V_{\max}})$ (verified projection norm `0.999999999871`).
2. **$R_2$ (Two Boundary $O_2$ Levels: $c_{\text{ext}}^{(1)} = 1.0$, $c_{\text{ext}}^{(2)} = 0.45$, quasi-steady):** Deep hypoxia ($c_{\min} = 0.0686 < c_{\text{necr}} = 0.28$) activates the necrotic core ($d_{\max} = 0.5881$), pins $c_{\text{quiesc}}, c_{\text{necr}}, K_m$ via Michaelis–Menten curvature across $c \in [0.069, 1.0]$, and separates $(r_{\text{prol}}, r_{\text{death}}, \lambda_{\text{clr}})$ via distinct zone volume fractions. The rank jumps to $\operatorname{rank}(J_{R2}) = \mathbf{7}$ (nullity **$4$**), leaving strictly the four-dimensional structural gauge nullspace
   $$\ker(J_{R2}) = \operatorname{span}\!\big\{v_{\mathcal{G}_1},\; \mathbf{e}_\chi,\; \mathbf{e}_{\alpha_{\text{hyst}}},\; \mathbf{e}_{\lambda_{\text{hyst}}}\big\}$$
   (verified `lie_DV_projection_norm = 0.9999999999999986`, `chi_projection_norm = 1.0`).
3. **$R_3$ ($+$ Pulsed Hypoxia Schedule, $c_{\text{ext}}(t) \in \{1.0, 0.35\}$, parabolic):** Rapid boundary steps induce $\partial_t c \neq 0$ over the diffusion timescale $\tau_{\text{diff}} \sim R^2 / D_c$, breaking the $(D_c, V_{\max})$ Lie scaling ($\mathcal{G}_1$) because $(e^s D_c, e^s V_{\max})$ rescales the relaxation rate of $\partial_t c$ by $e^s$. Simultaneously, rapid drops generate $\max S_t = 2.24 > 0$, exciting $h_{\text{mem}}(t)$ across two pulse/recovery cycles and breaking $(\alpha_{\text{hyst}}, \lambda_{\text{hyst}})$ ($\mathcal{G}_4$). Thus $\operatorname{rank}(J_{R3}) = \mathbf{10}$ (nullity **$1$**) with unique null vector $\ker(J_{R3}) = \operatorname{span}\{\mathbf{e}_\chi\}$ (verified $|v_{\text{null}}[\chi]| = 0.9999999999999999$).
4. **$R_4$ ($+$ 1/3 Surgical Wedge-Cut Perturbation):** Excising $\theta \in [-\pi/3, \pi/3]$ breaks $O(2)$ rotational symmetry. The wound-edge gradient $\|\nabla c\|_{\text{edge}}(t)$ drives angular gap closure $\dot{\phi}_{\text{gap}}/\phi_{\text{gap}} = -(\chi \|\nabla c\|_{\text{edge}} + k_{\text{prol}} r_{\text{prol}}^{\text{edge}})$, giving $\partial \phi_{\text{gap}}(t) / \partial \log \chi < 0$ linearly independent of all radial observables. Thus $\operatorname{rank}(J_{R4}) = \mathbf{11} = d_\theta$ (**full column rank**, nullity $0$), $\mathcal{I}_{\log, R4} \succ 0$, and $\kappa(J_{R4}) = \mathbf{394.868} < 10^5$.

**Proof.**
1. *Step $R_1$:* By $\mathcal{G}_1, \mathcal{G}_3, \mathcal{G}_4$ and $c_{\min} > c_{\text{necr}} + \Delta_{\text{cut}}$, the five basis vectors $\mathbf{e}_{c_{\text{necr}}}, \mathbf{e}_{\lambda_{\text{clr}}}, \mathbf{e}_\chi, \mathbf{e}_{\alpha_{\text{hyst}}}, \mathbf{e}_{\lambda_{\text{hyst}}}$ plus $v_{\mathcal{G}_1}$ all lie in $\ker(J_{R1})$, giving $\operatorname{nullity}(J_{R1}) \ge 6$ and $\operatorname{rank}(J_{R1}) \le 5$ (or $\le 6$ if $c$ nears $\Delta_{\text{cut}}$).
2. *Step $R_2$:* Because `P1` and `P2` are both quasi-steady elliptic with $S_t \equiv 0$ and $O(2)$ radial symmetry, $\{v_{\mathcal{G}_1}, \mathbf{e}_\chi, \mathbf{e}_{\alpha_{\text{hyst}}}, \mathbf{e}_{\lambda_{\text{hyst}}}\} \subset \ker(J_{R2})$ automatically, bounding $\operatorname{rank}(J_{R2}) \le 7$. Conversely, the two boundary levels $c_{\text{ext}}^{(1)} = 1.0$ and $c_{\text{ext}}^{(2)} = 0.45$ probe two distinct nonlinear segments of $\frac{c}{K_m + c}$ (separating $K_m$ from $V_{\max}/D_c$), excite $g_{\text{necr}} > 0$ (`d_max = 0.5881` in `P2`, separating $c_{\text{necr}}$ and $\lambda_{\text{clr}}$), and shift the proliferating-to-quiescent-to-necrotic radial shell ratios between `P1` ($w_{\min} = 1.0$) and `P2` ($w_{\min} = 0.4119$), giving three independent equations for $(r_{\text{prol}}, r_{\text{death}}, \lambda_{\text{clr}})$ and two threshold shifts for $(c_{\text{quiesc}}, c_{\text{necr}})$. Thus the remaining 7 parameters are linearly independent and $\operatorname{rank}(J_{R2}) = 7$.
3. *Step $R_3$:* Under `P3_pulsed`, the parabolic operator $\partial_t c = D_c \nabla^2 c - \rho_{\text{cell}} w \frac{V_{\max} c}{K_m + c}$ under $(D_c, V_{\max}) \mapsto (e^s D_c, e^s V_{\max})$ gives $\partial_t c(s) \neq \partial_t c(0)$ immediately after every step change in $c_{\text{ext}}(t)$, so $J_{R3} v_{\mathcal{G}_1} \neq \mathbf{0}$. Moreover, the first hypoxic drop at $t = 6$ activates $S_t > 0$, producing $h_{\text{mem}}(t) \approx \alpha_{\text{hyst}} \Delta t \sum_{k \le t} (1 - \Delta t \lambda_{\text{hyst}})^{t-k} S_k$. Because $h_{\text{mem}}$ is sampled both during the shock ($t \in [6, 11]$) and across the normoxic recovery + second shock ($t \in [12, 23]$), the initial slope ($\propto \alpha_{\text{hyst}}$) and inter-pulse exponential decay ($\propto e^{-\lambda_{\text{hyst}} \Delta t_{\text{gap}}}$) are linearly independent, collapsing $\operatorname{span}\{\mathbf{e}_{\alpha_{\text{hyst}}}, \mathbf{e}_{\lambda_{\text{hyst}}}\}$. Only $\mathbf{e}_\chi$ remains in $\ker(J_{R3})$, proving $\operatorname{rank}(J_{R3}) = 10$.
4. *Step $R_4$:* `P4_wedge_cut` appends the block $J_{\text{gap}} = \frac{\partial \boldsymbol{\phi}_{\text{gap}}}{\partial \log \theta}$, whose first $8$ and last $2$ columns are bounded, while column $\chi$ equals
   $$\frac{\partial \phi_{\text{gap}}(t)}{\partial \log \chi} = -\chi \phi_{\text{gap}}(t) \int_0^t \|\nabla c\|_{\text{edge}}(\tau)\,d\tau < 0 \quad (t > 0)$$
   since $\|\nabla c\|_{\text{edge}} > 0$ at the normoxic boundary. Because $\mathbf{e}_\chi$ has zero projection onto $J_{R3}$ ($J_{R3} \mathbf{e}_\chi = \mathbf{0}$) and strictly nonzero projection onto $J_{\text{gap}}$ ($J_{\text{gap}} \mathbf{e}_\chi \neq \mathbf{0}$), appending `P4_wedge_cut` increases the column rank by exactly $1$: $\operatorname{rank}(J_{R4}) = 10 + 1 = 11$. $\blacksquare$

**Fixed-$D_c$ Diagnostic ($d_\theta = 10$):** When oxygen diffusivity $D_c$ in medium is known a priori, $\mathcal{G}_1$ disappears from the active parameter space, giving exact progression $\operatorname{rank}(J_{R1,\text{fixed }D_c}) = 5 \to \operatorname{rank}(J_{R2,\text{fixed }D_c}) = 7 \to \operatorname{rank}(J_{R3,\text{fixed }D_c}) = 9 \to \operatorname{rank}(J_{R4,\text{fixed }D_c}) = 10$ with $\kappa(J_{R4,\text{fixed }D_c}) = 344.641$.

### 4.1 Cramér–Rao Bounds & Critical Necrotic Radius Threshold ($R_{\text{train}} > R_{\text{crit}}$)

By the Cramér–Rao inequality for any unbiased estimator $\widehat{\log \theta}$ from observations corrupted by noise variance $\sigma_{\text{obs}}^2$:
$$\operatorname{Cov}(\widehat{\log \theta}) \succeq \mathcal{I}_{\log}(\theta)^{-1} = \sigma_{\text{obs}}^2 \big(J_{\log}^\top J_{\log}\big)^{-1} = \sigma_{\text{obs}}^2 \sum_{k=1}^{11} \frac{1}{\sigma_k^2} v_k v_k^\top.$$
Even under full rank (`R4`), parameter precision is governed by the smallest singular value $\sigma_{11} = 0.011017$ (relative standard error amplification $\sigma_{\text{obs}} / \sigma_{11} \approx 90.77\, \sigma_{\text{obs}}$ along the stiffest/softest hysteresis/Michaelis mode), whereas poorly excited regimes inflate uncertainty exponentially:

**Proposition 4.1 (Critical Necrotic Radius Condition).** *Consider a radially symmetric $d$-dimensional spheroid ($d \in \{2, 3\}$) of training radius $R_{\text{train}}$ with confluent density $\rho_{\text{cell}}$ and quasi-steady oxygen profile $c(r)$ satisfying $c(R_{\text{train}}) = c_{\text{ext}}$.*
1. *(Asymptotic Quadratic-Depletion Approximation)* Approximating consumption near the rim by $f(c_{\text{ext}}) = \frac{c_{\text{ext}}}{K_m + c_{\text{ext}}}$, the central oxygen drop is $\Delta c \approx \frac{\rho_{\text{cell}} V_{\max} f(c_{\text{ext}})}{2 d D_c} R_{\text{train}}^2$, yielding the critical radius to excite necrosis ($c(0) < c_{\text{necr}}$):
   $$R_{\text{train}} > R_{\text{crit}}^{\text{quad}} := \sqrt{\frac{2 d\, D_c (c_{\text{ext}} - c_{\text{necr}})}{\rho_{\text{cell}} V_{\max}\, f(c_{\text{ext}})}}.$$
2. *(Exact 2D Linearized Modified-Bessel Regime)* In the small-concentration regime $c \ll K_m$ ($d = 2$) with characteristic diffusion length $\ell_c := \sqrt{\frac{D_c K_m}{\rho_{\text{cell}} V_{\max}}}$, the exact solution is $c(r) = c_{\text{ext}} \frac{I_0(r/\ell_c)}{I_0(R_{\text{train}}/\ell_c)}$, so necrosis ($c(0) < c_{\text{necr}}$) occurs if and only if
   $$I_0\!\left(\frac{R_{\text{train}}}{\ell_c}\right) > \frac{c_{\text{ext}}}{c_{\text{necr}}},$$
   where $I_0$ is the modified Bessel function of the first kind of order zero.

*Practical Implication:* For `DEFAULT_THETA` ($D_c = 0.025, V_{\max} = 0.0036, K_m = 0.15, \rho_{\text{cell}} \approx 942.6127$), the characteristic diffusion length is $\ell_c \approx 0.03324$. Under normoxia ($c_{\text{ext}} = 1.0, c_{\text{necr}} = 0.28$), the linearized Bessel threshold $I_0(R/\ell_c) > 1.0 / 0.28 \approx 3.5714$ gives $R_{\text{train}} / \ell_c > 2.6066 \implies R_{\text{crit}}^{\text{lin}} \approx 0.08665$, while the upper-bounding quadratic-depletion formula ($d=2$) gives $R_{\text{crit}}^{\text{quad}} \approx 0.15621$; solving the exact nonlinear Michaelis–Menten elliptic BVP across `P1_normoxia` ($R_0 = 0.075 \to R_{\text{final}} = 0.10018$) yields $c_{\min} = 0.7143 > c_{\text{necr}}$ (core unexcited). By contrast, under `P2_hypoxia` ($c_{\text{ext}} = 0.45$), $R_{\text{crit}}^{\text{quad}} \approx 0.0817 < R_{\text{final}} = 0.15202$, driving $c_{\min} = 0.0686 \ll c_{\text{necr}}$ and strongly exciting necrosis ($d_{\max} = 0.5881$). Whenever $R_{\text{train}}$ stays below the nonlinear critical radius across all training conditions, $\sigma_{\min}(J_{\log}) \to 0$ across the $C^2$ necrotic cutoff, rendering $(c_{\text{necr}}, \lambda_{\text{clr}}, r_{\text{death}})$ practically non-identifiable despite formal multi-condition diversity.

---

## 5. Feasibility Verdict for `TAN-Cell` ($P \lesssim 10^3$) Zero-Shot Extrapolation ($10^5\text{--}10^6$ Cells)

### 5.1 Feasibility Verdict Matrix

| Architecture | Params $P$ | Expressivity (Zoning + Hysteresis) | Inverse Identifiability (from Macro Observables) | Zero-Shot $10^5\text{--}10^6$ Cell Extrapolation Verdict | Failure / Success Mechanism |
|---|---|---|---|---|---|
| **`M0MarkovMLP`** | `588` | **FAILS** (Theorem 2.2A: $\Delta y_T \equiv 0$ on acute vs. adapted collisions) | Over-constrained / biased | **INFEASIBLE** | Cannot represent hypoxic/drug hysteresis or hormetic conditioning; collapses pulsed adaptation into memoryless death/survival curves. |
| **`M2NoMetricTAN`** | `578` | **FAILS** (Theorem 2.1A: $0.0\%$ intermediate band-pass hit rate on single-head scalar dot-product) | Biased / structurally misspecified | **INFEASIBLE (for intermediate zoning/hormesis)** | Linear/monotone scalar dot-product routing cannot natively isolate the intermediate $k_* = 0.45$ hormetic shell without multi-head opponent cancellation. |
| **`M1OverparamMLP`** | `68,360` | Universally expressive in-distribution | **UNIDENTIFIABLE** ($P \gg \operatorname{rank}(\mathcal{I}_{\text{macro}})$) | **INFEASIBLE (Adversarial Reward Hacking & Blowup)** | Massive unconstrained nullspace allows optimizer reward hacking on short horizons ($T=6$), negative $V_{\max}$ (mass-creation violation), and unbounded $z_{t+\Delta t} = z_t + \Delta t\,\text{MLP}$ divergence at large $N$ or OOD dosing. |
| **`M3TANCell`** | **`578`** | **SUFFICIENT** (Theorems 2.1B & 2.2B: 1D metric band-pass + $d_z=4, W=5$ conditional memory) | **CONDITIONALLY IDENTIFIABLE** (Theorem 4.1 under $\mathcal{P}_{\min}$) | **CONDITIONALLY FEASIBLE** | Expressivity–Identifiability Sweet Spot: minimal parameters match macro-identifiable degrees of freedom while physics locks + $-\Lambda z$ dissipation guarantee BIBO stability at $10^5\text{--}10^6$ cells. |

### 5.2 Rigorous Sufficiency Conditions for $10^5\text{--}10^6$ Zero-Shot Extrapolation

Zero-shot extrapolation of a macro-trained `M3TANCell` ($P = 578$) from $N_{\text{train}} \sim 10^2\text{--}10^3$ cells to $N_{\text{test}} \sim 10^5\text{--}10^6$ cells is **mathematically guaranteed (within the 2D continuum PDE–mechanics class)** when the following four conditions hold simultaneously:

1. **Identifiability Span ($\mathcal{P}_{\min}$):** The training curriculum excites all four structural modes of Theorem 4.1—at least two boundary nutrient levels (`P1` + `P2`), dynamic pulsed hypoxia/drug schedules (`P3`), and symmetry-breaking geometry (`P4` or asymmetric spatial boundary flux)—collapsing all gauges $\mathcal{G}_1\text{--}\mathcal{G}_4$.
2. **All-Zone Excitation ($R_{\text{train}} > R_{\text{crit}}$):** At least part of the training set exceeds the critical necrotic radius (Proposition 4.1) so all three zones (proliferating rim, quiescent/hormetic shell, necrotic core) appear with high signal-to-noise ratio ($\sigma_{\min}(J_{\log}) \gg \sigma_{\text{obs}}$).
3. **Intensive & Translation-/$N$-Invariant Cellular Coupling:** `M3TANCell` consumes strictly local intensive fields $\mathbf{u}_i = [c, p, \rho_{\text{loc}}, \|\nabla c\|_2]^\top$ without global cell count $N$ or absolute coordinates $\mathbf{x}_i / L$, and the OOD test domain scales $(L, G)$ so that PDE grid spacing $\Delta x = \frac{2L}{G-1}$ matches training resolution (e.g., $\Delta x_{\text{train}} = 2/63 \approx 0.03175$, $\Delta x_{\text{test}} = 5/159 \approx 0.03145$ in `step2_generalization.py:117`). Under fixed $\Delta x$ and intensive local rules, the single-cell operator $f_\theta$ is exact-scale-invariant from $N = 180$ to $N = 10^6$.
4. **Dissipative BIBO Stability & Physics-Locked Caps:** Because $\lambda_k = 0.10 + \operatorname{softplus}(\tilde{\lambda}_k) \ge 0.10$ and $\phi_{\text{state}}$ is bounded in $[-1, 1]^{d_z}$ (ending in `Tanh`), the latent state obeys the exact $N$-independent invariant box bound
   $$\|z_i(t)\|_\infty \le \max_k \frac{\alpha_{z,k}}{\lambda_k} \le 10 \max_k \alpha_{z,k} < \infty \quad \forall t \ge 0,\; \forall N,$$
   while hard sigmoid/tanh readout locks prevent negative consumption ($V_{\max} \ge 0$), negative growth/death, or super-physical chemotaxis under arbitrarily large OOD tissue gradients.

### 5.3 Hard Mathematical Limits (Where Zero-Shot Extrapolation Is Provably Impossible)

To maintain strict scientific precision, macroscopic training of `M3TANCell` **cannot** overcome four fundamental mathematical barriers:

1. **Diffeomorphism Non-Uniqueness of Latent Coordinates $z \in \mathbb{R}^4$:** Even when all macroscopic observables $\mathcal{O}$ uniquely identify the input–output operator $(\mathbf{u}_{\le t}) \mapsto \mathbf{y}_t$, any smooth invertible state-space transformation $\tilde{z} = \Phi(z)$ (e.g., orthogonal rotation or monotone rescaling coupled with inverse readout reparameterization) leaves the macroscopic forward map $\mathcal{F}$ invariant. Thus `M3TANCell`'s internal coordinates $z_1, \dots, z_4$ are identifiable **only up to smooth diffeomorphism**, never as unique biochemical concentrations (`hif`, `stress`, `hormesis`, `rec`) without intracellular microscopic measurements.
2. **Dimensional Geometric Crossover (2D $1/r$ vs. 3D $1/r^2$):** A `TAN-Cell` trained on 2D monolayer/disk observables learns local rules $f_\theta(\mathbf{u}_i)$, which generalize across 2D tissue sizes ($10^2 \to 10^6$ cells), **not** the macroscopic 2D-to-3D geometric factor in the diffusion operator ($\nabla_{2\text{D}}^2 c = \partial_r^2 c + \frac{1}{r}\partial_r c$ vs. $\nabla_{3\text{D}}^2 c = \partial_r^2 c + \frac{2}{r}\partial_r c$, shifting $R_{\text{crit}}^{\text{quad}}$ by $\sqrt{3/2}$) unless embedded inside a 3D PDE solver.
3. **Unexcited Nonlinear Regions Outside Training Convex Hull:** Any phenotypic regime never visited in $\mathbf{u}$-space during training (e.g., ultra-high OOD drug amplitude $p \gg p_{\text{train}}$ triggering unmodeled saturating Hill kinetics) cannot be extrapolated uniquely without prior functional-form constraints.
4. **Unmodeled Emergent Macro-Physics:** Phenomena absent from the training PDE/mechanics forward model—such as neo-angiogenesis, extracellular-matrix (ECM) viscoelastic stiffening, cell-cell phenotypic plasticity beyond $W$-step history, or stochastic clonal evolution—introduce new macroscopic state variables outside the identifiability closure of $f_\theta$.

---

## 6. Cross-Reference Table to Executable Verification (`scripts_t2/`)

Every numerical claim in this report was independently verified by running:
```powershell
python scripts_t2/verify_identifiability.py --out-json scripts_t2/verification_summary.json --check
```
All values below match `scripts_t2/verification_summary.json` verbatim (`seed = 20261225`, `runtime_seconds = 4.300113799981773`, `rho_cell = 942.6126843912256`, `svd_tol = 1e-06`).

### 6.1 Suite A: Protocol Summary & Macro-to-Micro FIM / Jacobian Rank Progression

**Protocol Excitation Summary (`suite_a.protocols`):**

| Protocol | `n_obs` | `R_final` | `c_min` | `max_surprise` | `w_min` | `d_max` | `phi_gap_final` |
|---|---|---|---|---|---|---|---|
| `P1_normoxia` | `93` | `0.10018130086383414` | `0.7142923995305706` | `0.0` | `1.0` | `0.0` | `1.0` |
| `P2_hypoxia` | `123` | `0.15201743945446716` | `0.06860451647802822` | `0.0` | `0.411856789755786` | `0.588143210244214` | `1.0` |
| `P3_pulsed` | `147` | `0.2055455799471804` | `0.029557371631725286` | `2.2399999999999984` | `0.42403157665225644` | `0.5759684233477436` | `1.0` |
| `P4_wedge_cut` | `17` | `0.235114706011719` | `0.11723442623301614` | `0.0` | `0.4954270074478177` | `0.5045729925521822` | `0.06680970660970709` |

**11-Parameter Normalized Jacobian & FIM Spectral Progression (`suite_a.regimes`):**

| Regime | `n_obs` | `rank` / `11` | `nullity` | `sigma_max` | `sigma_min` | `sigma_ratio` | `condition_number_J` | `condition_number_FIM` | Gauge Projection Diagnostics |
|---|---|---|---|---|---|---|---|---|---|
| `R1` | `93` | `5` | `6` | `1.587310724926885` | `0.0` | `0.0` | `Infinity` | `Infinity` | `lie_DV_projection_norm = 0.9999999998706299`, `chi_projection_norm = 1.0` |
| `R2` | `216` | `7` | `4` | `3.0847193774268273` | `0.0` | `0.0` | `Infinity` | `Infinity` | `lie_DV_projection_norm = 0.9999999999999986`, `chi_projection_norm = 1.0` |
| `R3` | `363` | `10` | `1` | `4.297227853723701` | `9.068664587720152e-20` | `2.1103522774250452e-20` | `4.738545363716024e+19` | `2.2453812163994625e+39` | `lie_DV_projection_norm = 1.5631350528930006e-17`, `unique_null_chi_abs = 0.9999999999999999` |
| `R4` | `380` | `11` | `0` | `4.350339177891629` | `0.01101719468525011` | `0.0025324909701844303` | `394.86814040927237` | `155920.84831027684` | Nullspace empty (`[]`) |

**Full Singular Value & FIM Eigenvalue Spectra for `R4` (`n_obs = 380, n_params = 11`):**
- `singular_values`: `[4.350339177891629, 3.733719029000887, 1.768530365376695, 1.5427003860031254, 1.3788747047068461, 0.7647252413284599, 0.10149559197929717, 0.08138695811654363, 0.0621432521564974, 0.03886116180810302, 0.01101719468525011]`
- `fim_eigenvalues`: `[18.925450962698818, 13.940657787523325, 3.1276996532594263, 2.379924480974192, 1.9012954512803921, 0.5848046947248712, 0.01030135519122797, 0.0066238369514640275, 0.003861783788586019, 0.0015101898970755648, 0.00012137857873270326]`

**10-Parameter Fixed-$D_c$ Diagnostic (`suite_a.fixed_Dc_regimes`):**

| Regime | `n_obs` | `rank` / `10` | `nullity` | `sigma_max` | `sigma_min` | `sigma_ratio` | `condition_number_J` | `condition_number_FIM` |
|---|---|---|---|---|---|---|---|---|
| `R1_fixed_Dc` | `93` | `5` | `5` | `1.4744813830764645` | `0.0` | `0.0` | `Infinity` | `Infinity` |
| `R2_fixed_Dc` | `216` | `7` | `3` | `2.934274078256755` | `0.0` | `0.0` | `Infinity` | `Infinity` |
| `R3_fixed_Dc` | `363` | `9` | `1` | `4.001212682188409` | `1.6337771522665176e-19` | `4.083204973180645e-20` | `2.4490565782717542e+19` | `5.997878123576153e+38` |
| `R4_fixed_Dc` | `380` | `10` | `0` | `4.011334670108263` | `0.011639175949252163` | `0.002901571897250356` | `344.64077934709786` | `118777.266788975` |

### 6.2 Suite B: Multicellular Zoning Band-Pass (`n_trials = 2000`, `min_key_gap = 0.1270628918385136`)

- **Intermediate Quiescent-Shell Unique Argmax Hit Rates (`suite_b.intermediate_hit_rates`):**
  - `PositiveScalar`: `0.0` ($0.0\%$)
  - `SignedScalar`: `0.0` ($0.0\%$)
  - `Metric1D`: `1.0` ($100.0\%$)
  - `Metric1D_jittered`: `1.0` ($100.0\%$)
- **Soft-Softmax Error Upper-Bound Verification (`suite_b.soft_softmax_bounds`):**

| Inverse Temperature $\gamma$ | `bound_satisfaction_rate` | `max_soft_error` | `mean_soft_error` | `max_analytical_bound` | `max_violation` |
|---|---|---|---|---|---|
| `10.0` (`gamma_10`) | `1.0` ($100.0\%$) | `0.3981728645414031` | `0.1055883460863244` | `0.5215342938402356` | `-0.00037249074720041575` |
| `25.0` (`gamma_25`) | `1.0` ($100.0\%$) | `0.2905730479691613` | `0.04287570992748376` | `0.44195431740515745` | `-0.00014410553219307406` |
| `50.0` (`gamma_50`) | `1.0` ($100.0\%$) | `0.2197860809870147` | `0.012476277652077377` | `0.3388596780345564` | `-2.1039636007504727e-06` |

### 6.3 Suite C: Natural State-Collision Pulsed Hysteresis (`n_histories = 20000`, `dt = 0.25`, `lambda_ode = 0.5`, `lambda_step = 0.875`)

| Model / Regime | Sample / Pair Count | Key Numerical Metrics (`suite_c`) |
|---|---|---|
| `M0_markov` | `n_probes = 2000` | `max_probe_output_diff = 0.0` |
| `1D_LIF` | `n_collision_pairs = 4000` | `max_abs_K_minus_lambda_step = 7.240141819409018e-11`, `mean_K = 0.8750000000000487`, `pct_K_gt_1 = 0.0` |
| `TAN_Cell` (`gate_closed`, $S_T = 0$) | `n_pairs = 4000` (`n_collision_pairs = 4000`) | `max_abs_K_minus_lambda_step = 6.494993431971352e-11`, `mean_K = 0.8750000000000042`, `pct_K_gt_1 = 0.0` |
| `TAN_Cell` (`gate_open`, $S_T > 0$) | `n_pairs = 3979` (`n_collision_pairs = 4000`) | `median_K = 544.4348600613895`, `mean_K = 1785.2011824894648`, `p90_K = 2794.9741989888093`, `pct_K_gt_10 = 98.49208343804976`, `pct_K_gt_1 = 99.87434028650415` |

### 6.4 Acceptance Gate Summary (`gates.all_passed = true`, `16/16` PASS)

`A1_R1_rank_le_6` (`rank(J_R1)=5`), `A2_R2_rank_eq_7` (`rank(J_R1)=5 < rank(J_R2)=7 == 7`), `A3_R3_rank_eq_10` (`rank(J_R2)=7 < rank(J_R3)=10 == 10`), `A4_R3_null_is_chi` (`|v_null[chi]|=1.000000`), `A5_R4_full_rank_11` (`rank(J_R4)=11`), `A6_R4_sigma_ratio` (`sigma_min/sigma_max=2.532e-03`), `A7_R4_cond_lt_1e5` (`kappa(J_R4)=394.868`), `A8_fixed_Dc_progression` (`fixed_Dc ranks: R2=7, R3=9, R4=10`), `B1_PositiveScalar_zero` (`hit=0.0000`), `B2_SignedScalar_zero` (`hit=0.0000`), `B3_Metric1D_exact_100pct` (`hit=1.0000`), `B4_Metric1D_soft_bound_100pct` (`all gammas 100.0% bound satisfaction`), `C1_M0_markov_zero_diff` (`max_diff=0.000e+00`), `C2_1D_LIF_contraction` (`max|K-lam|=7.240e-11, pct>1=0.00%`), `C3_TAN_gate_closed_contraction` (`n=4000, max|K-lam|=6.495e-11`), `C4_TAN_gate_open_amplification` (`n=3979, median_K=544.43, pct>10=98.49%`).
