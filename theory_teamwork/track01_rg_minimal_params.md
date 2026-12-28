# Track 1: Renormalization Group & Minimal Parameter Sufficiency for `TAN-Cell` Multicellular Tissue Simulation

**Document Status:** Publication-Grade Theoretical & Quantitative Verification Report (Track 1)  
**Target Architecture:** Shared-Weight `TAN-Cell` ($P \in [300, 1200]$, canonical $P = 560$) across $N_{\text{cells}} \sim 10^5\text{--}10^6$ spatial cellular agents  
**Frozen Experimental Reference Baseline:** `tan_verify_007d0b4` (`CURRENT_RESEARCH_STATE.md`, `snapshot/code/model/tan.py`, `P1A_FINAL_BASELINE_MANIFEST.md`, `THEORETICAL_PROPOSITION_1D_METRIC.md`, `P1B_FINAL_SCIENTIFIC_CLOSURE_REPORT.md`)  
**Parent Repository Architectural Reference:** `src/tan_tissue/models.py` (`M3TANCell`, $P = 578$)  
**Verification Suite:** `theory_teamwork/scripts_t1/run_all_t1.py` $\rightarrow$ `t1_results_summary.json` (Seed `20261225`, Status: `PASS`)

---

## Executive Feasibility Verdict & Prior TAN Baseline Grounding

### Executive Feasibility Verdict

1. **Multicellular Simulation Feasibility ($10^5\text{--}10^6$ Cells at $P \in [300, 1200]$): FEASIBLE (Conditioned on RG Slow-Manifold Criteria $\mathcal{C}_1\text{--}\mathcal{C}_4$).**  
   Simulating $N_{\text{cells}} = 10^5\text{--}10^6$ interacting spatial cells using a single shared-weight `TAN-Cell` micro-model with $P = 560$ parameters (viable sweep range $P \in [306, 891]$ across $22/30$ configurations inside $[300, 1200]$, and $P \in [320, 872]$ at canonical $K=4, M=4$) is mathematically sufficient for mesoscopic multicellular tissues governed by a spectral gap $\Delta_{\text{gap}} = \Lambda_{\text{fast}} / \Lambda_{\text{slow}} \gg 1$—specifically starting with Multicellular Tumor Spheroids (MCTS) and epithelial organoids ($K = 4$ phenotypes, $M = 4$ diffusible fields). Under temporal Renormalization Group (RG) coarse-graining, intracellular degrees of freedom ($N \sim 10^4\text{--}10^9$ molecular variables) collapse onto an intrinsic slow manifold of dimension $d_{\text{eff}} = \Theta(K + M_{\text{slow}}) \in [4, 16]$, while fast unresolved cascades enter the mesoscopic dynamics as an exponentially decaying Mori-Zwanzig (MZ) non-Markovian memory kernel.
2. **Insufficiency of 1st-Order Memoryless Markov Models: PROVED.**  
   Any 1st-order memoryless Markov Cellular Automaton / Neural Cellular Automaton ($\dot{\hat{\mathbf{z}}}_t = \Phi_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t)$) suffers an irreducible $L^2$ projection error floor $\operatorname{Tr}\operatorname{Cov}(\mathbf{M}_t + \boldsymbol{\eta}(t) \mid \mathbf{z}_t, \mathbf{u}_t) > 0$ and fails catastrophically under natural state collisions / hypoxia hysteresis, independent of parameter budget $P$.
3. **Anti-Reward-Hacking Biological Verifier Feasibility: FEASIBLE.**  
   Because `TAN-Cell` combines (i) RG-minimal shared weights ($P = 560$, preventing memorization of high-dimensional spurious gene-coexpression shortcuts), (ii) dissipative leaky integration ($\boldsymbol{\lambda} \in (0, 1)^{d_h}$), (iii) surprise-gated non-Markovian history routing, and (iv) hard biophysical conservation locks (Michaelis-Menten uptake saturation vanishing at $c_m \to 0^+$ and strictly signed secretion bounds), it cannot violate concentration positivity, fabricate infinite metabolic sinks, or overfit static single-cell snapshots. At $N_{\text{cells}} = 10^6$, a single shared parameter footprint of $560$ float32 scalars ($\approx 2.24\text{ KB}$) requires $\sim 10^9\text{ FLOPs/step}$—roughly $10^5\text{--}10^6\times$ cheaper than evaluating a $10^8\text{--}10^9$-parameter static virtual-cell foundation model per agent.

---

### Grounding in the Frozen TAN Baseline (`tan_verify_007d0b4`)

Every mechanism in `TAN-Cell` is anchored directly in the audited empirical and theoretical findings of the frozen TAN repository (`tan_verify_007d0b4`). None of the registered scope limits in `CURRENT_RESEARCH_STATE.md` are exceeded.

| Prior Baseline Component | Primary Source Artifact | Exact Verified Constants & Equations | Direct Implication for `TAN-Cell` |
|---|---|---|---|
| **TAN-I Core Neuron (`TANNeuronAblation`)** | `snapshot/code/model/tan.py`, `CURRENT_RESEARCH_STATE.md` §4 (A05) | Defaults: $W = 5$, $\lambda = 0.5$, $\theta = 0.5$, $W_q = 2.0$, $W_k = 1.0$, $W_v = 1.0$, $\beta = 1.0$, $\varepsilon = 0.0$. Window $H_t = (x_{t-W+1}, \dots, x_t)$ (zero-padded at onset); $\mu(H_t) = \frac{1}{W}\sum_{k=0}^{W-1} x_{t-k}$; asymmetric surprise $S_t = [x_t - \mu(H_t) - \varepsilon]_+$; $E_{t,i} = \beta W_q W_k S_t x_{t-i}$; $\alpha_{t,i} = \frac{\exp(E_{t,i})}{\sum_{j=0}^{W-1}\exp(E_{t,j}) + \delta_{\text{num}}}$ ($\delta_{\text{num}} = 10^{-9}$ in `tan.py` / `natural_collision.py`; max-subtracted softmax without offset in Sprint 4.2-B/C/D); $C_t = \sum_i \alpha_{t,i} V_{t-i}$; $A_t = \tanh(S_t) C_t$; $u_t = \lambda h_{t-1} + A_t$. | Establishes the three core primitives—sliding window $H_t$, rectified surprise gate $S_t$, and leaky accumulator $\lambda h_{t-1}$—plus the exact softmax normalization convention (`max`-subtracted without $\delta_{\text{num}}$ offset in multi-head routing). |
| **Natural State Collision** | `natural_collision.py`, `CURRENT_RESEARCH_STATE.md` §1 & §3 | Across $N = 160{,}000$ histories ($4$ stimulus families $\times 40{,}000$), $1{,}500$ collision pairs per model in subthreshold band $h_9 \in (0.05, 0.5)$ with $|h_9^A - h_9^B| < 10^{-4}$ under identical probe $x^* \sim U(0.5, 3.0)$: B1 LIF contracts identically at $K = \lambda = 0.5$, whereas B4 Full TAN diverges with continuous-branch expansion $K_{\text{mean}} = 20{,}465.86$, $K_{\text{median}} = 2{,}947.72$. | Proves rigorously that a 1D scalar membrane state $h_t$ is **not** Markov-sufficient; the augmented state $(h_t, H_t)$ retains trajectory memory. In `TAN-Cell`, $( \mathbf{h}_t, H_t )$ preserves hypoxic/metabolic hysteresis across colliding instantaneous cues $\mathbf{u}_t$. |
| **Scalar Kernel Order-Locking (Probe-2)** | `CURRENT_RESEARCH_STATE.md` §1 & §3, Paper 2 Theorem 5.1 | Positive scalar multiplicative kernel $s_i = c S_t k_i$ ($c S_t > 0$) preserves input key rank order for all positive queries: `FlipRate = 0.000`, `JSD = 0.0002`, permutation $p = 0.9201$ (`TERMINATED / AUDIT_FAILED`). | Rules out positive scalar dot-product attention for biological regime addressing; a cell could never switch attention from normoxia or necrosis to an intermediate hypoxic threshold. |
| **Phase P1-A: 1D Metric Compatibility** | `P1A_FINAL_BASELINE_MANIFEST.md`, `THEORETICAL_PROPOSITION_1D_METRIC.md` | Across $60{,}000$ trials ($420{,}000$ evaluations), `SignedScalarKernel` drops to $25.81\%$ both-routed accuracy on C2 ($N=3$) with **$0/6{,}705 = 0.00\%$ middle-key hits**. 1D metric compatibility $s_i(q) = -(q - k_i)^2$ achieves **$100.00\%$ both-routed accuracy** on C1 ($N=2$), C2 ($N=3$), and OOD C5/C6, and **$100.00\%$ middle-key hit rate** (identical hard argmax routing to 2D Vector-QK on $S^1$). Under soft attention ($\gamma \ge 0$, separation $\delta > 0$, $M_{\text{val}} = \max_{i\neq t}|v_i - v_t|$), readout leakage is bounded by $\|\hat{v}_{\text{soft}} - v_t\| \le M_{\text{val}} \frac{(N-1)e^{-\gamma\delta^2}}{1+(N-1)e^{-\gamma\delta^2}}$ (C2 noiseless soft add error: $0.4247$ vs Vector-QK $0.9463$). | Proves that 1D scalar metric distance $-(q - k)^2$ is sufficient for selective content addressing (including intermediate regimes) without $O(d^2)$ vector QK overhead, while "1D" refers strictly to the scalar content-address coordinate $k \in \mathbb{R}$. |
| **Phase P1-B: Dynamical Carrier & Spiking Readout Limits** | `P1B_FINAL_SCIENTIFIC_CLOSURE_REPORT.md` §5–§6 | Across $96{,}000$ episodes ($192{,}000$ role queries), single-unit continuous carrier `M1` failed baseline delivery floors ($2.75\%\text{--}2.90\%$ vs $80\%/40\%$; `FLOOR_LIMITED_COMPARISON`), and single-unit spiking decoders `M4_Count` / `M4_Latency` incurred unconditional $E_{\text{comp}} \ge 2.25$ ($2.4482$ / $2.2879$ at $N=2$; $2.5223$ / $2.2550$ at $N=3$; `DEMONSTRATED_CHANNEL_LIMITATION`). | Per P1-B §6, these findings establish **model-specific insufficiency** of the tested single-unit carrier and point-process decoders rather than a universal impossibility theorem; constructively, they **motivate** equipping `TAN-Cell` with a **multi-channel continuous state vector** $\mathbf{h}_t \in \mathbb{R}^{d_h}$ and **multi-head 1D metric addressing** ($C_{\text{heads}} \ge 2$), bypassing both single-unit carrier bottlenecks and scalar order-locking. |

---

## Unified Notation & Mathematical Conventions

| Symbol | Domain / Type | Definition |
|---|---|---|
| $i \in \{1, \dots, N_{\text{cells}}\}$ | Index | Spatial cellular agent index ($N_{\text{cells}} \sim 10^5\text{--}10^6$). |
| $\mathbf{x}_i(t) \in \Omega \subset \mathbb{R}^N$ | Microstate | Full microscopic intracellular biochemical state ($N \sim 10^4\text{--}10^9$ molecular variables). |
| $\mathbf{u}_i(t) \in \mathbb{R}^{M_{\text{in}}}$ | Microenvironment | Local diffusible fields $\mathbf{c}_i(t) \in \mathbb{R}_{\ge 0}^M$ concatenated with mechanical/contact cues $\mathbf{m}_i(t) \in \mathbb{R}^{N_{\text{mech}}}$ ($M_{\text{in}} = M + N_{\text{mech}}$). |
| $\mathbf{z}_i(t) = \Pi(\mathbf{x}_i(t)) \in \mathbb{R}^{d_{\text{eff}}}$ | Mesostate | Coarse-grained mesoscopic cellular observables / slow-manifold coordinates. |
| $\mathbf{y}_i(t) \in \mathbb{R}^{N - d_{\text{eff}}}$ | Unresolved modes | Fast / latent intracellular variables projected into the orthogonal subspace $\mathcal{Q}$. |
| $K$ | $\mathbb{Z}_{\ge 2}$ | Discrete coarse-grained phenotype states (canonical MCTS $K = 4$: Proliferating, Quiescent, Hypoxic, Necrotic). |
| $M$ | $\mathbb{Z}_{\ge 1}$ | Number of diffusible microenvironmental reaction-diffusion fields (canonical MCTS $M = 4$: $\text{O}_2$, Glucose, Lactate/$\text{H}^+$, Paracrine factor). |
| $W$ | $\mathbb{Z}_{\ge 1}$ | Temporal sliding-window length in discrete steps of $\Delta t$ (canonical $W = 6$). |
| $H_{i,t}$ | $\mathbb{R}^{W \times d_{\text{obs}}}$ | Sliding window of recent encoded cellular/environmental observations $(\mathbf{o}_{i,t-W+1}, \dots, \mathbf{o}_{i,t})$. |
| $\mathcal{P}, \mathcal{Q} = \mathcal{I} - \mathcal{P}$ | Linear operators | Zwanzig conditional expectation / Mori linear projection onto resolved slow observables and its orthogonal complement. |
| $\tilde{\mathcal{L}}$ | Generator | Extended autonomous Backward Kolmogorov / Koopman generator ($\tilde{\mathcal{L}} = \mathcal{L}_{\mathbf{u}(\tau)} + \partial_\tau$, or coupled tissue-PDE generator). |
| $\mathbf{K}(\tau)$ | Matrix / Operator | Mori-Zwanzig non-Markovian memory kernel at lag $\tau = t - s \ge 0$. |
| $\Delta_{\text{gap}} = \Lambda_{\text{fast}} / \Lambda_{\text{slow}}$ | $\mathbb{R}_{>1}$ | Spectral gap ratio separating irrelevant fast intracellular modes from relevant slow-manifold modes. |
| $d_h, C_{\text{heads}}, d_v$ | $\mathbb{Z}_{\ge 1}$ | `TAN-Cell` continuous hidden state width ($d_h = C_{\text{heads}} d_v$), number of metric-addressing heads, and per-head value width. |
| $P$ | $\mathbb{Z}_{\ge 1}$ | Total shared trainable scalar parameters of a single `TAN-Cell` micro-model. |

---

## 1. Mori-Zwanzig Projection & Non-Markovian Necessity Theorem

### 1.1 Exact Derivation of the Generalized Langevin / Mori-Zwanzig Equation

Consider cell $i$ (index suppressed until spatial coupling in Section 3) governed at the microscopic level by a high-dimensional intracellular biochemical stochastic differential equation (the Chemical Langevin limit of stochastic mass-action/enzymatic kinetics, or its deterministic limit $\boldsymbol{\Sigma} = \mathbf{0}$) over $\mathbf{x}(t) \in \Omega \subset \mathbb{R}^N$ ($N \sim 10^4\text{--}10^9$ copy numbers, mRNA transcripts, post-translational phospho-forms, chromatin marks, and metabolite pools), forced by local microenvironmental fields $\mathbf{u}(t) \in \mathbb{R}^{M_{\text{in}}}$:
$$\mathrm{d}\mathbf{x}(t) = \mathbf{F}\big(\mathbf{x}(t), \mathbf{u}(t)\big)\,\mathrm{d}t + \boldsymbol{\Sigma}\big(\mathbf{x}(t)\big)\,\mathrm{d}\mathbf{W}_t, \qquad \mathbf{x}(0) = \mathbf{x}_0. \tag{1.1}$$

#### Autonomous Embedding of Non-Autonomous Microenvironmental Forcing
Because the local microenvironment $\mathbf{u}(t)$ varies in time, the instantaneous backward Kolmogorov / stochastic Koopman generator $\mathcal{L}_{\mathbf{u}(t)}$ is non-autonomous. To apply the standard autonomous semigroup identity cleanly, we use either of two mathematically equivalent autonomous embeddings:
1. **Coupled Autonomous Tissue-PDE Embedding:** Embed cell $i$ into the joint tissue state $\tilde{\mathbf{x}} = \big(\{\mathbf{x}_j\}_{j=1}^{N_{\text{cells}}}, \mathbf{u}_{\text{field}}\big)$, where the extracellular reaction-diffusion PDE $\partial_t \mathbf{u}_{\text{field}} = \mathbf{D}\nabla^2 \mathbf{u}_{\text{field}} + \sum_j \delta(\mathbf{r} - \mathbf{r}_j)\mathbf{J}(\mathbf{x}_j, \mathbf{u}_j)$ closes the generator autonomously on the full tissue phase space.
2. **Time-Extended Autonomous Embedding:** Introduce an auxiliary clock coordinate $\tau(t)$ satisfying $\tau(0) = 0, \dot{\tau} = 1$, and promote observables to $g(\mathbf{x}, \tau)$ so that $\mathbf{u}(t) = \mathbf{u}(\tau(t))$ is a coordinate function. The **extended autonomous generator** $\tilde{\mathcal{L}}$ acts on $C^2(\Omega \times \mathbb{R}_{\ge 0})$ as
   $$\tilde{\mathcal{L}} g(\mathbf{x}, \tau) = \mathcal{L}_{\mathbf{u}(\tau)} g(\mathbf{x}, \tau) + \partial_\tau g(\mathbf{x}, \tau), \qquad \mathcal{L}_{\mathbf{u}} g = \mathbf{F}(\mathbf{x}, \mathbf{u})\cdot \nabla_{\mathbf{x}} g + \frac{1}{2}\operatorname{Tr}\!\Big(\boldsymbol{\Sigma}(\mathbf{x})\boldsymbol{\Sigma}(\mathbf{x})^\top \nabla_{\mathbf{x}}^2 g\Big). \tag{1.2}$$

Under $\tilde{\mathcal{L}}$, the conditional expectation of any observable along trajectories starting from $(\mathbf{x}, 0)$ evolves via the Koopman semigroup $e^{t\tilde{\mathcal{L}}} g(\mathbf{x}, 0) = \mathbb{E}[g(\mathbf{x}(t), t) \mid \mathbf{x}(0) = \mathbf{x}]$.

#### Coarse-Graining Projection Operators
Partition the microscopic state via a smooth coarse-graining map into resolved mesoscopic observables $\mathbf{z} = \Pi(\mathbf{x}) \in \mathbb{R}^{d_{\text{eff}}}$ ($d_{\text{eff}} \ll N$) and unresolved orthogonal modes $\mathbf{y} \in \mathbb{R}^{N - d_{\text{eff}}}$. Given an invariant or reference probability measure $\rho$ on the extended state space, define the idempotent projection operator $\mathcal{P}$ ($\mathcal{P}^2 = \mathcal{P}$) onto the resolved observable algebra and its orthogonal complement $\mathcal{Q} = \mathcal{I} - \mathcal{P}$:
- **Zwanzig Conditional Expectation Projection** (exact nonlinear conditional expectation given resolved coordinates and current forcing):
  $$(\mathcal{P} g)(\mathbf{z}, \mathbf{y}, \tau) = \mathbb{E}_\rho\!\big[g(\mathbf{z}, \mathbf{y}', \tau) \,\big|\, \mathbf{z}, \mathbf{u}(\tau)\big]. \tag{1.3}$$
- **Mori Linear Projection** (orthogonal projection in $L^2(\rho)$ onto $\operatorname{span}\{1, \mathbf{z}, \mathbf{u}(\tau)\}$ when analyzing linear/local covariance structure).

#### Left-Propagating Dyson Operator Identity
We apply the exact Dyson operator identity for two closed linear operators $\mathcal{A} = \tilde{\mathcal{L}}$ and $\mathcal{B} = \mathcal{Q}\tilde{\mathcal{L}}$ (so $\mathcal{A} - \mathcal{B} = \mathcal{P}\tilde{\mathcal{L}}$) in **left-propagating order**:
$$e^{t\tilde{\mathcal{L}}} = e^{t\mathcal{Q}\tilde{\mathcal{L}}} + \int_0^t e^{s\tilde{\mathcal{L}}} \mathcal{P}\tilde{\mathcal{L}} e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}}\,\mathrm{d}s. \tag{1.4}$$
*(Proof of (1.4): Let $G(s) = e^{s\tilde{\mathcal{L}}} e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}}$. Differentiating with respect to $s$ gives $\frac{\mathrm{d}}{\mathrm{d}s}G(s) = e^{s\tilde{\mathcal{L}}}(\tilde{\mathcal{L}} - \mathcal{Q}\tilde{\mathcal{L}})e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}} = e^{s\tilde{\mathcal{L}}}\mathcal{P}\tilde{\mathcal{L}} e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}}$. Integrating from $s=0$ to $s=t$ yields $G(t) - G(0) = e^{t\tilde{\mathcal{L}}} - e^{t\mathcal{Q}\tilde{\mathcal{L}}} = \int_0^t e^{s\tilde{\mathcal{L}}}\mathcal{P}\tilde{\mathcal{L}} e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}}\,\mathrm{d}s$.)*

Applying the generator to the resolved observable $\mathbf{z}(t) = e^{t\tilde{\mathcal{L}}}\Pi(\mathbf{x})$ (writing $\tilde{\mathcal{L}}\mathbf{z} := \tilde{\mathcal{L}}\Pi$ componentwise) and splitting $\mathcal{I} = \mathcal{P} + \mathcal{Q}$:
$$\frac{\mathrm{d}\mathbf{z}(t)}{\mathrm{d}t} = e^{t\tilde{\mathcal{L}}}\tilde{\mathcal{L}}\mathbf{z} = e^{t\tilde{\mathcal{L}}}\mathcal{P}\tilde{\mathcal{L}}\mathbf{z} + e^{t\tilde{\mathcal{L}}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z}. \tag{1.5}$$
Substituting (1.4) into the second term $e^{t\tilde{\mathcal{L}}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z}$ ensures that $e^{s\tilde{\mathcal{L}}}$ acts from the **left**—meaning the projected operand $\mathcal{P}\tilde{\mathcal{L}} e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z}$ (which lies in the algebra of $(\mathbf{z}, \mathbf{u})$) is evaluated along the true trajectory at historical time $s$:
$$\frac{\mathrm{d}\mathbf{z}(t)}{\mathrm{d}t} = \underbrace{\mathbf{R}\big(\mathbf{z}(t), \mathbf{u}(t)\big)}_{\text{Markovian drift } e^{t\tilde{\mathcal{L}}}\mathcal{P}\tilde{\mathcal{L}}\mathbf{z}} + \underbrace{\int_0^t \mathbf{K}\big(t-s;\, \mathbf{z}(s), \mathbf{u}(s)\big)\,\mathrm{d}s}_{\text{Memory integral } \int_0^t e^{s\tilde{\mathcal{L}}}\mathcal{P}\tilde{\mathcal{L}} e^{(t-s)\mathcal{Q}\tilde{\mathcal{L}}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z}\,\mathrm{d}s} + \underbrace{\boldsymbol{\eta}(t)}_{\text{Orthogonal fluctuation } e^{t\mathcal{Q}\tilde{\mathcal{L}}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z}}. \tag{1.6}$$
Equation (1.6) is the **exact Generalized Langevin / Mori-Zwanzig equation** for the coarse-grained cellular mesostate. Even when microscopic molecular noise $\boldsymbol{\Sigma} = \mathbf{0}$ (a purely deterministic ODE), projecting out unresolved intracellular species $\mathbf{y}$ generates both the deterministic memory kernel $\mathbf{K}$ and the initial-condition transient $\boldsymbol{\eta}(t)$.

#### Why $\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z} \neq 0$ and $\mathcal{P}\tilde{\mathcal{L}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z} \neq 0$ in Multicellular Biology

The memory integral vanishes identically if and only if the orthogonal forcing $\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z} = 0$ or the back-projection $\mathcal{P}\tilde{\mathcal{L}} e^{\tau \mathcal{Q}\tilde{\mathcal{L}}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z} = 0$. In real cellular physiology, **both** are strictly non-zero:

| Intracellular Biological Mechanism | Unresolved Orthogonal Modes $\mathbf{y}$ | Why $\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z} \neq 0$ (Instantaneous Coupling) | Why $\mathcal{P}\tilde{\mathcal{L}}\mathcal{Q}\tilde{\mathcal{L}}\mathbf{z} \neq 0$ (Feedback & Memory Kernel) | Characteristic Timescale $\tau_{\text{mem}}$ |
|---|---|---|---|---|
| **HIF-1$\alpha$ / VHL Stabilization Hysteresis** | Prolyl-hydroxylase (PHD1–3) activity, VHL E3 ubiquitin ligase complexes, nuclear HIF-1$\alpha$/HIF-1$\beta$ dimers, p300/CBP co-activators | Hypoxic glycolytic flux & VEGF/lactate secretion $\dot{\mathbf{z}}$ depend directly on accumulated HIF-1$\alpha$ protein concentration, not just instantaneous $p\text{O}_2$ ($\mathbf{u}_t$). | Past hypoxic exposure stabilizes HIF-1$\alpha$ and induces PHD2/3 negative feedback; upon re-oxygenation, previously primed cells retain elevated glycolysis and angiogenic signaling for minutes to hours. | $10^2\text{--}10^4\text{ s}$ |
| **Chromatin & Epigenetic Remodeling** | Histone acetylation/methylation marks (H3K27ac, H3K27me3), SWI/SNF accessibility, DNA CpG methylation | Transcriptional burst rates and lineage commitment velocities $\dot{\mathbf{z}}$ depend on hidden enhancer accessibility $\mathbf{y}$. | Transient cytokine/hypoxia pulses open or Polycomb-silence chromatin loci whose relaxation $\gamma_{\text{epi}}$ lags behind microenvironmental recovery. | $10^3\text{--}10^5\text{ s}$ |
| **Metabolic Pool & Redox Buffering** | Intracellular ATP/ADP, $\text{NAD}^+/\text{NADH}$, glycogen stores, glutathione (GSH/GSSG), $\text{Ca}^{2+}$ ER stores | Cell-cycle progression and nutrient uptake rates $\dot{\mathbf{z}}$ are buffered by intracellular energy charge rather than instantaneous extracellular glucose. | Depletion of glycogen/ATP buffers during starvation creates a delayed recovery debt even after extracellular glucose returns to normoglycemic levels. | $10^1\text{--}10^3\text{ s}$ |
| **Transcriptional / Translational & Signaling Cascades** | Nascent pre-mRNA, spliced mRNA, ribosome elongation chains, MAPK/Akt phosphorylation cascades | Phenotype effector protein synthesis rate $\dot{\mathbf{z}}$ depends on ribosome-loaded mRNA pools $\mathbf{y}$ produced earlier. | Upstream receptor activation ($\mathbf{u}(s)$) passes through sequential phosphorylation and transcription steps ($\mathbf{K}(\tau) \propto \tau^k e^{-\gamma \tau}$), generating multi-exponential and damped-oscillatory delay kernels. | $10^2\text{--}10^3\text{ s}$ |

---

### 1.2 Theorem 1.1: Irreducible Markovian Projection Error Floor

Consider any 1st-order memoryless Markov cellular model (e.g., Markov Neural Cellular Automata / Neural Particle Automata / memoryless PDE-coupled ODE) restricted to predicting state velocity or next-step increment from instantaneous resolved states and cues alone:
$$\dot{\hat{\mathbf{z}}}(t) = \Phi_{\text{Markov}}\big(\mathbf{z}(t), \mathbf{u}(t)\big) \qquad \big(\text{or discrete-time } \hat{\mathbf{z}}_{t+1} = \Phi_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t)\big). \tag{1.7}$$

> **Theorem 1.1 (Irreducible Markovian Projection Error Floor).**  
> Let $\mathbf{z}(t) = \Pi(\mathbf{x}(t)) \in \mathbb{R}^{d_{\text{eff}}}$ obey the exact Mori-Zwanzig equation (1.6), $\dot{\mathbf{z}}(t) = \mathbf{R}(\mathbf{z}(t), \mathbf{u}(t)) + \mathbf{M}(t) + \boldsymbol{\eta}(t)$, where $\mathbf{M}(t) = \int_0^t \mathbf{K}(t-s; \mathbf{z}(s), \mathbf{u}(s))\,\mathrm{d}s$. Then, **independent of the parameter count $P$ or expressive capacity of $\Phi_{\text{Markov}}$**:
>
> **(a) Analytic LTI / Block-Resolvent Conditional Covariance Floor.**  
> For any locally linearizable coupled fast-slow biochemical subsystem
> $$\dot{\mathbf{z}} = A_{zz}\mathbf{z} + A_{zy}\mathbf{y} + B_z\mathbf{u}, \qquad \dot{\mathbf{y}} = A_{yz}\mathbf{z} + A_{yy}\mathbf{y} + B_y\mathbf{u}, \qquad \operatorname{Re}\sigma(A_{yy}) < 0, \tag{1.8}$$
> the exact MZ decomposition (with Mori projection onto $(\mathbf{z}, \mathbf{u})$) has Markovian drift $\mathbf{R}(\mathbf{z},\mathbf{u}) = A_{zz}\mathbf{z} + B_z\mathbf{u}$, memory integral
> $$\mathbf{M}_t = \int_0^t A_{zy} e^{A_{yy}(t-s)} \big(A_{yz}\mathbf{z}(s) + B_y\mathbf{u}(s)\big)\,\mathrm{d}s, \qquad \boldsymbol{\eta}(t) = A_{zy} e^{A_{yy}t}\mathbf{y}(0), \tag{1.9}$$
> and any measurable memoryless predictor $\Phi_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t)$ suffers the strict $L^2$ error lower bound
> $$\inf_{\Phi_{\text{Markov}}} \mathbb{E}\big\|\dot{\mathbf{z}}_t - \Phi_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t)\big\|_2^2 \ge \mathbb{E}\Big[\operatorname{Tr}\operatorname{Cov}\big(\mathbf{M}_t + \boldsymbol{\eta}(t) \mid \mathbf{z}_t, \mathbf{u}_t\big)\Big] > 0, \tag{1.10}$$
> strictly positive whenever $A_{zy}A_{yz} \neq 0$ or $A_{zy}B_y \neq 0$ under non-adiabatic forcing (or random $\mathbf{y}(0)$).
>
> **(b) State-Collision / Hysteresis Floor (with Lipschitz $\delta_{\text{coll}}$ Correction).**  
> Suppose two distinct cellular histories $a \in \{1, 2\}$ arrive at identical microenvironmental input $\mathbf{u}(t_1) = \mathbf{u}(t_2) = \mathbf{u}^*$ and near-colliding mesostates $\|\mathbf{z}(t_1) - \mathbf{z}(t_2)\|_2 \le \delta_{\text{coll}}$ while retaining distinct unresolved histories $\mathbf{y}(t_1) \neq \mathbf{y}(t_2)$ (as in TAN-I Natural State Collisions, $K_{\text{mean}} = 20{,}465.86$, $\lambda = 0.5$). If $\mathbf{R}(\cdot, \mathbf{u}^*)$ is $L_R$-Lipschitz in $\mathbf{z}$ and $\Phi_{\text{Markov}}(\cdot, \mathbf{u}^*)$ is $L_\Phi$-Lipschitz in $\mathbf{z}$, then:
> $$\max_{a \in \{1, 2\}} \big\|\dot{\mathbf{z}}(t_a) - \Phi_{\text{Markov}}(\mathbf{z}(t_a), \mathbf{u}^*)\big\|_2 \ge \frac{1}{2}\big\|\mathbf{M}(t_1) - \mathbf{M}(t_2) + \boldsymbol{\eta}(t_1) - \boldsymbol{\eta}(t_2)\big\|_2 - \frac{1}{2}(L_R + L_\Phi)\delta_{\text{coll}}. \tag{1.11}$$
> In particular, for an equiprobable two-branch ensemble at exact collision ($\delta_{\text{coll}} = 0$, where $\Phi_{\text{Markov}}(\mathbf{z}(t_1),\mathbf{u}^*) = \Phi_{\text{Markov}}(\mathbf{z}(t_2),\mathbf{u}^*)$), the mean-squared error satisfies
> $$\frac{1}{2}\sum_{a=1}^2 \big\|\dot{\mathbf{z}}(t_a) - \Phi_{\text{Markov}}(\mathbf{z}(t_a), \mathbf{u}^*)\big\|_2^2 \ge \frac{1}{4}\big\|\Delta\mathbf{M} + \Delta\boldsymbol{\eta}\big\|_2^2, \qquad \Delta\mathbf{M} = \mathbf{M}(t_1) - \mathbf{M}(t_2),\ \Delta\boldsymbol{\eta} = \boldsymbol{\eta}(t_1) - \boldsymbol{\eta}(t_2). \tag{1.12}$$

#### Proof of Theorem 1.1

**Part (a):** Solving the linear ODE $\dot{\mathbf{y}} = A_{yy}\mathbf{y} + A_{yz}\mathbf{z} + B_y\mathbf{u}$ by variation of constants gives
$$\mathbf{y}(t) = e^{A_{yy}t}\mathbf{y}(0) + \int_0^t e^{A_{yy}(t-s)}\big(A_{yz}\mathbf{z}(s) + B_y\mathbf{u}(s)\big)\,\mathrm{d}s. \tag{1.13}$$
Substituting (1.13) into $\dot{\mathbf{z}} = A_{zz}\mathbf{z} + A_{zy}\mathbf{y} + B_z\mathbf{u}$ yields $\dot{\mathbf{z}}_t = A_{zz}\mathbf{z}_t + B_z\mathbf{u}_t + \mathbf{M}_t + \boldsymbol{\eta}(t)$ with (1.9). Equivalently, in the Laplace domain (defining $Z(s), Y(s), U(s)$), $(sI - A_{yy})Y(s) = \mathbf{y}(0) + A_{yz}Z(s) + B_y U(s)$, giving the exact block-resolvent kernels:
$$\widehat{\mathbf{K}}_z(s) = A_{zy}(sI - A_{yy})^{-1}A_{yz}, \qquad \widehat{\mathbf{K}}_u(s) = A_{zy}(sI - A_{yy})^{-1}B_y, \qquad \widehat{\boldsymbol{\eta}}(s) = A_{zy}(sI - A_{yy})^{-1}\mathbf{y}(0). \tag{1.14}$$
Now consider the $L^2$ regression problem over all measurable functions $\Phi_{\text{Markov}}$ of the sigma-algebra $\sigma(\mathbf{z}_t, \mathbf{u}_t)$. By the orthogonal projection property of conditional expectation, the unique $L^2$-optimal Markov predictor is $\Phi^*_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t) = \mathbb{E}[\dot{\mathbf{z}}_t \mid \mathbf{z}_t, \mathbf{u}_t] = A_{zz}\mathbf{z}_t + B_z\mathbf{u}_t + \mathbb{E}[\mathbf{M}_t + \boldsymbol{\eta}(t) \mid \mathbf{z}_t, \mathbf{u}_t]$. Subtracting $\Phi^*_{\text{Markov}}$ from $\dot{\mathbf{z}}_t$ cancels the deterministic Markovian drift $A_{zz}\mathbf{z}_t + B_z\mathbf{u}_t$ identically, leaving the irreducible residual $\dot{\mathbf{z}}_t - \Phi^*_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t) = \big(\mathbf{M}_t + \boldsymbol{\eta}(t)\big) - \mathbb{E}[\mathbf{M}_t + \boldsymbol{\eta}(t) \mid \mathbf{z}_t, \mathbf{u}_t]$. Taking expectations of the squared Euclidean norm yields
$$\inf_{\Phi_{\text{Markov}}} \mathbb{E}\big\|\dot{\mathbf{z}}_t - \Phi_{\text{Markov}}(\mathbf{z}_t, \mathbf{u}_t)\big\|_2^2 = \mathbb{E}\Big[\operatorname{Tr}\operatorname{Cov}\big(\mathbf{M}_t + \boldsymbol{\eta}(t) \mid \mathbf{z}_t, \mathbf{u}_t\big)\Big]. \tag{1.15}$$
Whenever $A_{zy}A_{yz} \neq 0$ or $A_{zy}B_y \neq 0$ and the forcing trajectory $\mathbf{u}(s)$ ($s < t$) is non-adiabatic (so distinct past histories $\mathbf{u}_{[0,t)}$ can reach the same instantaneous pair $(\mathbf{z}_t, \mathbf{u}_t)$ with distinct exponentially weighted integrals $\mathbf{M}_t$), $\mathbf{M}_t + \boldsymbol{\eta}(t)$ is not a deterministic function of $(\mathbf{z}_t, \mathbf{u}_t)$, hence its conditional covariance trace is strictly positive.

**Part (b):** Let $\mathbf{e}_a := \dot{\mathbf{z}}(t_a) - \Phi_{\text{Markov}}(\mathbf{z}(t_a), \mathbf{u}^*)$ for $a \in \{1, 2\}$. Using (1.6) and the triangle inequality:
$$\begin{aligned} \|\mathbf{e}_1 - \mathbf{e}_2\|_2 &= \big\|\big(\mathbf{R}(\mathbf{z}(t_1),\mathbf{u}^*) - \mathbf{R}(\mathbf{z}(t_2),\mathbf{u}^*)\big) + (\Delta\mathbf{M} + \Delta\boldsymbol{\eta}) - \big(\Phi_{\text{Markov}}(\mathbf{z}(t_1),\mathbf{u}^*) - \Phi_{\text{Markov}}(\mathbf{z}(t_2),\mathbf{u}^*)\big)\big\|_2 \\ &\ge \|\Delta\mathbf{M} + \Delta\boldsymbol{\eta}\|_2 - (L_R + L_\Phi)\|\mathbf{z}(t_1) - \mathbf{z}(t_2)\|_2 \\ &\ge \|\Delta\mathbf{M} + \Delta\boldsymbol{\eta}\|_2 - (L_R + L_\Phi)\delta_{\text{coll}}. \end{aligned} \tag{1.16}$$
Since $\|\mathbf{e}_1 - \mathbf{e}_2\|_2 \le \|\mathbf{e}_1\|_2 + \|\mathbf{e}_2\|_2 \le 2\max_{a\in\{1,2\}}\|\mathbf{e}_a\|_2$, dividing by $2$ immediately gives (1.11). At exact collision ($\delta_{\text{coll}} = 0$), $\mathbf{z}(t_1) = \mathbf{z}(t_2)$ implies $\mathbf{e}_1 - \mathbf{e}_2 = \Delta\mathbf{M} + \Delta\boldsymbol{\eta}$. Minimizing $\frac{1}{2}(\|\mathbf{e}_1\|_2^2 + \|\mathbf{e}_2\|_2^2)$ subject to fixed $\mathbf{e}_1 - \mathbf{e}_2 = \mathbf{d}$ achieves its minimum at $\mathbf{e}_1 = -\mathbf{e}_2 = \frac{1}{2}\mathbf{d}$, giving $\frac{1}{2}(\frac{1}{4}\|\mathbf{d}\|_2^2 + \frac{1}{4}\|\mathbf{d}\|_2^2) = \frac{1}{4}\|\Delta\mathbf{M} + \Delta\boldsymbol{\eta}\|_2^2$, proving (1.12). Because $\Phi_{\text{Markov}}$ is an arbitrary function of $(\mathbf{z}_t, \mathbf{u}^*)$, increasing $P$ cannot reduce this floor. $\blacksquare$

---

### 1.3 Theorem 1.2: TAN Sliding-Window Attention + Surprise Gating + 1D Metric Addressing as Minimal Kernel Quadrature

We now prove precisely how TAN's three architectural primitives—(1) leaky integration, (2) sliding-window 1D metric attention, and (3) rectified surprise gating—form a minimal, $O(1)$-in-$W$ parametric quadrature of the Mori-Zwanzig equation (1.6).

> **Theorem 1.2 (Minimal Parametric MZ Quadrature & Content-Addressed Retrieval).**  
> Let the Mori-Zwanzig memory kernel admit a timescale decomposition $\mathbf{K}(\tau; \mathbf{z}, \mathbf{u}) = \mathbf{K}_{\text{fast}}(\tau; \mathbf{z}, \mathbf{u}) + \mathbf{K}_{\text{slow}}(\tau; \mathbf{z}, \mathbf{u})$ where:
> - Orthogonal fast modes decay at rate $\gamma_{\text{fast}} > 0$, i.e., $\|e^{\tau \mathcal{Q}\tilde{\mathcal{L}}}\|_{\mathcal{Q}} \le C_{\mathcal{Q}} e^{-\gamma_{\text{fast}}\tau}$ with kernel bound $\|\mathbf{K}_{\text{fast}}(\tau; \mathbf{z}, \mathbf{u})\| \le C_{\mathcal{Q}} e^{-\gamma_{\text{fast}}\tau} \|\mathbf{g}(\mathbf{z},\mathbf{u})\|$; and
> - Slow residual modes are spanned up to error $\epsilon_{\text{Prony}}$ by $d_h$ decaying Prony exponentials $\sum_{c=1}^{d_h} \mathbf{w}_c e^{-\gamma_{\text{slow},c}\tau}$.
>
> Then:
> 1. **Dual Window + Leaky Accumulator Horizon:** Discretizing $\dot{\mathbf{z}}$ on uniform step $\Delta t$ with a $W$-step sliding window $H_t = (\mathbf{o}_{t-W+1}, \dots, \mathbf{o}_t)$ ($\mathbf{o}_t = \phi(\mathbf{u}_t)$) and a diagonal leaky Prony accumulator $\mathbf{h}_t = \boldsymbol{\lambda} \odot \mathbf{h}_{t-1} + \mathbf{R}(\mathbf{h}_{t-1}, \mathbf{u}_t) + \mathbf{g}_t \odot \mathbf{C}_t$ ($\lambda_c = e^{-\gamma_{\text{slow},c}\Delta t} \in (0, 1)$) carries slow memory across an extended effective horizon
>    $$W_{\text{eff}} = W + \frac{\lambda_{\max}}{1 - \lambda_{\max}} \sim W + (1 - \lambda_{\max})^{-1}, \qquad \lambda_{\max} = \max_c \lambda_c. \tag{1.17}$$
> 2. **Joint Truncation + Within-Window Discretization Error Bound:** Approximating the fast-mode memory integral $\mathbf{M}_t = \int_0^t \mathbf{K}_{\text{fast}}(t-s)\mathbf{g}(\mathbf{o}(s))\,\mathrm{d}s$ by finite-$W$ quadrature $\mathbf{M}_t^{(W)} = \sum_{j=0}^{W-1} \mathbf{w}_{t,j}\odot \mathbf{V}(\mathbf{o}_{t-j})$ over horizon $T_W = W\Delta t$ ($t \ge T_W$, integrand $\in C^1$) satisfies
>    $$\big\|\mathbf{M}_t - \mathbf{M}_t^{(W)}\big\| \le \underbrace{\frac{C_{\mathcal{Q}}\|\mathbf{g}\|_\infty}{\gamma_{\text{fast}}}\,e^{-\gamma_{\text{fast}} W \Delta t}}_{\text{horizon tail truncation}} + \underbrace{C_{\text{quad}}\,W\Delta t^2\,\sup_{s\in [t-T_W, t]}\big\|\partial_s\big(\mathbf{K}_{\text{fast}}(t-s)\mathbf{g}(\mathbf{o}(s))\big)\big\|}_{\text{Riemann discretization } O(\Delta t) \text{ over fixed } T_W}, \tag{1.18}$$
>    improving to $O(W\Delta t^3) = O(\Delta t^2)$ over fixed $T_W = W\Delta t$ under trapezoidal or learned second-order quadrature weights (for $C^2$ integrands).
> 3. **Window Permutation-Equivariance vs. Ordered Lag Decay:** With purely content-based keys $k_{t-\tau}^{(c)} = \mathbf{w}_k^{(c)\top}\mathbf{o}_{t-\tau} + b_k^{(c)}$ and values $\mathbf{v}_{t-\tau}^{(c)} = \mathbf{W}_v^{(c)}\mathbf{o}_{t-\tau}$, the window attention readout $\mathbf{C}_t^{(c)} = \sum_{\tau=0}^{W-1}\alpha_{t,\tau}^{(c)}\mathbf{v}_{t-\tau}^{(c)}$ is **strictly permutation-invariant** with respect to slot ordering in $H_t$ (and attention weights $\boldsymbol{\alpha}_t^{(c)}$ are **permutation-equivariant**). Thus `TAN-Cell`'s window attention rigorously performs **content-addressed regime retrieval**, while **ordered lag decay** is carried by (a) the recursive leaky Prony accumulator $\boldsymbol{\lambda}\odot\mathbf{h}_{t-1}$ and (b), whenever intra-window lag discrimination is required, an optional scalar recency slope $-\rho_c \tau$ ($\rho_c \ge 0$, $1$ parameter/head, preserving $O(1)$-in-$W$ parameter complexity).
> 4. **Rectified Surprise Gate as Orthogonal-Fluctuation / Shock Filter:** Under stationary adiabatic trajectories where environmental drift stays within the dead-zone $\| \mathbf{o}_t - \boldsymbol{\mu}(H_t) \|_\infty \le \boldsymbol{\varepsilon}$ (channelwise), both TAN-I's asymmetric gate $S_t = [x_t - \mu(H_t) - \varepsilon]_+$ and `TAN-Cell`'s symmetric shock-innovation gate $S_{t,j} = [|o_{t,j} - \mu_j(H_t)| - \varepsilon_j]_+$ vanish identically ($S_t = 0 \implies \mathbf{g}_t = \mathbf{0} \implies \mathbf{g}_t \odot \mathbf{C}_t = \mathbf{0}$), suppressing sub-threshold orthogonal fluctuations $\boldsymbol{\eta}(t)$ and preserving homeostatic fixed points. Simultaneously, `TAN-Cell`'s symmetric absolute deviation triggers on **bidirectional** metabolic shocks (both acute hypoxia drop and acute re-oxygenation surge) without doubling gate parameters.
> 5. **1D Metric Compatibility Overcomes Probe-2/P1-A Order Locking:** With 1D metric logits $E_{t,\tau}^{(c)} = -\beta_c(q_t^{(c)} - k_{t-\tau}^{(c)})^2$ ($\beta_c > 0$), any distinct historical regime key $k_{t-\tau^*}^{(c)}$—including an intermediate regime $k_{\min} < k_{t-\tau^*}^{(c)} < k_{\max}$—is uniquely addressable at $q_t^{(c)} = k_{t-\tau^*}^{(c)}$ with soft leakage bounded by (P1-A Proposition 1), breaking the monotonic scalar sorting barrier (Paper 2 Theorem 5.1; P1-A $0/6{,}705$ middle-key hits).

#### Proof of Theorem 1.2

1. **Dual Decomposition & Effective Horizon (1.17):** Writing the discrete impulse response of the combined finite-$W$ window (unit weight $1$ on lags $\tau \in \{0, \dots, W-1\}$) plus recursive leaky exponential tail ($\lambda_{\max}^{\tau - W + 1}$ for $\tau \ge W$), the total normalized impulse mass is
   $$W_{\text{eff}} = \sum_{\tau=0}^{W-1} 1 + \sum_{k=1}^{\infty} \lambda_{\max}^k = W + \frac{\lambda_{\max}}{1 - \lambda_{\max}} = W + (1 - \lambda_{\max})^{-1} - 1 \sim W + (1 - \lambda_{\max})^{-1}. \tag{1.19}$$
   Specifically, any slow exponential mode $e^{-\gamma_{\text{slow}}\tau}$ with $\lambda_c = e^{-\gamma_{\text{slow}}\Delta t}$ is propagated exactly via the recursive rank-1 state update $h_{t,c} = \lambda_c h_{t-1,c} + \text{drive}_{t,c}$ without expanding $W$.

2. **Joint Truncation + Discretization Bound (1.18):** Split $\mathbf{M}_t = \int_0^t \mathbf{K}_{\text{fast}}(t-s)\mathbf{g}(\mathbf{o}(s))\,\mathrm{d}s$ at $s = t - T_W$ ($T_W = W\Delta t$):
   $$\mathbf{M}_t = \underbrace{\int_0^{t-T_W} \mathbf{K}_{\text{fast}}(t-s)\mathbf{g}(\mathbf{o}(s))\,\mathrm{d}s}_{\mathbf{E}_{\text{tail}}} + \underbrace{\int_{t-T_W}^t \mathbf{K}_{\text{fast}}(t-s)\mathbf{g}(\mathbf{o}(s))\,\mathrm{d}s}_{\mathbf{I}_W}. \tag{1.20}$$
   For the tail term, substituting $\tau = t - s \ge T_W$:
   $$\|\mathbf{E}_{\text{tail}}\| \le \int_{T_W}^{\infty} C_{\mathcal{Q}} e^{-\gamma_{\text{fast}}\tau} \|\mathbf{g}\|_\infty\,\mathrm{d}\tau = \frac{C_{\mathcal{Q}}\|\mathbf{g}\|_\infty}{\gamma_{\text{fast}}} e^{-\gamma_{\text{fast}} W\Delta t}. \tag{1.21}$$
   For the within-window integral $\mathbf{I}_W$ over $W$ uniform subintervals $[s_j, s_{j+1}]$ of width $\Delta t$ ($s_j = t - (W-j)\Delta t$), let $\mathbf{f}(s) = \mathbf{K}_{\text{fast}}(t-s)\mathbf{g}(\mathbf{o}(s))$. By the Mean Value Theorem on each subinterval, a left-Riemann sum satisfies $\|\int_{s_j}^{s_{j+1}}\mathbf{f}(s)\,\mathrm{d}s - \Delta t \mathbf{f}(s_j)\| \le \frac{1}{2}\Delta t^2 \sup_{s\in [s_j, s_{j+1}]}\|\mathbf{f}'(s)\|$. Summing over $W$ subintervals yields $C_{\text{quad}} W \Delta t^2 \sup \|\mathbf{f}'(s)\| = C_{\text{quad}} T_W \Delta t \sup \|\mathbf{f}'(s)\| = O(\Delta t)$ (with $C_{\text{quad}} = \frac{1}{2}$). Under trapezoidal weights (or learned positive weights matching trapezoidal/Simpson nodes), the local error per subinterval improves to $\frac{1}{12}\Delta t^3 \sup \|\mathbf{f}''(s)\|$, giving global error $O(W\Delta t^3) = O(T_W \Delta t^2) = O(\Delta t^2)$. Combining the tail and quadrature errors by the triangle inequality yields (1.18).

3. **Permutation-Equivariance vs. Lag Ordering:** Let $\pi \in \mathfrak{S}_W$ be any permutation of the window slot indices $\{0, \dots, W-1\}$, sending $H_t \mapsto \pi(H_t) = (\mathbf{o}_{t-\pi(W-1)}, \dots, \mathbf{o}_{t-\pi(0)})$. Because $q_t^{(c)}$ depends only on $(\mathbf{h}_{t-1}, \mathbf{o}_t)$ and both $k_{t-\tau}^{(c)} = \mathbf{w}_k^{(c)\top}\mathbf{o}_{t-\tau} + b_k^{(c)}$ and $\mathbf{v}_{t-\tau}^{(c)} = \mathbf{W}_v^{(c)}\mathbf{o}_{t-\tau}$ apply pointwise to each slot $\mathbf{o}_{t-\tau}$ without explicit $\tau$-index dependence, the logit vector satisfies $E_{t,\pi(\tau)}^{(c)}(\pi(H_t)) = E_{t,\tau}^{(c)}(H_t)$. Since softmax normalization is invariant under index permutation, $\alpha_{t,\pi(\tau)}^{(c)}(\pi(H_t)) = \alpha_{t,\tau}^{(c)}(H_t)$ (equivariance) and $\sum_{\tau=0}^{W-1}\alpha_{t,\pi(\tau)}^{(c)}\mathbf{v}_{t-\pi(\tau)}^{(c)} = \sum_{\tau=0}^{W-1}\alpha_{t,\tau}^{(c)}\mathbf{v}_{t-\tau}^{(c)}$ (invariance). Adding a scalar recency slope $-\rho_c \tau$ ($\rho_c > 0$) breaks this permutation symmetry whenever intra-window lag ordering must be resolved (for example, distinguishing a recent hypoxic drop at $\tau=1$ from a stale drop at $\tau=5$) at a cost of just $1$ scalar parameter per head ($O(1)$ in $W$), while the recursive state $\boldsymbol{\lambda}\odot\mathbf{h}_{t-1}$ enforces strict causal exponential decay across all $t$.

4. **Surprise Gate & Orthogonal Noise Annihilation:** Consider a stationary adiabatic regime where $\mathbf{o}_t = \bar{\mathbf{o}} + \boldsymbol{\xi}_t$ with $\|\boldsymbol{\xi}_t\|_\infty \le \varepsilon/2$. Then $|\mu_j(H_t) - \bar{o}_j| \le \varepsilon/2$, so $|o_{t,j} - \mu_j(H_t)| \le |o_{t,j} - \bar{o}_j| + |\bar{o}_j - \mu_j(H_t)| \le \varepsilon$. Consequently $S_{t,j} = [|o_{t,j} - \mu_j(H_t)| - \varepsilon_j]_+ = 0$ for every channel $j$ whenever $\varepsilon_j \ge \varepsilon$, forcing $\mathbf{g}_t = \tanh(\mathbf{w}_S \odot \mathbf{S}_t) = \mathbf{0}$ and closing the memory injection $\mathbf{g}_t \odot \mathbf{C}_t = \mathbf{0}$. Conversely, an acute environmental shock $|\Delta o_{t,j}| > \varepsilon_j$ (either a hypoxic drop $\Delta o < -\varepsilon_j$ or a re-oxygenation surge $\Delta o > +\varepsilon_j$) opens $\mathbf{g}_t$, routing the shock-weighted context $\mathbf{C}_t$ into $\mathbf{h}_t$. (By contrast, TAN-I's asymmetric gate $[x_t - \mu - \varepsilon]_+$ suppresses downward drops unless duplicated into dual $[+\Delta]_+, [-\Delta]_+$ channels; `TAN-Cell`'s symmetric $|o_{t,j} - \mu_j|$ captures both directions in $1\times$ width, with dual signed channels remaining an optional $2 d_h$-gate refinement if up/down gain asymmetry is required.)

5. **1D Metric Compatibility:** By P1-A Proposition 1 (`THEORETICAL_PROPOSITION_1D_METRIC.md`), for distinct window regime keys $\{k_\tau^{(c)}\}$ with separation $\min_{\tau \neq \tau^*}|k_{\tau^*}^{(c)} - k_\tau^{(c)}| \ge \delta > 0$, setting $q_t^{(c)} = k_{\tau^*}^{(c)}$ gives $E_{t,\tau^*}^{(c)} = 0 > -\beta_c \delta^2 \ge \max_{\tau \neq \tau^*} E_{t,\tau}^{(c)}$, uniquely selecting $\tau^*$ under $\arg\max$ and bounding soft-softmax leakage by $M_{\text{val}}^{(c)}\frac{(W-1)e^{-\beta_c\delta^2}}{1+(W-1)e^{-\beta_c\delta^2}}$. $\blacksquare$

---

## 2. Renormalization Group (RG) Slow-Manifold & Minimal Parameter Scaling Laws

### 2.1 Temporal/Molecular RG Coarse-Graining & Effective Dimensionality $d_{\text{eff}}$

Let $\mathcal{R}_b$ denote temporal Renormalization Group coarse-graining over timescale dilation factor $b > 1$, mapping the microscopic dynamics at molecular collision/turnover scale $\tau_{\text{mol}} \sim 10^{-3}\text{--}10^0\text{ s}$ to the mesoscopic cellular decision/tissue scale $\tau_{\text{cell}} = b\,\tau_{\text{mol}} \sim 10^2\text{--}10^4\text{ s}$ (step $\Delta t$). Linearizing perturbations $\delta\mathbf{x}$ around a local cellular steady state or slow manifold into eigenmodes $\{\psi_\alpha\}_{\alpha=1}^N$ of the intracellular Jacobian with relaxation rates $\Lambda_\alpha > 0$ (ordered $0 \le \Lambda_1 \le \dots \le \Lambda_{d_{\text{eff}}} \ll \Lambda_{d_{\text{eff}}+1} \le \dots \le \Lambda_N$):
- **Relevant / Marginal Slow Modes ($1 \le \alpha \le d_{\text{eff}}$):** $\Lambda_\alpha \lesssim \Lambda_{\text{slow}} \sim \tau_{\text{cell}}^{-1}$. These govern phenotype commitment, HIF-1$\alpha$/AMPK metabolic switching, cell-cycle phase, and ECM/adhesion polarity; under $\mathcal{R}_b$ they survive as active dynamical coordinates $\mathbf{z}_i(t) \in \mathbb{R}^{d_{\text{eff}}}$.
- **Irrelevant Fast Modes ($\alpha > d_{\text{eff}}$):** $\Lambda_\alpha \ge \Lambda_{\text{fast}} = \Delta_{\text{gap}} \Lambda_{\text{slow}}$ with spectral gap $\Delta_{\text{gap}} \gg 1$. Under $\mathcal{R}_b$, homogeneous fast transients contract by $\exp(-\Lambda_\alpha b\,\Delta t) \le \exp(-b\,\Delta_{\text{gap}}\,\Lambda_{\text{slow}}\Delta t) \to 0$, while inhomogeneous fast responses to $\mathbf{z}(s), \mathbf{u}(s)$ collapse into the exponentially localized MZ memory kernel $\mathbf{K}(\tau)$ derived in Section 1.

#### Intrinsic Slow-Manifold Dimensionality $d_{\text{eff}}$ for Multicellular Tissues
1. **Phenotype Attractor Sector ($K - 1$ to $K$ dimensions):** $K$ coarse-grained cellular phenotype attractors lie on (or near) the $(K-1)$-simplex $\Delta^{K-1}$ embedded in $K$ logit coordinates (for MCTS: $K = 4$ — Proliferating, Quiescent, Hypoxic, Necrotic $\implies 3\text{--}4$ slow coordinates).
2. **Slow Intracellular Integrator / Hysteresis Sector ($M_{\text{slow}} \le M + N_{\text{mech}}$ dimensions):** Each diffusible microenvironmental field $m \in \{1, \dots, M\}$ (e.g., $\text{O}_2$, Glucose, Lactate/$\text{H}^+$, Paracrine factor) or mechanical cue can excite at most $O(1)$ independent slow intracellular integrators/hysteresis variables (e.g., HIF-1$\alpha$ oxygen memory, ATP/glycogen energy buffer, acid-stress response, contact-inhibition Hippo/YAP state).
Combining both sectors gives
$$d_{\text{eff}} = \Theta(K + M_{\text{slow}}), \qquad d_{\text{eff}} \in [4, 16] \quad \text{for MCTS / organoid biology } (K \approx 4,\ M \approx 4). \tag{2.1}$$

---

### 2.2 Theorem 2.1: Minimal Parameter Lower & Upper Scaling Laws $P_{\min}(K,M,W)$ and $P_{\max}(K,M,W)$

We must carefully distinguish **two opposite spectral-gap scaling regimes** of $\Delta_{\text{gap}} = \Lambda_{\text{fast}} / \Lambda_{\text{slow}}$ that govern temporal window length $W$ versus kernel channel/pole rank $r_{\text{eff}}$:

1. **Fast-Tail Truncation Window $W_{\text{req}}$ (Inverse Scaling in $\Delta_{\text{gap}}$):**  
   When modes above $\Lambda_{\text{fast}} = \Delta_{\text{gap}} \Lambda_{\text{slow}}$ are truncated by a finite sliding window $T_W = W\Delta t$, Theorem 1.2 (1.18) requires $e^{-\Lambda_{\text{fast}} W \Delta t} \le \epsilon$, giving
   $$W_{\text{req}}(\epsilon, \Delta_{\text{gap}}) = \Theta\!\left(\frac{\log(1/\epsilon)}{\Delta_{\text{gap}}\,\Lambda_{\text{slow}}\,\Delta t}\right). \tag{2.2}$$
   A larger spectral gap $\Delta_{\text{gap}}$ makes irrelevant fast modes decay **faster**, **reducing** the required sliding-window length $W_{\text{req}} \propto \Delta_{\text{gap}}^{-1}$.
2. **Prony / Zolotarev Multi-Scale $\epsilon$-Rank $r_{\text{eff}}$ (Logarithmic Scaling in $\Delta_{\text{gap}}$):**  
   Conversely, when an active multi-scale intracellular spectrum spans a continuous band $[\Lambda_{\text{slow}}, \Lambda_{\text{fast}}]$ of width ratio $\Delta_{\text{gap}} = \Lambda_{\text{fast}}/\Lambda_{\text{slow}} > 1$ (distributed epigenetic, translational, and metabolic relaxation poles), approximating the Laplace-domain Stieltjes/exponential sum kernel on $[0, T]$ to relative accuracy $\epsilon$ via rational / Prony / Zolotarev extremal functions requires effective pole / head rank
   $$r_{\text{eff}}(\epsilon, \Delta_{\text{gap}}) = \Theta\!\big(\log(\Delta_{\text{gap}})\,\log(1/\epsilon)\big). \tag{2.3}$$
   Notice how clean and compact this is: even across $6$ orders of magnitude in biochemical timescales ($\Delta_{\text{gap}} = 10^6$, $\ln\Delta_{\text{gap}} \approx 13.8$) at $\epsilon = 10^{-2}$, $r_{\text{eff}} \sim O(3\text{--}8)$ channels/heads suffice.

> **Theorem 2.1 (Minimal Parameter Lower & Upper Bounds for Shared-Weight Cellular Micro-Models).**  
> Consider any shared-weight continuous dynamical cellular micro-model simulating $K$ phenotypes coupled to $M$ diffusible fields (total sensory vector $M_{\text{in}} = M + N_{\text{mech}}$), capturing an RG slow manifold of dimension $d_{\text{eff}} = \Theta(K + M_{\text{slow}})$ and an $\epsilon$-accurate MZ memory kernel over window $W$ with multi-scale kernel rank $r_{\text{eff}}(\epsilon, \Delta_{\text{gap}}) = \Theta(\log(\Delta_{\text{gap}})\log(1/\epsilon))$:
>
> **(a) Model-Class-Qualified Lower Bound $P_{\min}(K, M, W)$:**
> - **Generic Dense-Coupling Class** (where $M_{\text{slow}} = \Theta(M)$, slow drift allows generic pairwise cross-talk across $d_{\text{eff}}$ internal coordinates, and readouts map $[ \mathbf{h}_t; \mathbf{u}_t ] \to \mathbb{R}^{K+M}$):
>   $$P_{\min}^{\text{dense}}(K, M, W) = \Omega\!\Big(d_{\text{eff}}\big(d_{\text{eff}} + K + M\big) + \min(W, r_{\text{eff}})\, d_{\text{eff}}\Big) = \Omega\!\Big((K + M)^2 + \min(W, r_{\text{eff}})(K + M)\Big). \tag{2.4}$$
>   For canonical MCTS scale ($K = 4, M = 4, d_{\text{eff}} \approx 6\text{--}8, r_{\text{eff}} \approx 3$), accounting for non-redundant dense drift, sensory projection, readout, and multi-head addressing gives $P_{\min}^{\text{dense}} \sim 120\text{--}250$ parameters.
> - **Sparse Regulatory-Graph Class** (where intracellular interaction topology is constrained to a known sparse regulatory graph of average degree $\bar{k} \ll d_{\text{eff}}$, e.g., a minimal bacterial gene-regulatory network):
>   $$P_{\min}^{\text{sparse}}(K, M, W) = \Omega\!\Big(\bar{k}\, d_{\text{eff}} + K + M + \min(W, r_{\text{eff}})\Big). \tag{2.5}$$
>
> **(b) Constructive Upper Bound $P_{\max}(K, M, W)$ via `TAN-Cell`:**  
> A shared-weight `TAN-Cell` with hidden width $d_h = \Theta(K + M) \ge d_{\text{eff}}$ and $C_{\text{heads}} = \Theta(r_{\text{eff}})$ 1D metric-addressing heads realizes the slow-manifold drift, surprise-gated orthogonal noise suppression, $\epsilon$-accurate MZ memory quadrature, and physically locked phenotype/flux readouts with total parameter count
> $$P_{\text{TAN-Cell}}(M_{\text{in}}, d_h, C_{\text{heads}}, K, M) = 3 d_h^2 + (M_{\text{in}} + 3 C_{\text{heads}} + K + M + 5) d_h + 3 C_{\text{heads}} + (K + M)(M_{\text{in}} + 1), \tag{2.6}$$
> satisfying
> $$P_{\text{TAN-Cell}} \le O\!\big(d_h(M_{\text{in}} + d_h + K + M) + C_{\text{heads}} d_h\big) \ll 10^4, \qquad \frac{\partial P_{\text{TAN-Cell}}}{\partial W} = 0\ \big(O(1)\text{ in } W\big). \tag{2.7}$$

#### Proof Sketch of Theorem 2.1

1. **Degrees-of-Freedom Counting for Lower Bounds:**  
   - *Internal slow-manifold & cross-coupling:* Representing a generic smooth vector field $\mathbf{R}(\mathbf{h}, \mathbf{u})$ on $\mathbb{R}^{d_{\text{eff}}}$ with independent pairwise couplings (e.g., $\mathbf{W}_{\text{rec}}\tanh(\mathbf{h}) + \mathbf{W}_{\text{drift}}\mathbf{o}$) requires at least $\Omega(d_{\text{eff}}^2)$ parameters in the dense class, or $\Omega(\bar{k} d_{\text{eff}})$ in the $\bar{k}$-sparse regulatory class.
   - *Environmental sensing & reaction-diffusion flux readouts:* Mapping $M_{\text{in}} = \Theta(M)$ cues into $d_{\text{eff}}$ internal channels and reading out $K$ phenotype logits plus $M$ field fluxes from $[\mathbf{h}_t; \mathbf{u}_t]$ requires $\Omega(d_{\text{eff}}(K + M))$ parameters in the dense class (or $\Omega(K + M)$ if sparse/decoupled).
   - *Non-Markovian MZ kernel quadrature:* By Theorem 1.1, a memoryless model incurs an irreducible floor; representing an $r_{\text{eff}}$-rank Prony/metric memory kernel (capped at $W$ when $W < r_{\text{eff}}$) across $d_{\text{eff}}$ slow channels requires $\Omega(\min(W, r_{\text{eff}}) d_{\text{eff}})$ parameters for dense multi-channel value retrieval (or $\Omega(\min(W, r_{\text{eff}}))$ scalars in a minimal rank-1 sparse readout). Summing these three independent sectors yields (2.4) and (2.5).
2. **Constructive Upper Bound & Exact $W$-Invariance:**  
   Explicitly instantiating the six `TAN-Cell` modules defined in Section 3.2 (where Q, K, and V linear projections act **pointwise** across the $W$ window slots $\mathbf{o}_{t-\tau}$, and only the scalar recency option—if enabled—adds $1$ scalar per head) sums directly to (2.6). Because none of the parameter tensors depend on $W$, $P_{\text{TAN-Cell}}$ is strictly $O(1)$ in $W$—avoiding the $O(W \cdot d_h^2)$ parameter blowup of flattened-window MLPs (such as `M1OverparamMLP` in `src/tan_tissue/models.py`, which scales input width as $4 + 4W + 4$ and consumes $68{,}360$ parameters at $W=5$). $\blacksquare$

---

### 2.3 Genomic Information Ceiling Audit vs. $10^8\text{--}10^9$-Parameter Static Virtual Cell Models

Comparing biological genomic information ceilings against bloated static foundation models reveals why parameter minimality is not a compromise—it is a physical necessity:

| System / Model Class | Genetic / Parametric Scale | Effective Dynamical Manifold / Complexity | Physical & Verifier Assessment |
|---|---|---|---|
| **Minimal Autonomous Bacterium (*Mycoplasma mycoides* JCVI-syn3.0)** | $\sim 473\text{--}500$ protein-coding genes ($\sim 531\text{ kb}$ genome); sparse regulatory degree $\bar{k} \approx 2\text{--}4$. | By Theorem 2.1 (2.5), full gene-level sparse regulatory graph needs $P_{\min}^{\text{sparse}} \sim O(10^3)$ dynamic parameters; at the coarse-grained growth/metabolic RG fixed point, only $O(10^2)$ effective parameters govern biomass yield and nutrient uptake. | Demonstrates that a self-reproducing autonomous cell operates with fewer than $500$ functional gene modules—the exact order of magnitude of `TAN-Cell` ($P = 560$). |
| **Human Genome & Somatic Tissue Regulation** | $\sim 20{,}000$ protein-coding genes ($\sim 1{,}600$ transcription factors); haploid DNA $\approx 3.1 \times 10^9\text{ bp}$ ($\sim 6.2 \times 10^9\text{ bits} \approx 775\text{ MB}$ raw), of which the protein-coding exome is $\sim 1.5\%$ ($\approx 12\text{ MB}$). | Developmental canalization (Waddington attractors) compresses the $20{,}000$-gene space onto tissue-specific modules: within a given tissue (e.g., epithelial spheroid), $K \sim 4\text{--}8$ fate states and $M \sim 4\text{--}8$ niche fields yield $d_{\text{eff}} \in [4, 16]$ and $P \sim 300\text{--}1{,}200$ effective dynamic parameters. | Most of the $20{,}000$ genes are housekeeping/structural hardware or slaved fast transcripts ($\Lambda_\alpha \ge \Lambda_{\text{fast}}$) whose steady abundances are functions of the slow manifold $\mathbf{z}_t$. |
| **Static scRNA-seq Virtual Cell Foundation Models** | $P \sim 10^8\text{--}10^9$ parameters (dense transformer token embeddings across $\sim 20{,}000$ genes). | Fit high-dimensional **static correlation manifolds** across $20{,}000$ collinear gene counts and technical dropout noise (RG-irrelevant operators). | **Violates dynamical sufficiency & fails as a verifier:** (1) Static snapshots lack causal time-ordering ($\mathrm{d}\mathbf{z}/\mathrm{d}t$), spatial PDE mass conservation, and non-Markovian hysteresis; (2) $10^8\text{--}10^9$ free parameters readily memorize spurious coexpression shortcuts (**reward hacking**); (3) evaluating $10^9$ params $\times 10^6$ cells per timestep requires $\sim 10^{15}\text{ FLOPs/step}$ (intractable closed-loop tissue rollout). |

---

## 3. Constructive Blueprint & Failure Boundary

### 3.1 Explicit Quantitative RG Validity & Breakdown Criteria

The shared-weight `TAN-Cell` RG reduction holds rigorously if and only if the tissue regime satisfies four quantitative criteria $(\mathcal{C}_1\text{--}\mathcal{C}_4)$:

1. **$\mathcal{C}_1$ (Timescale Separation / Spectral Gap):** $\Delta_{\text{gap}} = \Lambda_{\text{fast}} / \Lambda_{\text{slow}} \gg 1$ (practically $\Delta_{\text{gap}} \ge 10$), ensuring fast enzymatic/phospho-signaling modes relax well inside the effective memory horizon $W_{\text{eff}}\Delta t$ and keeping $W_{\text{req}}$ compact via (2.2).
2. **$\mathcal{C}_2$ (Adiabatic Intracellular Noise Bound):** Molecular copy-number noise amplitude satisfies $\sigma_{\text{mol}} \ll \Delta V_{\text{barrier}}$ relative to attractor potential barriers, ensuring low Kramers escape rates outside controlled fate transitions and permitting surprise dead-zone filtering ($\|\boldsymbol{\xi}_t\|_\infty \le \varepsilon/2$).
3. **$\mathcal{C}_3$ (Phenotypic Weight-Sharing Homogeneity):** Cells share an isogenic / conserved subclonal regulatory law $\theta_i = \theta_0$ across agents ($i = 1, \dots, N_{\text{cells}}$), with cell-to-cell heterogeneity arising dynamically from initial states, local microenvironment $\mathbf{u}_i(t)$, and accumulated memory $(\mathbf{h}_{i,t}, H_{i,t})$.
4. **$\mathcal{C}_4$ (Bounded Non-Markovian Horizon):** The dominant intracellular hysteresis decay time $T_{\text{mem}}$ satisfies $T_{\text{mem}} \lesssim W_{\text{eff}}\Delta t = \big(W + \frac{\lambda_{\max}}{1 - \lambda_{\max}}\big)\Delta t$.

#### Holding Regimes vs. Breakdown Regimes (Failure Boundary)

| Biological Regime | Criteria Status | Behavior & Mitigation / Architectural Requirement |
|---|---|---|
| **MCTS Metabolic Zoning** (Proliferating rim / Quiescent / Hypoxic / Necrotic core) | **HOLDS** ($\mathcal{C}_1\text{--}\mathcal{C}_4$ satisfied) | Steep radial $\text{O}_2$/glucose depletion and lactate accumulation coupled via finite-volume diffusion drive spontaneous 4-zone emergence from identical shared weights (`verify_tan_cell_budget.py` Check 1). |
| **HIF-1$\alpha$ Hypoxia Hysteresis & Re-oxygenation** | **HOLDS** ($\mathcal{C}_1\text{--}\mathcal{C}_4$ satisfied) | Requires non-Markovian memory $(\mathbf{h}_t, H_t)$ + 1D metric intermediate-threshold addressing (`-(q - k)^2`) + symmetric shock gate ($S_t$); memoryless Markov ablation collapses to zero separation (`verify_tan_cell_budget.py` Check 4). |
| **Epithelial Homeostasis & Contact Inhibition** | **HOLDS** ($\mathcal{C}_1\text{--}\mathcal{C}_4$ satisfied) | Mechanical contact/density cues $N_{\text{mech}}$ + surprise dead-zone $\boldsymbol{\varepsilon}$ suppress sub-threshold fluctuations ($S_t = 0 \implies \mathbf{g}_t = \mathbf{0}$), preserving steady quiescent differentiation (`verify_tan_cell_budget.py` Checks 3 & 5). |
| **Wound Healing & Collective Migration Waves** | **HOLDS** ($\mathcal{C}_1\text{--}\mathcal{C}_4$ satisfied) | Acute edge loss triggers symmetric surprise shock $S_t > 0$, activating paracrine secretion and migratory/proliferative flux switching across the wavefront. |
| **Rare Stochastic Somatic Mutations / Clonal Genetic Drift** | **BREAKS $\mathcal{C}_3$** | A driver mutation alters the intracellular dynamical law ($\theta_i \neq \theta_0$). *Mitigation:* Introduce a low-rank subclonal parameter delta $\theta_i = \theta_0 + \delta\theta_{\text{clone}(i)}$ or augment $\mathbf{u}_i$ with a discrete clone-type tag. |
| **Sharp Intracellular Bifurcation Cascades / Critical Slowing Down** (Saddle-node or pitchfork separatrix) | **BREAKS $\mathcal{C}_1$ & $\mathcal{C}_2$** | Near a bifurcation, $\Lambda_{\text{slow}} \to 0 \implies \Delta_{\text{gap}}$ collapses along the critical center manifold and noise sensitivity diverges. *Mitigation:* Subdivide $\Delta t$, promote the nascent unstable mode into $\mathbf{h}_t$, or inject explicit calibrated stochasticity $\sigma\xi_t$ at bifurcation crossings. |
| **Ultra-Low-Copy Transcriptional Bursting Near Separatrix** | **BREAKS $\mathcal{C}_2$** | Small copy numbers ($1\text{--}10$ mRNA molecules) violate $\sigma_{\text{mol}} \ll \Delta V_{\text{barrier}}$; mean-field ODE drift misestimates switching probabilities. *Mitigation:* Replace deterministic phenotype logits with hybrid Langevin / Gillespie jump sampling over $\boldsymbol{\pi}_t$. |
| **Sub-$\Delta t$ Acute Discontinuous Lysis / Mechanical Rupture** | **BREAKS $\mathcal{C}_1$ & $\mathcal{C}_4$** | Instantaneous membrane failure occurs faster than $\Delta t$ without continuous pre-conditioning. *Mitigation:* Couple an explicit fast death-threshold event rule or refine $\Delta t$ during acute cytotoxic shock. |

---

### 3.2 Exact Constructive `TAN-Cell` Blueprint ($P = 560 \in [300, 1200]$)

We specify the canonical MCTS `TAN-Cell` configuration: $K = 4$ phenotype logits (Proliferating, Quiescent, Hypoxic, Necrotic), $M = 4$ diffusible fields ($\text{O}_2$, Glucose, Lactate/$\text{H}^+$, Paracrine factor), $N_{\text{mech}} = 2$ local mechanical/contact-density cues ($M_{\text{in}} = M + N_{\text{mech}} = 6$), continuous hidden state width $d_h = 9$ partitioned across $C_{\text{heads}} = 3$ metric-addressing heads of value width $d_v = d_h / C_{\text{heads}} = 3$, and sliding window $W = 6$.

#### Exact Module-by-Module Equations

1. **Input Encoder (`obs_proj`):** Projects instantaneous microenvironment $\mathbf{u}_t \in \mathbb{R}^{M_{\text{in}}}$ into encoded observation space $\mathbf{o}_t \in \mathbb{R}^{d_h}$ (stored in $H_t = (\mathbf{o}_{t-W+1}, \dots, \mathbf{o}_t) \in \mathbb{R}^{W \times d_h}$):
   $$\mathbf{o}_t = \mathbf{W}_{\text{enc}}\mathbf{u}_t + \mathbf{b}_{\text{enc}} \in \mathbb{R}^{d_h}, \qquad P_{\text{enc}} = M_{\text{in}} d_h + d_h = 6\times 9 + 9 = 63. \tag{3.1}$$

2. **Symmetric Surprise Shock Gate (`surprise`):** Computes channelwise innovation relative to the sliding-window mean $\mu_j(H_t) = \frac{1}{W}\sum_{\tau=0}^{W-1} o_{t-\tau, j}$ using trainable positive dead-zone $\boldsymbol{\varepsilon} = \operatorname{softplus}(\tilde{\boldsymbol{\varepsilon}}) \in \mathbb{R}_{>0}^{d_h}$ and gain $\mathbf{w}_S \in \mathbb{R}^{d_h}$:
   $$S_{t,j} = \big[|o_{t,j} - \mu_j(H_t)| - \varepsilon_j\big]_+, \qquad \mathbf{g}_t = \tanh(\mathbf{w}_S \odot \mathbf{S}_t) \in \mathbb{R}^{d_h}, \qquad P_{\text{surp}} = 2 d_h = 18. \tag{3.2}$$

3. **Multi-Head 1D Metric Attention (`metric_attn`, $C_{\text{heads}}$ heads, $d_v = d_h / C_{\text{heads}}$):** For each head $c \in \{1, \dots, C_{\text{heads}}\}$:
   $$\begin{aligned}
   q_t^{(c)} &= \mathbf{w}_{qh}^{(c)\top}\mathbf{h}_{t-1} + \mathbf{w}_{qo}^{(c)\top}\mathbf{o}_t + b_q^{(c)} \in \mathbb{R} && (2d_h + 1\text{ params}), \\
   k_{t-\tau}^{(c)} &= \mathbf{w}_k^{(c)\top}\mathbf{o}_{t-\tau} + b_k^{(c)} \in \mathbb{R} \quad (\tau \in \{0,\dots,W-1\}) && (d_h + 1\text{ params}), \\
   E_{t,\tau}^{(c)} &= -\beta_c\big(q_t^{(c)} - k_{t-\tau}^{(c)}\big)^2, \qquad \beta_c = \operatorname{softplus}(\tilde{\beta}_c) > 0 && (1\text{ param; } O(1)\text{ in } W), \\
   \alpha_{t,\tau}^{(c)} &= \frac{\exp(E_{t,\tau}^{(c)} - \max_j E_{t,j}^{(c)})}{\sum_{j=0}^{W-1}\exp(E_{t,j}^{(c)} - \max_j E_{t,j}^{(c)})}, \qquad \mathbf{v}_{t-\tau}^{(c)} = \mathbf{W}_v^{(c)}\mathbf{o}_{t-\tau} \in \mathbb{R}^{d_v} && (d_v d_h\text{ params}).
   \end{aligned} \tag{3.3}$$
   Concatenating head readouts $\mathbf{C}_t^{(c)} = \sum_{\tau=0}^{W-1} \alpha_{t,\tau}^{(c)}\mathbf{v}_{t-\tau}^{(c)}$ yields $\mathbf{C}_t = [\mathbf{C}_t^{(1)}; \dots; \mathbf{C}_t^{(C_{\text{heads}})}] \in \mathbb{R}^{d_h}$ (using $C_{\text{heads}} d_v = d_h$):
   $$P_{\text{attn}} = C_{\text{heads}}(3d_h + 3) + d_h^2 = 3(27 + 3) + 81 = 171. \tag{3.4}$$

4. **Dissipative Leaky Membrane + Direct Markovian Drift (`membrane`):** Combines per-channel leaky decay $\boldsymbol{\lambda} = \sigma(\tilde{\boldsymbol{\lambda}}) \in (0, 1)^{d_h}$, direct instantaneous Markovian drift $\mathbf{W}_{\text{drift}}\mathbf{o}_t + \mathbf{W}_{\text{rec}}\tanh(\mathbf{h}_{t-1}) + \mathbf{b}_h$, and surprise-gated MZ memory $\mathbf{g}_t \odot \mathbf{C}_t$:
   $$\mathbf{h}_t = \boldsymbol{\lambda}\odot\mathbf{h}_{t-1} + \underbrace{\mathbf{W}_{\text{drift}}\mathbf{o}_t + \mathbf{W}_{\text{rec}}\tanh(\mathbf{h}_{t-1}) + \mathbf{b}_h}_{\text{Markovian drift } \mathbf{R}(\mathbf{h}_{t-1}, \mathbf{u}_t)} + \underbrace{\mathbf{g}_t \odot \mathbf{C}_t}_{\text{Surprise-gated MZ memory}}, \qquad P_{\text{mem}} = 2d_h^2 + 2d_h = 180. \tag{3.5}$$
   Crucially, under stationary environments ($\mathbf{S}_t = \mathbf{0} \implies \mathbf{g}_t = \mathbf{0}$), $\mathbf{W}_{\text{drift}}\mathbf{o}_t$ maintains steady normoxic-vs-hypoxic state differentiation so the cell never goes blind to constant concentrations.

5. **Environment-Conditioned Phenotype Logit Readout (`phenotype_head`):** Conditioned on $[\mathbf{h}_t; \mathbf{u}_t] \in \mathbb{R}^{d_h + M_{\text{in}}}$:
   $$\boldsymbol{\pi}_t = \operatorname{softmax}\!\big(\mathbf{W}_{\text{phen}}[\mathbf{h}_t; \mathbf{u}_t] + \mathbf{b}_{\text{phen}}\big) \in \Delta^{K-1}, \qquad P_{\text{phen}} = K(d_h + M_{\text{in}}) + K = 4(9 + 6) + 4 = 64. \tag{3.6}$$

6. **Environment-Conditioned Physical Flux Readout with Michaelis-Menten & Positivity Locks (`flux_head`):** Conditioned on $[\mathbf{h}_t; \mathbf{u}_t] \in \mathbb{R}^{d_h + M_{\text{in}}}$ with fixed biophysical constants $K_{m,0} > 0$ and capacity bounds $V_m^{\text{cap}}, S_m^{\text{cap}} > 0$:
   $$\boldsymbol{\ell}_t = \mathbf{W}_{\text{flux}}[\mathbf{h}_t; \mathbf{u}_t] + \mathbf{b}_{\text{flux}} \in \mathbb{R}^M, \qquad P_{\text{flux}} = M(d_h + M_{\text{in}}) + M = 4(9 + 6) + 4 = 64, \tag{3.7}$$
   $$J_{t,m} = \begin{cases} -V_m^{\text{cap}}\,\sigma(\ell_{t,m})\,\dfrac{c_{t,m}}{K_{m,0} + c_{t,m}} \le 0, & m \in \mathcal{I}_{\text{up}} \text{ (Uptake: }\text{O}_2,\text{ Glucose)}, \\[10pt] +S_m^{\text{cap}}\,\sigma(\ell_{t,m}) \ge 0, & m \in \mathcal{I}_{\text{sec}} \text{ (Secretion: Lactate/}\text{H}^+,\text{ Paracrine)}. \end{cases} \tag{3.8}$$
   Whenever $c_{t,m} \to 0^+$, $J_{t,m} \to 0$ linearly; under reaction time-step condition $\Delta t\,\rho_{\text{cell}} V_m^{\text{cap}} / K_{m,0} < 1$ (e.g., $0.20 \times 0.95 \times 0.28 / 0.12 = 0.443 < 1$ in our verification rollout) paired with an M-matrix implicit diffusion solver, concentration positivity $c_{t,m} \ge 0$ holds unconditionally.

#### Exact Layer-by-Layer Parameter Table & Closed-Form Scaling Identity

| Module | Parameter Tensors | Symbolic Count | Canonical ($M_{\text{in}}=6, d_h=9, C_{\text{heads}}=3, d_v=3, K=4, M=4$) |
|---|---|---|---|
| `obs_proj` | $\mathbf{W}_{\text{enc}} \in \mathbb{R}^{d_h \times M_{\text{in}}},\ \mathbf{b}_{\text{enc}} \in \mathbb{R}^{d_h}$ | $(M_{\text{in}} + 1) d_h$ | $63$ |
| `surprise` | $\tilde{\boldsymbol{\varepsilon}} \in \mathbb{R}^{d_h},\ \mathbf{w}_S \in \mathbb{R}^{d_h}$ | $2 d_h$ | $18$ |
| `metric_attn` | $\mathbf{w}_{qh}, \mathbf{w}_{qo}, \mathbf{w}_k \in \mathbb{R}^{C \times d_h};\ b_q, b_k, \tilde{\beta} \in \mathbb{R}^C;\ \mathbf{W}_v \in \mathbb{R}^{C \times d_v \times d_h}$ | $C_{\text{heads}}(3 d_h + 3) + d_h^2$ | $171$ |
| `membrane` | $\tilde{\boldsymbol{\lambda}}, \mathbf{b}_h \in \mathbb{R}^{d_h};\ \mathbf{W}_{\text{drift}}, \mathbf{W}_{\text{rec}} \in \mathbb{R}^{d_h \times d_h}$ | $2 d_h^2 + 2 d_h$ | $180$ |
| `phenotype_head` | $\mathbf{W}_{\text{phen}} \in \mathbb{R}^{K \times (d_h + M_{\text{in}})},\ \mathbf{b}_{\text{phen}} \in \mathbb{R}^K$ | $K(d_h + M_{\text{in}} + 1)$ | $64$ |
| `flux_head` | $\mathbf{W}_{\text{flux}} \in \mathbb{R}^{M \times (d_h + M_{\text{in}})},\ \mathbf{b}_{\text{flux}} \in \mathbb{R}^M$ | $M(d_h + M_{\text{in}} + 1)$ | $64$ |
| **Total `TAN-Cell`** | **Sum across all 6 modules** | **$3 d_h^2 + (M_{\text{in}} + 3 C_{\text{heads}} + K + M + 5) d_h + 3 C_{\text{heads}} + (K + M)(M_{\text{in}} + 1)$** | **$560$** |

#### Architectural Sweep Across $[300, 1200]$ & Alignment with `src/tan_tissue/models.py`

Evaluated via `verify_tan_cell_budget.py` across $30$ configurations ($K \in \{3,4,5\}$, $M \in \{3,4\}$, $N_{\text{mech}}=2$, $(d_h, C_{\text{heads}}) \in \{(6,2),(9,3),(12,3),(12,4),(16,4)\}$, $W \in \{3,6,12,24\}$), **$22/30$ configurations** lie inside $[300, 1200]$ and **all $30/30$ are strictly $W$-invariant**. Representative $K=4, M=4, M_{\text{in}}=6$ sweep values:

| $(d_h, C_{\text{heads}}, d_v)$ | Exact $P$ | In $[300, 1200]$? | $W$-Invariant ($W \in \{3,6,12,24\}$)? |
|---|---|---|---|
| $(6, 2, 3)$ | $320$ | Yes | Yes |
| **$(9, 3, 3)$ [Canonical]** | **$560$** | **Yes** | **Yes** |
| $(12, 3, 4)$ | $833$ | Yes | Yes |
| $(12, 4, 3)$ | $872$ | Yes | Yes |
| $(16, 4, 4)$ | $1{,}332$ | No ($>1200$) | Yes |

- **Alignment with `src/tan_tissue/models.py` (`M3TANCell`, $P = 578$):** The parent repository's `M3TANCell` instantiates this exact design family at $d_u = 4, d_z = 4, C_{\text{heads}} = 2, d_v = 2, W = 5$ with a compact two-layer latent ODE `state_mlp` and physics-locked phenotypic readout (`V_max`, `r_prol`, `r_death`, `chi`) totaling $P = 578 \in [300, 1200]$ parameters—contrasted with `M0MarkovMLP` ($P = 588$, memoryless ablation), `M2NoMetricTAN` ($P = 578$, dot-product attention ablation), and `M1OverparamMLP` ($P = 68{,}360$, $>100\times$ over-parameterized black-box MLP lacking dissipative $-\boldsymbol{\lambda}\mathbf{z}$ and physical flux/positivity locks).

#### Anti-Reward-Hacking Verifier Design Note

When deployed as a fast biological verifier inside reinforcement learning, active inference, or inverse-design loops over cellular therapies/organoid protocols, three structural properties prevent policy reward hacking:
1. **Low-Capacity RG Bottleneck ($P = 560 \ll N_{\text{cells}}$):** A shared $560$-parameter law evaluated across $10^5\text{--}10^6$ spatial cells cannot memorize trajectory-specific loopholes or spurious high-dimensional gene correlations; any learned policy exploit must survive uniform physical evaluation across all spatial zones.
2. **Physical Conservation & Positivity Locks:** Michaelis-Menten uptake saturation (3.8) and non-negative secretion prevent policies from exploiting negative nutrient concentrations, unbounded consumption rates, or unphysical mass creation.
3. **Surprise-Gated & Metric-Addressed Causality:** Stationary perturbations within $\boldsymbol{\varepsilon}$ produce zero artificial memory drift, while 1D metric addressing forces regime-specific retrieval rather than monotonic amplitude escalation.

---

## 4. Executable Symbolic & Numerical Verification Results

All theorems, compression scalings, addressing claims, and constructive `TAN-Cell` rollouts were verified deterministically (seed `20261225`, Python 3.12, zero external data dependencies) by running `python theory_teamwork/scripts_t1/run_all_t1.py`, producing `theory_teamwork/scripts_t1/t1_results_summary.json` (overall status: `PASS`, total elapsed: `13.928` s).

### 4.1 Symbolic & Linear Mori-Zwanzig Verification (`scripts_t1/verify_mori_zwanzig.py`, `13.356` s)

1. **SymPy Exact Laplace- & Time-Domain Identity:**
   - Symbolic $(d_s = 1, d_f = 2)$ coupled system with $B_y \neq 0$: exact Laplace-domain residual between block elimination of $Y(s)$ and the MZ decomposition $\widehat{\mathbf{K}}_z(s) = A_{zy}(sI - A_{yy})^{-1}A_{yz}$, $\widehat{\mathbf{K}}_u(s) = A_{zy}(sI - A_{yy})^{-1}B_y$, $\widehat{\boldsymbol{\eta}}(s) = A_{zy}(sI - A_{yy})^{-1}\mathbf{y}(0)$ is identically **`0`**.
   - Exact rational $(d_s = 2, d_f = 2)$ verification: `sympy.laplace_transform` of time-domain matrix exponentials $A_{zy} e^{A_{yy}t} A_{yz}$, $A_{zy} e^{A_{yy}t} B_y$, and $A_{zy} e^{A_{yy}t}\mathbf{y}_0$ matches $(sI - A_{yy})^{-1}$ blocks identically (`Kz`, `Ku`, `eta` residuals all zero; e.g., $K_{u,0}(t) = \frac{(9 e^t + 7) e^{-3t}}{24}$).
2. **Numerical Block-ODE vs. Analytical MZ Integro-Differential Equivalence:**  
   Integrated over $T_{\text{end}} = 4.0$ ($\Delta t_{\text{eval}} = 0.005$, Gregory $O(h^4)$ quadrature step $h = 0.00125$) on a $(d_s=2, d_f=4)$ system: `max_abs_error` $= 1.151 \times 10^{-9}$ (`1.1507631514362515e-09`), `rms_error` $= 3.505 \times 10^{-10}$ (`3.5045332146135287e-10`), confirming exact mathematical equivalence well below $10^{-8}$.

### 4.2 Nonlinear Fast-Slow Reaction Network Benchmark (`scripts_t1/verify_mori_zwanzig.py`)

Simulated $d_{\text{slow}} = 2$, $d_{\text{fast}} = 10$ with nonlinear Hill/tanh feedback and non-stationary $\text{O}_2$/glucose step+oscillatory forcing ($\Delta t = 0.05$, $n_{\text{train}} = 64$, $n_{\text{test}} = 32$, $n_{\text{steps}} = 100$) across $\Delta_{\text{gap}} \in \{5, 15, 40\}$:

| Spectral Gap $\Delta_{\text{gap}}$ | Markov RMSE Floor | Pure Leaky RMSE | TAN ($W=1$) | TAN ($W=2$) | TAN ($W=4$) [Min] | TAN ($W=6$) | TAN ($W=8$) | TAN ($W=12$) | TAN ($W=16$) | Reduction ($W=16$ vs. Markov) |
|---|---|---|---|---|---|---|---|---|---|---|
| **5** | `0.001943` | `0.001063` | `0.001398` | `0.000799` | **`0.000772`** | `0.000776` | `0.000785` | `0.000806` | `0.000800` | **`-58.83%`** |
| **15** | `0.002145` | `0.001008` | `0.001274` | `0.000662` | **`0.000621`** | `0.000623` | `0.000636` | `0.000680` | `0.000720` | **`-66.46%`** |
| **40** | `0.001740` | `0.001037` | `0.001203` | `0.000724` | **`0.000702`** | `0.000733` | `0.000775` | `0.000824` | `0.000854` | **`-50.92%`** |

*Note on $W$ scaling:* As predicted by Theorem 2.1 (2.2), for moderate-to-large spectral gaps ($\Delta_{\text{gap}} \in \{5, 15, 40\}$), the fast-mode tail already decays sharply by $W = 4$ ($T_W = 0.20$), where TAN-memory achieves its lowest test RMSE (`0.000772`, `0.000621`, `0.000702`—reducing error by `60.26%`, `71.07%`, and `59.69%` vs. the Markov floor) and outperforms both the optimal 1st-order Markov basis and the pure leaky baseline. Extending $W$ beyond the physical memory tail to $W = 12\text{--}16$ exhibits a mild finite-sample bias-variance uptick (`0.000800`, `0.000720`, `0.000854`) from fitting additional long-lag context features on $64$ training trajectories, while still outperforming Markov by `58.83%`, `66.46%`, and `50.92%`.

**Natural State Collision Divergence ($\Delta_{\text{gap}} = 5$, $n_{\text{pairs}} = 200$):**  
Near-colliding mesostates (`mean_dz_before` $= 0.016068$) under identical probe $\mathbf{u}^* = [0.85, 0.75]$ diverge in true dynamics with `mean_dz_rate_diff` $= 0.088783$, giving collision amplification ratio **$K_{\text{collision,mean}} = 7.097$** (`7.096631`, median `5.555246`), whereas the 1st-order Markov predictor contracts at **$K_{\text{markov,mean}} = 0.209$** (`0.209364`, median `0.219724`)—directly demonstrating Theorem 1.1(b) on a coupled 12-variable biochemical network.

### 4.3 Kernel Compression & 3-Regime Hypoxia Hysteresis Addressing (`scripts_t1/verify_kernel_compression.py`, `0.179` s)

1. **Exponential Tail Truncation & Exact Inverse Spectral-Gap Scaling ($\Delta t = 0.05, \lambda_{\text{slow}} = 0.25, \epsilon_{\text{target}} = 10^{-2}$):**

| $\Delta_{\text{gap}}$ | $\gamma_{\text{fast}}$ | Expected Slope $-\gamma_{\text{fast}}\Delta t$ | Fitted Log-Slope | Rel. Error | $W_{\text{req}}(\epsilon=10^{-2})$ | $W_{\text{req}}\cdot \Delta_{\text{gap}}$ (Invariant) | Exp. Tail Error ($W=6 \to W=32$) | Osc. Tail Error ($W=6 \to W=32$) |
|---|---|---|---|---|---|---|---|---|
| **5** | `1.25` | `-0.0625` | `-0.064796` | `3.67%` | `73.68` | `368.41` | `0.6630 -> 0.1223` | `0.6484 -> 0.1345` |
| **10** | `2.50` | `-0.1250` | `-0.126662` | `1.33%` | `36.84` | `368.41` | `0.4441 -> 0.0163` | `0.4243 -> 0.0181` |
| **20** | `5.00` | `-0.2500` | `-0.250580` | `0.23%` | `18.42` | `368.41` | `0.2033 -> 0.0003` | `0.1926 -> 0.0003` |
| **40** | `10.00` | `-0.5000` | `-0.500059` | `0.01%` | `9.21` | `368.41` | `0.0443 -> 1.00e-7` | `0.0429 -> 1.12e-7` |

2. **Within-Window Quadrature Order ($T_W = 1.0$, $\Delta t \in \{0.2, 0.1, 0.05, 0.025, 0.0125\}$, exact integral `0.606065`):**  
   Left-Riemann error drops `0.117236 -> 0.007478` (empirical order **`0.993`**, confirming $O(\Delta t)$); Trapezoidal error drops `0.002567 -> 9.716e-6` (empirical order **`2.010`**, confirming $O(\Delta t^2)$).
3. **Effective Horizon Extension ($W = 6$):**  
   Across $\lambda_{\max} \in \{0.5, 0.8, 0.9, 0.95\}$, empirical impulse mass matches $W + \frac{\lambda_{\max}}{1 - \lambda_{\max}}$ identically (`7.000`, `10.000`, `15.000`, `24.945` vs. exact `7.0`, `10.0`, `15.0`, `25.0`; asymptotic $W + (1-\lambda_{\max})^{-1} =$ `8.0`, `11.0`, `16.0`, `26.0`).
4. **Biological Hypoxia Hysteresis 3-Regime Addressing ($3{,}000$ deterministic trials, $1{,}000$ intermediate trials; keys $[0.2, 1.0, 2.0]$, values $[0.1, 1.0, -1.0]$, $\delta_{\min} = 0.8, M_{\text{val}} = 2.0$):**
   - `PositiveScalarKernel`: overall accuracy **`33.33%`**, intermediate hypoxic-primed hit rate **`0.0%`**.
   - `SignedScalarKernel`: overall accuracy **`66.67%`**, intermediate hypoxic-primed hit rate **`0.0%`**.
   - `ScalarMetricAttention` ($s_i = -(q - k_i)^2$): overall accuracy **`100.0%`**, intermediate hypoxic-primed hit rate **`100.0%`**.
   - **Exact P1-A Soft-Attention Leakage Bound Verification:** Across $\gamma \in \{1, 3, 5, 10, 20\}$, max empirical errors (`0.63863`, `0.19352`, `0.04789`, `0.001583`, `2.489e-6`) satisfy the exact P1-A upper bounds (`1.02657`, `0.45347`, `0.15076`, `0.006624`, `1.104e-5`) with zero violations.

### 4.4 `TAN-Cell` Parameter Budget & Constructive 1D Radial MCTS Rollout (`scripts_t1/verify_tan_cell_budget.py`, `0.393` s)

1. **Parameter Accounting:** Canonical `TANCellConfig` ($M=4, N_{\text{mech}}=2, M_{\text{in}}=6, K=4, d_h=9, C_{\text{heads}}=3, d_v=3, W=6$) gives explicit parameter count `560` (`63 + 18 + 171 + 180 + 64 + 64`), matching the closed-form formula (2.6) identically (`560 == 560`). Sweep confirms `22/30` viable configurations in $[300, 1200]$ and $100\%$ strict $W$-invariance.
2. **Constructive Analytical-Weight 1D Radial MCTS Rollout ($N_{\text{cells}} = 50$ radial shells, $n_{\text{steps}} = 120$, $M = 4$ finite-volume reaction-diffusion fields):**
   - **Check 1 (Metabolic Zoning Emergence):** Rim $\text{O}_2 = 0.966$ vs. Core $\text{O}_2 = 0.095$; Rim Lactate $= 0.062$ vs. Core Lactate $= 0.861$; all $4$ zones emerge spontaneously (`Proliferating`: $4$ shells, `Quiescent`: $4$, `Hypoxic`: $14$, `Necrotic`: $28$). **`PASS`**
   - **Check 2 (Michaelis-Menten Positivity):** Minimum concentration across all $50$ shells $\times 120$ steps $= 0.0$ (`>= 0.0`); at $c_m = 0$, uptake fluxes vanish identically (`[-0.0, -0.0]`) while secretion fluxes remain non-negative (`[0.1046, 0.0425]`). **`PASS`**
   - **Check 3 (Stationary Differentiation at $S_t = 0$):** Under stationary normoxia vs. hypoxia, $S_{\max} = 0.0$ for both, yet $\mathbf{W}_{\text{drift}}\mathbf{o}_t$ + $[\mathbf{h}_t; \mathbf{u}_t]$ readouts maintain $\Delta\boldsymbol{\pi} = 1.3158$ ($\|\Delta\mathbf{h}\|_2 = 2.0248$), classifying normoxia as `Proliferating` (`0`) and hypoxia as `Hypoxic` (`2`). **`PASS`**
   - **Check 4 (Hypoxia Hysteresis vs. Markov Collapse):** Two cells arriving at identical current microenvironment $\mathbf{u}_{\text{common}}$ ($p\text{O}_2 = 0.65$) after a transient intermediate hypoxic pulse ($0.35$) vs. continuous normoxia ($0.85$) retain `tan_h_l2_gap` $= 2.0668$, `tan_pi_l2_gap` $= 1.1204$, and hypoxic probability $0.9972$ vs. $0.0824$; the memoryless Markov ablation collapses to **`0.0`** (`markov_ablation_pi_l2_gap = 0.0`). **`PASS`**
   - **Check 5 (Surprise-Gate Homeostasis):** Under bounded sub-threshold fluctuations ($\pm 0.010 < \varepsilon/2 = 0.0125$), $\max S_t = 0.0$ and $\max |\mathbf{g}_t| = 0.0$ across all $50$ test steps. **`PASS`**
