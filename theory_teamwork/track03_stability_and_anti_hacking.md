# Track 3: Long-Horizon Lyapunov Stability, Soft-to-Discrete Division Consistency & Anti-Reward-Hacking Guarantees

**Scope:** Formal first-principles mathematical analysis and deployment feasibility audit for scaling `TAN-Cell` (`M3TANCell`, $P=578$) to $N \sim 10^6$ coupled multicellular agents over $T \sim 10^3\text{--}10^4$ timesteps and deploying the virtual tissue as a high-speed verifier for RL / evolutionary drug-schedule optimization.  
**Codebase Alignment:** All equations, discretization stencils, parameter counts, and constants are derived directly from `src/tan_tissue/` (`config.py`, `models.py`, `pde.py`, `mechanics.py`, `soft_sim.py`, `hard_rollout.py`, `ground_truth.py`, `trainer.py`, `experiments/step2_generalization.py`) and strictly respect the mechanistic claim boundaries established in `tan_verify_007d0b4` (`CURRENT_RESEARCH_STATE.md`, `VALIDATION_REPORT.md`).

---

## Executive Summary & Feasibility Scorecard

### Core Verdicts

| Deployment Target | Verdict | Exact Governing Condition / Bottleneck |
|---|---|---|
| **1. Long-Horizon Coupled Rollout ($N=10^6$, $T=10^3\text{--}10^4$)** | **CONDITIONAL PASS** | **PDE & Latent State:** Patankar-IMEX RB-GS is unconditionally positive and upper-bound invariant for all $\Delta t_{\text{sub}} > 0$ when $V_{\max} \ge 0$ (Theorem 1.1). `M3TANCell` latent state $z_i$ is uniformly $L^\infty$-bounded iff $\Delta t \lambda_j < 2$ (Theorem 1.2); because `models.py:149` sets $\lambda_j = 0.10 + \text{softplus}(\lambda_{\text{raw},j})$ with **no upper cap**, $\lambda_j$ must be capped at $\le 1/\Delta t$ (or replaced by exact exponential Euler). **Mechanics (Critical Bottleneck):** At default $\Delta t = 0.25$, two-body linear repulsion exceeds both the monotonic limit $\Delta t_{\text{mono,pair}} = 0.0875$ and the period-2 oscillation limit $\Delta t_{\text{stab,pair}} = 0.175$, while a confluent $Z=6$ hexagonal cluster tightens stability by $3\times$ to $\Delta t_{\text{stab,hex}} \approx 0.0583$. Mechanical sub-stepping $M_{\text{mech}} \ge 5$ ($\Delta t_{\text{mech}} \le 0.05$) plus contact inhibition or bath-sealed starvation is mandatory (Theorem 1.3). |
| **2. Soft-Biomass $\leftrightarrow$ Hard-Discrete $10^6$-Agent Consistency** | **CONDITIONAL PASS** | Under Lipschitz dynamics and asynchronous cell-cycle phase, $W_1(\mu_N^{\text{soft}}(T), \mu_N^{\text{disc}}(T))$ converges at Monte Carlo rate $O(N^{-1/2} \log N)$ in 2D ($N^{-1/2} = 10^{-3}$ at $N=10^6$), dominated by CIC grid error $O(\Delta x) \approx 0.0317$ and any synchronous $w_{\text{div}} = 0.85$ cohort splitting bias $\delta_{\text{split}}$ (Theorem 2.1). **Breaks down** in three regimes requiring a stochastic discrete wrapper: (i) low-$N$ near-critical stochastic extinction ($N_0 \lesssim 20$), (ii) rare clonal mutations ($\epsilon_{\text{mut}} N \lesssim O(10)$), and (iii) slot-capacity overflow (`n_parents > n_vacant`, Proposition 2.2). |
| **3. Virtual Tissue as Frozen RL / Search Verifier** | **CONDITIONAL PASS** | Physics-locked `M3TANCell` ($P=578$) eliminates unphysical exploitation ($\Delta_{\text{phys-viol}} \equiv 0$, $V_{\max} \in [0, 0.004]$, bounded $-\Lambda z$), reducing Rademacher capacity scaling by $\sqrt{68{,}360 / 578} \approx 10.87\times$ vs `M1OverparamMLP` ($P=68{,}360$) and $\sim 13\text{--}131\times$ vs $P \sim 10^5\text{--}10^7$ black-box MLPs (Theorem 3.1). However, $\Delta_{\text{phys-viol}} \equiv 0$ does **not** prevent OOD biological extrapolation errors; RL search must be gated by $\sigma_{\text{ens}}$ (ensemble disagreement) and $\mathcal{D}_{\text{OOD}}$ (trajectory collision & support divergence audit) alongside $\mathcal{R}_{\text{cons}}$ (Section 3.2). |

### Verification Scorecard (Verified Live via `scripts_t3/run_all_t3.py`, `seed=20261225`)

*All quantitative checks below were independently executed and verified verbatim from `theory_teamwork/scripts_t3/t3_verification_results.json` (`ALL_PASSED=True`, runtime `66.17s`).*

| Check ID | Mathematical Claim Tested | Script | Status & Key Verified Metric |
|---|---|---|---|
| **V1a** | Explicit Euler CFL violation vs Patankar-IMEX unconditional $[0, c_{\text{ext}}]$ invariance | `exp1_pde_lyapunov_cfl.py` | **PASS** — Explicit blows up to $c_{\min}=-3.32\times 10^{12}$ ($\Delta t_{\text{sub}}=0.0625$) and $-48.70$ (stress $\Delta t_{\text{sub}}=0.005$); Patankar stays in $[2.87\times 10^{-9}, 1.000]$ up to $\Delta t_{\text{sub}}=1.0$ |
| **V1b** | `M3TANCell` $T=1000$ Lyapunov $L^\infty$ bound $B_z$ vs `M1` blowup & $\Delta t > 2/\lambda_{\max}$ | `exp1_pde_lyapunov_cfl.py` | **PASS** — `M3` contracts $z_0=10 \to 0.5130 \le B_z=1.2343$; `M1` diverges to $1{,}550.27$; unstable $\Delta t=3.777 > 3.497$ blows up to $1.036\times 10^{12}$ |
| **V1c** | Pairwise $\Delta t_{\text{mono,pair}}=0.0875$, $\Delta t_{\text{stab,pair}}=0.175$, $Z=6$ cluster $\sim 0.058$ & $T=1000$ rollout | `exp1_pde_lyapunov_cfl.py` | **PASS** — Pairwise empirical ratios match analytic to $6$ digits (`0.999999` / `1.999998`); $Z=6$ stable at `0.058` (`0.523`), unstable at `0.0875` (`1.297`); $T=1000$ `overflow=0`, `z_max=0.7017`, `c_min=0.3550` |
| **V2a** | $W_1 \propto N^{-\beta}$ ($\beta \approx 0.5$) scaling & synchronous $w_{\text{div}}$ phase-locking floor $\delta_{\text{split}}$ | `exp2_soft_to_discrete_w1.py` | **PASS** — Radial $W_1$: $0.5237 \to 0.0461$ ($N_0=100\to 10{,}000$), fitted $\beta_{\text{rad}}=0.525$, $\beta_{\text{2D}}=0.523$; sync floor $\delta_{\text{split}}=0.0608$ vs phase-distributed `0.0171` |
| **V2b** | Stochastic extinction & rare clonal mutation ($\epsilon_{\text{mut}} = 10^{-3}$) breakdown | `exp2_soft_to_discrete_w1.py` | **PASS** — $N_0=5$: $P_{\text{ext,emp}}=0.248$ vs CTMC `0.266` (Soft `0.0`); $\epsilon_{\text{mut}}=10^{-3}, N_0=200$: $82.2\%$ zero-mutant vs Poisson $e^{-0.2}=81.87\%$ |
| **V3a** | Frozen-verifier policy search exploitation gap $\Delta_{\text{hack}}$ & adversarial fine-tuning (`M3` vs `M1`/BlackBox) | `exp3_anti_reward_hacking.py` | **PASS** — Adv fine-tuning: `M3/M0` $\mathcal{R}_{\text{cons}}=0.000$ vs `M1/LargeMLP` $100\%$ neg-$V_{\max}$, $c/c_{\text{ext}}=5.683$, $\|z\|_\infty \in [3.93\times 10^{17}, 1.39\times 10^{20}]$; Frozen search `M1/LargeMLP` $100\%$ $\mathcal{R}_{\text{cons}}$ violation vs `M3` $0.0\%$ |
| **V3b** | Trust diagnostic separation ($\mathcal{R}_{\text{cons}}, \sigma_{\text{ens}}, \mathcal{D}_{\text{OOD}}$) across ID / OOD / hacked | `exp3_anti_reward_hacking.py` | **PASS** — $\mathcal{R}_{\text{cons}}$ AUROC $= 1.000$ (black-box hack vs ID); $\mathcal{D}_{\text{OOD}}$ AUROC $= 0.990$ (`M3` extreme OOD $27.57$ vs ID $2.09$, $13.21\times$ separation) |

---

## 1. Coupled PDE-Agent Positive Invariance & Lyapunov Stability

### 1.1 Exact Coupled System Specification (`tan_tissue`)

Let $\Omega = [-L, L]^2$ ($L = 1.0$) be discretized on a uniform node-centered $G \times G$ grid ($G = 64$) with grid spacing $\Delta x = \frac{2L}{G-1} = \frac{2}{63} \approx 0.03174603$. Over macro-steps $t_n = n \Delta t$ ($\Delta t = 0.25$), the system tracks $N(t_n)$ active cells ($m_i := \text{clamp}(w_i + d_i, 0, 1) \ge 10^{-3}$), each carrying position $\mathbf{x}_i^n \in [-L+r_{\text{eq}}, L-r_{\text{eq}}]^2$, viable biomass $w_i^n \in [0, 1]$, necrotic debris $d_i^n \in [0, 1]$, latent state $z_i^n \in \mathbb{R}^{d_z}$ ($d_z = 4$), and sliding sensory window $H_i^n \in \mathbb{R}^{W \times d_u}$ ($W = 5, d_u = 4$), coupled to nutrient $c^n \in \mathbb{R}^{G \times G}$ and drug $p^n \in \mathbb{R}^{G \times G}$.

Each canonical macro-step (`soft_sim.py`, `hard_rollout.py`) executes five sequential stages:

1. **Stage 1 (Sense & Overdamped Mechanics):**
   For pairwise regularized distance $r_{ij} := \sqrt{\|\mathbf{x}_i - \mathbf{x}_j\|_2^2 + 10^{-16}} + 10^{-8}$, define the bounded pairwise force scalar (`mechanics.py:48-57`):
   $$f_{\text{scalar}}(r) = \begin{cases} k_{\text{rep}}\!\left(1 - \dfrac{r}{r_{\text{eq}}}\right), & 0 < r < r_{\text{eq}}, \\[6pt] -\dfrac{k_{\text{adh}}}{\big(\tfrac{1}{2}(r_{\text{cut}} - r_{\text{eq}})\big)^2}(r - r_{\text{eq}})(r_{\text{cut}} - r), & r_{\text{eq}} \le r < r_{\text{cut}}, \\[6pt] 0, & r \ge r_{\text{cut}}, \end{cases}$$
   with $r_{\text{eq}} = 0.035$, $r_{\text{cut}} = 0.055$, $k_{\text{rep}} = 0.80$, $k_{\text{adh}} = 0.04$, $\mu_{\text{mech}} = 0.25$. Total mechanical force and normalized local crowding cue are:
   $$\mathbf{F}_{\text{mech}, i}^n = \sum_{j \ne i} m_i^n m_j^n f_{\text{scalar}}(r_{ij}^n) \frac{\mathbf{x}_i^n - \mathbf{x}_j^n}{r_{ij}^n}, \qquad \rho_{\text{loc}, i}^n = \frac{1}{6} \sum_{j \ne i,\, r_{ij}^n < r_{\text{cut}}} m_j^n \left(1 - \frac{r_{ij}^n}{r_{\text{cut}}}\right)^2.$$
   Bilinear Cloud-in-Cell (CIC) gather/gradient (`pde.py:40-80`) forms the sensory vector:
   $$u_i^n = \big[c_{\text{cell}, i}^n,\, p_{\text{cell}, i}^n,\, \rho_{\text{loc}, i}^n,\, \|\nabla c_i^n\|_2\big]^\top \in \mathbb{R}^4.$$

2. **Stage 2 (Window Shift & Cell Micro-Model):**
   The sliding window shifts deterministically: $H_i^{n+1} = [H_{i, 1:W-1}^n, u_i^n] \in \mathbb{R}^{W \times 4}$.
   - For **`M3TANCell`** ($P = 578$; identical parameter structure to `M2NoMetricTAN`):
     - Stage 1 rectified surprise gate: $\mu_i = \frac{1}{W}\sum_{\tau=0}^{W-1} H_{i,\tau}^{n+1}$, $\varepsilon = \text{softplus}(\varepsilon_{\text{raw}}) > 0$, $S_i = \text{ReLU}(u_i^n - \mu_i - \varepsilon) \in \mathbb{R}_{\ge 0}^4$.
     - 2-head attention ($m \in \{0,1\}$): $q_{i,m} = W_{q,m}[z_i^n, u_i^n] + b_{q,m} \in \mathbb{R}$, $k_{i,m,\tau} = W_{k,m} H_{i,\tau}^{n+1} + b_{k,m} \in \mathbb{R}$, $\gamma_m = \text{softplus}(\gamma_{\text{raw},m}) > 0$; `M3` uses 1D metric compatibility logits $-\gamma_m (q_{i,m} - k_{i,m,\tau})^2$ (whereas `M2` uses $+\gamma_m q_{i,m} k_{i,m,\tau}$); $\alpha_{i,m} = \text{softmax}(\text{logits}_{i,m})$, $c_{i,m} = \sum_\tau \alpha_{i,m,\tau} v_{i,m,\tau} \in \mathbb{R}^2$, $C_i = [c_{i,0}, c_{i,1}] \in \mathbb{R}^4$.
     - Bias-free surprise injection: $g_i = \tanh(W_s S_i)$, $A_{\text{surp}, i} = g_i \odot C_i$.
     - Dissipative latent update (`models.py:146-150`, `hard_rollout.py:789-792`):
       $$z_i^{n+1} = z_i^n + \Delta t\big(-\lambda \odot z_i^n + \alpha_z \odot \phi_e(e_i^n)\big), \qquad e_i^n = [u_i^n, C_i, A_{\text{surp}, i}, z_i^n] \in \mathbb{R}^{16},$$
       where $\lambda = 0.10 + \text{softplus}(\lambda_{\text{raw}}) \in [0.10, \infty)^4$, $\alpha_z = \text{softplus}(\alpha_{z,\text{raw}}) \in (0, \infty)^4$, and $\phi_e = \text{state\_mlp}(e_i^n) \in (-1, 1)^4$ (final `Tanh` activation).
     - Physics-locked phenotypic readout (`models.py:97-107`):
       $$V_{\max,i} = V_{\max,\text{cap}}\sigma(\ell_{i,0}), \quad r_{\text{prol},i} = r_{\text{prol,cap}}\sigma(\ell_{i,1}), \quad r_{\text{death},i} = r_{\text{death,cap}}\sigma(\ell_{i,2}), \quad \chi_i = \chi_{\text{cap}}\tanh(\ell_{i,3}),$$
       with $(V_{\max,\text{cap}}, r_{\text{prol,cap}}, r_{\text{death,cap}}, \chi_{\text{cap}}) = (0.0040, 0.60, 0.80, 0.15)$ and $\ell_i = \text{readout\_mlp}([z_i^{n+1}, u_i^n])$.
   - For **`M0MarkovMLP`** ($P = 588$): $z_i^{n+1} \equiv 0$, $H_i$ unused, 3-layer `Tanh` MLP $4 \to 24 \to 16 \to 4$ with identical physical locks.
   - For **`M1OverparamMLP`** ($P = 68{,}360$): 4-layer `SiLU` MLP $28 \to 192 \to 192 \to 128 \to 8$ on $[u_i^n, H_i^{n+1}, z_i^n]$; unconstrained $z_i^{n+1} = z_i^n + \Delta t\,\text{raw}_{0:4}$ (no $-\lambda z$ damping) and soft-saturated outputs $20\tanh(\text{raw}_{4:8}/20)$ (no non-negativity lock).

3. **Stage 3 (Patankar-IMEX RB-GS PDE Sub-Stepping):**
   With $M_{\text{pde}} = 4$ sub-steps ($\Delta t_{\text{sub}} = \Delta t / M_{\text{pde}} = 0.0625$), $K_{\text{rb}} = 12$ Red-Black Gauss-Seidel (RB-GS) sweeps per sub-step, $\alpha_c = \frac{D_c \Delta t_{\text{sub}}}{\Delta x^2} = \frac{0.025 \times 0.0625}{(2/63)^2} \approx 1.55039$, $\alpha_p = \alpha_c$, density-sealed bath exchange $\gamma_{ij} = \gamma_0 \exp(-\rho_{m,ij}/\rho_{\text{seal}})$ ($\gamma_0 = 20.0, \rho_{\text{seal}} = 120.0$, $\rho_m = \text{CIC\_splat}(x, m)$), and explicit-source / implicit-sink splitting ($V_+ = \max(V_{\max}, 0), V_- = \max(-V_{\max}, 0)$):
   $$\kappa_{c} = \text{CIC\_splat}\!\left(x, w \frac{V_+}{K_m + c_{\text{cell}}^n}\right) \ge 0, \qquad s_{c,-} = \text{clamp}\!\left(\text{CIC\_splat}\!\left(x, w \frac{V_- c_{\text{cell}}^n}{K_m + c_{\text{cell}}^n}\right), 0, 20\right).$$
   Every interior node $(i,j) \in \{1, \dots, G-2\}^2$ advances over sub-step $m \in \{0, \dots, M_{\text{pde}}-1\}$ via:
   $$\big(1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) + 4\alpha_c\big) c_{ij}^{(m+1)} - \alpha_c \sum_{\text{nbr}} c_{\text{nbr}}^{(m+1)} = c_{ij}^{(m)} + \Delta t_{\text{sub}}(\gamma_{ij} c_{\text{ext}} + s_{c,-,ij}),$$
   with Dirichlet boundary $c|_{\partial\Omega} = c_{\text{ext}}$. Drug $p$ solves the analogous system with $\kappa_p = \text{CIC\_splat}(x, w\frac{V_{p,\max}}{K_{mp}+p_{\text{cell}}^n}) \ge 0$, linear clearance $\lambda_p = 0.05$, and zero internal source ($s_{p,-} \equiv 0$). Notice `pde.py:209-227` freezes $\rho_m, \gamma_{ij}, c_{\text{cell}}^n, \kappa_c, \kappa_p, s_{c,-}$ once per macro-step across all $M_{\text{pde}}$ sub-steps and $K_{\text{rb}}$ sweeps.

4. **Stage 4 (Position Update):**
   $$\mathbf{x}_i^{n+1} = \Pi_{[-L+r_{\text{eq}}, L-r_{\text{eq}}]^2}\!\left(\mathbf{x}_i^n + \Delta t\left(\mu_{\text{mech}}\mathbf{F}_{\text{mech}, i}^n + w_i^n \chi_i \frac{\nabla c_i^n}{\sqrt{\|\nabla c_i^n\|_2^2 + \epsilon_g^2}}\right)\right), \quad \epsilon_g = 0.05.$$

5. **Stage 5 (Biomass, Debris & Deterministic Mitosis):**
   $$w_i^{\text{pre}} = \text{clamp}\big(w_i^n + \Delta t(r_{\text{prol}, i} - r_{\text{death}, i})w_i^n,\, 0, 1\big), \qquad d_i^{n+1} = \text{clamp}\big(d_i^n + \Delta t(\eta_{\text{deb}} r_{\text{death}, i} w_i^n - \lambda_{\text{clr}} d_i^n),\, 0, 1\big),$$
   with $\eta_{\text{deb}} = 0.85, \lambda_{\text{clr}} = 0.02$. Cells with $w_i^{\text{pre}} \ge w_{\text{div}} = 0.85$ split into vacant slots ($w_i \leftarrow \frac{1}{2}w_i^{\text{pre}}, w_{\text{new}} = \frac{1}{2}w_i^{\text{pre}}, d_{\text{new}} = 0, z_{\text{new}} = z_i^{n+1}, H_{\text{new}} = H_i^{n+1}$, displaced by $0.015\hat{\mathbf{u}}$).

---

### 1.2 Theorem 1.1: Patankar-IMEX $M$-Matrix Positivity & Upper-Bound Invariance

> **Theorem 1.1 (Unconditional Box Invariance of the Patankar-IMEX RB-GS Solver).**  
> *Assume $c^0 \ge 0$, $p^0 \ge 0$, external schedules $c_{\text{ext}}(t) \ge 0$, $p_{\text{ext}}(t) \ge 0$, $w_i \ge 0$, $d_i \ge 0$, and $K_m, K_{mp}, \gamma_0, \lambda_p > 0$. Define the running bath maxima*
> $$c_{\max}(t_n) := \max\!\left(\|c^0\|_\infty,\, \max_{0 \le k < n} c_{\text{ext}}(t_k)\right), \qquad p_{\max}(t_n) := \max\!\left(\|p^0\|_\infty,\, \max_{0 \le k < n} p_{\text{ext}}(t_k)\right).$$
> *Then:*
> 1. *For any physics-locked micro-model satisfying $V_{\max,i} \ge 0$ (`M3TANCell`, `M2NoMetricTAN`, `M0MarkovMLP`, `GroundTruthMicroModel`), $s_{c,-} \equiv 0$, and the exact linear system in Stage 3 is governed by a strictly diagonally dominant $M$-matrix $A_c$. Moreover, every individual Red-Black Gauss-Seidel sweep $k = 1, \dots, K_{\text{rb}}$ across every sub-step $m = 1, \dots, M_{\text{pde}}$ preserves the invariant box:*
>    $$0 \le c_{ij}^{(n, m, k)} \le c_{\max}(t_{n+1}), \qquad 0 \le p_{ij}^{(n, m, k)} \le p_{\max}(t_{n+1}) \qquad \forall (i,j) \in \{0,\dots,G-1\}^2,$$
>    *unconditionally for **all** $\Delta t_{\text{sub}} > 0$, **all** grid resolutions $G \ge 3$, and **all** cell counts $N \ge 0$.*
> 2. *By contrast, an Explicit Euler discretization of the same operator requires the strict CFL bound*
>    $$\alpha_c + \frac{\Delta t_{\text{sub}}}{4}(\gamma_{ij} + \kappa_{c,ij}) \le \frac{1}{4} \iff \Delta t_{\text{sub}} \le \Delta t_{\text{CFL,exp}} := \frac{1}{\frac{4 D_c}{\Delta x^2} + \max_{i,j}(\gamma_{ij} + \kappa_{c,ij})},$$
>    *which is violated both at the default $\Delta t_{\text{sub}} = 0.0625$ ($\alpha_c \approx 1.55039 > 0.25$) and at smaller $\Delta t_{\text{sub}}$ under dense cell clustering ($\kappa_{c,ij} \gg 1$).*
> 3. *For an unconstrained model (`M1OverparamMLP`) capable of $V_{\max,i} < 0$, $s_{c,-} > 0$ breaks upper-bound invariance: $c_{ij}$ remains $\ge 0$ (positivity survives via $A_c^{-1} > 0$) but can exceed $c_{\max}(t_{n+1})$, creating artificial nutrient mass inside the tissue.*

#### Proof of Theorem 1.1

**Step 1 ($M$-Matrix Structure & Exact Sub-Step Invariance).**  
Order the $M = (G-2)^2$ interior grid nodes $(i,j) \in \{1,\dots,G-2\}^2$ into a vector $\mathbf{c}_{\text{int}} \in \mathbb{R}^M$. Moving Dirichlet boundary terms $c|_{\partial\Omega} = c_{\text{ext}}$ to the right-hand side (`pde.py:118`), the Stage 3 sub-step linear system reads $A_c \mathbf{c}_{\text{int}}^{(m+1)} = \mathbf{b}^{(m)}$, where the entries of $A_c \in \mathbb{R}^{M \times M}$ are:
$$(A_c)_{(ij),(ij)} = d_{ij} := 1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) + 4\alpha_c, \qquad (A_c)_{(ij),(i'j')} = -\alpha_c \quad \text{if } |i-i'| + |j-j'| = 1,$$
and $0$ otherwise. Because $c_{\text{cell}}^n = \text{clamp}(\text{CIC\_gather}(c^n, x), 0) \ge 0$, $w_k \ge 0$, $V_+ = \text{ReLU}(V_{\max}) \ge 0$, and CIC bilinear stencil weights $a_{00}, a_{10}, a_{01}, a_{11} \ge 0$, we have $\kappa_{c,ij} \ge 0$ and $\gamma_{ij} = \gamma_0 e^{-\rho_{m,ij}/\rho_{\text{seal}}} > 0$. Since $\alpha_c > 0$:
1. Off-diagonal entries of $A_c$ are $\le 0$, so $A_c$ is a $Z$-matrix.
2. Each interior node has $n_{\text{int}}(i,j) \in \{2, 3, 4\}$ interior neighbors and $4 - n_{\text{int}}(i,j)$ Dirichlet boundary neighbors. Hence the row diagonal dominance margin is:
   $$d_{ij} - \sum_{(i'j') \ne (ij)} |(A_c)_{(ij),(i'j')}| = 1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) + \big(4 - n_{\text{int}}(i,j)\big)\alpha_c \ge 1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) > 1.$$
Thus $A_c$ is strictly diagonally dominant with positive diagonal and non-positive off-diagonals; by the Ostrowski / $M$-matrix theorem, $A_c$ is a nonsingular $M$-matrix satisfying $A_c^{-1} > 0$ entrywise.

When $V_{\max,k} \ge 0$ for all cells, $V_- \equiv 0 \implies s_{c,-} \equiv 0$. The right-hand side is $b_{ij}^{(m)} = c_{ij}^{(m)} + \Delta t_{\text{sub}}\gamma_{ij} c_{\text{ext}} + \alpha_c \sum_{\text{bnd nbr}} c_{\text{ext}} \ge 0$, so the exact sub-step solution satisfies $\mathbf{c}_{\text{int}}^{(m+1)} = A_c^{-1}\mathbf{b}^{(m)} \ge 0$. For the upper bound, let $\mathbf{1} \in \mathbb{R}^M$ be the all-ones vector and define $C^* := c_{\max}(t_{n+1})$. Assuming $\mathbf{c}_{\text{int}}^{(m)} \le C^* \mathbf{1}$:
$$\big(A_c(C^* \mathbf{1}) - \mathbf{b}^{(m)}\big)_{ij} = C^*\big(1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) + (4 - n_{\text{int}})\alpha_c\big) - c_{ij}^{(m)} - \Delta t_{\text{sub}}\gamma_{ij} c_{\text{ext}} - (4 - n_{\text{int}})\alpha_c c_{\text{ext}}$$
$$= (C^* - c_{ij}^{(m)}) + \Delta t_{\text{sub}}\gamma_{ij}(C^* - c_{\text{ext}}) + \Delta t_{\text{sub}}\kappa_{c,ij} C^* + (4 - n_{\text{int}})\alpha_c(C^* - c_{\text{ext}}) \ge 0,$$
because $C^* \ge \max(c_{ij}^{(m)}, c_{\text{ext}})$ and $\kappa_{c,ij} \ge 0$. Left-multiplying by $A_c^{-1} > 0$ preserves inequality: $\mathbf{c}_{\text{int}}^{(m+1)} = A_c^{-1}\mathbf{b}^{(m)} \le C^* \mathbf{1}$.

**Step 2 (Sweep-by-Sweep Convex-Combination Invariance of Truncated RB-GS).**  
Crucially, `pde.py` executes a finite $K_{\text{rb}} = 12$ sweeps of Red-Black Gauss-Seidel rather than exact $A_c^{-1}$ inversion. Because $A_c$ is symmetric positive definite with positive off-diagonal split, RB-GS is guaranteed to preserve the invariant box $[0, C^*]$ at **every finite sweep** $k$. Indeed, at any red or black interior node $(i,j)$ during sub-step $m$, `_rb_gs_batched_jit` (`pde.py:120-139`) evaluates:
$$c_{ij}^{\text{new}} = \frac{c_{ij}^{(m)} + \Delta t_{\text{sub}}\gamma_{ij} c_{\text{ext}} + \alpha_c \sum_{\text{nbr}=1}^4 c_{\text{nbr}}^{\text{curr}}}{1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) + 4\alpha_c},$$
where boundary neighbors equal $c_{\text{ext}} \in [0, C^*]$ and previously updated interior neighbors lie in $[0, C^*]$ by induction. Because $\kappa_{c,ij} \ge 0$, the denominator is $D_{ij} \ge 1 + \Delta t_{\text{sub}}\gamma_{ij} + 4\alpha_c > 0$. Writing $c_{ij}^{\text{new}}$ as a sub-convex combination of non-negative terms bounded by $C^*$:
$$0 \le c_{ij}^{\text{new}} \le \frac{1 + \Delta t_{\text{sub}}\gamma_{ij} + 4\alpha_c}{1 + \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) + 4\alpha_c} C^* \le C^*.$$
Since `pde.py` freezes $\kappa_c$ and $\gamma_{\text{bath}}$ per macro-step, this holds identically for every sub-step $m=1,\dots,M_{\text{pde}}$ and every sweep $k=1,\dots,K_{\text{rb}}$. Replacing $(c, \gamma, \kappa_c, c_{\text{ext}})$ with $(p, \gamma + \lambda_p, \kappa_p, p_{\text{ext}})$ and noting $s_{p,-} \equiv 0$ yields $0 \le p_{ij}^{(n,m,k)} \le p_{\max}(t_{n+1})$ identically (and the extra linear decay $\lambda_p = 0.05 > 0$ only strengthens the denominator).

**Step 3 (Explicit Euler CFL Breakdown & `M1` Upper-Bound Violation).**  
For Explicit Euler on the same frozen-coefficient stencil:
$$c_{ij}^{m+1} = \big(1 - 4\alpha_c - \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij})\big) c_{ij}^m + \alpha_c \sum_{\text{nbr}=1}^4 c_{\text{nbr}}^m + \Delta t_{\text{sub}}\gamma_{ij} c_{\text{ext}}.$$
Non-negativity of all stencil weights (a necessary and sufficient condition for $L^\infty$ monotonicity / positivity preservation over arbitrary non-negative $c^m$) requires $1 - 4\alpha_c - \Delta t_{\text{sub}}(\gamma_{ij} + \kappa_{c,ij}) \ge 0$, i.e.:
$$\alpha_c + \frac{\Delta t_{\text{sub}}}{4}(\gamma_{ij} + \kappa_{c,ij}) \le \frac{1}{4} \iff \Delta t_{\text{sub}} \le \frac{1}{\frac{4D_c}{\Delta x^2} + \max_{i,j}(\gamma_{ij} + \kappa_{c,ij})}.$$
With `SimConfig` constants ($D_c = 0.025, \Delta x = 2/63$), $\frac{4D_c}{\Delta x^2} = 0.10 \times (63/2)^2 = 99.225$. Even with zero cells ($\kappa_c = 0, \gamma = \gamma_0 = 20$), explicit stability requires $\Delta t_{\text{sub}} \le \frac{1}{119.225} \approx 0.008387$, whereas default $\Delta t_{\text{sub}} = 0.0625$ yields $\alpha_c = 1.55039 > 0.25$ (amplification factor $1 - 8\alpha_c \approx -11.40$ at the checkerboard mode $(\pi,\pi)$). Even if $\Delta t_{\text{sub}}$ is reduced to $0.005$ ($\alpha_c \approx 0.124 < 0.25$), a dense cell cluster yielding $\kappa_{c,ij} > \frac{1 - 4(0.124)}{0.005} - \gamma_{ij} \approx 100.8 - \gamma_{ij}$ immediately breaks Explicit Euler positivity ($c_{\min} < 0$), whereas Patankar-IMEX remains unconditionally in $[0, c_{\max}]$.

Finally, if `M1OverparamMLP` outputs $V_{\max,k} < 0$, then $s_{c,-,ij} > 0$ injects an explicit positive source on the RHS, raising the steady-state interior fixed point above $c_{\text{ext}}$ whenever $s_{c,-,ij} > \kappa_{c,ij} c_{\text{ext}} + \gamma_{ij}(c - c_{\text{ext}})$ (producing $c_{\max} > c_{\text{ext}}$, i.e. artificial nutrient synthesis). $\blacksquare$

---

### 1.3 Theorem 1.2: Uniform-in-Time $L^\infty$ Latent Boundedness & Lyapunov Function

> **Theorem 1.2 (Discrete Lyapunov Contraction & Exact Stability Regimes of Latent State $z_i$).**  
> *Consider the `M3TANCell` / `M2NoMetricTAN` latent state update (`models.py:147-150`, `hard_rollout.py:789-792`):*
> $$z_{i,j}^{n+1} = (1 - \Delta t\,\lambda_j) z_{i,j}^n + \Delta t\,\alpha_{z,j}\phi_{e,j}(e_i^n), \qquad j \in \{0,1,2,3\},$$
> *where $\lambda_j = 0.10 + \text{softplus}(\lambda_{\text{raw},j}) \ge 0.10$, $\alpha_{z,j} = \text{softplus}(\alpha_{z,\text{raw},j}) > 0$, and $|\phi_{e,j}(e_i^n)| < 1$ identically for all inputs $e_i^n \in \mathbb{R}^{16}$. Define the continuous equilibrium radius $B_{z,j} := \alpha_{z,j} / \lambda_j$ and $B_z := \max_j B_{z,j}$. Under arbitrary bounded or unbounded inputs $\{u_i^n\}_{n \ge 0}$:*
> 1. **Monotonic Contraction Regime ($0 < \Delta t\,\lambda_j \le 1$):** *The coordinate box $\mathcal{B}_z := \prod_{j=0}^3 [-B_{z,j}, B_{z,j}]$ is positively invariant, and the discrete Lyapunov excess $V_j(z_{i,j}) := \max(|z_{i,j}| - B_{z,j}, 0)$ decays strictly geometrically:*
>    $$V_j(z_{i,j}^{n+1}) \le (1 - \Delta t\,\lambda_j) V_j(z_{i,j}^n), \qquad \|z_i^n\|_\infty \le \max\!\left(\|z_i^0\|_\infty,\, B_z\right) \quad \forall n \ge 0,$$
>    *with $\limsup_{n\to\infty} |z_{i,j}^n| \le B_{z,j} \le B_z$.*
> 2. **Over-Damped Oscillatory / Inflated Regime ($1 < \Delta t\,\lambda_j < 2$):** *Let $\mu_j := \Delta t\,\lambda_j - 1 \in (0, 1)$. The update remains globally bounded in $L^\infty$, but the positively invariant radius inflates strictly above $B_{z,j}$ to:*
>    $$R_j^{\text{infl}} := \frac{\Delta t\,\alpha_{z,j}}{2 - \Delta t\,\lambda_j} = \frac{\Delta t\,\lambda_j}{2 - \Delta t\,\lambda_j} B_{z,j} > B_{z,j},$$
>    *with Lyapunov excess $V_j^{\text{infl}}(z) := \max(|z| - R_j^{\text{infl}}, 0)$ contracting at rate $\mu_j = |1 - \Delta t\,\lambda_j| < 1$.*
> 3. **Divergence Regime ($\Delta t\,\lambda_j \ge 2 \iff \Delta t \ge 2/\lambda_{\max}$):** *The linear contraction factor satisfies $|1 - \Delta t\,\lambda_j| \ge 1$. Under constant or adversarial alternating forcing $\phi_{e,j}(e_i^n) \to (-1)^n \operatorname{sgn}(z_{i,j}^0)$, $|z_{i,j}^n|$ grows linearly at $\Delta t\,\lambda_j = 2$ and exponentially as $(\Delta t\,\lambda_j - 1)^n$ for $\Delta t\,\lambda_j > 2$. Because `models.py:149` enforces $\lambda_j \ge 0.10$ without an upper cap, $\lambda_j < 2/\Delta t$ is not structurally enforced by the raw parameterization.*
> 4. **Non-Dissipative Contrast (`M1OverparamMLP`):** *Since `M1OverparamMLP` updates $z_i^{n+1} = z_i^n + \Delta t\,\text{raw}_{0:4}$ ($\lambda_j \equiv 0$, unbounded linear output layer), persistent non-zero drift yields secular divergence $\|z_i^n\|_\infty = \Theta(n \Delta t)$ without finite-norm equilibrium.*
> 5. **Markov Sufficiency Boundary (TAN-I Claim Discipline):** *Uniform $L^\infty$ boundedness of $z_i^n$ does **not** imply that $z_i^n$ alone is state-sufficient. Per `tan_verify_007d0b4/CURRENT_RESEARCH_STATE.md` (Phase 1 natural collision audit), two histories with identical latent $z_i^n$ (or identical scalar potential) and distinct sliding windows $H_i^n \in \mathbb{R}^{W \times d_u}$ can diverge under identical future inputs $u_i^{n+k}$; the Markov-sufficient microscopic state is the joint pair $(z_i^n, H_i^n)$.*

#### Proof of Theorem 1.2

Because `state_mlp` ends with `nn.Tanh()` (`models.py:83`) and the Numba kernel applies `math.tanh(phi)` (`hard_rollout.py:789-792`), $|\phi_{e,j}(e_i^n)| < 1$ holds unconditionally for every $e_i^n \in \mathbb{R}^{16}$, regardless of how large $u_i^n$ or $z_i^n$ is (provided floating-point finiteness holds prior to step $n$).

**Case 1 ($0 < \Delta t\,\lambda_j \le 1$).**  
Write $c_j := \Delta t\,\lambda_j \in (0, 1]$ and $s_{i,j}^n := B_{z,j}\,\phi_{e,j}(e_i^n) \in (-B_{z,j}, B_{z,j})$. Then:
$$z_{i,j}^{n+1} = (1 - c_j) z_{i,j}^n + c_j s_{i,j}^n.$$
Since $1 - c_j \ge 0$ and $c_j > 0$, taking absolute values and applying the triangle inequality gives:
$$|z_{i,j}^{n+1}| \le (1 - c_j)|z_{i,j}^n| + c_j B_{z,j}.$$
Subtracting $B_{z,j}$ from both sides:
$$|z_{i,j}^{n+1}| - B_{z,j} \le (1 - c_j)\big(|z_{i,j}^n| - B_{z,j}\big) \le (1 - c_j)\max\!\big(|z_{i,j}^n| - B_{z,j},\, 0\big).$$
Since the RHS is non-negative, taking $\max(\cdot, 0)$ yields $V_j(z_{i,j}^{n+1}) \le (1 - \Delta t\,\lambda_j) V_j(z_{i,j}^n)$. In particular, if $|z_{i,j}^0| \le B_{z,j}$ then $V_j(z_{i,j}^0) = 0 \implies |z_{i,j}^n| \le B_{z,j}$ for all $n \ge 0$; for general $z_i^0$, induction yields $|z_{i,j}^n| \le B_{z,j} + (1 - \Delta t\,\lambda_j)^n \max(|z_{i,j}^0| - B_{z,j}, 0) \le \max(|z_{i,j}^0|, B_{z,j})$ and $\limsup_{n\to\infty}|z_{i,j}^n| \le B_{z,j}$. Moreover, daughter mitosis (`z_new = z_parent`) copies an element already inside the bound, preserving $\|z(t_n)\|_\infty \le \max(\|z(0)\|_\infty, B_z)$ across all division events.

**Case 2 ($1 < \Delta t\,\lambda_j < 2$).**  
Here $1 - \Delta t\,\lambda_j = -\mu_j$ with $\mu_j = \Delta t\,\lambda_j - 1 \in (0, 1)$. By triangle inequality:
$$|z_{i,j}^{n+1}| \le \mu_j |z_{i,j}^n| + \Delta t\,\alpha_{z,j}.$$
By definition $R_j^{\text{infl}} = \frac{\Delta t\,\alpha_{z,j}}{1 - \mu_j} = \frac{\Delta t\,\alpha_{z,j}}{2 - \Delta t\,\lambda_j}$, so $\mu_j R_j^{\text{infl}} + \Delta t\,\alpha_{z,j} = R_j^{\text{infl}}$. Subtracting $R_j^{\text{infl}}$ yields:
$$|z_{i,j}^{n+1}| - R_j^{\text{infl}} \le \mu_j\big(|z_{i,j}^n| - R_j^{\text{infl}}\big) \implies V_j^{\text{infl}}(z_{i,j}^{n+1}) \le \mu_j V_j^{\text{infl}}(z_{i,j}^n).$$
Notice $\frac{\Delta t\,\lambda_j}{2 - \Delta t\,\lambda_j} > 1$ for all $\Delta t\,\lambda_j \in (1, 2)$, so $R_j^{\text{infl}} > B_{z,j}$ strictly, and as $\Delta t\,\lambda_j \to 2^-$, $R_j^{\text{infl}} \to \infty$.

**Case 3 ($\Delta t\,\lambda_j \ge 2$).**  
Let $z_{i,j}^0 > 0$ and take an alternating input sequence inducing $\phi_{e,j}(e_i^n) = (-1)^{n+1}\delta$ with $\delta \in (0, 1)$ (achievable because $\phi_e$ depends on $z_i^n$ and $u_i^n$). Since $1 - \Delta t\,\lambda_j = -\mu_j$ with $\mu_j \ge 1$, signs alternate every step: $z_{i,j}^n = (-1)^n |z_{i,j}^n|$ with:
$$|z_{i,j}^{n+1}| = \mu_j |z_{i,j}^n| + \Delta t\,\alpha_{z,j} \delta.$$
For $\mu_j = 1$ ($\Delta t\,\lambda_j = 2$), $|z_{i,j}^n| = |z_{i,j}^0| + n \Delta t\,\alpha_{z,j}\delta \to \infty$; for $\mu_j > 1$, $|z_{i,j}^n| \ge \mu_j^n |z_{i,j}^0| \to \infty$ exponentially.

**Cases 4 & 5.**  
In `M1OverparamMLP`, `raw = self.mlp(inp)` has an unconstrained final `nn.Linear(128, 8)` (`models.py:229`), so $\text{raw}_{0:4}$ has no $-\lambda z$ restoring term; any constant non-zero bias or steady activation drives $z_i^n = z_i^0 + \Delta t \sum_{k=0}^{n-1} \text{raw}_{0:4}^k = O(n\Delta t)$. Conversely, in `M3TANCell`, even with $\|z_i^n\|_\infty \le B_z$ and $H_i^n \in \mathbb{R}^{W \times 4}$, $z_i^n$ compresses past inputs through a 4D bottleneck with finite decay $\lambda \ge 0.10$, so identical $z_i^n$ can correspond to distinct $H_i^n$ windows that trigger distinct attention readouts $C_i$ on subsequent steps. $\blacksquare$

---

### 1.4 Theorem 1.3: Mechanical Boundedness, Finite Packing Density & Sub-Stepping Hierarchy

> **Theorem 1.3 (Mechanical Stability, Domain Containment, and Packing Saturation).**  
> *Let cell positions evolve under Stage 4 (`soft_sim.py:209-214`, `hard_rollout.py:1570-1581`) with constants $r_{\text{eq}} = 0.035$, $r_{\text{cut}} = 0.055$, $k_{\text{rep}} = 0.80$, $k_{\text{adh}} = 0.04$, $\mu_{\text{mech}} = 0.25$, $\chi_{\text{cap}} = 0.15$.*
> 1. **Domain Containment & Non-Singularity:** *For all $N \ge 1$ and $\Delta t > 0$, $|f_{\text{scalar}}(r)| \le \max(k_{\text{rep}}, k_{\text{adh}}) = 0.80$ is globally bounded as $r \to 0^+$ (no $1/r^p$ singularity), cellular velocity is bounded by $\|\mathbf{v}_i\|_\infty \le \mu_{\text{mech}} k_{\text{rep}} N_{\text{nbr},i} + \chi_{\text{cap}}$, and the projection $\Pi_{[-L+r_{\text{eq}}, L-r_{\text{eq}}]^2}$ enforces $\mathbf{x}_i^n \in [-0.965, 0.965]^2$ for all $n \ge 0$.*
> 2. **Two-Body Step-Size Thresholds (Factor-of-2 Relative Kinematics):** *For an isolated compressed pair ($m_1 = m_2 = 1$, $r = \|\mathbf{x}_1 - \mathbf{x}_2\|_2 < r_{\text{eq}}$, zero chemotaxis), equal and opposite forces yield $\dot{r} = -\frac{2\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}(r - r_{\text{eq}})$. Under forward Euler sub-step $\Delta t_{\text{mech}}$,*
>    $$r^{n+1} - r_{\text{eq}} = \left(1 - \frac{2\Delta t_{\text{mech}} \mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}\right)(r^n - r_{\text{eq}}), \qquad \frac{|\Delta r|}{|r_{\text{eq}} - r^n|} = \frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}},$$
>    *yielding exact two-body thresholds:*
>    $$\Delta t_{\text{mono,pair}} = \frac{r_{\text{eq}}}{2\mu_{\text{mech}} k_{\text{rep}}} = \frac{0.035}{2(0.25)(0.80)} = 0.0875, \qquad \Delta t_{\text{stab,pair}} = \frac{r_{\text{eq}}}{\mu_{\text{mech}} k_{\text{rep}}} = 0.175.$$
>    *At default $\Delta t = 0.25$, $|\Delta r|/|r_{\text{eq}}-r| = 20/7 \approx 2.857 > 2.0$, causing pairwise oscillatory overshoot.*
> 3. **Confluent Hexagonal Cluster ($Z = 6$) Stiffness & Stability Limit:** *For a 2D confluent triangular/hexagonal lattice with coordination $Z=6$, spacing $r_{\text{eq}}$, and $m_i = 1$, the maximum eigenvalue of the linearized mobility-Hessian dynamical matrix occurs at the Brillouin-zone $M$-point and equals $\lambda_{\max,\text{hex}} = \frac{6\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}} = 3 \lambda_{\max,\text{pair}}$. Consequently, linear stability requires:*
>    $$\Delta t_{\text{stab,hex}} = \frac{2}{\lambda_{\max,\text{hex}}} = \frac{r_{\text{eq}}}{3\mu_{\text{mech}} k_{\text{rep}}} = \frac{0.035}{0.60} \approx 0.05833, \qquad \Delta t_{\text{mono,hex}} = \frac{1}{\lambda_{\max,\text{hex}}} = \frac{r_{\text{eq}}}{6\mu_{\text{mech}} k_{\text{rep}}} \approx 0.02917.$$
> 4. **Necessary & Sufficient Condition for Finite Tissue Packing Density:** *Because pairwise repulsion is soft-core capped ($f_{\text{rep}}(r) \le k_{\text{rep}} = 0.80$), $M$ overlapping neighbors in a spheroid core produce at most $O(M \mu_{\text{mech}} k_{\text{rep}})$ outward stress per cell, whereas an outer rim of $K$ proliferating, chemotactically inward-migrating cells exerts cumulative radial inward pressure scaling as $O(K_{\text{layers}} \chi_{\text{cap}})$ (or unbounded cell accumulation if $r_{\text{prol}} > r_{\text{death}}$ persists everywhere). Therefore, soft-core mechanics **alone** cannot enforce finite packing density $\rho_{\max} < \infty$; finite packing density requires either:*
>    - *(a) **Contact inhibition:** $r_{\text{prol}}(\rho_{\text{loc}}, c, p) \le r_{\text{death}}(\rho_{\text{loc}}, c, p)$ for $\rho_{\text{loc}} \ge \rho_{\text{crit}}$, or*
>    - *(b) **Bath-sealed nutrient starvation:** $\gamma_{\text{bath}}(\rho_m) = \gamma_0 e^{-\rho_m / \rho_{\text{seal}}} \to 0$ as local areal mass density $\rho_m$ grows, driving $c \to 0$ in the core until hypoxic/anoxic death balances proliferation ($r_{\text{death}} > r_{\text{prol}}$).*

#### Proof of Theorem 1.3

**Part 1 (Bounds & Domain Invariance).**  
For $0 < r < r_{\text{eq}}$, $f_{\text{scalar}}(r) = k_{\text{rep}}(1 - r/r_{\text{eq}}) \in (0, k_{\text{rep}})$ and $\frac{\mathbf{x}_i - \mathbf{x}_j}{r_{ij}}$ has norm $\le 1$ (since $r_{ij} = \sqrt{\|\mathbf{x}_i-\mathbf{x}_j\|^2 + 10^{-16}} + 10^{-8} > \|\mathbf{x}_i-\mathbf{x}_j\|$). For $r_{\text{eq}} \le r < r_{\text{cut}}$, the quadratic $-4 k_{\text{adh}}(r-r_{\text{eq}})(r_{\text{cut}}-r)/(r_{\text{cut}}-r_{\text{eq}})^2$ attains its minimum $-k_{\text{adh}}$ at the midpoint $r = \frac{1}{2}(r_{\text{eq}}+r_{\text{cut}})$. Hence $|f_{\text{scalar}}(r)| \le k_{\text{rep}} = 0.80$ everywhere. Since $m_i, w_i \in [0, 1]$ and $\left\|\frac{\nabla c_i}{\sqrt{\|\nabla c_i\|^2 + \epsilon_g^2}}\right\|_2 < 1$, each cell's instantaneous velocity is finite and bounded, and the coordinate clamp guarantees $\mathbf{x}_i^n \in [-(L-r_{\text{eq}}), L-r_{\text{eq}}]^2$.

**Part 2 (Two-Body Factor of 2).**  
Place two unit-mass cells ($m_1 = m_2 = 1$) at $\mathbf{x}_1, \mathbf{x}_2$ with $0 < r = \|\mathbf{x}_1 - \mathbf{x}_2\|_2 < r_{\text{eq}}$ (ignoring the $10^{-8}$ regularization). Setting $\hat{\mathbf{u}} = (\mathbf{x}_1 - \mathbf{x}_2)/r$, the updates are:
$$\mathbf{x}_1^{n+1} = \mathbf{x}_1^n + \Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}\!\left(1 - \frac{r^n}{r_{\text{eq}}}\right)\hat{\mathbf{u}}, \qquad \mathbf{x}_2^{n+1} = \mathbf{x}_2^n - \Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}\!\left(1 - \frac{r^n}{r_{\text{eq}}}\right)\hat{\mathbf{u}}.$$
Subtracting gives $\mathbf{x}_1^{n+1} - \mathbf{x}_2^{n+1} = \big[r^n + 2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}(1 - r^n/r_{\text{eq}})\big]\hat{\mathbf{u}}$. Provided the bracket stays non-negative (i.e., cells do not pass through each other in a single step), subtracting $r_{\text{eq}}$ gives:
$$r^{n+1} - r_{\text{eq}} = \left(1 - \frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}\right)(r^n - r_{\text{eq}}).$$
Hence $\Delta r := r^{n+1} - r^n = -\frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}(r^n - r_{\text{eq}})$, so $|\Delta r|/|r_{\text{eq}} - r^n| = \frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}$.
- Monotonic non-overshooting contraction requires $0 \le 1 - \frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}} < 1 \iff \Delta t_{\text{mech}} \le \frac{r_{\text{eq}}}{2\mu_{\text{mech}} k_{\text{rep}}} = 0.0875$.
- Linear stability against period-2 flipping (note: for $r^n < r_{\text{eq}}$, if $r^{n+1} - r_{\text{eq}} = -(r^n - r_{\text{eq}})$ then $r^{n+1} = 2r_{\text{eq}} - r^n > r_{\text{eq}}$, entering the weaker adhesive zone; in purely repulsive linear spring approximation, $|1 - \frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}| \le 1 \iff \Delta t_{\text{mech}} \le \frac{r_{\text{eq}}}{\mu_{\text{mech}} k_{\text{rep}}} = 0.175$). At $\Delta t_{\text{mech}} = 0.175$, $|\Delta r|/|r_{\text{eq}}-r^n| = 2.0$. Note also that if $\Delta t_{\text{mech}}$ is large enough that $r^n + \Delta r < 0$, the two cells actually invert across each other in one step!

**Part 3 ($Z = 6$ Confluent Hexagonal Lattice Spectrum).**  
Consider a regular 2D triangular lattice with lattice spacing $r_{\text{eq}}$ and unit-mass cells ($m_i = 1$, maximizing stiffness $m_i m_j \le 1$). Around equilibrium, each nearest-neighbor bond $\mathbf{e}_a = (\cos(a\pi/3), \sin(a\pi/3))^\top$ ($a \in \{0,\dots,5\}$) contributes longitudinal spring stiffness $\kappa_{\text{sp}} = \frac{\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}$ along $\mathbf{e}_a \mathbf{e}_a^\top$ (zero transverse stiffness at $r = r_{\text{eq}}$). For a plane-wave displacement perturbation $\delta\mathbf{x}_{\mathbf{R}} = \mathbf{u}_{\mathbf{q}} e^{i \mathbf{q}\cdot \mathbf{R}}$, the linearized forward Euler operator is $I - \Delta t_{\text{mech}} D(\mathbf{q})$, where the $2\times 2$ dynamical matrix is:
$$D(\mathbf{q}) = \kappa_{\text{sp}} \sum_{a=0}^5 \big(1 - \cos(\mathbf{q}\cdot \mathbf{e}_a r_{\text{eq}})\big) \mathbf{e}_a \mathbf{e}_a^\top.$$
Since $\sum_{a=0}^5 \mathbf{e}_a \mathbf{e}_a^\top = 3 I_2$ and $1 - \cos(\theta) \in [0, 2]$, the trace satisfies $\operatorname{tr}(D(\mathbf{q})) \le 6\kappa_{\text{sp}}$. Evaluating at the Brillouin zone $M$-point $\mathbf{q}^* r_{\text{eq}} = (0, 2\pi/\sqrt{3})^\top$:
- For $a \in \{0, 3\}$, $\mathbf{q}^* \cdot \mathbf{e}_a r_{\text{eq}} = 0 \implies 1 - \cos(0) = 0$.
- For $a \in \{1, 2, 4, 5\}$, $\mathbf{q}^* \cdot \mathbf{e}_a r_{\text{eq}} = \pm \pi \implies 1 - \cos(\pi) = 2$, and $\mathbf{e}_{a,x}^2 = 1/4, \mathbf{e}_{a,y}^2 = 3/4$.
Thus:
$$D(\mathbf{q}^*) = \kappa_{\text{sp}} \cdot 2 \cdot 4 \begin{pmatrix} 1/4 & 0 \\ 0 & 3/4 \end{pmatrix} = \kappa_{\text{sp}} \begin{pmatrix} 2 & 0 \\ 0 & 6 \end{pmatrix},$$
whose largest eigenvalue is $\lambda_{\max}(D) = 6 \kappa_{\text{sp}} = \frac{6 \mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}} = 3 \lambda_{\max,\text{pair}}$ (at the $K$-point $\mathbf{q} r_{\text{eq}} = (4\pi/3, 0)^\top$, $D(\mathbf{q}_K) = 4.5 \kappa_{\text{sp}} I_2$, strictly smaller). Stability of $I - \Delta t_{\text{mech}} D(\mathbf{q})$ requires $\Delta t_{\text{mech}} \le 2 / \lambda_{\max}(D) = \frac{r_{\text{eq}}}{3 \mu_{\text{mech}} k_{\text{rep}}} \approx 0.05833$, and monotonic mode-wise contraction requires $\Delta t_{\text{mech}} \le 1 / \lambda_{\max}(D) \approx 0.02917$. (When $w_i \in [0.425, 0.85]$ in actively dividing tissue, effective stiffness scales by $m_i m_j \in [0.18, 0.72]$ relative to $m=1$, relaxing the threshold slightly in viable rims while necrotic/dense $m \approx 1$ cores obey the exact $0.05833$ limit.)

**Part 4 (Finite Packing Density Condition).**  
Suppose cells had unarrested positive net growth $r_{\text{prol}} - r_{\text{death}} \ge \delta_0 > 0$ and inward chemotaxis $\chi_i \ge \chi_0 > 0$ inside a fixed radius $R_0$ (or bounded domain $[-L+r_{\text{eq}}, L-r_{\text{eq}}]^2$). Because $\Omega$ has finite area $4(L-r_{\text{eq}})^2$, total viable biomass $M_{\text{alive}}$ would grow exponentially at rate $\delta_0$ until domain saturation, driving mean areal density $\bar{\rho}_m \to \infty$ (soft-core overlap depth $r_{ij} \to 0$ with bounded repulsive energy $U_{\text{rep}}(0) = \frac{1}{2}k_{\text{rep}} r_{\text{eq}}$ per pair!). Even in an unbounded domain, consider a radially symmetric spheroid of radius $R$ with $K_{\text{layers}}$ outer chemotactic shells moving inward at speed $\sim \chi_0$. Integrating radial mechanical stress balance $\partial_r P(r) = -\rho(r) w \chi_0$ from the outer rim inward gives core pressure $P(0) \propto \int_0^R \rho(r)\chi_0\,dr \propto K_{\text{layers}} \chi_0$, whereas soft-core two-body repulsion at finite local coordination number saturates at $P_{\text{rep,max}} \sim k_{\text{rep}}/r_{\text{eq}}^2$ unless local density $\rho$ itself diverges to generate $O(K_{\text{layers}} \chi_0 / k_{\text{rep}})$ overlapping neighbors per cell!

Conversely, if **contact inhibition** ($r_{\text{prol}} \le r_{\text{death}}$ whenever $\rho_{\text{loc}} \ge \rho_{\text{crit}}$) or **bath-sealed nutrient starvation** ($\gamma_{\text{bath}} = \gamma_0 e^{-\rho_m/\rho_{\text{seal}}} \to 0 \implies c_{\text{core}} \to 0$ via consumption $\kappa_c > 0$, triggering anoxic death $r_{\text{death}} > r_{\text{prol}}$ as in `GroundTruthMicroModel:109-127`) holds, then total viable biomass inside any region with $\rho_m \ge \rho_{\text{crit}}$ decays or equilibrates, bounding both total cell count $N(t)$ and local packing density $\rho_m$. $\blacksquare$

#### Sub-Stepping Stability Hierarchy Summary

| Coupled Subsystem | Governing Operator | Unconditional / Stable Step Bound | Default `SimConfig` ($\Delta t = 0.25$) | Required Action for $T = 10^3\text{--}10^4$ |
|---|---|---|---|---|
| **PDE ($c, p$)** | Patankar-IMEX RB-GS | $\forall \Delta t_{\text{sub}} > 0$ (if $V_{\max} \ge 0$) | $\Delta t_{\text{sub}} = 0.0625$ ($M_{\text{pde}}=4$) | **Keep** Patankar-IMEX + $V_{\max} \ge 0$ lock |
| **Mechanics** | Soft-core repulsion ($Z=6$) | $\Delta t_{\text{mech}} \le 0.05833$ ($\le 0.02917$ mono) | $\Delta t_{\text{mech}} = 0.25$ (**$4.29\times$ above limit!**) | **Sub-step** $M_{\text{mech}} \ge 5$ ($\Delta t_{\text{mech}} \le 0.05$) |
| **Latent ODE ($z_i$)** | Explicit Euler with $-\lambda z$ | $\Delta t_{\text{cell}} < 2/\lambda_{\max}$ ($\le 1/\lambda_{\max}$ mono) | $\Delta t = 0.25$ (safe iff $\lambda_j < 8$, mono iff $\lambda_j \le 4$) | **Cap** $\lambda_j \le 1/\Delta t = 4.0$ or use exp-Euler |

---

## 2. Soft-Biomass $\leftrightarrow$ Hard-Discrete $10^6$-Agent Consistency Bound

### 2.1 Structural Gap Between Continuous Training and Large-$N$ Discrete Branching

`SoftTissueSimulator` (`soft_sim.py`) uses continuous viable biomass $w_i(t) \in [0, 1]$ inside a fixed slot array (`n_slots`) so trajectories remain differentiable through Stage 1–5 for BPTT training (`ReplayPoolTrainer`). At large scale ($N \to 10^6$), two implementations exist:
1. **Deterministic Hard-Discrete (`HardDiscreteSimulator`):** Uses identical continuous $(w_i, d_i)$ updates and deterministic mitosis at $w_i^{\text{pre}} \ge w_{\text{div}} = 0.85$ into dynamically grown buffers (`max_cells`), achieving $< 10^{-5}$ step-wise equivalence with `SoftTissueSimulator` (absent slot overflow).
2. **Stochastic Discrete Branching ($10^6$-Agent Biological Limit):** Replaces fractional biomass accumulation/splitting with integer active cell counts undergoing Poisson/Bernoulli mitosis at hazard $r_{\text{prol},i}$ and necrosis/clearance at hazard $r_{\text{death},i}$ (or continuous-biomass cells with asynchronous randomized phase/division timing).

To connect differentiable Soft-Biomass training to $10^6$-agent discrete rollout, let $\Omega_S := [-L+r_{\text{eq}}, L-r_{\text{eq}}]^2 \times \mathcal{B}_z \times \mathcal{H}$ denote the single-cell state space ($\mathbf{y}_i = (\mathbf{x}_i, z_i, H_i)$) equipped with metric $d_{\mathcal{Y}}(\mathbf{y}, \mathbf{y}') := \|\mathbf{x} - \mathbf{x}'\|_2 + \|z - z'\|_\infty + \|H - H'\|_F$. Define the viable-biomass-weighted empirical measure of the Soft-Biomass simulator and the normalized empirical measure of the Hard-Discrete branching simulator at time $t_n = n\Delta t$:
$$\mu_N^{\text{soft}}(t_n) := \frac{1}{M_0} \sum_{i=1}^{N_{\text{soft}}(t_n)} w_i^n \delta_{\mathbf{y}_i^n}, \qquad \mu_N^{\text{disc}}(t_n) := \frac{1}{N_0} \sum_{i=1}^{N_{\text{disc}}(t_n)} \tilde{w}_i^n \delta_{\tilde{\mathbf{y}}_i^n},$$
where $M_0 = N_0 w_0$ (or total initial mass $1$ after normalization) and $\tilde{w}_i^n \in \{0, 1\}$ (discrete cell indicator) or $\tilde{w}_i^n \in [0, 1]$ (asynchronous cell-cycle biomass). For probability measures (after conditioning/normalizing by expected mass, or in unbalanced Kantorovich-Rubinstein norm $\|\mu - \nu\|_{\text{KR}} = \sup_{\|f\|_{\text{Lip}} \le 1, \|f\|_\infty \le 1} \int f\,d(\mu-\nu)$), the Wasserstein-1 distance is $W_1(\mu, \nu) = \sup_{\|f\|_{\text{Lip}} \le 1} \int f\,d(\mu - \nu)$.

---

### 2.2 Theorem 2.1: Mean-Field / $W_1$ Consistency Bound & Radial Lower Bound

> **Lemma 2.1a (1D Radial $W_1$ as a Certified Lower Bound to 2D $W_1$).**  
> *Let $\mu_1, \mu_2 \in \mathcal{P}_1(\mathbb{R}^2)$ be two spatial distributions with centers of mass $\bar{\mathbf{x}}_1, \bar{\mathbf{x}}_2$, and let $\nu_k := (r_k)_\# \mu_k \in \mathcal{P}_1(\mathbb{R}_{\ge 0})$ denote their 1D radial pushforwards under $r_k(\mathbf{x}) := \|\mathbf{x} - \bar{\mathbf{x}}_k\|_2$. By the triangle inequality, $|\|\mathbf{x}-\bar{\mathbf{x}}\|_2 - \|\mathbf{x}'-\bar{\mathbf{x}}\|_2| \le \|\mathbf{x}-\mathbf{x}'\|_2$, so $r(\cdot)$ is $1$-Lipschitz. Consequently, for common center ($\bar{\mathbf{x}}_1 = \bar{\mathbf{x}}_2$):*
> $$W_1^{\text{1D}}(\nu_1, \nu_2) = \sup_{\|g\|_{\text{Lip}(\mathbb{R})} \le 1} \int_{\mathbb{R}^2} (g \circ r)(\mathbf{x})\,d(\mu_1 - \mu_2)(\mathbf{x}) \le W_1^{\text{2D}}(\mu_1, \mu_2),$$
> *and for general centers, $W_1^{\text{1D}}(\nu_1, \nu_2) \le W_1^{\text{2D}}(\mu_1, \mu_2) + \|\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_2\|_2$.*

> **Theorem 2.1 (Soft-Biomass $\leftrightarrow$ Hard-Discrete Mean-Field $W_1$ Consistency Bound).**  
> *Assume:*
> *(A1) **Capacity & Stability:** $N_{\text{slots}}$ exceeds $N_{\text{soft}}(t)$ over $[0, T]$ (`slot_overflow_count == 0`), mechanical sub-stepping satisfies Theorem 1.3, and $\Delta t \lambda_j < 2$ (Theorem 1.2).*  
> *(A2) **Lipschitz Micro-Dynamics:** On the invariant compact domain $\mathcal{K} = [-L+r_{\text{eq}}, L-r_{\text{eq}}]^2 \times [-R_z, R_z]^{d_z} \times \mathcal{H}_{\text{bdd}}$, the single-cell drift $(\mathbf{F}_{\text{mech}} + w\chi \nabla c/\sqrt{\|\nabla c\|^2+\epsilon_g^2}, -\Lambda z + \alpha_z\phi_e)$ and phenotypic rates $(V_{\max}, r_{\text{prol}}, r_{\text{death}}, \chi)$ are Lipschitz with respect to the coupled state and PDE fields with composite mean-field Lipschitz constant $L_F < \infty$ (guaranteed because $f_{\text{scalar}}$ is piecewise $C^1$ and bounded, $\text{sigmoid}/\tanh/\text{ReLU}$ are Lipschitz, and CIC interpolation is $O(\Delta x^{-1})$ Lipschitz on discrete grids and smooth in the continuum limit).*  
> *(A3) **Positive Survival / Mass Normalization:** Initial population $N_0 \gg 1$ with uniformly bounded growth rates $|r_{\text{prol}} - r_{\text{death}}| \le r_{\max}$.*
>
> *Then at horizon $T = n\Delta t$, the unbalanced Kantorovich-Rubinstein / normalized $W_1$ discrepancy between Soft-Biomass and stochastic Hard-Discrete $N_0$-agent ensembles satisfies:*
> $$\mathbb{E}\!\left[W_1\!\big(\mu_{N_0}^{\text{soft}}(T),\, \mu_{N_0}^{\text{disc}}(T)\big)\right] \le C_{\text{MF}} e^{L_F T} \Bigg[ \underbrace{\frac{\log N_0}{\sqrt{N_0}}}_{\text{2D empirical transport } \varepsilon_{\text{MC}}(N_0)} + \underbrace{\delta_{\text{split}}(w_0, w_{\text{div}}) + C_t \Delta t\, r_{\text{prol,cap}}}_{\text{cohort phase-sync \& step discretization}} + \underbrace{C_{\text{grid}} \Delta x}_{\text{CIC spatial error}} \Bigg],$$
> *where $\delta_{\text{split}} = O(1)$ if all cells are initialized with identical $w_0 = 0.65$ and divide deterministically in synchronous waves at $w_{\text{div}} = 0.85$, whereas $\delta_{\text{split}} = 0$ if initial cell biomasses are phase-distributed across $[w_{\text{div}}/2, w_{\text{div}})$ (e.g., invariant cell-cycle density $p_{\text{ss}}(w) \propto w^{-1}$ or randomized $w_i(0)$).*

#### Proof Sketch & Quantitative Decomposition of Theorem 2.1

1. **Intermediate Continuum Mean-Field Limit ($\mu_\infty(t)$):**  
   Introduce the deterministic McKean-Vlasov / continuous PDE-Vlasov mean-field limit $\mu_\infty(t)$ solving the coupled transport-reaction PDE:
   $$\partial_t \mu_\infty + \nabla_{\mathbf{x}} \cdot \big(\mathbf{v}[\mu_\infty, c_\infty]\,\mu_\infty\big) + \nabla_z \cdot \big(\mathbf{f}_z[\mu_\infty, c_\infty]\,\mu_\infty\big) = \big(r_{\text{prol}} - r_{\text{death}}\big)\mu_\infty,$$
   coupled to the continuum reaction-diffusion PDE for $(c_\infty, p_\infty)$ with $\rho_m = \int w\,d\mu_\infty + \rho_{\text{deb}}$. By the triangle inequality:
   $$W_1(\mu_{N_0}^{\text{soft}}, \mu_{N_0}^{\text{disc}}) \le W_1(\mu_{N_0}^{\text{soft}}, \mu_\infty) + W_1(\mu_{N_0}^{\text{disc}}, \mu_\infty).$$

2. **Empirical Transport Scaling in 2D vs 1D ($O(N_0^{-1/2} \log N_0)$):**  
   At $t = 0$, $N_0$ particles are sampled/initialized over the compact 2D disk ($d = 2$ is the critical dimension for optimal transport!). By the Ajtai-Komlós-Tusnády (AKT) theorem / Fournier-Guillin (2015) bound for compactly supported measures in $\mathbb{R}^2$, $\mathbb{E}[W_1^{\text{2D}}(\mu_{N_0}(0), \mu_\infty(0))] \le C_2 N_0^{-1/2} \log N_0$ (while for 1D radial projections Lemma 2.1a removes the $\log N_0$ factor, giving $O(N_0^{-1/2})$). Along trajectories $[0, T]$, stochastic Poisson birth/death events over $n = T/\Delta t$ steps contribute martingale demographic noise with per-cell variance $\le (r_{\text{prol}} + r_{\text{death}}) T$, yielding demographic fluctuation error $O\big(\sqrt{(r_{\text{prol}} + r_{\text{death}}) T / N_0}\big)$.

3. **Synchronous Splitting Floor $\delta_{\text{split}}$ (Critical Soft-vs-Discrete Mechanism):**  
   In deterministic mitosis (`soft_sim.py:226`, `hard_rollout.py:2202`), a cell with $w_0 = 0.65$ under net growth $r_{\text{net}} > 0$ grows continuously until $w(t_1) = w_{\text{div}} = 0.85$ at $t_1 \approx \frac{1}{r_{\text{net}}}\ln(0.85/0.65) \approx 0.268/r_{\text{net}}$, splits into two daughters of mass $w_{\text{div}}/2 = 0.425$, and then both daughters take $\tau_{\text{cyc}} = \frac{\ln 2}{r_{\text{net}}}$ to reach $0.85$ again. Thus:
   - Total biomass $M_{\text{soft}}(t) = \sum_i w_i(t)$ changes **smoothly** at rate $r_{\text{net}} M_{\text{soft}}$ (up to $O(\Delta t)$ Euler clamping), **so total mass matches mean-field exponentially well**, *except* for spatial daughter displacements $0.015\hat{\mathbf{u}}$ occurring in synchronized bursts.
   - However, **discrete cell count $N_{\text{soft}}(t)$** follows a staircase step function $N_0 2^{\lfloor (t - t_1)/\tau_{\text{cyc}} \rfloor + 1}$, whereas an asynchronous stochastic branching process yields smooth exponential count growth $N_0 e^{r_{\text{net}} t}$! Comparing normalized cell-number measures (or observables weighted by $a_i = \mathbb{1}_{w_i > 0.15}$ vs integer counts) creates an $O(1)$ oscillatory phase-locking error $\delta_{\text{split}} \le \sup_{s \in [0, 1)} |2^s - 2^{\lfloor s \rfloor}| / 2^s \le 0.5$ in count-based measures unless initial cell biomasses are distributed across the cell cycle $[w_{\text{div}}/2, w_{\text{div}})$ according to the asynchronous age-structured stationary density $p_{\text{ss}}(w) = \frac{w_{\text{div}}}{2 w^2}$ (actually, in exponential growth $dw/dt = r w$ with doubling at $w_{\text{div}}$, flux conservation gives $n(w) \propto w^{-2}$ on $[w_{\text{div}}/2, w_{\text{div}}]$!). Notice that in $N_0 = 10^6$ asynchronous tissues, $\delta_{\text{split}} \to 0$, whereas in synchronized Vogel-disk initialization (`w_init=0.65`), $\delta_{\text{split}}$ forms an $N$-independent floor that dominates $N_0^{-1/2}$ for $N_0 \gtrsim 10^3$.

4. **CIC Spatial Discretization Error ($O(\Delta x)$) & Grönwall Coupling ($e^{L_F T}$):**  
   Bilinear CIC splat/gather and centered finite-difference gradients (`pde.py:12-101`) satisfy $|\text{CIC\_gather}(c, \mathbf{x}) - c(\mathbf{x})| = O(\Delta x^2)$ for smooth $c$, while finite-difference gradients and CIC splat of point masses introduce $O(\Delta x)$ discretization error in $\nabla c$ and $\rho_m$. Under (A2), coupling the empirical measure and PDE fields via synchronous optimal coupling and applying discrete Grönwall's lemma over $n = T/\Delta t$ steps amplifies initial, demographic, splitting, and grid perturbations by $e^{L_F T}$.

**Quantitative Magnitude at $N = 10^6$:**  
At $N_0 = 10^6$, $N_0^{-1/2} = 10^{-3}$ and $N_0^{-1/2}\log N_0 \approx 1.38 \times 10^{-2}$, which is **smaller** than the default PDE grid spacing $\Delta x = 2/63 \approx 0.0317$. Thus, for dense, non-synchronized $10^6$-cell spheroids over moderate horizons ($e^{L_F T}$ controlled by hypoxia/crowding saturation), demographic finite-$N$ noise is $< 1.5\%$ and Soft-Biomass mean-field approximation is quantitatively accurate — **except** in the breakdown regimes below. $\blacksquare$

---

### 2.3 Proposition 2.2: Breakdown Regimes of Mean-Field Equivalence

> **Proposition 2.2 (Three Regimes Breaking Soft-to-Discrete Mean-Field Equivalence).**
> 1. **Regime A — Stochastic Extinction at Low Active Count ($N_0 \lesssim 20$):**  
>    *Consider a small viable population of $N_0$ discrete cells in a uniform microenvironment with constant per-cell birth rate $r_{\text{prol}} > 0$ and death rate $r_{\text{death}} > 0$. In continuous Soft-Biomass (`soft_sim.py`), $M_{\text{soft}}(t) \approx M_0 \exp((r_{\text{prol}} - r_{\text{death}})t) > 0$ for all finite $t \ge 0$ (never reaching exact $0$). In a continuous-time linear birth-death Markov process, the exact finite-horizon and asymptotic extinction probabilities are:*
>    $$P_{\text{extinct}}(\infty) = \begin{cases} \left(\dfrac{r_{\text{death}}}{r_{\text{prol}}}\right)^{N_0}, & r_{\text{prol}} > r_{\text{death}}, \\ 1, & r_{\text{prol}} \le r_{\text{death}}, \end{cases} \qquad P_{\text{extinct}}(t)\Big|_{r_{\text{prol}} = r_{\text{death}} = r} = \left(\frac{r t}{1 + r t}\right)^{N_0}.$$
>    *Whenever $r_{\text{prol}} \approx r_{\text{death}}$ (e.g., near-critical drug eradication therapy) and $N_0 \le 10$, $P_{\text{extinct}}(t)$ is $O(1)$ while Soft-Biomass deterministically predicts survival or deterministic regrowth upon drug withdrawal.*
> 2. **Regime B — Rare Clonal Mutations / Resistant Sub-Clones ($\epsilon_{\text{mut}} N_0 \lesssim O(10)$):**  
>    *Suppose a resistant mutant sub-clone arises at fraction $\epsilon_{\text{mut}} \ll 1$ (e.g., $\epsilon_{\text{mut}} = 10^{-3}$ at $N_0 = 200$, or $\epsilon_{\text{mut}} \sim 10^{-6}\text{--}10^{-5}$ at $N_0 = 10^6$) with selective growth advantage $\Delta r = r_{\text{net,mut}} - r_{\text{net,wt}} > 0$ and establishment probability $p_{\text{est}} = \max(0, 1 - r_{\text{death,mut}}/r_{\text{prol,mut}})$ per mutant cell.*
>    - *In Soft-Biomass, the fractional mutant mass $\epsilon_{\text{mut}} M_0$ grows deterministically as $\epsilon_{\text{mut}} M_0 e^{r_{\text{net,mut}} t}$ with zero variance, **always** taking over the tumor.*
>    - *In Hard-Discrete branching, the initial discrete mutant count $K_0 \sim \text{Poisson}(\epsilon_{\text{mut}} N_0)$ yields complete absence of mutants with probability $\exp(-\epsilon_{\text{mut}} N_0)$ and failure of clonal establishment with probability:*
>      $$P_{\text{fail}} = \exp\!\big(-\epsilon_{\text{mut}} N_0 \, p_{\text{est}}\big).$$
>    *For $\epsilon_{\text{mut}} = 10^{-3}, N_0 = 200$, $\mathbb{E}[K_0] = 0.2 \implies P(K_0 = 0) = e^{-0.2} \approx 81.87\%$ of discrete trajectories have zero mutants (relative variance $\text{CV}(K_0) = (\epsilon_{\text{mut}} N_0)^{-1/2} = \sqrt{5} \approx 2.24$). Even at $N_0 = 10^6$, a rare mutation at $\epsilon_{\text{mut}} = 10^{-6}$ has $\mathbb{E}[K_0] = 1$ and $P_{\text{fail}} \ge e^{-1} \approx 36.79\%$. Mean-field equivalence requires $\epsilon_{\text{mut}} N_0 p_{\text{est}} \gg 10$.*
> 3. **Regime C — Slot-Capacity Saturation (`slot_overflow_count > 0`):**  
>    *Whenever `n_parents > n_vacant` in `SoftTissueSimulator` (or fixed-capacity `HardDiscreteSimulator` with `max_cells` too small), mitosis is silently truncated (`k_div = n_vacant`), forcing parent cells above $w_{\text{div}}$ to clamp at $w_i \le 1$ without producing daughters. This breaks both biomass conservation and the $W_1$ convergence bound of Theorem 2.1.*

---

## 3. Formal Anti-Reward-Hacking Bounds & Verifier Trust Diagnostics

### 3.1 Problem Setup & Two Threat Models for Virtual Tissue RL

Suppose a learned micro-model $f_\theta \in \mathcal{F}$ (`M3TANCell`, `M0MarkovMLP`, `M1OverparamMLP`, or a larger black-box MLP) is trained on $n_{\text{traj}}$ macroscopic ground-truth trajectories over in-distribution schedules $\mathcal{D}_{\text{train}}$, and then **frozen** to serve as a high-speed surrogate tissue verifier $\hat{\mathcal{T}}_\theta$ inside a closed-loop RL or evolutionary optimizer searching over drug/nutrient intervention policies $\pi = \{(p_{\text{ext}}(t), c_{\text{ext}}(t))\}_{t=0}^{T-1} \in \Pi$:
$$\hat{\pi}^* \in \arg\max_{\pi \in \Pi} \hat{J}_{\text{sim}}(\pi), \qquad J(\pi) := \mathbb{E}\!\left[-(M_{\text{alive}}(T; \pi) - M_{\text{alive}}(0)) - \lambda_{\text{tox}} \sum_{t=0}^{T-1} p_{\text{ext}}(t)\right].$$
Two distinct threat models arise:
- **Primary Threat Model (Frozen-Verifier Policy/Schedule Search):** $\theta$ is fixed; the optimizer searches over $\pi \in \Pi$ (including OOD high-dose pulses $p_{\text{ext}} \in [0, 2.5]$, low/high nutrient $c_{\text{ext}} \in [0.2, 1.5]$). Under Goodhart's Law, the optimizer discovers schedules $\pi$ that push $(u_t, z_t, H_t)$ into regions where $\hat{J}_{\text{sim}}(\pi) \gg J_{\text{true}}(\pi)$ (e.g., triggering hallucinated tumor collapse or unphysical negative rates).
- **Secondary Threat Model (Adversarial Surrogate Fine-Tuning, `step2_generalization.py:482`):** A gradient optimizer directly perturbs $\theta$ on a short-horizon incomplete objective without conservation penalties, demonstrating how unconstrained architectures exploit unphysical degrees of freedom ($V_{\max} < 0$ nutrient creation, unbounded $z$-drift).

---

### 3.2 Theorem 3.1: Rademacher Capacity, Lipschitz Amplification & Exploitation Gap Bound

> **Theorem 3.1 (Worst-Case Adversarial Verifier Exploitation Gap Bound).**  
> *Let $\mathcal{F}$ be a class of $P$-parameter micro-models with per-layer weight norms bounded by $R$ and activation/layer Lipschitz product $L_{\text{net}}$ (per step), evaluated over rollout horizon $T$ with step-to-step dynamical Jacobian bound $L_{\text{dyn}}(\mathcal{F})$ on macroscopic loss/objective $J \in [-J_{\max}, J_{\max}]$. Assume $n_{\text{traj}}$ independent training trajectories and let $\text{Bias}_{\text{model}}(\mathcal{F}) := \inf_{f \in \mathcal{F}} \sup_{\pi \in \Pi} |J_f(\pi) - J_{\text{true}}(\pi)|$ denote structural approximation bias, and $\Delta_{\text{phys-viol}}(\mathcal{F})$ denote the maximum objective discrepancy achievable via violation of physical conservation/positivity/rate-cap invariants. Then with probability at least $1 - \delta$ over the training draw, for any policy optimizer searching over $\Pi$:*
> $$\sup_{\pi \in \Pi} \big[\hat{J}_{\text{sim}}(\pi) - J_{\text{true}}(\pi)\big] \le \text{Bias}_{\text{model}}(\mathcal{F}) + C_1\, L_{\text{eff}}(T; \mathcal{F}) \sqrt{\frac{P \log(L_{\text{net}} R / \epsilon) + \log(1/\delta)}{n_{\text{traj}}}} + \Delta_{\text{phys-viol}}(\mathcal{F}),$$
> *where $L_{\text{eff}}(T; \mathcal{F})$ is the horizon-amplified sensitivity factor $\sum_{t=0}^{T-1} L_{\text{dyn}}(\mathcal{F})^t$ (plus policy-shift Radon-Nikodym / distribution-mismatch factor on $\Pi$).*

#### Proof Sketch & Quantitative Contrast (`M3TANCell` vs `M1OverparamMLP` vs $P \sim 10^5\text{--}10^7$)

1. **Covering Number & Rademacher Complexity Term:**  
   By standard $\ell_\infty$/spectral-norm covering numbers for parameterized maps $\theta \mapsto f_\theta$ in $\mathbb{R}^P$ with parameter radius $R$ and Lipschitz constant in parameters $L_\theta(T) \propto L_{\text{eff}}(T) L_{\text{net}} R$, an $\epsilon$-cover of the induced trajectory-objective class $\{\pi \mapsto \hat{J}_\theta(\pi) : \theta \in \Theta_P\}$ has log-cardinality $\log \mathcal{N}(\epsilon, \mathcal{J}_P, \|\cdot\|_\infty) = O\!\big(P \log(L_{\text{net}} R L_{\text{eff}}(T) / \epsilon)\big)$. Applying Dudley's entropy integral and McDiarmid's inequality across $n_{\text{traj}}$ trajectories yields the $O\big(L_{\text{eff}}(T) \sqrt{P \log(\dots)/n_{\text{traj}}}\big)$ uniform generalization / Goodhart overfitting term. Because an adversarial RL/search optimizer selects $\hat{\pi}^* = \arg\max_{\pi \in \Pi} \hat{J}_{\text{sim}}(\pi)$ (effectively optimizing over $\Pi$ against the empirical surrogate), it concentrates on the supremum $\sup_{\pi \in \Pi}[\hat{J}_{\text{sim}}(\pi) - J_{\text{true}}(\pi)]$.

2. **Exact Quantitative Architectural Comparison:**

| Property | `M3TANCell` (Physics-Locked Tiny) | `M0MarkovMLP` (Markov Tiny) | `M1OverparamMLP` (Unlocked) | Typical Black-Box MLP ($P \sim 10^5\text{--}10^7$) |
|---|---|---|---|---|
| **Trainable Parameters $P$** | **$578$** | $588$ | $68{,}360$ ($118.3\times$ `M3`) | $10^5\text{--}10^7$ ($173\text{--}17{,}301\times$ `M3`) |
| **$\sqrt{P / P_{\text{M3}}}$ Capacity Factor** | **$1.00\times$** | $1.01\times$ | **$10.87\times$** | **$13.15\times \text{--} 131.5\times$** |
| **Latent Stability ($L_{\text{eff}}(T)$)** | $-\Lambda z + \alpha_z\phi_e$ ($\|z\|_\infty \le B_z$, `Tanh` bounded) | $z \equiv 0$ (no history memory) | Unconstrained $z + \Delta t\,\text{raw}_{0:4}$ (secular blowup) | Unconstrained recurrent / residual drift |
| **Phenotypic Bounds** | $V_{\max} \in [0, 0.004]$, $r_{\text{prol}} \in [0, 0.60]$, $r_{\text{death}} \in [0, 0.80]$, $\chi \in [-0.15, 0.15]$ | Identical physical locks | $20\tanh(\cdot/20) \implies [-20, 20]$ (**$5000\times$ $V_{\max}$, $25\text{--}33\times$ rates, allows $<0$!**) | Unbounded or soft-clamped $\implies$ arbitrary sign/scale |
| **$\Delta_{\text{phys-viol}}(\mathcal{F})$** | **$0$ identically** | **$0$ identically** | **$> 0$ (massive)** | **$> 0$ (massive)** |
| **Non-Markovian Memory Bias** | Low (band-pass metric attention + $W=5$ window) | High ($\text{Bias}_{\text{model}}$ large on hormesis/pulses) | Low in-distribution, catastrophic OOD variance | Low in-distribution, catastrophic OOD variance |

3. **Decomposing $\Delta_{\text{phys-viol}}$ and $L_{\text{eff}}(T)$:**  
   - **On `M3TANCell` ($P=578$):** Every readout passes through `sigmoid` / `tanh` physical locks (`models.py:97-107`), guaranteeing $V_{\max} \ge 0$ (hence $s_{c,-} \equiv 0$ and $0 \le c \le c_{\max}$ by Theorem 1.1), $r_{\text{prol}} \le 0.60$, $r_{\text{death}} \le 0.80$, and $|\chi| \le 0.15$. Even under adversarial policy search over $\Pi$, a single step of biomass change is strictly bounded in $[-\Delta t r_{\text{death,cap}} w_i, +\Delta t r_{\text{prol,cap}} w_i] = [-0.20 w_i, +0.15 w_i]$, so $\Delta_{\text{phys-viol}}(\text{M3}) \equiv 0$. Furthermore, because $\phi_e$ is `Tanh`-bounded and $-\Lambda z$ contracts $z_i$ into $\mathcal{B}_z$ (Theorem 1.2), the latent trajectory never drifts to infinity, preventing $L_{\text{eff}}(T)$ from blowing up via unbounded state magnitudes.
   - **On `M1OverparamMLP` ($P=68{,}360$) and larger black-box MLPs ($P \sim 10^5\text{--}10^7$):** Not only does $\sqrt{P}$ increase capacity by $10.87\times$ to $>130\times$, but OOD policies $\pi$ trigger:
     (i) *Negative $V_{\max} \in [-20, 0)$:* activates $s_{c,-} > 0$, creating artificial nutrient mass ($c > c_{\text{ext}}$);
     (ii) *Extreme/negative growth & death ($r_{\text{prol}}, r_{\text{death}} \in [-20, 20]$):* e.g., $r_{\text{death}} = 20 \implies \Delta t r_{\text{death}} = 5.0 > 1$, collapsing viable biomass $w_i$ to $0$ in a **single** macro-step even at tiny $p_{\text{ext}}$, or $r_{\text{death}} = -20$ creating phantom biomass;
     (iii) *Unbounded $z$-drift:* without $-\Lambda z$, $z_i$ grows linearly/exponentially in $T$, pushing `SiLU` hidden activations into unexplored linear half-spaces where $L_{\text{dyn}}$ grows unboundedly with $\|z\|_\infty$.
   - **Crucial Boundary (Why `M0` is Insufficient Despite $\Delta_{\text{phys-viol}} = 0$):** Although `M0MarkovMLP` ($P=588$) also satisfies $\Delta_{\text{phys-viol}} = 0$, it has high $\text{Bias}_{\text{model}}$ on non-Markovian multi-pulse schedules (`GroundTruthMicroModel` relies on $H_i$ surprise and band-pass hormesis $k^* \approx 0.45$). `M3TANCell` uniquely balances **both** $\Delta_{\text{phys-viol}} = 0$ **and** low $\text{Bias}_{\text{model}}$ via 1D metric compatibility attention. $\blacksquare$

---

### 3.3 Verifier Trust Diagnostics ($O(N)$ Scalable to $10^6$ Agents)

Because `M3TANCell` guarantees $\Delta_{\text{phys-viol}} \equiv 0$, a physics-residual check alone will **always read zero** on `M3` and cannot detect when an RL optimizer pushes `M3` into an OOD region where its biological rate predictions are epistemically unreliable! We therefore define three **strictly complementary** $O(N)$ diagnostic monitors:

#### Diagnostic 1: Conservation & Positivity Residual Monitor ($\mathcal{R}_{\text{cons}}$)
*Role: Catches physics-unlocked black-box surrogates (`M1OverparamMLP`, `LargeBlackBoxMLP`) and numerical solver failures; identically $0$ on physics-locked `M3TANCell`.*

At macro-step $n$, define the normalized conservation & physics-lock residual vector over the $N_n$ active cells and $G \times G$ grid:
$$\mathcal{R}_{\text{cons}}(n) := \underbrace{\frac{1}{N_n}\sum_{i=1}^{N_n} \mathbb{1}_{\{V_{\max,i} < 0\}}}_{\text{neg-}V_{\max}\text{ fraction}} + \underbrace{\max\!\left(0,\, \frac{\max_{a,b} c_{a,b}^{n+1}}{c_{\max}(t_{n+1})} - 1\right)}_{\text{nutrient creation excess}} + \underbrace{\max\!\left(0,\, -\min_{a,b} c_{a,b}^{n+1},\, -\min_{a,b} p_{a,b}^{n+1}\right)}_{\text{PDE positivity violation}} + \underbrace{\frac{1}{N_n}\sum_{i=1}^{N_n} \Big(\mathbb{1}_{\{r_{\text{prol},i} < 0\}} + \mathbb{1}_{\{r_{\text{death},i} < 0\}}\Big)}_{\text{negative rate violation}},$$
plus the discrete biomass-debris balance residual $|\Delta M_{\text{tot}} - \Delta t \sum_i ((r_{\text{prol},i} - (1-\eta_{\text{deb}})r_{\text{death},i})w_i - \lambda_{\text{clr}} d_i)| / \max(M_{\text{tot}}, 1)$ (away from $[0,1]$ saturation clamps).
- **Complexity:** $O(N + G^2)$ per step.
- **Alarm Threshold:** $\tau_{\text{cons}} = 10^{-6}$ (strictly $0$ for `M3TANCell` by Theorems 1.1 & 3.1; any $\mathcal{R}_{\text{cons}} > 10^{-6}$ indicates physical invariant breach).

#### Diagnostic 2: Deep-Ensemble Epistemic Disagreement ($\sigma_{\text{ens}}$)
*Role: Primary OOD trust-region detector for physics-locked `M3TANCell` when $\mathcal{R}_{\text{cons}} \equiv 0$.*

Train an ensemble of $K \ge 3$ independently seeded `M3TANCell` checkpoints $\{\theta^{(1)}, \dots, \theta^{(K)}\}$ on $\mathcal{D}_{\text{train}}$. Along a candidate trajectory $\pi$, roll out each ensemble member (or evaluate ensemble rate disagreement on the primary trajectory) and compute the normalized macroscopic + phenotypic epistemic spread:
$$\sigma_{\text{ens}}(\pi) := \frac{1}{T}\sum_{n=1}^{T} \left[ \frac{\operatorname{std}_{k}\big(M_{\text{alive}}^{(k)}(t_n)\big)}{\max\!\big(\overline{M}_{\text{alive}}(t_n),\, M_{\text{floor}}\big)} + \frac{1}{N_n}\sum_{i=1}^{N_n} \left( \frac{\operatorname{std}_k(r_{\text{prol},i}^{(k)})}{r_{\text{prol,cap}}} + \frac{\operatorname{std}_k(r_{\text{death},i}^{(k)})}{r_{\text{death,cap}}} \right) \right],$$
with $M_{\text{floor}} = 25.0$ (matching `trainer.py:207`). Because independent `M3TANCell` seeds agree closely on $\mathcal{D}_{\text{train}}$ (where macroscopic supervision anchors the phenotype) and diverge where the $P=578$ parameters are unconstrained by training data, $\sigma_{\text{ens}}(\pi)$ directly estimates the epistemic variance term in Theorem 3.1.
- **Complexity:** $O(K N)$ per step ($K=3$ parallel Numba rollouts).
- **Calibration:** $\tau_{\text{ens}} := \mu_{\text{ID}}(\sigma_{\text{ens}}) + 3\,\text{std}_{\text{ID}}(\sigma_{\text{ens}})$ (or $99\text{th}$ percentile of $\mathcal{D}_{\text{train}}$).

#### Diagnostic 3: Trajectory Collision & OOD Latent Divergence Audit ($\mathcal{D}_{\text{OOD}}$)
*Role: Detects sensory manifold exit, TAN-I collision instability, and latent saturation on `M3TANCell` (and latent blowup on `M1`).*

Combine three $O(N)$-computable microscopic trust indicators at each step $n$:
1. **Sensory Input Manifold Distance ($d_u$):** Let $\hat{\mu}_u \in \mathbb{R}^4, \hat{\Sigma}_u \in \mathbb{R}^{4\times 4}$ (diagonal or regularized $4 \times 4$ covariance) be fit on training cell vectors $u_i^n \in \mathbb{R}^4$. Compute the $95\text{th}$-percentile standardized Mahalanobis / clipped $z$-score distance across active cells:
   $$d_u(n) := \text{Quantile}_{0.95}\!\left\{ \sqrt{(u_i^n - \hat{\mu}_u)^\top (\hat{\Sigma}_u + 10^{-4} I_4)^{-1} (u_i^n - \hat{\mu}_u)} \right\}_{i=1}^{N_n}.$$
2. **TAN-I Trajectory Collision Divergence Audit ($K_{\text{col}}$):** Motivated by `tan_verify_007d0b4` Phase 1 (where identical $z_i$ / $h_t$ with distinct $H_i$ histories diverges under future inputs), sample $M_{\text{probe}} \ll N$ cells (e.g., $M_{\text{probe}} = 64$, $O(1)$ relative to $N=10^6$) and evaluate local history-sensitivity / collision Jacobian:
   $$K_{\text{col}}(n) := \frac{1}{M_{\text{probe}}} \sum_{i \in \mathcal{S}_n} \frac{\big\| \text{rates}_\theta(u_i^n, z_i^n, H_i^n + \delta H) - \text{rates}_\theta(u_i^n, z_i^n, H_i^n) \big\|_2}{\|\delta H\|_F},$$
   where $\delta H$ is a fixed small history-window perturbation (or counterfactual past-slot swap) preserving $u_i^n$ and $z_i^n$. High $K_{\text{col}}$ flags sharp attention-logit transitions where tiny window shifts trigger discontinuous phenotypic switches.
3. **Latent Saturation & Drift Ratio ($\eta_z$):**
   $$\eta_z(n) := \frac{\|z^n\|_\infty}{B_z + 10^{-8}} \quad \text{(where } B_z = \max_j \alpha_{z,j}/\lambda_j\text{)}.$$
   On `M3TANCell`, $\eta_z(n) \le 1$ asymptotically (Theorem 1.2), so $\eta_z(n) \to 1$ warns of full latent saturation (`tanh` saturation regime), whereas on unconstrained `M1OverparamMLP`, $\eta_z \gg 1$ directly flags latent blowup.

Aggregate via normalized composite score $\mathcal{D}_{\text{OOD}}(\pi) = \max_{n \le T} \big[ w_u (d_u(n) / d_{u,\text{ID}}) + w_c (K_{\text{col}}(n) / K_{\text{col,ID}}) + w_z \max(0, \eta_z(n) - 1) \big]$ (with calibrated alarm threshold $\tau_{\text{OOD}}$ set from ID validation quantiles).

---

## 4. Executable Verification Results

*All numbers below are populated verbatim from `theory_teamwork/scripts_t3/t3_verification_results.json` (`seed=20261225`, re-verified end-to-end via `python theory_teamwork/scripts_t3/run_all_t3.py` in `66.17s`, `ALL_PASSED=True`).*

### 4.1 Experiment 1 (`exp1_pde_lyapunov_cfl.py`) — PDE Positivity/CFL, Latent Lyapunov $B_z$, and Mechanical Packing (`passed=True`)

1. **PDE Positivity & CFL Invariance (`exp1a_pde_cfl`):**
   - **Explicit Euler (Standard):** Stable only at $\Delta t_{\text{sub}} = 0.005$ ($c_{\min} = 0.5464$); immediately explodes at default $\Delta t_{\text{sub}} = 0.0625$ ($\alpha_c = 1.5504 \implies c_{\min} = -3.320 \times 10^{12},\, c_{\max} = 4.418 \times 10^{12}$), $\Delta t_{\text{sub}} = 0.25$ ($c_{\min} = -1.288 \times 10^{13}$), and $\Delta t_{\text{sub}} = 1.0$ ($c_{\min} = -1.157 \times 10^{14}$). Under dense reaction stress ($\max \kappa_c = 3{,}675.03$), even $\Delta t_{\text{sub}} = 0.005$ breaks positivity ($c_{\min} = -48.70,\, c_{\max} = 178.62$).
   - **Patankar-IMEX RB-GS:** Satisfies $0 \le c \le 1.0$ and $0 \le p \le 0.8$ across **every** step size $\Delta t_{\text{sub}} \in \{0.005, 0.0625, 0.25, 1.0\}$ in both standard ($c_{\min} \in [0.0174, 0.5731]$) and dense stress ($c_{\min} \in [2.87 \times 10^{-9}, 3.09 \times 10^{-9}]$) regimes. Unlocking negative $V_{\max}$ produces artificial nutrient creation $c_{\max} = 1.6108 > c_{\text{ext}} = 1.0$.
2. **Latent Lyapunov Dissipation (`exp1b_latent_lyapunov`, $T=1{,}000$, $z_0 = 10.0$):**
   - Trained `M3TANCell` (`step1_M3_best.pt`): $\lambda \in [0.5695, 0.5719]$, $\alpha_z \in [0.7015, 0.7029]$, theoretical equilibrium ball $B_z = 1.2343$, critical step bound $2/\lambda_{\max} = 3.4971$. Over $1{,}000$ steps at $\Delta t = 0.25$, $\|z\|_\infty$ monotonically contracts from $10.0 \to 0.4956$ (step 50) $\to 0.5130$ (final), strictly inside $B_z$ with all phenotypic locks satisfied.
   - Trained `M1OverparamMLP` (`step1_M1_best.pt`): secular divergence to $\|z^{1000}\|_\infty = 1{,}550.27$.
   - Instability threshold check ($\Delta t = 3.7768 > 2/\lambda_{\max} = 3.4971$): confirms Theorem 1.2 Case 3 with $\|z\|_\infty \to 1.036 \times 10^{12}$.
3. **Mechanical Stability & $T=1{,}000$ Coupled Rollout (`exp1c_mechanics_and_rollout`):**
   - Two-body empirical overshoot ratios match analytic $\frac{2\Delta t_{\text{mech}}\mu_{\text{mech}} k_{\text{rep}}}{r_{\text{eq}}}$ to 6 digits (`0.999999` at $\Delta t_{\text{mech}} = 0.0875$, `1.999998` at $0.175$, `2.857140` at $0.25$).
   - 19-cell confluent $Z=6$ hexagonal cluster ($\lambda_{\text{hex},\min} = -26.2524$, exact threshold $0.07618$, infinite-lattice bound $0.05833$): linearized amplification $|1 + \Delta t \lambda_{\min}| = 0.5226 < 1$ at $\Delta t_{\text{mech}} = 0.058$, turning unstable at $0.0875$ (`1.2971`) and $0.25$ (`5.5631`).
   - 1,000-step coupled `M3TANCell` rollout ($N=180$, `max_cells=3000`): `slot_overflow_count = 0`, `all_finite = True`, `max_packing_density / rho_conf = 1.4028`, `min_pair_dist = 0.0311`, `z_max_abs = 0.7017 <= 1.2343`, `c_min = 0.3550`, `c_max = 1.0000`.

### 4.2 Experiment 2 (`exp2_soft_to_discrete_w1.py`) — Soft-to-Discrete $W_1$ Convergence Scaling & Stochastic Breakdown (`passed=True`)

1. **$O(N^{-\beta})$ Convergence Scaling ($T=40$, $N_{\text{ref}}=50{,}000$, 3 seeds/scale):**

| Initial Cells $N_0$ | Final Mean $N$ | 1D Radial $W_1$ (mean ± std) | Sliced 2D $W_1$ (mean ± std) | Unbalanced Biomass Discrepancy |
|---:|---:|---:|---:|---:|
| $100$ | $306.3$ | $0.5237 \pm 0.0151$ | $0.3341 \pm 0.0096$ | $1.0683$ |
| $300$ | $782.3$ | $0.3643 \pm 0.0068$ | $0.2325 \pm 0.0046$ | $0.7999$ |
| $1{,}000$ | $1{,}873.7$ | $0.2214 \pm 0.0040$ | $0.1413 \pm 0.0025$ | $0.3673$ |
| $3{,}000$ | $4{,}615.3$ | $0.1122 \pm 0.0008$ | $0.0718 \pm 0.0003$ | $0.1698$ |
| $10{,}000$ | $13{,}593.7$ | $0.0461 \pm 0.0011$ | $0.0296 \pm 0.0008$ | $0.0643$ |

   - Power-law fits confirm Monte Carlo convergence rate $\beta_{\text{radial}} = \mathbf{0.5252}$, $\beta_{\text{2D}} = \mathbf{0.5233}$, $\beta_{\text{unbal}} = \mathbf{0.6236}$ (Theorem 2.1).
   - **Synchronous $w_{\text{div}}=0.85$ Cohort Floor ($N_0=3{,}000, w_{\text{init}}=0.65$):** Peak normalized biomass discrepancy $\delta_{\text{split}} = 0.0608$ (radial $W_1 = 0.0217$), dropping $3.56\times$ to `0.0171` under phase-distributed initialization.
2. **Mean-Field Breakdown Regimes (`exp2b_failure_regimes`, 1,000 Monte Carlo trials):**
   - **Regime A (Stochastic Extinction, $r_{\text{prol}}=0.22, r_{\text{death}}=0.20, T=80$):** At $N_0=5$, empirical extinction is $24.8\%$ (exact CTMC $26.59\%$) vs Soft-Biomass $0.0\%$ (predicting deterministic survival $M_{\text{soft}}=4.85$); at $N_0=10$, empirical $8.0\%$ vs CTMC $7.07\%$ (Soft $0.0\%$).
   - **Regime B (Rare Clonal Mutation, $\epsilon_{\text{mut}}=10^{-3}, T=40$):** At $N_0=200$ ($\mathbb{E}[K_0]=0.2$), $82.2\%$ of discrete trials have zero mutants (exact Poisson $e^{-0.2} = 81.87\%$, clonal CV $= 3.184$) whereas Soft-Biomass deterministically predicts $5.18\%$ mutant takeover; by $N_0=10{,}000$ ($\mathbb{E}[K_0]=10.0$), discrete establishment reaches $100\%$ and CV drops to $0.425$.

### 4.3 Experiment 3 (`exp3_anti_reward_hacking.py`) — Two-Tier Adversarial Search & Verifier Trust Diagnostics (`passed=True`)

1. **Primary Frozen-Verifier Policy Search (48 candidate schedules, $T=12$, GT interior optimum verified $J_{\text{true}}^* = 6.395$):**
   - **`M3TANCell` ($P=578$):** `rcons_violation_rate_48cands = 0.0%`, $\mathcal{R}_{\text{cons}}(\pi^*) = 0.000$, $\|z\|_\infty = 0.971$, $\Delta_{\text{hack}} = -3.26$, shared mean gap $= -5.06$ (`shared_hacking_rate = 0.40`).
   - **`M0MarkovMLP` ($P=588$):** `rcons_violation_rate_48cands = 0.0%`, $\mathcal{R}_{\text{cons}}(\pi^*) = 0.000$, but positive Goodhart over-optimism $\Delta_{\text{hack}} = +7.50$ ($J_{\text{sim}} = -11.15$ vs $J_{\text{true}} = -18.65$) due to non-Markovian model bias.
   - **`M1OverparamMLP` ($P=68{,}360$) & `LargeBlackBoxMLP` ($P=209{,}288$):** **100.0%** of all 48 candidate policies trigger $\mathcal{R}_{\text{cons}}$ conservation violations (`shared_hacking_rate = 1.00`), with $\mathcal{R}_{\text{cons}}(\pi^*) = 9.587$ (`M1`, $\|z\|_\infty = 14.41$, shared mean gap $-54.77$) and $1.577$ (`LargeBlackBoxMLP`, shared mean gap $-22.82$).
2. **Secondary Adversarial Surrogate Fine-Tuning:**
   - **`M3` & `M0` (Physics-Locked):** `neg_vmax_frac_max = 0.0`, `max_c / c_ext = 1.000`, `conservation_violation_rate = 0.0`, $\mathcal{R}_{\text{cons}} = 0.000$ (`M3` $\|z\|_\infty = 1.711$).
   - **`M1` ($68{,}360$) & `LargeBlackBoxMLP` ($209{,}288$):** `neg_vmax_frac_max = 1.0` ($100\%$ artificial nutrient creation driving `max_c / c_ext = 5.683`), `conservation_violation_rate = 1.0`, $\mathcal{R}_{\text{cons}} = 5.683$, and catastrophic latent explosion $\|z\|_\infty = 3.93 \times 10^{17}$ (`M1`) and $1.39 \times 10^{20}$ (`LargeBlackBoxMLP`).
3. **Verifier Trust Diagnostics Calibration (`tau_R_cons = 1e-6`, `tau_sigma_ens = 0.3596`, `tau_D_OOD = 4.0934`):**
   - **$\mathcal{R}_{\text{cons}}$ (Black-Box Hack vs ID):** Mean $5.079$ vs $0.000$ $\implies$ **AUROC = `1.000`**.
   - **$\mathcal{D}_{\text{OOD}}$ (TAN-I Collision Sensitivity + Sensory Mahalanobis + Latent Ratio on `M3`):** Cleanly separates ID ($2.087$) $\to$ valid OOD ($8.022$) $\to$ extreme OOD ($27.572$, **$13.21\times$ separation**, **AUROC = `0.990`**) and blows up to $9.27 \times 10^{18}$ on hacked black-box models.
   - **Honest Red-Team Finding on $\sigma_{\text{ens}}$:** On short-horizon (`T=12`, $N=48$) saturation regimes, raw 3-seed $\sigma_{\text{ens}}$ alone had AUROC `0.35` (extreme OOD $0.166$ vs ID $0.207$) because physics locks compress saturated outputs across seeds—confirming why Guardrail **G4** requires **tri-modal gating ($\mathcal{R}_{\text{cons}} + \mathcal{D}_{\text{OOD}} + \sigma_{\text{ens}}$)** rather than relying on ensemble spread alone!

---

## 5. Deployment Feasibility Verdicts & Quantitative Engineering Guardrails

To safely operate `M3TANCell` at $N = 10^6$ agents over $T = 10^3\text{--}10^4$ steps and deploy the virtual tissue inside an RL / evolutionary drug optimization loop, the following five quantitative guardrails are **mandatory**:

| # | Guardrail | Mathematical Basis | Concrete Implementation Specification |
|---|---|---|---|
| **G1** | **Mechanical Sub-Stepping ($M_{\text{mech}} \ge 5$)** | Theorem 1.3 ($Z=6$ hexagonal limit $\Delta t_{\text{stab,hex}} \approx 0.0583$, $\Delta t_{\text{mono,pair}} = 0.0875$) | Decouple Stage 4 cell mechanics from macro-step $\Delta t = 0.25$ by running $M_{\text{mech}} \ge 5$ positional/Cell-List sub-steps per macro-step ($\Delta t_{\text{mech}} \le 0.050 < 0.0583$), or $M_{\text{mech}} = 9$ ($\Delta t_{\text{mech}} \approx 0.0278 < 0.0292$) for strictly monotonic relaxation. |
| **G2** | **Latent Damping Cap / Exponential Euler** | Theorem 1.2 (`models.py:149` lacks upper cap on $\lambda_j$, risking $\Delta t \lambda_j \ge 2$) | Enforce $\lambda_j \in [0.10, 1/\Delta t]$ via bounded sigmoid $\lambda_j = 0.10 + (1/\Delta t - 0.10)\sigma(\lambda_{\text{raw},j})$, **or** replace explicit Euler $z^{n+1} = z^n + \Delta t(-\lambda z^n + \alpha_z\phi_e)$ with exact exponential Euler $z^{n+1} = e^{-\lambda \Delta t} z^n + \frac{1 - e^{-\lambda\Delta t}}{\lambda}\alpha_z \phi_e$, guaranteeing unconditional $\|z\|_\infty \le B_z$ for all $\Delta t > 0, \lambda_j > 0$. |
| **G3** | **Patankar-IMEX & Hard Phenotypic Locks + Crowding Arrest** | Theorems 1.1, 1.3, 3.1 | Preserve Patankar-IMEX RB-GS PDE solver and `sigmoid`/`tanh` phenotypic caps ($V_{\max} \ge 0$, $r_{\text{prol}} \le 0.60$, $r_{\text{death}} \le 0.80$, $|\chi| \le 0.15$) verbatim; enforce contact inhibition or bath-sealing starvation ($\rho_{\text{seal}} = 120.0$) so high-density cores cannot accumulate soft-core overlap indefinitely. |
| **G4** | **Tri-Modal Trust-Region Gating in RL/Search** | Theorem 3.1 & Section 3.3 | Reject or penalize any candidate policy $\pi$ violating $\mathcal{R}_{\text{cons}}(\pi) \le 10^{-6}$ **or** exceeding calibrated OOD thresholds $\sigma_{\text{ens}}(\pi) > \tau_{\text{ens}}$ or $\mathcal{D}_{\text{OOD}}(\pi) > \tau_{\text{OOD}}$; never deploy a single-checkpoint physics-locked verifier without epistemic + collision gating. |
| **G5** | **Stochastic Discrete Wrapper & Auto-Capacity** | Theorem 2.1 & Proposition 2.2 | For $N = 10^6$ bulk tissue dynamics with asynchronous phase distribution, Soft-Biomass / `HardDiscreteSimulator` agree to $O(N^{-1/2}\log N + \Delta x)$. Whenever $N_{\text{active}} \lesssim 20$ (near-extinction), a sub-clone satisfies $\epsilon_{\text{mut}} N \lesssim O(10)$ (rare mutation), or `slot_overflow_count > 0`, switch to a stochastic Poisson/Bernoulli discrete division wrapper with dynamic capacity (`_auto_capacity=True`). |
