# TAN-Cell (`tan-tissue-micro` v1.0.0)

[![Live 5-Mode Web Lab](https://img.shields.io/badge/Live_Demo-5--Mode_Web_Lab-0ea5e9?style=for-the-badge)](https://20171806011.github.io/tan-tissue-micro/web_lab/)
[![Interactive Docs Portal](https://img.shields.io/badge/Docs-Interactive_Portal-10b981?style=for-the-badge)](https://20171806011.github.io/tan-tissue-micro/docs/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_v2.1-8b5cf6?style=for-the-badge)](https://20171806011.github.io/tan-tissue-micro/paper/main.pdf)
[![DOI](https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.25707116-1e40af?style=for-the-badge)](https://doi.org/10.5281/zenodo.25707116)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25707116.svg)](https://doi.org/10.5281/zenodo.25707116)
[![TAN-Cell CI](https://github.com/20171806011/tan-tissue-micro/actions/workflows/ci.yml/badge.svg)](https://github.com/20171806011/tan-tissue-micro/actions/workflows/ci.yml)
[![Lean 4 Cloud Kernel](https://github.com/20171806011/tan-tissue-micro/actions/workflows/lean4-verify.yml/badge.svg)](https://github.com/20171806011/tan-tissue-micro/actions/workflows/lean4-verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Try Live in Browser (Zero Install, Runs Locally in JS):** [**5-Mode Interactive Tissue Lab**](https://20171806011.github.io/tan-tissue-micro/web_lab/) · [**Interactive Docs & SRAM Portal**](https://20171806011.github.io/tan-tissue-micro/docs/) · [**Project Landing Hub**](https://20171806011.github.io/tan-tissue-micro/) · [**2D PyTorch-Parity Demo**](https://20171806011.github.io/tan-tissue-micro/demo_web/)

**A 578-parameter physics-locked non-Markovian multicellular tissue simulator** (`2,312 B` FP32, `1,688 FLOPs/cell`) unifying a differentiable soft-biomass trainer (`SoftTissueSimulator`), a race-free $O(N)$ Numba spatial-hash discrete engine (`HardDiscreteSimulator`), a **live 1,000,000-cell CPU Structure-of-Arrays engine** (`4.46M` micro / `1.32M` coupled cells/s in `140.16 MiB`), unconditionally positivity-preserving Patankar-IMEX reaction-diffusion PDEs, theoretical stability guardrails (`exp_euler`, `M_mech >= 5`), $O(N)$ tri-modal trust diagnostics (`TriModalTrustMonitor`), a declarative Python/ParaView SDK (`studio_sdk`, 9 presets + `sweep`), a Spatial Omics counterfactual bridge (`spatial_omics_bridge`), a **5-mode zero-install offline browser lab** (`web_lab/`), one-command deployment (`deploy/`), a standalone offline documentation portal (`docs/`), and a **full-stack 18/18 Lean 4.36.0 cloud-kernel-verified proof suite** (`formal_lean4/`, `20,756` lines, `1,052.5 KB`, `390` declarations, `173` `#print axioms` audits, **`0 sorry / 0 admit / 0 custom axiom`**).

> **Unified Release `v1.0.0` (2026-12-28):** Python package & CLIs (`tan-tissue`, `tan-studio`, `tan-spatial` in [`pyproject.toml`](pyproject.toml), [`CHANGELOG.md`](CHANGELOG.md)), Open-Source Governance ([`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE)), Publication Manuscript ([`paper/main.pdf`](paper/main.pdf)), and 18/18 Cloud-Kernel-Verified Lean 4 Proof Suite (GitHub Actions Run `52124725552`).

<p align="center">
  <img src="assets/hero_overview.png" alt="TAN-Cell 4-Panel Hero Overview" width="88%" />
</p>

<p align="center">
  <img src="assets/spheroid_healing_demo.gif" alt="2D Spheroid Growth, 1/3 Wedge-Cut Healing & Pulsed Drug Demo" width="52%" />
</p>

---

## Table of Contents

- [3-Tier Turnkey Quickstart (Zero-Install Browser -> Local Hub -> Python/1M-Cell CLI)](#3-tier-turnkey-quickstart-zero-install-browser---local-hub---python1m-cell-cli)
- [Why 578 Physics-Locked Parameters Beat 68k–Billion-Parameter Black Boxes](#why-578-physics-locked-parameters-beat-68kbillion-parameter-black-boxes)
- [Three-Tier Data Provenance & Explicit Synthetic-Data Disclosure](#three-tier-data-provenance--explicit-synthetic-data-disclosure)
- [Turnkey `studio_sdk`, `spatial_omics_bridge`, `deploy/` & Offline Docs Portal](#turnkey-studio_sdk-spatial_omics_bridge-deploy--offline-docs-portal)
- [Zero-Install 5-Mode Offline Browser Lab (`web_lab/`) & Reference Simulator (`demo_web/`)](#zero-install-5-mode-offline-browser-lab-web_lab--reference-simulator-demo_web)
- [Full-Stack Lean 4.36.0 Cloud-Kernel-Verified Suite (`formal_lean4/`, All 18 `.lean` Files)](#full-stack-lean-4360-cloud-kernel-verified-suite-formal_lean4-all-18-lean-files)
- [Core Benchmarks, 6-Model SOTA Leaderboard & 1,000,000-Cell Scaling](#core-benchmarks-6-model-sota-leaderboard--1000000-cell-scaling)
- [Dual Real Wet-Lab Benchmarks (Tier 1)](#dual-real-wet-lab-benchmarks-tier-1)
- [Multi-Organ, Clinical Twin, Organoid & Evolutionary Frontier Suites (Tier 2 *In Silico*)](#multi-organ-clinical-twin-organoid--evolutionary-frontier-suites-tier-2-in-silico)
- [Manuscript, Testing, Governance & Repository Map](#manuscript-testing-governance--repository-map)
- [Citation](#citation)

---

## 3-Tier Turnkey Quickstart (Zero-Install Browser -> Local Hub -> Python/1M-Cell CLI)

Choose the onboarding tier that fits your workstation — **everything runs locally on a standard laptop CPU with zero external CDNs and zero cloud keys**:

### Tier A — Zero-Install Browser (0 Seconds, Online or Offline `file://`)
Launch directly on **GitHub Pages** or double-click the local self-contained HTML files in Chrome, Edge, Firefox, or Safari:
- **5-Mode Interactive Tissue Lab:** [**Play Live Online**](https://20171806011.github.io/tan-tissue-micro/web_lab/) · Local [`web_lab/index.html`](web_lab/index.html) — 2D Spheroid + Surgical Scalpel (`578p`), 4-Type Immune-TME (`802p`), True 3D Spheroid (`24³`), Warburg Acidosis & Weak-Base PK (`699p`), Cardiac 4V BOCF hERG Proarrhythmia (`709p`), with live `R_cons = 0.00e+00` telemetry and CSV/JSON/PNG export.
- **Interactive Documentation Portal v2.1:** [**Browse Online**](https://20171806011.github.io/tan-tissue-micro/docs/) · Local [`docs/index.html`](docs/index.html) — SRAM/Register-File Calculator, Live 18/18 Lean 4 Registry, and 12-Model Architecture Explorer.
- **2D PyTorch-Parity Reference Simulator:** [**Play Live Online**](https://20171806011.github.io/tan-tissue-micro/demo_web/) · Local [`demo_web/index.html`](demo_web/index.html) (`6.38e-08` max abs err vs PyTorch).

### Tier B — One-Command Local Lab Hub, Conda, or Docker (`deploy/`)
```bash
# Pure Python stdlib local web hub (zero third-party packages required!)
python deploy/launch_tan_lab.py --port 8765
python deploy/launch_tan_lab.py --self-test

# One-command onboarding + verify (Linux/macOS or Windows PowerShell)
./deploy/quickstart.sh --verify-only
# Windows: powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --verify-only

# Reproducible Conda or Docker Compose
conda env create -f deploy/environment.yml && conda activate tan-tissue
docker compose -f deploy/docker-compose.yml up --build tan-lab
```

### Tier C — Editable Python Install, Turnkey CLIs & 1M-Cell Engine (`Python >= 3.11`)
```bash
# 1. Install `tan-tissue` v1.0.0 (registers `tan-tissue`, `tan-studio`, `tan-spatial` CLIs)
pip install -e . --no-build-isolation
# (In pre-populated environments with torch/numpy/scipy/numba/pandas/matplotlib/pillow: add --no-deps)
# (On Linux/macOS without Intel TBB installed: export NUMBA_THREADING_LAYER=workqueue)

# 2. Verify live formal numerical invariants (5/5 [PASS]) & inspect 18/18 Lean 4 index
tan-tissue verify
tan-tissue info

# 3. Run turnkey Studio SDK presets (9 presets + parameter sweeps + ParaView VTK & HTML reports)
tan-studio doctor
tan-studio list-presets
tan-studio run --preset spheroid_3d_compact --out runs/3d_showcase --fast --export-vtk --export-html

# 4. Run Spatial Omics Bridge counterfactual biopsy pipeline (synthetic Visium / MERFISH samples)
tan-spatial --help

# 5. Generate 2D spheroid growth -> 1/3 wedge-cut healing -> pulsed drug assets & O(N) CPU scaling
tan-tissue demo --out assets/
tan-tissue bench --scales 1000 10000 100000

# 6. Run live 1,000,000-cell Structure-of-Arrays CPU benchmark (< 250 MB RSS)
python research_million_cell_scale/run_million_scale_bench.py --quick
```

### Minimal Python API

```python
from tan_tissue import (
    SimConfig,
    M3TANCell,
    HardDiscreteSimulator,
    TriModalTrustMonitor,
    extract_m3_numpy_weights,
)

# Guardrails G1 & G2: M_mech=5 (dt_mech = 0.05 < 0.05833 Z=6 limit) + exp_euler
cfg = SimConfig(L=1.2, G=64, M_mech=5)
model = M3TANCell(cfg, latent_integrator="exp_euler", lambda_max=4.0)
model.eval()

weights = extract_m3_numpy_weights(model)
sim = HardDiscreteSimulator(cfg, weights, max_cells=4096)
sim.warmup()
sim.init_disk(n_cells=256, radius=0.35, seed=0, c_ext=1.0, p_ext=0.0)

stats = sim.step(c_ext=1.0, p_ext=0.25, dt=cfg.dt)
monitor = TriModalTrustMonitor()
report = monitor.evaluate_step(
    V_max=stats["V_max"],
    r_prol=stats["r_prol"],
    r_death=stats["r_death"],
    c_grid=sim.c_grid,
    p_grid=sim.p_grid,
    c_max_bound=1.0,
    p_max_bound=0.25,
)
assert report.R_cons == 0.0 and report.trusted
```

---

## Why 578 Physics-Locked Parameters Beat 68k–Billion-Parameter Black Boxes

Under Mori-Zwanzig coarse-graining of $10^4\text{--}10^9$ intracellular molecular variables onto mesoscopic tissue observables, unresolved fast modes collapse into an exponentially decaying memory kernel over an intrinsic slow manifold. `M3TANCell` exploits this structure with **578 trainable parameters** (`2,312 B` FP32, `1,688 FLOPs/cell`), strictly **$O(1)$ in history window length $W$** ($\partial P / \partial W = 0$):

- **GPU SRAM / Register-File Residency:** `2,312 B` fits inside **`1.76%`** of a GPU SM's `128 KB` shared memory (`0.9%` of register file), whereas `M1OverparamMLP` (`68,360` params = `273,440 B > 256 KB`) overflows SMEM/L1 and triggers global DRAM thrashing.
- **Zero Physical Violations ($\Delta_{\text{phys-viol}} \equiv 0$, $\mathcal{R}_{\text{cons}} \equiv 0$):** `sigmoid`/`tanh` phenotypic locks enforce $V_{\max} \in [0, 0.0040]$, $r_{\text{prol}} \in [0, 0.60]$, $r_{\text{death}} \in [0, 0.80]$, $|\chi| \le 0.15$, and dissipative latent contraction $-\Lambda z$ ($\lambda_k \ge 0.10$), guaranteeing $[0, c_{\max}]$ and $[0, p_{\max}]$ Patankar-IMEX PDE box invariance for any substep $\Delta t_{\text{sub}} > 0$.
- **10.87× Tighter Rademacher Capacity:** $\sqrt{68{,}360 / 578} = 10.87\times$ capacity reduction eliminates adversarial reward-hacking (`0.00` conservation violations vs `1.00` on unconstrained MLPs and Particle-NCA), while 1D metric band-pass attention $-\gamma_m (q_{i,m} - k_{i,m,\tau})^2$ recovers non-monotonic hypoxic/Zone-2 hormetic niches missed by Markov MLPs.
- **Foundation-Model Distillation Synergy:** Large static cell foundation models can act as offline $t=0$ patient-biopsy encoders that distill into `56` cached FiLM floats (`+0.561%` per-step rollout overhead, `0` conservation violations), while `TAN-Cell` serves as the fast, physics-locked $10^6$-agent forward verifier.

| Block | Module / Mechanism | Params | Key Invariant |
|---|---|---:|---|
| 1 | Stage 1 Rectified Surprise Gate $S_i = \operatorname{ReLU}(u_i - \mu(H_i) - \varepsilon)$ | `4` | Positive threshold $\varepsilon = \operatorname{softplus}(\tilde{\varepsilon})$ |
| 2 | P1-A 2-Head Metric Band-Pass Attention $-\gamma_m (q_{i,m} - k_{i,m,\tau})^2$ | `50` | $O(1)$ params in $W$; non-monotonic hypoxic/Zone-2 response |
| 3 | Bias-Free Surprise-Modulated Context Injection $\tanh(W_s S_i) \odot C_i$ | `16` | Zero drift when $S_i = 0$ |
| 4 | Dissipative Latent ODE ($-\Lambda z_i + \alpha_z \odot \phi_e$, $\lambda_k \ge 0.10$) | `348` | `exp_euler`: $\|z_i^{n+1}\|_\infty \le \max(\|z_i^n\|_\infty, B_z)$ $\forall \Delta t > 0$ |
| 5 | Physics-Locked Phenotypic Readout (`sigmoid` / `tanh`) | `160` | $V_{\max}\ge 0$, Patankar-IMEX $[0, c_{\max}]$ box invariance |
| **Total** | **`M3TANCell`** (`2,312 B` FP32, `1,688 FLOPs/cell`) | **`578`** | **$\Delta_{\text{phys-viol}} \equiv 0$, $O(1)$ in $W$** |

---

## Three-Tier Data Provenance & Explicit Synthetic-Data Disclosure

Every dataset, cohort, and benchmark in `tan-tissue-micro` is explicitly categorized into three transparent evidence tiers (mirroring Table `tab:data_provenance` in [`paper/main.pdf`](paper/main.pdf)):

| Evidence Tier | Modules / Datasets | Provenance & Disclosure | Verification Audit |
|---|---|---|---|
| **Tier 1 — Real Wet-Lab** | `data/browning_elife2021/`, `wetlab_extra/` | Real human WM983b/WM793b melanoma spheroids (Browning *eLife* 2021, `16,045` rows) & PC-3 prostate cancer scratch assays (Jin 2016 / Browning 2020, `27` CSVs / `9` wells); `allow_synthetic_fixture=false`. | Exact SHA-256 manifests; blind zero-shot generalization across densities, modalities & cell lines. |
| **Tier 2 — Mechanistic *In Silico* Synthetic** | Core Steps 1–2, E1–E3, `benchmarks_sota/`, `research_million_cell_scale/`, `immune_tme_demo/`, Phases `1b/2/3a/3b`, `research_fm_distillation/`, `research_virtual_clinical_trial/` ($n=100$), `spatial_omics_bridge/`, `research_organoid_morphogenesis/`, `research_evolutionary_resistance/` | **Explicitly disclosed as mechanistic synthetic benchmarks & virtual cohorts** (`is_synthetic=true, pii_present=false`; **zero real patient clinical records or PII**). Deterministically generated from published biophysical PDE/ODE governing equations (Patankar-IMEX, Henderson-Hasselbalch, 3D nematic $Q_{ij}$, 4V BOCF, 3-compartment PBPK, Darwinian competitive release, $\mathrm{O}_2$/Wnt budding) with fixed seeds and open reproduction scripts. | Multi-seed statistics (Welch/MWU, Cohen's $d$), $\mathcal{R}_{\text{cons}}=0.0$, finite JSON, PyTorch/Numba/JS parity, and automated `pytest` suites. |
| **Tier 3 — Deductive Formal Proofs** | `formal_lean4/` (`18` `.lean` files) | Deductive Lean 4.36.0 + Mathlib4 mathematical proofs independent of empirical datasets (`20,756` lines, `390` declarations, `173` `#print axioms` audits). | GitHub Actions Cloud Kernel Run `52124725552` (`0 sorry`, standard axioms only). |

---

## Turnkey `studio_sdk`, `spatial_omics_bridge`, `deploy/` & Offline Docs Portal

### 1. Declarative `studio_sdk` (`tan-studio`, 9 Built-in Presets + Parameter Sweep)
[`studio_sdk/`](studio_sdk/README.md) provides a declarative JSON/YAML experiment platform across **6 backends** (`2d_m3`, `3d_m3`, `immune_tme_4type`, `phase1b_metabolism`, `phase3_cardiac_bocf`, `million_cell_soa`) with unconditional guardrail enforcement (`M_mech >= 5`, `latent_integrator == "exp_euler"`), multi-parameter `sweep` with Pareto analysis, ParaView Legacy ASCII 3.0 VTK export, and zero-CDN interactive HTML reports:

| Preset (`studio_sdk/presets/*.json`) | Backend | Focus & Key Observable |
|---|---|---|
| `spheroid_2d_healing` | `2d_m3` | 2D spheroid growth + 1/3 `wedge_cut` + wound regeneration (`angular_gap_fill`) |
| `spheroid_3d_compact` | `3d_m3` | True 3D FCC spheroid + 7-point Patankar-IMEX + 27-bin CSR $O(N)$ (`R_eff`, 3-layer shells) |
| `immune_tme_cold_to_hot` | `immune_tme_4type` | 802p `FiLMTANCell` 4-type TME; stromal intervention flips cold exclusion |
| `pulsed_chemo_trust_gated` | `2d_m3` | Alternating `drug_pulse` + `hypoxia_step` gated by `TriModalTrustMonitor` |
| `monolayer_scratch_pc3` | `2d_m3` | Open-dish PC-3 scratch closure with `rho_seal=800.0` normoxia scaling |
| `immune_tme_intervention` | `immune_tme` | Multi-organ immune TME adapter (`802p` `FiLMTANCell`) stromal CAF barrier disruption |
| `warburg_acidosis_alkalization` | `warburg_metabolism` | 699p `MetabolicPKTANCell` Warburg core acidosis, weak-base ($\mathrm{p}K_a=8.4$) ion-trapping & buffer alkalization |
| `cardiac_herg_proarrhythmia` | `cardiac_bocf` | 709p `CardiacTANCell` 4V BOCF electrophysiology, hERG $\text{APD}_{90}$ & EAD/reentry |
| `million_cell_soa_fast` | `million_cell_soa` | Live Float32 Structure-of-Arrays CPU engine (`100k` default, scalable to `1,000,000` cells) |

### 2. Spatial Omics Bridge (`spatial_omics_bridge/`, `tan-spatial`)
Maps synthetic Visium (`420` spots) and MERFISH (`460` cells) spatial transcriptomics biopsies (`AnnData`/CSV/NPZ) into physics-locked biophysical initial states and runs conserved counterfactual therapy predictions (`counterfactual_report.html`, `.vtk`, `R_cons = 0.0`).

### 3. Deployment Kit (`deploy/`) & Offline Docs Portal (`docs/`)
- [`deploy/launch_tan_lab.py`](deploy/launch_tan_lab.py): Pure-stdlib HTTP landing hub serving `/web_lab/index.html`, `/docs/index.html`, `/demo_web/index.html`, and live `/api/status` (with strict path-traversal and `nosniff` protection).
- [`docs/index.html`](docs/index.html) (`docs/build_docs.py` v2.1.0, `docs/verify_packaging.py`): Zero-CDN, mobile-responsive interactive portal verified via Playwright (desktop + `375x812` mobile zero-overflow) and isolated wheel dry-run tests.

---

## Zero-Install 5-Mode Offline Browser Lab (`web_lab/`) & Reference Simulator (`demo_web/`)

- **5-Mode Interactive Web Lab ([`web_lab/index.html`](web_lab/index.html) · [`web_lab/README.md`](web_lab/README.md)):** Embeds exact FP32 weights (`weights_bundle.json`) and engine (`tan_lab_engine.js`) inline with live `R_cons = 0.00e+00` telemetry and CSV/JSON/PNG export:
  1. **Mode 1 — 2D Spheroid & Surgical Scalpel (`578p` `M3TANCell`):** `64×64` Patankar-IMEX $\mathrm{O}_2$/drug PDEs, `1/3` surgical wedge cut, freehand scalpel brush, and editable pulsed schedules.
  2. **Mode 2 — 4-Type Immune-TME (`802p` Branchless `FiLMTANCell`):** Tumor, CD8+ T-cell, Macrophage, and CAF/Stroma with coupled $\mathrm{O}_2$ + CXCL9/10 PDEs (*Hot Inflamed*, *Cold Excluded*, *Stromal Intervention*).
  3. **Mode 3 — True 3D Spheroid Explorer (`578p` `M3TANCell`, `24³`):** `13,824`-voxel 7-point Patankar-IMEX, 27-bin spatial hash, 360° drag rotation, and interactive Z-slice slider.
  4. **Mode 4 — Warburg Acidosis & Weak-Base PK (`699p` `MetabolicPKTANCell`):** 4-field $\mathrm{O}_2$/Glucose/$\mathrm{pH}_e$/Drug PDEs with weak-base ion-trapping vs. buffer alkalization toggles.
  5. **Mode 5 — Cardiac 4V BOCF Electrophysiology (`709p` `CardiacTANCell`):** Live action-potential wave propagation, hERG blockade slider, $\text{APD}_{90}$/EAD monitoring, and spiral-wave reentry induction.
- **Cross-Runtime PyTorch-Parity Verification (`demo_web/test_web_equivalence.py`, `web_lab/test_web_lab.py`):** Node.js vs PyTorch FP32 max abs error = **`6.38e-08`** (`m3_578`), **`8.59e-08`** (`film_802`), `< 1.25e-07` across all four weight bundles, plus AST-verified zero cell-type branching in `filmForwardStep`.

---

## Full-Stack Lean 4.36.0 Cloud-Kernel-Verified Suite (`formal_lean4/`, All 18 `.lean` Files)

All mathematical guarantees across the entire multi-organ, clinical-twin, organoid, and evolutionary stack are formalized in **Lean 4 + Mathlib4 (`leanprover/lean4:v4.36.0`)** across **all 18 `.lean` files** (`17` core modules + `AllTheorems.lean`; `20,756` lines, `1,052,481 B` source, `390` declarations, `153` core / `173` total `#print axioms` audits, **`0 sorry` / `0 admit` / `0 native_decide` / `0 custom axiom`** — strictly standard `[propext, Classical.choice, Quot.sound]`), **100% Cloud-Kernel-Verified** via GitHub Actions Run **`52124725552`** (`.github/workflows/lean4-verify.yml`, `lake build MathLab.Projects.TANTissue.AllTheorems` in `44.13 s`, `0` errors):

| # | Lean 4 File | Lines / Decls (Audits) | Formally Verified Guarantees (Cloud Run `52124725552`) |
|---:|---|---:|---|
| 1 | [`Expressivity.lean`](formal_lean4/Expressivity.lean) | `712` / `29` (`10`) | TAN-I order locking, hypoxic band-pass impossibility vs 1D metric sufficiency, softmax spillover bound, collision separation & $W \ge 2$. |
| 2 | [`MoriZwanzig.lean`](formal_lean4/MoriZwanzig.lean) | `521` / `20` (`10`) | Discrete Mori-Zwanzig / Dyson identity, irreducible Markov $L^2$ error floor, Prony bound, `M3=578` / `M0=588` / `M1=68360` & $O(1)$-in-$W$. |
| 3 | [`PDESolver.lean`](formal_lean4/PDESolver.lean) | `1,293` / `32` (`21`) | 2D/3D Patankar-IMEX RB-GS $[0, C^*]$ box invariance, $M$-matrix DMP, 2D/3D CIC mass conservation, explicit Euler CFL & neg-$V_{\max}$ counterexamples. |
| 4 | [`DynamicsStability.lean`](formal_lean4/DynamicsStability.lean) | `1,120` / `25` (`12`) | 3-regime explicit-Euler Lyapunov stability, unconditional Exp-Euler invariance, bounded soft-core force, $Z=6$ limit (`7/120`, `M_mech >= 5`), mitosis conservation. |
| 5 | [`Identifiability.lean`](formal_lean4/Identifiability.lean) | `854` / `14` (`8`) | Four macro-to-micro gauge symmetries ($\mathcal{G}_1\text{--}\mathcal{G}_4$) and $\mathcal{P}_{\min}$ 4-protocol full-rank injectivity. |
| 6 | [`AntiRewardHacking.lean`](formal_lean4/AntiRewardHacking.lean) | `1,071` / `36` (`9`) | $\Delta_{\text{phys-viol}}(\text{M3}) \equiv 0$, 1D radial $W_1 \le 2\text{D } W_1$, stochastic extinction gap, Rademacher ratio (`> 10.8x`), SMEM (`2,312 B < 128 KB`), `1,688` FLOPs/cell, 0% warp divergence. |
| 7 | [`CoupledAndScaling.lean`](formal_lean4/CoupledAndScaling.lean) | `1,658` / `46` (`13`) | All-time coupled tissue invariance + mitosis witness, $R_{\text{crit,3D}} = \sqrt{3/2}\,R_{\text{crit,2D}}$, $10^8$ Morton-RLE (`> 24x`, `< 2 GB`), multi-rate work reduction, Phase-4 budget $\le 2{,}000$. |
| 8 | [`BiologicalControlAnd3D.lean`](formal_lean4/BiologicalControlAnd3D.lean) | `770` / `14` (`11`) | Goodhart gap reduction, tri-modal trust gate, contact inhibition, 5-component traceless symmetric nematic $Q$-tensor, implicit upwind positivity vs $\text{CFL}=81{,}000$ breakdown, rare-mutant extinction. |
| 9 | [`NumericalRefinement.lean`](formal_lean4/NumericalRefinement.lean) | `735` / `15` (`7`) | Finite-precision perturbed Exp-Euler & Patankar box bounds, discrete Gronwall cross-backend equivalence (`< 1e-5`), max-subtracted softmax shift invariance, regularized distance bounds. |
| 10 | [`MetabolismAndPK.lean`](formal_lean4/MetabolismAndPK.lean) | `547` / `7` (`7`) | Phase 1b Warburg 2:1 stoichiometry (`J_acid=0` at `g=0`), Henderson-Hasselbalch weak-base/acid monotonicity, Doxorubicin `> 88%` acidosis suppression, acid Patankar box, PK Exp-Euler, `699p` budget. |
| 11 | [`ECMVascular.lean`](formal_lean4/ECMVascular.lean) | `1,284` / `24` (`5`) | Phase 2 antiparallel $Q_{ij}$ preservation (`S_ECM=1`), nematic contact-guidance mobility PD, 3D implicit upwind ADR $M$-matrix & $[0, C^*]$ box at $\text{CFL}=81{,}000$, hepatic lobule zonation, `692p` budget. |
| 12 | [`CardiacElectroMechanics.lean`](formal_lean4/CardiacElectroMechanics.lean) | `488` / `7` (`6`) | Phase 3b Rush-Larsen gate $[0,1]$ invariance vs explicit-Euler breakdown, symmetric CSR Laplacian conservation, anisotropic CV $\sqrt{D_\parallel/D_\perp}$, 16-brick L2 traffic reduction, `709p` budget. |
| 13 | [`LiverPBPKAndMultiorgan.lean`](formal_lean4/LiverPBPKAndMultiorgan.lean) | `1,405` / `15` (`10`) | Phase 3a 3-compartment PBPK mass conservation & positivity, hepatic zonation inverse gradient, Zone-2 band-pass niche uniqueness, fractionation convex toxicity advantage, `632p+12p` invariants. |
| 14 | [`FMDistillationAndActiveLearning.lean`](formal_lean4/FMDistillationAndActiveLearning.lean) | `1,205` / `30` (`6`) | Offline $t=0$ FM distillation zero runtime overhead, distilled `578p` student zero conservation violations, triangle/Lipschitz bound, active-learning variance contraction, `100M -> 578p` compression ratio. |
| 15 | [`MillionCellAndClinicalDigitalTwin.lean`](formal_lean4/MillionCellAndClinicalDigitalTwin.lean) | `681` / `16` (`6`) | `1,000,000`-cell SoA linear memory (`< 150 MB`), spatial-hash bin count conservation, digital-twin counterfactual dominance, hard cardiac safety invariance, unconstrained mis-dosing counterexample, spatial omics bounds. |
| 16 | [`EvolutionaryAdaptiveTherapy.lean`](formal_lean4/EvolutionaryAdaptiveTherapy.lean) | `1,473` / `17` (`6`) | MTD Darwinian competitive release rate acceleration, adaptive therapy strict TTP extension, fitness-cost drug-holiday suppression, duty-cycle dose savings, two-clone simplex invariance, `690p` budget. |
| 17 | [`OrganoidMorphogenesisAndSpatialPatterns.lean`](formal_lean4/OrganoidMorphogenesisAndSpatialPatterns.lean) | `1,967` / `34` (`6`) | Coupled 3D Patankar $\mathrm{O}_2$/Wnt box invariance, 26-cone budding asymmetry vs uniform cyst, monotone Wnt-niche Lgr5+ tip enrichment, Wnt-decoupled hypoxic lumen cavitation, Exp-Euler invariant ball, `772p` budget. |
| 18 | [`AllTheorems.lean`](formal_lean4/AllTheorems.lean) | `2,972` / `9` (`20`) | Master certification unifying all 17 modules across 8 certification suites (`master_tan_tissue_certification`, `20` `#print axioms` audits). |

Verify locally without installing Lean via `python formal_lean4/ci_verify_lean.py --static-only` (`18/18 modules STATIC CLEAN`), and inspect [`formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json`](formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json) and [`.github/workflows/lean4-verify.yml`](.github/workflows/lean4-verify.yml) for full cloud-kernel reproducibility.

---

## Core Benchmarks, 6-Model SOTA Leaderboard & 1,000,000-Cell Scaling

### Step 1 & Step 2 Core Inverse, Scale-Up, Healing & Reward-Hacking (`results/VERIFICATION_REPORT.md`)

| Model | Params | Train nRMSE (mean ± std) | Held-Out OOD nRMSE (mean ± std) | OOD Double-Pulse Drug | 30-Step Adv. Viol. Rate |
|---|---:|---:|---:|---:|---:|
| `M0` (`M0MarkovMLP`) | `588` | `0.3418 ± 0.0462` | `0.3436 ± 0.0492` | `0.4677` | `0.00` |
| `M1` (`M1OverparamMLP`) | `68,360` | `1.1816 ± 0.3601` | `1.4452 ± 0.3310` | `0.7925` | `1.00` ($\max c / c_{\text{ext}} = 6.599$) |
| `M2` (`M2NoMetricTAN`) | `578` | `0.4524 ± 0.0709` | `0.4581 ± 0.1388` | `0.4982` | `0.00` |
| **`M3` (`M3TANCell`)** | **`578`** | **`0.3458 ± 0.0507`** | **`0.3271 ± 0.0534`** | **`0.4424`** | **`0.00`** ($\max c / c_{\text{ext}} = 1.000$) |

- **Zero-Shot 5× Scale-Up ($N = 3{,}000 \to 15{,}038$):** Viable rim ratio = `1.796`; ordered 3-layer mean radii `(prol, quiesc, necr) = (2.283, 2.078, 1.152)`.
- **Surgical 1/3 Wedge-Cut Regeneration:** Excised `835` cells; angular gap fill = `1.000`; wound-edge proliferation burst = `1.27x`.

### 6-Model Standardized SOTA Leaderboard (`benchmarks_sota/LEADERBOARD.md`)
Benchmarks `M3TANCell` (`578p`) head-to-head against 5 baselines (including `M0MarkovMLP`, `M1OverparamMLP`, `ParticleNCA`, `NeuralODE`, and `GraphGNN`) across standardized growth, OOD drug, wound healing, and adversarial reward-hacking tasks: **`M3TANCell` ranks #1 Pareto-optimal** (`0.2111` OOD nRMSE, `1.00` shell hit, `0.0%` conservation violations) while unconstrained `ParticleNCA` fails with `100%` conservation violations ($\mathcal{R}_{\text{cons}} \ge 39.36$).

### Live 1,000,000-Cell CPU Structure-of-Arrays Engine & Analytical GPU Roofline (`research_million_cell_scale/`)

> **Hardware Reporting Honesty:** CPU timings below are **physical silicon measurements** on an Intel Core i7-1255U (10C/12T). All GPU step times and 14-day projections are **analytical FLOP/DRAM/VRAM roofline models** (`src/tan_tissue/accounting.py`, `research_million_cell_scale/`), not physical GPU runs.

- **Live $N = 1{,}000{,}000$ CPU SoA Rollout (`research_million_cell_scale/results_million_scale.json`):** **`4.46M` cell-steps/s** (micro kernel) and **`1.32M` cell-steps/s** (fully coupled 2D tissue + Patankar-IMEX PDE + $O(N)$ counting-sort spatial hash) in **`140.16 MiB` RAM** (`< 250 MB` RSS), **`2.98e-07`** PyTorch parity, `R_cons = 0.0`, alongside CUDA/Triton fused SMEM kernels (`1.7639%` SMEM).
- **Classic Step 4 Measured CPU Sweep:** 1-thread scaling exponent $\alpha = 1.0051$; 12-thread `N=100,000` throughput `911,797 cell-steps/s` (`109.67 ms/step`).
- **Analytical $N=10^6$ / $10^8$ GPU Roofline Projections:** 3D $10^6$ cells: `3.15 ms/step` (RTX 4090), `1.59 ms/step` (A100-80GB); 14-day (1,344-step) $10^6$ cells: `1.15 s` (RTX 4090), `0.35 s` (H100), `0.15 s` (B200); $10^8$ cells on 8× H100: `4.72 s` (`24.9x` Morton-RLE compression).

---

## Dual Real Wet-Lab Benchmarks (Tier 1)

### 1. Melanoma Spheroids — Browning et al. (*eLife* 2021, `data/browning_elife2021/`)
Anchored on public melanoma microscopy data ([`data/browning_elife2021/manifest.json`](data/browning_elife2021/manifest.json), DOI `10.7554/eLife.73020`, SHA-256 verified):

| Split | $R$ RMSE ($\mu$m) | $R$ Pearson $r$ | $\phi$ MAE | $\phi$ Pearson $r$ | $\eta$ MAE | $\eta$ Pearson $r$ |
|---|---:|---:|---:|---:|---:|---:|
| WM983b Train `{2500, 5000}` | `19.25` | `0.979` | `0.155` | `0.561` | `0.066` | `0.956` |
| WM983b Zero-Shot Confocal `10000` | `25.84` | `0.862` | `0.298` | `0.145` | `0.218` | `0.889` |
| WM983b Zero-Shot All (`10000` Conf+Inc, `1250` Inc) | `16.83` | `0.982` | `0.298` | `0.145` | `0.218` | `0.889` |
| WM793b Zero-Shot (`{2500, 5000, 10000}`, `c_ext=1.0`) | `37.41` | `0.885` | `0.223` | `0.401` | `0.137` | `0.753` |
| WM793b 1-Scalar Calibrated (`c_ext=0.70`) | `31.70` | `0.884` | `0.260` | `0.215` | `0.139` | `0.704` |

### 2. PC-3 Scratch Assay — Jin et al. (2016) / Browning et al. (2020) (`wetlab_extra/`)
Evaluated on `9` wells / `27` SHA-256-verified real single-cell CSVs (`allow_offline_fixture=False`, open-dish `rho_seal=800.0`), trained on `{8000, 10000}` wells and tested blind zero-shot on `12,000` cells/well:

| Model | Params | Blind `12k` $\rho$ RMSE (cells/mm²) | Blind `12k` Front Err ($\mu$m/h) | Blind `12k` $N$ MAPE | `R_cons_max` | Viol. Rate |
|---|---:|---:|---:|---:|---:|---:|
| **`M3` (`M3TANCell`)** | **`578`** | **`220.00`** | **`2.884`** | **`0.0802`** | **`0.00e+00`** | **`0.0000`** |
| `M0` (`M0MarkovMLP`) | `588` | `244.07` | `3.006` | `0.1061` | `0.00e+00` | `0.0000` |
| `M1` (`68k Overparam`) | `68,360` | `398.03` | `3.453` | `0.1387` | `1.06e+00` | `1.0000` |

---

## Multi-Organ, Clinical Twin, Organoid & Evolutionary Frontier Suites (Tier 2 *In Silico*)

All suites below are explicitly disclosed **Tier 2 mechanistic *in silico* studies** (`R_cons = 0.0`, `< 3.3 KB` FP32 footprints, $O(1)$ in $W$, zero real clinical records):

| Suite / Module | Model & Footprint | Key Verified Outcomes |
|---|---|---|
| **Heterogeneous Immune-TME** ([`immune_tme_demo/`](immune_tme_demo/IMMUNE_TME_REPORT.md)) | `FiLMTANCell` `802p` (`3.21 KB`, 0% warp div.) | Hot survival `0.341` vs Cold `1.776` ($p=2.41\times 10^{-12}$) vs Stromal Intervention `0.051` ($p=5.78\times 10^{-17}$, `1.000` core infiltration). |
| **Phase 1b Warburg & PK** ([`research_phase1b_metabolism/`](research_phase1b_metabolism/PHASE1B_METABOLISM_REPORT.md)) | `MetabolicPKTANCell` `699p` (`2.80 KB`) | `21/21` gates; core acidosis $\mathrm{pH}=6.52$ vs rim `6.73`; weak-base ion-trapping `56.2%` vs neutral `9.4%`; buffer reversal `+0.60 pH` cuts survival to `24.7%`. |
| **Phase 2 3D ECM & Vascular** ([`research_phase2_ecm_vascular/`](research_phase2_ecm_vascular/PHASE2_ECM_VASCULAR_REPORT.md)) | `ECMVascularTANCell` `692p` (`2.77 KB`) | 3D nematic $Q_{ij}$ aspect ratio `3.52` vs naive vector `1.19`; implicit upwind `[0,1]` box invariance at $\text{CFL}_{\text{adv}}=81{,}000$ (`bicgstab_ilu` `7.91e-13`); perfused viable frac `0.533 -> 0.674`. |
| **Phase 3a Hepatic PBPK** ([`research_phase3a_liver_pk/`](research_phase3a_liver_pk/)) | `HepatocyteTANCell` `632p + 12p` (`2.47 KiB`) | `3/3` gates (`26/26` pytest); Zone-2 band-pass selectivity `0.1744` vs dot `0.0912` ($p=7.52\times 10^{-4}$); metronomic fractionation lifts multi-organ Therapeutic Index **`+80.28%`** ($p=7.53\times 10^{-7}$); PBPK mass err `7.11e-15`. |
| **Phase 3b Cardiac 4V BOCF** ([`research_phase3_cardiac_bocf/`](research_phase3_cardiac_bocf/CARDIAC_BOCF_REPORT.md)) | `CardiacTANCell` `709p` (`2.77 KiB`) | $\text{APD}_{90}=255.45\text{ ms}$, anisotropic CV ratio `2.142`; hERG blockade extends $\text{APD}_{90}$ `+214.32 ms` with `100%` EAD & spiral reentry (`AUROC=1.000`); 16-brick exact parity (`0.0` err) & `2,000x` analytical L2 DRAM cut. |
| **FM Distillation & Active Learning** ([`research_fm_distillation/`](research_fm_distillation/)) | `578p + 56` FiLM floats (`2.54 KB`) | `8/8` gates (`31/31` pytest); offline $t=0$ FM distillation adds **`+0.561%`** rollout overhead (`< 1%`), `R_cons=0.0` vs static FM `7.04e4`; Tri-Modal AL cuts OOD nRMSE `0.7921 -> 0.6955` ($p=0.00326$). |
| **Synthetic Virtual Clinical Trial** ([`research_virtual_clinical_trial/`](research_virtual_clinical_trial/)) | Multi-organ Digital Twin (`n=100` synthetic) | Explicitly synthetic cohort (`is_synthetic=true, pii_present=false`): counterfactual stratification raises ORR **`22% -> 90%`** while eliminating Grade 3+ cardiotoxicity **`37% -> 0%`**. |
| **3D Organoid Morphogenesis** ([`research_organoid_morphogenesis/`](research_organoid_morphogenesis/)) | `OrganoidTANCell` `772p` (`3.02 KiB`) | `28/28` pytest (`1.64e-7` parity); **`26.11x`** 3D crypt-budding ratio vs uniform cyst ($p=3.35\times 10^{-6}$), `81.34%` Lgr5+ tip enrichment, Wnt-withdrawal collapse (`0.10%` Lgr5+), decoupled lumen cavitation. |
| **Clonal Evolution & Adaptive Therapy** ([`research_evolutionary_resistance/`](research_evolutionary_resistance/EVOLUTION_RESISTANCE_REPORT.md)) | `ClonalEvolutionTANCell` `690p` (`2.70 KiB`) | `25/25` gates (`30/30` pytest, `3.07e-7` parity); reproduces MTD Darwinian competitive release vs adaptive therapy **`3.93x`** TTP extension (`80.00` vs `20.38`, $p=2.87\times 10^{-9}$) and **`-82.5%`** dose savings across a $4\times 4$ phase diagram. |
| **Extended Core (E1–E3)** ([`experiments_extended/`](experiments_extended/EXTENDED_REPORT.md)) | `M3TANCell` `578p` | 3D 27-bin spheroid ($N: 3{,}200 \to 20{,}146$, $\alpha=0.9666$), $\mathcal{P}_{\min}$ `-51.58%` OOD nRMSE, and trust-gated closed-loop CEM (`J_true = +84.95`). |

---

## Manuscript, Testing, Governance & Repository Map

- **Publication Manuscript v2.1:** [`paper/main.pdf`](paper/main.pdf) (compiled from [`paper/main.tex`](paper/main.tex), `30/30` full QA pass, `0 WARN, 0 FAIL`, including Table `tab:data_provenance` 3-Tier synthetic disclosure); verify without LaTeX via `python paper/qa_paper.py --skip-compile`.
- **Governance & Reproducibility:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CITATION.cff`](CITATION.cff) · [`CHANGELOG.md`](CHANGELOG.md) · [`LICENSE`](LICENSE)
- **Dual Automated CI Workflows:**
  - [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Core suite (py3.11/3.12), CLI/Web/Docs/Deploy E2E, all 15+ research & frontier pytest suites, 18/18 Lean 4 static audit, finite-JSON & zero-leak audit, and Paper QA.
  - [`.github/workflows/lean4-verify.yml`](.github/workflows/lean4-verify.yml) — Full Lean 4.36.0 + Mathlib4 cloud-kernel compilation and axiom audit across all 18 `.lean` modules.

```text
tan-tissue-micro/
├── src/tan_tissue/                    # Core package (v1.0.0): M3TANCell (578p), Patankar PDE, Soft/Hard/GPU sims, Trust, CLI
├── studio_sdk/                        # Declarative JSON/YAML SDK, 6 backends, 9 presets, sweeps, ParaView VTK & HTML
├── spatial_omics_bridge/              # Visium/MERFISH biophysical mapper, counterfactual predictor & `tan-spatial` CLI
├── web_lab/                           # Zero-install 5-mode offline HTML5 lab (2D, iTME, 3D, Warburg PK, Cardiac BOCF)
├── demo_web/                          # Reference PyTorch-parity 2D browser simulator (6.38e-08 max abs err)
├── deploy/                            # One-command launcher (`launch_tan_lab.py`), quickstart.sh/.ps1, Conda, Docker
├── docs/                              # Zero-CDN interactive Docs Portal v2.1 (`docs/index.html`) & wheel/packaging auditor
├── formal_lean4/                      # 18/18 Cloud-Kernel-Verified Lean 4.36.0 suite (20,756 lines, 390 decls, 0 sorry)
├── paper/                             # Publication LaTeX manuscript v2.1 (`main.pdf`, 7 vector figs, `qa_paper.py`)
├── benchmarks_sota/                   # Standardized 6-model SOTA leaderboard (`M3TANCell` #1 Pareto-optimal)
├── research_million_cell_scale/       # Live 1,000,000-cell CPU SoA engine (4.46M/1.32M cells/s) & CUDA/Triton kernels
├── research_virtual_clinical_trial/   # Synthetic 100-patient digital-twin counterfactual oncology/cardiotoxicity trial
├── research_fm_distillation/          # Offline t=0 FM teacher distillation (+0.561% overhead) & Tri-Modal Active Learning
├── research_organoid_morphogenesis/   # 772p 3D crypt-budding organoid morphogenesis & Wnt/O2 lumen cavitation
├── research_evolutionary_resistance/  # 690p Clonal evolution, MTD competitive release & adaptive therapy (3.93x TTP)
├── research_phase3a_liver_pk/         # 632p+12p Phase 3a hepatic lobule zonation & 3-compartment systemic PBPK
├── research_phase3_cardiac_bocf/      # 709p Phase 3b 4V BOCF cardiac electrophysiology, hERG EAD & 16-brick L2 solver
├── research_phase2_ecm_vascular/      # 692p Phase 2 3D nematic ECM Q_ij & high-Peclet implicit upwind ADR (CFL=81,000)
├── research_phase1b_metabolism/       # 699p Phase 1b Warburg acidosis & Henderson-Hasselbalch weak-base ion trapping
├── immune_tme_demo/                   # 802p branchless FiLMTANCell 4-type immune-TME showcase
├── data/browning_elife2021/           # Tier 1 real wet-lab: Browning et al. (eLife 2021) melanoma spheroids (SHA-256)
├── wetlab_extra/                      # Tier 1 real wet-lab: Jin (2016) / Browning (2020) PC-3 scratch (27 CSVs)
├── experiments_extended/              # Extended E1 3D scaling (20k+), E2 P_min identifiability & E3 closed-loop CEM
├── results/ & theory_teamwork/        # Core Step 1-4 frozen benchmarks & 5-track mathematical theory synthesis
├── tests/ & assets/                   # Core 68-test pytest suite, hero_overview.png & spheroid_healing_demo.gif
└── pyproject.toml / REPRODUCIBILITY.md / CITATION.cff / CHANGELOG.md / LICENSE
```

---

## Citation

```bibtex
@software{li2026tantissue,
  author       = {Li, Zexu},
  title        = {TAN-Cell (tan-tissue-micro): Minimal 578-Parameter Physics-Locked Multicellular Tissue Micro-Simulator},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25707116},
  url          = {https://doi.org/10.5281/zenodo.25707116},
  license      = {MIT}
}

@article{browning2021quantitative,
  author  = {Browning, Alexander P. and Sharp, Jesse A. and Murphy, Ryan J. and Gunasingh, Gency and Lawson, Brodie and Burrage, Kevin and Haass, Nikolas K. and Simpson, Matthew J.},
  title   = {Quantitative analysis of tumour spheroid structure},
  journal = {eLife},
  volume  = {10},
  pages   = {e73020},
  year    = {2021},
  doi     = {10.7554/eLife.73020}
}
```
