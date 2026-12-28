# Contributing to TAN-Cell (`tan-tissue-micro`)

Thank you for contributing to **`tan-tissue-micro`** (packaging the **`tan-tissue` `v0.2.0`** Python package/CLI inside Open-Source Release **`v1.0.0`**). Every pull request must preserve the mathematical, physical, and formal-verification invariants that make a 578-parameter cell model outperform unconstrained black boxes.

---

## 1. Development Environment Setup

```bash
# Clone and install editable package with all core dependencies (Linux / macOS / CI)
git clone https://github.com/20171806011/tan-tissue-micro.git
cd tan-tissue-micro
python -m pip install --upgrade pip
pip install -e . --no-build-isolation
pip install pytest

# On Linux without Intel TBB installed, select Numba's portable workqueue backend
export NUMBA_THREADING_LAYER=workqueue
```

Requirements:
- **Python:** `>= 3.11` (`3.11` and `3.12` tested in CI)
- **Node.js:** `>= 18` (`Node.js 20` used in CI for `demo_web/test_web_equivalence.py` and `web_lab/test_web_lab.py`)
- **Optional:** `playwright` (`python -m playwright install --with-deps chromium` for `web_lab/test_web_lab.py` Gate 4 `file://` E2E), `tbb` (multi-threaded TBB Numba execution), TeX Live (`pdflatex` + `bibtex`), and Lean 4 `v4.36.0` + Mathlib4 `v4.36.0`

---

## 2. Non-Negotiable Architectural Invariants & Physics-Lock Guardrails

Changes to `src/tan_tissue/`, `studio_sdk/`, `web_lab/`, `demo_web/`, `immune_tme_demo/`, `research_phase1b_metabolism/`, `research_phase2_ecm_vascular/`, `wetlab_extra/`, `experiments_extended/`, or `formal_lean4/` must never break the following core invariants:

1. **Minimal Parameter Budget & $O(1)$-in-$W$ Independence:**
   - `M3TANCell` (`src/tan_tissue/models.py`) must maintain exactly **`578` trainable parameters** (`4` surprise gate + `50` 2-head P1-A attention + `16` bias-free $W_s$ injection + `348` dissipative latent ODE + `160` readout), `2,312 B` FP32 (`< 1.8%` of 128 KB GPU SMEM), `1,688 FLOPs/cell`, and strict independence from history window length $W$ ($\partial P / \partial W = 0$).
   - Modular extensions (`FiLMTANCell` at `802` params, `MetabolicPKTANCell` at `699` params, `ECMVascularTANCell` at `692` params) must remain strictly within the renormalization-group micro-cell envelope ($P \le 2{,}000$) and SRAM/register budgets.
2. **Physics-Locked Phenotypic Readouts & Patankar-IMEX Conservation ($\mathcal{R}_{\text{cons}} \equiv 0$, $\Delta_{\text{phys-viol}} \equiv 0$):**
   - Phenotypic outputs must remain hard-locked via `sigmoid`/`tanh` bounds ($V_{\max} \in [0, 0.0040]$, $r_{\text{prol}} \in [0, 0.60]$, $r_{\text{death}} \in [0, 0.80]$, $|\chi| \le 0.15$).
   - Dissipative latent decay must keep $\lambda_k = 0.10 + \operatorname{softplus}(\lambda_{\text{raw},k}) \ge 0.10$.
   - Extracellular PDE solvers (`src/tan_tissue/pde.py`, `studio_sdk/backend_3d.py`, `research_phase1b_metabolism/`, `research_phase2_ecm_vascular/`) must preserve non-negativity and box invariance via Patankar-IMEX Red-Black Gauss-Seidel and/or implicit upwind ADR M-matrix solves for arbitrary $\Delta t_{\text{sub}} > 0$.
3. **Guardrail G1 — Mechanical Sub-Stepping (`M_mech >= 5`):**
   - Confluent $Z=6$ hexagonal packing restricts explicit Euler mechanical stability to $\Delta t_{\text{stab,hex}} = r_{\text{eq}}/(3\mu_{\text{mech}} k_{\text{rep}}) \approx 0.05833$.
   - Any new production, `studio_sdk`, 3D, or extended simulation config must set `M_mech >= 5` ($\Delta t_{\text{mech}} \le 0.05 < 0.05833$). Keep `SimConfig(M_mech=1)` as the low-level class default so frozen Group-6 checkpoints remain 100% backward compatible.
4. **Guardrail G2 — Exact Exponential Euler Latent ODE (`latent_integrator="exp_euler"`):**
   - New simulations, `studio_sdk` scenarios, and CLI workflows must enable `latent_integrator="exp_euler"` (and optional `lambda_max >= 0.10`) so $\|z_i^{n+1}\|_\infty \le \max(\|z_i^n\|_\infty, B_z)$ holds unconditionally for all $\Delta t > 0$, preventing $\Delta t \lambda_k \ge 2$ explicit-Euler divergence. Keep `latent_integrator="euler"` as the low-level constructor default for checkpoint parity.
5. **Guardrail G3 — $O(N)$ Spatial-Hash Mechanics & Zero Branch Divergence:**
   - Rollout engines (`HardDiscreteSimulator`, `studio_sdk/backend_3d.py`, `tme_sim.py`, `fast_soft_sim.py`, `multifield_pde_sim.py`, `research_phase2_ecm_vascular/`) must remain $O(N)$ via spatial-hash Cell-Lists (never reintroduce $O(N^2)$ all-pairs loops in rollout hot paths).
   - Heterogeneous cell-type conditioning (e.g., `FiLMTANCell` LUT indexing in `immune_tme_demo/` and `web_lab/`) must maintain **zero conditional branching (`if`/`else`) on `cell_type`** in PyTorch, Numba, and JavaScript engines (`zero_warp_divergence_branchless_film`).
6. **Guardrail G4 — Tri-Modal Trust Diagnostics (`TriModalTrustMonitor`):**
   - Closed-loop policy optimization or RL verifiers must gate jointly on $(\mathcal{R}_{\text{cons}},\, \mathcal{D}_{\text{OOD}},\, \sigma_{\text{ens}})$ — never on $\mathcal{R}_{\text{cons}}$ or $\sigma_{\text{ens}}$ alone.
7. **Cross-Backend Numerical Equivalence (`< 1e-5`):**
   - `torch_tile_tan_step`, Numba `hard_tan_step`, `demo_web/tan_engine.js`, and `web_lab/tan_lab_engine.js` must match PyTorch `M3TANCell.forward_step` / `FiLMTANCell.forward_step` within `< 1e-5` (`< 1e-6` in `web_lab/`).
8. **Truthfulness & Finite-JSON Standards:**
   - Explicitly distinguish measured CPU silicon benchmarks from analytical GPU roofline projections.
   - All serialized core/suite JSON files must be strictly finite (`json.dumps(..., allow_nan=False)`, zero `NaN` or `Infinity`).

---

## 3. Required Pull Request Verification Matrix

Run these checks locally before opening a pull request (matching `.github/workflows/ci.yml`):

```bash
export NUMBA_THREADING_LAYER=workqueue
export PYTHONDONTWRITEBYTECODE=1

# 1. Core Python test suite (68+ tests across 8 files)
python -m pytest tests/ -v

# 2. Live CLI architecture, formal invariant, Studio SDK & WebLab gates
tan-tissue info
tan-tissue verify
tan-tissue studio
tan-tissue weblab

# 3. Browser Web Simulator JS-vs-PyTorch equivalence (< 1e-5) & HTML integrity
python demo_web/test_web_equivalence.py

# 4. Extended & companion suites (all run in CI job `extended-suites`)
python -m pytest studio_sdk/test_studio_sdk.py -v
python -m studio_sdk doctor
python -m pytest web_lab/test_web_lab.py -v
python -m pytest immune_tme_demo/test_immune_tme.py -v
python -m pytest wetlab_extra/test_wetlab_extra.py -v
python -m pytest research_phase1b_metabolism/test_phase1b.py -v
python -m pytest research_phase2_ecm_vascular/test_phase2.py -v

# 5. Paper static & ground-truth QA (no LaTeX installation needed)
python paper/qa_paper.py --skip-compile
```

If your PR also modifies `experiments_extended/`, run:

```bash
python -m pytest experiments_extended/test_extended.py -v
```

> **Note on `release_bundle/`:** The `release_bundle/` directory is a frozen pre-integration archive (`release_bundle/audit_release_integrity.py --check-only` verifies historical pre-integration digests such as the `14,826`-byte `README.md` snapshot and `8`-module Lean 4 list). Do **not** run `release_bundle/audit_release_integrity.py` as a root PR gate on the integrated repository; rely on `.github/workflows/ci.yml` instead.

---

## 4. Lean 4 Formal Verification Policy (`formal_lean4/*.lean`)

All **12** `.lean` files (`558,968 B` total: `11` modules + `AllTheorems.lean`) in `formal_lean4/` (`Expressivity.lean`, `MoriZwanzig.lean`, `PDESolver.lean`, `DynamicsStability.lean`, `Identifiability.lean`, `AntiRewardHacking.lean`, `CoupledAndScaling.lean`, `BiologicalControlAnd3D.lean`, `NumericalRefinement.lean`, `MetabolismAndPK.lean`, `ECMVascular.lean` [`TANTissue.ECMVascular`, `62,207 B`, `7` theorems, SHA-256 `9f7a1a55d89870249dbafd4ab40b14490b8b8d8989b88cf172fa023c50ec611d`], `AllTheorems.lean`) must satisfy strict machine-checked hygiene:

1. **Zero Cheats:** Zero `sorry`, zero `admit`, zero `implemented_by`, zero `native_decide`, and zero custom `axiom` declarations outside comments. Only the three standard Lean/Mathlib axioms (`propext`, `Classical.choice`, `Quot.sound`) are permitted.
2. **Encoding:** Strict UTF-8 **without** Byte Order Mark (`\xef\xbb\xbf`).
3. **Verification:** Every PR touching `formal_lean4/*.lean` must pass the 12-module `lean4-static-audit` job in `.github/workflows/ci.yml`. When adding or modifying proofs, verify kernel compilation against `leanprover/lean4:v4.36.0` / Mathlib4 `v4.36.0` (`lake build`) and keep `formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json` synchronized.

---

## 5. Code Hygiene, Portability & Security

- **Zero Hardcoded Local Paths:** Never commit OS-specific drive-letter paths, personal home directories, or local usernames in source code, tests, CLI output, CI workflows, or documentation. Resolve paths relative to `Path(__file__).resolve()` or the repository root.
- **Zero Secrets:** Never commit API keys, tokens, or private keys.
- **Clean Git Workspace & `.gitignore`:** Keep bytecode (`__pycache__/`, `*.pyc`), `.pytest_cache/`, `*.egg-info/`, `wave2_pipeline/`, `theory_teamwork/logs/`, `theory_teamwork/prompts/`, and LaTeX auxiliary files (`paper/main.aux`, `.bbl`, `.blg`, `.log`, `.out`) untracked via `.gitignore`.
- **Frozen Baseline Protection:** Do not overwrite frozen Group-6 checkpoints (`results/checkpoints/*.pt`), Browning data (`data/browning_elife2021/`), PC-3 scratch data (`wetlab_extra/data_real/`), or core model files (`src/tan_tissue/models.py`, `trust_diagnostics.py`, `__init__.py`, `pyproject.toml`) without intentional versioned re-baselining, as `research_phase2_ecm_vascular/test_phase2.py` enforces baseline immutability.

---

## 6. Licensing

By contributing to `tan-tissue-micro`, you agree that your contributions will be licensed under the **MIT License** (`LICENSE`, `Copyright (c) 2026 Li Zexu`).
