# Contributing to TAN-Cell (`tan-tissue-micro`)

Thank you for contributing to **`tan-tissue-micro`** (packaging the **`tan-tissue` `v0.2.0`** Python package/CLI inside Open-Source Archive **`v1.0.0`**). Every pull request must preserve the mathematical, physical, and formal-verification invariants that make a 578-parameter cell model outperform unconstrained black boxes.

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
- **Python:** `>= 3.11`
- **Node.js:** `>= 18` (`Node.js 20` used in CI for `demo_web/test_web_equivalence.py`)
- **Optional:** `tbb` (for multi-threaded TBB Numba execution), TeX Live (`pdflatex` + `bibtex`), and Lean 4 `v4.36.0` + Mathlib4 `v4.36.0`

---

## 2. Non-Negotiable Architectural Invariants & Physics-Lock Guardrails

Changes to `src/tan_tissue/`, `demo_web/`, `immune_tme_demo/`, or `formal_lean4/` must never break the following core invariants:

1. **Minimal Parameter Budget & $O(1)$-in-$W$ Independence:**
   - `M3TANCell` (`src/tan_tissue/models.py`) must maintain exactly **`578` trainable parameters** (`4` surprise gate + `50` 2-head P1-A attention + `16` bias-free $W_s$ injection + `348` dissipative latent ODE + `160` readout), `2,312 B` FP32 (`< 1.8%` of 128 KB GPU SMEM), `1,688 FLOPs/cell`, and strict independence from history window length $W$ ($\partial P / \partial W = 0$).
   - Modular multi-species/3D extensions (such as `FiLMTANCell` at `802` params or Track 5 Phase 1–4 adapters) must remain within the renormalization-group micro-cell envelope ($P \le 2{,}000$) and register-file/SMEM budgets.
2. **Physics-Locked Phenotypic Readouts & Patankar-IMEX Conservation ($\mathcal{R}_{\text{cons}} \equiv 0$, $\Delta_{\text{phys-viol}} \equiv 0$):**
   - Phenotypic outputs must remain hard-locked via `sigmoid`/`tanh` bounds ($V_{\max} \in [0, 0.0040]$, $r_{\text{prol}} \in [0, 0.60]$, $r_{\text{death}} \in [0, 0.80]$, $|\chi| \le 0.15$).
   - Dissipative latent decay must keep $\lambda_k = 0.10 + \operatorname{softplus}(\lambda_{\text{raw},k}) \ge 0.10$.
   - Extracellular PDE solvers (`src/tan_tissue/pde.py`) must use positivity-preserving Patankar-IMEX Red-Black Gauss-Seidel updates guaranteeing $[0, c_{\max}]$ and $[0, p_{\max}]$ box invariance for arbitrary $\Delta t_{\text{sub}} > 0$.
3. **Guardrail G1 — Mechanical Sub-Stepping (`M_mech >= 5`):**
   - Confluent $Z=6$ hexagonal packing restricts explicit Euler mechanical stability to $\Delta t_{\text{stab,hex}} = r_{\text{eq}}/(3\mu_{\text{mech}} k_{\text{rep}}) \approx 0.05833$.
   - Any new production or 3D/extended simulation config must set `M_mech >= 5` ($\Delta t_{\text{mech}} \le 0.05 < 0.05833$). Keep `SimConfig(M_mech=1)` as the class default so frozen Group-6 checkpoints remain 100% backward compatible.
4. **Guardrail G2 — Exact Exponential Euler Latent ODE (`latent_integrator="exp_euler"`):**
   - New simulations and CLI workflows must enable `latent_integrator="exp_euler"` (and optional `lambda_max >= 0.10`) so $\|z_i^{n+1}\|_\infty \le \max(\|z_i^n\|_\infty, B_z)$ holds unconditionally for all $\Delta t > 0$, preventing $\Delta t \lambda_k \ge 2$ explicit-Euler divergence. Keep `latent_integrator="euler"` as the low-level constructor default for checkpoint parity.
5. **Guardrail G3 — $O(N)$ Spatial-Hash Mechanics & Zero Branch Divergence:**
   - Rollout engines (`HardDiscreteSimulator`, `tme_sim.py`, `fast_soft_sim.py`) must remain $O(N)$ via spatial-hash Cell-Lists (never reintroduce $O(N^2)$ all-pairs loops in rollout hot paths).
   - Heterogeneous cell-type conditioning (e.g., `FiLMTANCell` LUT indexing) must maintain **zero conditional branching (`if`/`else`) on `cell_type`** in both PyTorch and Numba kernels (`zero_warp_divergence_branchless_film`).
6. **Guardrail G4 — Tri-Modal Trust Diagnostics (`TriModalTrustMonitor`):**
   - Closed-loop policy optimization or RL verifiers must gate jointly on $(\mathcal{R}_{\text{cons}},\, \mathcal{D}_{\text{OOD}},\, \sigma_{\text{ens}})$ — never on $\mathcal{R}_{\text{cons}}$ or $\sigma_{\text{ens}}$ alone.
7. **Cross-Backend Numerical Equivalence (`< 1e-5`):**
   - `torch_tile_tan_step`, Numba `hard_tan_step`, and `demo_web/tan_engine.js` must match PyTorch `M3TANCell.forward_step` within `< 1e-5` max absolute error.
8. **Truthfulness & Finite-JSON Standards:**
   - Explicitly distinguish measured CPU silicon benchmarks from analytical GPU roofline projections.
   - All serialized core/release JSON files must be strictly finite (`json.dumps(..., allow_nan=False)`, zero `NaN` or `Infinity`).

---

## 3. Required Pull Request Verification Matrix

Run these checks locally before opening a pull request (matching `release_bundle/ci.yml`):

```bash
export NUMBA_THREADING_LAYER=workqueue

# 1. Core Python test suite (66+ tests across 8 files)
python -m pytest tests/ -v

# 2. Live CLI architecture & formal invariant gates
tan-tissue info
tan-tissue verify

# 3. Browser Web Simulator JS-vs-PyTorch equivalence (< 1e-5) & HTML integrity
python demo_web/test_web_equivalence.py

# 4. Paper static & ground-truth QA (no LaTeX installation needed)
python paper/qa_paper.py --skip-compile

# 5. Release governance & pre-push hygiene gate
python release_bundle/audit_release_integrity.py --check-only
```

If your PR modifies any of the extended suites, also run the corresponding suite tests:

```bash
python -m pytest immune_tme_demo/test_immune_tme.py -v
python -m pytest experiments_extended/test_extended.py -v
python -m pytest wetlab_extra/test_wetlab_extra.py -v
```

If your PR intentionally updates tracked core deliverables or documentation inside `release_bundle/`, regenerate the release manifest and checklist before committing:

```bash
python release_bundle/audit_release_integrity.py
```

---

## 4. Lean 4 Formal Verification Policy (`formal_lean4/*.lean`)

All files in `formal_lean4/` must satisfy strict machine-checked hygiene:
1. **Zero Cheats:** Zero `sorry`, zero `admit`, zero `implemented_by`, zero `native_decide`, and zero custom `axiom` declarations outside comments. Only the three standard Lean/Mathlib axioms (`propext`, `Classical.choice`, `Quot.sound`) are permitted.
2. **Encoding:** Strict UTF-8 **without** Byte Order Mark (`\xef\xbb\xbf`).
3. **Verification:** Every PR touching `formal_lean4/*.lean` must pass the static audit in `release_bundle/audit_release_integrity.py --check-only` (and CI job `lean4-static-audit`). When adding or modifying proofs, verify kernel compilation against `leanprover/lean4:v4.36.0` / Mathlib4 `v4.36.0` (`lake build`) and keep `formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json` synchronized.

---

## 5. Code Hygiene, Portability & Security

- **Zero Hardcoded Local Paths:** Never commit OS-specific drive-letter paths (e.g., Windows drive roots), personal home directories, or local usernames in source code, tests, scripts, or release docs. Resolve paths relative to `Path(__file__).resolve()` or repository root.
- **Zero Secrets:** Never commit API keys, tokens, or private keys; `release_bundle/audit_release_integrity.py` blocks PRs on any credential pattern match.
- **Frozen Baseline Protection:** Do not overwrite frozen Group-6 checkpoints (`results/checkpoints/*.pt`), Browning data (`data/browning_elife2021/`), or PC-3 scratch data (`wetlab_extra/data_real/`) unless intentionally issuing a versioned re-baseline with updated SHA-256 manifests and `CHANGELOG.md` notes.

---

## 6. Licensing

By contributing to `tan-tissue-micro`, you agree that your contributions will be licensed under the **MIT License** (`LICENSE`, `Copyright (c) 2026 Li Zexu`).
