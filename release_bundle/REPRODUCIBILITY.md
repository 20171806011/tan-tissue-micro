# Reproducibility Guide — TAN-Cell (`tan-tissue-micro`)

> **Version Distinction:** This archive packages **`tan-tissue` Python package & CLI `v0.2.0`** (`pyproject.toml`, `CHANGELOG.md`) as **Open-Source Release & Zenodo Archive `v1.0.0`** (`2026-12-26`), anchored on pinned Git baseline `9fbe2ef` followed by v0.2.0 guardrails/CLI/tests, Lean 4 formalizations, publication manuscript, interactive Web Simulator (`demo_web/`), and extended validation suites (`immune_tme_demo/`, `experiments_extended/`, `wetlab_extra/`).
>
> **Hardware Reporting Honesty:** All empirical runtime numbers in `results/` and `theory_teamwork/scripts_t4/` are **physical CPU silicon measurements** (Intel Core i7-1255U, 10C/12T). All GPU latencies and 14-day multi-scale timings (RTX 4090, A100-80GB, H100 SXM, B200, 8x H100) are **analytical FLOP/DRAM/VRAM roofline projections** computed by `src/tan_tissue/accounting.py` and Track 4 scaling models, **not** physical GPU executions.

---

## 1. Environment Setup (Linux / macOS / CI)

### System Prerequisites
- **Python:** `>= 3.11` (verified on Python `3.11` and `3.12`)
- **Node.js:** `>= 18` (`Node.js 20` used in CI; required for `demo_web/test_web_equivalence.py`)
- **Optional — TeX Live:** `pdflatex` + `bibtex` (only required to recompile `paper/main.pdf`; `paper/qa_paper.py --skip-compile` requires no LaTeX)
- **Optional — Lean 4 + Mathlib4:** `leanprover/lean4:v4.36.0` via `elan` / `lake` (only required for full kernel `.olean` compilation; static Lean 4 audit requires Python stdlib only)

### Fresh Editable Installation

Run from the repository root (`tan-tissue-micro/`):

```bash
python -m pip install --upgrade pip
pip install -e . --no-build-isolation
pip install pytest
```

> **Important Note on `--no-deps` vs Fresh Environments:**
> `README.md` shows `pip install -e . --no-build-isolation --no-deps` strictly as a fast shortcut for **pre-populated** environments where `torch`, `numpy`, `scipy`, `numba`, `pandas`, `matplotlib`, and `pillow` are already installed. On a fresh environment or clean CI runner, always run `pip install -e . --no-build-isolation` (without `--no-deps`) so all `pyproject.toml` dependencies are installed.

### Linux Numba Threading Guard

`src/tan_tissue/__init__.py` and `src/tan_tissue/cli.py` default `NUMBA_THREADING_LAYER` to `"tbb"`, and Intel `tbb` is not bundled in `pyproject.toml`. On Linux systems without `tbb` installed, either set the environment variable before running Python/CLI commands or install `tbb`:

```bash
# Option A (recommended portable CI/Linux setting):
export NUMBA_THREADING_LAYER=workqueue

# Option B (enable multi-threaded TBB parallel Numba rollouts):
pip install tbb
```

---

## 2. Quick Verification & Smoke Commands

Run the full core verification suite from the repository root in a single sequence:

```bash
export NUMBA_THREADING_LAYER=workqueue

# 1. Inspect 578-param architecture, solver stack & 6-module Lean 4 index
tan-tissue info

# 2. Live formal invariant gate (5/5 [PASS]: Params/FLOPs/SMEM, Patankar box, Exp-Euler dt=10, Z=6 hex, Trust)
tan-tissue verify

# 3. Generate 2D spheroid growth -> 1/3 wedge-cut healing -> pulsed drug assets
tan-tissue demo --out assets/

# 4. Run O(N) CPU scaling benchmark & print N=10^6 analytical GPU roofline projections
tan-tissue bench --scales 1000 10000 100000

# 5. Execute all 66 core unit, equivalence, formal-conformance, diagnostics & CLI tests
python -m pytest tests/ -v
```

The 66 core tests span 8 test modules under `tests/`:
- `tests/test_accounting_and_gpu_ref.py`
- `tests/test_challenger_probes.py`
- `tests/test_cli_and_diagnostics.py`
- `tests/test_experiments_smoke.py`
- `tests/test_formal_conformance.py`
- `tests/test_pde_and_mechanics.py`
- `tests/test_soft_vs_hard_equivalence.py`
- `tests/test_tan_models.py`

---

## 3. Full 4-Stage Pipeline & Theory Track Reproduction

### Core 4-Stage Benchmark Pipeline (`scripts/run_all.py`)

```bash
export NUMBA_THREADING_LAYER=workqueue

# Full verification pipeline (~1326.4s on i7-1255U CPU: Step 1=1187.6s, Step 2=37.5s, Step 3=90.5s, Step 4=10.9s)
python scripts/run_all.py --output-dir results

# Fast reduced-iteration smoke run
python scripts/run_all.py --output-dir results_smoke --quick
```

### Independent Theory Track Verification Suites (`theory_teamwork/`)

```bash
export NUMBA_THREADING_LAYER=workqueue

# Track 1: Mori-Zwanzig reduction, 1D band-pass addressing & RG parameter budget (~32.0s)
python theory_teamwork/scripts_t1/run_all_t1.py

# Track 2: P_min identifiability rank progression & collision separation (~4.9s)
python theory_teamwork/scripts_t2/verify_identifiability.py \
  --out-json theory_teamwork/scripts_t2/verification_summary.json --check

# Track 3: Patankar CFL, Lyapunov regimes, W1 scaling & anti-reward-hacking (~66.2s)
python theory_teamwork/scripts_t3/run_all_t3.py \
  --out-json theory_teamwork/scripts_t3/t3_verification_results.json

# Track 4: Measured CPU silicon sweep (2D & 3D, N=1k..100k) & kernel dispatch (~45s)
python theory_teamwork/scripts_t4/bench_t4_cpu.py
python theory_teamwork/scripts_t4/verify_t4_deliverables.py

# Track 5: Biological red-team delta-P arithmetic & Phase 0-4 composed budgets (<5s)
python theory_teamwork/scripts_t5/verify_track05_budgets.py
```

---

## 4. Exact Mapping: Every Paper Table (`tab:*`) -> Source Script, Output JSON & Runtime

All 14 tables in `paper/sections/*.tex` and `paper/sections/appendix.tex` map deterministically to source scripts and serialized artifacts:

| Paper Table Label | Section / Topic | Source Script / Command | Output JSON / Artifact | Expected CPU Runtime |
|---|---|---|---|---|
| `tab:params_m3` | `02_formulation.tex`: Layer-by-layer `M3TANCell` (`578` params, `2,312 B`, $O(1)$ in $W$) | `tan-tissue info` (`src/tan_tissue/models.py`) | stdout + `results/step4_scaling.json` | `< 2s` |
| `tab:lean_trace` | `03_theory_lean4.tex`: 6 Core Lean 4 theorem traceability registry | Static audit + `lean` (`formal_lean4/*.lean`) | `formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json` | `< 1s` (static) / `~2-5 min` (`lake build`) |
| `tab:step1_ablation` | `04_experiments.tex`: Step 1 controlled inverse 4-way ablation (`M0`–`M3`, 3 seeds) | `python scripts/run_all.py --output-dir results` | `results/step1_ablation.json`, `results/step1_ablation.csv` | `1187.6s` |
| `tab:step2_summary` | `04_experiments.tex`: Step 2 scale-up, 1/3 wedge-cut, OOD drug & 30-step reward-hacking | `python scripts/run_all.py --output-dir results` | `results/step2_generalization.json` | `37.5s` |
| `tab:step3_browning` | `04_experiments.tex`: Step 3 Browning *eLife* 2021 pooled splits (WM983b & WM793b) | `python scripts/run_all.py --output-dir results` | `results/step3_wetlab.json`, `results/step3_wetlab.csv` | `90.5s` |
| `tab:step4_scaling` | `04_experiments.tex`: Step 4 + Track 4 CPU silicon scaling vs analytical GPU roofline | `python scripts/run_all.py --output-dir results` & `python theory_teamwork/scripts_t4/bench_t4_cpu.py` | `results/step4_scaling.json`, `theory_teamwork/scripts_t4/bench_t4_cpu_results.json` | `10.9s` (Step 4) + `~45s` (`bench_t4_cpu.py`) |
| `tab:redteam_modes` | `05_redteam_limitations.tex`: Codebase gaps (`G1`–`G2`) & 9 biological failure modes (`M1`–`M9`) | `python theory_teamwork/scripts_t5/verify_track05_budgets.py` | `theory_teamwork/scripts_t5/budget_verification_summary.json` | `< 5s` |
| `tab:sota_compare` | `05_redteam_limitations.tex`: 2025–2026 SOTA comparison vs `TAN-Cell` | Literature synthesis + `tan-tissue info` + `verify_track05_budgets.py` | `theory_teamwork/scripts_t5/budget_verification_summary.json` | `< 5s` |
| `tab:roadmap_phases` | `05_redteam_limitations.tex`: 2026–2029 Phase 0–4 budgets ($N=10^6$ analytical GPU roofline) | `python theory_teamwork/scripts_t5/verify_track05_budgets.py` | `theory_teamwork/scripts_t5/budget_verification_summary.json` | `< 5s` |
| `tab:simconfig_app` | `appendix.tex`: Exact `SimConfig` constants (`lambda_clr=0.02` vs `0.04` in T2-A) | `python -c "from tan_tissue.config import SimConfig; print(SimConfig())"` | `src/tan_tissue/config.py`, `theory_teamwork/scripts_t2/models_rd.py` | `< 1s` |
| `tab:p_bridge` | `appendix.tex`: `M3TANCell` (`P=578`) vs Track 1 RG blueprint (`P=560`) | `python theory_teamwork/scripts_t1/run_all_t1.py` | `theory_teamwork/scripts_t1/t1_results_summary.json` | `32.0s` |
| `tab:t4_psweep` | `appendix.tex`: Track 4 parametric roofline sweep ($P\in\{300,1000,4000\}\times d_z\in\{4,8,16\}$) | `python theory_teamwork/scripts_t4/bench_t4_cpu.py` | `theory_teamwork/scripts_t4/bench_t4_cpu_results.json` | `~45s` |
| `tab:datasets_all` | `appendix.tex`: 9 verified open wet-lab multicellular benchmarks (`D1`–`D9`) | Manifest & provenance audit (`theory_teamwork/track05_biology_redteam_and_roadmap.md`) | `data/browning_elife2021/manifest.json`, `wetlab_extra/data_real/manifest.json` | `< 1s` |
| `tab:browning_conds` | `appendix.tex`: Browning SHA-256 manifest & per-condition Step 3 metrics | `python scripts/run_all.py --output-dir results` (Step 3) | `results/step3_wetlab.json`, `data/browning_elife2021/manifest.json` | `90.5s` |

---

## 5. Exact Mapping: Every Figure & Paper Build Verification

### Figures Reproduction Map

```bash
export NUMBA_THREADING_LAYER=workqueue

# Generate all 6 publication vector PDF + 300 DPI PNG figures (paper/figures/fig01..fig06)
python paper/generate_paper_figures.py

# Regenerate Step 1-4 PNG diagnostic figures (results/fig_step1..4)
python scripts/run_all.py --output-dir results

# Regenerate README hero overview & wedge-healing animation (assets/)
tan-tissue demo --out assets/

# Regenerate heterogeneous iTME 2x3 publication figure (immune_tme_demo/)
python immune_tme_demo/run_tme_showcase.py
```

| Figure File(s) | Generator Command | Consumed Data Sources |
|---|---|---|
| `paper/figures/fig01_architecture_and_mz.{pdf,png}` | `python paper/generate_paper_figures.py` | `src/tan_tissue/models.py`, `t1_results_summary.json`, `verification_summary.json` |
| `paper/figures/fig02_step1_ablation.{pdf,png}` | `python paper/generate_paper_figures.py` | `results/step1_ablation.json` |
| `paper/figures/fig03_step2_generalization.{pdf,png}` | `python paper/generate_paper_figures.py` | `results/step2_generalization.json` |
| `paper/figures/fig04_step3_browning.{pdf,png}` | `python paper/generate_paper_figures.py` | `results/step3_wetlab.json`, `results/step3_wetlab.csv` |
| `paper/figures/fig05_theory_stability_w1.{pdf,png}` | `python paper/generate_paper_figures.py` | `verification_summary.json`, `t3_verification_results.json` |
| `paper/figures/fig06_scaling_roofline_roadmap.{pdf,png}` | `python paper/generate_paper_figures.py` | `results/step4_scaling.json`, `bench_t4_cpu_results.json`, `track04_million_agent_hardware_scaling.md`, `budget_verification_summary.json` |
| `results/fig_step1_ablation.png` | `python scripts/run_all.py --output-dir results` | Step 1 training & OOD evaluation |
| `results/fig_step2_healing_and_hack.png` | `python scripts/run_all.py --output-dir results` | Step 2 scale-up, wedge-cut, OOD drug, reward-hacking |
| `results/fig_step3_browning.png` | `python scripts/run_all.py --output-dir results` | Step 3 Browning *eLife* 2021 anchoring |
| `results/fig_step4_scaling.png` | `python scripts/run_all.py --output-dir results` | Step 4 CPU scaling & $N=10^6$ accounting |
| `assets/hero_overview.png` | `tan-tissue demo --out assets/` | Frozen `step1_M3_best.pt` 4-panel regeneration showcase |
| `assets/spheroid_healing_demo.gif` | `tan-tissue demo --out assets/` | 2D spheroid growth + 1/3 wedge-cut healing + pulsed drug rollout |
| `immune_tme_demo/fig_immune_tme_regimes.png` | `python immune_tme_demo/run_tme_showcase.py` | `immune_tme_demo/results_tme.json` (`FiLMTANCell` 3 regimes x 6 seeds) |

### Paper Static QA & LaTeX Compilation

```bash
export NUMBA_THREADING_LAYER=workqueue

# CI-safe static QA (braces, cross-refs, 32 BibTeX keys, 40 ground-truth metrics, 26 table-row checks)
python paper/qa_paper.py --skip-compile

# Full static + compiled PDF/log audit (requires existing paper/main.log and paper/main.pdf)
python paper/qa_paper.py --skip-compile --audit-log

# Recompile PDF from scratch with TeX Live
(cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
```

> **CI Portability Note:** In `paper/qa_paper.py`, `LEAN4_EXTERNAL_DIR` points to an external local Lean build directory. On Linux CI runners where that external path does not exist, `inspect_lean4_disk_status` falls back cleanly with non-fatal warnings while `check_lean4_honesty` and all static checks pass with exit code `0`.

---

## 6. Formal Lean 4 Proofs (`formal_lean4/`)

All **8** tracked core & extended formalization modules (`376,192 B` combined) under `formal_lean4/` are strictly **UTF-8 without BOM** and contain **0 `sorry`**, **0 `admit`**, **0 `native_decide`**, and **0 custom `axiom`** declarations (standard Lean/Mathlib axioms `[propext, Classical.choice, Quot.sound]` only).

*(Note: `formal_lean4/` also includes `NumericalRefinement.lean` (`38,623 B`) and master entry point `AllTheorems.lean` (`53,775 B`) alongside `FORMAL_VERIFICATION_CERTIFICATE.json` documenting full 10-file `.olean` kernel verification on `leanprover/lean4:v4.36.0` / Mathlib4 `v4.36.0`.)*

| Tier | Lean 4 File | Namespace | Bytes | SHA-256 |
|---|---|---|---:|---|
| Core 1 | `formal_lean4/MoriZwanzig.lean` | `TANTissue.MoriZwanzig` | `22,065` | `17c0b507a5968e6b845b3807c6886d6140dd2edea1975025c9894122df6ccac0` |
| Core 2 | `formal_lean4/Expressivity.lean` | `TANTissue.Expressivity` | `35,180` | `887dbf9e09316c95bb6ed9a9e903baa439476d35479955442fd9b21a42333416` |
| Core 3 | `formal_lean4/Identifiability.lean` | `TANTissue.Identifiability` | `41,327` | `cea2ee7dcd7ae8486815267d1c7a7a7167c461d44f25c55e850f46cb29589fc7` |
| Core 4 | `formal_lean4/PDESolver.lean` | `TANTissue.PDESolver` | `63,253` | `673d48d902f73ba7143c04ec83fa767d405a4b9e09b3231731efac9d1bfb4bc5` |
| Core 5 | `formal_lean4/DynamicsStability.lean` | `TANTissue.DynamicsStability` | `50,284` | `bcebdef95925c5f5179de15cbbeef8cb1a40b5dc9da711ca83ded60cde852b8b` |
| Core 6 | `formal_lean4/AntiRewardHacking.lean` | `TANTissue.AntiRewardHacking` | `48,409` | `f66a302b346145f82f76f933e03fa4fb14a70f0ea3abdb545c5bb8bfe447d65c` |
| Extended 7 | `formal_lean4/CoupledAndScaling.lean` | `TANTissue.CoupledAndScaling` | `78,395` | `cbb411535ccdfbee32378ca0c02427e8a776e5f0a9fe196e31db87568f44402e` |
| Extended 8 | `formal_lean4/BiologicalControlAnd3D.lean` | `TANTissue.BiologicalControlAnd3D` | `37,279` | `572102c1bca4dabd91bb2410c8d03d80d5ee46895578a29a14c020cc73f8e357` |

### Static Audit & Kernel Compilation Commands (Linux)

```bash
# 1. Verify SHA-256 digests for all 8 core/extended Lean 4 modules
sha256sum \
  formal_lean4/MoriZwanzig.lean \
  formal_lean4/Expressivity.lean \
  formal_lean4/Identifiability.lean \
  formal_lean4/PDESolver.lean \
  formal_lean4/DynamicsStability.lean \
  formal_lean4/AntiRewardHacking.lean \
  formal_lean4/CoupledAndScaling.lean \
  formal_lean4/BiologicalControlAnd3D.lean

# 2. Run the release bundle static Lean 4 integrity audit (UTF-8 no-BOM, comment-stripped zero sorry/admit/axiom)
python release_bundle/audit_release_integrity.py --check-only

# 3. Optional full Lean 4 + Mathlib4 kernel compilation inside a Lake workspace configured with Mathlib v4.36.0
# (Copy formal_lean4/*.lean into your MathLab/Projects/TANTissue directory, then run:)
lake exe cache get
lake build MathLab.Projects.TANTissue.AllTheorems
# Or check individual modules:
lake env lean formal_lean4/MoriZwanzig.lean
```

---

## 7. Wet-Lab Datasets & SHA-256 Checksum Verification

### Dataset 1: Browning et al. (*eLife* 2021) Melanoma Spheroids (`data/browning_elife2021/`)
- **Citation:** Browning et al., *Quantitative analysis of tumour spheroid structure*, *eLife* 10:e73020 (2021), DOI `10.7554/eLife.73020`.
- **High-Density Caveat:** In Step 3 2D surrogate runs (`N_slots=2000`), `983b_confocal_10000`, `983b_incucyte_10000`, and `793b_*_10000` exhibit `slot_overflow_total > 0`, documented transparently in `results/step3_wetlab.json` and `paper/sections/04_experiments.tex`.

```bash
sha256sum -c <<'EOF'
ed33ada34fa3bac2e3dd6d460f295c5e48f26ad6a710f918972dcbb48e4a6682  data/browning_elife2021/AllConfocalData.csv
1cca9bf24004337450a4856debb6ee57c33714f0adb8b30bc2133b991b119d56  data/browning_elife2021/ConfocalData.csv
f0665a7f45c0e895d87ca5812698369309693caecb1ba810d7059352c9dc91e1  data/browning_elife2021/IncucyteData.csv
611dfc6489520beb72bfdeb0c5adfda66f9e791e68c3f96bb0a70bc2c1e61492  data/browning_elife2021/manifest.json
EOF
```

### Dataset 2: Jin et al. (2016) / Browning et al. (2020) PC-3 Scratch Assay (`wetlab_extra/data_real/`)
- **Citations:** Jin et al., *J. Theor. Biol.* 390:136–145 (2016), DOI `10.1016/j.jtbi.2015.10.040`; Browning et al., *J. R. Soc. Interface* 17:20200143 (2020), DOI `10.1098/rsif.2020.0143`.
- **Contents:** 27 CSV files across 9 wells (`8000_{E2,F2,G2}`, `10000_{A2,H1,H2}`, `12000_{D2,F3,H3}` at `12h`, `30h`, `48h`), pinned by `wetlab_extra/data_real/manifest.json` (`11,616 B`).

```bash
# Verify manifest digest + all 27 CSV SHA-256 digests against manifest.json
sha256sum -c <<'EOF'
c369de2331080b342bd3465baf917334268c99fc935e9ce77c141f14f2fd1257  wetlab_extra/data_real/manifest.json
EOF
python -c "from wetlab_extra.load_scratch_data import verify_manifest; verify_manifest(); print('PC-3 27-CSV manifest verified OK')"
```

---

## 8. Interactive Offline Browser Web Simulator (`demo_web/`)

`demo_web/index.html` is a zero-dependency HTML5/Canvas simulator backed by `demo_web/tan_engine.js` and frozen weights `demo_web/weights_m3_578.json` (zero external CDN requests, zero ES-module CORS issues):

```bash
# Option A: Open directly from disk in any modern browser via file://
xdg-open demo_web/index.html   # Linux (or `open demo_web/index.html` on macOS)

# Option B: Serve over a local static HTTP server
python -m http.server 8000 --directory demo_web
# Visit http://127.0.0.1:8000/

# Verify numerical equivalence (< 1e-5) against live PyTorch M3TANCell & HTML invariants (requires Node.js >= 18)
# Expect: 4/4 tests OK (~2.1s), overall_max_abs_err = 6.383e-08 < 1.0e-05
python demo_web/test_web_equivalence.py
```

---

## 9. Extended Research Suites

```bash
export NUMBA_THREADING_LAYER=workqueue

# 1. Heterogeneous 4-Cell-Type Immune-TME Prototype (802-param branchless FiLMTANCell, R_cons == 0)
python immune_tme_demo/run_tme_showcase.py
python -m pytest immune_tme_demo/test_immune_tme.py -v

# 2. Extended Verification Suite: E1 (3D O(N) spheroid), E2 (P_min identifiability), E3 (Closed-loop trust gate)
python experiments_extended/run_all_extended.py --quick   # or omit --quick for full N >= 20,000 rollout
python -m pytest experiments_extended/test_extended.py -v

# 3. Secondary Wet-Lab PC-3 Scratch Benchmark (blind 12,000 cells/well zero-shot generalization)
python wetlab_extra/run_wetlab_scratch.py --mode smoke    # or `--mode full` for 45-iter training
python -m pytest wetlab_extra/test_wetlab_extra.py -v
```

---

## 10. Release Governance Self-Audit & Core SHA-256 Verification

Run the pure-stdlib release integrity auditor from either the repository root or inside `release_bundle/`:

```bash
# Full audit (rebuilds RELEASE_CHECKLIST.md & RELEASE_AUDIT_MANIFEST.json; exits 0 iff all Hard Gates pass)
python release_bundle/audit_release_integrity.py

# Read-only CI drift check (verifies all recorded SHA-256 digests without modifying tracked files)
python release_bundle/audit_release_integrity.py --check-only
```

### Verified SHA-256 Digests of Core Deliverables

```bash
sha256sum -c <<'EOF'
78b4ee15328d3f4552ebfcda0b3faa85e5864b385a37dcfb61a2102d5a506379  pyproject.toml
404e512fd6c13dfe19e7fc0908b07996e78a95c3d77ca8a91ea887bfa81b1263  LICENSE
d97cd89784d272a7e8ed00b86601da6d77d46d839e1be8b83cb5f126e6e6b1e2  README.md
0b02681e3841744902e00a431db0814eb73395bd9e0966afdf9fbf68e3ad6d96  CHANGELOG.md
2f9def4b30bb10f630dbb664c81f990d12afdf230fcb0e82563819ff038b4ce4  results/VERIFICATION_REPORT.md
16420a72174ea55271176c6edbede30f6437c03687477a9dbf7fcd9b7f6cf7dd  results/step1_ablation.json
84fafce5930515e31cc671c6e74c6c2891002be13ff5e6c49c44b4283410923e  results/step1_ablation.csv
4fabc074b336b946686fbeec9f53162d4331c6b727640a446a4680d51fd47a50  results/step2_generalization.json
5248ff4c3f55c8bdb77ec3bdccdcafc6604e7bdaacf7eeaf89dccc5b13e3d7de  results/step3_wetlab.json
a9328eb9925a06ad2921e460c807b7e173e9e6a4dae0e113a88ccc6cbacab54a  results/step3_wetlab.csv
af1525df2e068ef30f8c182f3732bbecb8230171fb1d02dc160ec4c034c28d36  results/step4_scaling.json
d8ebebf197d3c17da90371b6ecd3e8946eb517dbab2ac80cf5503cd4ad650ab9  results/fig_step1_ablation.png
9ab776164cf3079b0a4ba649889f74d2b6c79a12e2a68a35d7729e8123ea3bb  results/fig_step2_healing_and_hack.png
7cdc6bb051f1648814efd0178e4f6a7e832bdebedee686ebb48c7c6b1095fdc3  results/fig_step3_browning.png
43fede28443db377f1a5ada0fa7ebaf25c472a11b2a13003b54d52d4d6e56328  results/fig_step4_scaling.png
827ccf9e8332513e94b329ca92184f44bb2b97dab25ac0ed8e7b8be01deb3493  results/checkpoints/step1_M0_best.pt
995f205ae221e5cdaa5b0e912833ccaf0f56dbee25efc5a2389c0e9d46a8ff6f  results/checkpoints/step1_M1_best.pt
938deadb7a7a54f54365e537bacf16353ef01ca8b22537dfaea86a3eeb1698b2  results/checkpoints/step1_M2_best.pt
afcd87c20f00c3cc66e3bfc5705a82982ae7a0bfe8d7a478f21ae75bf5538c47  results/checkpoints/step1_M3_best.pt
34db3eaa4c5a9daaa2a7b5da7afb4701d4978d9b1b988fe8d0ee531eb722d819  results/checkpoints/step3_M3_browning.pt
6734b68da8a78db5ef906832e4de5ad2f5e1f8ee5f7ff933ea9343e1ea2800d4  assets/hero_overview.png
03d5131c7310fc651540631946c256361cc874276afe9bd145fd66362b52e4ef  assets/spheroid_healing_demo.gif
da469c54e5532a6d647be95f0b20d06579d823fa355387ec40199ca83d559bf0  demo_web/index.html
a61b978661f5318cb10aecae8bd1f38bfada3b282a76cc9a51abb3b548dea399  demo_web/tan_engine.js
36e64ae20152bb9633d91bcde4460a534c3fd348035253b6793888b42f361d40  demo_web/weights_m3_578.json
048b93c91fd965609e5c2990400203b8c3cd109a5a56195fedcf677661239c4e  demo_web/ref_step_fixture.json
d25c59012c230c1b783adcb76bf07473901e95188268820bec2d23a2bd0b1ec4  demo_web/test_web_equivalence.py
0b6aa31ce79227be29b4dc5885ae5f2a0cb7356c92d97c7fba284cac2a3a02a2  immune_tme_demo/results_tme.json
eaadeb4d7c78290aa00d0f359e4dcdc4223ae242f5b955f6f6618b5be1e10846  immune_tme_demo/IMMUNE_TME_REPORT.md
ff3c5ae56981ac0330fa5b082bcc54d9bf646c121364a4ce2cbfaba8f678fb4c  immune_tme_demo/fig_immune_tme_regimes.png
ec3d5d9d21e54a3ddf31f6b173679e3002e38a453d224f8895c278c2aa33f782  paper/main.tex
f53b627ba052b7119f20704d124b28f50ddba2937e10e707d810903135048bc9  paper/main.pdf
b2327fe1468744b5a000b8f6d7be68e4e64efe609b6e4f664592cef99ac79094  paper/references.bib
0f9149ab4e4c0414bc49a7720d1444e90f872cce310f4bb7c476d6e9c9ecc935  paper/qa_paper.py
22c44cb3d6e850fb1cb4c8fab96e72aa820faddcda3873d4b25b20db386979f7  theory_teamwork/MASTER_THEORY_SYNTHESIS.md
EOF
```
