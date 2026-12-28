# Reproducibility Guide — TAN-Cell (`tan-tissue-micro` v1.0.0)

> **Unified Release `v1.0.0` (2026-12-28):** This repository ships the turnkey **`tan-tissue` v1.0.0** Python package and CLIs (`tan-tissue`, `tan-studio`, `tan-spatial` in `pyproject.toml`, `CHANGELOG.md`, `CITATION.cff`), unifying the core 578-parameter engine, **18/18 Cloud-Kernel-Verified Lean 4.36.0 formal proofs** (`formal_lean4/`, GitHub Actions Run `52124725552`), Publication Manuscript v2.1 (`paper/`), declarative `studio_sdk/` (9 presets + `sweep`), `spatial_omics_bridge/`, **5-mode offline `web_lab/`** + `demo_web/`, one-command `deploy/`, offline `docs/` portal v2.1, dual Tier 1 wet-lab benchmarks (`data/browning_elife2021/`, `wetlab_extra/`), standardized 6-model `benchmarks_sota/`, live 1M-cell CPU SoA engine (`research_million_cell_scale/`), and all Tier 2 *in silico* multi-organ, clinical-twin, organoid, and evolutionary suites.
>
> **Three-Tier Data Provenance Honesty:** Real wet-lab benchmarks (**Tier 1**: Browning *eLife* 2021 melanoma spheroids; Jin 2016 / Browning 2020 PC-3 scratch assays) are strictly separated from explicitly labeled mechanistic *in silico* benchmarks & synthetic virtual cohorts (**Tier 2**: `is_synthetic=true, pii_present=false`, zero real patient clinical records) and deductive Lean 4 formal proofs (**Tier 3**).
>
> **Hardware Reporting Honesty:** All empirical runtime numbers in `results/`, `theory_teamwork/scripts_t4/`, and `research_million_cell_scale/` are **physical CPU silicon measurements** (Intel Core i7-1255U, 10C/12T). All GPU latencies and 14-day multi-scale timings (RTX 4090, A100-80GB, H100 SXM, B200, 8x H100) are **analytical FLOP/DRAM/VRAM roofline projections**, not physical GPU executions.

---

## 1. Environment Setup (Linux / macOS / Windows / CI)

### System Prerequisites
- **Python:** `>= 3.11` (verified on Python `3.11` and `3.12`)
- **Node.js:** `>= 18` (`Node.js 20` used in CI; required for `demo_web/test_web_equivalence.py`, `web_lab/test_web_lab.py`, and JS parity checks in `paper/qa_paper.py`)
- **Optional — Playwright Chromium:** Required only for headless Chromium `file://` E2E tests in `web_lab/test_web_lab.py` and `docs/test_docs_and_packaging.py` (`pip install playwright && python -m playwright install --with-deps chromium`)
- **Optional — TeX Live / MiKTeX:** `pdflatex` + `bibtex` (only required to recompile `paper/main.pdf`; `paper/qa_paper.py --skip-compile` requires no LaTeX)
- **Optional — Lean 4.36.0 + Mathlib4:** Verified automatically in the cloud via `.github/workflows/lean4-verify.yml`; local static verification (`python formal_lean4/ci_verify_lean.py --static-only`) requires Python stdlib only.

### Fresh Editable Installation

Run from the repository root (`tan-tissue-micro/`):

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -e . --no-build-isolation
pip install pytest pyyaml psutil
```

> **Note on `--no-deps`:** Use `--no-deps` only in pre-populated environments where `torch`, `numpy`, `scipy`, `numba`, `pandas`, `matplotlib`, and `pillow` are already installed. On clean environments or CI runners, omit `--no-deps`.

### Linux / macOS Numba Threading Guard

```bash
# Recommended portable setting when Intel TBB is not installed:
export NUMBA_THREADING_LAYER=workqueue
export PYTHONDONTWRITEBYTECODE=1
```

---

## 2. Quick Turnkey Verification (All CLIs, Deploy Hub & Core Tests)

```bash
export NUMBA_THREADING_LAYER=workqueue
export PYTHONDONTWRITEBYTECODE=1

# 1. Core CLI architecture info (v1.0.0 + 18/18 Lean 4 index), live 5/5 invariant gates & helpers
tan-tissue info
tan-tissue verify
tan-tissue studio
tan-tissue weblab

# 2. Studio SDK & Spatial Omics Bridge CLIs
tan-studio doctor
tan-studio list-presets
tan-spatial --help

# 3. Zero-dependency local deployment hub self-test
python deploy/launch_tan_lab.py --self-test

# 4. Core unit, equivalence, formal-conformance, diagnostics & CLI tests (68 tests)
python -m pytest tests/ -v

# 5. Browser PyTorch-vs-JS parity (< 8.6e-8)
python demo_web/test_web_equivalence.py
```

---

## 3. Lean 4.36.0 Full-Stack Formal Verification (`formal_lean4/`, All 18 Files)

All **18** `.lean` files (`17` core modules + `AllTheorems.lean`; `20,756` lines, `1,052,481 B`, `390` declarations, `153` core / `173` total `#print axioms` audits, `0 sorry / 0 admit / 0 native_decide / 0 custom axiom`) are **100% Cloud-Kernel-Verified** via GitHub Actions Run **`52124725552`** (`.github/workflows/lean4-verify.yml`, `lake build MathLab.Projects.TANTissue.AllTheorems` in `44.13 s`, strictly `[propext, Classical.choice, Quot.sound]`).

```bash
# Fast local static integrity & certificate audit (Python stdlib only, 18/18 STATIC CLEAN):
python formal_lean4/ci_verify_lean.py --static-only

# Full cloud-kernel build & axiom audit (executed automatically on GitHub Actions):
# See .github/workflows/lean4-verify.yml -> python formal_lean4/ci_verify_lean.py --ci-build
```

Exact SHA-256 digests, line counts, byte sizes, theorem names, and cloud run metadata for all 18 files are pinned in `formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json` and `formal_lean4/README.md`.

---

## 4. Paper v2.1 Static QA & LaTeX Compilation (`paper/`)

```bash
export NUMBA_THREADING_LAYER=workqueue

# Portable CI-safe static & ground-truth QA (24 PASS, 0 WARN, 0 FAIL; no LaTeX required):
python paper/qa_paper.py --skip-compile

# Full MiKTeX / TeX Live 4-pass compile + PDF/log/overfull-box audit (30 PASS, 0 WARN, 0 FAIL):
python paper/qa_paper.py
```

Paper v2.1 includes `tab:data_provenance` (explicit 3-Tier Data Provenance & Synthetic Methodology Disclosure), `tab:lean_trace` (all 18 cloud-kernel-verified Lean 4 modules), `tab:frontier_prototypes` (all 9 Tier 2 multi-organ/frontier prototypes), and `paper/main.pdf`.

---

## 5. Tier 1 Real Wet-Lab Datasets & SHA-256 Verification

### Dataset 1: Browning et al. (*eLife* 2021) Melanoma Spheroids (`data/browning_elife2021/`)
- DOI `10.7554/eLife.73020` (`AllConfocalData.csv`, `ConfocalData.csv`, `IncucyteData.csv`, `manifest.json`).

```bash
sha256sum -c <<'EOF'
ed33ada34fa3bac2e3dd6d460f295c5e48f26ad6a710f918972dcbb48e4a6682  data/browning_elife2021/AllConfocalData.csv
1cca9bf24004337450a4856debb6ee57c33714f0adb8b30bc2133b991b119d56  data/browning_elife2021/ConfocalData.csv
f0665a7f45c0e895d87ca5812698369309693caecb1ba810d7059352c9dc91e1  data/browning_elife2021/IncucyteData.csv
611dfc6489520beb72bfdeb0c5adfda66f9e791e68c3f96bb0a70bc2c1e61492  data/browning_elife2021/manifest.json
EOF
```

### Dataset 2: Jin et al. (2016) / Browning et al. (2020) PC-3 Scratch Assay (`wetlab_extra/data_real/`)
- 27 SHA-256-verified CSV files across 9 wells (`8000`, `10000`, blind `12000` holdout).

```bash
python -c "from wetlab_extra.load_scratch_data import verify_manifest; verify_manifest(); print('PC-3 27-CSV manifest verified OK')"
```

---

## 6. Complete Verification Matrix (All 20+ Suites Across the Repository)

```bash
export NUMBA_THREADING_LAYER=workqueue
export PYTHONDONTWRITEBYTECODE=1

# Platform, SDK, Deployment, Docs Portal & 5-Mode Offline Web Lab
python -m pytest studio_sdk/test_studio_sdk.py -v
python -m pytest web_lab/test_web_lab.py -v
python -m pytest deploy/test_deploy.py -v
python -m pytest docs/test_docs_and_packaging.py -v

# Core Research, Dual Wet-Lab, SOTA Leaderboard & Spatial Omics Bridge
python -m pytest immune_tme_demo/test_immune_tme.py -v
python -m pytest wetlab_extra/test_wetlab_extra.py -v
python -m pytest experiments_extended/test_extended.py -v
python -m pytest benchmarks_sota/test_benchmarks_sota.py -v
python -m pytest spatial_omics_bridge/test_spatial_bridge.py -v

# Multi-Physics Organ Suites (Phases 1b, 2, 3a, 3b)
python -m pytest research_phase1b_metabolism/test_phase1b.py -v
python -m pytest research_phase2_ecm_vascular/test_phase2.py -v
python -m pytest research_phase3_cardiac_bocf/test_cardiac_bocf.py -v
python -m pytest research_phase3a_liver_pk/test_phase3a.py -v

# Frontier Scale, Digital Twin, Distillation, Organoid & Clonal Evolution Suites
python -m pytest research_million_cell_scale/test_million_scale.py -v
python -m pytest research_virtual_clinical_trial/test_virtual_trial.py -v
python -m pytest research_fm_distillation/test_fm_distillation.py -v
python -m pytest research_organoid_morphogenesis/test_organoid.py -v
python -m pytest research_evolutionary_resistance/test_evolution.py -v
```

---

## 7. Full Experiment Regeneration Commands

```bash
export NUMBA_THREADING_LAYER=workqueue

# Core 4-stage pipeline & paper figures
python scripts/run_all.py --output-dir results         # add --quick for fast smoke
python paper/generate_paper_figures.py
tan-tissue demo --out assets/

# Standalone Docs Portal v2.1 & packaging audit
python docs/build_docs.py
python docs/verify_packaging.py

# Multi-organ, scale, SOTA, clinical-twin, organoid & evolution generators
python benchmarks_sota/run_benchmark_suite.py
python spatial_omics_bridge/run_spatial_bridge_demo.py
python research_million_cell_scale/run_million_scale_bench.py
python research_virtual_clinical_trial/run_virtual_trial.py
python immune_tme_demo/run_tme_showcase.py
python wetlab_extra/run_wetlab_scratch.py --mode full
python research_phase1b_metabolism/run_phase1b_experiments.py
python research_phase2_ecm_vascular/run_phase2_experiments.py
python research_phase3_cardiac_bocf/run_cardiac_experiments.py
python research_phase3a_liver_pk/run_phase3a_experiments.py
python research_fm_distillation/run_fm_distillation.py
python research_organoid_morphogenesis/run_organoid_experiments.py
python research_evolutionary_resistance/run_evolution_experiments.py
python experiments_extended/run_all_extended.py
```

---

## 8. Independent Theory Track Verification Suites (`theory_teamwork/`)

```bash
export NUMBA_THREADING_LAYER=workqueue
python theory_teamwork/scripts_t1/run_all_t1.py
python theory_teamwork/scripts_t2/verify_identifiability.py --out-json theory_teamwork/scripts_t2/verification_summary.json --check
python theory_teamwork/scripts_t3/run_all_t3.py --out-json theory_teamwork/scripts_t3/t3_verification_results.json
python theory_teamwork/scripts_t4/bench_t4_cpu.py && python theory_teamwork/scripts_t4/verify_t4_deliverables.py
python theory_teamwork/scripts_t5/verify_track05_budgets.py
```
