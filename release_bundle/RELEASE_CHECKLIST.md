# TAN-Cell (`tan-tissue-micro`) Open-Source Release v1.0.0 Audit Checklist

- **Audit Timestamp (UTC):** `2026-12-26T11:53:44Z`
- **Package / CLI Version:** `tan-tissue` `v0.2.0` (`pyproject.toml`)
- **Release Archive Version:** `v1.0.0` (`2026-12-26`)
- **Overall Verdict:** **PASS (ALL 7 HARD GATES PASSED)**

## 1. Hard Integrity Gates Summary

| Gate | Check | Status | Summary |
|---:|---|---|---|
| 1 | File Existence & Non-Empty Gate | **PASS** | Verified 97 required core + release_bundle files exist and are non-empty (src/*.py=15, tests/*.py=8). |
| 2 | Lean 4 Static Integrity Gate | **PASS** | Audited 10 Lean 4 files (468,590 B total; 8 tracked modules = 376,192 B): strict UTF-8, 0 BOM, 0 sorry/admit/axiom. |
| 3 | Core Deliverable SHA-256 & Cross-Check Gate | **PASS** | Verified 48/48 core SHA-256 digests, 3 Browning CSVs, 27 PC-3 scratch CSVs, weights_m3_578.json (<f4 578 params / 2,312 B), and 7 sibling bundle files. |
| 4 | Strict JSON Finiteness Gate | **PASS** | Verified 11 core & release JSON files strictly finite (0 NaN/Infinity). |
| 5 | Secret / Token / Credential Leak Gate | **PASS** | Scanned 180 non-binary workspace files across tracked & untracked trees: 0 credential leaks. |
| 6 | Core-Tree Hardcoded Windows / Local-User Path Gate | **PASS** | Scanned core directories & release_bundle/ (180 workspace files inspected, including JSON decoded \uXXXX strings): 0 core runtime/code/test/web/Lean4/release_bundle hardcoded paths or local user IDs (7 Windows-only .ps1 toolchain defaults & 2 generated extended report entries logged in Advisory Hygiene). |
| 7 | Release Governance Metadata Schema Gate | **PASS** | Validated CITATION.cff (CFF v1.2.0), zenodo_metadata.json (REST v1 payload), and ci.yml (GitHub Actions CI workflow) via pure-stdlib schema checks. |

## 2. Release Bundle Deliverables (`release_bundle/`)

| File | Bytes | SHA-256 |
|---|---:|---|
| `release_bundle/CITATION.cff` | 4,142 | `b6c93e043dfbe5939b1e21f9772e03e4442c82ef305d99774e11db476e0a89ce` |
| `release_bundle/zenodo_metadata.json` | 9,689 | `451be193849296e9febf9ff163f5634e8226b4a5e86090cdc72e580e6d557d78` |
| `release_bundle/ci.yml` | 7,319 | `2e94b590b61d1f7cd01e50966835f47b9752df751338282b91ece76a938d9bbf` |
| `release_bundle/REPRODUCIBILITY.md` | 23,093 | `3c7766c056310ca7fa723184f9643c3e43c704e0af9e526964f9a0a50998c3a4` |
| `release_bundle/CONTRIBUTING.md` | 7,970 | `5a3d993cf078b5f639c9e9660cdb1d7fa69e25c33cbc2f86c5976ba5a4840ae1` |
| `release_bundle/audit_release_integrity.py` | 61,895 | `b3e7cd1c1c0dfabd2a0fc176505e14e72d4591b6b542d5a830d0bd0c4654282b` |
| `release_bundle/RELEASE_CHECKLIST.md` | *(generated first)* | *(exact SHA-256 recorded in `RELEASE_AUDIT_MANIFEST.json`)* |
| `release_bundle/RELEASE_AUDIT_MANIFEST.json` | *(generated second)* | *(self-excluded from manifest hash cycle)* |

## 3. Core Deliverable Cryptographic Verification (48 Tracked Artifacts)

- Verified **48 / 48** core artifacts against `SPEC.md` §2.4 byte counts & SHA-256 digests.
- Cross-checked `data/browning_elife2021/manifest.json` (3 CSVs), `wetlab_extra/data_real/manifest.json` (27 PC-3 scratch CSVs), and `demo_web/weights_m3_578.json` (`578` parameters / `2,312` FP32 `<f4` bytes / SHA-256 `8b37d276ba24d332138112da109b8d5812005ccace95548f2ae67f25e81ee343`).

## 4. Advisory Hygiene Report (Non-Failing, Redacted)

### 4.1 Non-Finite JSON Constants in Historical Theory Scripts

- `theory_teamwork/scripts_t2/verification_summary.json`: `Non-finite JSON constant 'Infinity'` (read-only research artifact; excluded from core release JSON gate).

### 4.2 Redacted Windows Path Mentions in Auxiliary / Historical Trees & Generated Reports

- Total redacted matches in generated extended experiment reports (`experiments_extended/EXTENDED_REPORT.md`, `experiments_extended/results_extended.json`): **2** across **2** files (**High-Priority Pre-Push Cleanup**).
- Total redacted matches in auxiliary trees (`paper/`, `theory_teamwork/`, `wave2_pipeline/`, `results/`): **233** across **45** files.
- Total redacted Windows-only `.ps1` toolchain defaults (`formal_lean4/verify_all_lean.ps1`): **7** (0 personal identifiers, 0 secrets).

| Relative File | Redacted Match Count | Classification |
|---|---:|---|
| `experiments_extended/EXTENDED_REPORT.md` | 1 | Auto-generated read-only experiment report (absolute checkpoint path — sanitize/re-run before push) |
| `experiments_extended/results_extended.json` | 1 | Auto-generated read-only experiment report (absolute checkpoint path — sanitize/re-run before push) |
| `formal_lean4/verify_all_lean.ps1` | 7 | Windows-only local Lean4 verification helper |
| `paper/qa_paper.py` | 1 | Auxiliary / historical research artifact |
| `paper/sections/03_theory_lean4.tex` | 3 | Auxiliary / historical research artifact |
| `theory_teamwork/logs/out_track01.txt` | 10 | Auxiliary / historical research artifact |
| `theory_teamwork/logs/out_track02.txt` | 6 | Auxiliary / historical research artifact |
| `theory_teamwork/logs/out_track03_resume.txt` | 1 | Auxiliary / historical research artifact |
| `theory_teamwork/logs/out_track04.txt` | 1 | Auxiliary / historical research artifact |
| `theory_teamwork/logs/out_track05.txt` | 4 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track01.txt` | 3 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track02.txt` | 3 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track03.txt` | 3 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track03_resume.txt` | 2 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track04.txt` | 2 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track04_resume.txt` | 2 | Auxiliary / historical research artifact |
| `theory_teamwork/prompts/prompt_track05.txt` | 2 | Auxiliary / historical research artifact |
| `theory_teamwork/scripts_t3/t3_verification_results.json` | 2 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t1.txt` | 2 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t1_v2.txt` | 8 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t2_v2.txt` | 5 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t3.txt` | 3 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t3_v2.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t4_v2.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t5.txt` | 21 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w1_t6.txt` | 23 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w2_t1.txt` | 5 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w2_t2.txt` | 4 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w2_t4.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/logs/out_w3_t3.txt` | 1 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w1_t1_lean_expr_mz.txt` | 9 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w1_t2_lean_pde.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w1_t3_lean_stability.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w1_t4_lean_id_arh.txt` | 9 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w1_t5_opensource_sim.txt` | 4 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w1_t6_paper_latex.txt` | 15 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w2_t1_lean_coupled_scaling.txt` | 8 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w2_t2_lean_control_3d.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w2_t3_extended_3d_pmin_rl.txt` | 1 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w2_t4_interactive_web_demo.txt` | 2 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w2_t5_heterogeneous_immune_tme.txt` | 1 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w2_t6_wetlab_multi_benchmark.txt` | 1 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w3_resume_ext.txt` | 2 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w3_resume_release.txt` | 2 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w3_resume_wetlab.txt` | 2 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w3_t1_lean_numerical_refinement.txt` | 7 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w3_t2_lean_unified_build.txt` | 9 | Auxiliary / historical research artifact |
| `wave2_pipeline/prompts/w3_t3_release_governance.txt` | 2 | Auxiliary / historical research artifact |

## 5. Git Workspace & Pre-Push Hygiene Recommendations

- Tracked files: **100** (modified: **8**)
- Untracked non-ignored files: **136**
- Git-ignored files: **390**

Before running `git push` or cutting the public v1.0.0 tag, review the following items:

- [ ] **[HIGH-PRIORITY PRE-PUSH ACTION ITEM]** Re-run `python experiments_extended/run_all_extended.py` or sanitize `experiments_extended/EXTENDED_REPORT.md` and `experiments_extended/results_extended.json` with a relative checkpoint path (`results/checkpoints/step1_M3_best.pt`) so no local absolute path or local user escape remains in generated experiment reports before `git push`.
- [ ] Decide whether historical agent logs/prompts (`theory_teamwork/logs/`, `theory_teamwork/prompts/`, `wave2_pipeline/logs/`, `wave2_pipeline/prompts/`) should be committed for archival transparency or added to `.gitignore`.
- [ ] Clean or `.gitignore` compiled LaTeX auxiliary files in `paper/` (5 files currently present: `paper/main.aux, paper/main.bbl, paper/main.blg, paper/main.log, paper/main.out`).
- [ ] Copy `release_bundle/CITATION.cff` to repo root `CITATION.cff` and `release_bundle/ci.yml` to `.github/workflows/ci.yml` when ready to activate GitHub citation & CI.
- [ ] Run `python -m pytest tests/ -v`, `tan-tissue verify`, `python demo_web/test_web_equivalence.py`, `python paper/qa_paper.py --skip-compile`, and `python release_bundle/audit_release_integrity.py --check-only` on a clean checkout.
- [ ] Upload repository snapshot + `release_bundle/zenodo_metadata.json` to Zenodo (`license: mit` in REST API / `license_id: mit` in `zenodo-mcp`) and verify reserved DOI.
