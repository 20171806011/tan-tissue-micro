# 3D Stem-Cell Organoid Morphogenesis (`research_organoid_morphogenesis/`)

Physics-locked 3D stem-cell organoid self-organization, polarity-driven crypt budding, and oxygen-driven central lumen cavitation built on `OrganoidTANCell` and an unconditionally positive 3D Patankar-IMEX two-field PDE solver (`c >= 0`, `w >= 0`, `R_cons == 0.0`).

## Architecture Overview

- **`organoid_tan_model.py`**: Defines `OrganoidTANCell` (**772** trainable parameters, `3088 B` FP32 < 3.5 KB, `O(1)`-in-`W`, `exp_euler` dissipative latent ODE, branchless FiLM lookup across `{0: Lgr5_Stem, 1: Transit_Amplifying, 2: Differentiated_Epithelial}`), `compute_organoid_conservation_residual`, and the Numba-accelerated `Organoid3DSimulator` coupling Steinberg differential adhesion, lumen hydrostatic pressure, cortical tension, Wnt buckling, and 3D Patankar-IMEX RB-GS PDE transport.
- **`run_organoid_experiments.py`**: Runs the 6-seed (`[0..5]`) x 3-regime (`uniform_wnt_cyst`, `physiological_budding`, `wnt_withdrawal_collapse`) 80-step (`dt = 0.25`) campaign, computes Welch t-test / Mann-Whitney U / Cohen's d statistics, verifies Exp O1/O2/O3 acceptance gates, writes `results_organoid.json`, exports `organoid_budding_3d.vtk`, and renders `fig_organoid_morphogenesis.png` and `ORGANOID_REPORT.md` from reloaded JSON.
- **`test_organoid.py`**: Self-contained `pytest` verification suite covering model invariants, branchless FiLM AST/runtime checks, PyTorch-vs-Numba parity, Patankar-IMEX positivity/`R_cons == 0.0`, statistical gates, deliverable validation, and path hygiene.

## Reproducible Commands (Windows PowerShell)

Run the full multi-seed experiment campaign and regenerate all artifacts:

```powershell
python -B research_organoid_morphogenesis/run_organoid_experiments.py
```

Run the complete acceptance test suite without writing bytecode or pytest cache:

```powershell
python -B -m pytest -p no:cacheprovider research_organoid_morphogenesis/test_organoid.py -v
```

## Key Verified Results

- **Conservation & Finiteness**: `max_R_cons = 0.0`, `nan_count = 0`, `max_z_inf = 1.4052 <= B_z = 1.4849`.
- **PyTorch-vs-Numba Parity**: `max_abs_diff = 1.635e-07` (< 1e-5).
- **Exp O1 (Budding vs Cyst)**: `budding_index_ratio = 26.114x` (Welch `p = 3.35e-06`, Cohen's `d = 12.84`); tip-vs-body Lgr5+ enrichment Welch `p = 6.04e-08`.
- **Exp O2 (Wnt Withdrawal Plasticity)**: Lgr5+ stem collapse Welch `p = 2.21e-06`; differentiation surge Welch `p = 1.02e-06`.

## Artifact Guide

- `research_organoid_morphogenesis/results_organoid.json` — Single-source-of-truth metrics, per-seed diagnostics, statistics, and acceptance gates (`all_passed = True`).
- `research_organoid_morphogenesis/fig_organoid_morphogenesis.png` — 2x2 publication-grade figure (240 DPI) rendered from `results_organoid.json`.
- `research_organoid_morphogenesis/organoid_budding_3d.vtk` — VTK Legacy ASCII 3.0 `POLYDATA` snapshot (`573` cells; scalars `cell_fate`, `wnt`, `oxygen`, `radius`) for ParaView.
- `research_organoid_morphogenesis/ORGANOID_REPORT.md` — Quantitative scientific summary generated from `results_organoid.json`.
- `research_organoid_morphogenesis/README.md` — Architecture, reproducible commands, and artifact guide.
