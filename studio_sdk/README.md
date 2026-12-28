# TAN-Cell `studio_sdk` (v2)

`studio_sdk` is a self-contained, user-ready simulation platform layer for **TAN-Cell** Universal Multi-Organ & Scalable Tissue Studio v2. It lets researchers, biologists, and engineers define experiments via declarative JSON or YAML specs, run 2D, 3D, immune TME, Warburg acidosis/PK, coupled cardiac electrophysiology, and million-cell Float32 SoA rollouts with built-in physical guardrails, execute declarative batch parameter sweeps with Pareto optimization, and export ParaView-ready VTK files, tabular CSV/NPZ data, and zero-dependency interactive HTML reports.

---

## 1. Overview & Architecture

```
studio_sdk/
├── __init__.py            # Public API exports (v2.0.0) & OpenMP/Numba bootstrap
├── __main__.py            # Module entrypoint (`python -m studio_sdk`)
├── scenario.py            # ScenarioConfig, ScheduledEvent, mode defaults, guardrails, JSON/YAML I/O
├── presets.py             # Preset registry (`list_presets`, `load_preset`, `get_preset_path`)
├── presets/               # 9 turnkey biophysical JSON specifications (5 v1 + 4 v2)
├── backend_3d.py          # Self-contained Numba 3D Patankar-IMEX + 27-bin CSR O(N) engine
├── multiorgan_backends.py # Unified v2 adapters (`immune_tme`, `warburg_metabolism`, `cardiac_bocf`, `million_cell_soa`)
├── runner.py              # Unified multi-backend rollout dispatcher & TriModalTrustMonitor
├── sweep.py               # Declarative parameter grid sweep, Pareto frontier & SVG HTML reporter
├── exporters.py           # Backend-aware ParaView Legacy ASCII VTK & standalone HTML report exporters
├── cli.py                 # CLI subcommands (`doctor`, `list-presets`, `validate`, `run`, `sweep`)
├── examples/              # 4 standalone runnable Python tutorials (`01`..`04`)
└── sample_outputs/        # Showcase 3D spheroid output bundle (VTK, CSV, NPZ, JSON, HTML)
```

### Supported Simulation Backends

#### Core v1 Backends
- **`2d_m3`**: 2D Patankar-IMEX oxygen/drug PDE + spatial-hash mechanics driven by the 578-parameter `M3TANCell` (`disk` or `scratch` initialization).
- **`3d_m3`**: Self-contained 3D 7-point Patankar-IMEX diffusion + 27-bin CSR O(N) mechanics driven by `M3TANCell` (`spheroid_3d` FCC packing initialization).
- **`immune_tme_4type`**: 4-cell-type (`Tumor`, `CD8+ T-cell`, `Macrophage`, `CAF/Stroma`) spatial microenvironment driven by the 802-parameter `FiLMTANCell` (`tme_4type` initialization) with oxygen and endogenous chemokine (`q_grid`) fields.

#### Multi-Organ & High-Scale v2 Backends (`multiorgan_backends.py`)
- **`immune_tme`**: Unified v2 `FiLMTANCell` (`802p`) immune microenvironment adapter (`tme_4type` or `immune_tme` init) supporting `tme_params.regime` presets (`hot_tme`, `cold_tme`, `stromal_intervention`), `stromal_intervention` / `hypoxia_step` events, and `chemokine_field.vtk` export.
- **`warburg_metabolism`**: 4-field Warburg metabolic & pharmacokinetic adapter (`MetabolicPKTANCell`, `warburg_spheroid` or `disk` init) coupling oxygen, glucose, extracellular lactic acid (`pH_e`), and weak-base / neutral / weak-acid drug fields with Henderson-Hasselbalch ion trapping (`phi_trap_core`), baseline pre-equilibration (`t_pre`), and buffer alkalization reversal (`alkalization` / `gamma_buf`).
- **`cardiac_bocf`**: Multi-rate coupled cardiac electrophysiology-mechanics adapter (`CardiacTANCell` 709p + 4-variable Rush-Larsen Bueno-Orovio-Cherry-Fenton anisotropic myocardial solver, `cardiac_tissue` or `disk` init) computing `apd90_ms`, `di_ms`, EAD detection (`ead_detected`, `ead_amplitude`), anisotropic conduction velocity (`cv_parallel_cm_s`, `cv_perp_cm_s`), 2D S1-S2 spiral reentry (`reentry_active_fraction`), proarrhythmic `risk_score`, and `voltage_field.vtk`.
- **`million_cell_soa`**: High-scale Float32 Structure-of-Arrays (SoA) Numba-parallel `M3TANCell` engine (`soa_disk` or `disk` init) supporting `1` to `1,000,000` cells (`--n-cells`), `n_threads` in `[1, 4]`, full-scale radial zoning metrics (`c_core`, `c_rim`, `w_core`, `w_rim`, `array_memory_mb`), and deterministic point subsampling (`vtk_subsample`) for `final_cells.csv` and `cells.vtk`.

---

## 2. Environment Setup

### Runtime Dependencies
`studio_sdk` requires no additional `pip` packages beyond the core scientific Python stack:
- **Python**: 3.12+
- **PyTorch** (CPU or CUDA)
- **NumPy**
- **Numba**
- **SciPy**

JSON loading/saving, pure-Python YAML-subset parsing (`parse_yaml_subset`), VTK ASCII 3.0 export, and interactive HTML / SVG report generation use only the Python standard library and NumPy (`PyYAML` is used automatically when available, with deterministic pure-Python fallback).

### Windows OpenMP / Numba Safety
On Windows Conda/MKL environments where Numba and PyTorch bundle separate OpenMP runtimes, every `studio_sdk` entrypoint sets the following before importing `torch` or `numba`:

```python
import os
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
```

Verify your runtime environment (including all v2 multi-organ and SoA engines) at any time with:

```bash
python -m studio_sdk doctor
```

---

## 3. CLI Quickstart

All commands run from the repository root via `python -m studio_sdk`:

### Check environment, v2 modules & checkpoint availability
```bash
python -m studio_sdk doctor
```

### List all 9 built-in biophysical presets
```bash
python -m studio_sdk list-presets
```

### Validate a custom JSON or YAML scenario
```bash
python -m studio_sdk validate studio_sdk/presets/pulsed_chemo_trust_gated.json
```

### Run a preset (`--fast`, `--n-cells`, `--export-vtk`, `--export-html`)
```bash
python -m studio_sdk run \
  --preset spheroid_3d_compact \
  --out studio_sdk/sample_outputs \
  --fast \
  --export-vtk \
  --export-html
```

Scale cell count dynamically up to `1,000,000` cells with `--n-cells` (on `million_cell_soa`, `--n-cells` automatically scales `max_cells`, `L = sqrt(n_cells / 1000.0)`, and `init_radius = 0.57 * L`):

```bash
python -m studio_sdk run \
  --preset million_cell_soa_fast \
  --n-cells 100000 \
  --out ./runs/soa_100k \
  --export-vtk \
  --export-html
```

### Run a custom JSON or YAML configuration
```bash
python -m studio_sdk run \
  --config path/to/my_experiment.yaml \
  --out ./runs/my_experiment \
  --export-vtk \
  --export-html
```

### Run a Batch Parameter Sweep & Pareto Optimization (`studio_sdk sweep`)

Sweep any preset, scenario config, or declarative `--spec` JSON/YAML file over a Cartesian parameter grid:

```bash
python -m studio_sdk sweep \
  --preset warburg_acidosis_alkalization \
  --param drug_dose=0.0,0.5,1.0 \
  --param alkalization=0,1 \
  --out ./runs/warburg_sweep \
  --fast
```

Or drive the sweep from a declarative `--spec` YAML or JSON file (optional `--param` flags override/extend `params` from `--spec`, and `--export-vtk` exports VTK bundles inside each `runs/run_XXX/`):

```bash
python -m studio_sdk sweep \
  --spec path/to/sweep_spec.yaml \
  --out ./runs/custom_sweep \
  --fast \
  --export-vtk
```

#### Declarative `--spec` Schema (JSON or YAML)
```yaml
name: warburg_alkalization_pareto
preset: warburg_acidosis_alkalization   # or `config: <path>` or inline `scenario: {...}`
fast_mode: true
export_vtk: false
params:
  drug_dose: [0.0, 0.5, 1.0]
  alkalization: [0, 1]
objectives:
  - metric: survival_ratio
    direction: min
  - metric: p_int_core_mean
    direction: max
```

- **Objectives**: accepts either a list of `{metric, direction}` (`min` | `max`) or `{minimize: [...], maximize: [...]}`. When omitted, mode-aware defaults are selected (`warburg_metabolism` -> minimize `survival_ratio`, maximize `p_int_core_mean`; `cardiac_bocf` -> minimize `risk_score`, minimize `apd90_ms`; `immune_tme` / `immune_tme_4type` -> maximize `core_tcell_infiltration`, minimize `tumor_survival`; M3/SoA -> optimize `M_alive` & `c_min`).
- **Sweep Outputs** (written inside `--out`):
  - `runs/run_000/`, `runs/run_001/`, ... (full per-point `summary.json`, `timeseries.csv`, `final_cells.csv`, `snapshots.npz`, plus optional VTKs).
  - `sweep_results.csv`: flat tabular summary across all grid points, parameter overrides, Pareto flags, and extracted metrics.
  - `sweep_summary.json`: machine-readable manifest with `pareto_frontier` and `optimal_point` (feasible run with `physics_lock_passed=True` minimizing normalized L2 distance to the ideal point, deterministic tie-breaking by lowest `run_index`).
  - `sweep_report.html`: zero-CDN standalone interactive HTML report embedding inline `<svg>` dose-response and Pareto trade-off frontier charts, optimal operating point KPI cards, and filterable grid table (`All Runs` / `Pareto Only`).

---

## 4. Python API Quickstart

```python
import os
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from studio_sdk import (
    ScenarioConfig,
    ScheduledEvent,
    export_html_report,
    export_run_vtk,
    run_scenario,
    run_sweep,
)

cfg = ScenarioConfig(
    name="custom_chemo_hypoxia",
    description="2D spheroid challenged with drug pulse and transient hypoxia.",
    backend="2d_m3",
    init_mode="disk",
    n_steps=28,
    M_mech=5,
    latent_integrator="exp_euler",
    events=[
        ScheduledEvent(step=4, event_type="drug_pulse", params={"p_ext": 1.1, "duration_steps": 4}),
        ScheduledEvent(step=14, event_type="hypoxia_step", params={"c_ext": 0.42, "duration_steps": 5}),
    ],
)

result = run_scenario(cfg, output_dir="./runs/custom_chemo", fast_mode=True)
print("max_R_cons:", result.max_R_cons, "trusted:", result.trusted)

export_run_vtk(result, "./runs/custom_chemo", config=cfg)
export_html_report(result, "./runs/custom_chemo/report.html")

sweep_summary = run_sweep(
    preset="warburg_acidosis_alkalization",
    params={"drug_dose": [0.0, 0.5, 1.0], "alkalization": [0, 1]},
    out_dir="./runs/warburg_sweep",
    fast_mode=True,
)
print("optimal_point:", sweep_summary["optimal_point"]["run_id"])
```

### Runnable Tutorial Scripts (`studio_sdk/examples/`)
Four self-contained tutorials are provided and can be executed from any working directory:
1. `studio_sdk/examples/01_quickstart_custom_drug.py` — Build a custom `ScenarioConfig` with `drug_pulse` + `hypoxia_step`, validate guardrails, run `fast_mode=True`, export `report.html`, and verify `R_cons` & `trusted`.
2. `studio_sdk/examples/02_immune_cold_to_hot_experiment.py` — Load `immune_tme_cold_to_hot`, run against a matched cold baseline (no intervention), and quantify improvements in `core_tcell_infiltration` and `tumor_survival`.
3. `studio_sdk/examples/03_3d_spheroid_paraview_export.py` — Run `spheroid_3d_compact` on the 3D engine and export `cells.vtk`, `oxygen_field.vtk`, and `report.html`.
4. `studio_sdk/examples/04_multiorgan_and_sweep.py` — Run v2 multi-organ & high-scale workflows (`cardiac_herg_proarrhythmia` with `voltage_field.vtk`, `million_cell_soa_fast` with subsampled `cells.vtk`, and a `run_sweep` grid on `warburg_acidosis_alkalization` exporting `sweep_results.csv`, `sweep_summary.json`, and `sweep_report.html`), verify `R_cons == 0.0` & `physics_lock_passed`, and report the Pareto-optimal operating point.

```bash
python studio_sdk/examples/01_quickstart_custom_drug.py
python studio_sdk/examples/02_immune_cold_to_hot_experiment.py
python studio_sdk/examples/03_3d_spheroid_paraview_export.py
python studio_sdk/examples/04_multiorgan_and_sweep.py
```

---

## 5. Turnkey Biophysical Presets (9 Presets)

| # | Preset Name | Backend | Init Mode | Key Phenomenon & Events |
|---|---|---|---|---|
| 1 | `spheroid_2d_healing` | `2d_m3` | `disk` | 2D melanoma spheroid growth + 1/3 surgical `wedge_cut` at `step=14` + regenerative healing (`angular_gap_fill`). |
| 2 | `spheroid_3d_compact` | `3d_m3` | `spheroid_3d` | True 3D FCC spheroid diffusion + 27-bin CSR mechanics developing 3-layer concentric morphology (proliferating rim / quiescent shell / necrotic core). |
| 3 | `immune_tme_cold_to_hot` | `immune_tme_4type` | `tme_4type` | 4-cell-type `FiLMTANCell` with CAF barrier; `stromal_intervention` at `step=4` increases chemokine secretion & T-cell infiltration (`core_tcell_infiltration`) and reduces `tumor_survival`. |
| 4 | `pulsed_chemo_trust_gated` | `2d_m3` | `disk` | Alternating `drug_pulse` and `hypoxia_step` cycles monitored at every macro-step by `TriModalTrustMonitor` (`R_cons`, `D_OOD`, `max|z| <= B_z`). |
| 5 | `monolayer_scratch_pc3` | `2d_m3` | `scratch` | 2D open-dish PC3 scratch assay using `rho_seal=800.0` normoxia scaling (`c_min >= 0.70`) and wound closure tracking (`scratch_gap_um`). |
| 6 | `immune_tme_intervention` | `immune_tme` | `tme_4type` | v2 `FiLMTANCell` (802p) multi-organ immune adapter modeling stromal CAF barrier disruption (`stromal_intervention` at `step=4`) and CD8+ T-cell core infiltration rescue. |
| 7 | `warburg_acidosis_alkalization` | `warburg_metabolism` | `warburg_spheroid` | 4-field Warburg acidosis + weak-base (`pKa=8.4`) Henderson-Hasselbalch ion-trapping scenario with buffer alkalization reversal (`alkalization=1` -> `gamma_buf=10.0`). |
| 8 | `cardiac_herg_proarrhythmia` | `cardiac_bocf` | `cardiac_tissue` | Multi-rate coupled `CardiacTANCell` (709p) + 4V Rush-Larsen BOCF anisotropic myocardial tissue under proarrhythmic hERG blockade (`b_hERG=0.82`, `c_O2=0.40`, `stretch=0.62`), 2D CV & S1-S2 reentry assay. |
| 9 | `million_cell_soa_fast` | `million_cell_soa` | `soa_disk` | High-scale Float32 Structure-of-Arrays Numba-parallel `M3TANCell` engine (`100,000` cells default, scalable up to `1,000,000` via `--n-cells`, `n_threads=4`, `vtk_subsample=4000`). |

Load any preset in Python with:

```python
from studio_sdk import load_preset, list_presets

print(list_presets())
cfg = load_preset("cardiac_herg_proarrhythmia")
```

---

## 6. Declarative JSON / YAML Schema & Physical Guardrails

Scenarios can be saved and loaded in either `.json` or `.yaml`/`.yml` format via `save_scenario(cfg, path)` and `load_scenario(path)`. Setting `mode` acts as a declarative alias for v2 `backend` values and automatically resolves mode-appropriate defaults for `init_mode`, `model_name`, and `checkpoint_path` when omitted.

### Example YAML Scenario
```yaml
name: custom_hypoxia_experiment
description: 2D spheroid exposed to transient hypoxia
backend: 2d_m3
init_mode: disk
L: 1.0
G: 64
dt: 0.25
M_pde: 4
K_rb: 12
M_mech: 5
latent_integrator: exp_euler
lambda_max: 4.0
n_steps: 24
seed: 20261226
c_ext: 1.0
p_ext: 0.0
rho_seal: 120.0
n_cells: 240
init_radius: 0.25
max_cells: 2048
model_name: M3
checkpoint_path: results/checkpoints/step1_M3_best.pt
enable_trust_monitor: true
events:
  - step: 6
    event_type: hypoxia_step
    params:
      c_ext: 0.4
      duration_steps: 6
```

### Physical & Numerical Guardrails (Enforced Unconditionally)
`ScenarioConfig.validate()` (automatically invoked on construction and loading) rejects unsafe or non-physical configurations with a descriptive `ValueError`:
- **G1 Overdamped Mechanical Sub-stepping**: `M_mech >= 5` (integer, booleans explicitly rejected).
- **G2 Exact Exponential Euler Latent Integrator**: `latent_integrator == "exp_euler"`.
- **Spectral Bound**: when `lambda_max` is provided, it must be finite and `>= 0.10`.
- **Box-Invariant Bath Concentrations**: `c_ext >= 0.0`, `p_ext >= 0.0` (finite).
- **Domain & Discretization**: `L > 0`, `G >= 8`, `dt > 0`, `M_pde >= 1`, `K_rb >= 1`, `r_cut > r_eq > 0`, `0 < w_init <= 1.0`, `0 <= n_cells <= max_cells`, `0 <= init_radius < L`.
- **Mode-Specific Parameter Bounds**:
  - `metabolism_params` (`warburg_metabolism`): `drug_type in {"weak_base", "neutral", "weak_acid"}`, `pKa in [2.0, 12.0]`, `alkalization in {0, 1}`, `gamma_buf > 0`, `pH_i in [5.0, 8.5]`, `t_pre >= 0`, `drug_dose, g_ext, h_ext >= 0`.
  - `cardiac_params` (`cardiac_bocf`): `regime in {"healthy_control", "proarrhythmic_herg_block", "custom"}`, `c_O2 in (0.0, 2.0]`, `b_hERG, stretch in [0.0, 1.0]`, `n_macro_steps >= 1`, `n_beats >= 1`, `Nx, Ny >= 16`, `bcl_ms, dt_ep, dx > 0`.
  - `soa_params` (`million_cell_soa`): `1 <= n_cells <= max_cells <= 1_000_000`, `n_threads` strictly in `[1, 4]`, `vtk_subsample` in `[1, 100000]`, `drug_dose >= 0`.
- **Backend / Init-Mode / Model / Event Compatibility**:
  - `2d_m3`: `init_mode in {"disk", "scratch"}`, `model_name == "M3"`, events `drug_pulse`, `hypoxia_step`, `wedge_cut`, `alkalization_note`.
  - `3d_m3`: `init_mode == "spheroid_3d"`, `model_name == "M3"`, events `drug_pulse`, `hypoxia_step`, `wedge_cut`, `alkalization_note`.
  - `immune_tme_4type`: `init_mode == "tme_4type"`, `model_name == "FiLMTAN"`, events `hypoxia_step`, `stromal_intervention`, `alkalization_note`.
  - `immune_tme`: `init_mode in {"tme_4type", "immune_tme"}`, `model_name == "FiLMTAN"`, events `hypoxia_step`, `stromal_intervention`, `alkalization_note`.
  - `warburg_metabolism`: `init_mode in {"disk", "warburg_spheroid"}`, `model_name == "MetabolicPKTAN"`, events `hypoxia_step`, `alkalization_note`.
  - `cardiac_bocf`: `init_mode in {"cardiac_tissue", "disk"}`, `model_name == "CardiacTAN"`, event `alkalization_note`.
  - `million_cell_soa`: `init_mode in {"disk", "soa_disk"}`, `model_name == "M3"`, events `drug_pulse`, `hypoxia_step`, `alkalization_note`.
- **Checkpoint Policy**:
  - `2d_m3`, `3d_m3`, `immune_tme_4type`: `results/checkpoints/step1_M3_best.pt` falls back deterministically in-memory if absent; custom missing checkpoint paths raise `FileNotFoundError`.
  - `immune_tme`, `warburg_metabolism`, `cardiac_bocf`: use built-in analytical biophysical initializations (`checkpoint_path=null` by default).
  - `million_cell_soa`: requires a valid `M3` `.pt` checkpoint (`results/checkpoints/step1_M3_best.pt` by default).
- **Strict Type Safety**: boolean values (`True`/`False`) passed to numeric fields (`M_mech`, `n_steps`, `c_ext`, event `step`, `n_threads`, etc.) are explicitly rejected.

---

## 7. Output Artifacts & Showcase (`studio_sdk/sample_outputs/`)

Every `run_scenario()` call writes four canonical files (all finite, zero `NaN`/`Inf`, zero absolute user paths):
- **`summary.json`**: scenario metadata, domain config, guardrail checks (`M_mech_ok`, `exp_euler_ok`, `R_cons_zero`, `zero_nan_inf`, `all_passed`), trust invariants (`max_R_cons`, `max_D_OOD`, `max_sigma_ens`, `max_z_inf`, `B_z`, `all_trusted`), `final_metrics`, and `events_applied`.
- **`timeseries.csv`**: per-step macro observables, field extrema, latent bounds, trust metrics, and canonical regime columns (`core_tcell_infiltration`, `tumor_survival`, `angular_gap_fill`, `scratch_gap_um`).
- **`final_cells.csv`**: final active cell positions `(x, y, z)`, biomass `w`, debris `d`, `cell_type`, rates `(V_max, r_prol, r_death, chi)`, and `phenotype` (`proliferating`, `quiescent`, `necrotic`); subsampled deterministically to `exported_cells_sample` rows for `million_cell_soa`.
- **`snapshots.npz`**: compressed NumPy archive storing final 3D coordinates, cell scalars, 2D/3D PDE grids (`c_grid`, `p_grid`), mode-specific grids (`ph_grid`, `glucose_grid`, `voltage_grid`, `q_grid`), and rollout history arrays.

When `--export-vtk` and `--export-html` (or `export_run_vtk` / `export_html_report`) are enabled:
- **`cells.vtk`**: VTK Legacy ASCII 3.0 `DATASET POLYDATA` (subsampled to `vtk_subsample` on `million_cell_soa`).
- **`oxygen_field.vtk`**: VTK Legacy ASCII 3.0 `DATASET STRUCTURED_POINTS` (all non-cardiac backends).
- **`voltage_field.vtk`**: VTK Legacy ASCII 3.0 `DATASET STRUCTURED_POINTS` (`cardiac_bocf` 2D myocardial voltage field `u`, replacing `oxygen_field.vtk`).
- **`chemokine_field.vtk`** / **`ph_field.vtk`** / **`glucose_field.vtk`** / **`drug_field.vtk`**: secondary scalar field VTKs exported automatically by `export_run_vtk()` when active.
- **`report.html`**: standalone zero-CDN interactive HTML report.

---

## 8. ParaView VTK Loading Instructions

All VTK particle and field exports use aligned world coordinates in `[-L, L]` (`order="F"` x-fastest grid layout for `STRUCTURED_POINTS` so grid axes match `POLYDATA` cell coordinates identically).

1. **Open ParaView** and select **File -> Open...**
2. Load `cells.vtk` and click **Apply**:
   - Add a **Glyph** filter (**Glyph Type: Sphere**) or set representation to **Point Gaussian** to visualize individual cells in 2D/3D.
   - Color by `w` (viable biomass), `V_max` (oxygen uptake), `r_prol` (proliferation rate), `r_death` (death rate), or `cell_type` (in 4-type TME runs).
3. Load the scalar field `.vtk` (`oxygen_field.vtk`, `voltage_field.vtk`, `ph_field.vtk`, `glucose_field.vtk`, `chemokine_field.vtk`, or `drug_field.vtk`) and click **Apply**:
   - For 3D runs, apply a **Slice** filter (e.g., Z Normal at `z = 0`), **Contour** (iso-surfaces at hypoxic thresholds like `c = 0.25, 0.50`), or **Volume** rendering with reduced opacity.
   - For 2D runs (`Gz = 1`), switch representation to **Surface** and color by the scalar name (`oxygen`, `voltage`, `pH_e`, `glucose`, `chemokine`, or `drug`).

---

## 9. Interactive HTML & Sweep Reports

- **`report.html`** (`export_html_report()`): single self-contained HTML file (zero external HTTP/HTTPS CDNs or scripts) displaying `PHYSICS-LOCK PASS/FAIL` indicators (`R_cons == 0.0`, `M_mech >= 5`, `exp_euler`, `0 NaN/Inf`), KPI cards, inline `<svg>` time-series charts with event markers, and an interactive `<canvas>` spatial viewer (oxygen heatmap or 2D myocardial voltage field `u` for `cardiac_bocf`).
- **`sweep_report.html`** (`run_sweep()` / `studio_sdk sweep`): standalone zero-CDN parameter sweep explorer featuring inline `<svg>` dose-response sensitivity curves (`#svg-dose-response`), Pareto trade-off frontier plot (`#svg-pareto-tradeoff` with dashed non-dominated frontier and gold-ring optimal point), optimal operating point KPI banner, and interactive `All Runs` / `Pareto Only` table filtering.
