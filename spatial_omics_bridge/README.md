# `spatial_omics_bridge`: Spatial Transcriptomics Bridge for `tan-tissue-micro`

`spatial_omics_bridge` connects **10x Visium** and **MERFISH** spatial transcriptomics datasets directly to the physics-locked `tan-tissue-micro` biophysical tissue simulator (`M3TANCell` 578-param frozen checkpoint `results/checkpoints/step1_M3_best.pt` + `FiLMTANCell` 802-param heterogeneous 4-cell-type model) without requiring `scanpy`, `anndata`, `vtk`, or `pyvista` at runtime.

---

## 1. Quickstart

Run all commands from the repository root (`tan-tissue-micro/`):

```powershell
# Run the 5-seed dual-platform showcase (generates JSON, PNG, VTK, HTML, and Markdown report)
python spatial_omics_bridge/run_spatial_bridge_demo.py

# Analyze your own 10x Visium or MERFISH spatial transcriptomics directory
python -m spatial_omics_bridge analyze `
  --input spatial_omics_bridge/sample_data/visium_melanoma_slice `
  --platform visium `
  --out ./out_visium `
  --steps 40 `
  --dt 0.25 `
  --seed 0
```

Using `--platform auto` automatically detects 10x Visium CSV/TSV, MERFISH CSV/TSV, or `dataset_schema.json` + `dataset_arrays.npz` bundles.

---

## 2. Supported Input Schemas

### 2.1 10x Visium (`--platform visium`)
Place files directly in `<input_dir>` (or `<input_dir>/spatial/` for positions):
- **Positions**: `tissue_positions.csv` (SpaceRanger 2.x headered) or `tissue_positions_list.csv` (SpaceRanger 1.x headerless 6-column CSV; `.tsv` also supported).
  - Automatically filters `in_tissue == 1` when present.
  - Resolves spatial coordinates from `(x_um, y_um)`, else `(pxl_col_in_fullres, pxl_row_in_fullres)`, else `(array_col, array_row)` scaled by `100.0` um/unit.
- **Expression**: `spot_gene_expression.csv` (or `gene_expression.csv`, `counts.csv`, `.tsv`), supporting both `obs x gene` and transposed `gene x obs` orientations. Case-insensitive duplicate gene symbols are summed automatically.

### 2.2 MERFISH (`--platform merfish`)
- **Cell Metadata**: `cell_metadata.csv` (or `cells.csv`, `.tsv`) containing `cell_id` and `(x_um, y_um)` or `(center_x, center_y)`, plus optional `cell_type` / `region`.
- **Expression**: `cell_by_gene.csv` (or `counts.csv`, `.tsv`) indexed by `cell_id`.

### 2.3 JSON + NPZ Bundle & Optional `AnnData` Adapter
- **Bundle**: `dataset_schema.json` + `dataset_arrays.npz` (`coords_um`, `counts_matrix`, `gene_names`, `obs_ids`).
- **Python `from_anndata` Adapter**:
  ```python
  from spatial_omics_bridge import from_anndata, map_spatial_to_biophysical, SpatialCounterfactualEngine

  # Accepts a live AnnData object (or duck-typed object with .X, .var_names, .obs, .obsm["spatial"])
  # or an .h5ad file path when `anndata` is installed.
  dataset = from_anndata(adata, platform="visium", coords_key="spatial", sample_id="patient_biopsy")
  bio_state = map_spatial_to_biophysical(dataset)
  result = SpatialCounterfactualEngine().run_counterfactuals(bio_state, n_steps=40, dt=0.25, seed=0)
  ```
  If `.h5ad` or `require_anndata=True` is passed without `anndata` installed, `from_anndata` raises an informative `ImportError` recommending CSV/TSV directories or `pip install anndata`.

---

## 3. Canonical Oncology Gene Panels & Biophysical Mapping

Counts are normalized per spot/cell (`1e4` library size), `log1p`-transformed, z-scored per gene, and averaged per module through a logistic map into `(0, 1)` (missing panels safely fall back to `0.5` without `NaN`):

| Module Score | Canonical Gene Panel | Biophysical Mapping Role |
| :--- | :--- | :--- |
| `hypoxia_score` | `VEGFA`, `CA9`, `LDHA`, `SLC2A1`, `HIF1A` | Lowers $c_0(\mathbf{x}) \in [0.04, 1.0]$ & $\text{pH}_0(\mathbf{x}) \in [6.20, 7.40]$; calibrates `acid_flux_scale` |
| `proliferation_score` | `MKI67`, `TOP2A`, `PCNA`, `CDK1` | Distinguishes proliferative rim vs hypoxic core; initializes biomass $w_0$ |
| `necrosis_score` | `HMGB1`, `DDIT3`, `HSPA5`, `BAX` | Contributes to hypoxic stress severity and initial necrotic debris $d_0$ |
| `immune_score` | `CD8A`, `CD3E`, `GZMB`, `IFNG`, `PRF1` | Identifies `CD8_TCELL` / `MACROPHAGE` compartments & baseline `chemokine_base` |
| `stroma_score` | `COL1A1`, `COL3A1`, `FAP`, `ACTA2`, `TGFB1` | Identifies `CAF` ring compartments & calibrates `caf_barrier_base` / `ecm_grid` |

Normalized coordinates lie inside `[-0.80, 0.80]^2 \subset [-1, 1]^2` (with single-point/identical-coordinate safety guards), and the frozen 578-parameter `M3TANCell` (`exp_euler` integrator) produces a dissipative-bounded initial latent state `||z_0||_inf <= B_z`.

---

## 4. Counterfactual Perturbation Arms & Physical Guarantees

Starting from a bit-identical seeded snapshot of the mapped patient tissue slice, `SpatialCounterfactualEngine` simulates four interventions over a 4-field Patankar-IMEX RB-GS PDE (`c` oxygen, `q` CXCL9/10 chemokine, `h` Warburg acid $\to$ pH, `p` weak-base drug) coupled to 4-cell-type mechanics and Henderson-Hasselbalch weak-base ion trapping (`pH_i = 7.20`, `pKa = 8.40`):

1. `untreated_control`: Baseline spatial tumor progression without therapy.
2. `chemo_monotherapy`: Standard weak-base drug bolus (`p_ext = 1.0`) subject to core acidosis ion trapping and CAF stromal permeability attenuation.
3. `alkalization_plus_chemo`: Buffer alkalization (`gamma_buf = 14.0`) clearing Warburg protons (`pH` restored toward `7.2–7.4`) to rescue intracellular drug accumulation in hypoxic-acidotic cores.
4. `stromal_priming_plus_chemo`: Reverses CAF physical/ECM barrier (`caf_barrier = 0.15`, `caf_rep_extra = 0.0`) and restores chemokine recruitment to unlock `CD8+` T-cell core infiltration and juxtacrine + drug synergy.

Every rollout step enforces:
- Augmented conservation & positivity residual **`R_cons == 0.0`**
- **`c in [0.0, 1.0]`**, **`pH >= 6.0`**, non-negative `q, h, p_int, w, d`, and **`nan_count == 0`**.

---

## 5. Output Formats

Both `python -m spatial_omics_bridge analyze` and `run_spatial_bridge_demo.py` write strictly finite, path-sanitized, zero-CDN deliverables:
- **JSON Summary** (`counterfactual_summary.json` / `results_spatial_bridge.json`): Strictly finite (`allow_nan=False`), ranked interventions, multi-seed statistics, spatial correlations, and conservation audit.
- **ParaView Legacy ASCII 3.0 VTK** (`spatial_bridge_state.vtk` / `*.vtk`): `POLYDATA` point cloud with all 5 module scores, `c_0`, `pH_0`, `cell_type_id`, and lineage-tracked 4-arm `spot_final_viability` scalars.
- **Zero-CDN Standalone HTML Report** (`counterfactual_report.html`): Offline self-contained report with inline CSS and inline SVG survival trajectories, bar charts, and spatial map.
- **Publication-Grade 2x2 PNG Figure** (`fig_spatial_analysis.png` / `fig_spatial_omics_bridge.png`, `>= 200 DPI`).
