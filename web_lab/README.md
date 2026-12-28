# TAN-Tissue Interactive Web Lab v2 (`web_lab/`)

A **zero-install, 100% offline-capable** multi-organ browser tissue laboratory running exact FP32-exported **TAN-Cell** micro-models (`578p` `M3TANCell`, `802p` branchless `FiLMTANCell`, `699p` `MetabolicPKTANCell`, and `709p` `CardiacTANCell`) inside a single self-contained HTML file (`web_lab/index.html`).

Double-click `web_lab/index.html` directly from your file manager (`file://`) or serve it via GitHub Pages—no Python, CUDA, Node.js, or external CDN access required.

---

## 1. Zero-Install Offline Quickstart

1. Locate `web_lab/index.html`.
2. **Double-click `web_lab/index.html`** to open it in any modern browser (Chrome, Edge, Firefox, Safari).
3. Both the FP32 model weights (`weights_bundle.json`) and the JavaScript simulation engine (`tan_lab_engine.js`) are embedded inline inside `web_lab/index.html`, ensuring identical execution under `file://` and static web hosting with zero CORS or network dependencies.

---

## 2. Five Multi-Organ Scientific Modes

### Mode 1: 2D Spheroid & Surgical Scalpel (`578p` `M3TANCell`)
- **Micro-Model**: Trained 578-parameter `M3TANCell` (`2,312 B` FP32) with Stage-1 rectified surprise gate, 2-head 1D metric band-pass temporal attention, dissipative latent ODE ($-\Lambda z$), and physics-locked phenotypic readout.
- **Macro Physics**: 2D `64 × 64` Patankar-IMEX Red-Black Gauss-Seidel reaction-diffusion solver for Oxygen ($c$) and Drug ($p$), bilinear Cloud-in-Cell (CIC) gather/splat, and $O(N)$ spatial-hash overdamped mechanics (`M_mech = 5` substeps).
- **Interactive Controls**:
  - **1/3 Wedge Cut (`#btn-wedge-cut`)**: Instantly excises a $120^\circ$ surgical wedge around the mass-weighted center of mass to observe wound-edge proliferation and regeneration.
  - **Scalpel Brush**: Click and drag across the tissue canvas to perform freehand surgical incisions with adjustable brush radius.
  - **Programmable Pulsed Treatment Timeline**: Edit multi-phase `(Start Step, End Step, c_ext, p_ext)` schedules or load built-in presets (*Normoxia*, *Hypoxia Shock*, *Double-Pulse Drug*).

### Mode 2: 4-Type Immune-Tumor Microenvironment (`802p` Branchless `FiLMTANCell`)
- **Micro-Model**: 802-parameter `FiLMTANCell` (`3,208 B` FP32), combining the shared 578p `M3TANCell` backbone with a **224-parameter branchless FiLM lookup table** (`film_gamma`, `film_beta` across 4 cell types, zero `if/else` branching on cell type) and cytotoxic mask `kill_type_mask = [0.0, 1.0, 0.15, 0.0]`.
- **Lineages**:
  - `0`: **Tumor**
  - `1`: **CD8+ T-cell** (strong CXCL9/10 chemotaxis + juxtacrine tumor killing)
  - `2`: **Macrophage** (chemotaxis + chemokine secretion + mild cytotoxicity)
  - `3`: **CAF / Stroma** (barrier damping & contact repulsion against infiltrating lymphocytes)
- **Macro Physics**: 2-field Patankar-IMEX PDE coupling Oxygen ($c$) and cell-secreted Chemokine CXCL9/10 ($q \ge 0$), CAF barrier damping, and contact-dependent juxtacrine killing.
- **Interactive Controls**:
  - **Hot Inflamed (`#btn-tme-hot`)**: Sparse stroma (`n_caf = 16`), high chemokine homing, rapid CD8+ T-cell infiltration and tumor core clearance.
  - **Cold Excluded (`#btn-tme-cold`)**: Dense CAF barrier (`n_caf = 140`, `caf_barrier_strength = 45.0`), trapping CD8+ T-cells at the tumor margin.
  - **Trigger Stromal Intervention (`#btn-tme-intervention`)**: Live mid-simulation switch dismantling the CAF barrier and boosting CXCL9/10 secretion so trapped T-cells breach the margin and clear the tumor core.

### Mode 3: True 3D Spheroid Explorer (`578p` Shared `M3TANCell`)
- **Micro-Model**: Shared 578-parameter `M3TANCell` running across a true 3D cellular spheroid ($N \approx 900 \to 1{,}600+$ cells).
- **Macro Physics**: True 3D `24 × 24 × 24` (`13,824` voxels) 7-point Patankar-IMEX O2 solver with 3D dimensional scaling (`h_eff = (2 / sqrt(6)) * r_eq`), trilinear 8-corner CIC gather/splat, and 3D $3\times 3\times 3$ spatial-hash Cell-List mechanics (`M_mech = 5`).
- **Interactive Controls**:
  - **360° 3D Drag Rotation**: Drag on `#main-canvas` to rotate `yaw` and `pitch` with perspective depth sorting.
  - **Z-Slice Cross-Section Slider (`#slider-z-slice`)**: Slice through the living 3D tumor along $z \le z_{\text{cut}}$ to reveal the concentric **necrotic core**, **quiescent shell**, and **proliferating outer rim** (`r_mean_prol > r_mean_quiesc > r_mean_necr`).

### Mode 4: Warburg Acidosis & Weak-Base Ion-Trapping PK (`699p` `MetabolicPKTANCell`)
- **Micro-Model**: 699-parameter `MetabolicPKTANCell` (`2,796 B` FP32, `d_u = 6`, `d_z = 4`, `d_out = 7`) predicting metabolic uptake ($V_{\mathrm{O}_2}, V_{\mathrm{Glc}}$), proliferation/death, chemotaxis, and drug influx/efflux ($k_{\text{in}}, k_{\text{eff}}$).
- **Macro Physics**: 4-field `64 × 64` Patankar-IMEX RB-GS PDE coupling Oxygen ($c$), Glucose ($g$), Lactate/Acid ($h \mapsto \mathrm{pH}_e \in [6.0, 7.40]$), and Extracellular Drug ($p$), with stoichiometric Pasteur/Warburg acid flux ($J_{\text{acid}}$), Henderson-Hasselbalch ion-trapping factor ($\phi_{\text{trap}}$), and cell-autonomous exponential intracellular drug integrator ($p_{\text{int}}$).
- **Interactive Controls**:
  - **Drug Ionization Class (`#m4-drug-type`)**: Switch live between *Weak Base (pKa=8.4)* (ion-trapping exclusion in acidic cores), *Neutral*, and *Weak Acid (pKa=4.8)* (acidic core accumulation).
  - **Buffer Alkalization (`#chk-m4-buffer`)**: Toggle $\mathrm{HCO}_3^-$ buffering ($\gamma_{\text{buf}} = 10\times$) to neutralize core acidosis and restore weak-base intracellular uptake.
  - **Field Overlays**: Switch canvas heatmap and cell coloring among `Extracellular pH`, `Intracellular Drug p_int`, `Oxygen c`, and `Cell Viability`, with dashed core ($0.40 R_{\text{sph}}$) & rim ($0.70 R_{\text{sph}}$) rings and active Timeline Schedule support.

### Mode 5: Human Cardiac 4V BOCF Electrophysiology & Spiral Reentry (`709p` `CardiacTANCell`)
- **Micro-Model**: 709-parameter `CardiacTANCell` (`2,836 B` FP32, `d_u = 6`, `d_z = 5`, `d_out = 4`) coupled with a 0D/2D 4-variable human Bueno-Orovio–Cherry–Fenton (BOCF) ionic solver (`bcl_ms = 1000.0`), predicting $V_{\mathrm{O}_2}$, $g_{Kr}$, $g_{CaL}$, and $D_{\text{fibrosis}}$ remodeling factors.
- **Macro Physics**: `64 × 64` myocardial grid with unconditional Rush-Larsen gating ($v, w, s \in [0, 1]$), positive-weight 9-point anisotropic myofibril CSR Laplacian ($D_{\parallel} / D_{\perp} = 4.0$ scaled by `D_fibrosis_factor`), and CFL-adaptive diffusion substeps.
- **Interactive Controls**:
  - **Condition Presets**: *Healthy Control* (`#btn-c5-healthy`), *hERG Blockade — Long-QT / EAD* (`#btn-c5-herg`), and *S1-S2 Premature Beat -> Spiral Reentry* (`#btn-c5-spiral`).
  - **hERG Blockade Slider (`#slider-herg`)**: Sweep $b_{\text{hERG}} \in [0.00, 1.00]$ to observe coupled APD90 prolongation, $D_{\text{fibrosis}}$ conduction slowing, and EAD emergence.
  - **Trigger S2 (`#btn-c5-s2`) & Click-to-Pace**: Inject cross-field premature stimuli or click directly anywhere on `#main-canvas` to pace local myocardial depolarization while inspecting live 0D reference vs. 2D probe action potentials and gates ($v, w, s$) on the dual-rate oscilloscope.

---

## 3. Physics-Lock Telemetry & Scientific Export

All five modes maintain live conservation and stability checks every step:
- `R_cons = 0.00e+00`: Exact non-negativity, Patankar-IMEX maximum-principle box invariance, $\mathrm{pH}_e \in [6.0, 7.4]$, $v, w, s \in [0, 1]$, $u \in [0, 2.0]$, and CSR Laplacian row-sum/symmetry invariants.
- `max|z| <= B_z`: Latent state dissipative contraction bound across all 4 micro-models.
- **One-Click Exports**:
  - **Export CSV (`#btn-export-csv`)**: Downloads per-mode RFC-4180 `timeseries.csv` (isolated per mode so columns never mix).
  - **Export Scenario JSON (`#btn-export-json`)**: Downloads `scenario.json` (`schema_version: "tan_lab_scenario_v2"`) with model metadata, SHA-256 weight digest, active schedule, and rollout history.
  - **Save Snapshot PNG (`#btn-export-png`)**: Captures the live `#main-canvas` viewport as a PNG image.

---

## 4. GitHub Pages Deployment

Because `web_lab/` has zero build step and zero external runtime dependencies:

1. **Option A (Directory Publish)**: Push `web_lab/` to your GitHub repository, go to **Settings → Pages**, and configure the source branch/folder (or copy `web_lab/` into `docs/`).
2. **Option B (Single-File Deploy)**: Copy `web_lab/index.html` alone to any static host or GitHub Pages root. Since `weights_bundle.json` and `tan_lab_engine.js` are embedded inline by `build_standalone_html.py`, `index.html` functions identically standalone.

---

## 5. Developer Rebuild & Automated Verification

Run all commands from the repository root (`tan-tissue-micro/`):

```powershell
# 1. Re-export FP32 weights bundle and PyTorch parity fixtures
python web_lab/export_all_weights.py

# 2. Synchronize inline weights_bundle.json and tan_lab_engine.js into index.html
python web_lab/build_standalone_html.py

# 3. Run full 5-Gate automated verification suite (unittest & pytest)
python web_lab/test_web_lab.py
python -m pytest web_lab/test_web_lab.py -v
```

### Verification Coverage (`web_lab/test_web_lab.py`)
1. **Bundle & Checksum Integrity**: Verifies `m3_578` (25 tensors, 578p, 2,312 B), `film_802` (27 trainable tensors, 802p, 3,208 B), `metabolic_699` (25 tensors, 699p, 2,796 B), and `cardiac_709` (25 tensors, 709p, 2,836 B) with exact `<f4` SHA-256 checksums and `ref_fixtures.json`.
2. **Cross-Language Parity & Branchless AST Check**: Confirms Node.js `m3ForwardStep`, `filmForwardStep`, `metabolicForwardStep`, and `cardiacForwardStep` match PyTorch FP32 within `< 1e-6` in both `euler` and `exp_euler` (nested arrays + flat `Float64Array`), and statically verifies zero `cellType`/`tau` conditional branching inside `filmForwardStep`.
3. **5-Mode Multi-Step Rollout & Conservation**: Tests Mode 1–5 rollouts for `R_cons === 0.0`, 3D 3-layer ordering, Mode 4 spontaneous Warburg acidosis + weak-base vs neutral vs weak-acid ion-trapping + $\mathrm{HCO}_3^-$ buffer reversal, and Mode 5 `D_fibrosis` CSR coupling, anisotropic CV ratio (`> 1.5`), hERG APD90 prolongation + EAD, click-to-pace, and S1-S2 spiral reentry.
4. **Playwright Headless Chromium `file://` E2E**: Audits inline `<script id="weights-bundle">` and byte-exact `<script id="tan-lab-engine">` parity, zero external URLs / `<script type="module">`, exercises all 5 modes under `file://`, checks non-blank canvas & chart rendering, and validates CSV/JSON exports with zero console/page/network errors.
5. **Repo Isolation & Hygiene**: Verifies zero hardcoded absolute user paths inside `web_lab/` and zero unintended changes outside `web_lab/`.
