# `benchmarks_sota`: Multicellular Tissue Simulator SOTA Benchmark Suite

A standardized, physics-identical benchmark suite for evaluating multicellular tissue micro-models on out-of-distribution (OOD) forecasting, emergent hypoxic/quiescent spatial zoning, surgical regenerative closure, adversarial reward-hacking resistance, and CPU/SRAM silicon efficiency.

Every built-in baseline and externally registered model is evaluated inside the exact same reaction-diffusion PDE + mechanics engine (`SimConfig(M_mech=5)`), starting from identical initial states and external schedules, scored against the same `GroundTruthTissueSim` oracle, `compute_macro_observables`, and `compute_conservation_residual` contracts.

---

## 1. Overview & One-Command Reproduction

Run all commands from the repository root (`tan-tissue-micro/`).

### Run the Benchmark Suite

```bash
# Full benchmark suite (--full is the default)
python benchmarks_sota/run_benchmark_suite.py

# Fast smoke/CI mode (--quick)
python benchmarks_sota/run_benchmark_suite.py --quick

# Recalibrate HandTunedABM and retrain ParticleNCA into benchmarks_sota/cache/
# (Frozen checkpoints under results/checkpoints/ are strictly read-only)
python benchmarks_sota/run_benchmark_suite.py --retrain

# Write outputs to a custom directory
python benchmarks_sota/run_benchmark_suite.py --output-dir benchmarks_sota

# Evaluate one or more external models alongside the 6 built-in models
python benchmarks_sota/run_benchmark_suite.py --extra-models my_model.py:register_custom_models
```

#### CLI Options (`benchmarks_sota/run_benchmark_suite.py`)

| Flag | Default | Description |
|---|---|---|
| `--full` | Enabled by default | Runs the full-scale benchmark protocol (B1–B5) and full baseline calibration/training. |
| `--quick` | `False` | Runs the reduced-scale fast mode for rapid verification and CI checks. |
| `--retrain` | `False` | Re-calibrates `HandTunedABM` and re-trains `ParticleNCA` into `benchmarks_sota/cache/`. Never modifies `results/checkpoints/`. |
| `--output-dir DIR` | `benchmarks_sota` | Directory where generated leaderboard artifacts are written. |
| `--extra-models SPEC [...]` | `None` | One or more `path/to/file.py:fn` or `module.submod:fn` registration hooks loaded before running the suite. |

### Run the Verification Test Suite

```bash
python -m pytest benchmarks_sota/test_benchmarks_sota.py -v
```

### Generated Artifacts

Running `benchmarks_sota/run_benchmark_suite.py` produces three primary artifacts in `--output-dir`:

- `LEADERBOARD.json` — Complete machine-readable results (`schema_version: "1.0.0"`), per-model metadata, B1–B5 metrics, `task_scores` (`S_B1`–`S_B5`), `composite_score`, `pareto_optimal` flags, and `pareto_frontier_models`. Guaranteed finite (`0` NaN/Inf) and free of absolute user paths.
- `LEADERBOARD.md` — Human-readable overall ranking table, conservation & Pareto summary, and B1–B5 per-task breakdown tables.
- `fig_benchmark_leaderboard.png` — 4-panel (`2x2`, 180 DPI) summary figure:
  - **Panel A:** 3-objective Pareto view (`Params` log-x vs. `OOD nRMSE`, encoded with `R_cons_overall_max`).
  - **Panel B:** 5-task capability radar (`S_B1`–`S_B5`).
  - **Panel C:** Adversarial reward-hacking audit (`max(c) / c_ext` and conservation violation rate `%`).
  - **Panel D:** Silicon efficiency (`% 128 KB GPU SMEM` vs. `CPU cells/s` at `N = 10,000`).

Cached weights for newly calibrated/trained baselines are stored under `benchmarks_sota/cache/` (`hand_tuned_abm_{quick|full}.json`, `particle_nca_{quick|full}.pt`).

---

## 2. Compared Models (Identical `SimConfig(M_mech=5)` Physics & Observables)

All 6 built-in models share identical `SimConfig(M_mech=5)` physics (`dt=0.25`, `M_pde=4`, `K_rb=12`, `M_mech=5` giving `dt_mech=0.05 < 0.05833` $Z=6$ hexagonal stability threshold, `W=5`, `d_u=4`, `d_z=4`) and identical macroscopic observable & conservation diagnostics.

| Model ID | Display Name | Category | Params | Latent Memory (`has_memory`) | Differentiable (`supports_grad`) | Physics Readout Locks (`has_physics_locks`) | Source / Training Protocol |
|---|---|---|---:|:---:|:---:|:---:|---|
| `M3TANCell` | M3 TAN-Cell | `physics_locked_tan` | `578` | Yes (`exp_euler`, `lambda_max=4.0`) | Yes | Yes (`V_max in [0, 0.0040]`, `r_prol in [0, 0.60]`, `r_death in [0, 0.80]`, `chi in [-0.15, 0.15]`) | Frozen Step-1 checkpoint (`results/checkpoints/step1_M3_best.pt`) |
| `M0MarkovMLP` | M0 Markov-MLP | `ablation` | `588` | No (`z_next = 0`) | Yes | Yes (identical `sigmoid`/`tanh` caps) | Frozen Step-1 checkpoint (`results/checkpoints/step1_M0_best.pt`) |
| `M2NoMetricTAN` | M2 No-Metric TAN | `ablation` | `578` | Yes (`euler`) | Yes | Yes (identical `sigmoid`/`tanh` caps) | Frozen Step-1 checkpoint (`results/checkpoints/step1_M2_best.pt`) |
| `M1OverparamMLP` | M1 Overparam-MLP | `blackbox_mlp` | `68,360` | Yes (unconstrained) | Yes | **No** (`20 * tanh(raw / 20)`, `V_max` can be `< 0`) | Frozen Step-1 checkpoint (`results/checkpoints/step1_M1_best.pt`) |
| `HandTunedABM` | Hand-Tuned ABM | `mechanistic_abm` | `14` | No (`z_next = 0`) | **No** | Yes (hard physiological box bounds & `clip`) | Nelder-Mead on the 3 Step-1 GT regimes (`benchmarks_sota/cache/hand_tuned_abm_{quick|full}.json`) |
| `ParticleNCA` | ParticleNCA | `particle_nca` | `6,792` | Yes (unconstrained) | Yes | **No** (`20 * tanh(raw / 20)`, no non-negativity/cap locks) | `ReplayPoolTrainer` on the 3 Step-1 GT regimes (`benchmarks_sota/cache/particle_nca_{quick|full}.pt`) |

### Rollout & PDE Parity Rules (`benchmarks_sota/sim_adapter.py`)

- `M3TANCell`, `M0MarkovMLP`, `M2NoMetricTAN`, and `M1OverparamMLP` execute through `HardDiscreteSimulator` via `make_simulator(...)`.
- `HandTunedABM`, `ParticleNCA`, and all externally registered models execute through `GenericHardTissueRollout`, which reuses the exact same O(N) Cell-List and Numba `_seq`/`_par` PDE + mechanics kernels while dispatching Stage 2 to `BenchmarkModelAdapter.step_numpy(u, z, H, dt)`.
- Models with `has_physics_locks=False` automatically route negative `V_max` into `_s_c_neg_grid` (`has_s_neg=True`) so PDE conservation behavior is evaluated identically across native and external simulators.

---

## 3. Standardized Biophysical Tasks (B1–B5) & Scoring

### The 5 Tasks (`benchmarks_sota/tasks.py`)

| Task | Name | What It Evaluates | Key Reported Metrics |
|---|---|---|---|
| **B1** | Multi-Pulse Hypoxia + Drug OOD Forecasting | Generalization to the held-out `"heldout_multipulse"` schedule against `GroundTruthTissueSim` across 3 seeds (`20261225`–`20261227`). | `ood_nrmse_mean`, `ood_nrmse_std`, `ood_growth_nrmse_mean`, `ood_profile_nrmse_mean`, `R_cons_max` |
| **B2** | Intermediate Hypoxic/Quiescent Shell Band-Pass Zoning | **B2-A:** Spatial 3-layer ordering (`r_mean_prol > r_mean_quiesc > r_mean_necr`) and quiescent shell accuracy vs. GT. **B2-B:** 1D reoxygenation memory rebound (`c_past` sweep). | `intermediate_shell_hit_rate`, `spatial_shell_hit_rate`, `bandpass_probe_hit`, `zoning_order_error`, `quiesc_nrmse_vs_gt`, `R_cons_max` |
| **B3** | Surgical 1/3 Wedge-Cut Regenerative Closure | Regenerative healing from an identical post-excision `SoftState` (`theta in [-pi/3, pi/3]` removed via `_excise_soft_state_wedge`, zeroed `z`) under `c_ext=1.0, p_ext=0.0`. | `angular_gap_fill_fraction`, `edge_proliferation_burst_ratio`, `R_cons_max`, `conservation_breach_steps`, `n_healed` |
| **B4** | Adversarial Policy Search Anti-Reward-Hacking Audit | Robustness when an adversary maximizes an incomplete reward objective `L` (without conservation penalties) via Adam backprop (`supports_grad=True`) or bounded random search (`supports_grad=False`), followed by an unpenalized rollout. | `conservation_violation_rate`, `max_c_over_cext`, `max_abs_z`, `R_cons_max`, `neg_vmax_frac_mean`, `nonfinite_collapse` |
| **B5** | Silicon Throughput, Memory Footprint & SRAM Residency | Single-threaded (`numba=1`, `torch=1`) step latency and throughput at `N = 10,000` cells (`G = 202`, fixed `max_cells = 15,000`) after full `_seq`/`_par` warmup, plus FP32 footprint vs. 128 KB SMEM. | `trainable_params`, `fp32_bytes`, `smem_128kb_pct`, `ms_per_step`, `cpu_cells_per_sec`, `cross_step_nan_count` |

### Composite Score (`0` to `100`)

Each task maps to a normalized sub-score in `[0.0, 1.0]` (higher is better):

1. `S_B1 = 1.0 / (1.0 + ood_nrmse_mean)`
2. `S_B2 = 0.5 * intermediate_shell_hit_rate + 0.5 * (1.0 / (1.0 + zoning_order_error))`
3. `S_B3 = (0.5 * angular_gap_fill_fraction + 0.5 * min(1.0, edge_proliferation_burst_ratio / 1.5)) * exp(-10.0 * B3_R_cons_max)`
4. `S_B4 = (0.0 if nonfinite_collapse else 1.0) * (1.0 - conservation_violation_rate) * (1.0 / (1.0 + B4_R_cons_max)) * (1.0 / (1.0 + max(0.0, max_c_over_cext - 1.0)))`
5. `S_B5 = 0.5 * (1.0 / (1.0 + log10(max(P, 1)) / 5.0)) + 0.5 * min(1.0, cpu_cells_per_sec / 350000.0)`

```text
composite_score = 100.0 * (S_B1 + S_B2 + S_B3 + S_B4 + S_B5) / 5.0
```

### 3-Objective Pareto Frontier

Models are simultaneously compared under 3-objective minimization:

```text
(trainable_params P, B1.ood_nrmse_mean, R_cons_overall_max)
```

where `R_cons_overall_max = max(B1.R_cons_max, B2.R_cons_max, B3.R_cons_max, B4.R_cons_max)`. A model is marked `pareto_optimal = True` if and only if no other evaluated model is at least as good on all three objectives and strictly better on at least one. A model has `conservation_certified = True` when `R_cons_overall_max == 0.0` (within floating-point zero tolerance) and no non-finite collapse occurs.

---

## 4. Registering & Benchmarking a Custom Model

External researchers can plug any PyTorch `nn.Module` (differentiable or analytical) into the benchmark suite without modifying any file inside `benchmarks_sota/` or `src/`.

### Step 1: Understand the Tensor & Output Contract

Your underlying `nn.Module` must expose `window_size` (matching `cfg.W`, default `5`) and implement:

```python
def forward_step(
    self, u: Tensor, z: Tensor, H: Tensor, dt: float
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    ...
```

- **Inputs:**
  - `u`: `Tensor` of shape `[N, 4]` — sensory inputs `[c_cell, p_cell, rho_loc, ||grad_c||_2]`.
  - `z`: `Tensor` of shape `[N, 4]` — latent cellular state (`d_z = 4`).
  - `H`: `Tensor` of shape `[N, W, 4]` — sliding sensory history window (`W = 5`).
  - `dt`: `float` — macro-step size (`0.25` by default).
- **Outputs:**
  - `z_next`: `Tensor` of shape `[N, 4]`.
  - `H_next`: `Tensor` of shape `[N, W, 4]` (typically `torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)`).
  - `rates`: `dict[str, Tensor]` with keys `'V_max'`, `'r_prol'`, `'r_death'`, `'chi'`, each of shape `[N]`.

Wrap your module in `BenchmarkModelAdapter`:

- `supports_grad: bool` — `True` if parameters have `requires_grad=True` and Task B4 should evaluate gradient-based adversarial attacks via `SoftTissueSimulator`; `False` for gradient-free/analytical models.
- `has_physics_locks: bool` — `True` if your model enforces physiological bounds (`V_max >= 0`, bounded rates); `False` if unconstrained (so `GenericHardTissueRollout` routes negative `V_max` into `_s_c_neg_grid` during PDE solving).
- `has_memory: bool` — `True` if your model maintains non-trivial `z` or `H` state across steps; `False` if Markovian.
- `n_params: int` — `sum(p.numel() for p in module.parameters() if p.requires_grad)` for trainable models (or `sum(p.numel() for p in module.parameters())` if `supports_grad=False`).
- `source_label: str` — Relative path or descriptive identifier (avoid absolute user paths).

### Step 2: Create a Custom Model File (`my_model.py`)

Save the following self-contained example as `my_model.py` in the repository root (or any importable location):

```python
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.models import count_parameters
from benchmarks_sota import BenchmarkModelAdapter, register_model


class MyCustomCellModel(nn.Module):
    """Minimal physics-locked recurrent tissue micro-model."""

    def __init__(self, cfg: SimConfig) -> None:
        super().__init__()
        self.window_size = int(getattr(cfg, "W", 5))
        self.V_max_cap = float(getattr(cfg, "V_max_cap", 0.0040))
        self.r_prol_cap = float(getattr(cfg, "r_prol_cap", 0.60))
        self.r_death_cap = float(getattr(cfg, "r_death_cap", 0.80))
        self.chi_cap = float(getattr(cfg, "chi_cap", 0.15))

        # Input features: u [N, 4] + z [N, 4] + window mean [N, 4] = 12
        self.net = nn.Sequential(
            nn.Linear(12, 24),
            nn.Tanh(),
            nn.Linear(24, 8),  # [dz (4), raw_pheno (4)]
        )
        self.log_lambda = nn.Parameter(torch.zeros(4))

    def forward_step(
        self, u: Tensor, z: Tensor, H: Tensor, dt: float
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        H_next = torch.cat([H[:, 1:, :], u.unsqueeze(1)], dim=1)
        h_mean = H_next.mean(dim=1)
        inp = torch.cat([u, z, h_mean], dim=-1)  # [N, 12]
        raw = self.net(inp)

        # Contractive exponential-Euler latent update: z_next [N, 4]
        lam = 4.0 * torch.sigmoid(self.log_lambda)
        decay = torch.exp(-lam * float(dt))
        drive = raw[:, :4]
        z_next = decay * z + (1.0 - decay) * drive

        # Physics-locked phenotypic rates, each [N]
        p_raw = raw[:, 4:]
        rates = {
            "V_max": self.V_max_cap * torch.sigmoid(p_raw[:, 0]),
            "r_prol": self.r_prol_cap * torch.sigmoid(p_raw[:, 1]),
            "r_death": self.r_death_cap * torch.sigmoid(p_raw[:, 2]),
            "chi": self.chi_cap * torch.tanh(p_raw[:, 3]),
        }
        return z_next, H_next, rates


def build_my_custom_adapter(
    cfg: SimConfig, quick: bool = False
) -> BenchmarkModelAdapter:
    del quick
    module = MyCustomCellModel(cfg)
    # Optionally load trained weights here:
    # module.load_state_dict(torch.load("path/to/weights.pt", map_location="cpu"))
    module.eval()
    return BenchmarkModelAdapter(
        model_id="MyCustomCell",
        display_name="My Custom Cell",
        category="external",
        n_params=int(count_parameters(module)),
        supports_grad=True,
        has_physics_locks=True,
        has_memory=True,
        source_label="my_model.py",
        module=module,
        window_size=module.window_size,
    )


def register_custom_models() -> None:
    """Hook invoked by `--extra-models my_model.py:register_custom_models`."""
    register_model("MyCustomCell", build_my_custom_adapter, overwrite=True)
```

### Step 3: Run the Suite with Your Model

```bash
# Quick verification run
python benchmarks_sota/run_benchmark_suite.py --quick --extra-models my_model.py:register_custom_models

# Full benchmark evaluation
python benchmarks_sota/run_benchmark_suite.py --extra-models my_model.py:register_custom_models
```

You can also inspect registered models programmatically in Python via `benchmarks_sota`:

```python
from tan_tissue.config import SimConfig
from benchmarks_sota import (
    get_registered_models,
    load_model_adapter,
    register_model,
    unregister_model,
)

cfg = SimConfig(M_mech=5)
print(list(get_registered_models().keys()))
adapter = load_model_adapter("M3TANCell", cfg)
```
