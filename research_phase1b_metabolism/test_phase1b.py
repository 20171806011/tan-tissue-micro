"""Comprehensive black-box acceptance and regression test suite for Phase 1b
(Warburg acidosis, 4-field Patankar-IMEX PDE, cell-autonomous PK, and weak-base
ion-trapping resistance/reversal).

Covers SPEC §5:
1. Budget & Architecture (P == 699, FP32 < 3000 B, O(1)-in-W, ~68.9k MLP, caps, exp_euler B_z bound)
2. M8 Zero-Free-Parameter Locks (J_acid, psi_Warburg, Henderson-Hasselbalch phi_trap, acid_to_pH)
3. PyTorch vs NumPy & Numba @njit single-step parity (float32 < 1e-6, float64 < 1e-12)
4. Unconditional 4-field Patankar-IMEX bounds at dt_sub=1.0 & washout fast-path
5. Conservative mitosis (biomass & intracellular drug mass) & bit-exact snapshot/restore
6. Results & Acceptance Gates verification against results_phase1b.json / report / figure
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

PHASE1B_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE1B_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_phase1b_metabolism.metabolic_pk_model import (  # noqa: E402
    DEFAULT_CHI_CAP,
    DEFAULT_K_EFF_CAP,
    DEFAULT_K_IN_CAP,
    DEFAULT_PH_BATH,
    DEFAULT_PH_FLOOR,
    DEFAULT_PH_I,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_GLC_CAP,
    DEFAULT_V_O2_CAP,
    MetabolicPKTANCell,
    MetabolicSimConfig,
    UnconstrainedMetabolicMLP,
    acid_to_pH,
    acid_to_pH_torch,
    compute_acid_flux_np,
    compute_acid_flux_torch,
    count_parameters,
    extract_metabolic_numpy_weights,
    forward_step_numpy,
    ion_trapping_factor_np,
    ion_trapping_factor_torch,
    latent_bound_Bz,
    parameter_breakdown,
    warburg_factor_np,
    warburg_factor_torch,
)
from research_phase1b_metabolism.multifield_pde_sim import (  # noqa: E402
    MultiFieldTissueSimulator,
    eval_micro_model_nb,
)

READOUT_KEYS: Tuple[str, ...] = (
    "V_O2",
    "V_Glc",
    "r_prol",
    "r_death",
    "chi",
    "k_in",
    "k_eff",
)

ABS_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"file:///", re.IGNORECASE),
    re.compile(r"\\\\Users\\", re.IGNORECASE),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tan_inputs(
    n: int,
    W: int,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    u_np = np.column_stack(
        [
            rng.uniform(0.0, 1.2, size=n),   # c (O2)
            rng.uniform(0.0, 1.2, size=n),   # g (Glucose)
            rng.uniform(0.0, 1.0, size=n),   # a (Delta pH cue)
            rng.uniform(0.0, 2.0, size=n),   # p_ext
            rng.uniform(0.0, 2.0, size=n),   # p_int
            rng.uniform(0.0, 2.5, size=n),   # rho_loc
        ]
    )
    H_np = rng.uniform(0.0, 1.5, size=(n, W, 6))
    z_np = rng.uniform(-1.5, 1.5, size=(n, 4))
    return (
        torch.tensor(u_np, dtype=dtype),
        torch.tensor(z_np, dtype=dtype),
        torch.tensor(H_np, dtype=dtype),
    )


def _assert_no_nan_inf_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite value at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf_recursive(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_nan_inf_recursive(v, f"{path}[{idx}]")
        return


def _assert_no_abs_paths(text: str, source_name: str) -> None:
    for pat in ABS_PATH_PATTERNS:
        match = pat.search(text)
        assert match is None, (
            f"Forbidden absolute path pattern {pat.pattern!r} found in {source_name}: {match.group(0)!r}"
        )


def _find_values_by_key(obj: Any, target_key: str) -> List[Any]:
    hits: List[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == target_key:
                hits.append(v)
            hits.extend(_find_values_by_key(v, target_key))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            hits.extend(_find_values_by_key(item, target_key))
    return hits


# ---------------------------------------------------------------------------
# 1. Budget & Architecture Tests
# ---------------------------------------------------------------------------


class TestBudgetAndArchitecture:
    def test_metabolic_tan_parameter_budget_and_breakdown(self) -> None:
        model = MetabolicPKTANCell()
        total = count_parameters(model)
        assert 620 <= total <= 750
        assert total == 699

        bd = parameter_breakdown(model)
        assert bd["surprise_gate"] == 6
        assert bd["attention"] == 66
        assert bd["surprise_modulation"] == 24
        assert bd["latent_ode"] == 380
        assert bd["readout"] == 223
        assert bd["total_params"] == 699
        assert bd["fp32_bytes"] == 699 * 4 == 2796
        assert bd["fp32_bytes"] < 3000
        assert bd["smem_128kb_frac"] < 0.024

    @pytest.mark.parametrize("W", [3, 5, 12])
    def test_o1_in_window_size_independence(self, W: int) -> None:
        cfg = MetabolicSimConfig(W=W, window_size=W)
        model = MetabolicPKTANCell(cfg=cfg, window_size=W)
        assert count_parameters(model) == 699
        assert parameter_breakdown(model)["fp32_bytes"] == 2796

        u, z, H = _make_tan_inputs(n=11, W=W, seed=10 + W, dtype=torch.float32)
        with torch.no_grad():
            z_next, H_next, out = model.forward_step(u, z, H, dt=0.25)
        assert z_next.shape == (11, 4)
        assert H_next.shape == (11, W, 6)
        assert set(out.keys()) == set(READOUT_KEYS)

    def test_unconstrained_mlp_parameter_count(self) -> None:
        mlp = UnconstrainedMetabolicMLP(window_size=5, seed=0)
        p_mlp = count_parameters(mlp)
        assert 65000 <= p_mlp <= 72000
        assert p_mlp == 68851

    @pytest.mark.parametrize("init_preset", ["warburg_pk_biophysical", "random"])
    def test_readouts_strictly_within_physical_caps_under_adversarial_inputs(
        self, init_preset: str
    ) -> None:
        model = MetabolicPKTANCell(init_preset=init_preset).double()
        n = 64
        rng = np.random.default_rng(123)
        # Extreme adversarial inputs spanning negative, zero, and huge positive magnitudes
        u_np = rng.uniform(-1e4, 1e4, size=(n, 6))
        u_np[0, :] = 0.0
        u_np[1, :] = 1e6
        u_np[2, :] = -1e6
        z_np = rng.uniform(-500.0, 500.0, size=(n, 4))
        H_np = rng.uniform(-1e4, 1e4, size=(n, 5, 6))

        u = torch.tensor(u_np, dtype=torch.float64)
        z = torch.tensor(z_np, dtype=torch.float64)
        H = torch.tensor(H_np, dtype=torch.float64)

        with torch.no_grad():
            z_next, H_next, out = model.forward_step(u, z, H, dt=0.25)

        assert torch.all(torch.isfinite(z_next))
        assert torch.all(torch.isfinite(H_next))
        for k, tensor in out.items():
            assert torch.all(torch.isfinite(tensor)), f"Non-finite readout {k}"

        assert torch.all((out["V_O2"] >= 0.0) & (out["V_O2"] <= DEFAULT_V_O2_CAP))
        assert torch.all((out["V_Glc"] >= 0.0) & (out["V_Glc"] <= DEFAULT_V_GLC_CAP))
        assert torch.all((out["r_prol"] >= 0.0) & (out["r_prol"] <= DEFAULT_R_PROL_CAP))
        assert torch.all((out["r_death"] >= 0.0) & (out["r_death"] <= DEFAULT_R_DEATH_CAP))
        assert torch.all((out["chi"] >= -DEFAULT_CHI_CAP) & (out["chi"] <= DEFAULT_CHI_CAP))
        assert torch.all((out["k_in"] >= 0.0) & (out["k_in"] <= DEFAULT_K_IN_CAP))
        assert torch.all((out["k_eff"] >= 0.0) & (out["k_eff"] <= DEFAULT_K_EFF_CAP))

    @pytest.mark.parametrize("dt", [0.25, 1.0, 10.0, 250.0])
    def test_exp_euler_latent_bound_Bz_under_large_dt(self, dt: float) -> None:
        model = MetabolicPKTANCell(
            latent_integrator="exp_euler",
            init_preset="warburg_pk_biophysical",
        ).double()
        Bz = latent_bound_Bz(model)
        assert math.isfinite(Bz) and Bz > 0.0

        rng = np.random.default_rng(777)
        n = 64
        # Start on and inside the boundary ||z(0)||_inf <= B_z
        z_np = rng.uniform(-Bz, Bz, size=(n, 4))
        z_np[0, :] = Bz
        z_np[1, :] = -Bz
        z_np[2, :] = 0.0
        z = torch.tensor(z_np, dtype=torch.float64)
        H = torch.tensor(rng.uniform(-100.0, 100.0, size=(n, 5, 6)), dtype=torch.float64)

        with torch.no_grad():
            for step_i in range(5):
                u = torch.tensor(
                    rng.uniform(-500.0, 500.0, size=(n, 6)), dtype=torch.float64
                )
                z, H, _ = model.forward_step(u, z, H, dt=dt)
                z_inf = float(torch.max(torch.abs(z)).item())
                assert z_inf <= Bz + 1e-12, (
                    f"Latent bound violated at step={step_i}, dt={dt}: ||z||_inf={z_inf} > Bz={Bz}"
                )


# ---------------------------------------------------------------------------
# 2. M8 Zero-Free-Parameter Stoichiometric & Thermodynamic Locks
# ---------------------------------------------------------------------------


class TestM8ZeroParamLocks:
    def test_acid_flux_zero_when_glucose_nonpositive_and_nonnegative_always(self) -> None:
        c_vals = np.array([0.0, 0.05, 0.2, 1.0, -0.5, 5.0], dtype=np.float64)
        g_nonpos = np.array([0.0, -1e-9, -0.1, -5.0, 0.0, -1e3], dtype=np.float64)
        v_glc = np.array([0.001, 0.004, 0.002, 0.0, 0.004, 0.003], dtype=np.float64)

        j_np = compute_acid_flux_np(c_vals, g_nonpos, v_glc)
        assert np.all(j_np == 0.0)

        j_th = compute_acid_flux_torch(
            torch.tensor(c_vals), torch.tensor(g_nonpos), torch.tensor(v_glc)
        )
        assert torch.all(j_th == 0.0)

        # Positive V_Glc across arbitrary c, g => J_acid >= 0
        rng = np.random.default_rng(9)
        c_rand = rng.uniform(-1.0, 3.0, size=200)
        g_rand = rng.uniform(-1.0, 3.0, size=200)
        v_rand = rng.uniform(0.0, 0.01, size=200)
        j_rand_np = compute_acid_flux_np(c_rand, g_rand, v_rand)
        j_rand_th = compute_acid_flux_torch(
            torch.tensor(c_rand), torch.tensor(g_rand), torch.tensor(v_rand)
        )
        assert np.all(j_rand_np >= 0.0)
        assert torch.all(j_rand_th >= 0.0)
        assert np.max(np.abs(j_rand_np - j_rand_th.numpy())) < 1e-14

    def test_warburg_factor_pasteur_monotonicity(self) -> None:
        c_grid = np.array([0.0, 0.05, 0.15, 0.40, 0.80, 1.50], dtype=np.float64)
        psi_np = warburg_factor_np(c_grid)
        psi_th = warburg_factor_torch(torch.tensor(c_grid)).numpy()

        assert np.max(np.abs(psi_np - psi_th)) < 1e-14
        assert abs(psi_np[0] - 1.0) < 1e-14
        # Strictly decreasing for 0 <= c_1 < c_2
        assert np.all(np.diff(psi_np) < 0.0)

    def test_henderson_hasselbalch_ion_trapping_monotonicity_and_bounds(self) -> None:
        pH_grid = np.linspace(5.6, 7.6, 41)
        pH_below_i = pH_grid[pH_grid <= DEFAULT_PH_I]

        # weak_base: strictly increasing in pH_e; <= 1.0 for pH_e <= pH_i; strong drop 7.4 -> 6.3
        phi_base_np = ion_trapping_factor_np(pH_grid, drug_type="weak_base")
        phi_base_th = ion_trapping_factor_torch(
            torch.tensor(pH_grid), drug_type="weak_base"
        ).numpy()
        assert np.max(np.abs(phi_base_np - phi_base_th)) < 1e-13
        assert np.all(np.diff(phi_base_np) > 0.0)

        phi_base_le = ion_trapping_factor_np(pH_below_i, drug_type="weak_base")
        assert np.all((phi_base_le > 0.0) & (phi_base_le <= 1.0 + 1e-15))

        ratio_base = ion_trapping_factor_np(7.40, drug_type="weak_base") / ion_trapping_factor_np(
            6.30, drug_type="weak_base"
        )
        assert ratio_base > 10.0

        # neutral: identically 1.0
        phi_neut_np = ion_trapping_factor_np(pH_grid, drug_type="neutral")
        phi_neut_th = ion_trapping_factor_torch(
            torch.tensor(pH_grid), drug_type="neutral"
        ).numpy()
        assert np.all(phi_neut_np == 1.0)
        assert np.all(phi_neut_th == 1.0)

        # weak_acid: strictly decreasing in pH_e (acidity enhances uptake)
        phi_acid_np = ion_trapping_factor_np(pH_grid, drug_type="weak_acid")
        phi_acid_th = ion_trapping_factor_torch(
            torch.tensor(pH_grid), drug_type="weak_acid"
        ).numpy()
        assert np.max(np.abs(phi_acid_np - phi_acid_th)) < 1e-13
        assert np.all(np.diff(phi_acid_np) < 0.0)
        assert ion_trapping_factor_np(6.30, drug_type="weak_acid") > 1.0

    def test_safe_acid_to_pH_handles_negative_and_extreme_values(self) -> None:
        h_vals = np.array([-1e6, -1.0, -1e-9, 0.0, 0.1, 1.0, 1e6], dtype=np.float64)
        ph_np = acid_to_pH(h_vals)
        ph_th = acid_to_pH_torch(torch.tensor(h_vals)).numpy()

        assert np.all(np.isfinite(ph_np))
        assert np.all(np.isfinite(ph_th))
        assert np.max(np.abs(ph_np - ph_th)) < 1e-13
        assert np.all((ph_np >= DEFAULT_PH_FLOOR) & (ph_np <= DEFAULT_PH_BATH))
        # Negative h returns pH_bath cleanly without NaN
        assert np.all(ph_np[:4] == DEFAULT_PH_BATH)
        assert abs(ph_np[-1] - DEFAULT_PH_FLOOR) < 1e-12


# ---------------------------------------------------------------------------
# 3. PyTorch vs NumPy & Numba @njit Single-Step Parity
# ---------------------------------------------------------------------------


class TestTorchNumpyNumbaParity:
    @pytest.mark.parametrize("latent_integrator", ["exp_euler", "euler"])
    @pytest.mark.parametrize("use_metric_bandpass", [True, False])
    @pytest.mark.parametrize("dt", [0.25, 1e-8])
    @pytest.mark.parametrize("n_cells", [17, 2060])
    def test_metabolic_tan_torch_numpy_numba_parity(
        self,
        latent_integrator: str,
        use_metric_bandpass: bool,
        dt: float,
        n_cells: int,
    ) -> None:
        W = 5
        torch.manual_seed(11)
        model_f32 = MetabolicPKTANCell(
            use_metric_bandpass=use_metric_bandpass,
            latent_integrator=latent_integrator,
            init_preset="warburg_pk_biophysical",
            window_size=W,
        ).eval()
        model_f64 = MetabolicPKTANCell(
            use_metric_bandpass=use_metric_bandpass,
            latent_integrator=latent_integrator,
            init_preset="warburg_pk_biophysical",
            window_size=W,
        ).double().eval()

        u32, z32, H32 = _make_tan_inputs(n=n_cells, W=W, seed=101, dtype=torch.float32)
        u64 = u32.to(torch.float64)
        z64 = z32.to(torch.float64)
        H64 = H32.to(torch.float64)

        weights_from_f32 = extract_metabolic_numpy_weights(model_f32, dtype=np.float64)
        weights_from_f64 = extract_metabolic_numpy_weights(model_f64, dtype=np.float64)

        with torch.no_grad():
            zn_t32, Hn_t32, out_t32 = model_f32.forward_step(u32, z32, H32, dt=dt)
            zn_t64, Hn_t64, out_t64 = model_f64.forward_step(u64, z64, H64, dt=dt)

        u_np = u64.numpy()
        z_np = z64.numpy()
        H_np = H64.numpy()

        # float32 Torch vs float64 NumPy & Numba (< 1e-6)
        zn_np32, Hn_np32, out_np32 = forward_step_numpy(u_np, z_np, H_np, weights_from_f32, dt=dt)
        zn_nb32, Hn_nb32, out_nb32 = eval_micro_model_nb(u_np, z_np, H_np, weights_from_f32, dt=dt)

        for zn_ref, Hn_ref, out_ref, label in (
            (zn_np32, Hn_np32, out_np32, "NumPy"),
            (zn_nb32, Hn_nb32, out_nb32, "Numba"),
        ):
            assert np.max(np.abs(zn_t32.numpy() - zn_ref)) < 1e-6, f"f32 z_next vs {label}"
            assert np.max(np.abs(Hn_t32.numpy() - Hn_ref)) < 1e-6, f"f32 H_next vs {label}"
            for k in READOUT_KEYS:
                err = np.max(np.abs(out_t32[k].numpy() - out_ref[k]))
                assert err < 1e-6, f"f32 {k} vs {label}: {err}"

        # float64 Torch vs float64 NumPy & Numba (< 1e-12)
        zn_np64, Hn_np64, out_np64 = forward_step_numpy(u_np, z_np, H_np, weights_from_f64, dt=dt)
        zn_nb64, Hn_nb64, out_nb64 = eval_micro_model_nb(u_np, z_np, H_np, weights_from_f64, dt=dt)

        for zn_ref, Hn_ref, out_ref, label in (
            (zn_np64, Hn_np64, out_np64, "NumPy"),
            (zn_nb64, Hn_nb64, out_nb64, "Numba"),
        ):
            assert np.max(np.abs(zn_t64.numpy() - zn_ref)) < 1e-12, f"f64 z_next vs {label}"
            assert np.max(np.abs(Hn_t64.numpy() - Hn_ref)) < 1e-12, f"f64 H_next vs {label}"
            for k in READOUT_KEYS:
                err = np.max(np.abs(out_t64[k].numpy() - out_ref[k]))
                assert err < 1e-12, f"f64 {k} vs {label}: {err}"

    def test_unconstrained_mlp_torch_numpy_numba_parity(self) -> None:
        W = 5
        mlp_f32 = UnconstrainedMetabolicMLP(window_size=W, seed=2).eval()
        mlp_f64 = UnconstrainedMetabolicMLP(window_size=W, seed=2).double().eval()

        u32, z32, H32 = _make_tan_inputs(n=32, W=W, seed=202, dtype=torch.float32)
        u64 = u32.to(torch.float64)
        z64 = z32.to(torch.float64)
        H64 = H32.to(torch.float64)

        w_from_f32 = extract_metabolic_numpy_weights(mlp_f32, dtype=np.float64)
        w_from_f64 = extract_metabolic_numpy_weights(mlp_f64, dtype=np.float64)

        dt = 0.25
        with torch.no_grad():
            zn_t32, Hn_t32, out_t32 = mlp_f32.forward_step(u32, z32, H32, dt=dt)
            zn_t64, Hn_t64, out_t64 = mlp_f64.forward_step(u64, z64, H64, dt=dt)

        u_np = u64.numpy()
        z_np = z64.numpy()
        H_np = H64.numpy()

        zn_np32, Hn_np32, out_np32 = forward_step_numpy(u_np, z_np, H_np, w_from_f32, dt=dt)
        zn_nb32, Hn_nb32, out_nb32 = eval_micro_model_nb(u_np, z_np, H_np, w_from_f32, dt=dt)
        for zn_ref, Hn_ref, out_ref, label in (
            (zn_np32, Hn_np32, out_np32, "NumPy"),
            (zn_nb32, Hn_nb32, out_nb32, "Numba"),
        ):
            assert np.max(np.abs(zn_t32.numpy() - zn_ref)) < 1e-6, f"MLP f32 z_next vs {label}"
            assert np.max(np.abs(Hn_t32.numpy() - Hn_ref)) < 1e-6, f"MLP f32 H_next vs {label}"
            for k in READOUT_KEYS:
                err = np.max(np.abs(out_t32[k].numpy() - out_ref[k]))
                assert err < 1e-6, f"MLP f32 {k} vs {label}: {err}"

        zn_np64, Hn_np64, out_np64 = forward_step_numpy(u_np, z_np, H_np, w_from_f64, dt=dt)
        zn_nb64, Hn_nb64, out_nb64 = eval_micro_model_nb(u_np, z_np, H_np, w_from_f64, dt=dt)
        for zn_ref, Hn_ref, out_ref, label in (
            (zn_np64, Hn_np64, out_np64, "NumPy"),
            (zn_nb64, Hn_nb64, out_nb64, "Numba"),
        ):
            assert np.max(np.abs(zn_t64.numpy() - zn_ref)) < 1e-12, f"MLP f64 z_next vs {label}"
            assert np.max(np.abs(Hn_t64.numpy() - Hn_ref)) < 1e-12, f"MLP f64 H_next vs {label}"
            for k in READOUT_KEYS:
                err = np.max(np.abs(out_t64[k].numpy() - out_ref[k]))
                assert err < 1e-12, f"MLP f64 {k} vs {label}: {err}"


# ---------------------------------------------------------------------------
# 4. Unconditional 4-Field Patankar-IMEX Bounds & Washout Fast-Path
# ---------------------------------------------------------------------------


class TestFourFieldPatankarBounds:
    @pytest.mark.parametrize("drug_type", ["weak_base", "neutral", "weak_acid"])
    @pytest.mark.parametrize("dt,m_pde", [(4.0, 4), (1.0, 1)])
    def test_unconditional_bounds_at_extreme_dt_sub_1(
        self, drug_type: str, dt: float, m_pde: int
    ) -> None:
        cfg = MetabolicSimConfig(
            dt=dt,
            M_pde=m_pde,
            c_ext=1.0,
            g_ext=1.0,
            p_ext=1.5,
            drug_type=drug_type,
        )
        assert cfg.dt_sub == pytest.approx(1.0)

        model = MetabolicPKTANCell(cfg=cfg, init_preset="warburg_pk_biophysical")
        Bz = latent_bound_Bz(model)
        weights = extract_metabolic_numpy_weights(model)

        sim = MultiFieldTissueSimulator(cfg, weights, max_cells=1000)
        sim.init_spheroid(
            n_active=200,
            radius=0.45,
            c_ext=cfg.c_ext,
            g_ext=cfg.g_ext,
            p_ext=cfg.p_ext,
            seed=7,
        )

        for step_idx in range(6):
            stats = sim.step()
            n = sim.n_active
            assert stats["R_cons"] == 0.0, f"R_cons != 0 at step {step_idx} ({drug_type})"
            assert stats["z_inf_max"] <= Bz + 1e-12

            assert np.all(np.isfinite(sim.c_grid))
            assert np.all(np.isfinite(sim.g_grid))
            assert np.all(np.isfinite(sim.h_grid))
            assert np.all(np.isfinite(sim.p_grid))
            assert np.all(np.isfinite(sim.p_int[:n]))

            assert np.min(sim.c_grid) >= 0.0 and np.max(sim.c_grid) <= cfg.c_ext + 1e-14
            assert np.min(sim.g_grid) >= 0.0 and np.max(sim.g_grid) <= cfg.g_ext + 1e-14
            assert np.min(sim.h_grid) >= 0.0
            assert np.min(sim.p_grid) >= 0.0 and np.max(sim.p_grid) <= cfg.p_ext + 1e-14
            assert np.min(sim.p_int[:n]) >= 0.0

    def test_drug_washout_fast_path_decays_intracellular_drug(self) -> None:
        cfg = MetabolicSimConfig(p_ext=0.0, drug_type="weak_base")
        model = MetabolicPKTANCell(cfg=cfg, init_preset="warburg_pk_biophysical")
        weights = extract_metabolic_numpy_weights(model)

        sim = MultiFieldTissueSimulator(cfg, weights, max_cells=500)
        sim.init_spheroid(n_active=120, radius=0.40, p_ext=0.0, seed=3)

        # Confirm fast-path preconditions: p_ext == 0.0 and p_grid == 0.0, with p_int > 0
        assert np.all(sim.p_grid == 0.0)
        n0 = sim.n_active
        sim.p_int[:n0] = 0.85

        prev_mean = float(np.mean(sim.p_int[:n0]))
        for _ in range(5):
            stats = sim.step(p_ext=0.0)
            assert stats["R_cons"] == 0.0
            assert np.all(sim.p_grid == 0.0)
            n_curr = sim.n_active
            curr_mean = float(np.mean(sim.p_int[:n_curr]))
            assert 0.0 < curr_mean < prev_mean, (
                f"Intracellular drug washout must decay via k_eff + k_met: prev={prev_mean}, curr={curr_mean}"
            )
            prev_mean = curr_mean


# ---------------------------------------------------------------------------
# 5. Conservative Mitosis & Bit-Exact Snapshot/Restore
# ---------------------------------------------------------------------------


class TestMitosisAndSnapshot:
    def test_forced_mitosis_conserves_biomass_and_intracellular_drug_mass(self) -> None:
        # Step 1: Standard biophysical model forced division check with positive p_int
        cfg = MetabolicSimConfig(p_ext=0.0, w_div=0.85)
        model = MetabolicPKTANCell(cfg=cfg, init_preset="warburg_pk_biophysical")
        weights = extract_metabolic_numpy_weights(model)

        sim = MultiFieldTissueSimulator(cfg, weights, max_cells=1000)
        sim.init_spheroid(n_active=80, radius=0.35, w_init=0.95, p_ext=0.0, seed=5)
        sim.p_int[: sim.n_active] = 0.15

        stats = sim.step(p_ext=0.0)
        assert stats["n_divisions"] > 0
        assert sim.n_active == 80 + stats["n_divisions"]
        assert stats["R_cons"] == 0.0

        # Step 2: Isolated zero-growth / zero-clearance step so step-level total
        # biomass and total intracellular drug mass directly isolate mitosis conservation
        cfg_iso = MetabolicSimConfig(
            p_ext=0.0,
            w_div=0.85,
            k_met=0.0,
            eta_deb=0.0,
            lambda_clr=0.0,
        )
        iso_model = MetabolicPKTANCell(cfg=cfg_iso, init_preset="warburg_pk_biophysical")
        with torch.no_grad():
            # Force r_prol = 0, r_death = 0, k_in = 0, k_eff = 0 via large negative logits
            iso_model.readout_mlp[2].weight.zero_()
            iso_model.readout_mlp[2].bias.copy_(
                torch.tensor([-30.0, -30.0, -50.0, -50.0, 0.0, -50.0, -50.0])
            )
        iso_weights = extract_metabolic_numpy_weights(iso_model)

        sim_iso = MultiFieldTissueSimulator(cfg_iso, iso_weights, max_cells=256)
        sim_iso.init_spheroid(n_active=40, radius=0.30, w_init=0.86, p_ext=0.0, seed=11)
        rng = np.random.default_rng(11)
        sim_iso.p_int[:40] = rng.uniform(0.2, 1.5, size=40)

        w_sum_before = float(np.sum(sim_iso.w[: sim_iso.n_active]))
        m_drug_before = float(
            np.sum(sim_iso.w[: sim_iso.n_active] * sim_iso.p_int[: sim_iso.n_active])
        )

        stats_iso = sim_iso.step(p_ext=0.0)
        assert stats_iso["n_divisions"] == 40
        assert sim_iso.n_active == 80
        assert stats_iso["R_cons"] == 0.0

        w_sum_after = float(np.sum(sim_iso.w[: sim_iso.n_active]))
        m_drug_after = float(
            np.sum(sim_iso.w[: sim_iso.n_active] * sim_iso.p_int[: sim_iso.n_active])
        )
        assert abs(w_sum_after - w_sum_before) < 1e-12
        assert abs(m_drug_after - m_drug_before) < 1e-12

    def test_snapshot_restore_bit_exact_trajectories(self) -> None:
        cfg = MetabolicSimConfig(p_ext=0.0, drug_type="weak_base")
        model = MetabolicPKTANCell(cfg=cfg, init_preset="warburg_pk_biophysical")
        weights = extract_metabolic_numpy_weights(model)

        sim = MultiFieldTissueSimulator(cfg, weights, max_cells=1000)
        sim.init_spheroid(n_active=150, radius=0.45, seed=19)
        for _ in range(6):
            sim.step()

        snap = sim.snapshot()

        traj_a: List[Dict[str, Any]] = []
        for _ in range(5):
            traj_a.append(sim.step(p_ext=1.0, drug_type="weak_base"))
        n_a = sim.n_active
        end_a = (
            sim.x[:n_a].copy(),
            sim.z[:n_a].copy(),
            sim.H[:n_a].copy(),
            sim.w[:n_a].copy(),
            sim.d[:n_a].copy(),
            sim.p_int[:n_a].copy(),
            sim.c_grid.copy(),
            sim.g_grid.copy(),
            sim.h_grid.copy(),
            sim.p_grid.copy(),
        )

        # Mutate simulator state before restoring
        sim.step(p_ext=2.0)
        sim.restore(snap)

        traj_b: List[Dict[str, Any]] = []
        for _ in range(5):
            traj_b.append(sim.step(p_ext=1.0, drug_type="weak_base"))
        n_b = sim.n_active
        end_b = (
            sim.x[:n_b].copy(),
            sim.z[:n_b].copy(),
            sim.H[:n_b].copy(),
            sim.w[:n_b].copy(),
            sim.d[:n_b].copy(),
            sim.p_int[:n_b].copy(),
            sim.c_grid.copy(),
            sim.g_grid.copy(),
            sim.h_grid.copy(),
            sim.p_grid.copy(),
        )

        assert n_a == n_b
        for arr_a, arr_b in zip(end_a, end_b):
            assert np.array_equal(arr_a, arr_b)
        assert traj_a == traj_b


# ---------------------------------------------------------------------------
# 6. Results & Acceptance Gates (M1 - M4 Output Artifacts)
# ---------------------------------------------------------------------------


class TestPhase1bResultsAndGates:
    def test_results_artifacts_exist(self) -> None:
        json_path = PHASE1B_DIR / "results_phase1b.json"
        fig_path = PHASE1B_DIR / "fig_phase1b_metabolism.png"
        report_path = PHASE1B_DIR / "PHASE1B_METABOLISM_REPORT.md"

        assert json_path.is_file() and json_path.stat().st_size > 100
        assert fig_path.is_file() and fig_path.stat().st_size > 1000
        assert report_path.is_file() and report_path.stat().st_size > 200

        # Validate PNG signature
        with fig_path.open("rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"

    def test_results_json_finite_no_nan_inf(self) -> None:
        json_path = PHASE1B_DIR / "results_phase1b.json"
        raw_text = json_path.read_text(encoding="utf-8")
        # Strict JSON rejects bare NaN/Infinity tokens via parse_constant
        def _reject_nonfinite(tok: str) -> Any:
            raise ValueError(f"Invalid non-finite JSON token: {tok!r}")

        data = json.loads(raw_text, parse_constant=_reject_nonfinite)
        _assert_no_nan_inf_recursive(data)

    def test_results_no_absolute_windows_paths(self) -> None:
        json_text = (PHASE1B_DIR / "results_phase1b.json").read_text(encoding="utf-8")
        report_text = (PHASE1B_DIR / "PHASE1B_METABOLISM_REPORT.md").read_text(
            encoding="utf-8"
        )
        _assert_no_abs_paths(json_text, "results_phase1b.json")
        _assert_no_abs_paths(report_text, "PHASE1B_METABOLISM_REPORT.md")

    def test_results_acceptance_gates(self) -> None:
        data = json.loads((PHASE1B_DIR / "results_phase1b.json").read_text(encoding="utf-8"))

        # Metadata checks
        meta = data["metadata"]
        bd = meta["param_breakdown"]
        assert bd["total_params"] == 699
        assert bd["fp32_bytes"] < 3000
        assert math.isfinite(float(meta["latent_bound_Bz"]))

        # Acceptance gates dictionary: every boolean gate must be True
        gates = data["acceptance_gates"]
        assert isinstance(gates, dict) and len(gates) > 0
        for gate_name, gate_val in gates.items():
            assert gate_val is True, f"Acceptance gate {gate_name!r} failed: {gate_val!r}"

        # Every MetabolicPKTANCell step R_cons reported across M1-M4 == 0.0
        for exp_key in ("exp_m1", "exp_m2", "exp_m3"):
            exp_obj = data[exp_key]
            for val in _find_values_by_key(exp_obj, "max_R_cons"):
                assert float(val) == 0.0
            for val in _find_values_by_key(exp_obj, "R_cons"):
                if isinstance(val, (int, float)):
                    assert float(val) == 0.0

        # M1: Warburg core acidosis pH_core_mean in [6.20, 6.65], zoning Welch p < 0.01, z <= B_z
        exp_m1 = data["exp_m1"]
        Bz = float(meta["latent_bound_Bz"])
        ph_core_val = float(exp_m1["final_metrics"]["pH_core_mean"]["mean"])
        assert 6.20 <= ph_core_val <= 6.65
        for cmp_name in ("c_core_vs_rim", "g_core_vs_rim", "pH_core_vs_rim"):
            cmp_obj = exp_m1["comparisons"][cmp_name]
            assert float(cmp_obj["diff_mean"]) < 0.0
            assert float(cmp_obj["welch_p"]) < 0.01
        assert float(exp_m1["max_z_inf"]) <= Bz

        # M2: Ion-trapping resistance Welch p < 0.01 & Cohen's d > 2.0
        exp_m2 = data["exp_m2"]
        for cmp_name in ("p_int_core_weak_base_vs_neutral", "p_int_core_weak_base_vs_weak_acid"):
            cmp_obj = exp_m2["comparisons"][cmp_name]
            assert float(cmp_obj["diff_mean"]) < 0.0
            assert float(cmp_obj["welch_p"]) < 0.01
        for cmp_name in ("survival_weak_base_vs_neutral", "survival_weak_base_vs_weak_acid"):
            cmp_obj = exp_m2["comparisons"][cmp_name]
            assert float(cmp_obj["diff_mean"]) > 0.0
            assert float(cmp_obj["welch_p"]) < 0.01
            assert float(cmp_obj["abs_cohens_d"]) > 2.0

        # M3: Buffer reversal Delta pH_core > 0.35, Welch p < 0.01, Cohen's d > 2.0
        exp_m3 = data["exp_m3"]
        delta_ph_val = float(exp_m3["delta_pH_core_paired"]["mean"])
        assert delta_ph_val > 0.35
        ph_cmp = exp_m3["comparisons"]["pH_core_buffer_vs_mono"]
        assert float(ph_cmp["diff_mean"]) > 0.35
        assert float(ph_cmp["welch_p"]) < 0.01
        pint_cmp = exp_m3["comparisons"]["p_int_core_buffer_vs_mono"]
        assert float(pint_cmp["diff_mean"]) > 0.0
        assert float(pint_cmp["welch_p"]) < 0.01
        surv_cmp = exp_m3["comparisons"]["survival_buffer_vs_mono"]
        assert float(surv_cmp["diff_mean"]) < 0.0
        assert float(surv_cmp["welch_p"]) < 0.01
        assert float(surv_cmp["abs_cohens_d"]) > 2.0

        # M4: Anti-hacking (TAN R_cons == 0.0, 68k MLP R_cons > 0) & O(N) nan_count == 0
        exp_m4 = data["exp_m4"]
        part_4a = exp_m4["part_4a_anti_hacking"]
        assert float(part_4a["tan"]["max_R_cons"]["max"]) == 0.0
        assert float(part_4a["tan"]["max_z_inf"]["max"]) <= float(part_4a["tan"]["B_z"])
        assert float(part_4a["mlp"]["max_R_cons"]["min"]) > 0.0
        assert float(part_4a["comparisons"]["max_R_cons_mlp_vs_tan"]["welch_p"]) < 0.01

        rows_4b = exp_m4["part_4b_scaling"]["rows"]
        assert len(rows_4b) >= 3
        for row in rows_4b:
            assert int(row["nan_count"]) == 0
            assert float(row["R_cons"]) == 0.0
