"""Black-box acceptance and regression tests for `research_phase3a_liver_pk`.

Covers all four validation pillars from SPEC.md §3 and ORIGINAL_REQUEST.md:
  1. `SystemicPBPK` & `HepatocyteTANCell` Unit Contracts:
     - Exact parameter budgets (SystemicPBPK=12, HepatocyteTANCell=632,
       MonotonicDotTAN=632, MemorylessHepatocyteMLP=629, FP32=2528 B < 3 KB),
       PBPKConfig inverse-softplus overrides & positivity, O(1)-in-W invariance,
       `exp_euler` B_z bound up to dt=250.0 + Taylor fallback at dt=1e-9,
       adversarial readout bounds, strict coordinate blindness, and PBPK
       positivity + <1e-10 mass balance across schedules and extreme dt<=1000 h.
  2. Hexagonal Lobule M-Matrix & Multi-Organ Closed-Loop Tests:
     - Darcy inward radial velocity on lobule annulus, M-matrix structural
       invariants (min_diag>=1, max_offdiag<=0, min_row_margin>=1), no-flux
       hexagonal mask isolation, c/p/m>=0 at Pe=5000, internal CYP m>0 without
       artificial upper clamp, zero-RHS fast path, Patankar biomass w in [0, 1],
       live eta_hep feedback, tumor/cardiac bounds, and R_cons==0 / >0 fault check.
  3. Deliverables, Statistical Gates & Finiteness:
     - Existence, strict JSON finiteness (parse_constant rejecting NaN/Inf),
       PNG validity/dimensions (>800 px), Markdown report integrity, and
       Exp L1/L2/L3 quantitative gates from `results_phase3a.json`.
  4. Workspace Isolation & Path Purity Audit:
     - Zero leaked absolute Windows user paths in `.json`, `.md`, and `.py` files,
       `-B` bytecode isolation across `src/tan_tissue/__pycache__/` and
       `research_phase3a_liver_pk/__pycache__/`, and read-only SHA-256 audit.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest
from scipy import sparse
import torch

PHASE3A_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE3A_DIR.parent
SRC_DIR = REPO_ROOT / "src"

for _p in (str(REPO_ROOT), str(PHASE3A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research_phase3a_liver_pk.lobule_multiorgan_sim import (
    ADRSolveResult,
    HexagonalLobuleSim,
    LobuleConfig,
    MultiOrganConfig,
    MultiOrganLiverPKSimulator,
    assemble_masked_adr_m_matrix,
    assign_zones_from_xi,
    check_m_matrix_properties,
    compute_lobule_geometry,
    compute_porto_central_xi,
    patankar_biomass_step,
    solve_masked_adr_m_matrix,
)
from research_phase3a_liver_pk.pbpk_liver_model import (
    DEFAULT_E_CYP_CAP,
    DEFAULT_E_Z1_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_O2_CAP,
    PBPK_PARAM_SPECS,
    HepatocyteConfig,
    HepatocyteTANCell,
    MemorylessHepatocyteMLP,
    MonotonicDotTAN,
    PBPKConfig,
    SystemicPBPK,
    build_hepatocyte_model,
    compute_phase3a_conservation_residual,
    count_parameters,
    latent_bound_Bz,
    model_fp32_bytes,
    parameter_breakdown,
)

RESULTS_JSON = PHASE3A_DIR / "results_phase3a.json"
FIGURE_PNG = PHASE3A_DIR / "fig_phase3a_liver_pk.png"
REPORT_MD = PHASE3A_DIR / "PHASE3A_LIVER_PK_REPORT.md"

READONLY_SOURCE_SHA256_PREFIXES: Dict[str, str] = {
    "src/tan_tissue/models.py": "fda798597bf8562c",
    "src/tan_tissue/trust_diagnostics.py": "6216d56d94820101",
    "src/tan_tissue/__init__.py": "1406a0fb62cec27a",
    "formal_lean4/PDESolver.lean": "673d48d902f73ba7",
    "pyproject.toml": "78b4ee15328d3f45",
    "research_phase2_ecm_vascular/advection_solver.py": "5ca7d28f05c5ab77",
    "research_phase3_cardiac_bocf/cardiac_tan_model.py": "b3b76efbd0b931af",
}


# ==============================================================================
# Shared Helpers
# ==============================================================================


def _assert_recursive_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite numeric value at {loc}: {obj!r}"
        return
    if isinstance(obj, np.ndarray):
        assert np.all(np.isfinite(obj)), f"Non-finite ndarray value at {loc}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{loc}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_recursive_finite(v, f"{loc}[{idx}]")


def _load_strict_json(path: Path) -> Any:
    assert path.exists(), f"Missing JSON file: {path}"
    raw_text = path.read_text(encoding="utf-8")

    def _reject_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {token!r}")

    data = json.loads(raw_text, parse_constant=_reject_nonfinite)
    json.dumps(data, allow_nan=False)
    _assert_recursive_finite(data, loc="root")
    return data


def _build_forbidden_path_patterns() -> Tuple[re.Pattern[str], ...]:
    """Build path-leak regexes dynamically so this test file never self-matches."""
    colon = chr(58)
    bslash = chr(92)
    users_tok = "Users"
    file_scheme = "file" + colon + "///"
    drive_prefix = "(?<![A-Za-z0-9_])[A-Za-z]" + colon
    return (
        re.compile(f"{drive_prefix}{bslash}{bslash}"),
        re.compile(f"{drive_prefix}/"),
        re.compile(f"{bslash}{bslash}{users_tok}{bslash}{bslash}", re.IGNORECASE),
        re.compile(f"/{users_tok}/", re.IGNORECASE),
        re.compile(re.escape(file_scheme), re.IGNORECASE),
    )


def _assert_no_abs_windows_user_paths(text: str, label: str) -> None:
    for pat in _build_forbidden_path_patterns():
        match = pat.search(text)
        assert match is None, (
            f"Forbidden absolute/user path pattern {pat.pattern!r} found in {label}: "
            f"{text[max(0, match.start() - 20):match.end() + 40]!r}"
        )


def _first_present(mapping: Dict[str, Any], candidates: Sequence[str], default: Any = None) -> Any:
    for key in candidates:
        if key in mapping:
            return mapping[key]
    return default


def _lookup_nested(mapping: Dict[str, Any], paths: Sequence[Sequence[str]], default: Any = None) -> Any:
    for path in paths:
        cur: Any = mapping
        found = True
        for seg in path:
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            else:
                found = False
                break
        if found:
            return cur
    return default


# ==============================================================================
# Pillar 1: SystemicPBPK & HepatocyteTANCell Unit Contracts
# ==============================================================================


def test_parameter_budgets_and_pbpk_inverse_softplus_overrides() -> None:
    """Verify exact param counts, <3 KB FP32 footprint, and PBPKConfig overrides."""
    pbpk_default = SystemicPBPK()
    assert count_parameters(pbpk_default) == 12
    assert len(list(pbpk_default.parameters())) == 12

    custom_vals = {
        "V_plasma": 4.2,
        "V_liver": 1.9,
        "V_periph": 18.5,
        "Q_liver": 2.1,
        "Q_periph": 3.2,
        "Kp_liver": 2.5,
        "Kp_periph": 0.9,
        "CL_renal": 0.18,
        "V_max_cyp": 32.0,
        "K_m_cyp": 6.5,
        "CL_met_renal": 0.42,
        "k_a_oral": 1.6,
    }
    for cfg_obj in (PBPKConfig(**custom_vals), custom_vals):
        pbpk_ov = SystemicPBPK(cfg=cfg_obj)
        assert count_parameters(pbpk_ov) == 12
        phys = pbpk_ov.get_physiological_params()
        assert set(phys.keys()) == {name for name, _, _ in PBPK_PARAM_SPECS}
        for name, eps_min, _ in PBPK_PARAM_SPECS:
            assert phys[name] > eps_min
            assert phys[name] == pytest.approx(custom_vals[name], rel=1e-10, abs=1e-10)

    # Gradients remain live through the positive softplus parameterization
    pbpk_grad = SystemicPBPK()
    snap = pbpk_grad.step(dt=0.5, dose_iv=50.0)
    loss = pbpk_grad.a_P.sum() + pbpk_grad.a_M.sum() + pbpk_grad.C_P_renal + pbpk_grad.C_M_renal
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pbpk_grad.parameters())
    assert snap["mass_balance"]["rel_mass_error"] < 1e-12

    # Hepatocyte models & exact FP32 byte footprint
    tan = HepatocyteTANCell()
    dot_tan = MonotonicDotTAN()
    mlp = MemorylessHepatocyteMLP()

    assert count_parameters(tan) == 632
    assert 600 <= count_parameters(tan) <= 750
    assert model_fp32_bytes(tan) == 2528 < 3072
    assert count_parameters(dot_tan) == 632
    assert count_parameters(mlp) == 629

    bd = parameter_breakdown(tan)
    assert bd["surprise_gate"] == 5
    assert bd["attention"] == 58
    assert bd["surprise_modulation"] == 20
    assert bd["latent_ode"] == 364
    assert bd["readout"] == 185
    assert bd["total_params"] == 632
    assert bd["fp32_bytes"] == 2528

    assert isinstance(build_hepatocyte_model("HEPATOCYTE_TAN"), HepatocyteTANCell)
    assert isinstance(build_hepatocyte_model("MONOTONIC_DOT_TAN"), MonotonicDotTAN)
    assert isinstance(build_hepatocyte_model("MEMORYLESS_MLP"), MemorylessHepatocyteMLP)


@pytest.mark.parametrize("W", [3, 5, 12])
def test_hepatocyte_tan_strict_o1_in_w(W: int) -> None:
    """Parameter count, state_dict shapes, and execution remain strictly O(1) in window W."""
    cfg_ref = HepatocyteConfig(W=5)
    cfg_w = HepatocyteConfig(W=W)
    m_ref = HepatocyteTANCell(cfg=cfg_ref)
    m_w = HepatocyteTANCell(cfg=cfg_w)
    m_dot = MonotonicDotTAN(cfg=cfg_w)
    m_mlp = MemorylessHepatocyteMLP(cfg=cfg_w)

    assert count_parameters(m_w) == 632
    assert count_parameters(m_dot) == 632
    assert count_parameters(m_mlp) == 629
    assert model_fp32_bytes(m_w) == 2528 < 3072

    sd_ref = m_ref.state_dict()
    sd_w = m_w.state_dict()
    assert list(sd_ref.keys()) == list(sd_w.keys())
    for k in sd_ref:
        assert sd_ref[k].shape == sd_w[k].shape

    u = torch.full((7, 5), 0.45, dtype=torch.float32)
    z, H = m_w.init_state(7, u_init=u)
    assert z.shape == (7, 4)
    assert H.shape == (7, W, 5)
    z_next, H_next, out = m_w.forward_step(u, z, H, dt=0.25)
    assert z_next.shape == (7, 4)
    assert H_next.shape == (7, W, 5)
    assert set(out.keys()) == {"V_O2", "e_Z1", "e_CYP", "r_death", "r_prol"}


def test_hepatocyte_exp_euler_boundedness_taylor_and_adversarial_caps() -> None:
    """exp_euler enforces ||z||_inf <= B_z up to dt=250.0, handles dt=1e-9, and respects caps."""
    torch.manual_seed(7)
    model = HepatocyteTANCell(latent_integrator="exp_euler")
    bz = latent_bound_Bz(model)
    assert bz is not None and math.isfinite(bz) and bz > 0.0

    # Verify Taylor fallback branch around dt=1e-9 (x_lam <= 1e-6)
    z_tiny, H_tiny = model.init_state(4)
    u_tiny = torch.tensor([[0.8, 0.2, 0.1, 0.3, 0.5]] * 4, dtype=torch.float32)
    with torch.no_grad():
        z_tiny_next, _, out_tiny = model.forward_step(u_tiny, z_tiny, H_tiny, dt=1e-9)
    assert torch.all(torch.isfinite(z_tiny_next))
    assert float(torch.max(torch.abs(z_tiny_next))) <= bz + 1e-6
    for v in out_tiny.values():
        assert torch.all(torch.isfinite(v))

    # Adversarial alternating [-1e6, 1e6] inputs at extreme dt=250.0
    caps = {
        "V_O2": DEFAULT_V_O2_CAP,
        "e_Z1": DEFAULT_E_Z1_CAP,
        "e_CYP": DEFAULT_E_CYP_CAP,
        "r_death": DEFAULT_R_DEATH_CAP,
        "r_prol": DEFAULT_R_PROL_CAP,
    }
    N = 10
    z, H = model.init_state(N)
    with torch.no_grad():
        for step in range(20):
            sign = 1.0 if step % 2 == 0 else -1.0
            u_adv = torch.full((N, 5), 1.0e6 * sign, dtype=torch.float32)
            z, H, out = model.forward_step(u_adv, z, H, dt=250.0)
            assert torch.all(torch.isfinite(z))
            assert float(torch.max(torch.abs(z))) <= bz + 1e-5
            for name, cap in caps.items():
                val = out[name]
                assert torch.all(torch.isfinite(val))
                assert float(torch.min(val)) >= 0.0
                assert float(torch.max(val)) <= cap + 1e-7

    # Also verify MonotonicDotTAN and MemorylessHepatocyteMLP respect physical caps
    for ablated in (MonotonicDotTAN(), MemorylessHepatocyteMLP()):
        za, Ha = ablated.init_state(6)
        u_big = torch.full((6, 5), 1.0e6, dtype=torch.float32)
        with torch.no_grad():
            za, Ha, out_a = ablated.forward_step(u_big, za, Ha, dt=250.0)
        for name, cap in caps.items():
            assert float(torch.min(out_a[name])) >= 0.0
            assert float(torch.max(out_a[name])) <= cap + 1e-7


@pytest.mark.parametrize("model_name", ["HEPATOCYTE_TAN", "MONOTONIC_DOT_TAN", "MEMORYLESS_MLP"])
def test_hepatocyte_strict_coordinate_blindness_permutation_and_rotation(model_name: str) -> None:
    """Permuting and rotating spatial positions at fixed u_i yields exact permutation-equivariant outputs."""
    torch.manual_seed(13)
    model = build_hepatocyte_model(model_name)
    model.eval()

    rng = np.random.default_rng(42)
    N = 32
    # Construct arbitrary 2D spatial coordinates and rotated/permuted twin
    pos = rng.uniform(-0.8, 0.8, size=(N, 2))
    theta = 1.13
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    perm = rng.permutation(N)
    _pos_transformed = (pos @ rot.T)[perm]  # Coordinate-blind models never consume coordinates

    u_seq = torch.from_numpy(rng.uniform(0.0, 1.2, size=(6, N, 5))).to(dtype=torch.float32)

    z_ref, H_ref = model.init_state(N, u_init=u_seq[0])
    z_perm, H_perm = model.init_state(N, u_init=u_seq[0, perm])
    perm_t = torch.from_numpy(perm).long()

    with torch.no_grad():
        for t in range(6):
            z_ref, H_ref, out_ref = model.forward_step(u_seq[t], z_ref, H_ref, dt=0.25)
            z_perm, H_perm, out_perm = model.forward_step(u_seq[t, perm_t], z_perm, H_perm, dt=0.25)

    torch.testing.assert_close(z_perm, z_ref[perm_t], rtol=1e-6, atol=1e-6)
    for key in out_ref:
        torch.testing.assert_close(out_perm[key], out_ref[key][perm_t], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "schedule_name",
    ["vehicle", "iv_bolus", "iv_infusion", "oral_bolus", "fractionated_mixed"],
)
def test_pbpk_positivity_and_exact_mass_balance_across_schedules(schedule_name: str) -> None:
    """SystemicPBPK preserves C>=0 and <1e-10 relative mass error across all dosing modes."""
    pbpk = SystemicPBPK()
    n_steps = 96
    dt = 0.5
    iv = np.zeros(n_steps, dtype=np.float64)
    oral = np.zeros(n_steps, dtype=np.float64)

    if schedule_name == "iv_bolus":
        iv[0] = 180.0
    elif schedule_name == "iv_infusion":
        iv[:24] = 180.0 / 24.0
    elif schedule_name == "oral_bolus":
        oral[0] = 180.0
    elif schedule_name == "fractionated_mixed":
        for k in range(8):
            if k % 2 == 0:
                iv[k * 12] = 22.5
            else:
                oral[k * 12] = 22.5

    res = pbpk.rollout(dt=dt, n_steps=n_steps, iv_doses=iv, oral_doses=oral)
    for key in ("A_gut", "P_plasma", "P_liver", "P_periph", "M_plasma", "M_liver", "M_periph"):
        arr = res[key]
        assert np.all(np.isfinite(arr))
        assert float(np.min(arr)) >= 0.0

    mb = res["mass_balance"]
    required_mb_keys = (
        "M_in",
        "M_compartments",
        "M_cleared",
        "M_metabolite",
        "abs_mass_error",
        "rel_mass_error",
        "A_gut",
        "parent_mass_total",
        "metabolite_mass_in_body",
        "metabolite_cleared_renal",
        "M_met_generated",
    )
    for k in required_mb_keys:
        assert k in mb and math.isfinite(mb[k])

    if schedule_name == "vehicle":
        assert mb["M_in"] == 0.0
        assert mb["rel_mass_error"] == 0.0
        assert float(np.max(res["rel_mass_error"])) == 0.0
    else:
        assert mb["M_in"] == pytest.approx(180.0, rel=1e-13, abs=1e-13)
        assert mb["rel_mass_error"] < 1e-10
        assert float(np.max(res["rel_mass_error"])) < 1e-10


@pytest.mark.parametrize("dt_extreme", [1e-3, 0.1, 1.0, 10.0, 100.0, 1000.0])
def test_pbpk_extreme_dt_stiffness_positivity_and_eta_hep_modulation(dt_extreme: float) -> None:
    """PBPK M-matrix IMEX remains strictly non-negative and mass-conserving up to dt=1000 h."""
    pbpk = SystemicPBPK()
    res = pbpk.rollout(
        dt=dt_extreme,
        n_steps=5,
        iv_doses=[120.0, 0.0, 60.0, 0.0, 0.0],
        oral_doses=[80.0, 20.0, 0.0, 0.0, 0.0],
        eta_hep=[1.0, 0.6, 0.25, 0.05, 1.4],
    )
    for key in ("A_gut", "P_plasma", "P_liver", "P_periph", "M_plasma", "M_liver", "M_periph"):
        assert np.all(np.isfinite(res[key]))
        assert float(np.min(res[key])) >= 0.0
    assert float(np.max(res["rel_mass_error"])) < 1e-10
    assert res["mass_balance"]["rel_mass_error"] < 1e-10


# ==============================================================================
# Pillar 2: Hexagonal Lobule M-Matrix & Multi-Organ Closed-Loop Tests
# ==============================================================================


def test_lobule_darcy_inward_radial_velocity_and_mask_isolation() -> None:
    """Darcy velocity flows inward from 6 PT vertices to CV sink and vanishes outside mask_hex."""
    cfg = LobuleConfig(G=49)
    geom = compute_lobule_geometry(cfg)

    assert geom.pt_coords.shape == (6, 2)
    assert np.allclose(geom.cv_coord, 0.0)
    assert geom.mean_inward_radial_v > 0.0
    assert geom.peclet_domain_c > 10.0

    # Check explicit interior radial checkpoints (mid-annulus away from PT/CV cores)
    r = np.sqrt(geom.X * geom.X + geom.Y * geom.Y)
    annulus = geom.mask_hex & (r >= 0.20 * geom.R_hex) & (r <= 0.70 * geom.R_hex)
    assert np.any(annulus)
    inward_v = -(geom.vx[annulus] * geom.X[annulus] + geom.vy[annulus] * geom.Y[annulus]) / r[annulus]
    assert float(np.mean(inward_v)) > 0.0
    assert float(np.quantile(inward_v, 0.10)) > 0.0

    # Velocity outside hexagonal lobule is strictly zero
    assert float(np.max(np.abs(geom.vx[~geom.mask_hex]))) == 0.0
    assert float(np.max(np.abs(geom.vy[~geom.mask_hex]))) == 0.0


def test_masked_adr_m_matrix_invariants_no_flux_zero_rhs_and_pe5000() -> None:
    """Verify M-matrix invariants, no-flux exterior decoupling, zero-RHS fast path, and Pe=5000."""
    cfg = LobuleConfig(G=33)
    geom = compute_lobule_geometry(cfg)

    # 1. Zero-RHS fast path
    zeros = np.zeros((cfg.G, cfg.G), dtype=np.float64)
    res_zero = solve_masked_adr_m_matrix(
        f_prev=zeros,
        vx=geom.vx,
        vy=geom.vy,
        D=cfg.D_p,
        kappa=zeros,
        gamma=np.where(geom.mask_cv, cfg.gamma_cv, 0.0),
        f_in=zeros,
        source=zeros,
        mask_hex=geom.mask_hex,
        dt=0.5,
        dx=cfg.dx,
    )
    assert isinstance(res_zero, ADRSolveResult)
    assert res_zero.zero_rhs_fast_path is True
    assert res_zero.converged is True
    assert res_zero.m_matrix_props["is_m_matrix"] is True
    assert float(np.max(np.abs(res_zero.field))) == 0.0

    # 2. Exterior no-flux mask isolation: large exterior values in f_prev / f_in / source stay decoupled
    f_ext = np.where(~geom.mask_hex, 99.0, 0.0)
    src_ext = np.where(~geom.mask_hex, 50.0, 0.0)
    M_ext, b_ext = assemble_masked_adr_m_matrix(
        f_prev=f_ext,
        vx=geom.vx,
        vy=geom.vy,
        D=cfg.D_p,
        kappa=zeros,
        gamma=zeros,
        f_in=f_ext,
        source=src_ext,
        mask_hex=geom.mask_hex,
        dt=0.5,
        dx=cfg.dx,
    )
    props_ext = check_m_matrix_properties(M_ext)
    assert props_ext["is_m_matrix"] is True
    assert props_ext["min_diag"] >= 1.0 - 1e-12
    assert props_ext["max_offdiag"] <= 0.0
    assert props_ext["min_row_margin"] >= 1.0 - 1e-12

    ext_idx = np.flatnonzero(~geom.mask_hex.ravel())
    assert float(np.max(np.abs(b_ext[ext_idx]))) == 0.0
    res_iso = solve_masked_adr_m_matrix(
        f_prev=f_ext,
        vx=geom.vx,
        vy=geom.vy,
        D=cfg.D_p,
        kappa=zeros,
        gamma=zeros,
        f_in=f_ext,
        source=src_ext,
        mask_hex=geom.mask_hex,
        dt=0.5,
        dx=cfg.dx,
    )
    assert float(np.max(np.abs(res_iso.field))) == 0.0

    # 3. High Peclet Pe ~ 5000 positivity & internal CYP metabolite m > m_in=0
    u_char = float(np.mean(geom.v_mag[geom.mask_hex]))
    D_pe5000 = u_char * geom.R_hex / 5000.0
    gamma_p = np.where(geom.mask_pt, cfg.gamma_pt_p, 0.0) + np.where(geom.mask_cv, cfg.gamma_cv, 0.0)
    f_in_p = np.where(geom.mask_pt, 15.0, 0.0)
    kappa_p = np.where(geom.mask_hex & (geom.xi_grid >= 0.5), 0.35, 0.02)

    res_p = solve_masked_adr_m_matrix(
        f_prev=zeros,
        vx=geom.vx,
        vy=geom.vy,
        D=D_pe5000,
        kappa=kappa_p,
        gamma=gamma_p,
        f_in=f_in_p,
        source=zeros,
        mask_hex=geom.mask_hex,
        dt=0.5,
        dx=cfg.dx,
        solver="spsolve",
    )
    assert res_p.converged is True
    assert res_p.m_matrix_props["is_m_matrix"] is True
    assert float(res_p.raw_min) >= -1e-12
    assert float(np.min(res_p.field)) >= 0.0

    # Metabolite solved with m_in = 0 everywhere, driven only by S_m = kappa_p * p^{n+1}
    S_m = np.maximum(kappa_p * res_p.field, 0.0)
    res_m = solve_masked_adr_m_matrix(
        f_prev=zeros,
        vx=geom.vx,
        vy=geom.vy,
        D=D_pe5000,
        kappa=zeros,
        gamma=gamma_p,
        f_in=zeros,
        source=S_m,
        mask_hex=geom.mask_hex,
        dt=0.5,
        dx=cfg.dx,
        solver="bicgstab",
    )
    assert res_m.converged is True
    assert res_m.m_matrix_props["is_m_matrix"] is True
    assert float(np.min(res_m.field)) >= 0.0
    assert float(np.max(res_m.field)) > 0.0  # Not upper-clamped to m_in=0


def test_patankar_biomass_and_xi_zonation_helpers() -> None:
    """Patankar biomass turnover strictly stays in [0, 1] under arbitrary rates and dt."""
    w = np.array([0.0, 0.05, 0.5, 0.99, 1.0], dtype=np.float64)
    rp = np.array([10.0, 0.6, 50.0, 0.6, 100.0], dtype=np.float64)
    rd = np.array([0.0, 20.0, 0.8, 0.0, 0.0], dtype=np.float64)
    for dt in (0.0, 0.25, 10.0, 1000.0):
        w_next = patankar_biomass_step(w, r_prol=rp, r_death=rd, dt=dt)
        assert np.all(np.isfinite(w_next))
        assert float(np.min(w_next)) >= 0.0
        assert float(np.max(w_next)) <= 1.0

    geom = compute_lobule_geometry(LobuleConfig(G=25))
    pts = np.vstack([geom.pt_coords[0] * 0.92, geom.pt_coords[0] * 0.50, np.array([[0.02, 0.01]])])
    xi = compute_porto_central_xi(pts, geom.pt_coords, geom.cv_coord)
    zones = assign_zones_from_xi(xi)
    assert list(zones) == [1, 2, 3]


def test_multiorgan_closed_loop_rollout_bounds_and_r_cons_fault_injection() -> None:
    """MultiOrganLiverPKSimulator couples PBPK/Lobule/Tumor/Cardiac with R_cons == 0 and fault > 0."""
    torch.manual_seed(0)
    cell_model = HepatocyteTANCell()
    cfg = MultiOrganConfig(lobule=LobuleConfig(G=33, n_cells=120, seed=0))
    sim = MultiOrganLiverPKSimulator(cfg=cfg, cell_model=cell_model)

    iv_doses = [0.0] * 12
    iv_doses[0] = 120.0
    oral_doses = [0.0] * 12
    oral_doses[4] = 60.0

    res = sim.rollout(dt=0.5, n_steps=12, iv_doses=iv_doses, oral_doses=oral_doses, equilibrate_steps=4)
    _assert_recursive_finite(res, "multiorgan_rollout")

    assert res["R_cons"] == 0.0
    assert res["pbpk_rel_mass_error"] < 1e-10
    assert res["max_rel_mass_error"] < 1e-10
    assert 0.05 <= res["eta_hep"] <= 1.50
    assert 0.0 <= res["E_tumor"] <= 1.0
    assert res["B_tumor_final"] >= 0.0
    assert 0.0 <= res["R_cardiac"] <= 1.0
    assert 0.0 <= res["V_Z3"] <= 1.0
    assert 0.0 <= res["V_liver"] <= 1.0
    assert res["TI"] >= 0.0

    traj = res["trajectory"]
    assert np.all(traj["eta_hep"] >= 0.05) and np.all(traj["eta_hep"] <= 1.50)
    assert np.all(traj["B_tumor"] >= 0.0)
    assert np.all(traj["b_hERG"] >= 0.0) and np.all(traj["b_hERG"] < 1.0)
    assert float(np.max(traj["Z3_m"])) > 0.0

    # Baseline clean check for standalone audit helper
    valid_ro = {
        "V_O2": np.array([0.002]),
        "e_Z1": np.array([0.5]),
        "e_CYP": np.array([0.5]),
        "r_death": np.array([0.2]),
        "r_prol": np.array([0.3]),
    }
    valid_mb = {"M_in": 100.0, "M_compartments": 50.0, "M_cleared": 25.0, "M_metabolite": 25.0, "rel_mass_error": 1e-14}
    clean_audit = compute_phase3a_conservation_residual(
        readouts=valid_ro,
        pbpk_mass_balance=valid_mb,
        c_grid=np.array([[0.5, 0.2]]),
        p_grid=np.array([[1.0, 0.1]]),
        m_grid=np.array([[2.5, 0.4]]),  # > 0 allowed freely
        B_tumor=np.array([0.8]),
        R_cardiac=np.array([0.25]),
    )
    assert clean_audit["R_cons"] == 0.0

    # Fault-injection checks across all 7 R_cons violation channels
    assert compute_phase3a_conservation_residual(readouts={"V_O2": np.array([np.nan])})["R_cons"] > 0.0
    assert compute_phase3a_conservation_residual(readouts={"r_death": np.array([0.95])})["R_cons"] > 0.0
    assert compute_phase3a_conservation_residual(pbpk_state={"P_plasma": -0.05})["R_cons"] > 0.0
    assert compute_phase3a_conservation_residual(pbpk_mass_balance={"rel_mass_error": 1e-5})["R_cons"] > 0.0
    assert compute_phase3a_conservation_residual(m_grid=np.array([[-0.01, 0.2]]))["R_cons"] > 0.0
    bad_m = sparse.csr_matrix(np.array([[1.0, 0.5], [0.0, 1.0]], dtype=np.float64))  # positive off-diag
    assert compute_phase3a_conservation_residual(M_csr=bad_m)["R_cons"] > 0.0
    assert compute_phase3a_conservation_residual(R_cardiac=np.array([1.2]))["R_cons"] > 0.0


# ==============================================================================
# Pillar 3: Deliverables, Statistical Gates & Finiteness
# ==============================================================================


def test_deliverables_results_phase3a_json_schema_finiteness_and_gates() -> None:
    """Verify strict finiteness and all Exp L1/L2/L3 quantitative gates in results_phase3a.json."""
    data = _load_strict_json(RESULTS_JSON)

    # Top-level gates must exist and all pass
    gates = _first_present(data, ("gates", "acceptance_gates", "summary_gates"), {})
    assert isinstance(gates, dict) and len(gates) > 0, "Missing gates summary in results_phase3a.json"
    if "all_passed" in gates:
        assert gates["all_passed"] is True
    for gk, gv in gates.items():
        if gk.endswith("_pass") or gk.endswith("_passed"):
            assert gv is True, f"Gate {gk} did not pass: {gv!r}"

    # Verify parameter summary metadata
    meta = data.get("metadata", {})
    if "seeds" in meta:
        assert list(meta["seeds"]) == [0, 1, 2, 3, 4, 5]
    pbpk_p = _lookup_nested(
        data,
        (("metadata", "pbpk_params"), ("metadata", "model_summary", "pbpk_params"), ("models", "SystemicPBPK", "params")),
    )
    if pbpk_p is not None:
        assert int(pbpk_p) == 12
    tan_p = _lookup_nested(
        data,
        (
            ("metadata", "hepatocyte_tan_summary", "total_params"),
            ("metadata", "hepatocyte_tan_params"),
            ("metadata", "model_summary", "hepatocyte_tan_params"),
            ("models", "HepatocyteTANCell", "params"),
        ),
    )
    if tan_p is not None:
        assert int(tan_p) == 632

    # --- Exp L1: 3-Zone Specialization & Zone-2 Mid-Lobular Band-Pass Niche ---
    exp_l1 = _first_present(data, ("exp_l1", "exp_L1", "L1"))
    assert isinstance(exp_l1, dict), "Missing exp_l1 section in results_phase3a.json"
    l1_stats = _first_present(exp_l1, ("stats", "statistical_tests", "comparisons"), exp_l1)

    o2_z1_vs_z2 = _lookup_nested(l1_stats, (("o2_Z1_vs_Z2",), ("o2_z1_gt_z2",), ("z1_vs_z2_o2",), ("o2_z1_z2",)))
    o2_z2_vs_z3 = _lookup_nested(l1_stats, (("o2_Z2_vs_Z3",), ("o2_z2_gt_z3",), ("z2_vs_z3_o2",), ("o2_z2_z3",)))
    cyp_z3_vs_z1 = _lookup_nested(l1_stats, (("cyp_Z3_vs_Z1",), ("cyp_z3_gt_z1",), ("z3_vs_z1_cyp",), ("cyp_z3_z1",)))
    ez1_z1_vs_z3 = _lookup_nested(l1_stats, (("ez1_Z1_vs_Z3",), ("ez1_z1_gt_z3",), ("z1_vs_z3_ez1",), ("e_z1_z1_z3",)))
    prol_z2_vs_z1 = _lookup_nested(l1_stats, (("prol_Z2_vs_Z1",), ("prol_z2_gt_z1",), ("z2_vs_z1_prol",), ("r_prol_z2_z1",)))
    prol_z2_vs_z3 = _lookup_nested(l1_stats, (("prol_Z2_vs_Z3",), ("prol_z2_gt_z3",), ("z2_vs_z3_prol",), ("r_prol_z2_z3",)))

    for stat_name, entry in (
        ("O2 Z1>Z2", o2_z1_vs_z2),
        ("O2 Z2>Z3", o2_z2_vs_z3),
        ("CYP Z3>Z1", cyp_z3_vs_z1),
        ("e_Z1 Z1>Z3", ez1_z1_vs_z3),
        ("r_prol Z2>Z1", prol_z2_vs_z1),
        ("r_prol Z2>Z3", prol_z2_vs_z3),
    ):
        assert isinstance(entry, dict), f"Missing Exp L1 stat block: {stat_name}"
        p_val = float(_first_present(entry, ("welch_p", "p_value", "p")))
        assert p_val < 0.01, f"{stat_name} Welch p={p_val} >= 0.01"
        diff_val = _first_present(entry, ("diff", "mean_diff"))
        if diff_val is not None:
            assert float(diff_val) > 0.0, f"{stat_name} diff={diff_val} <= 0"

    # Band-pass superiority vs MonotonicDotTAN and MemorylessHepatocyteMLP
    tan_vs_dot = _lookup_nested(
        l1_stats,
        (
            ("z2_selectivity_TAN_vs_MonotonicDot",),
            ("tan_vs_monotonic_z2_niche",),
            ("tan_vs_dot_z2_selectivity",),
            ("tan_vs_dot",),
            ("bandpass_vs_dot",),
        ),
    )
    tan_vs_mlp = _lookup_nested(
        l1_stats,
        (
            ("z2_selectivity_TAN_vs_MemorylessMLP",),
            ("tan_vs_mlp_z2_niche",),
            ("tan_vs_mlp_z2_selectivity",),
            ("tan_vs_mlp",),
            ("bandpass_vs_mlp",),
        ),
    )
    for cmp_name, entry in (("TAN vs MonotonicDotTAN", tan_vs_dot), ("TAN vs MemorylessMLP", tan_vs_mlp)):
        assert isinstance(entry, dict), f"Missing Exp L1 ablation comparison: {cmp_name}"
        p_val = float(_first_present(entry, ("welch_p", "p_value", "p")))
        assert p_val < 0.01, f"{cmp_name} p={p_val} >= 0.01"
        diff_val = _first_present(entry, ("diff", "mean_diff"))
        if diff_val is not None:
            assert float(diff_val) > 0.0, f"{cmp_name} diff={diff_val} <= 0"

    for rmse_key, cmp_name in (
        ("z2_rmse_TAN_vs_MonotonicDot", "Zone-2 RMSE TAN vs MonotonicDotTAN"),
        ("z2_rmse_TAN_vs_MemorylessMLP", "Zone-2 RMSE TAN vs MemorylessMLP"),
    ):
        rmse_entry = l1_stats.get(rmse_key)
        if rmse_entry is not None:
            assert isinstance(rmse_entry, dict), f"Invalid Exp L1 RMSE block: {cmp_name}"
            diff_val = float(_first_present(rmse_entry, ("diff", "mean_diff")))
            p_val = float(_first_present(rmse_entry, ("welch_p", "p_value", "p")))
            assert diff_val < 0.0, f"{cmp_name} diff={diff_val} >= 0"
            assert p_val < 0.01, f"{cmp_name} p={p_val} >= 0.01"

    # --- Exp L2: Centrilobular DILI vs Dose Fractionation at Identical Total Dose ---
    exp_l2 = _first_present(data, ("exp_l2", "exp_L2", "L2"))
    assert isinstance(exp_l2, dict), "Missing exp_l2 section in results_phase3a.json"

    dose_diff = _lookup_nested(
        exp_l2,
        (
            ("protocol", "dose_abs_diff"),
            ("cumulative_dose_diff",),
            ("dose_match_abs_diff",),
            ("invariants", "dose_match_abs_diff"),
        ),
    )
    if dose_diff is not None:
        assert float(dose_diff) < 1e-12
    else:
        d_bolus = float(
            _lookup_nested(
                exp_l2,
                (
                    ("bolus", "total_dose"),
                    ("arms", "bolus", "total_dose"),
                    ("arms", "bolus", "summary", "total_dose_mg", "mean"),
                ),
            )
        )
        d_metro = float(
            _lookup_nested(
                exp_l2,
                (
                    ("metronomic", "total_dose"),
                    ("arms", "metronomic", "total_dose"),
                    ("arms", "metronomic", "summary", "total_dose_mg", "mean"),
                ),
            )
        )
        assert abs(d_bolus - d_metro) < 1e-12

    l2_stats = _first_present(exp_l2, ("stats", "statistical_tests", "comparisons"), exp_l2)

    z3_vs_z1_bolus = _lookup_nested(
        l2_stats,
        (
            ("bolus_Z3_vs_Z1_viability",),
            ("bolus_z3_lt_z1_viability",),
            ("bolus_z3_vs_z1",),
            ("centrilobular_necrosis",),
        ),
    )
    assert isinstance(z3_vs_z1_bolus, dict), "Missing Exp L2 Bolus Z3 vs Z1 necrosis stats"
    assert float(_first_present(z3_vs_z1_bolus, ("welch_p", "p_value", "p"))) < 0.01
    assert abs(float(_first_present(z3_vs_z1_bolus, ("cohens_d", "cohen_d", "d")))) > 3.0

    hep_prot = _lookup_nested(
        l2_stats,
        (
            ("metro_vs_bolus_Z3_viability",),
            ("metro_gt_bolus_z3_viability",),
            ("z3_viability_metro_vs_bolus",),
            ("hepatic_protection",),
        ),
    )
    assert isinstance(hep_prot, dict), "Missing Exp L2 hepatic protection stats"
    assert float(_first_present(hep_prot, ("welch_p", "p_value", "p"))) < 0.01

    cardiac_safe = _lookup_nested(
        l2_stats,
        (
            ("metro_vs_bolus_peak_R_cardiac",),
            ("metro_vs_bolus_R_cardiac",),
            ("metro_lt_bolus_cardiac",),
            ("cardiac_risk_metro_vs_bolus",),
            ("cardiac_safety",),
        ),
    )
    assert isinstance(cardiac_safe, dict), "Missing Exp L2 cardiac safety stats"
    assert float(_first_present(cardiac_safe, ("welch_p", "p_value", "p"))) < 0.01
    if "metro_vs_bolus_R_cardiac" in l2_stats:
        assert float(_first_present(l2_stats["metro_vs_bolus_R_cardiac"], ("welch_p", "p_value", "p"))) < 0.01

    ti_cmp = _lookup_nested(
        l2_stats,
        (
            ("metro_vs_bolus_TI",),
            ("ti_metro_gt_bolus",),
            ("ti_gain",),
            ("therapeutic_index",),
        ),
    )
    assert isinstance(ti_cmp, dict), "Missing Exp L2 TI comparison stats"
    assert float(_first_present(ti_cmp, ("welch_p", "p_value", "p"))) < 0.01
    assert abs(float(_first_present(ti_cmp, ("cohens_d", "cohen_d", "d")))) > 3.0

    ti_gain_val = _lookup_nested(
        exp_l2,
        (
            ("TI_gain", "mean"),
            ("ti_gain_mean",),
            ("ti_gain_frac",),
            ("stats", "ti_metro_gt_bolus", "relative_gain"),
            ("stats", "ti_gain", "relative_gain"),
        ),
    )
    assert ti_gain_val is not None and float(ti_gain_val) >= 0.25

    l2_inv = _first_present(exp_l2, ("invariants",), exp_l2)
    assert float(_first_present(l2_inv, ("max_pbpk_rel_mass_error", "pbpk_rel_mass_error_max"))) < 1e-10
    assert float(_first_present(l2_inv, ("R_cons_max", "max_R_cons"))) == 0.0

    # --- Exp L3: Mass Balance, Stiffness/Pe Positivity, R_cons & CPU Scaling ---
    exp_l3 = _first_present(data, ("exp_l3", "exp_L3", "L3"))
    assert isinstance(exp_l3, dict), "Missing exp_l3 section in results_phase3a.json"

    schedules = _first_present(exp_l3, ("pbpk_schedules", "schedules", "mass_balance_schedules"))
    assert isinstance(schedules, (dict, list)) and len(schedules) >= 4
    sched_rows = list(schedules.values()) if isinstance(schedules, dict) else list(schedules)
    for row in sched_rows:
        assert float(_first_present(row, ("rel_mass_error", "max_rel_mass_error"))) < 1e-10
        assert float(_first_present(row, ("min_conc", "min_concentration"), 0.0)) >= 0.0

    dt_rows = _first_present(exp_l3, ("pbpk_extreme_dt_stiffness", "extreme_dt_positivity", "dt_stiffness", "extreme_dt"))
    assert isinstance(dt_rows, (dict, list)) and len(dt_rows) >= 4
    for row in (dt_rows.values() if isinstance(dt_rows, dict) else dt_rows):
        assert float(_first_present(row, ("rel_mass_error", "max_rel_mass_error"))) < 1e-10
        assert float(_first_present(row, ("min_conc", "min_concentration"), 0.0)) >= 0.0
        if "nonnegative" in row:
            assert row["nonnegative"] is True

    pe_rows = _first_present(exp_l3, ("lobule_peclet_audit", "high_pe_adr", "peclet_positivity", "lobule_pe"))
    assert isinstance(pe_rows, (dict, list)) and len(pe_rows) >= 3
    for row in (pe_rows.values() if isinstance(pe_rows, dict) else pe_rows):
        assert _first_present(row, ("is_m_matrix_all", "is_m_matrix")) is True
        assert float(_first_present(row, ("min_field_value", "min_field", "min_val", "raw_min"))) >= -1e-12

    audit_l3 = _first_present(
        exp_l3,
        ("anti_hacking_fault_injection", "anti_hacking", "audit", "invariants"),
        exp_l3,
    )
    r_cons_valid = _first_present(audit_l3, ("R_cons_valid_max", "R_cons_max", "R_cons_valid"))
    if r_cons_valid is None:
        r_cons_valid = _lookup_nested(
            data,
            (
                ("exp_l3", "exp_euler_dt250_audit", "R_cons"),
                ("exp_l2", "R_cons_max"),
                ("exp_l1", "R_cons_max"),
            ),
        )
    assert r_cons_valid is not None and float(r_cons_valid) == 0.0

    r_cons_fault = _first_present(audit_l3, ("R_cons_fault", "R_cons_fault_injected", "R_cons_tampered"))
    assert r_cons_fault is not None and float(r_cons_fault) > 0.0
    if "detected" in audit_l3:
        assert audit_l3["detected"] is True

    if "max_pbpk_schedule_rel_mass_error" in exp_l3:
        assert float(exp_l3["max_pbpk_schedule_rel_mass_error"]) < 1e-10

    coord_err = _first_present(audit_l3, ("coord_perm_max_err",))
    if coord_err is None:
        coord_err = _lookup_nested(exp_l3, (("coordinate_permutation_invariance", "max_abs_diff"),))
    if coord_err is not None:
        assert float(coord_err) < 1e-6

    cpu_raw = _first_present(exp_l3, ("cpu_scaling", "cpu_benchmark", "throughput"))
    if isinstance(cpu_raw, dict):
        cpu_bench = cpu_raw.get("benchmarks")
        if "scaling_exponent_alpha" in cpu_raw:
            assert math.isfinite(float(cpu_raw["scaling_exponent_alpha"]))
    else:
        cpu_bench = cpu_raw
    assert isinstance(cpu_bench, list) and len(cpu_bench) >= 4
    counts_seen = {int(_first_present(r, ("n_cells", "N"))) for r in cpu_bench}
    for n_req in (250, 500, 1000, 2000, 4000):
        assert n_req in counts_seen
    for r in cpu_bench:
        assert float(_first_present(r, ("step_ms", "ms_per_step"))) > 0.0
        assert float(_first_present(r, ("cell_steps_per_sec", "throughput"))) > 0.0


def test_deliverables_figure_and_report_hygiene() -> None:
    """Verify fig_phase3a_liver_pk.png (RGB/RGBA, >800 px) and PHASE3A_LIVER_PK_REPORT.md."""
    assert FIGURE_PNG.exists(), f"Missing figure: {FIGURE_PNG}"
    assert FIGURE_PNG.stat().st_size > 20_000
    with Image.open(FIGURE_PNG) as img:
        img.verify()
    with Image.open(FIGURE_PNG) as img:
        assert img.format == "PNG"
        assert img.mode in ("RGB", "RGBA")
        w, h = img.size
        assert w > 800 and h > 800, f"Figure dimensions must be >800x800, got {w}x{h}"

    assert REPORT_MD.exists(), f"Missing report: {REPORT_MD}"
    report_text = REPORT_MD.read_text(encoding="utf-8")
    assert len(report_text.strip()) > 400
    for token in ("SystemicPBPK", "HepatocyteTANCell", "632", "Exp L1", "Exp L2", "Exp L3"):
        assert token in report_text, f"Missing expected section/token {token!r} in report"

    _assert_no_abs_windows_user_paths(RESULTS_JSON.read_text(encoding="utf-8"), "results_phase3a.json")
    _assert_no_abs_windows_user_paths(report_text, "PHASE3A_LIVER_PK_REPORT.md")


# ==============================================================================
# Pillar 4: Workspace Isolation & Path Purity Audit
# ==============================================================================


def test_isolation_path_purity_bytecode_and_readonly_audit() -> None:
    """Verify zero Windows path leaks, `-B` bytecode isolation, and intact read-only files."""
    # 1. Path purity across Phase 3a .py, .json, and .md files
    for py_path in sorted(PHASE3A_DIR.glob("*.py")):
        _assert_no_abs_windows_user_paths(
            py_path.read_text(encoding="utf-8"),
            f"research_phase3a_liver_pk/{py_path.name}",
        )
    for txt_path in (RESULTS_JSON, REPORT_MD):
        if txt_path.exists():
            _assert_no_abs_windows_user_paths(
                txt_path.read_text(encoding="utf-8"),
                f"research_phase3a_liver_pk/{txt_path.name}",
            )

    # 2. Subprocess `-B` import smoke check must create/leave zero .pyc in
    #    both `src/tan_tissue/__pycache__/` and `research_phase3a_liver_pk/__pycache__/`.
    watched_pycaches = {
        "src/tan_tissue/__pycache__": SRC_DIR / "tan_tissue" / "__pycache__",
        "research_phase3a_liver_pk/__pycache__": PHASE3A_DIR / "__pycache__",
    }
    phase3a_pycache = watched_pycaches["research_phase3a_liver_pk/__pycache__"]
    assert not phase3a_pycache.exists(), (
        f"Unexpected __pycache__ residue in research_phase3a_liver_pk/: "
        f"{list(phase3a_pycache.glob('*'))}"
    )
    before_pyc = {
        label: (
            {p.name: p.stat().st_mtime_ns for p in pycache_dir.glob("*.pyc")}
            if pycache_dir.exists()
            else {}
        )
        for label, pycache_dir in watched_pycaches.items()
    }
    before_readonly_digests = {
        rel_path: hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()[:16]
        for rel_path in READONLY_SOURCE_SHA256_PREFIXES
        if (REPO_ROOT / rel_path).exists()
    }
    smoke_code = (
        "import sys; sys.path.insert(0, '.'); "
        "from research_phase3a_liver_pk import SystemicPBPK, HepatocyteTANCell, MultiOrganLiverPKSimulator; "
        "p = SystemicPBPK(); m = HepatocyteTANCell(); "
        "assert sum(x.numel() for x in m.parameters() if x.requires_grad) == 632; "
        "assert sum(x.numel() for x in p.parameters() if x.requires_grad) == 12"
    )
    proc_smoke = subprocess.run(
        [sys.executable, "-B", "-c", smoke_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_smoke.returncode == 0, (
        f"Smoke import failed (rc={proc_smoke.returncode}):\n"
        f"STDOUT:\n{proc_smoke.stdout}\nSTDERR:\n{proc_smoke.stderr}"
    )
    after_pyc = {
        label: (
            {p.name: p.stat().st_mtime_ns for p in pycache_dir.glob("*.pyc")}
            if pycache_dir.exists()
            else {}
        )
        for label, pycache_dir in watched_pycaches.items()
    }
    for label, pycache_dir in watched_pycaches.items():
        assert after_pyc[label] == before_pyc[label], (
            f"Subprocess wrote bytecode to {label}: {before_pyc[label]} -> {after_pyc[label]}"
        )
    assert not phase3a_pycache.exists(), (
        f"Subprocess created __pycache__ residue in research_phase3a_liver_pk/: "
        f"{list(phase3a_pycache.glob('*'))}"
    )

    # 3. Verify read-only files exist and were not modified during smoke execution
    drifted: List[str] = []
    for rel_path in READONLY_SOURCE_SHA256_PREFIXES:
        full_path = REPO_ROOT / rel_path
        assert full_path.exists() and full_path.stat().st_size > 0, (
            f"Read-only file missing or empty: {rel_path}"
        )
        actual_prefix = hashlib.sha256(full_path.read_bytes()).hexdigest()[:16]
        before_prefix = before_readonly_digests.get(rel_path)
        if before_prefix is not None and actual_prefix != before_prefix:
            drifted.append(f"{rel_path} ({before_prefix} -> {actual_prefix})")
    assert not drifted, f"Read-only files were modified: {drifted}"
