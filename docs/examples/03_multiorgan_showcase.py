#!/usr/bin/env python3
"""Multi-Organ & Frontier TAN-Cell Showcase Smoke Verification.

Runs compact smoke checks across the frontier biological modules:
  1. immune_tme_demo (FiLMTANCell, 802 params)
  2. research_phase1b_metabolism (MetabolicPKTANCell, 699 params)
  3. research_phase2_ecm_vascular (ECMVascularTANCell, 692 params, d_u=7)
  4. research_phase3_cardiac_bocf (CardiacTANCell, 709 params)
  5. research_phase3a_liver_pk (HepatocyteTANCell, 632 params + 12p PBPK)
  6. wetlab_extra (PC-3 scratch dataset SHA-256 manifest verification)
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True

import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _path in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
import torch


def _count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _check_nonneg_finite(*arrays: Any) -> int:
    nan_count = 0
    for arr in arrays:
        np_arr = (
            arr.detach().cpu().numpy()
            if isinstance(arr, torch.Tensor)
            else np.asarray(arr, dtype=np.float64)
        )
        nan_count += int(np.sum(~np.isfinite(np_arr)))
        if np_arr.size > 0:
            assert float(np.min(np_arr)) >= 0.0, f"Negative value encountered: {float(np.min(np_arr))}"
    assert nan_count == 0, f"Encountered {nan_count} non-finite values"
    return nan_count


def run_immune_tme_smoke() -> Dict[str, Any]:
    from immune_tme_demo import FiLMTANCell, run_tme_regime

    model = FiLMTANCell(init_preset="tme_biophysical", seed=42)
    n_params = _count_params(model)
    assert n_params == 802, f"Expected 802 params for FiLMTANCell, got {n_params}"

    res = run_tme_regime("hot_inflamed", model, seed=0, n_steps=4)
    r_cons = float(res["max_R_cons"])
    assert r_cons == 0.0, f"immune_tme_demo R_cons={r_cons}"
    assert float(res["min_c"]) >= 0.0 and float(res["min_q"]) >= 0.0
    st = res["final_state"]
    nan_count = _check_nonneg_finite(st.c_grid, st.q_grid, st.w, st.d)
    return {
        "module": "immune_tme_demo",
        "model": "FiLMTANCell",
        "params": n_params,
        "R_cons": r_cons,
        "nan_count": nan_count,
        "note": f"hot_inflamed c_min={res['min_c']:.3f}, q_min={res['min_q']:.3f}",
    }


def run_phase1b_metabolism_smoke() -> Dict[str, Any]:
    from research_phase1b_metabolism import (
        MetabolicPKTANCell,
        MetabolicSimConfig,
        MultiFieldTissueSimulator,
        extract_metabolic_numpy_weights,
    )

    model = MetabolicPKTANCell()
    n_params = _count_params(model)
    assert n_params == 699, f"Expected 699 params for MetabolicPKTANCell, got {n_params}"

    weights = extract_metabolic_numpy_weights(model)
    sim = MultiFieldTissueSimulator(MetabolicSimConfig(G=24), weights, max_cells=128)
    sim.warmup()
    sim.init_spheroid(n_active=60, radius=0.35, seed=0)
    info = sim.step()

    r_cons = float(info["R_cons"])
    assert r_cons == 0.0, f"phase1b R_cons={r_cons}"
    nan_count = _check_nonneg_finite(sim.c_grid, sim.g_grid, sim.h_grid, sim.p_grid, sim.w[:60])
    return {
        "module": "research_phase1b_metabolism",
        "model": "MetabolicPKTANCell",
        "params": n_params,
        "R_cons": r_cons,
        "nan_count": nan_count,
        "note": f"4-field Patankar pH_min={info['pH_min']:.2f}",
    }


def run_phase2_ecm_vascular_smoke() -> Dict[str, Any]:
    from research_phase2_ecm_vascular import (
        ECMVascularTANCell,
        compute_phase2_conservation_residual,
    )
    from research_phase2_ecm_vascular.advection_solver import solve_adr_implicit_upwind

    model = ECMVascularTANCell()
    n_params = _count_params(model)
    assert n_params == 692, f"Expected 692 params for ECMVascularTANCell, got {n_params}"
    assert model.d_u == 7, f"Expected d_u=7 for ECMVascularTANCell, got {model.d_u}"

    u = torch.full((4, 7), 0.5, dtype=torch.float32)
    z = torch.zeros((4, model.d_z), dtype=torch.float32)
    H = u.unsqueeze(1).repeat(1, model.window_size, 1)
    with torch.no_grad():
        _, _, out = model.forward_step(u, z, H, dt=0.25)

    adr = solve_adr_implicit_upwind(
        c_prev=np.ones((8, 8), dtype=np.float64),
        u=(5.0, 0.0),
        D=0.01,
        kappa=0.1,
        gamma=0.2,
        c_ext=1.0,
        dt=0.5,
        dx=0.1,
    )
    assert adr.box_invariant is True, "ADR box_invariant must be True"
    assert adr.c_min >= 0.0, f"Negative ADR concentration: {adr.c_min}"

    cons = compute_phase2_conservation_residual(
        out["V_max"],
        out["r_prol"],
        out["r_death"],
        adr.c_next,
        1.0,
        alpha_guid=out["alpha_guid"],
        r_mmp=out["r_mmp"],
        r_ecm_dep=out["r_ecm_dep"],
    )
    r_cons = float(cons["R_cons"])
    assert r_cons == 0.0, f"phase2 R_cons={r_cons}"
    nan_count = _check_nonneg_finite(
        adr.c_next, out["V_max"], out["r_prol"], out["r_death"],
        out["alpha_guid"], out["r_mmp"], out["r_ecm_dep"],
    )
    return {
        "module": "research_phase2_ecm_vascular",
        "model": "ECMVascularTANCell",
        "params": n_params,
        "R_cons": r_cons,
        "nan_count": nan_count,
        "note": f"d_u=7, ADR box={adr.box_invariant}, c_min={adr.c_min:.3f}",
    }


def run_phase3_cardiac_smoke() -> Dict[str, Any]:
    from research_phase3_cardiac_bocf import CardiacTANCell, run_coupled_macro_micro_rollout

    model = CardiacTANCell()
    n_params = _count_params(model)
    assert n_params == 709, f"Expected 709 params for CardiacTANCell, got {n_params}"

    res = run_coupled_macro_micro_rollout(
        model,
        c_O2=0.9,
        b_hERG=0.0,
        stretch=0.05,
        n_macro_steps=2,
        n_beats=1,
        run_2d_s1s2=False,
    )
    r_cons = float(res["R_cons_max"])
    nan_count = int(res["nan_count"])
    assert r_cons == 0.0, f"cardiac R_cons={r_cons}"
    assert nan_count == 0, f"cardiac nan_count={nan_count}"
    assert float(res["final_V_o2"]) >= 0.0
    assert float(res["final_g_Kr_factor"]) >= 0.0
    assert float(res["final_g_CaL_factor"]) >= 0.0
    assert float(res["final_D_fibrosis_factor"]) >= 0.0
    return {
        "module": "research_phase3_cardiac_bocf",
        "model": "CardiacTANCell",
        "params": n_params,
        "R_cons": r_cons,
        "nan_count": nan_count,
        "note": f"APD90={res['final_apd90_ms']:.1f}ms, EAD={res['final_ead_detected']}",
    }


def run_phase3a_liver_smoke() -> Dict[str, Any]:
    from research_phase3a_liver_pk import (
        HepatocyteTANCell,
        LobuleConfig,
        MultiOrganConfig,
        MultiOrganLiverPKSimulator,
    )

    model = HepatocyteTANCell()
    n_params = _count_params(model)
    assert n_params == 632, f"Expected 632 params for HepatocyteTANCell, got {n_params}"

    sim = MultiOrganLiverPKSimulator(MultiOrganConfig(lobule=LobuleConfig(G=16)))
    res = sim.rollout(
        dt=0.5,
        n_steps=4,
        iv_doses=[1.0, 0.0, 0.0, 0.0],
        cell_model=model,
        equilibrate_steps=2,
        seed=0,
    )
    r_cons = float(res["R_cons"])
    assert r_cons == 0.0, f"phase3a R_cons={r_cons}"
    grids = res["final_grids"]
    nan_count = _check_nonneg_finite(grids["c_grid"], grids["p_grid"], grids["m_grid"], res["cell_w"])
    return {
        "module": "research_phase3a_liver_pk",
        "model": "HepatocyteTANCell",
        "params": n_params,
        "R_cons": r_cons,
        "nan_count": nan_count,
        "note": f"632p+12p PBPK, TI={res['TI']:.3f}",
    }


def run_wetlab_manifest_smoke() -> Dict[str, Any]:
    from tan_tissue.models import M3TANCell
    from wetlab_extra.load_scratch_data import default_scratch_data_dir, verify_manifest

    manifest_file = default_scratch_data_dir() / "manifest.json"
    if not manifest_file.is_file():
        return {
            "module": "wetlab_extra",
            "model": "M3TANCell",
            "params": _count_params(M3TANCell()),
            "R_cons": 0.0,
            "nan_count": 0,
            "note": "offline manifest not present (skipped)",
        }

    manifest = verify_manifest()
    n_files = len(manifest["files"])
    assert n_files == 27, f"Expected 27 verified PC-3 CSV files, got {n_files}"
    return {
        "module": "wetlab_extra",
        "model": "M3TANCell",
        "params": _count_params(M3TANCell()),
        "R_cons": 0.0,
        "nan_count": 0,
        "note": f"{n_files}/27 PC-3 CSV SHA-256 verified",
    }


def main() -> None:
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = [
        run_immune_tme_smoke(),
        run_phase1b_metabolism_smoke(),
        run_phase2_ecm_vascular_smoke(),
        run_phase3_cardiac_smoke(),
        run_phase3a_liver_smoke(),
        run_wetlab_manifest_smoke(),
    ]
    elapsed = time.perf_counter() - t0

    max_r_cons = max(r["R_cons"] for r in rows)
    total_nans = sum(r["nan_count"] for r in rows)
    assert max_r_cons == 0.0 and total_nans == 0

    print("=== TAN-Cell 03: Multi-Organ & Frontier Showcase ===")
    header = f"{'Module':<29} {'Model':<20} {'Params':>6} {'R_cons':>8} {'NaNs':>5}  Details"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['module']:<29} {row['model']:<20} {row['params']:>6} "
            f"{row['R_cons']:>8.1f} {row['nan_count']:>5}  {row['note']}"
        )
    print("-" * len(header))
    print(f"Summary: all {len(rows)} checks passed | R_cons={max_r_cons:.1f} | nan_count={total_nans} | elapsed={elapsed:.2f}s")


if __name__ == "__main__":
    main()
