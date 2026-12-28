#!/usr/bin/env python3
"""Quickstart 2D Spheroid Simulation with 578-Param Physics-Locked M3TANCell.

Runs a compact 8-step HardDiscreteSimulator rollout (120 cells on a 48x48 grid),
evaluates the O(N) TriModalTrustMonitor, and verifies R_cons == 0.0 and PDE box bounds.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True

import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _path in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np

from tan_tissue.config import SimConfig
from tan_tissue.hard_rollout import HardDiscreteSimulator, extract_m3_numpy_weights
from tan_tissue.models import M3TANCell, count_parameters
from tan_tissue.trust_diagnostics import TriModalTrustMonitor


def main() -> None:
    t0 = time.perf_counter()

    cfg = SimConfig(L=1.2, G=48, M_mech=5)
    model = M3TANCell(cfg, latent_integrator="exp_euler", lambda_max=4.0)
    n_params = count_parameters(model)
    assert n_params == 578, f"Expected 578 trainable params for M3TANCell, got {n_params}"

    weights = extract_m3_numpy_weights(model)
    sim = HardDiscreteSimulator(cfg, weights, max_cells=512)
    sim.init_disk(n_cells=120, radius=0.35, seed=0)

    monitor = TriModalTrustMonitor()
    active0 = sim.get_active_slice()
    u0 = active0["H"][:, -1, :]
    rng_ref = np.random.default_rng(0)
    u_phys = rng_ref.uniform(
        low=[0.05, 0.0, 0.0, 0.0],
        high=[1.0, 0.25, 1.5, 2.0],
        size=(48, 4),
    )
    u_ref = np.vstack([u0[:32], u_phys])
    z_ref = np.zeros((len(u_ref), cfg.d_z), dtype=np.float64)
    H_ref = np.repeat(u_ref[:, None, :], model.window_size, axis=1)
    monitor.fit_reference(
        u_ref,
        model_or_weights=weights,
        z=z_ref,
        H=H_ref,
        dt=cfg.dt,
    )

    c_ext = 1.0
    p_ext = 0.0
    n_steps = 8
    max_r_cons = 0.0
    last_report = None

    for _ in range(n_steps):
        stats = sim.step(c_ext=c_ext, p_ext=p_ext)
        active = sim.get_active_slice()
        report = monitor.evaluate_step(
            V_max=stats["V_max"],
            r_prol=stats["r_prol"],
            r_death=stats["r_death"],
            c_grid=sim.c_grid,
            p_grid=sim.p_grid,
            c_max_bound=c_ext,
            p_max_bound=p_ext,
            u=active["H"][:, -1, :],
            z=active["z"],
            H=active["H"],
            model_or_weights=weights,
            dt=cfg.dt,
        )
        assert report.R_cons == 0.0, f"Conservation residual breached: {report.R_cons}"
        assert np.all(np.isfinite(sim.c_grid)) and np.all(np.isfinite(sim.p_grid))
        assert float(np.min(sim.c_grid)) >= 0.0 and float(np.max(sim.c_grid)) <= c_ext + 1e-9
        assert float(np.min(sim.p_grid)) >= 0.0 and float(np.max(sim.p_grid)) <= p_ext + 1e-9
        max_r_cons = max(max_r_cons, float(report.R_cons))
        last_report = report

    elapsed = time.perf_counter() - t0
    active_end = sim.get_active_slice()
    m_alive = float(np.sum(active_end["w"]))
    c_min = float(np.min(sim.c_grid))
    c_max = float(np.max(sim.c_grid))
    p_min = float(np.min(sim.p_grid))
    p_max = float(np.max(sim.p_grid))

    assert last_report is not None and max_r_cons == 0.0

    print("=== TAN-Cell 01: Quickstart 2D Spheroid ===")
    print(f"Model         : M3TANCell ({n_params} params, {n_params * 4} B FP32, exp_euler)")
    print(f"Domain        : L={cfg.L}, G={cfg.G}x{cfg.G}, M_mech={cfg.M_mech}, steps={n_steps}")
    print(f"Active cells  : {sim.n_active} (viable biomass={m_alive:.3f})")
    print(f"Oxygen box    : [{c_min:.6f}, {c_max:.6f}] <= c_ext={c_ext:.1f}")
    print(f"Drug box      : [{p_min:.6f}, {p_max:.6f}] <= p_ext={p_ext:.1f}")
    print(
        f"Trust monitor : R_cons={max_r_cons:.1f} | D_OOD={last_report.D_OOD:.4f} | "
        f"B_z={last_report.B_z:.4f} | trusted={last_report.trusted}"
    )
    print(f"Elapsed       : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
