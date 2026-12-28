"""Unified Hard-Discrete tissue rollout adapter reusing read-only Numba kernels."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional, Tuple, Union

# Guard Windows OpenMP dual-runtime clash before importing numba/torch
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from tan_tissue.config import SimConfig
from tan_tissue.hard_rollout import (
    GOLDEN_ANGLE_INV,
    HardDiscreteSimulator,
    _biomass_and_debris_only_par,
    _biomass_and_debris_only_seq,
    _build_cell_list_seq,
    _cic_gather_stage1_par,
    _cic_gather_stage1_seq,
    _cic_splat_fields_seq,
    _compute_forces_and_rho_loc_par,
    _compute_forces_and_rho_loc_seq,
    _compute_grid_grad_par,
    _compute_grid_grad_seq,
    _pde_prepare_bath_par,
    _pde_rb_sweep_both_par,
    _pde_set_dirichlet_and_rhs_par,
    _pde_solve_all_seq,
    _position_and_biomass_par,
    _position_and_biomass_seq,
    _position_step_only_par,
    _position_step_only_seq,
    extract_m3_numpy_weights,
)
from tan_tissue.models import (
    M0MarkovMLP,
    M1OverparamMLP,
    M2NoMetricTAN,
    M3TANCell,
)
from tan_tissue.soft_sim import SoftState

from benchmarks_sota.baselines import BenchmarkModelAdapter


class GenericHardTissueRollout:
    """O(N) Hard-Discrete Tissue Rollout dispatching Stage 2 to BenchmarkModelAdapter.step_numpy."""

    def __init__(
        self,
        cfg: SimConfig,
        model_adapter: BenchmarkModelAdapter,
        max_cells: Optional[int] = None,
        auto_capacity: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else SimConfig(M_mech=5)
        self.model_adapter = model_adapter
        self.window_size = int(getattr(model_adapter, "window_size", getattr(self.cfg, "W", 5)))
        if auto_capacity is None:
            self._auto_capacity = max_cells is None
        else:
            self._auto_capacity = bool(auto_capacity)

        cap = 20000 if max_cells is None else int(max_cells)
        if cap < 1:
            raise ValueError(f"max_cells must be >= 1, got {cap}")

        self._allocate_buffers(cap)
        self.n_active = 0
        self.t = 0.0
        self.slot_overflow_count = 0
        self.last_stats: Dict[str, Any] = {
            "V_max": np.zeros((0,), dtype=np.float64),
            "r_prol": np.zeros((0,), dtype=np.float64),
            "r_death": np.zeros((0,), dtype=np.float64),
            "chi": np.zeros((0,), dtype=np.float64),
            "neg_vmax_frac": 0.0,
            "z_max_abs": 0.0,
            "slot_overflow_count": 0,
            "n_divisions": 0,
            "n_active": 0,
            "t": 0.0,
        }

    def _allocate_buffers(self, max_cells: int) -> None:
        self.max_cells = int(max_cells)
        cfg = self.cfg
        W = self.window_size
        G = int(cfg.G)

        self.x = np.zeros((max_cells, 2), dtype=np.float64)
        self.z = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self.H = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self.w = np.zeros((max_cells,), dtype=np.float64)
        self.d = np.zeros((max_cells,), dtype=np.float64)
        self.c_grid = np.full((G, G), cfg.c_ext_norm, dtype=np.float64)
        self.p_grid = np.zeros((G, G), dtype=np.float64)

        self._m_buf = np.zeros((max_cells,), dtype=np.float64)
        self._F_mech_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._rho_loc_buf = np.zeros((max_cells,), dtype=np.float64)
        self._u_buf = np.zeros((max_cells, cfg.d_u), dtype=np.float64)
        self._grad_c_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._z_next_buf = np.zeros((max_cells, cfg.d_z), dtype=np.float64)
        self._H_next_buf = np.zeros((max_cells, W, cfg.d_u), dtype=np.float64)
        self._V_max_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_prol_buf = np.zeros((max_cells,), dtype=np.float64)
        self._r_death_buf = np.zeros((max_cells,), dtype=np.float64)
        self._chi_buf = np.zeros((max_cells,), dtype=np.float64)
        self._x_sub_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._x_post_buf = np.zeros((max_cells, 2), dtype=np.float64)
        self._w_pre_buf = np.zeros((max_cells,), dtype=np.float64)
        self._d_next_buf = np.zeros((max_cells,), dtype=np.float64)

        self._h_bin = float(cfg.r_cut)
        self._n_bins_x = max(1, int(math.ceil((2.0 * cfg.L) / self._h_bin)))
        n_bins = self._n_bins_x * self._n_bins_x
        self._cell_bin = np.zeros((max_cells,), dtype=np.int32)
        self._sorted_idx = np.zeros((max_cells,), dtype=np.int32)
        self._bin_counts = np.zeros((n_bins,), dtype=np.int32)
        self._bin_offsets = np.zeros((n_bins + 1,), dtype=np.int32)
        self._bin_cursor = np.zeros((n_bins,), dtype=np.int32)

        self._grad_x_grid = np.zeros((G, G), dtype=np.float64)
        self._grad_y_grid = np.zeros((G, G), dtype=np.float64)
        self._rho_m_grid = np.zeros((G, G), dtype=np.float64)
        self._gamma_bath_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_c_grid = np.zeros((G, G), dtype=np.float64)
        self._kappa_p_grid = np.zeros((G, G), dtype=np.float64)
        self._s_c_neg_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_c_grid = np.zeros((G, G), dtype=np.float64)
        self._rhs_p_grid = np.zeros((G, G), dtype=np.float64)

    def _ensure_capacity(self, required: int) -> None:
        if required <= self.max_cells:
            return
        if self._auto_capacity:
            new_cap = max(required, int(1.25 * required))
            self._allocate_buffers(new_cap)
        else:
            raise ValueError(
                f"Required active cells ({required}) exceeds max_cells={self.max_cells}."
            )

    @staticmethod
    def _to_np(arr: Any, dtype: Any = np.float64) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy().astype(dtype, copy=True)
        return np.asarray(arr, dtype=dtype)

    def initialize_state(
        self,
        x: Any,
        z: Any,
        H: Any,
        w: Any,
        d: Any,
        c_grid: Any = None,
        p_grid: Any = None,
        t: float = 0.0,
        c_ext: Optional[float] = None,
        p_ext: float = 0.0,
    ) -> None:
        """Load initial active cells (m_i >= 1e-3) from SoftState or dense arrays."""
        x_np = self._to_np(x, np.float64)
        z_np = self._to_np(z, np.float64)
        H_np = self._to_np(H, np.float64)
        w_np = self._to_np(w, np.float64)
        d_np = self._to_np(d, np.float64)

        m_np = np.clip(w_np + d_np, 0.0, 1.0)
        active = m_np >= 1e-3
        n_act = int(np.sum(active))
        self._ensure_capacity(n_act)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)

        if n_act > 0:
            self.x[:n_act] = x_np[active]
            self.z[:n_act] = z_np[active]
            self.H[:n_act] = H_np[active]
            self.w[:n_act] = w_np[active]
            self.d[:n_act] = d_np[active]

        if c_grid is not None:
            self.c_grid[:, :] = self._to_np(c_grid, np.float64)
        else:
            c0 = self.cfg.c_ext_norm if c_ext is None else float(c_ext)
            self.c_grid.fill(c0)
        if p_grid is not None:
            self.p_grid[:, :] = self._to_np(p_grid, np.float64)
        else:
            self.p_grid.fill(float(p_ext))

        self.n_active = n_act
        self.t = float(t)
        self.slot_overflow_count = 0
        self.last_stats = {
            "V_max": np.zeros((n_act,), dtype=np.float64),
            "r_prol": np.zeros((n_act,), dtype=np.float64),
            "r_death": np.zeros((n_act,), dtype=np.float64),
            "chi": np.zeros((n_act,), dtype=np.float64),
            "neg_vmax_frac": 0.0,
            "z_max_abs": float(np.max(np.abs(self.z[:n_act]))) if n_act > 0 else 0.0,
            "slot_overflow_count": 0,
            "n_divisions": 0,
            "n_active": n_act,
            "t": self.t,
        }

    set_state = initialize_state

    def init_from_soft_state(self, state: Any) -> None:
        """Initialize rollout simulator cleanly from a SoftState instance."""
        self.initialize_state(
            x=state.x,
            z=state.z,
            H=state.H,
            w=state.w,
            d=state.d,
            c_grid=state.c_grid,
            p_grid=state.p_grid,
            t=float(state.t),
        )

    def init_disk(
        self,
        n_cells: int,
        radius: float,
        seed: int = 0,
        w0: float = 0.65,
        c_ext: Optional[float] = None,
        p_ext: float = 0.0,
    ) -> None:
        """Initialize `n_cells` in a 2D Vogel golden-angle disk and fill H(0) with u(0)."""
        n = int(n_cells)
        if n < 0:
            raise ValueError(f"n_cells must be >= 0, got {n}")
        self._ensure_capacity(n)

        cfg = self.cfg
        G = int(cfg.G)
        c0 = cfg.c_ext_norm if c_ext is None else float(c_ext)

        self.x.fill(0.0)
        self.z.fill(0.0)
        self.H.fill(0.0)
        self.w.fill(0.0)
        self.d.fill(0.0)
        self.c_grid.fill(c0)
        self.p_grid.fill(float(p_ext))
        self.n_active = n
        self.t = 0.0
        self.slot_overflow_count = 0

        if n > 0:
            rng = np.random.default_rng(seed)
            theta0 = float(rng.uniform(0.0, 2.0 * math.pi))
            if n == 1:
                self.x[0, :] = 0.0
            else:
                idx = np.arange(n, dtype=np.float64)
                r_k = float(radius) * np.sqrt((idx + 0.5) / float(n))
                theta_k = theta0 + 2.0 * math.pi * idx * GOLDEN_ANGLE_INV
                self.x[:n, 0] = r_k * np.cos(theta_k)
                self.x[:n, 1] = r_k * np.sin(theta_k)
                if radius > 0.0:
                    self.x[:n] += rng.normal(0.0, 0.015 * cfg.r_eq, size=(n, 2))
            bound = cfg.L - cfg.r_eq
            self.x[:n] = np.clip(self.x[:n], -bound, bound)
            self.w[:n] = float(w0)

            self._m_buf[:n] = np.clip(self.w[:n] + self.d[:n], 0.0, 1.0)
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            _compute_forces_and_rho_loc_par(
                self.x, self._m_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            _compute_grid_grad_par(self.c_grid, G, cfg.dx, self._grad_x_grid, self._grad_y_grid)
            _cic_gather_stage1_par(
                self.x, n, G, cfg.L, self.c_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid, self._rho_loc_buf,
                self._u_buf, self._grad_c_buf,
            )
            for tau in range(self.window_size):
                self.H[:n, tau, :] = self._u_buf[:n]

    def warmup(self) -> None:
        """Compile BOTH _seq and _par Numba kernels and warm up the model adapter."""
        cfg = self.cfg
        n_dum = 8
        G_dum = 8
        W = self.window_size
        x_d = np.linspace(-0.2, 0.2, n_dum * 2, dtype=np.float64).reshape(n_dum, 2)
        m_d = np.full((n_dum,), 0.6, dtype=np.float64)
        w_d = np.full((n_dum,), 0.6, dtype=np.float64)
        z_d = np.zeros((n_dum, cfg.d_z), dtype=np.float64)
        H_d = np.zeros((n_dum, W, cfg.d_u), dtype=np.float64)
        u_d = np.zeros((n_dum, cfg.d_u), dtype=np.float64)
        grad_d = np.zeros((n_dum, 2), dtype=np.float64)
        F_d = np.zeros((n_dum, 2), dtype=np.float64)
        rho_d = np.zeros((n_dum,), dtype=np.float64)
        vmax_d = np.zeros((n_dum,), dtype=np.float64)
        rp_d = np.zeros((n_dum,), dtype=np.float64)
        rd_d = np.zeros((n_dum,), dtype=np.float64)
        chi_d = np.zeros((n_dum,), dtype=np.float64)
        x_out_d = np.zeros_like(x_d)
        w_out_d = np.zeros_like(w_d)
        d_out_d = np.zeros_like(w_d)

        nbx = 8
        nb = nbx * nbx
        cb = np.zeros((n_dum,), dtype=np.int32)
        si = np.zeros((n_dum,), dtype=np.int32)
        bc = np.zeros((nb,), dtype=np.int32)
        bo = np.zeros((nb + 1,), dtype=np.int32)
        bcur = np.zeros((nb,), dtype=np.int32)

        _build_cell_list_seq(x_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bc, bo, bcur, si)
        _compute_forces_and_rho_loc_seq(
            x_d, m_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )
        _compute_forces_and_rho_loc_par(
            x_d, m_d, n_dum, 1.0, 1.0 / 0.25, nbx, cb, bo, si,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, F_d, rho_d,
        )

        grid_d = np.ones((G_dum, G_dum), dtype=np.float64)
        gx_d = np.zeros_like(grid_d)
        gy_d = np.zeros_like(grid_d)
        rm_d = np.zeros_like(grid_d)
        gb_d = np.zeros_like(grid_d)
        kc_d = np.zeros_like(grid_d)
        kp_d = np.zeros_like(grid_d)
        sc_d = np.zeros_like(grid_d)
        rhs_d = np.zeros_like(grid_d)

        _compute_grid_grad_seq(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _compute_grid_grad_par(grid_d, G_dum, 2.0 / (G_dum - 1), gx_d, gy_d)
        _cic_gather_stage1_seq(x_d, n_dum, G_dum, 1.0, grid_d, grid_d, gx_d, gy_d, rho_d, u_d, grad_d)
        _cic_gather_stage1_par(x_d, n_dum, G_dum, 1.0, grid_d, grid_d, gx_d, gy_d, rho_d, u_d, grad_d)

        self.model_adapter.step_numpy(u_d, z_d, H_d, float(cfg.dt))

        _cic_splat_fields_seq(
            x_d, w_d, m_d, u_d, vmax_d, n_dum, G_dum, 1.0,
            cfg.K_m, cfg.K_mp, cfg.V_pmax, rm_d, kc_d, kp_d, sc_d,
        )
        for s_neg_flag in (False, True):
            _pde_solve_all_seq(
                grid_d.copy(), grid_d.copy(), rm_d, gb_d, kc_d, kp_d, sc_d, rhs_d, rhs_d.copy(),
                s_neg_flag, 1.0, 0.0, cfg.gamma_0, cfg.rho_seal, 1.5, 1.5, 0.0625, cfg.lambda_p, 1, 1, G_dum,
            )
            _pde_set_dirichlet_and_rhs_par(grid_d.copy(), gb_d, sc_d, s_neg_flag, 1.0, 0.0625, G_dum, rhs_d)

        _pde_prepare_bath_par(rm_d, cfg.gamma_0, cfg.rho_seal, G_dum, gb_d)
        _pde_rb_sweep_both_par(
            grid_d.copy(), grid_d.copy(), rhs_d, rhs_d.copy(), gb_d, kc_d, kp_d,
            1.5, 1.5, 0.0625, cfg.lambda_p, G_dum, 0,
        )
        _pde_rb_sweep_both_par(
            grid_d.copy(), grid_d.copy(), rhs_d, rhs_d.copy(), gb_d, kc_d, kp_d,
            1.5, 1.5, 0.0625, cfg.lambda_p, G_dum, 1,
        )
        _position_and_biomass_seq(
            x_d, w_d, w_d, F_d, grad_d, rp_d, rd_d, chi_d, n_dum,
            cfg.dt, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, cfg.eta_deb, cfg.lambda_clr,
            x_out_d, w_out_d, d_out_d,
        )
        _position_and_biomass_par(
            x_d, w_d, w_d, F_d, grad_d, rp_d, rd_d, chi_d, n_dum,
            cfg.dt, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq, cfg.eta_deb, cfg.lambda_clr,
            x_out_d, w_out_d, d_out_d,
        )
        _position_step_only_seq(
            x_d, w_d, F_d, grad_d, chi_d, n_dum,
            cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq,
            x_out_d,
        )
        _position_step_only_par(
            x_d, w_d, F_d, grad_d, chi_d, n_dum,
            cfg.dt_mech, cfg.mu_mech, cfg.eps_g, cfg.L - cfg.r_eq,
            x_out_d,
        )
        _biomass_and_debris_only_seq(
            w_d, w_d, rp_d, rd_d, n_dum,
            cfg.dt, cfg.eta_deb, cfg.lambda_clr,
            w_out_d, d_out_d,
        )
        _biomass_and_debris_only_par(
            w_d, w_d, rp_d, rd_d, n_dum,
            cfg.dt, cfg.eta_deb, cfg.lambda_clr,
            w_out_d, d_out_d,
        )

    def excise_wedge(self, theta_min: float, theta_max: float) -> int:
        """Remove active cells inside angular sector [theta_min, theta_max] around CoM and compact."""
        n = self.n_active
        if n == 0:
            return 0

        m = np.clip(self.w[:n] + self.d[:n], 0.0, 1.0)
        m_tot = float(np.sum(m))
        if m_tot > 1e-12:
            com = np.sum(m[:, None] * self.x[:n], axis=0) / m_tot
        else:
            com = np.mean(self.x[:n], axis=0)

        dx = self.x[:n, 0] - com[0]
        dy = self.x[:n, 1] - com[1]
        theta = np.arctan2(dy, dx)

        if theta_min <= theta_max:
            in_wedge = (theta >= theta_min) & (theta <= theta_max)
        else:
            in_wedge = (theta >= theta_min) | (theta <= theta_max)

        keep = ~in_wedge
        n_new = int(np.sum(keep))
        removed = n - n_new
        if removed == 0:
            return 0

        if n_new > 0:
            self.x[:n_new] = self.x[:n][keep]
            self.z[:n_new] = self.z[:n][keep]
            self.H[:n_new] = self.H[:n][keep]
            self.w[:n_new] = self.w[:n][keep]
            self.d[:n_new] = self.d[:n][keep]
            if len(self.last_stats.get("r_prol", [])) == n:
                for key in ("V_max", "r_prol", "r_death", "chi"):
                    self.last_stats[key] = self.last_stats[key][keep]
                self.last_stats["neg_vmax_frac"] = float(np.mean(self.last_stats["V_max"] < 0.0))
            self.last_stats["z_max_abs"] = float(np.max(np.abs(self.z[:n_new])))
        else:
            for key in ("V_max", "r_prol", "r_death", "chi"):
                self.last_stats[key] = np.zeros((0,), dtype=np.float64)
            self.last_stats["neg_vmax_frac"] = 0.0
            self.last_stats["z_max_abs"] = 0.0

        self.x[n_new:n] = 0.0
        self.z[n_new:n] = 0.0
        self.H[n_new:n] = 0.0
        self.w[n_new:n] = 0.0
        self.d[n_new:n] = 0.0
        self.n_active = n_new
        self.last_stats["n_active"] = n_new
        return removed

    def get_active_slice(self) -> Dict[str, Any]:
        """Return views/slices of currently active cell arrays."""
        n = self.n_active
        return {
            "x": self.x[:n],
            "z": self.z[:n],
            "H": self.H[:n],
            "w": self.w[:n],
            "d": self.d[:n],
            "c_grid": self.c_grid,
            "p_grid": self.p_grid,
            "n_active": n,
            "t": self.t,
        }

    def step(
        self,
        c_ext: float = 1.0,
        p_ext: float = 0.0,
        dt: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute one canonical 5-stage macro-step using O(N) Cell-List + Numba parallel kernels."""
        cfg = self.cfg
        m_mech = int(cfg.M_mech)
        if m_mech < 1:
            raise ValueError(f"M_mech must be >= 1, got {cfg.M_mech}")
        dt_val = cfg.dt if dt is None else float(dt)
        dt_sub = dt_val / float(cfg.M_pde)
        G = int(cfg.G)
        dx_grid = (2.0 * cfg.L) / (G - 1)
        alpha_c = cfg.D_c * dt_sub / (dx_grid * dx_grid)
        alpha_p = cfg.D_p * dt_sub / (dx_grid * dx_grid)
        n = self.n_active
        c_ext_f = float(c_ext)
        p_ext_f = float(p_ext)

        if n > 0:
            # Stage 1: Sense & O(N) Cell-List Mechanics
            np.clip(self.w[:n] + self.d[:n], 0.0, 1.0, out=self._m_buf[:n])
            _build_cell_list_seq(
                self.x, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
            )
            forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par
            forces_fn(
                self.x, self._m_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                self._cell_bin, self._bin_offsets, self._sorted_idx,
                cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                self._F_mech_buf, self._rho_loc_buf,
            )
            grad_fn = _compute_grid_grad_seq if G <= 160 else _compute_grid_grad_par
            grad_fn(self.c_grid, G, dx_grid, self._grad_x_grid, self._grad_y_grid)
            gather_fn = _cic_gather_stage1_seq if n <= 2048 else _cic_gather_stage1_par
            gather_fn(
                self.x, n, G, cfg.L, self.c_grid, self.p_grid,
                self._grad_x_grid, self._grad_y_grid, self._rho_loc_buf,
                self._u_buf, self._grad_c_buf,
            )

            # Stage 2: Window Shift & Cell Micro-Model via BenchmarkModelAdapter.step_numpy
            z_next_np, H_next_np, rates_np = self.model_adapter.step_numpy(
                self._u_buf[:n], self.z[:n], self.H[:n], dt_val
            )
            self._z_next_buf[:n] = np.asarray(z_next_np, dtype=np.float64)
            self._H_next_buf[:n] = np.asarray(H_next_np, dtype=np.float64)
            self._V_max_buf[:n] = np.asarray(rates_np["V_max"], dtype=np.float64)
            self._r_prol_buf[:n] = np.asarray(rates_np["r_prol"], dtype=np.float64)
            self._r_death_buf[:n] = np.asarray(rates_np["r_death"], dtype=np.float64)
            self._chi_buf[:n] = np.asarray(rates_np["chi"], dtype=np.float64)

            # Stage 3: Race-Free CIC Splat + Patankar-IMEX RB-GS PDE Sub-Stepping
            _cic_splat_fields_seq(
                self.x, self.w, self._m_buf, self._u_buf, self._V_max_buf,
                n, G, cfg.L, cfg.K_m, cfg.K_mp, cfg.V_pmax,
                self._rho_m_grid, self._kappa_c_grid, self._kappa_p_grid, self._s_c_neg_grid,
            )
        else:
            self._rho_m_grid.fill(0.0)
            self._kappa_c_grid.fill(0.0)
            self._kappa_p_grid.fill(0.0)
            self._s_c_neg_grid.fill(0.0)

        # Critical PDE parity rule: unconstrained models without physics locks can produce V_max < 0
        has_s_neg = not bool(self.model_adapter.has_physics_locks)
        if G <= 320:
            _pde_solve_all_seq(
                self.c_grid, self.p_grid, self._rho_m_grid, self._gamma_bath_grid,
                self._kappa_c_grid, self._kappa_p_grid, self._s_c_neg_grid,
                self._rhs_c_grid, self._rhs_p_grid,
                has_s_neg, c_ext_f, p_ext_f, cfg.gamma_0, cfg.rho_seal,
                alpha_c, alpha_p, dt_sub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G,
            )
        else:
            _pde_prepare_bath_par(self._rho_m_grid, cfg.gamma_0, cfg.rho_seal, G, self._gamma_bath_grid)
            for _ in range(cfg.M_pde):
                _pde_set_dirichlet_and_rhs_par(
                    self.c_grid, self._gamma_bath_grid, self._s_c_neg_grid, has_s_neg,
                    c_ext_f, dt_sub, G, self._rhs_c_grid,
                )
                _pde_set_dirichlet_and_rhs_par(
                    self.p_grid, self._gamma_bath_grid, self._s_c_neg_grid, False,
                    p_ext_f, dt_sub, G, self._rhs_p_grid,
                )
                for _ in range(cfg.K_rb):
                    _pde_rb_sweep_both_par(
                        self.c_grid, self.p_grid, self._rhs_c_grid, self._rhs_p_grid,
                        self._gamma_bath_grid, self._kappa_c_grid, self._kappa_p_grid,
                        alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 0,
                    )
                    _pde_rb_sweep_both_par(
                        self.c_grid, self.p_grid, self._rhs_c_grid, self._rhs_p_grid,
                        self._gamma_bath_grid, self._kappa_c_grid, self._kappa_p_grid,
                        alpha_c, alpha_p, dt_sub, cfg.lambda_p, G, 1,
                    )

        n_new = n
        k_div = 0
        if n > 0:
            bound = cfg.L - cfg.r_eq
            if m_mech == 1:
                pos_fn = _position_and_biomass_seq if n <= 2048 else _position_and_biomass_par
                pos_fn(
                    self.x, self.w, self.d, self._F_mech_buf, self._grad_c_buf,
                    self._r_prol_buf, self._r_death_buf, self._chi_buf,
                    n, dt_val, cfg.mu_mech, cfg.eps_g, bound, cfg.eta_deb, cfg.lambda_clr,
                    self._x_post_buf, self._w_pre_buf, self._d_next_buf,
                )
            else:
                dt_mech = dt_val / float(m_mech)
                pos_only_fn = _position_step_only_seq if n <= 2048 else _position_step_only_par
                bio_only_fn = _biomass_and_debris_only_seq if n <= 2048 else _biomass_and_debris_only_par
                forces_fn = _compute_forces_and_rho_loc_seq if n <= 2048 else _compute_forces_and_rho_loc_par

                pos_only_fn(
                    self.x, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                    n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
                )
                for _sub_m in range(1, m_mech):
                    np.copyto(self._x_sub_buf[:n], self._x_post_buf[:n])
                    _build_cell_list_seq(
                        self._x_sub_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                        self._cell_bin, self._bin_counts, self._bin_offsets, self._bin_cursor, self._sorted_idx,
                    )
                    forces_fn(
                        self._x_sub_buf, self._m_buf, n, cfg.L, 1.0 / self._h_bin, self._n_bins_x,
                        self._cell_bin, self._bin_offsets, self._sorted_idx,
                        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh,
                        self._F_mech_buf, self._rho_loc_buf,
                    )
                    pos_only_fn(
                        self._x_sub_buf, self.w, self._F_mech_buf, self._grad_c_buf, self._chi_buf,
                        n, dt_mech, cfg.mu_mech, cfg.eps_g, bound, self._x_post_buf,
                    )

                bio_only_fn(
                    self.w, self.d, self._r_prol_buf, self._r_death_buf,
                    n, dt_val, cfg.eta_deb, cfg.lambda_clr,
                    self._w_pre_buf, self._d_next_buf,
                )

            self.x[:n] = self._x_post_buf[:n]
            self.z[:n] = self._z_next_buf[:n]
            self.H[:n] = self._H_next_buf[:n]
            self.w[:n] = self._w_pre_buf[:n]
            self.d[:n] = self._d_next_buf[:n]

            neg_vmax_frac = float(np.mean(self._V_max_buf[:n] < 0.0))

            parent_idx = np.flatnonzero(self.w[:n] >= cfg.w_div)
            n_parents = int(parent_idx.size)
            if n_parents > 0:
                order = np.lexsort((parent_idx, -self.w[parent_idx]))
                sorted_parents = parent_idx[order]

                if self._auto_capacity and (n + n_parents > self.max_cells):
                    new_cap = max(n + n_parents, int(1.25 * (n + n_parents)))
                    x_old, z_old, H_old, w_old, d_old = (
                        self.x[:n].copy(), self.z[:n].copy(), self.H[:n].copy(),
                        self.w[:n].copy(), self.d[:n].copy(),
                    )
                    vm_old = self._V_max_buf[:n].copy()
                    rp_old = self._r_prol_buf[:n].copy()
                    rd_old = self._r_death_buf[:n].copy()
                    ch_old = self._chi_buf[:n].copy()
                    gc_old = self._grad_c_buf[:n].copy()
                    c_old, p_old = self.c_grid.copy(), self.p_grid.copy()
                    self._allocate_buffers(new_cap)
                    self.x[:n], self.z[:n], self.H[:n], self.w[:n], self.d[:n] = (
                        x_old, z_old, H_old, w_old, d_old,
                    )
                    self._V_max_buf[:n] = vm_old
                    self._r_prol_buf[:n] = rp_old
                    self._r_death_buf[:n] = rd_old
                    self._chi_buf[:n] = ch_old
                    self._grad_c_buf[:n] = gc_old
                    self.c_grid[:, :] = c_old
                    self.p_grid[:, :] = p_old

                n_vacant = self.max_cells - n
                k_div = min(n_parents, n_vacant)
                if n_parents > n_vacant:
                    self.slot_overflow_count += (n_parents - n_vacant)

                if k_div > 0:
                    p_sel = sorted_parents[:k_div]
                    d_sel = np.arange(n, n + k_div, dtype=np.int64)

                    grad_p = self._grad_c_buf[p_sel]
                    grad_norm_p = np.sqrt(np.sum(grad_p * grad_p, axis=-1, keepdims=True) + 1e-16)
                    u_grad = grad_p / grad_norm_p

                    angles = 2.0 * math.pi * p_sel.astype(np.float64) * GOLDEN_ANGLE_INV
                    u_golden = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
                    u_hat = np.where(grad_norm_p > 1e-6, u_grad, u_golden)

                    x_daughter = np.clip(self.x[p_sel] + 0.015 * u_hat, -bound, bound)
                    half_w = 0.5 * self.w[p_sel]

                    self.x[d_sel] = x_daughter
                    self.z[d_sel] = self.z[p_sel]
                    self.H[d_sel] = self.H[p_sel]
                    self.w[p_sel] = half_w
                    self.w[d_sel] = half_w
                    self.d[d_sel] = 0.0

                    self._V_max_buf[d_sel] = self._V_max_buf[p_sel]
                    self._r_prol_buf[d_sel] = self._r_prol_buf[p_sel]
                    self._r_death_buf[d_sel] = self._r_death_buf[p_sel]
                    self._chi_buf[d_sel] = self._chi_buf[p_sel]

                    n_new = n + k_div
        else:
            neg_vmax_frac = 0.0

        self.n_active = n_new
        self.t += dt_val
        z_max_abs = float(np.max(np.abs(self.z[:n_new]))) if n_new > 0 else 0.0

        stats = {
            "V_max": self._V_max_buf[:n_new].copy(),
            "r_prol": self._r_prol_buf[:n_new].copy(),
            "r_death": self._r_death_buf[:n_new].copy(),
            "chi": self._chi_buf[:n_new].copy(),
            "neg_vmax_frac": neg_vmax_frac,
            "z_max_abs": z_max_abs,
            "slot_overflow_count": self.slot_overflow_count,
            "n_divisions": k_div,
            "n_active": n_new,
            "t": self.t,
        }
        self.last_stats = stats
        return stats

    @property
    def V_max(self) -> np.ndarray:
        return self.last_stats["V_max"]

    @property
    def r_prol(self) -> np.ndarray:
        return self.last_stats["r_prol"]

    @property
    def r_death(self) -> np.ndarray:
        return self.last_stats["r_death"]

    @property
    def chi(self) -> np.ndarray:
        return self.last_stats["chi"]


def make_simulator(
    model_adapter: BenchmarkModelAdapter,
    cfg: SimConfig,
    max_cells: Optional[int] = None,
    auto_capacity: Optional[bool] = None,
) -> Union[HardDiscreteSimulator, GenericHardTissueRollout]:
    """Return native HardDiscreteSimulator for M0..M3 and GenericHardTissueRollout for all others."""
    mod = model_adapter.module
    if isinstance(mod, (M3TANCell, M2NoMetricTAN, M0MarkovMLP, M1OverparamMLP)):
        weights = extract_m3_numpy_weights(mod, dtype=np.float64)
        sim = HardDiscreteSimulator(cfg, weights, max_cells=max_cells)
        if auto_capacity is not None:
            sim._auto_capacity = bool(auto_capacity)
        return sim
    return GenericHardTissueRollout(
        cfg,
        model_adapter,
        max_cells=max_cells,
        auto_capacity=auto_capacity,
    )


def _excise_soft_state_wedge(
    pre_state: SoftState,
    theta_min: float = -math.pi / 3.0,
    theta_max: float = math.pi / 3.0,
) -> SoftState:
    """Shared surgical wedge excision helper returning an identical zero-z post_cut SoftState."""
    n_slots = int(pre_state.x.shape[0])
    dtype = pre_state.x.dtype
    device = pre_state.x.device

    m = torch.clamp(pre_state.w + pre_state.d, min=0.0, max=1.0)
    active_mask = m >= 1e-3

    x_new = torch.zeros_like(pre_state.x)
    z_new = torch.zeros_like(pre_state.z)
    H_new = torch.zeros_like(pre_state.H)
    w_new = torch.zeros_like(pre_state.w)
    d_new = torch.zeros_like(pre_state.d)

    if bool(active_mask.any().item()):
        x_act = pre_state.x[active_mask]
        m_act = m[active_mask]
        m_sum = torch.clamp(m_act.sum(), min=1e-8)
        com_pre = (m_act[:, None] * x_act).sum(dim=0) / m_sum

        dx = x_act[:, 0] - com_pre[0]
        dy = x_act[:, 1] - com_pre[1]
        # Compute 90th-percentile reference radius over active pre-cut cells
        r_pre = torch.sqrt(dx * dx + dy * dy)
        _ = float(np.percentile(r_pre.detach().cpu().numpy(), 90))
        theta = torch.atan2(dy, dx)

        if theta_min <= theta_max:
            in_wedge = (theta >= theta_min) & (theta <= theta_max)
        else:
            in_wedge = (theta >= theta_min) | (theta <= theta_max)
        keep_act = ~in_wedge
        n_post = int(keep_act.sum().item())

        if n_post > 0:
            x_new[:n_post] = x_act[keep_act].detach().clone()
            H_new[:n_post] = pre_state.H[active_mask][keep_act].detach().clone()
            w_new[:n_post] = pre_state.w[active_mask][keep_act].detach().clone()
            d_new[:n_post] = pre_state.d[active_mask][keep_act].detach().clone()

    return SoftState(
        x=x_new.to(dtype=dtype, device=device),
        z=z_new.to(dtype=dtype, device=device),
        H=H_new.to(dtype=dtype, device=device),
        w=w_new.to(dtype=dtype, device=device),
        d=d_new.to(dtype=dtype, device=device),
        c_grid=pre_state.c_grid.detach().clone(),
        p_grid=pre_state.p_grid.detach().clone(),
        t=float(pre_state.t),
    )


def soft_state_wedge_metrics(
    pre_state: SoftState,
    theta_min: float = -math.pi / 3.0,
    theta_max: float = math.pi / 3.0,
) -> Tuple[np.ndarray, float, int]:
    """Compute pre-cut (com_pre, r_ref_pre, n_pre) matching _excise_soft_state_wedge."""
    m = torch.clamp(pre_state.w + pre_state.d, min=0.0, max=1.0)
    active_mask = m >= 1e-3
    n_pre = int(active_mask.sum().item())
    if n_pre == 0:
        return np.zeros((2,), dtype=np.float64), 0.5, 0
    x_act = pre_state.x[active_mask].detach().cpu().numpy().astype(np.float64)
    m_act = m[active_mask].detach().cpu().numpy().astype(np.float64)
    com_pre = np.sum(m_act[:, None] * x_act, axis=0) / max(float(np.sum(m_act)), 1e-8)
    r_pre = np.sqrt(np.sum((x_act - com_pre[None, :]) ** 2, axis=-1))
    r_ref_pre = float(np.percentile(r_pre, 90)) if r_pre.size > 0 else 0.5
    del theta_min, theta_max
    return com_pre, r_ref_pre, n_pre


__all__ = [
    "GenericHardTissueRollout",
    "make_simulator",
    "_excise_soft_state_wedge",
    "soft_state_wedge_metrics",
]
