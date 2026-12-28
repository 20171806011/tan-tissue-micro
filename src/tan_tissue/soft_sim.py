"""Differentiable Soft-Biomass tissue simulator with canonical 5-stage step and autograd-safe mitosis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
from torch import Tensor

from tan_tissue.config import SimConfig
from tan_tissue.mechanics import GOLDEN_ANGLE_INV, compute_soft_forces, init_spheroid_disk
from tan_tissue.pde import ReactionDiffusionPDE2D, cic_gather, cic_gradient


@dataclass
class SoftState:
    """State container for differentiable Soft-Biomass tissue simulation."""

    x: Tensor       # [N, 2]
    z: Tensor       # [N, d_z]
    H: Tensor       # [N, W, d_u]
    w: Tensor       # [N]
    d: Tensor       # [N]
    c_grid: Tensor  # [G, G]
    p_grid: Tensor  # [G, G]
    t: float = 0.0

    def detach(self) -> SoftState:
        """Return a detached copy of the state for replay-pool storage."""
        return SoftState(
            x=self.x.detach().clone(),
            z=self.z.detach().clone(),
            H=self.H.detach().clone(),
            w=self.w.detach().clone(),
            d=self.d.detach().clone(),
            c_grid=self.c_grid.detach().clone(),
            p_grid=self.p_grid.detach().clone(),
            t=float(self.t),
        )


class SoftTissueSimulator:
    """Differentiable Soft-Biomass tissue simulator following SPEC.md §2.6."""

    def __init__(self, cfg: SimConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else SimConfig()
        self.pde = ReactionDiffusionPDE2D(self.cfg)

    def init_state(
        self,
        n_active: int,
        n_slots: int,
        radius: float,
        c_ext: float | None = None,
        p_ext: float = 0.0,
        seed: int = 0,
        w_init: float = 0.65,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> SoftState:
        """Initialize a 2D spheroid disk and fill H(0) with repeated u(0)."""
        cfg = self.cfg
        dev = torch.device(device) if device is not None else torch.device("cpu")
        c0 = cfg.c_ext_norm if c_ext is None else float(c_ext)

        x, w, d = init_spheroid_disk(
            n_active=n_active,
            n_slots=n_slots,
            radius=radius,
            cfg=cfg,
            seed=seed,
            w_init=w_init,
            device=dev,
            dtype=dtype,
        )
        c_grid = torch.full((cfg.G, cfg.G), c0, dtype=dtype, device=dev)
        p_grid = torch.full((cfg.G, cfg.G), float(p_ext), dtype=dtype, device=dev)
        z = torch.zeros((n_slots, cfg.d_z), dtype=dtype, device=dev)

        m = torch.clamp(w + d, min=0.0, max=1.0)
        active_idx = torch.nonzero(m >= 1e-3, as_tuple=False).squeeze(-1)
        H = torch.zeros((n_slots, cfg.W, cfg.d_u), dtype=dtype, device=dev)
        if active_idx.numel() > 0:
            x_act = x[active_idx]
            m_act = m[active_idx]
            _, rho_loc = compute_soft_forces(x_act, m_act, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh)
            c_cell = cic_gather(c_grid, x_act, cfg.L)
            p_cell = cic_gather(p_grid, x_act, cfg.L)
            grad_c = cic_gradient(c_grid, x_act, cfg.L)
            grad_c_norm = torch.sqrt((grad_c * grad_c).sum(dim=-1) + 1e-16)
            u0_act = torch.stack([c_cell, p_cell, rho_loc, grad_c_norm], dim=-1)
            H = H.index_copy(0, active_idx, u0_act[:, None, :].repeat(1, cfg.W, 1))

        return SoftState(
            x=x,
            z=z,
            H=H,
            w=w,
            d=d,
            c_grid=c_grid,
            p_grid=p_grid,
            t=0.0,
        )

    def step(
        self,
        state: SoftState,
        model: Any = None,
        c_ext: float | Tensor = 1.0,
        p_ext: float | Tensor = 0.0,
        dt: float | None = None,
        *,
        explicit_rates: Callable[[Tensor, Tensor, Tensor, float], tuple[Tensor, Tensor, dict[str, Tensor]]] | None = None,
    ) -> tuple[SoftState, dict[str, Any]]:
        """Execute one canonical 5-stage macro-step with strictly out-of-place mitosis."""
        cfg = self.cfg
        m_mech = int(cfg.M_mech)
        if m_mech < 1:
            raise ValueError(f"M_mech must be >= 1, got {cfg.M_mech}")
        dt_val = cfg.dt if dt is None else float(dt)

        # Stage 1: Identify active slots (inactive slots have m=0, w=0 and exert zero effect)
        m = torch.clamp(state.w + state.d, min=0.0, max=1.0)
        active_mask = m >= 1e-3
        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        n_active_count = int(active_idx.numel())

        if n_active_count == 0:
            empty_1d = state.w[:0]
            empty_2d = state.x[:0]
            c_next, p_next = self.pde.step(
                state.c_grid,
                state.p_grid,
                empty_2d,
                empty_1d,
                empty_1d,
                c_ext,
                p_ext,
                dt_val,
                d=empty_1d,
            )
            zero_full = torch.zeros_like(state.w)
            next_state = SoftState(
                x=state.x,
                z=state.z,
                H=state.H,
                w=state.w,
                d=state.d,
                c_grid=c_next,
                p_grid=p_next,
                t=float(state.t + dt_val),
            )
            aux_empty: dict[str, Any] = {
                "V_max": zero_full,
                "r_prol": zero_full,
                "r_death": zero_full,
                "chi": zero_full,
                "neg_vmax_frac": 0.0,
                "z_max_abs": 0.0,
                "slot_overflow_count": 0,
                "n_divisions": 0,
                "n_active": 0,
            }
            return next_state, aux_empty

        x_act = state.x[active_idx]
        z_act = state.z[active_idx]
        H_act = state.H[active_idx]
        w_act = state.w[active_idx]
        d_act = state.d[active_idx]
        m_act = m[active_idx]

        # Stage 1 (active slice): Sense & Mechanics
        F_mech_act, rho_loc_act = compute_soft_forces(
            x_act, m_act, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh
        )
        c_cell_act = cic_gather(state.c_grid, x_act, cfg.L)
        p_cell_act = cic_gather(state.p_grid, x_act, cfg.L)
        grad_c_act = cic_gradient(state.c_grid, x_act, cfg.L)
        grad_c_norm_act = torch.sqrt((grad_c_act * grad_c_act).sum(dim=-1) + 1e-16)
        u_act = torch.stack([c_cell_act, p_cell_act, rho_loc_act, grad_c_norm_act], dim=-1)

        # Stage 2: Window Shift & Cell Micro-Model
        if model is not None:
            z_next_act, H_next_act, rates_act = model.forward_step(u_act, z_act, H_act, dt_val)
        elif explicit_rates is not None:
            z_next_act, H_next_act, rates_act = explicit_rates(u_act, z_act, H_act, dt_val)
        else:
            raise ValueError("Either `model` or `explicit_rates` must be provided to step().")

        V_max_act = rates_act["V_max"]
        r_prol_act = rates_act["r_prol"]
        r_death_act = rates_act["r_death"]
        chi_act = rates_act["chi"]

        # Stage 3: PDE Sub-Stepping
        c_next, p_next = self.pde.step(
            state.c_grid,
            state.p_grid,
            x_act,
            w_act,
            V_max_act,
            c_ext,
            p_ext,
            dt_val,
            d=d_act,
        )

        # Stage 4: Position Update (overdamped mechanics + bounded live-cell chemotaxis)
        grad_dir_act = grad_c_act / torch.sqrt(
            (grad_c_act * grad_c_act).sum(dim=-1, keepdim=True) + cfg.eps_g * cfg.eps_g
        )
        chemo_vel_act = (w_act * chi_act)[:, None] * grad_dir_act
        bound = cfg.L - cfg.r_eq
        if m_mech == 1:
            dx_step_act = dt_val * (cfg.mu_mech * F_mech_act + chemo_vel_act)
            x_post_act = torch.clamp(x_act + dx_step_act, min=-bound, max=bound)
        else:
            dt_mech = dt_val / float(m_mech)
            x_post_act = torch.clamp(
                x_act + dt_mech * (cfg.mu_mech * F_mech_act + chemo_vel_act),
                min=-bound,
                max=bound,
            )
            for _sub_m in range(1, m_mech):
                F_sub, _ = compute_soft_forces(
                    x_post_act, m_act, cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh
                )
                x_post_act = torch.clamp(
                    x_post_act + dt_mech * (cfg.mu_mech * F_sub + chemo_vel_act),
                    min=-bound,
                    max=bound,
                )

        # Stage 5: Biomass, Debris & Out-of-Place Deterministic Mitosis
        w_pre_act = torch.clamp(
            w_act + dt_val * (r_prol_act - r_death_act) * w_act, min=0.0, max=1.0
        )
        d_pre_act = torch.clamp(
            d_act + dt_val * (cfg.eta_deb * r_death_act * w_act - cfg.lambda_clr * d_act),
            min=0.0,
            max=1.0,
        )

        parent_local_idx = torch.nonzero(w_pre_act >= cfg.w_div, as_tuple=False).squeeze(-1)
        vacant_idx = torch.nonzero(~active_mask, as_tuple=False).squeeze(-1)

        n_parents = int(parent_local_idx.numel())
        n_vacant = int(vacant_idx.numel())
        k_div = min(n_parents, n_vacant)
        slot_overflow_count = max(0, n_parents - n_vacant)

        zero_1d = torch.zeros_like(state.w)
        zero_z = torch.zeros_like(state.z)
        zero_H = torch.zeros_like(state.H)

        x_next = state.x.index_copy(0, active_idx, x_post_act)
        z_next = zero_z.index_copy(0, active_idx, z_next_act)
        H_next = zero_H.index_copy(0, active_idx, H_next_act)
        w_next = zero_1d.index_copy(0, active_idx, w_pre_act)
        d_next = zero_1d.index_copy(0, active_idx, d_pre_act)
        V_max = zero_1d.index_copy(0, active_idx, V_max_act)
        r_prol = zero_1d.index_copy(0, active_idx, r_prol_act)
        r_death = zero_1d.index_copy(0, active_idx, r_death_act)
        chi = zero_1d.index_copy(0, active_idx, chi_act)

        if k_div > 0:
            # Sort eligible parents by descending w_pre (stable tie-break ascending index)
            _, sort_order = torch.sort(w_pre_act[parent_local_idx], descending=True, stable=True)
            p_loc = parent_local_idx[sort_order[:k_div]]
            p_sel = active_idx[p_loc]
            v_sel = vacant_idx[:k_div]

            grad_p = grad_c_act[p_loc]
            grad_norm_p = torch.sqrt((grad_p * grad_p).sum(dim=-1, keepdim=True) + 1e-16)
            u_grad = grad_p / grad_norm_p

            angles = 2.0 * math.pi * p_sel.to(state.x.dtype) * GOLDEN_ANGLE_INV
            u_golden = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
            u_hat = torch.where(grad_norm_p > 1e-6, u_grad, u_golden)

            x_daughter = torch.clamp(x_post_act[p_loc] + 0.015 * u_hat, min=-bound, max=bound)
            half_w = 0.5 * w_pre_act[p_loc]
            zero_d = torch.zeros((k_div,), dtype=d_pre_act.dtype, device=d_pre_act.device)

            # Strictly out-of-place index_copy so autograd never sees mutated buffers
            x_next = x_next.index_copy(0, v_sel, x_daughter)
            z_next = z_next.index_copy(0, v_sel, z_next_act[p_loc])
            H_next = H_next.index_copy(0, v_sel, H_next_act[p_loc])
            w_next = w_next.index_copy(0, p_sel, half_w).index_copy(0, v_sel, half_w)
            d_next = d_next.index_copy(0, v_sel, zero_d)
            V_max = V_max.index_copy(0, v_sel, V_max_act[p_loc])
            r_prol = r_prol.index_copy(0, v_sel, r_prol_act[p_loc])
            r_death = r_death.index_copy(0, v_sel, r_death_act[p_loc])
            chi = chi.index_copy(0, v_sel, chi_act[p_loc])

        neg_vmax_frac = float((V_max_act < 0.0).sum().item() / n_active_count)
        z_max_abs = float(z_next.detach().abs().max().item()) if z_next.numel() > 0 else 0.0

        next_state = SoftState(
            x=x_next,
            z=z_next,
            H=H_next,
            w=w_next,
            d=d_next,
            c_grid=c_next,
            p_grid=p_next,
            t=float(state.t + dt_val),
        )
        aux: dict[str, Any] = {
            "V_max": V_max,
            "r_prol": r_prol,
            "r_death": r_death,
            "chi": chi,
            "neg_vmax_frac": neg_vmax_frac,
            "z_max_abs": z_max_abs,
            "slot_overflow_count": slot_overflow_count,
            "n_divisions": k_div,
            "n_active": n_active_count,
        }
        return next_state, aux
