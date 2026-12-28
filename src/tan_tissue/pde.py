"""Cloud-in-Cell (CIC) operators and positivity-preserving Patankar-IMEX RB-GS 2D PDE solver."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from tan_tissue.config import SimConfig


def _cic_indices_and_weights(
    x: Tensor, G: int, L: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute bilinear CIC grid indices (i0, j0) and stencil weights (a00, a10, a01, a11).

    Axis 0 of the [G, G] grid corresponds to x (index i0), axis 1 corresponds to y (index j0).
    """
    if G < 2:
        raise ValueError(f"Grid size G must be >= 2, got {G}")
    dx = 2.0 * L / (G - 1)
    gx = torch.clamp((x[:, 0] + L) / dx, min=0.0, max=float(G - 1))
    gy = torch.clamp((x[:, 1] + L) / dx, min=0.0, max=float(G - 1))

    i0 = torch.clamp(torch.floor(gx).long(), min=0, max=G - 2)
    j0 = torch.clamp(torch.floor(gy).long(), min=0, max=G - 2)

    fx = torch.clamp(gx - i0.to(gx.dtype), min=0.0, max=1.0)
    fy = torch.clamp(gy - j0.to(gy.dtype), min=0.0, max=1.0)

    omx = 1.0 - fx
    omy = 1.0 - fy
    a00 = omx * omy
    a10 = fx * omy
    a01 = omx * fy
    a11 = fx * fy
    return i0, j0, a00, a10, a01, a11


def cic_gather(field: Tensor, x: Tensor, L: float) -> Tensor:
    """Bilinearly gather a [G, G] scalar field at particle positions x [N, 2]."""
    if x.shape[0] == 0:
        return torch.zeros((0,), dtype=field.dtype, device=field.device)
    G = field.shape[0]
    i0, j0, a00, a10, a01, a11 = _cic_indices_and_weights(x, G, L)
    return (
        a00 * field[i0, j0]
        + a10 * field[i0 + 1, j0]
        + a01 * field[i0, j0 + 1]
        + a11 * field[i0 + 1, j0 + 1]
    )


def cic_gradient(field: Tensor, x: Tensor, L: float) -> Tensor:
    """Compute finite-difference gradient on [G, G] grid and CIC-gather at x [N, 2].

    Interior nodes use centered differences /(2*dx); boundary nodes 0 and G-1 use
    one-sided forward/backward differences /dx.
    """
    if x.shape[0] == 0:
        return torch.zeros((0, 2), dtype=field.dtype, device=field.device)
    G = field.shape[0]
    dx = 2.0 * L / (G - 1)

    # dF/dx along axis 0
    grad_x_int = (field[2:, :] - field[:-2, :]) / (2.0 * dx)
    grad_x_top = (field[1:2, :] - field[0:1, :]) / dx
    grad_x_bot = (field[G - 1 : G, :] - field[G - 2 : G - 1, :]) / dx
    grad_x = torch.cat([grad_x_top, grad_x_int, grad_x_bot], dim=0)

    # dF/dy along axis 1
    grad_y_int = (field[:, 2:] - field[:, :-2]) / (2.0 * dx)
    grad_y_left = (field[:, 1:2] - field[:, 0:1]) / dx
    grad_y_right = (field[:, G - 1 : G] - field[:, G - 2 : G - 1]) / dx
    grad_y = torch.cat([grad_y_left, grad_y_int, grad_y_right], dim=1)

    gx_p = cic_gather(grad_x, x, L)
    gy_p = cic_gather(grad_y, x, L)
    return torch.stack([gx_p, gy_p], dim=-1)


def cic_splat(x: Tensor, values: Tensor, G: int, L: float) -> Tensor:
    """Out-of-place CIC splat of particle scalars `values` [N] into [G, G] areal density."""
    if x.shape[0] == 0:
        return torch.zeros((G, G), dtype=values.dtype, device=values.device)
    dx = 2.0 * L / (G - 1)
    inv_dx2 = 1.0 / (dx * dx)
    i0, j0, a00, a10, a01, a11 = _cic_indices_and_weights(x, G, L)

    scaled = values * inv_dx2
    idx00 = i0 * G + j0
    idx10 = (i0 + 1) * G + j0
    idx01 = i0 * G + (j0 + 1)
    idx11 = (i0 + 1) * G + (j0 + 1)

    flat = torch.zeros((G * G,), dtype=values.dtype, device=values.device)
    flat = flat.scatter_add(0, idx00, a00 * scaled)
    flat = flat.scatter_add(0, idx10, a10 * scaled)
    flat = flat.scatter_add(0, idx01, a01 * scaled)
    flat = flat.scatter_add(0, idx11, a11 * scaled)
    return flat.view(G, G)


def _rb_gs_batched_jit(
    u_init: Tensor,
    u_ext: Tensor,
    base_rhs_int: Tensor,
    inv_denom_int: Tensor,
    alpha: Tensor,
    interior: Tensor,
    red: Tensor,
    black: Tensor,
    m_pde: int,
    k_rb: int,
) -> Tensor:
    """Out-of-place batched [B, G, G] Patankar-IMEX Red-Black Gauss-Seidel substeps."""
    u_curr = torch.where(interior, u_init, u_ext)
    for _ in range(m_pde):
        rhs_int = u_curr[:, 1:-1, 1:-1] + base_rhs_int
        for _ in range(k_rb):
            nbr_r = (
                u_curr[:, 2:, 1:-1]
                + u_curr[:, :-2, 1:-1]
                + u_curr[:, 1:-1, 2:]
                + u_curr[:, 1:-1, :-2]
            )
            upd_r = (rhs_int + alpha * nbr_r) * inv_denom_int
            u_curr = torch.where(red, F.pad(upd_r, (1, 1, 1, 1)), u_curr)

            nbr_b = (
                u_curr[:, 2:, 1:-1]
                + u_curr[:, :-2, 1:-1]
                + u_curr[:, 1:-1, 2:]
                + u_curr[:, 1:-1, :-2]
            )
            upd_b = (rhs_int + alpha * nbr_b) * inv_denom_int
            u_curr = torch.where(black, F.pad(upd_b, (1, 1, 1, 1)), u_curr)
    return u_curr


class ReactionDiffusionPDE2D:
    """2D Reaction-Diffusion solver for nutrient `c` and drug `p` via Patankar-IMEX RB-GS."""

    def __init__(
        self,
        cfg: SimConfig | None = None,
        G: int | None = None,
        L: float | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else SimConfig()
        self.G = int(G if G is not None else self.cfg.G)
        self.L = float(L if L is not None else self.cfg.L)
        if self.G < 3:
            raise ValueError(f"PDE grid G must be >= 3, got {self.G}")
        self._mask_cache: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}

    def _get_masks(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        cached = self._mask_cache.get(device)
        if cached is not None:
            return cached
        G = self.G
        ii = torch.arange(G, device=device)[:, None]
        jj = torch.arange(G, device=device)[None, :]
        interior = ((ii >= 1) & (ii <= G - 2) & (jj >= 1) & (jj <= G - 2)).unsqueeze(0)
        red = interior & (((ii + jj) % 2) == 0).unsqueeze(0)
        black = interior & (((ii + jj) % 2) == 1).unsqueeze(0)
        self._mask_cache[device] = (interior, red, black)
        return interior, red, black

    def step(
        self,
        c_grid: Tensor,
        p_grid: Tensor,
        x: Tensor,
        w: Tensor,
        V_max: Tensor,
        c_ext: float | Tensor,
        p_ext: float | Tensor,
        dt: float | None = None,
        d: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Advance (c_grid, p_grid) over macro-step dt using M_pde Patankar-IMEX substeps."""
        cfg = self.cfg
        G = self.G
        L = self.L
        dt_val = cfg.dt if dt is None else float(dt)
        dt_sub = dt_val / cfg.M_pde
        dx = 2.0 * L / (G - 1)
        alpha_c = cfg.D_c * dt_sub / (dx * dx)
        alpha_p = cfg.D_p * dt_sub / (dx * dx)

        device = c_grid.device
        dtype = c_grid.dtype
        interior, red, black = self._get_masks(device)

        c_ext_t = (
            c_ext.to(device=device, dtype=dtype)
            if isinstance(c_ext, Tensor)
            else torch.as_tensor(c_ext, device=device, dtype=dtype)
        )
        p_ext_t = (
            p_ext.to(device=device, dtype=dtype)
            if isinstance(p_ext, Tensor)
            else torch.as_tensor(p_ext, device=device, dtype=dtype)
        )

        # Total mechanical occupancy seals out the culture medium bath
        m = w if d is None else torch.clamp(w + d, min=0.0, max=1.0)
        rho_m = cic_splat(x, m, G, L)
        gamma_bath = cfg.gamma_0 * torch.exp(-rho_m / cfg.rho_seal)
        gamma_int = gamma_bath[1:-1, 1:-1]

        # Gather local c^n at particle positions once per macro-step
        c_cell = torch.clamp(cic_gather(c_grid, x, L), min=0.0)

        # Explicit-source / implicit-sink splitting for V_max
        V_pos = torch.relu(V_max)
        V_neg = torch.relu(-V_max)

        mm_c_denom = cfg.K_m + c_cell
        kappa_c = cic_splat(x, w * (V_pos / mm_c_denom), G, L)
        s_c_minus = torch.clamp(
            cic_splat(x, w * (V_neg * c_cell / mm_c_denom), G, L),
            min=0.0,
            max=20.0,
        )

        base_rhs_c = dt_sub * (gamma_int * c_ext_t + s_c_minus[1:-1, 1:-1])
        inv_denom_c = 1.0 / (1.0 + dt_sub * (gamma_int + kappa_c[1:-1, 1:-1]) + 4.0 * alpha_c)

        # Exact zero fast-path for drug field when drug is absent everywhere
        p_zero = (
            (not p_grid.requires_grad)
            and (not p_ext_t.requires_grad)
            and float(p_ext_t.item()) == 0.0
            and not bool(p_grid.ne(0).any().item())
        )

        if p_zero:
            alpha_t = torch.tensor([alpha_c], dtype=dtype, device=device)[:, None, None]
            u_out = _rb_gs_batched_jit(
                c_grid.unsqueeze(0),
                c_ext_t.view(1, 1, 1),
                base_rhs_c.unsqueeze(0),
                inv_denom_c.unsqueeze(0),
                alpha_t,
                interior,
                red,
                black,
                cfg.M_pde,
                cfg.K_rb,
            )
            return u_out[0], torch.zeros_like(p_grid)

        p_cell = torch.clamp(cic_gather(p_grid, x, L), min=0.0)
        mm_p_denom = cfg.K_mp + p_cell
        kappa_p = cic_splat(x, w * (cfg.V_pmax / mm_p_denom), G, L)

        base_rhs_p = dt_sub * (gamma_int * p_ext_t)
        inv_denom_p = 1.0 / (
            1.0 + dt_sub * (gamma_int + kappa_p[1:-1, 1:-1] + cfg.lambda_p) + 4.0 * alpha_p
        )

        u_init = torch.stack([c_grid, p_grid], dim=0)
        u_ext = torch.stack([c_ext_t, p_ext_t], dim=0)[:, None, None]
        base_rhs = torch.stack([base_rhs_c, base_rhs_p], dim=0)
        inv_denom = torch.stack([inv_denom_c, inv_denom_p], dim=0)
        alpha_t = torch.tensor([alpha_c, alpha_p], dtype=dtype, device=device)[:, None, None]

        u_out = _rb_gs_batched_jit(
            u_init,
            u_ext,
            base_rhs,
            inv_denom,
            alpha_t,
            interior,
            red,
            black,
            cfg.M_pde,
            cfg.K_rb,
        )
        return u_out[0], u_out[1]
