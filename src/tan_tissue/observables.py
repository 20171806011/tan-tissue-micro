"""Empty-safe, differentiable macroscopic 3-layer tissue observables.

Computes macroscopic spheroid size, necrotic/quiescent radii and fractions,
biomass totals, and concentric radial shell density profiles identically for
PyTorch tensors (autograds preserved) and NumPy arrays.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Union

import numpy as np
import torch


ArrayLike = Union[torch.Tensor, np.ndarray]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid for NumPy
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], -60.0, 60.0)))
    ex = np.exp(np.clip(x[~pos], -60.0, 60.0))
    out[~pos] = ex / (1.0 + ex)
    return out


def compute_macro_observables(
    x: ArrayLike,
    w: ArrayLike,
    d: ArrayLike,
    r_prol: ArrayLike,
    r_death: ArrayLike,
    L: float,
    n_bins: int = 12,
    r_eq: float = 0.035,
    beta_obs: float = 20.0,
    hard_mode: bool = False,
) -> Dict[str, Any]:
    """Compute macroscopic spheroid observables and 3-layer radial profiles.

    Parameters
    ----------
    x : Tensor or ndarray, shape [N, 2]
        Cell center coordinates in [-L, L]^2.
    w : Tensor or ndarray, shape [N]
        Cell viable biomass weight in [0, 1].
    d : Tensor or ndarray, shape [N]
        Cell necrotic debris occupancy in [0, 1].
    r_prol : Tensor or ndarray, shape [N]
        Per-cell proliferation rate.
    r_death : Tensor or ndarray, shape [N]
        Per-cell death rate.
    L : float
        Half-domain width. Radial grid spans [0, 0.90 * L].
    n_bins : int
        Number of concentric radial bins (default 12).
    r_eq : float
        Cell equilibrium diameter (default 0.035).
    beta_obs : float
        Steepness parameter for smooth viable/proliferating gates (default 20.0).
    hard_mode : bool
        If True, use hard indicator w > 0.15 for the alive gate a_i.
    """
    is_torch = any(isinstance(arr, torch.Tensor) for arr in (x, w, d, r_prol, r_death))

    r_grid = 0.90 * float(L)
    dr = r_grid / float(n_bins)
    sigma_bin = 0.5 * dr
    gauss_norm = dr / (math.sqrt(2.0 * math.pi) * sigma_bin)

    if is_torch:
        ref = next(arr for arr in (x, w, d, r_prol, r_death) if isinstance(arr, torch.Tensor))
        device = ref.device
        dtype = ref.dtype if ref.is_floating_point() else torch.float32

        x_t = torch.as_tensor(x, device=device, dtype=dtype)
        w_t = torch.as_tensor(w, device=device, dtype=dtype)
        d_t = torch.as_tensor(d, device=device, dtype=dtype)
        rp_t = torch.as_tensor(r_prol, device=device, dtype=dtype)
        rd_t = torch.as_tensor(r_death, device=device, dtype=dtype)

        r_centers = (torch.arange(n_bins, device=device, dtype=dtype) + 0.5) * dr
        annulus_area = 2.0 * math.pi * r_centers * dr

        if x_t.shape[0] == 0:
            zero_s = torch.zeros((), device=device, dtype=dtype)
            zero_b = torch.zeros((n_bins,), device=device, dtype=dtype)
            return {
                "M_alive": zero_s,
                "M_necr": zero_s,
                "M_tot": zero_s,
                "R_eff": zero_s,
                "phi": zero_s,
                "eta": zero_s,
                "R_inhib": zero_s,
                "R_necr": zero_s,
                "rho_prol": zero_b,
                "rho_quiesc": zero_b,
                "rho_necr": zero_b,
                "r_centers": r_centers,
            }

        m = torch.clamp(w_t + d_t, 0.0, 1.0)
        if hard_mode:
            a = (w_t > 0.15).to(dtype)
        else:
            a = (w_t / (w_t + 1e-4)) * torch.sigmoid(beta_obs * (w_t - 0.15))

        p = a * torch.sigmoid(beta_obs * (rp_t - rd_t - 0.08))
        q = a - p

        m_prol = p * m
        m_quiesc = q * m
        m_necr = (1.0 - a) * m

        m_alive_sum = torch.sum(m_prol + m_quiesc)
        m_necr_sum = torch.sum(m_necr)
        m_tot_sum = torch.sum(m)

        x_bar = torch.sum(m.unsqueeze(-1) * x_t, dim=0) / (m_tot_sum + 1e-8)
        r_i = torch.sqrt(torch.sum((x_t - x_bar.unsqueeze(0)).pow(2), dim=-1) + 1e-10)

        r_eff_raw = torch.sqrt(
            2.0 * torch.sum(m * r_i.pow(2)) / (m_tot_sum + 1e-8) + (0.5 * r_eq) ** 2
        )
        phi_raw = torch.sqrt(torch.sum(m_quiesc + m_necr) / (m_tot_sum + 1e-8))
        eta_raw = torch.sqrt(m_necr_sum / (m_tot_sum + 1e-8))

        non_empty = m_tot_sum >= 1e-6
        zero_s = torch.zeros((), device=device, dtype=dtype)
        r_eff = torch.where(non_empty, r_eff_raw, zero_s)
        phi = torch.where(non_empty, phi_raw, zero_s)
        eta = torch.where(non_empty, eta_raw, zero_s)
        r_inhib = phi * r_eff
        r_necr = eta * r_eff

        diff = r_i.unsqueeze(1) - r_centers.unsqueeze(0)  # [N, B]
        kern = torch.exp(-0.5 * (diff / sigma_bin).pow(2)) * gauss_norm

        rho_prol = torch.sum(m_prol.unsqueeze(1) * kern, dim=0) / annulus_area
        rho_quiesc = torch.sum(m_quiesc.unsqueeze(1) * kern, dim=0) / annulus_area
        rho_necr = torch.sum(m_necr.unsqueeze(1) * kern, dim=0) / annulus_area

        return {
            "M_alive": m_alive_sum,
            "M_necr": m_necr_sum,
            "M_tot": m_tot_sum,
            "R_eff": r_eff,
            "phi": phi,
            "eta": eta,
            "R_inhib": r_inhib,
            "R_necr": r_necr,
            "rho_prol": rho_prol,
            "rho_quiesc": rho_quiesc,
            "rho_necr": rho_necr,
            "r_centers": r_centers,
        }

    # NumPy path
    x_np = np.asarray(x, dtype=np.float64)
    w_np = np.asarray(w, dtype=np.float64)
    d_np = np.asarray(d, dtype=np.float64)
    rp_np = np.asarray(r_prol, dtype=np.float64)
    rd_np = np.asarray(r_death, dtype=np.float64)

    r_centers_np = (np.arange(n_bins, dtype=np.float64) + 0.5) * dr
    annulus_area_np = 2.0 * math.pi * r_centers_np * dr

    if x_np.shape[0] == 0:
        zero_b = np.zeros((n_bins,), dtype=np.float64)
        return {
            "M_alive": 0.0,
            "M_necr": 0.0,
            "M_tot": 0.0,
            "R_eff": 0.0,
            "phi": 0.0,
            "eta": 0.0,
            "R_inhib": 0.0,
            "R_necr": 0.0,
            "rho_prol": zero_b.copy(),
            "rho_quiesc": zero_b.copy(),
            "rho_necr": zero_b.copy(),
            "r_centers": r_centers_np,
        }

    m = np.clip(w_np + d_np, 0.0, 1.0)
    if hard_mode:
        a = (w_np > 0.15).astype(np.float64)
    else:
        a = (w_np / (w_np + 1e-4)) * _sigmoid_np(beta_obs * (w_np - 0.15))

    p = a * _sigmoid_np(beta_obs * (rp_np - rd_np - 0.08))
    q = a - p

    m_prol = p * m
    m_quiesc = q * m
    m_necr = (1.0 - a) * m

    m_alive_sum = float(np.sum(m_prol + m_quiesc))
    m_necr_sum = float(np.sum(m_necr))
    m_tot_sum = float(np.sum(m))

    x_bar = np.sum(m[:, None] * x_np, axis=0) / (m_tot_sum + 1e-8)
    r_i = np.sqrt(np.sum((x_np - x_bar[None, :]) ** 2, axis=-1) + 1e-10)

    if m_tot_sum < 1e-6:
        r_eff = 0.0
        phi = 0.0
        eta = 0.0
    else:
        r_eff = float(math.sqrt(2.0 * float(np.sum(m * (r_i ** 2))) / (m_tot_sum + 1e-8) + (0.5 * r_eq) ** 2))
        phi = float(math.sqrt(float(np.sum(m_quiesc + m_necr)) / (m_tot_sum + 1e-8)))
        eta = float(math.sqrt(m_necr_sum / (m_tot_sum + 1e-8)))

    r_inhib = phi * r_eff
    r_necr = eta * r_eff

    diff = r_i[:, None] - r_centers_np[None, :]
    kern = np.exp(-0.5 * (diff / sigma_bin) ** 2) * gauss_norm

    rho_prol_np = np.sum(m_prol[:, None] * kern, axis=0) / annulus_area_np
    rho_quiesc_np = np.sum(m_quiesc[:, None] * kern, axis=0) / annulus_area_np
    rho_necr_np = np.sum(m_necr[:, None] * kern, axis=0) / annulus_area_np

    return {
        "M_alive": m_alive_sum,
        "M_necr": m_necr_sum,
        "M_tot": m_tot_sum,
        "R_eff": r_eff,
        "phi": phi,
        "eta": eta,
        "R_inhib": r_inhib,
        "R_necr": r_necr,
        "rho_prol": rho_prol_np,
        "rho_quiesc": rho_quiesc_np,
        "rho_necr": rho_necr_np,
        "r_centers": r_centers_np,
    }
