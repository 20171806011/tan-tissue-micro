"""Tri-Modal Verifier Trust Diagnostics (O(N) scalable to 10^6+ cells).

Implements the three strictly complementary O(N) trust-region monitors from
Track 3 Section 3.3 & Guardrail G4:
  1. Conservation & Positivity Residual Monitor (R_cons):
     Catches negative V_max, negative rates, nutrient/drug bound excess, PDE
     positivity breaches, and NaN/Inf collapses (identically 0.0 on physics-
     locked M3TANCell with Patankar-IMEX).
  2. Sensory Manifold, TAN-I Collision Jacobian & Latent Saturation (D_OOD):
     Combines 95th-percentile regularized sensory Mahalanobis distance (d_u),
     O(1)-subsampled TAN-I history-window collision sensitivity (K_col), and
     latent saturation ratio (eta_z = ||z||_inf / (B_z + 1e-8)).
  3. Deep-Ensemble Epistemic Disagreement (sigma_ens):
     Normalized macroscopic + phenotypic spread across K >= 2 independent seeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tan_tissue.models import (
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_MAX_CAP,
)


ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[Any], float, int]


def _to_np64(arr: ArrayLike) -> np.ndarray:
    """Convert a PyTorch tensor, NumPy array, or sequence into a float64 ndarray."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def _relative_or_abs_excess(max_val: float, bound: float, tol: float) -> float:
    """Compute relative excess over `bound`, switching cleanly to absolute near 0."""
    if not (math.isfinite(max_val) and math.isfinite(bound)):
        return 0.0
    if bound <= 1e-8:
        return max(0.0, max_val - max(0.0, bound) - tol)
    return max(0.0, (max_val / bound) - 1.0 - tol)


def compute_conservation_residual(
    V_max: ArrayLike,
    r_prol: ArrayLike,
    r_death: ArrayLike,
    c_grid: ArrayLike,
    p_grid: ArrayLike,
    c_max_bound: float,
    *,
    p_max_bound: Optional[float] = None,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Compute O(N + G^2) conservation, rate-sign, positivity, and finiteness residual.

    Returns a dictionary containing ``R_cons`` and its six decomposed terms.
    Explicitly masks non-finite values before min/max/comparison so NaN/Inf
    never silently evaluates to 0.0.
    """
    v_arr = _to_np64(V_max).reshape(-1)
    rp_arr = _to_np64(r_prol).reshape(-1)
    rd_arr = _to_np64(r_death).reshape(-1)
    c_arr = _to_np64(c_grid)
    p_arr = _to_np64(p_grid)

    v_fin_mask = np.isfinite(v_arr)
    rp_fin_mask = np.isfinite(rp_arr)
    rd_fin_mask = np.isfinite(rd_arr)
    c_fin_mask = np.isfinite(c_arr)
    p_fin_mask = np.isfinite(p_arr)

    total_elems = (
        v_arr.size + rp_arr.size + rd_arr.size + c_arr.size + p_arr.size
    )
    nonfinite_count = int(
        np.sum(~v_fin_mask)
        + np.sum(~rp_fin_mask)
        + np.sum(~rd_fin_mask)
        + np.sum(~c_fin_mask)
        + np.sum(~p_fin_mask)
    )
    nonfinite_violation = (
        float(nonfinite_count / total_elems) if total_elems > 0 else 0.0
    )

    c_bound_f = float(c_max_bound)
    if not math.isfinite(c_bound_f):
        nonfinite_violation = max(nonfinite_violation, 1.0)
    p_bound_f: Optional[float] = None
    if p_max_bound is not None:
        p_bound_f = float(p_max_bound)
        if not math.isfinite(p_bound_f):
            nonfinite_violation = max(nonfinite_violation, 1.0)

    v_fin = v_arr[v_fin_mask]
    rp_fin = rp_arr[rp_fin_mask]
    rd_fin = rd_arr[rd_fin_mask]
    c_fin = c_arr[c_fin_mask]
    p_fin = p_arr[p_fin_mask]

    neg_vmax_frac = float(np.mean(v_fin < 0.0)) if v_fin.size > 0 else 0.0
    neg_rate_frac = (
        (float(np.mean(rp_fin < 0.0)) if rp_fin.size > 0 else 0.0)
        + (float(np.mean(rd_fin < 0.0)) if rd_fin.size > 0 else 0.0)
    )

    tol_f = float(tol)
    if c_fin.size > 0 and math.isfinite(c_bound_f):
        nutrient_excess = _relative_or_abs_excess(
            float(np.max(c_fin)), c_bound_f, tol_f
        )
    else:
        nutrient_excess = 0.0

    if p_bound_f is not None and p_fin.size > 0 and math.isfinite(p_bound_f):
        drug_excess = _relative_or_abs_excess(
            float(np.max(p_fin)), p_bound_f, tol_f
        )
    else:
        drug_excess = 0.0

    c_min_val = float(np.min(c_fin)) if c_fin.size > 0 else 0.0
    p_min_val = float(np.min(p_fin)) if p_fin.size > 0 else 0.0
    positivity_violation = float(max(0.0, -c_min_val, -p_min_val))

    r_cons = float(
        nonfinite_violation
        + neg_vmax_frac
        + neg_rate_frac
        + nutrient_excess
        + drug_excess
        + positivity_violation
    )
    return {
        "R_cons": r_cons,
        "nonfinite_violation": float(nonfinite_violation),
        "neg_vmax_frac": float(neg_vmax_frac),
        "neg_rate_frac": float(neg_rate_frac),
        "nutrient_excess": float(nutrient_excess),
        "drug_excess": float(drug_excess),
        "positivity_violation": float(positivity_violation),
    }


def compute_latent_bound_Bz(model_or_weights: Any) -> Optional[float]:
    """Compute exact dissipative equilibrium ball radius B_z = max_j (alpha_{z,j} / lambda_j).

    Returns ``None`` for non-dissipative or memoryless models (M0/M1).
    """
    if model_or_weights is None:
        return None

    # Extracted NumPy weights (M3NumpyWeights or compatible struct)
    if hasattr(model_or_weights, "model_kind") and not isinstance(
        model_or_weights, nn.Module
    ):
        kind = str(getattr(model_or_weights, "model_kind", ""))
        if kind not in ("M3", "M2"):
            return None
        alpha_z = getattr(model_or_weights, "alpha_z", None)
        lam = getattr(model_or_weights, "lam", None)
        if alpha_z is None or lam is None:
            return None
        az_np = np.asarray(alpha_z, dtype=np.float64)
        lam_np = np.asarray(lam, dtype=np.float64)
        return float(np.max(az_np / np.maximum(lam_np, 1e-12)))

    # PyTorch _BaseTANCell (M3TANCell / M2NoMetricTAN)
    if hasattr(model_or_weights, "alpha_z_raw") and hasattr(
        model_or_weights, "lambda_raw"
    ):
        with torch.no_grad():
            alpha_z = F.softplus(model_or_weights.alpha_z_raw)
            lam = 0.10 + F.softplus(model_or_weights.lambda_raw)
            lmax = getattr(model_or_weights, "lambda_max", None)
            if lmax is not None:
                lam = torch.clamp(lam, max=float(lmax))
            return float((alpha_z / torch.clamp(lam, min=1e-12)).max().item())

    return None


@dataclass(frozen=True)
class SensoryManifoldReference:
    """Regularized 4D sensory manifold statistics (mean & precision matrix)."""

    mean: np.ndarray
    inv_cov: np.ndarray
    reg: float
    n_samples: int


def fit_sensory_manifold(
    u_samples: ArrayLike, reg: float = 1e-4
) -> SensoryManifoldReference:
    """Fit mean and regularized precision matrix on training sensory vectors u in R^4."""
    u_arr = _to_np64(u_samples)
    if u_arr.ndim == 1:
        if u_arr.shape == (4,):
            u_arr = u_arr.reshape(1, 4)
        else:
            raise ValueError(
                f"Expected u_samples of shape [N, 4] or (4,), got {u_arr.shape}."
            )
    elif u_arr.ndim != 2 or u_arr.shape[1] != 4:
        raise ValueError(
            f"Expected u_samples of shape [N, 4], got {u_arr.shape}."
        )

    n_ref = int(u_arr.shape[0])
    if n_ref < 1:
        raise ValueError("u_samples must contain at least 1 sample (N_ref >= 1).")
    if not np.all(np.isfinite(u_arr)):
        raise ValueError("u_samples must be finite.")

    reg_f = float(reg)
    if not math.isfinite(reg_f) or reg_f <= 0.0:
        raise ValueError(f"reg must be finite and > 0, got {reg!r}.")

    mean = np.mean(u_arr, axis=0)
    if n_ref > 1:
        cov = np.cov(u_arr, rowvar=False, ddof=0)
    else:
        cov = np.zeros((4, 4), dtype=np.float64)
    inv_cov = np.linalg.inv(cov + reg_f * np.eye(4, dtype=np.float64))
    return SensoryManifoldReference(
        mean=np.ascontiguousarray(mean, dtype=np.float64),
        inv_cov=np.ascontiguousarray(inv_cov, dtype=np.float64),
        reg=reg_f,
        n_samples=n_ref,
    )


def compute_sensory_mahalanobis(
    u: ArrayLike,
    ref: SensoryManifoldReference,
    quantile: float = 0.95,
) -> float:
    """Compute O(N) quantile of regularized Mahalanobis distance to `ref`."""
    u_arr = _to_np64(u)
    if u_arr.ndim == 1:
        if u_arr.size == 0:
            return 0.0
        if u_arr.shape == (4,):
            u_arr = u_arr.reshape(1, 4)
        else:
            raise ValueError(
                f"Expected u of shape [N, 4] or (4,), got {u_arr.shape}."
            )
    elif u_arr.ndim != 2 or u_arr.shape[1] != 4:
        raise ValueError(f"Expected u of shape [N, 4], got {u_arr.shape}.")

    if u_arr.shape[0] == 0:
        return 0.0

    diff = u_arr - ref.mean[None, :]
    quad = np.einsum("ni,ij,nj->n", diff, ref.inv_cov, diff)
    d = np.sqrt(np.maximum(0.0, quad))
    if not np.all(np.isfinite(d)):
        return float("inf")
    return float(np.quantile(d, float(quantile)))


def compute_collision_jacobian(
    model_or_weights: Any,
    u: ArrayLike,
    z: ArrayLike,
    H: ArrayLike,
    dt: float,
    *,
    max_probes: int = 64,
    delta_H: float = 0.25,
    caps: Optional[Tuple[float, float, float, float]] = None,
) -> float:
    """Compute O(1)-subsampled TAN-I history-window collision sensitivity K_col."""
    u_np = _to_np64(u)
    z_np = _to_np64(z)
    H_np = _to_np64(H)

    if u_np.ndim != 2 or u_np.shape[1] != 4:
        raise ValueError(f"Expected u of shape [N, 4], got {u_np.shape}.")
    if z_np.ndim != 2:
        raise ValueError(f"Expected z of shape [N, d_z], got {z_np.shape}.")
    if H_np.ndim != 3 or H_np.shape[2] != 4:
        raise ValueError(f"Expected H of shape [N, W, 4], got {H_np.shape}.")
    if not (u_np.shape[0] == z_np.shape[0] == H_np.shape[0]):
        raise ValueError(
            f"Batch size mismatch across u={u_np.shape[0]}, z={z_np.shape[0]}, H={H_np.shape[0]}."
        )

    n = int(u_np.shape[0])
    W = int(H_np.shape[1])
    if n == 0 or W <= 1 or max_probes < 1:
        return 0.0

    norm_dH = math.sqrt((W - 1) * 4) * abs(float(delta_H))
    if norm_dH <= 0.0:
        return 0.0

    n_probe = min(n, int(max_probes))
    idx = np.linspace(0, n - 1, n_probe, dtype=int)
    u_sub = np.ascontiguousarray(u_np[idx], dtype=np.float64)
    z_sub = np.ascontiguousarray(z_np[idx], dtype=np.float64)
    H_sub = np.ascontiguousarray(H_np[idx], dtype=np.float64)

    H_alt = H_sub.copy()
    H_alt[:, :-1, :] = H_sub[:, :-1, :] + float(delta_H)

    caps_eff = (
        caps
        if caps is not None
        else (
            DEFAULT_V_MAX_CAP,
            DEFAULT_R_PROL_CAP,
            DEFAULT_R_DEATH_CAP,
            DEFAULT_CHI_CAP,
        )
    )
    dt_f = float(dt)

    if hasattr(model_or_weights, "model_kind") and not isinstance(
        model_or_weights, nn.Module
    ):
        from tan_tissue.hard_rollout import hard_tan_step

        _, _, out_base = hard_tan_step(u_sub, z_sub, H_sub, model_or_weights, dt_f)
        _, _, out_alt = hard_tan_step(u_sub, z_sub, H_alt, model_or_weights, dt_f)
        rate_keys = ("V_max", "r_prol", "r_death", "chi")
        sq_sum = np.zeros((n_probe,), dtype=np.float64)
        for j, key in enumerate(rate_keys):
            diff = (out_alt[key] - out_base[key]) / float(caps_eff[j])
            sq_sum += diff * diff
        return float(np.mean(np.sqrt(sq_sum)) / norm_dH)

    if isinstance(model_or_weights, nn.Module):
        p_first = next(model_or_weights.parameters(), None)
        dtype = p_first.dtype if p_first is not None else torch.float32
        device = p_first.device if p_first is not None else torch.device("cpu")
        u_t = torch.as_tensor(u_sub, dtype=dtype, device=device)
        z_t = torch.as_tensor(z_sub, dtype=dtype, device=device)
        H_t = torch.as_tensor(H_sub, dtype=dtype, device=device)
        H_alt_t = torch.as_tensor(H_alt, dtype=dtype, device=device)
        with torch.no_grad():
            _, _, out_base_t = model_or_weights.forward_step(u_t, z_t, H_t, dt_f)
            _, _, out_alt_t = model_or_weights.forward_step(u_t, z_t, H_alt_t, dt_f)
            rate_keys = ("V_max", "r_prol", "r_death", "chi")
            sq_sum = np.zeros((n_probe,), dtype=np.float64)
            for j, key in enumerate(rate_keys):
                db = out_base_t[key].detach().cpu().numpy().astype(np.float64)
                da = out_alt_t[key].detach().cpu().numpy().astype(np.float64)
                diff = (da - db) / float(caps_eff[j])
                sq_sum += diff * diff
        return float(np.mean(np.sqrt(sq_sum)) / norm_dH)

    raise TypeError(
        f"Unsupported model_or_weights type for collision Jacobian: {type(model_or_weights)!r}"
    )


def compute_ood_diagnostics(
    u: ArrayLike,
    z: ArrayLike,
    H: ArrayLike,
    model_or_weights: Any,
    manifold_ref: SensoryManifoldReference,
    dt: float = 0.25,
    *,
    d_u_id: float = 1.0,
    K_col_id: float = 1.0,
    w_u: float = 1.0,
    w_c: float = 0.5,
    w_z: float = 1.0,
    quantile: float = 0.95,
    max_probes: int = 64,
    delta_H: float = 0.25,
    B_z_ref: float = 1.0,
) -> Dict[str, float]:
    """Compute composite O(N) OOD divergence score D_OOD and its 3 sub-metrics."""
    d_u = compute_sensory_mahalanobis(u, manifold_ref, quantile=quantile)
    k_col = compute_collision_jacobian(
        model_or_weights,
        u,
        z,
        H,
        dt,
        max_probes=max_probes,
        delta_H=delta_H,
    )
    bz_opt = compute_latent_bound_Bz(model_or_weights)
    bz = float(bz_opt) if bz_opt is not None else float(B_z_ref)

    z_np = _to_np64(z)
    if z_np.size == 0:
        z_inf = 0.0
    elif not np.all(np.isfinite(z_np)):
        z_inf = float("inf")
    else:
        z_inf = float(np.max(np.abs(z_np)))
    eta_z = float(z_inf / (bz + 1e-8))

    d_ood = float(
        float(w_u) * (d_u / max(float(d_u_id), 1e-8))
        + float(w_c) * (k_col / max(float(K_col_id), 1e-8))
        + float(w_z) * max(0.0, eta_z - 1.0)
    )
    return {
        "D_OOD": d_ood,
        "d_u": float(d_u),
        "K_col": float(k_col),
        "eta_z": float(eta_z),
        "B_z": float(bz),
    }


def _normalize_rate_seed_array(arr: ArrayLike, name: str) -> np.ndarray:
    a = _to_np64(arr)
    if a.ndim == 2:
        a = a[None, :, :]
    elif a.ndim != 3:
        raise ValueError(
            f"Expected {name} of shape [K, N] or [T, K, N], got {a.shape}."
        )
    return a


def compute_ensemble_disagreement(
    M_alive_per_seed: ArrayLike,
    r_prol_per_seed: Optional[ArrayLike] = None,
    r_death_per_seed: Optional[ArrayLike] = None,
    *,
    r_prol_cap: float = 0.60,
    r_death_cap: float = 0.80,
    M_floor: float = 25.0,
) -> Dict[str, float]:
    """Compute O(KN) multi-seed ensemble disagreement sigma_ens = macro_spread + pheno_spread."""
    m_arr = _to_np64(M_alive_per_seed)
    if m_arr.ndim == 1:
        m_arr = m_arr[None, :]
    elif m_arr.ndim != 2:
        raise ValueError(
            f"Expected M_alive_per_seed of shape [K] or [T, K], got {m_arr.shape}."
        )

    if m_arr.shape[0] == 0 or m_arr.shape[1] < 2:
        macro_spread = 0.0
    else:
        std_m = np.std(m_arr, axis=1, ddof=0)
        mean_m = np.mean(m_arr, axis=1)
        macro_spread = float(np.mean(std_m / np.maximum(mean_m, float(M_floor))))

    pheno_spread = 0.0
    if r_prol_per_seed is not None:
        rp = _normalize_rate_seed_array(r_prol_per_seed, "r_prol_per_seed")
        if rp.shape[0] > 0 and rp.shape[1] >= 2 and rp.shape[2] > 0:
            pheno_spread += float(
                np.mean(np.std(rp, axis=1, ddof=0)) / max(float(r_prol_cap), 1e-12)
            )
    if r_death_per_seed is not None:
        rd = _normalize_rate_seed_array(r_death_per_seed, "r_death_per_seed")
        if rd.shape[0] > 0 and rd.shape[1] >= 2 and rd.shape[2] > 0:
            pheno_spread += float(
                np.mean(np.std(rd, axis=1, ddof=0)) / max(float(r_death_cap), 1e-12)
            )

    sigma_ens = float(macro_spread + pheno_spread)
    return {
        "sigma_ens": sigma_ens,
        "macro_spread": float(macro_spread),
        "pheno_spread": float(pheno_spread),
    }


@dataclass(frozen=True)
class TrustReport:
    """Unified tri-modal trust verdict for one simulation step or rollout."""

    R_cons: float
    D_OOD: float
    sigma_ens: float
    d_u: float
    K_col: float
    eta_z: float
    B_z: Optional[float]
    macro_spread: float
    pheno_spread: float
    trusted: bool
    details: Dict[str, float]


class TriModalTrustMonitor:
    """Stateful O(N) Tri-Modal Verifier Trust Monitor (R_cons, D_OOD, sigma_ens)."""

    def __init__(
        self,
        tau_cons: float = 1e-6,
        tau_ood: float = 3.0,
        tau_ens: float = 0.25,
        w_u: float = 1.0,
        w_c: float = 0.5,
        w_z: float = 1.0,
    ) -> None:
        self.tau_cons = float(tau_cons)
        self.tau_ood = float(tau_ood)
        self.tau_ens = float(tau_ens)
        self.w_u = float(w_u)
        self.w_c = float(w_c)
        self.w_z = float(w_z)
        self.manifold_ref: Optional[SensoryManifoldReference] = None
        self.d_u_id: float = 1.0
        self.K_col_id: float = 1.0

    def fit_reference(
        self,
        u_samples: ArrayLike,
        model_or_weights: Optional[Any] = None,
        z: Optional[ArrayLike] = None,
        H: Optional[ArrayLike] = None,
        dt: float = 0.25,
        reg: float = 1e-4,
    ) -> SensoryManifoldReference:
        """Calibrate ID sensory manifold reference and normalization baselines."""
        self.manifold_ref = fit_sensory_manifold(u_samples, reg=reg)
        d_u_val = compute_sensory_mahalanobis(
            u_samples, self.manifold_ref, quantile=0.95
        )
        self.d_u_id = float(max(d_u_val, 1e-4))
        if model_or_weights is not None and z is not None and H is not None:
            k_col_val = compute_collision_jacobian(
                model_or_weights, u_samples, z, H, dt
            )
            self.K_col_id = float(k_col_val) if k_col_val > 1e-8 else 1.0
        else:
            self.K_col_id = 1.0
        return self.manifold_ref

    def evaluate_step(
        self,
        *,
        V_max: ArrayLike,
        r_prol: ArrayLike,
        r_death: ArrayLike,
        c_grid: ArrayLike,
        p_grid: ArrayLike,
        c_max_bound: float,
        p_max_bound: Optional[float] = None,
        u: Optional[ArrayLike] = None,
        z: Optional[ArrayLike] = None,
        H: Optional[ArrayLike] = None,
        model_or_weights: Optional[Any] = None,
        dt: float = 0.25,
        M_alive_per_seed: Optional[ArrayLike] = None,
        r_prol_per_seed: Optional[ArrayLike] = None,
        r_death_per_seed: Optional[ArrayLike] = None,
    ) -> TrustReport:
        """Evaluate all three trust-diagnostic modalities on the current step."""
        cons = compute_conservation_residual(
            V_max=V_max,
            r_prol=r_prol,
            r_death=r_death,
            c_grid=c_grid,
            p_grid=p_grid,
            c_max_bound=c_max_bound,
            p_max_bound=p_max_bound,
        )
        r_cons = cons["R_cons"]

        b_z = (
            compute_latent_bound_Bz(model_or_weights)
            if model_or_weights is not None
            else None
        )

        if u is not None:
            if self.manifold_ref is None:
                raise ValueError(
                    "TriModalTrustMonitor.fit_reference() must be called before passing `u` to evaluate_step()."
                )
            if model_or_weights is not None and z is not None and H is not None:
                ood = compute_ood_diagnostics(
                    u=u,
                    z=z,
                    H=H,
                    model_or_weights=model_or_weights,
                    manifold_ref=self.manifold_ref,
                    dt=dt,
                    d_u_id=self.d_u_id,
                    K_col_id=self.K_col_id,
                    w_u=self.w_u,
                    w_c=self.w_c,
                    w_z=self.w_z,
                )
                d_ood = ood["D_OOD"]
                d_u = ood["d_u"]
                k_col = ood["K_col"]
                eta_z = ood["eta_z"]
            else:
                d_u = compute_sensory_mahalanobis(u, self.manifold_ref)
                k_col = 0.0
                if z is not None:
                    z_np = _to_np64(z)
                    z_inf = (
                        0.0
                        if z_np.size == 0
                        else (
                            float(np.max(np.abs(z_np)))
                            if np.all(np.isfinite(z_np))
                            else float("inf")
                        )
                    )
                    bz_eff = float(b_z) if b_z is not None else 1.0
                    eta_z = float(z_inf / (bz_eff + 1e-8))
                else:
                    eta_z = 0.0
                d_ood = float(
                    self.w_u * (d_u / max(self.d_u_id, 1e-8))
                    + self.w_z * max(0.0, eta_z - 1.0)
                )
        else:
            d_u = 0.0
            k_col = 0.0
            if z is not None:
                z_np = _to_np64(z)
                z_inf = (
                    0.0
                    if z_np.size == 0
                    else (
                        float(np.max(np.abs(z_np)))
                        if np.all(np.isfinite(z_np))
                        else float("inf")
                    )
                )
                bz_eff = float(b_z) if b_z is not None else 1.0
                eta_z = float(z_inf / (bz_eff + 1e-8))
                d_ood = float(self.w_z * max(0.0, eta_z - 1.0))
            else:
                eta_z = 0.0
                d_ood = 0.0

        if M_alive_per_seed is not None:
            ens = compute_ensemble_disagreement(
                M_alive_per_seed=M_alive_per_seed,
                r_prol_per_seed=r_prol_per_seed,
                r_death_per_seed=r_death_per_seed,
            )
            sigma_ens = ens["sigma_ens"]
            macro_spread = ens["macro_spread"]
            pheno_spread = ens["pheno_spread"]
        else:
            sigma_ens = 0.0
            macro_spread = 0.0
            pheno_spread = 0.0

        trusted = bool(
            math.isfinite(r_cons)
            and math.isfinite(d_ood)
            and math.isfinite(sigma_ens)
            and (r_cons <= self.tau_cons)
            and (d_ood <= self.tau_ood)
            and (sigma_ens <= self.tau_ens)
        )

        details: Dict[str, float] = dict(cons)
        details.update(
            {
                "D_OOD": float(d_ood),
                "d_u": float(d_u),
                "K_col": float(k_col),
                "eta_z": float(eta_z),
                "d_u_id": float(self.d_u_id),
                "K_col_id": float(self.K_col_id),
                "sigma_ens": float(sigma_ens),
                "macro_spread": float(macro_spread),
                "pheno_spread": float(pheno_spread),
            }
        )
        if b_z is not None:
            details["B_z"] = float(b_z)

        return TrustReport(
            R_cons=float(r_cons),
            D_OOD=float(d_ood),
            sigma_ens=float(sigma_ens),
            d_u=float(d_u),
            K_col=float(k_col),
            eta_z=float(eta_z),
            B_z=b_z,
            macro_spread=float(macro_spread),
            pheno_spread=float(pheno_spread),
            trusted=trusted,
            details=details,
        )
