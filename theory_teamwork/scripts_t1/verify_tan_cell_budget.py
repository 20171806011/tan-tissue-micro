"""Verification Suite 3: TAN-Cell Parameter Budget & Constructive 1D Radial MCTS Rollout.

Verifies:
1. Exact layer-by-layer parameter accounting for TANCellConfig and TANCellNumpy
   matching SPEC.md Section 3.3.2 verbatim:
   - obs_proj, surprise, metric_attn, membrane (with W_drift o_t),
     phenotype_head (conditioned on [h_t; u_t]), and flux_head (conditioned on
     [h_t; u_t] with Michaelis-Menten uptake saturation & non-negative secretion).
   - Exact equality with closed-form formula:
     P = 3 d_h^2 + (M_in + 3 C_heads + K + M + 5) d_h + 3 C_heads + (K + M)(M_in + 1)
     giving P_canonical = 560 in [300, 1200].
   - Parameter sweep across (K, M, d_h, C_heads, W) confirming strict W-invariance
     and budget satisfaction in [300, 1200].
2. Constructive analytical-weight 1D radial MCTS rollout (N_cells = 50 radial shells
   coupled to M = 4 finite-volume reaction-diffusion fields: O2, Glucose, Lactate/H+,
   Paracrine), asserting all 5 physical checks from SPEC.md Section 3.4(3):
   - Check 1: Metabolic zoning emergence (Proliferating rim -> Quiescent -> Hypoxic -> Necrotic core)
   - Check 2: Michaelis-Menten concentration positivity (c_m >= 0 everywhere & uptake -> 0 as c_m -> 0+)
   - Check 3: Stationary differentiation under S_t = 0 via W_drift o_t and [h_t; u_t] readouts
   - Check 4: Hypoxia hysteresis retention vs memoryless Markov ablation collapse
   - Check 5: Surprise-gate homeostasis under sub-threshold noise (||o_t - mu||_inf <= eps)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

SEED = 20261225


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -60.0, 30.0))))


def _inv_softplus(y: float) -> float:
    if y > 30.0:
        return float(y)
    return float(math.log(math.expm1(max(y, 1e-12))))


def _inv_sigmoid(p: float) -> float:
    p_clip = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(math.log(p_clip / (1.0 - p_clip)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass
class TANCellConfig:
    """Configuration for the shared-weight TAN-Cell micro-model (SPEC.md §3.3.2)."""

    M: int = 4
    N_mech: int = 2
    K: int = 4
    d_h: int = 9
    C_heads: int = 3
    W: int = 6
    # Fixed biophysical saturation & flux capacity constants (non-trainable)
    K_m0: Tuple[float, ...] = (0.12, 0.15, 0.10, 0.10)
    V_cap: Tuple[float, ...] = (0.28, 0.24, 0.18, 0.10)
    uptake_indices: Tuple[int, ...] = (0, 1)
    secretion_indices: Tuple[int, ...] = (2, 3)

    @property
    def M_in(self) -> int:
        return self.M + self.N_mech

    @property
    def d_v(self) -> int:
        if self.d_h % self.C_heads != 0:
            raise ValueError(f"d_h={self.d_h} must be divisible by C_heads={self.C_heads}")
        return self.d_h // self.C_heads


def closed_form_parameter_count(cfg: TANCellConfig) -> int:
    """Exact closed-form parameter count from SPEC.md §3.3.2."""
    M_in = cfg.M_in
    d_h = cfg.d_h
    C = cfg.C_heads
    K = cfg.K
    M = cfg.M
    return 3 * (d_h ** 2) + (M_in + 3 * C + K + M + 5) * d_h + 3 * C + (K + M) * (M_in + 1)


class TANCellNumpy:
    """Pure NumPy implementation of TAN-Cell matching SPEC.md §3.3.2 verbatim."""

    def __init__(self, cfg: TANCellConfig, seed: int = SEED) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        M_in = cfg.M_in
        d_h = cfg.d_h
        C = cfg.C_heads
        d_v = cfg.d_v
        K = cfg.K
        M = cfg.M

        self.params: Dict[str, np.ndarray] = {
            # 1. Input Encoder (obs_proj)
            "W_enc": rng.normal(0.0, 0.1, size=(d_h, M_in)),
            "b_enc": np.zeros(d_h, dtype=float),
            # 2. Symmetric Surprise Shock Gate (surprise)
            "eps_raw": np.full(d_h, _inv_softplus(0.025), dtype=float),
            "w_S": np.ones(d_h, dtype=float),
            # 3. Multi-Head 1D Metric Attention (metric_attn)
            "w_qh": rng.normal(0.0, 0.1, size=(C, d_h)),
            "w_qo": rng.normal(0.0, 0.1, size=(C, d_h)),
            "b_q": np.zeros(C, dtype=float),
            "w_k": rng.normal(0.0, 0.1, size=(C, d_h)),
            "b_k": np.zeros(C, dtype=float),
            "beta_raw": np.zeros(C, dtype=float),
            "W_v": rng.normal(0.0, 0.1, size=(C, d_v, d_h)),
            # 4. Dissipative Leaky Membrane + Direct Markovian Drift (membrane)
            "lambda_raw": np.zeros(d_h, dtype=float),
            "W_drift": np.zeros((d_h, d_h), dtype=float),
            "W_rec": np.zeros((d_h, d_h), dtype=float),
            "b_h": np.zeros(d_h, dtype=float),
            # 5. Environment-Conditioned Phenotype Logit Readout (phenotype_head)
            "W_phen": rng.normal(0.0, 0.1, size=(K, d_h + M_in)),
            "b_phen": np.zeros(K, dtype=float),
            # 6. Environment-Conditioned Physical Flux Readout (flux_head)
            "W_flux": rng.normal(0.0, 0.1, size=(M, d_h + M_in)),
            "b_flux": np.zeros(M, dtype=float),
        }

    def layer_parameter_counts(self) -> Dict[str, int]:
        p = self.params
        counts = {
            "obs_proj": int(p["W_enc"].size + p["b_enc"].size),
            "surprise": int(p["eps_raw"].size + p["w_S"].size),
            "metric_attn": int(
                p["w_qh"].size
                + p["w_qo"].size
                + p["b_q"].size
                + p["w_k"].size
                + p["b_k"].size
                + p["beta_raw"].size
                + p["W_v"].size
            ),
            "membrane": int(
                p["lambda_raw"].size
                + p["W_drift"].size
                + p["W_rec"].size
                + p["b_h"].size
            ),
            "phenotype_head": int(p["W_phen"].size + p["b_phen"].size),
            "flux_head": int(p["W_flux"].size + p["b_flux"].size),
        }
        counts["total"] = int(sum(counts.values()))
        return counts

    def total_parameters(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def encode_obs(self, u: np.ndarray) -> np.ndarray:
        """Encode u of shape (..., M_in) -> o of shape (..., d_h)."""
        return u @ self.params["W_enc"].T + self.params["b_enc"]

    def init_state(self, n_cells: int, u_init: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (h_prev [N, d_h], H_obs [N, W, d_h])."""
        d_h = self.cfg.d_h
        W = self.cfg.W
        h = np.zeros((n_cells, d_h), dtype=float)
        if u_init is None:
            H = np.zeros((n_cells, W, d_h), dtype=float)
        else:
            o_init = self.encode_obs(u_init)
            H = np.repeat(o_init[:, None, :], W, axis=1)
        return h, H

    def step(
        self,
        u_t: np.ndarray,
        h_prev: np.ndarray,
        H_prev: np.ndarray,
        markov_ablation: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Advance batch of N cells by one step under SPEC.md §3.3.2 equations.

        u_t: (N, M_in)
        h_prev: (N, d_h)
        H_prev: (N, W, d_h) containing [o_{t-W}, ..., o_{t-1}]
        """
        p = self.params
        cfg = self.cfg
        N = u_t.shape[0]

        # 1. Input encoder (obs_proj)
        o_t = self.encode_obs(u_t)  # (N, d_h)
        if markov_ablation:
            H_t = np.repeat(o_t[:, None, :], cfg.W, axis=1)
            h_in = np.zeros_like(h_prev)
        else:
            H_t = np.concatenate([H_prev[:, 1:, :], o_t[:, None, :]], axis=1)  # (N, W, d_h)
            h_in = h_prev

        # 2. Symmetric Surprise Shock Gate (surprise)
        mu_t = np.mean(H_t, axis=1)  # (N, d_h)
        eps = _softplus(p["eps_raw"])  # (d_h,)
        S_t = np.maximum(0.0, np.abs(o_t - mu_t) - eps[None, :])  # (N, d_h)
        g_t = np.tanh(p["w_S"][None, :] * S_t)  # (N, d_h)

        # 3. Multi-Head 1D Metric Attention (metric_attn)
        beta = _softplus(p["beta_raw"])  # (C,)
        C_heads_out = []
        attn_weights_list = []
        for c in range(cfg.C_heads):
            q_c = (
                h_in @ p["w_qh"][c]
                + o_t @ p["w_qo"][c]
                + p["b_q"][c]
            )  # (N,)
            k_c = H_t @ p["w_k"][c] + p["b_k"][c]  # (N, W)
            logits_c = -beta[c] * ((q_c[:, None] - k_c) ** 2)  # (N, W)
            alpha_c = _softmax(logits_c, axis=1)  # (N, W)
            # v_{t-tau}^{(c)} = W_v^{(c)} o_{t-tau} -> (N, W, d_v)
            v_c = np.einsum("vd,nwd->nwv", p["W_v"][c], H_t)
            ctx_c = np.einsum("nw,nwv->nv", alpha_c, v_c)  # (N, d_v)
            C_heads_out.append(ctx_c)
            attn_weights_list.append(alpha_c)
        C_t = np.concatenate(C_heads_out, axis=1)  # (N, d_h)

        # 4. Dissipative Leaky Membrane + Direct Markovian Drift (membrane)
        lam = _sigmoid(p["lambda_raw"])  # (d_h,)
        markov_drift = (
            o_t @ p["W_drift"].T
            + np.tanh(h_in) @ p["W_rec"].T
            + p["b_h"][None, :]
        )
        if markov_ablation:
            h_t = markov_drift
        else:
            h_t = lam[None, :] * h_in + markov_drift + g_t * C_t

        # 5. Environment-Conditioned Phenotype Logit Readout (phenotype_head)
        hu = np.concatenate([h_t, u_t], axis=1)  # (N, d_h + M_in)
        phen_logits = hu @ p["W_phen"].T + p["b_phen"][None, :]  # (N, K)
        pi_t = _softmax(phen_logits, axis=1)  # (N, K)

        # 6. Environment-Conditioned Physical Flux Readout (flux_head)
        ell_t = hu @ p["W_flux"].T + p["b_flux"][None, :]  # (N, M)
        sig_ell = _sigmoid(ell_t)
        J_t = np.zeros((N, cfg.M), dtype=float)
        c_fields = np.maximum(u_t[:, :cfg.M], 0.0)
        for m in cfg.uptake_indices:
            K_m0 = cfg.K_m0[m]
            V_cap = cfg.V_cap[m]
            mm_sat = c_fields[:, m] / (K_m0 + c_fields[:, m])
            J_t[:, m] = -V_cap * sig_ell[:, m] * mm_sat
        for m in cfg.secretion_indices:
            S_cap = cfg.V_cap[m]
            J_t[:, m] = S_cap * sig_ell[:, m]

        aux = {
            "o_t": o_t,
            "S_t": S_t,
            "g_t": g_t,
            "C_t": C_t,
            "pi_t": pi_t,
            "phen_logits": phen_logits,
            "J_t": J_t,
            "alpha": np.stack(attn_weights_list, axis=1),  # (N, C_heads, W)
        }
        return h_t, H_t, aux


def build_constructive_biophysical_cell(cfg: TANCellConfig | None = None) -> TANCellNumpy:
    """Construct TAN-Cell with explicit analytical biophysical weights (no training)."""
    if cfg is None:
        cfg = TANCellConfig()
    cell = TANCellNumpy(cfg, seed=SEED)
    p = cell.params

    # Zero all parameters first for clean analytical construction
    for arr in p.values():
        arr.fill(0.0)

    # 1. Input encoder (obs_proj):
    # u = [O2, Glc, Lac, Para, density, contact]
    # o[0..5] = u[0..5]; o[6] = 1 - O2 (hypoxia complement); o[7] = 1 - Glc; o[8] = 1.0
    for j in range(6):
        p["W_enc"][j, j] = 1.0
    p["W_enc"][6, 0] = -1.0
    p["b_enc"][6] = 1.0
    p["W_enc"][7, 1] = -1.0
    p["b_enc"][7] = 1.0
    p["b_enc"][8] = 1.0

    # 2. Symmetric surprise gate: dead-zone eps = 0.025 on all channels
    p["eps_raw"][:] = _inv_softplus(0.025)
    p["w_S"][:] = 6.0
    p["w_S"][0] = 12.0  # sensitive to acute O2 shifts (hypoxia / re-oxygenation)

    # 3. Multi-head 1D metric attention (3 heads, d_v = 3):
    # Head 0 -> C_t[0:3]: Intermediate Hypoxic-Primed detector around O2 = 0.35
    p["w_k"][0, 0] = 1.0
    p["b_q"][0] = 0.35
    p["beta_raw"][0] = _inv_softplus(60.0)
    # Retrieve high hypoxic-priming memory (1 - O2 = o_6) into channel 0, plus O2 into ch1
    p["W_v"][0, 0, 6] = 0.85
    p["W_v"][0, 1, 0] = 0.50
    p["W_v"][0, 2, 2] = 0.40

    # Head 1 -> C_t[3:6]: Normoxic reference detector around O2 = 0.90
    p["w_k"][1, 0] = 1.0
    p["b_q"][1] = 0.90
    p["beta_raw"][1] = _inv_softplus(30.0)
    p["W_v"][1, 0, 0] = 0.50
    p["W_v"][1, 1, 1] = 0.50

    # Head 2 -> C_t[6:9]: Metabolic acidosis/lactate detector around Lac = 0.45
    p["w_k"][2, 2] = 1.0
    p["b_q"][2] = 0.45
    p["beta_raw"][2] = _inv_softplus(25.0)
    p["W_v"][2, 0, 2] = 0.60

    # 4. Dissipative leaky membrane + stationary Markovian drift:
    # Channel 0: HIF-1a hypoxic memory integrator (slow leak lam=0.92, bistable W_rec)
    # Channel 1: Stationary normoxic energy state (lam=0.60, driven by W_drift * O2 & Glc)
    # Channel 2: Acidosis / stress integrator (lam=0.75, driven by Lac)
    # Channel 3: Necrotic commitment state (lam=0.80, driven by severe depletion)
    lam_targets = [0.78, 0.60, 0.75, 0.80, 0.65, 0.65, 0.50, 0.50, 0.50]
    for j, lv in enumerate(lam_targets):
        p["lambda_raw"][j] = _inv_sigmoid(lv)

    # Direct Markovian drift W_drift o_t ensures stationary differentiation when S_t = 0
    p["W_drift"][0, 6] = 0.22    # low O2 raises baseline HIF-1a
    p["W_drift"][1, 0] = 0.35    # O2 supports energy state
    p["W_drift"][1, 1] = 0.25    # Glc supports energy state
    p["W_drift"][2, 2] = 0.30    # Lac drives acidosis state
    p["W_drift"][3, 6] = 0.25    # severe low O2 drives necrotic stress
    p["W_drift"][3, 7] = 0.20    # severe low Glc drives necrotic stress
    p["b_h"][3] = -0.20          # threshold offset so normoxia keeps necrotic state low

    # Recurrent bistability / cross-coupling (dissipative: lam_0 + W_rec[0,0] < 1)
    p["W_rec"][0, 0] = 0.12      # mild HIF-1a self-retention hysteresis
    p["W_rec"][3, 0] = 0.05      # prolonged HIF-1a nudges stress slightly

    # 5. Phenotype readout W_phen [K=4, d_h + M_in = 15]
    # Indices: h[0..8], u[9..14] -> u[9]=O2, u[10]=Glc, u[11]=Lac, u[12]=Para, u[13]=dens, u[14]=cont
    # Phenotypes: 0=Proliferating, 1=Quiescent, 2=Hypoxic, 3=Necrotic
    # Proliferating: high O2 (u9), high Glc (u10), high energy h[1], low HIF h[0], low contact u[14]
    p["W_phen"][0, 9] = 4.2
    p["W_phen"][0, 10] = 3.0
    p["W_phen"][0, 1] = 1.5
    p["W_phen"][0, 0] = -2.2
    p["W_phen"][0, 14] = -1.2
    p["b_phen"][0] = -2.8

    # Quiescent: moderate O2/Glc, contact inhibition, moderate energy
    p["W_phen"][1, 9] = 1.2
    p["W_phen"][1, 10] = 1.2
    p["W_phen"][1, 14] = 1.8
    p["W_phen"][1, 0] = -0.4
    p["b_phen"][1] = -0.1

    # Hypoxic: strongly boosted by HIF-1a memory h[0], low O2 (negative u9), moderate Glc
    p["W_phen"][2, 0] = 3.6
    p["W_phen"][2, 9] = -3.8
    p["W_phen"][2, 11] = 1.4
    p["b_phen"][2] = 0.6

    # Necrotic: extreme O2 & Glc depletion, high h[3], high Lac
    p["W_phen"][3, 9] = -6.8
    p["W_phen"][3, 10] = -4.8
    p["W_phen"][3, 3] = 2.8
    p["W_phen"][3, 11] = 1.8
    p["b_phen"][3] = 3.2

    # 6. Physical flux readout W_flux [M=4, d_h + M_in = 15]
    # Uptake O2 (m=0): higher when Proliferating/normoxic (u9, h1), lower when necrotic
    p["W_flux"][0, 9] = 1.8
    p["W_flux"][0, 1] = 1.2
    p["W_flux"][0, 3] = -1.5
    p["b_flux"][0] = 0.4

    # Uptake Glc (m=1): high in normoxia AND hypoxic glycolysis (h[0] keeps glucose uptake active)
    p["W_flux"][1, 10] = 1.4
    p["W_flux"][1, 0] = 1.2
    p["W_flux"][1, 3] = -1.8
    p["b_flux"][1] = 0.6

    # Secretion Lactate (m=2): boosted by HIF-1a (h[0]) and low O2
    p["W_flux"][2, 0] = 2.4
    p["W_flux"][2, 9] = -2.0
    p["b_flux"][2] = -0.2

    # Secretion Paracrine stress factor (m=3): boosted by HIF-1a and necrotic stress h[3]
    p["W_flux"][3, 0] = 1.8
    p["W_flux"][3, 3] = 2.0
    p["b_flux"][3] = -1.2

    return cell


def verify_parameter_accounting_and_sweep() -> Dict[str, Any]:
    """Verify exact layer-by-layer counts, closed-form identity, and W-invariance sweep."""
    cfg = TANCellConfig()
    cell = build_constructive_biophysical_cell(cfg)
    counts = cell.layer_parameter_counts()
    total_explicit = cell.total_parameters()
    total_formula = closed_form_parameter_count(cfg)

    assert counts["obs_proj"] == 63
    assert counts["surprise"] == 18
    assert counts["metric_attn"] == 171
    assert counts["membrane"] == 180
    assert counts["phenotype_head"] == 64
    assert counts["flux_head"] == 64
    assert total_explicit == 560
    assert total_formula == 560
    assert 300 <= total_explicit <= 1200

    # Sweep across (K, M, d_h, C_heads, W)
    sweep_rows: List[Dict[str, Any]] = []
    for K in [3, 4, 5]:
        for M in [3, 4]:
            for d_h, C_heads in [(6, 2), (9, 3), (12, 3), (12, 4), (16, 4)]:
                counts_over_W = []
                for W in [3, 6, 12, 24]:
                    c_sweep = TANCellConfig(M=M, N_mech=2, K=K, d_h=d_h, C_heads=C_heads, W=W)
                    cell_sw = TANCellNumpy(c_sweep, seed=SEED)
                    p_exp = cell_sw.total_parameters()
                    p_frm = closed_form_parameter_count(c_sweep)
                    assert p_exp == p_frm, f"Mismatch {p_exp} != {p_frm}"
                    counts_over_W.append(p_exp)
                # Strict W-invariance
                assert len(set(counts_over_W)) == 1, f"Parameter count varied with W: {counts_over_W}"
                p_val = counts_over_W[0]
                sweep_rows.append({
                    "K": K,
                    "M": M,
                    "M_in": M + 2,
                    "d_h": d_h,
                    "C_heads": C_heads,
                    "P": p_val,
                    "in_budget_300_1200": bool(300 <= p_val <= 1200),
                    "W_invariant": True,
                })

    viable_count = sum(1 for r in sweep_rows if r["in_budget_300_1200"])
    assert viable_count >= 15, f"Expected broad viable sweep coverage, got {viable_count}"

    return {
        "canonical_config": {
            "M": cfg.M,
            "N_mech": cfg.N_mech,
            "M_in": cfg.M_in,
            "K": cfg.K,
            "d_h": cfg.d_h,
            "C_heads": cfg.C_heads,
            "d_v": cfg.d_v,
            "W": cfg.W,
        },
        "layer_breakdown": counts,
        "P_explicit": total_explicit,
        "P_closed_form": total_formula,
        "sweep_total_configs": len(sweep_rows),
        "sweep_viable_in_300_1200": viable_count,
        "sweep_samples": [r for r in sweep_rows if r["K"] == 4 and r["M"] == 4],
    }


def _solve_radial_diffusion_backward_euler(
    c_curr: np.ndarray,
    D: np.ndarray,
    c_bath: np.ndarray,
    dt: float,
    dr: float,
    n_shells: int,
) -> np.ndarray:
    """Implicit backward-Euler spherical 1D finite-volume diffusion solver (exact M-matrix)."""
    # Shell radii: r_i^- = i * dr, r_i^+ = (i + 1) * dr
    i_idx = np.arange(n_shells, dtype=float)
    r_minus = i_idx * dr
    r_plus = (i_idx + 1.0) * dr
    V_i = (r_plus ** 3 - r_minus ** 3) / 3.0  # factor 4*pi cancels in flux/V_i
    A_minus = r_minus ** 2
    A_plus = r_plus ** 2

    c_next = np.zeros_like(c_curr)
    for m in range(c_curr.shape[1]):
        Dm = float(D[m])
        # Assemble tridiagonal system (I - dt * L) c_next = rhs
        a = np.zeros(n_shells, dtype=float)  # subdiagonal
        b = np.ones(n_shells, dtype=float)   # diagonal
        c = np.zeros(n_shells, dtype=float)  # superdiagonal
        rhs = c_curr[:, m].copy()

        for i in range(n_shells):
            if i > 0:
                k_left = Dm * A_minus[i] / (V_i[i] * dr)
                a[i] = -dt * k_left
                b[i] += dt * k_left
            if i < n_shells - 1:
                k_right = Dm * A_plus[i] / (V_i[i] * dr)
                c[i] = -dt * k_right
                b[i] += dt * k_right
            else:
                # Outer Dirichlet boundary at r = R (half-cell distance dr / 2)
                k_bc = Dm * A_plus[i] / (V_i[i] * (0.5 * dr))
                b[i] += dt * k_bc
                rhs[i] += dt * k_bc * c_bath[m]

        # Thomas algorithm (diagonally dominant M-matrix)
        for i in range(1, n_shells):
            w = a[i] / b[i - 1]
            b[i] -= w * c[i - 1]
            rhs[i] -= w * rhs[i - 1]
        x = np.zeros(n_shells, dtype=float)
        x[-1] = rhs[-1] / b[-1]
        for i in range(n_shells - 2, -1, -1):
            x[i] = (rhs[i] - c[i] * x[i + 1]) / b[i]
        c_next[:, m] = x

    return c_next


def verify_radial_mcts_and_five_physical_checks() -> Dict[str, Any]:
    """Run constructive analytical-weight 1D radial MCTS rollout and verify all 5 physical checks."""
    cfg = TANCellConfig()
    cell = build_constructive_biophysical_cell(cfg)

    # 1. 1D Radial MCTS Rollout (N_cells = 50 radial shells, M = 4 fields)
    n_shells = 50
    R = 1.0
    dr = R / n_shells
    dt = 0.20
    n_steps = 120

    # Diffusion coefficients & outer bath boundary concentrations [O2, Glc, Lac, Para]
    D = np.array([0.014, 0.011, 0.030, 0.025], dtype=float)
    c_bath = np.array([1.00, 1.00, 0.05, 0.00], dtype=float)

    # Cell density profile: dense interior, slightly lower at outermost boundary
    r_centers = (np.arange(n_shells) + 0.5) * dr
    rho_cell = 0.95 - 0.15 * (r_centers ** 4)
    contact_cue = 0.85 * (1.0 - 0.5 * (r_centers ** 2))

    # Initialize fields near well-oxygenated baseline, then let spheroid evolve to hypoxic/necrotic core
    c_fields = np.tile(c_bath, (n_shells, 1))
    # Slight smooth initial gradient
    c_fields[:, 0] = 0.45 + 0.55 * (r_centers ** 2)
    c_fields[:, 1] = 0.45 + 0.55 * (r_centers ** 2)

    u_init = np.column_stack([c_fields, rho_cell, contact_cue])
    h_state, H_state = cell.init_state(n_shells, u_init=u_init)

    min_concentration = float(np.min(c_fields))
    last_aux: Dict[str, np.ndarray] = {}

    for _ in range(n_steps):
        u_t = np.column_stack([c_fields, rho_cell, contact_cue])
        h_state, H_state, last_aux = cell.step(u_t, h_state, H_state)
        J_t = last_aux["J_t"]

        # Exact positivity-preserving reaction update:
        # Check sub-step condition dt * rho * V_cap / K_m0 < 1
        # Max dt * rho * V_cap / K_m0 = 0.20 * 0.95 * 0.28 / 0.12 = 0.443 < 1!
        c_react = c_fields + dt * rho_cell[:, None] * J_t
        assert np.all(c_react >= -1e-15), f"Reaction step broke positivity: {np.min(c_react)}"
        c_react = np.maximum(c_react, 0.0)

        # Implicit M-matrix radial diffusion
        c_fields = _solve_radial_diffusion_backward_euler(c_react, D, c_bath, dt, dr, n_shells)
        min_concentration = min(min_concentration, float(np.min(c_fields)))

    pi_final = last_aux["pi_t"]  # (50, 4) -> [Proliferating, Quiescent, Hypoxic, Necrotic]
    dom_phen = np.argmax(pi_final, axis=1)

    # Check 1: Metabolic zoning emergence (core necrotic/hypoxic vs proliferating rim)
    core_o2 = float(c_fields[0, 0])
    rim_o2 = float(c_fields[-1, 0])
    core_lac = float(c_fields[0, 2])
    rim_lac = float(c_fields[-1, 2])
    assert rim_o2 > 0.70 and core_o2 < 0.25, f"Expected steep O2 gradient: rim={rim_o2:.3f}, core={core_o2:.3f}"
    assert core_lac > rim_lac, f"Expected lactate accumulation in core: core={core_lac:.3f}, rim={rim_lac:.3f}"
    assert dom_phen[-1] == 0, f"Expected outer rim shell to be Proliferating (0), got {dom_phen[-1]}"
    assert dom_phen[0] in (2, 3), f"Expected inner core shell to be Hypoxic/Necrotic (2/3), got {dom_phen[0]}"
    assert len(set(dom_phen.tolist())) == 4, f"Expected all 4 metabolic zones, got {set(dom_phen.tolist())}"

    # Check 2: Michaelis-Menten concentration positivity & vanishing uptake as c -> 0+
    assert min_concentration >= 0.0, f"Negative concentration encountered: {min_concentration}"
    u_zero = np.array([[0.0, 0.0, 0.2, 0.1, 0.8, 0.5]])
    h_z, H_z = cell.init_state(1, u_init=u_zero)
    _, _, aux_z = cell.step(u_zero, h_z, H_z)
    assert np.allclose(aux_z["J_t"][0, :2], 0.0, atol=1e-15), "Uptake did not vanish at c_m = 0"
    assert np.all(aux_z["J_t"][0, 2:] >= 0.0), "Secretion became negative"

    # Check 3: Stationary differentiation under S_t = 0
    u_norm = np.array([[0.92, 0.90, 0.06, 0.02, 0.80, 0.30]])
    u_hyp = np.array([[0.20, 0.55, 0.40, 0.20, 0.85, 0.60]])
    h_n, H_n = cell.init_state(1, u_init=u_norm)
    h_hy, H_hy = cell.init_state(1, u_init=u_hyp)
    for _ in range(40):
        h_n, H_n, aux_n = cell.step(u_norm, h_n, H_n)
        h_hy, H_hy, aux_hy = cell.step(u_hyp, h_hy, H_hy)
    assert float(np.max(aux_n["S_t"])) == 0.0 and float(np.max(aux_hy["S_t"])) == 0.0
    stat_pi_diff = float(np.linalg.norm(aux_n["pi_t"] - aux_hy["pi_t"]))
    stat_h_diff = float(np.linalg.norm(h_n - h_hy))
    assert np.argmax(aux_n["pi_t"]) == 0, "Stationary normoxia should read Proliferating"
    assert np.argmax(aux_hy["pi_t"]) in (2, 3), "Stationary hypoxia should read Hypoxic/Necrotic"
    assert stat_pi_diff > 0.5 and stat_h_diff > 0.2

    # Check 4: Hypoxia hysteresis retention vs memoryless Markov ablation collapse
    # Branch A: normoxic baseline (0.85) -> transient intermediate hypoxia (0.35 for 4 steps) -> return to 0.65
    # Branch B: normoxic baseline (0.85) -> stay at 0.85 (4 steps) -> step to identical 0.65
    u_base = np.array([[0.85, 0.85, 0.08, 0.02, 0.80, 0.50]])
    u_hyp_pulse = np.array([[0.35, 0.65, 0.28, 0.12, 0.80, 0.50]])
    u_common = np.array([[0.65, 0.78, 0.15, 0.05, 0.80, 0.50]])

    h_A, H_A = cell.init_state(1, u_init=u_base)
    h_B, H_B = cell.init_state(1, u_init=u_base)
    for _ in range(15):
        h_A, H_A, _ = cell.step(u_base, h_A, H_A)
        h_B, H_B, _ = cell.step(u_base, h_B, H_B)
    for _ in range(4):
        h_A, H_A, _ = cell.step(u_hyp_pulse, h_A, H_A)
        h_B, H_B, _ = cell.step(u_base, h_B, H_B)
    # Identical current microenvironment u_common
    h_A, H_A, aux_A = cell.step(u_common, h_A, H_A)
    h_B, H_B, aux_B = cell.step(u_common, h_B, H_B)

    hyst_h_gap = float(np.linalg.norm(h_A - h_B))
    hyst_pi_gap = float(np.linalg.norm(aux_A["pi_t"] - aux_B["pi_t"]))
    hyp_prob_A = float(aux_A["pi_t"][0, 2])
    hyp_prob_B = float(aux_B["pi_t"][0, 2])
    assert hyp_prob_A > hyp_prob_B + 0.05, (
        f"Expected hypoxic priming retention: pA={hyp_prob_A:.4f} vs pB={hyp_prob_B:.4f}"
    )

    # Memoryless Markov ablation under identical u_common
    h_Am, H_Am = cell.init_state(1, u_init=u_base)
    h_Bm, H_Bm = cell.init_state(1, u_init=u_base)
    for _ in range(4):
        h_Am, H_Am, _ = cell.step(u_hyp_pulse, h_Am, H_Am, markov_ablation=True)
        h_Bm, H_Bm, _ = cell.step(u_base, h_Bm, H_Bm, markov_ablation=True)
    _, _, aux_Am = cell.step(u_common, h_Am, H_Am, markov_ablation=True)
    _, _, aux_Bm = cell.step(u_common, h_Bm, H_Bm, markov_ablation=True)
    markov_ablation_gap = float(np.linalg.norm(aux_Am["pi_t"] - aux_Bm["pi_t"]))
    assert markov_ablation_gap < 1e-12, f"Markov ablation failed to collapse: {markov_ablation_gap}"

    # Check 5: Surprise-gate homeostasis under sub-threshold noise (||o_t - mu||_inf <= eps)
    rng = np.random.default_rng(SEED)
    u_steady = np.array([[0.85, 0.85, 0.08, 0.02, 0.80, 0.50]])
    h_hm, H_hm = cell.init_state(1, u_init=u_steady)
    for _ in range(20):
        h_hm, H_hm, _ = cell.step(u_steady, h_hm, H_hm)
    max_gate_norm = 0.0
    max_S_val = 0.0
    for _ in range(50):
        # Small perturbation bounded strictly within +/- 0.010 < eps/2 = 0.0125 so |o_t - mu| <= 0.020 < 0.025
        noise = rng.uniform(-0.010, 0.010, size=(1, cfg.M_in))
        u_pert = np.clip(u_steady + noise, 0.0, 1.5)
        h_hm, H_hm, aux_hm = cell.step(u_pert, h_hm, H_hm)
        max_S_val = max(max_S_val, float(np.max(aux_hm["S_t"])))
        max_gate_norm = max(max_gate_norm, float(np.max(np.abs(aux_hm["g_t"]))))
    assert max_S_val == 0.0, f"Sub-threshold noise leaked through surprise gate: max S={max_S_val}"
    assert max_gate_norm == 0.0, f"Sub-threshold noise activated gate g_t: max |g|={max_gate_norm}"

    zone_counts = {
        "Proliferating": int(np.sum(dom_phen == 0)),
        "Quiescent": int(np.sum(dom_phen == 1)),
        "Hypoxic": int(np.sum(dom_phen == 2)),
        "Necrotic": int(np.sum(dom_phen == 3)),
    }

    return {
        "n_shells": n_shells,
        "n_steps": n_steps,
        "check1_metabolic_zoning": {
            "rim_O2": rim_o2,
            "core_O2": core_o2,
            "rim_Lactate": rim_lac,
            "core_Lactate": core_lac,
            "zone_shell_counts": zone_counts,
            "passed": True,
        },
        "check2_michaelis_menten_positivity": {
            "min_concentration_all_shells_steps": min_concentration,
            "uptake_at_zero_conc": aux_z["J_t"][0, :2].tolist(),
            "secretion_at_zero_conc": aux_z["J_t"][0, 2:].tolist(),
            "passed": True,
        },
        "check3_stationary_differentiation_S0": {
            "normoxic_S_max": float(np.max(aux_n["S_t"])),
            "hypoxic_S_max": float(np.max(aux_hy["S_t"])),
            "pi_l2_separation": stat_pi_diff,
            "h_l2_separation": stat_h_diff,
            "normoxic_top_phenotype": int(np.argmax(aux_n["pi_t"])),
            "hypoxic_top_phenotype": int(np.argmax(aux_hy["pi_t"])),
            "passed": True,
        },
        "check4_hypoxia_hysteresis_vs_markov_collapse": {
            "tan_h_l2_gap": hyst_h_gap,
            "tan_pi_l2_gap": hyst_pi_gap,
            "tan_hypoxic_prob_primed": hyp_prob_A,
            "tan_hypoxic_prob_normoxic": hyp_prob_B,
            "markov_ablation_pi_l2_gap": markov_ablation_gap,
            "passed": True,
        },
        "check5_surprise_gate_homeostasis": {
            "max_S_under_subthreshold_noise": max_S_val,
            "max_gate_abs_under_subthreshold_noise": max_gate_norm,
            "passed": True,
        },
    }


def run() -> Dict[str, Any]:
    t0 = time.perf_counter()
    budget_res = verify_parameter_accounting_and_sweep()
    mcts_res = verify_radial_mcts_and_five_physical_checks()
    elapsed = time.perf_counter() - t0
    return {
        "module": "verify_tan_cell_budget",
        "status": "PASS",
        "elapsed_sec": round(elapsed, 3),
        "parameter_accounting": budget_res,
        "radial_mcts_five_checks": mcts_res,
    }


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
