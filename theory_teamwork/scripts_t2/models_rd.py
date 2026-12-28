"""1D-radial continuum Reaction-Diffusion + Greenspan moving-boundary spheroid solver
and Fisher Information / Jacobian rank analyzer for Track 2 identifiability verification.

Uses strictly Python stdlib + NumPy + SciPy in float64 precision.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.linalg import solve_banded

# Canonical 11-parameter microscopic vector
THETA_NAMES: Tuple[str, ...] = (
    "D_c",
    "V_max",
    "K_m",
    "r_prol",
    "r_death",
    "lambda_clr",
    "c_quiesc",
    "c_necr",
    "chi",
    "alpha_hyst",
    "lambda_hyst",
)

DEFAULT_THETA: Dict[str, float] = {
    "D_c": 0.025,
    "V_max": 0.0036,
    "K_m": 0.15,
    "r_prol": 0.40,
    "r_death": 0.25,
    "lambda_clr": 0.04,
    "c_quiesc": 0.55,
    "c_necr": 0.28,
    "chi": 0.06,
    "alpha_hyst": 0.80,
    "lambda_hyst": 0.50,
}

DEFAULT_THETA_VEC: np.ndarray = np.array(
    [DEFAULT_THETA[name] for name in THETA_NAMES], dtype=np.float64
)

# Confluent cell areal density matching src/tan_tissue/pde.py (r_eq = 0.035)
R_EQ: float = 0.035
RHO_CELL: float = 2.0 / (math.sqrt(3.0) * (R_EQ ** 2))  # ~942.8090415820634

# Smooth transition & gate constants
BETA_GATE: float = 18.0
DELTA_NECR_CUT: float = 0.35
EPS_SURPRISE: float = 0.12
SURPRISE_GAIN: float = 35.0
W_WINDOW: int = 5
DT_MACRO: float = 0.25
L_REF: float = 0.20
N_RADIAL: int = 41
N_BINS: int = 12


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _quintic_step(u: np.ndarray) -> np.ndarray:
    uc = np.clip(u, 0.0, 1.0)
    return uc * uc * uc * (10.0 - 15.0 * uc + 6.0 * uc * uc)


def _zone_gates(
    c: np.ndarray, c_quiesc: float, c_necr: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return smooth (g_prol, g_necr) gates.

    g_necr vanishes identically for c >= c_necr + DELTA_NECR_CUT via C^2 quintic cutoff,
    while using beta_gate = 18.0 around c = c_necr.
    """
    g_prol = _sigmoid(BETA_GATE * (c - c_quiesc))
    cut = _quintic_step((c_necr + DELTA_NECR_CUT - c) / DELTA_NECR_CUT)
    g_necr = _sigmoid(BETA_GATE * (c_necr - c)) * cut
    return g_prol, g_necr


def _radial_laplacian_coeffs(
    n_r: int, D_c: float, R: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conservative 2D polar finite-volume radial Laplacian L_mat such that (L_mat @ c)_j = D_c * div_r(grad_r c).

    Returns (sub, diag, sup) for interior/origin nodes j = 0 .. n_r - 2,
    with Dirichlet boundary c[n_r - 1] = c_ext handled separately.
    """
    dxi = 1.0 / float(n_r - 1)
    scale = D_c / (R * R * dxi * dxi)

    m = n_r - 1  # unknowns j = 0 .. n_r - 2
    sub = np.zeros(m, dtype=np.float64)
    diag = np.zeros(m, dtype=np.float64)
    sup = np.zeros(m, dtype=np.float64)

    # j = 0: 4 * scale * (c_1 - c_0)
    diag[0] = -4.0 * scale
    sup[0] = 4.0 * scale

    # 1 <= j <= m - 1
    j = np.arange(1, m, dtype=np.float64)
    c_minus = scale * ((j - 0.5) / j)
    c_plus = scale * ((j + 0.5) / j)
    sub[1:] = c_minus
    sup[1:] = c_plus
    diag[1:] = -(c_minus + c_plus)
    return sub, diag, sup


def _solve_elliptic_rd(
    c_init: np.ndarray,
    w: np.ndarray,
    R: float,
    D_c: float,
    V_max_eff: np.ndarray,
    K_m: float,
    c_ext: float,
    max_iter: int = 25,
    tol: float = 1e-12,
) -> np.ndarray:
    """Solve quasi-steady 2D polar reaction-diffusion PDE:
    0 = D_c * nabla_r^2 c - RHO_CELL * w * V_max_eff * c / (K_m + c),  c(R) = c_ext.
    """
    n_r = len(c_init)
    m = n_r - 1
    sub, diag, sup = _radial_laplacian_coeffs(n_r, D_c, R)
    bc_coef = sup[-1]  # coupling from node n_r - 2 to Dirichlet boundary n_r - 1

    c = np.maximum(c_init.copy(), 1e-12)
    c[-1] = c_ext
    sink_amp = RHO_CELL * w[:m] * V_max_eff[:m]

    ab = np.zeros((3, m), dtype=np.float64)
    for _ in range(max_iter):
        cm = c[:m]
        denom = K_m + cm
        f_sink = sink_amp * (cm / denom)
        df_sink = sink_amp * (K_m / (denom * denom))

        # Residual F(c) = -L c + f_sink = 0
        Lc = diag * cm
        Lc[1:] += sub[1:] * cm[:-1]
        Lc[:-1] += sup[:-1] * cm[1:]
        Lc[-1] += bc_coef * c_ext

        res = -Lc + f_sink
        if np.max(np.abs(res)) < tol:
            break

        # Jacobian J = -L + diag(df_sink)
        ab[0, 1:] = -sup[:-1]
        ab[1, :] = -diag + df_sink
        ab[2, :-1] = -sub[1:]

        delta = solve_banded((1, 1), ab, -res, overwrite_ab=True, overwrite_b=True, check_finite=False)
        # Positivity-preserving damped step
        alpha = 1.0
        while alpha > 1e-4:
            cand = cm + alpha * delta
            if np.all(cand > 1e-12):
                break
            alpha *= 0.5
        c[:m] = np.maximum(cm + alpha * delta, 1e-12)

    c[-1] = c_ext
    return c


def _solve_parabolic_rd_step(
    c_prev: np.ndarray,
    w: np.ndarray,
    R_prev: float,
    R_new: float,
    D_c: float,
    V_max_eff: np.ndarray,
    K_m: float,
    c_ext: float,
    dt: float,
    n_sub: int = 4,
) -> np.ndarray:
    """Advance parabolic 2D polar RD PDE over dt via n_sub backward-Euler Newton substeps."""
    n_r = len(c_prev)
    m = n_r - 1
    dt_sub = dt / float(n_sub)
    c = np.maximum(c_prev.copy(), 1e-12)
    c[-1] = c_ext

    sink_amp = RHO_CELL * w[:m] * V_max_eff[:m]
    ab = np.zeros((3, m), dtype=np.float64)

    for s in range(n_sub):
        frac = (s + 1) / float(n_sub)
        R_curr = (1.0 - frac) * R_prev + frac * R_new
        sub, diag, sup = _radial_laplacian_coeffs(n_r, D_c, R_curr)
        bc_coef = sup[-1]

        c_old = c[:m].copy()
        cm = c_old.copy()
        for _ in range(12):
            denom = K_m + cm
            f_sink = sink_amp * (cm / denom)
            df_sink = sink_amp * (K_m / (denom * denom))

            Lc = diag * cm
            Lc[1:] += sub[1:] * cm[:-1]
            Lc[:-1] += sup[:-1] * cm[1:]
            Lc[-1] += bc_coef * c_ext

            res = (cm - c_old) - dt_sub * (Lc - f_sink)
            if np.max(np.abs(res)) < 1e-12:
                break

            ab[0, 1:] = -dt_sub * sup[:-1]
            ab[1, :] = 1.0 - dt_sub * (diag - df_sink)
            ab[2, :-1] = -dt_sub * sub[1:]

            delta = solve_banded((1, 1), ab, -res, overwrite_ab=True, overwrite_b=True, check_finite=False)
            alpha = 1.0
            while alpha > 1e-4:
                cand = cm + alpha * delta
                if np.all(cand > 1e-12):
                    break
                alpha *= 0.5
            cm = np.maximum(cm + alpha * delta, 1e-12)

        c[:m] = cm
        c[-1] = c_ext
    return c


def _step_biomass_and_radius(
    w: np.ndarray,
    R: float,
    xi: np.ndarray,
    g_prol: np.ndarray,
    g_necr: np.ndarray,
    h_mem: np.ndarray,
    r_prol: float,
    r_death: float,
    lambda_clr: float,
    dt: float,
    n_sub: int = 4,
) -> Tuple[np.ndarray, float]:
    """Advance Greenspan incompressible viable fraction w(xi) and radius R(t)."""
    n_r = len(xi)
    dxi = 1.0 / float(n_r - 1)
    dt_sub = dt / float(n_sub)

    mod_prol = 1.0 + 0.35 * np.tanh(h_mem)
    mod_death = 1.0 + 0.45 * np.tanh(h_mem)

    r_prol_eff = r_prol * g_prol * mod_prol
    r_apop = 0.05 * r_death
    r_death_eff = r_death * g_necr * mod_death

    w_cur = w.copy()
    R_cur = float(R)
    nu_xi = 5e-4

    for _ in range(n_sub):
        d_cur = 1.0 - w_cur
        s_vol = (r_prol_eff - r_apop) * w_cur - lambda_clr * d_cur

        # Radial integral I(xi) = int_0^xi xi' * s_vol(xi') dxi'
        integrand = xi * s_vol
        cum = np.zeros(n_r, dtype=np.float64)
        cum[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * dxi)
        I_1 = float(cum[-1])

        # v_rel(xi) / R = I(xi)/xi - xi * I_1 (vanishes at xi=0 and xi=1)
        v_rel_over_R = np.zeros(n_r, dtype=np.float64)
        v_rel_over_R[1:-1] = cum[1:-1] / xi[1:-1] - xi[1:-1] * I_1

        # Smooth centered advection + tiny stabilizing diffusion with zero-flux BCs
        dw_dxi = np.zeros(n_r, dtype=np.float64)
        dw_dxi[1:-1] = (w_cur[2:] - w_cur[:-2]) / (2.0 * dxi)

        d2w_dxi2 = np.zeros(n_r, dtype=np.float64)
        d2w_dxi2[1:-1] = (w_cur[2:] - 2.0 * w_cur[1:-1] + w_cur[:-2]) / (dxi * dxi)
        d2w_dxi2[0] = 2.0 * (w_cur[1] - w_cur[0]) / (dxi * dxi)
        d2w_dxi2[-1] = 2.0 * (w_cur[-2] - w_cur[-1]) / (dxi * dxi)

        dw_dt = (
            -v_rel_over_R * dw_dxi
            + (1.0 - w_cur) * (r_prol_eff - r_apop) * w_cur
            - r_death_eff * w_cur
            + lambda_clr * w_cur * d_cur
            + nu_xi * d2w_dxi2
        )

        w_cur = np.clip(w_cur + dt_sub * dw_dt, 0.0, 1.0)
        R_cur = R_cur * math.exp(dt_sub * I_1)

    return w_cur, R_cur


def _radial_bin_profiles(
    xi: np.ndarray,
    w: np.ndarray,
    g_prol: np.ndarray,
    n_bins: int = N_BINS,
) -> np.ndarray:
    """Compute 12-bin Gaussian-smoothed radial phenotype fractions [prol, quiesc, necr]."""
    d = 1.0 - w
    phi_prol = w * g_prol
    phi_quiesc = w * (1.0 - g_prol)
    phi_necr = d

    centers = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
    sigma = 0.6 / float(n_bins)
    weights = np.exp(-0.5 * ((xi[:, None] - centers[None, :]) / sigma) ** 2)
    area_w = (xi[:, None] + 0.5 / float(len(xi) - 1)) * weights
    denom = np.sum(area_w, axis=0) + 1e-12

    b_prol = np.sum(area_w * phi_prol[:, None], axis=0) / denom
    b_quiesc = np.sum(area_w * phi_quiesc[:, None], axis=0) / denom
    b_necr = np.sum(area_w * phi_necr[:, None], axis=0) / denom
    return np.concatenate([b_prol, b_quiesc, b_necr])


def _unpack_theta(theta_vec: Sequence[float] | np.ndarray) -> Dict[str, float]:
    arr = np.asarray(theta_vec, dtype=np.float64)
    if arr.shape != (len(THETA_NAMES),):
        raise ValueError(f"Expected theta shape ({len(THETA_NAMES)},), got {arr.shape}")
    return {name: float(arr[i]) for i, name in enumerate(THETA_NAMES)}


def simulate_protocol(
    theta_vec: Sequence[float] | np.ndarray,
    protocol_name: str,
    return_details: bool = False,
) -> Any:
    """Simulate one macroscopic protocol and return normalized O(1) observable vector."""
    p = _unpack_theta(theta_vec)
    D_c = p["D_c"]
    V_max = p["V_max"]
    K_m = p["K_m"]
    r_prol = p["r_prol"]
    r_death = p["r_death"]
    lambda_clr = p["lambda_clr"]
    c_quiesc = p["c_quiesc"]
    c_necr = p["c_necr"]
    chi = p["chi"]
    alpha_hyst = p["alpha_hyst"]
    lambda_hyst = p["lambda_hyst"]

    xi = np.linspace(0.0, 1.0, N_RADIAL, dtype=np.float64)
    dxi = 1.0 / float(N_RADIAL - 1)
    dt = DT_MACRO

    if protocol_name == "P1_normoxia":
        n_steps = 6
        R = 0.075
        c_sched = [1.0] * n_steps
        mode = "elliptic"
    elif protocol_name == "P2_hypoxia":
        n_steps = 16
        R = 0.155
        c_sched = [0.45] * n_steps
        mode = "elliptic"
    elif protocol_name == "P3_pulsed":
        n_steps = 24
        R = 0.145
        c_sched = [
            1.0 if (t < 6 or (12 <= t < 18)) else 0.35 for t in range(n_steps)
        ]
        mode = "parabolic"
    elif protocol_name == "P4_wedge_cut":
        n_steps = 16
        R = 0.160
        c_sched = [1.0] * n_steps
        mode = "wedge"
    else:
        raise ValueError(f"Unknown protocol_name: {protocol_name!r}")

    w = np.ones(N_RADIAL, dtype=np.float64)
    h_mem = np.zeros(N_RADIAL, dtype=np.float64)
    c0_ext = c_sched[0]
    c = _solve_elliptic_rd(
        np.full(N_RADIAL, c0_ext, dtype=np.float64),
        w,
        R,
        D_c,
        np.full(N_RADIAL, V_max, dtype=np.float64),
        K_m,
        c0_ext,
    )
    c_hist = np.tile(c[None, :], (W_WINDOW, 1))

    R_series: List[float] = []
    R_inhib_series: List[float] = []
    R_necr_series: List[float] = []
    phi_gap_series: List[float] = []
    c_min_seen = float(np.min(c))
    max_surprise_seen = 0.0
    phi_gap = 1.0

    def _record_macro(c_arr: np.ndarray, w_arr: np.ndarray, R_val: float) -> None:
        g_prol, _ = _zone_gates(c_arr, c_quiesc, c_necr)
        d_arr = 1.0 - w_arr
        m_inhib = float(
            np.trapezoid(2.0 * xi * (w_arr * (1.0 - g_prol) + d_arr), xi)
            if hasattr(np, "trapezoid")
            else np.trapz(2.0 * xi * (w_arr * (1.0 - g_prol) + d_arr), xi)
        )
        m_necr = float(
            np.trapezoid(2.0 * xi * d_arr, xi)
            if hasattr(np, "trapezoid")
            else np.trapz(2.0 * xi * d_arr, xi)
        )
        R_series.append(R_val / L_REF)
        R_inhib_series.append((R_val * math.sqrt(max(m_inhib, 0.0) + 1e-16)) / L_REF)
        R_necr_series.append((R_val * math.sqrt(max(m_necr, 0.0) + 1e-16)) / L_REF)

    _record_macro(c, w, R)
    if mode == "wedge":
        phi_gap_series.append(phi_gap)

    mid_profiles: np.ndarray | None = None

    for step_idx in range(n_steps):
        c_ext = c_sched[step_idx]
        c_hist = np.concatenate([c_hist[1:], c[None, :]], axis=0)
        c_mean = np.mean(c_hist, axis=0)

        # Exact-zero C^2 cubic thresholded surprise hinge
        surp_raw = np.maximum(0.0, c_mean - c - EPS_SURPRISE)
        S_t = SURPRISE_GAIN * (surp_raw * surp_raw * surp_raw)
        max_surprise_seen = max(max_surprise_seen, float(np.max(S_t)))

        h_mem = (1.0 - dt * lambda_hyst) * h_mem + dt * alpha_hyst * S_t
        V_max_eff = V_max * (1.0 - 0.18 * np.tanh(h_mem))

        g_prol, g_necr = _zone_gates(c, c_quiesc, c_necr)

        R_prev = R
        w, R = _step_biomass_and_radius(
            w=w,
            R=R,
            xi=xi,
            g_prol=g_prol,
            g_necr=g_necr,
            h_mem=h_mem,
            r_prol=r_prol,
            r_death=r_death,
            lambda_clr=lambda_clr,
            dt=dt,
        )

        if mode == "elliptic":
            c = _solve_elliptic_rd(c, w, R, D_c, V_max_eff, K_m, c_ext)
        else:
            c = _solve_parabolic_rd_step(c, w, R_prev, R, D_c, V_max_eff, K_m, c_ext, dt)

        c_min_seen = min(c_min_seen, float(np.min(c)))

        if mode == "wedge":
            # Edge gradient and edge proliferation coupled angular gap-closure ODE
            grad_edge = max((c[-1] - c[-2]) / (R * dxi), 0.0)
            g_prol_edge, _ = _zone_gates(c[-1:], c_quiesc, c_necr)
            r_prol_edge = r_prol * float(g_prol_edge[0])
            k_prol_gap = 0.25
            phi_gap = phi_gap * math.exp(-dt * (chi * grad_edge + k_prol_gap * r_prol_edge))
            phi_gap_series.append(phi_gap)

        _record_macro(c, w, R)
        if step_idx == (n_steps // 2) - 1:
            g_p_mid, _ = _zone_gates(c, c_quiesc, c_necr)
            mid_profiles = _radial_bin_profiles(xi, w, g_p_mid)

    g_p_end, _ = _zone_gates(c, c_quiesc, c_necr)
    end_profiles = _radial_bin_profiles(xi, w, g_p_end)

    if mode == "wedge":
        obs_vec = np.asarray(phi_gap_series, dtype=np.float64)
    else:
        assert mid_profiles is not None
        obs_vec = np.concatenate(
            [
                np.asarray(R_series, dtype=np.float64),
                np.asarray(R_inhib_series, dtype=np.float64),
                np.asarray(R_necr_series, dtype=np.float64),
                mid_profiles,
                end_profiles,
            ]
        )

    if return_details:
        return {
            "obs": obs_vec,
            "R_final": R,
            "c_min": c_min_seen,
            "max_surprise": max_surprise_seen,
            "w_min": float(np.min(w)),
            "d_max": float(np.max(1.0 - w)),
            "phi_gap_final": phi_gap,
        }
    return obs_vec


def simulate_protocols(
    theta_vec: Sequence[float] | np.ndarray,
    protocols: Iterable[str],
) -> np.ndarray:
    """Concatenate observable vectors across an ordered list of protocols."""
    parts = [simulate_protocol(theta_vec, name) for name in protocols]
    return np.concatenate(parts, axis=0)


def compute_normalized_jacobian(
    theta_vec: Sequence[float] | np.ndarray,
    protocols: Sequence[str],
    rel_eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite-difference Jacobian J_log = dF / d(log theta) in float64."""
    base = np.asarray(theta_vec, dtype=np.float64)
    if np.any(base <= 0.0):
        raise ValueError("All parameters in theta_vec must be strictly positive for log-perturbation.")

    n_params = len(base)
    cols: List[np.ndarray] = []
    for i in range(n_params):
        th_plus = base.copy()
        th_minus = base.copy()
        th_plus[i] = base[i] * math.exp(rel_eps)
        th_minus[i] = base[i] * math.exp(-rel_eps)
        y_plus = simulate_protocols(th_plus, protocols)
        y_minus = simulate_protocols(th_minus, protocols)
        cols.append((y_plus - y_minus) / (2.0 * rel_eps))

    return np.stack(cols, axis=1)


def analyze_fim(
    J: np.ndarray,
    svd_tol: float = 1e-6,
    abs_tol: float = 1e-10,
) -> Dict[str, Any]:
    """Perform SVD & Fisher Information Matrix (I = J^T J) spectral rank analysis."""
    J_arr = np.asarray(J, dtype=np.float64)
    _, s_vals, vt = np.linalg.svd(J_arr, full_matrices=True)
    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    rel_s = s_vals / s_max if s_max > 0.0 else np.zeros_like(s_vals)

    rank = int(np.sum((rel_s > svd_tol) & (s_vals > abs_tol)))
    n_params = J_arr.shape[1]
    nullity = n_params - rank

    s_min = float(s_vals[-1])
    cond_J = float(s_max / s_min) if s_min > 0.0 else float("inf")
    fim_eigs = s_vals * s_vals
    cond_fim = float(cond_J * cond_J) if math.isfinite(cond_J) else float("inf")

    v_null = vt[rank:, :] if nullity > 0 else np.zeros((0, n_params), dtype=np.float64)

    return {
        "n_obs": int(J_arr.shape[0]),
        "n_params": int(n_params),
        "singular_values": [float(x) for x in s_vals],
        "relative_singular_values": [float(x) for x in rel_s],
        "fim_eigenvalues": [float(x) for x in fim_eigs],
        "rank": rank,
        "nullity": nullity,
        "sigma_max": s_max,
        "sigma_min": s_min,
        "sigma_ratio": float(s_min / s_max) if s_max > 0.0 else 0.0,
        "condition_number_J": cond_J,
        "condition_number_FIM": cond_fim,
        "nullspace_vectors": v_null.tolist(),
    }
