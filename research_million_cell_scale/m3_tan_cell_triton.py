"""Self-contained OpenAI Triton Fused 578-Parameter M3TANCell Kernel.

Portability invariants:
  - Safe TRITON_AVAILABLE fallback guard for CPU-only environments.
  - Power-of-2 weight prefetch: tl.arange(0, 1024) with mask w_offs < 578 (2,312 bytes).
  - Portable math primitives: 2.0 * tl.sigmoid(2.0 * x) - 1.0 and 1.0 - tl.exp(-x).
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
    _triton_jit = triton.jit
except ImportError:  # pragma: no cover - CPU-only fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

    def _triton_jit(fn: Any) -> Any:
        return fn


M3_N_PARAMS = 578
M3_WEIGHT_BYTES = 2312
DEFAULT_V_MAX_CAP = 0.00400000
DEFAULT_R_PROL_CAP = 0.60000000
DEFAULT_R_DEATH_CAP = 0.80000000
DEFAULT_CHI_CAP = 0.15000000
DEFAULT_USE_EXP_EULER = True


@_triton_jit
def m3_tan_cell_fused_triton(
    u_ptr,
    z_ptr,
    H_ptr,
    w_ptr,
    z_out_ptr,
    H_out_ptr,
    V_max_out_ptr,
    r_prol_out_ptr,
    r_death_out_ptr,
    chi_out_ptr,
    N,
    dt,
    V_max_cap,
    r_prol_cap,
    r_death_cap,
    chi_cap,
    USE_EXP_EULER: "tl.constexpr",
    BLOCK_SIZE: "tl.constexpr",
):
    # Power-of-2 coalesced weight prefetch of all 578 FP32 parameters (2,312 bytes)
    w_offs = tl.arange(0, 1024)
    w_mask = w_offs < 578
    w_prefetched = tl.load(w_ptr + w_offs, mask=w_mask, other=0.0)
    w_l1_anchor = tl.sum(w_prefetched) * 0.0

    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load u[4, N] and z[4, N]
    u0 = tl.load(u_ptr + 0 * N + offs, mask=mask, other=0.0)
    u1 = tl.load(u_ptr + 1 * N + offs, mask=mask, other=0.0)
    u2 = tl.load(u_ptr + 2 * N + offs, mask=mask, other=0.0)
    u3 = tl.load(u_ptr + 3 * N + offs, mask=mask, other=0.0)

    z0 = tl.load(z_ptr + 0 * N + offs, mask=mask, other=0.0)
    z1 = tl.load(z_ptr + 1 * N + offs, mask=mask, other=0.0)
    z2 = tl.load(z_ptr + 2 * N + offs, mask=mask, other=0.0)
    z3 = tl.load(z_ptr + 3 * N + offs, mask=mask, other=0.0)

    # History shift: H_next[0..3] = H[1..4], H_next[4] = u
    h00 = tl.load(H_ptr + (1 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h01 = tl.load(H_ptr + (1 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h02 = tl.load(H_ptr + (1 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h03 = tl.load(H_ptr + (1 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h10 = tl.load(H_ptr + (2 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h11 = tl.load(H_ptr + (2 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h12 = tl.load(H_ptr + (2 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h13 = tl.load(H_ptr + (2 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h20 = tl.load(H_ptr + (3 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h21 = tl.load(H_ptr + (3 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h22 = tl.load(H_ptr + (3 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h23 = tl.load(H_ptr + (3 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h30 = tl.load(H_ptr + (4 * 4 + 0) * N + offs, mask=mask, other=0.0)
    h31 = tl.load(H_ptr + (4 * 4 + 1) * N + offs, mask=mask, other=0.0)
    h32 = tl.load(H_ptr + (4 * 4 + 2) * N + offs, mask=mask, other=0.0)
    h33 = tl.load(H_ptr + (4 * 4 + 3) * N + offs, mask=mask, other=0.0)

    h40, h41, h42, h43 = u0, u1, u2, u3

    # Stage 1: Rectified surprise gate (eps at offsets 0..3)
    mu0 = 0.2 * (h00 + h10 + h20 + h30 + h40)
    mu1 = 0.2 * (h01 + h11 + h21 + h31 + h41)
    mu2 = 0.2 * (h02 + h12 + h22 + h32 + h42)
    mu3 = 0.2 * (h03 + h13 + h23 + h33 + h43)

    S0 = tl.maximum(u0 - mu0 - tl.load(w_ptr + 0), 0.0)
    S1 = tl.maximum(u1 - mu1 - tl.load(w_ptr + 1), 0.0)
    S2 = tl.maximum(u2 - mu2 - tl.load(w_ptr + 2), 0.0)
    S3 = tl.maximum(u3 - mu3 - tl.load(w_ptr + 3), 0.0)

    # Stage 2: 2-head P1-A 1D metric band-pass attention
    # Head 0 (gamma[0] at 4, q at 14..22, k at 32..36, v at 42..51)
    gamma0 = tl.load(w_ptr + 4)
    q0 = (
        tl.load(w_ptr + 22)
        + tl.load(w_ptr + 14) * z0
        + tl.load(w_ptr + 15) * z1
        + tl.load(w_ptr + 16) * z2
        + tl.load(w_ptr + 17) * z3
        + tl.load(w_ptr + 18) * u0
        + tl.load(w_ptr + 19) * u1
        + tl.load(w_ptr + 20) * u2
        + tl.load(w_ptr + 21) * u3
    )
    kw00 = tl.load(w_ptr + 32)
    kw01 = tl.load(w_ptr + 33)
    kw02 = tl.load(w_ptr + 34)
    kw03 = tl.load(w_ptr + 35)
    kb0 = tl.load(w_ptr + 36)

    d00 = q0 - (kb0 + kw00 * h00 + kw01 * h01 + kw02 * h02 + kw03 * h03)
    d01 = q0 - (kb0 + kw00 * h10 + kw01 * h11 + kw02 * h12 + kw03 * h13)
    d02 = q0 - (kb0 + kw00 * h20 + kw01 * h21 + kw02 * h22 + kw03 * h23)
    d03 = q0 - (kb0 + kw00 * h30 + kw01 * h31 + kw02 * h32 + kw03 * h33)
    d04 = q0 - (kb0 + kw00 * h40 + kw01 * h41 + kw02 * h42 + kw03 * h43)

    l00 = -gamma0 * d00 * d00
    l01 = -gamma0 * d01 * d01
    l02 = -gamma0 * d02 * d02
    l03 = -gamma0 * d03 * d03
    l04 = -gamma0 * d04 * d04

    m0 = tl.maximum(l00, tl.maximum(l01, tl.maximum(l02, tl.maximum(l03, l04))))
    a00 = tl.exp(l00 - m0)
    a01 = tl.exp(l01 - m0)
    a02 = tl.exp(l02 - m0)
    a03 = tl.exp(l03 - m0)
    a04 = tl.exp(l04 - m0)
    inv0 = 1.0 / (a00 + a01 + a02 + a03 + a04)
    a00 = a00 * inv0
    a01 = a01 * inv0
    a02 = a02 * inv0
    a03 = a03 * inv0
    a04 = a04 * inv0

    vw00, vw01, vw02, vw03 = tl.load(w_ptr + 42), tl.load(w_ptr + 43), tl.load(w_ptr + 44), tl.load(w_ptr + 45)
    vw04, vw05, vw06, vw07 = tl.load(w_ptr + 46), tl.load(w_ptr + 47), tl.load(w_ptr + 48), tl.load(w_ptr + 49)
    vb00, vb01 = tl.load(w_ptr + 50), tl.load(w_ptr + 51)

    C0 = (
        a00 * (vb00 + vw00 * h00 + vw01 * h01 + vw02 * h02 + vw03 * h03)
        + a01 * (vb00 + vw00 * h10 + vw01 * h11 + vw02 * h12 + vw03 * h13)
        + a02 * (vb00 + vw00 * h20 + vw01 * h21 + vw02 * h22 + vw03 * h23)
        + a03 * (vb00 + vw00 * h30 + vw01 * h31 + vw02 * h32 + vw03 * h33)
        + a04 * (vb00 + vw00 * h40 + vw01 * h41 + vw02 * h42 + vw03 * h43)
    )
    C1 = (
        a00 * (vb01 + vw04 * h00 + vw05 * h01 + vw06 * h02 + vw07 * h03)
        + a01 * (vb01 + vw04 * h10 + vw05 * h11 + vw06 * h12 + vw07 * h13)
        + a02 * (vb01 + vw04 * h20 + vw05 * h21 + vw06 * h22 + vw07 * h23)
        + a03 * (vb01 + vw04 * h30 + vw05 * h31 + vw06 * h32 + vw07 * h33)
        + a04 * (vb01 + vw04 * h40 + vw05 * h41 + vw06 * h42 + vw07 * h43)
    )

    # Head 1 (gamma[1] at 5, q at 23..31, k at 37..41, v at 52..61)
    gamma1 = tl.load(w_ptr + 5)
    q1 = (
        tl.load(w_ptr + 31)
        + tl.load(w_ptr + 23) * z0
        + tl.load(w_ptr + 24) * z1
        + tl.load(w_ptr + 25) * z2
        + tl.load(w_ptr + 26) * z3
        + tl.load(w_ptr + 27) * u0
        + tl.load(w_ptr + 28) * u1
        + tl.load(w_ptr + 29) * u2
        + tl.load(w_ptr + 30) * u3
    )
    kw10 = tl.load(w_ptr + 37)
    kw11 = tl.load(w_ptr + 38)
    kw12 = tl.load(w_ptr + 39)
    kw13 = tl.load(w_ptr + 40)
    kb1 = tl.load(w_ptr + 41)

    d10 = q1 - (kb1 + kw10 * h00 + kw11 * h01 + kw12 * h02 + kw13 * h03)
    d11 = q1 - (kb1 + kw10 * h10 + kw11 * h11 + kw12 * h12 + kw13 * h13)
    d12 = q1 - (kb1 + kw10 * h20 + kw11 * h21 + kw12 * h22 + kw13 * h23)
    d13 = q1 - (kb1 + kw10 * h30 + kw11 * h31 + kw12 * h32 + kw13 * h33)
    d14 = q1 - (kb1 + kw10 * h40 + kw11 * h41 + kw12 * h42 + kw13 * h43)

    l10 = -gamma1 * d10 * d10
    l11 = -gamma1 * d11 * d11
    l12 = -gamma1 * d12 * d12
    l13 = -gamma1 * d13 * d13
    l14 = -gamma1 * d14 * d14

    m1 = tl.maximum(l10, tl.maximum(l11, tl.maximum(l12, tl.maximum(l13, l14))))
    a10 = tl.exp(l10 - m1)
    a11 = tl.exp(l11 - m1)
    a12 = tl.exp(l12 - m1)
    a13 = tl.exp(l13 - m1)
    a14 = tl.exp(l14 - m1)
    inv1 = 1.0 / (a10 + a11 + a12 + a13 + a14)
    a10 = a10 * inv1
    a11 = a11 * inv1
    a12 = a12 * inv1
    a13 = a13 * inv1
    a14 = a14 * inv1

    vw10, vw11, vw12, vw13 = tl.load(w_ptr + 52), tl.load(w_ptr + 53), tl.load(w_ptr + 54), tl.load(w_ptr + 55)
    vw14, vw15, vw16, vw17 = tl.load(w_ptr + 56), tl.load(w_ptr + 57), tl.load(w_ptr + 58), tl.load(w_ptr + 59)
    vb10, vb11 = tl.load(w_ptr + 60), tl.load(w_ptr + 61)

    C2 = (
        a10 * (vb10 + vw10 * h00 + vw11 * h01 + vw12 * h02 + vw13 * h03)
        + a11 * (vb10 + vw10 * h10 + vw11 * h11 + vw12 * h12 + vw13 * h13)
        + a12 * (vb10 + vw10 * h20 + vw11 * h21 + vw12 * h22 + vw13 * h23)
        + a13 * (vb10 + vw10 * h30 + vw11 * h31 + vw12 * h32 + vw13 * h33)
        + a14 * (vb10 + vw10 * h40 + vw11 * h41 + vw12 * h42 + vw13 * h43)
    )
    C3 = (
        a10 * (vb11 + vw14 * h00 + vw15 * h01 + vw16 * h02 + vw17 * h03)
        + a11 * (vb11 + vw14 * h10 + vw15 * h11 + vw16 * h12 + vw17 * h13)
        + a12 * (vb11 + vw14 * h20 + vw15 * h21 + vw16 * h22 + vw17 * h23)
        + a13 * (vb11 + vw14 * h30 + vw15 * h31 + vw16 * h32 + vw17 * h33)
        + a14 * (vb11 + vw14 * h40 + vw15 * h41 + vw16 * h42 + vw17 * h43)
    )

    # Stage 3: Bias-free surprise-modulated context injection (W_s at 62..77)
    ws_g0 = tl.load(w_ptr + 62) * S0 + tl.load(w_ptr + 63) * S1 + tl.load(w_ptr + 64) * S2 + tl.load(w_ptr + 65) * S3
    ws_g1 = tl.load(w_ptr + 66) * S0 + tl.load(w_ptr + 67) * S1 + tl.load(w_ptr + 68) * S2 + tl.load(w_ptr + 69) * S3
    ws_g2 = tl.load(w_ptr + 70) * S0 + tl.load(w_ptr + 71) * S1 + tl.load(w_ptr + 72) * S2 + tl.load(w_ptr + 73) * S3
    ws_g3 = tl.load(w_ptr + 74) * S0 + tl.load(w_ptr + 75) * S1 + tl.load(w_ptr + 76) * S2 + tl.load(w_ptr + 77) * S3

    A0 = (2.0 * tl.sigmoid(2.0 * ws_g0) - 1.0) * C0
    A1 = (2.0 * tl.sigmoid(2.0 * ws_g1) - 1.0) * C1
    A2 = (2.0 * tl.sigmoid(2.0 * ws_g2) - 1.0) * C2
    A3 = (2.0 * tl.sigmoid(2.0 * ws_g3) - 1.0) * C3

    # Stage 4: Dissipative latent state ODE update (e = [u, C, A_surp, z] in R^16)
    # Layer 0: 16 -> 16 (state_w0 at 78..333, state_b0 at 334..349)
    # Accumulate output phi_e[0..3] via Layer 1: 16 -> 4 (state_w1 at 350..413, state_b1 at 414..417)
    phi0 = tl.load(w_ptr + 414)
    phi1 = tl.load(w_ptr + 415)
    phi2 = tl.load(w_ptr + 416)
    phi3 = tl.load(w_ptr + 417)

    for r in tl.static_range(0, 16):
        base = 78 + r * 16
        acc_h = (
            tl.load(w_ptr + 334 + r)
            + tl.load(w_ptr + base + 0) * u0
            + tl.load(w_ptr + base + 1) * u1
            + tl.load(w_ptr + base + 2) * u2
            + tl.load(w_ptr + base + 3) * u3
            + tl.load(w_ptr + base + 4) * C0
            + tl.load(w_ptr + base + 5) * C1
            + tl.load(w_ptr + base + 6) * C2
            + tl.load(w_ptr + base + 7) * C3
            + tl.load(w_ptr + base + 8) * A0
            + tl.load(w_ptr + base + 9) * A1
            + tl.load(w_ptr + base + 10) * A2
            + tl.load(w_ptr + base + 11) * A3
            + tl.load(w_ptr + base + 12) * z0
            + tl.load(w_ptr + base + 13) * z1
            + tl.load(w_ptr + base + 14) * z2
            + tl.load(w_ptr + base + 15) * z3
        )
        h_r = 2.0 * tl.sigmoid(2.0 * acc_h) - 1.0
        phi0 += tl.load(w_ptr + 350 + 0 * 16 + r) * h_r
        phi1 += tl.load(w_ptr + 350 + 1 * 16 + r) * h_r
        phi2 += tl.load(w_ptr + 350 + 2 * 16 + r) * h_r
        phi3 += tl.load(w_ptr + 350 + 3 * 16 + r) * h_r

    phi0 = 2.0 * tl.sigmoid(2.0 * phi0) - 1.0
    phi1 = 2.0 * tl.sigmoid(2.0 * phi1) - 1.0
    phi2 = 2.0 * tl.sigmoid(2.0 * phi2) - 1.0
    phi3 = 2.0 * tl.sigmoid(2.0 * phi3) - 1.0

    az0, az1, az2, az3 = tl.load(w_ptr + 6), tl.load(w_ptr + 7), tl.load(w_ptr + 8), tl.load(w_ptr + 9)
    lam0, lam1, lam2, lam3 = tl.load(w_ptr + 10), tl.load(w_ptr + 11), tl.load(w_ptr + 12), tl.load(w_ptr + 13)

    if USE_EXP_EULER:
        xl0 = lam0 * dt
        xl1 = lam1 * dt
        xl2 = lam2 * dt
        xl3 = lam3 * dt

        ps0 = tl.where(xl0 > 1.0e-6, (1.0 - tl.exp(-xl0)) / tl.maximum(lam0, 1.0e-12), dt * (1.0 - 0.5 * xl0 + (xl0 * xl0) / 6.0))
        ps1 = tl.where(xl1 > 1.0e-6, (1.0 - tl.exp(-xl1)) / tl.maximum(lam1, 1.0e-12), dt * (1.0 - 0.5 * xl1 + (xl1 * xl1) / 6.0))
        ps2 = tl.where(xl2 > 1.0e-6, (1.0 - tl.exp(-xl2)) / tl.maximum(lam2, 1.0e-12), dt * (1.0 - 0.5 * xl2 + (xl2 * xl2) / 6.0))
        ps3 = tl.where(xl3 > 1.0e-6, (1.0 - tl.exp(-xl3)) / tl.maximum(lam3, 1.0e-12), dt * (1.0 - 0.5 * xl3 + (xl3 * xl3) / 6.0))

        zn0 = tl.exp(-xl0) * z0 + ps0 * (az0 * phi0)
        zn1 = tl.exp(-xl1) * z1 + ps1 * (az1 * phi1)
        zn2 = tl.exp(-xl2) * z2 + ps2 * (az2 * phi2)
        zn3 = tl.exp(-xl3) * z3 + ps3 * (az3 * phi3)
    else:
        zn0 = z0 + dt * (-lam0 * z0 + az0 * phi0)
        zn1 = z1 + dt * (-lam1 * z1 + az1 * phi1)
        zn2 = z2 + dt * (-lam2 * z2 + az2 * phi2)
        zn3 = z3 + dt * (-lam3 * z3 + az3 * phi3)

    # Stage 5: Physics-locked phenotypic readout head ([z_next, u] in R^8 -> 12 -> 4)
    # ro_w0 at 418..513, ro_b0 at 514..525, ro_w1 at 526..573, ro_b1 at 574..577
    ro0 = tl.load(w_ptr + 574) + w_l1_anchor
    ro1 = tl.load(w_ptr + 575)
    ro2 = tl.load(w_ptr + 576)
    ro3 = tl.load(w_ptr + 577)

    for r in tl.static_range(0, 12):
        base = 418 + r * 8
        acc_r = (
            tl.load(w_ptr + 514 + r)
            + tl.load(w_ptr + base + 0) * zn0
            + tl.load(w_ptr + base + 1) * zn1
            + tl.load(w_ptr + base + 2) * zn2
            + tl.load(w_ptr + base + 3) * zn3
            + tl.load(w_ptr + base + 4) * u0
            + tl.load(w_ptr + base + 5) * u1
            + tl.load(w_ptr + base + 6) * u2
            + tl.load(w_ptr + base + 7) * u3
        )
        rh_r = 2.0 * tl.sigmoid(2.0 * acc_r) - 1.0
        ro0 += tl.load(w_ptr + 526 + 0 * 12 + r) * rh_r
        ro1 += tl.load(w_ptr + 526 + 1 * 12 + r) * rh_r
        ro2 += tl.load(w_ptr + 526 + 2 * 12 + r) * rh_r
        ro3 += tl.load(w_ptr + 526 + 3 * 12 + r) * rh_r

    v_max_val = V_max_cap * tl.sigmoid(ro0)
    r_prol_val = r_prol_cap * tl.sigmoid(ro1)
    r_death_val = r_death_cap * tl.sigmoid(ro2)
    chi_val = chi_cap * (2.0 * tl.sigmoid(2.0 * ro3) - 1.0)

    # Store H_out[5, 4, N], z_out[4, N], and phenotypic readouts
    tl.store(H_out_ptr + (0 * 4 + 0) * N + offs, h00, mask=mask)
    tl.store(H_out_ptr + (0 * 4 + 1) * N + offs, h01, mask=mask)
    tl.store(H_out_ptr + (0 * 4 + 2) * N + offs, h02, mask=mask)
    tl.store(H_out_ptr + (0 * 4 + 3) * N + offs, h03, mask=mask)

    tl.store(H_out_ptr + (1 * 4 + 0) * N + offs, h10, mask=mask)
    tl.store(H_out_ptr + (1 * 4 + 1) * N + offs, h11, mask=mask)
    tl.store(H_out_ptr + (1 * 4 + 2) * N + offs, h12, mask=mask)
    tl.store(H_out_ptr + (1 * 4 + 3) * N + offs, h13, mask=mask)

    tl.store(H_out_ptr + (2 * 4 + 0) * N + offs, h20, mask=mask)
    tl.store(H_out_ptr + (2 * 4 + 1) * N + offs, h21, mask=mask)
    tl.store(H_out_ptr + (2 * 4 + 2) * N + offs, h22, mask=mask)
    tl.store(H_out_ptr + (2 * 4 + 3) * N + offs, h23, mask=mask)

    tl.store(H_out_ptr + (3 * 4 + 0) * N + offs, h30, mask=mask)
    tl.store(H_out_ptr + (3 * 4 + 1) * N + offs, h31, mask=mask)
    tl.store(H_out_ptr + (3 * 4 + 2) * N + offs, h32, mask=mask)
    tl.store(H_out_ptr + (3 * 4 + 3) * N + offs, h33, mask=mask)

    tl.store(H_out_ptr + (4 * 4 + 0) * N + offs, h40, mask=mask)
    tl.store(H_out_ptr + (4 * 4 + 1) * N + offs, h41, mask=mask)
    tl.store(H_out_ptr + (4 * 4 + 2) * N + offs, h42, mask=mask)
    tl.store(H_out_ptr + (4 * 4 + 3) * N + offs, h43, mask=mask)

    tl.store(z_out_ptr + 0 * N + offs, zn0, mask=mask)
    tl.store(z_out_ptr + 1 * N + offs, zn1, mask=mask)
    tl.store(z_out_ptr + 2 * N + offs, zn2, mask=mask)
    tl.store(z_out_ptr + 3 * N + offs, zn3, mask=mask)

    tl.store(V_max_out_ptr + offs, v_max_val, mask=mask)
    tl.store(r_prol_out_ptr + offs, r_prol_val, mask=mask)
    tl.store(r_death_out_ptr + offs, r_death_val, mask=mask)
    tl.store(chi_out_ptr + offs, chi_val, mask=mask)


def launch_m3_tan_cell_triton(
    u: Any,
    z: Any,
    H: Any,
    flat_weights: Any,
    z_out: Any,
    H_out: Any,
    V_max_out: Any,
    r_prol_out: Any,
    r_death_out: Any,
    chi_out: Any,
    dt: float = 0.25,
    use_exp_euler: bool = DEFAULT_USE_EXP_EULER,
    V_max_cap: float = DEFAULT_V_MAX_CAP,
    r_prol_cap: float = DEFAULT_R_PROL_CAP,
    r_death_cap: float = DEFAULT_R_DEATH_CAP,
    chi_cap: float = DEFAULT_CHI_CAP,
    block_size: int = 256,
) -> None:
    """Launch the Triton M3TANCell kernel on CUDA tensors."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("OpenAI Triton is not installed in this Python environment.")
    N = int(u.shape[1])
    if N <= 0:
        return
    grid = (triton.cdiv(N, block_size),)
    m3_tan_cell_fused_triton[grid](
        u,
        z,
        H,
        flat_weights,
        z_out,
        H_out,
        V_max_out,
        r_prol_out,
        r_death_out,
        chi_out,
        N,
        float(dt),
        float(V_max_cap),
        float(r_prol_cap),
        float(r_death_cap),
        float(chi_cap),
        USE_EXP_EULER=bool(use_exp_euler),
        BLOCK_SIZE=int(block_size),
    )
