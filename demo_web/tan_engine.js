/**
 * TAN-Cell (578-Parameter) Pure ES6 JavaScript Simulation Engine
 *
 * Zero-dependency UMD/IIFE module compatible with both:
 *   - Browser <script src="tan_engine.js"></script> (file:// & GitHub Pages, global `TANEngine`)
 *   - Node.js `require('./tan_engine.js')`
 *
 * Implements exact Float64 equivalence with:
 *   - `src/tan_tissue/models.py` (5-block `M3TANCell`, Euler & Exponential Euler)
 *   - `src/tan_tissue/pde.py` (CIC gather/grad/splat + Patankar-IMEX RB-GS 2D PDE)
 *   - `src/tan_tissue/hard_rollout.py` (O(N) CSR Cell-List mechanics, M_mech substeps, mitosis, excision)
 *   - `src/tan_tissue/observables.py` (`hard_mode=True` 3-layer macroscopic radii + empty-tissue guard)
 *   - `src/tan_tissue/trust_diagnostics.py` (stateful `R_cons` & analytical latent ball bound `B_z`)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.TANEngine = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const GOLDEN_ANGLE_INV = 0.6180339887498949;

  const SIM_CONFIG = Object.freeze({
    // Spatial domain & time step
    L: 1.0,
    G: 64,
    dt: 0.25,
    l0_um: 550.0,

    // Reaction-Diffusion PDE & Patankar-IMEX RB-GS solver
    M_pde: 4,
    K_rb: 12,
    D_c: 0.025,
    K_m: 0.15,
    c_ext_norm: 1.0,
    D_p: 0.025,
    K_mp: 0.25,
    lambda_p: 0.05,
    V_pmax: 0.0008,
    gamma_0: 20.0,
    rho_seal: 120.0,

    // Overdamped mechanics & chemotaxis
    M_mech: 1,
    r_eq: 0.035,
    r_cut: 0.055,
    k_rep: 0.80,
    k_adh: 0.04,
    mu_mech: 0.25,
    eps_g: 0.05,

    // TAN-Cell dimensions & hard physics caps
    W: 5,
    d_u: 4,
    d_z: 4,
    V_max_cap: 0.0040,
    r_prol_cap: 0.60,
    r_death_cap: 0.80,
    chi_cap: 0.15,

    // Mitosis, debris & observables
    w_div: 0.85,
    eta_deb: 0.85,
    lambda_clr: 0.02,
    beta_obs: 20.0
  });

  // ============================================================================
  // Math & Array Helpers
  // ============================================================================

  function softplus(x) {
    if (x > 20.0) return x;
    return Math.log1p(Math.exp(x));
  }

  function sigmoid(x) {
    if (x >= 0.0) {
      return 1.0 / (1.0 + Math.exp(-x));
    }
    const ex = Math.exp(x);
    return ex / (1.0 + ex);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function flatten1DToFloat64(arr) {
    if (arr instanceof Float64Array) return new Float64Array(arr);
    if (ArrayBuffer.isView(arr)) return Float64Array.from(arr);
    const out = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      out[i] = Number(arr[i]);
    }
    return out;
  }

  function flatten2DToFloat64(arr, rows, cols) {
    const out = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      const row = arr[r];
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        out[off + c] = Number(row[c]);
      }
    }
    return out;
  }

  function createMulberry32(seed) {
    let a = (seed >>> 0) || 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    };
  }

  // ============================================================================
  // Weight Preparation & Exact 5-Block M3TANCell Forward Step
  // ============================================================================

  function prepareWeights(weightsJson) {
    if (!weightsJson || typeof weightsJson !== 'object') {
      throw new Error('weightsJson must be a non-null object');
    }
    if (weightsJson._prepared === true) {
      return weightsJson;
    }

    const sd = weightsJson.state_dict ? weightsJson.state_dict : weightsJson;
    const cfg = weightsJson.config || {};

    const W = Number(cfg.W !== undefined ? cfg.W : SIM_CONFIG.W);
    const d_u = Number(cfg.d_u !== undefined ? cfg.d_u : SIM_CONFIG.d_u);
    const d_z = Number(cfg.d_z !== undefined ? cfg.d_z : SIM_CONFIG.d_z);
    const V_max_cap = Number(cfg.V_max_cap !== undefined ? cfg.V_max_cap : SIM_CONFIG.V_max_cap);
    const r_prol_cap = Number(cfg.r_prol_cap !== undefined ? cfg.r_prol_cap : SIM_CONFIG.r_prol_cap);
    const r_death_cap = Number(cfg.r_death_cap !== undefined ? cfg.r_death_cap : SIM_CONFIG.r_death_cap);
    const chi_cap = Number(cfg.chi_cap !== undefined ? cfg.chi_cap : SIM_CONFIG.chi_cap);
    const lambdaMaxRaw = cfg.lambda_max !== undefined ? cfg.lambda_max : null;
    const lambda_max = lambdaMaxRaw === null ? null : Number(lambdaMaxRaw);
    if (lambda_max !== null && (!Number.isFinite(lambda_max) || lambda_max < 0.10)) {
      throw new Error('lambda_max must be finite and >= 0.10');
    }

    const epsRaw = flatten1DToFloat64(sd['eps_raw']);
    const gammaRaw = flatten1DToFloat64(sd['gamma_raw']);
    const alphaZRaw = flatten1DToFloat64(sd['alpha_z_raw']);
    const lambdaRaw = flatten1DToFloat64(sd['lambda_raw']);

    const eps = new Float64Array(d_u);
    for (let i = 0; i < d_u; i++) eps[i] = softplus(epsRaw[i]);

    const gamma = new Float64Array(2);
    for (let i = 0; i < 2; i++) gamma[i] = softplus(gammaRaw[i]);

    const alpha_z = new Float64Array(d_z);
    const lam = new Float64Array(d_z);
    let B_z = 0.0;
    for (let i = 0; i < d_z; i++) {
      alpha_z[i] = softplus(alphaZRaw[i]);
      let l = 0.10 + softplus(lambdaRaw[i]);
      if (lambda_max !== null && l > lambda_max) {
        l = lambda_max;
      }
      lam[i] = l;
      const ratio = alpha_z[i] / Math.max(l, 1e-12);
      if (ratio > B_z) B_z = ratio;
    }

    const q_w0 = flatten1DToFloat64(sd['q_projs.0.weight'][0]);
    const q_b0 = Number(sd['q_projs.0.bias'][0]);
    const q_w1 = flatten1DToFloat64(sd['q_projs.1.weight'][0]);
    const q_b1 = Number(sd['q_projs.1.bias'][0]);

    const k_w0 = flatten1DToFloat64(sd['k_projs.0.weight'][0]);
    const k_b0 = Number(sd['k_projs.0.bias'][0]);
    const k_w1 = flatten1DToFloat64(sd['k_projs.1.weight'][0]);
    const k_b1 = Number(sd['k_projs.1.bias'][0]);

    const v_w0 = flatten2DToFloat64(sd['v_projs.0.weight'], 2, 4);
    const v_b0 = flatten1DToFloat64(sd['v_projs.0.bias']);
    const v_w1 = flatten2DToFloat64(sd['v_projs.1.weight'], 2, 4);
    const v_b1 = flatten1DToFloat64(sd['v_projs.1.bias']);

    const W_s = flatten2DToFloat64(sd['W_s.weight'], 4, 4);

    const state_w0 = flatten2DToFloat64(sd['state_mlp.0.weight'], 16, 16);
    const state_b0 = flatten1DToFloat64(sd['state_mlp.0.bias']);
    const state_w1 = flatten2DToFloat64(sd['state_mlp.2.weight'], 4, 16);
    const state_b1 = flatten1DToFloat64(sd['state_mlp.2.bias']);

    const ro_w0 = flatten2DToFloat64(sd['readout_mlp.0.weight'], 12, 8);
    const ro_b0 = flatten1DToFloat64(sd['readout_mlp.0.bias']);
    const ro_w1 = flatten2DToFloat64(sd['readout_mlp.2.weight'], 4, 12);
    const ro_b1 = flatten1DToFloat64(sd['readout_mlp.2.bias']);

    return {
      _prepared: true,
      W,
      d_u,
      d_z,
      V_max_cap,
      r_prol_cap,
      r_death_cap,
      chi_cap,
      lambda_max,
      B_z,
      eps,
      gamma,
      alpha_z,
      lam,
      q_w0,
      q_b0,
      q_w1,
      q_b1,
      k_w0,
      k_b0,
      k_w1,
      k_b1,
      v_w0,
      v_b0,
      v_w1,
      v_b1,
      W_s,
      state_w0,
      state_b0,
      state_w1,
      state_b1,
      ro_w0,
      ro_b0,
      ro_w1,
      ro_b1
    };
  }

  // Reusable scratch buffers for softmax logits inside m3ForwardStep (up to W <= 64)
  const _logits0 = new Float64Array(64);
  const _logits1 = new Float64Array(64);

  function _m3ForwardStepCore(
    uFlat,
    zFlat,
    HFlat,
    nCells,
    dt,
    pw,
    useExpEuler,
    zNextOut,
    HNextOut,
    vMaxOut,
    rProlOut,
    rDeathOut,
    chiOut
  ) {
    const W = pw.W;
    const invW = 1.0 / W;
    const eps = pw.eps;
    const eps0 = eps[0], eps1 = eps[1], eps2 = eps[2], eps3 = eps[3];
    const g0 = pw.gamma[0];
    const g1 = pw.gamma[1];

    const qw0 = pw.q_w0, qb0 = pw.q_b0;
    const qw1 = pw.q_w1, qb1 = pw.q_b1;
    const kw0 = pw.k_w0, kb0 = pw.k_b0;
    const kw1 = pw.k_w1, kb1 = pw.k_b1;
    const vw0 = pw.v_w0, vb0 = pw.v_b0;
    const vw1 = pw.v_w1, vb1 = pw.v_b1;
    const Ws = pw.W_s;
    const sw0 = pw.state_w0, sb0 = pw.state_b0;
    const sw1 = pw.state_w1, sb1 = pw.state_b1;
    const az = pw.alpha_z, lam = pw.lam;
    const row0 = pw.ro_w0, rob0 = pw.ro_b0;
    const row1 = pw.ro_w1, rob1 = pw.ro_b1;

    const V_max_cap = pw.V_max_cap;
    const r_prol_cap = pw.r_prol_cap;
    const r_death_cap = pw.r_death_cap;
    const chi_cap = pw.chi_cap;

    // Precompute exponential Euler constants per latent dimension (constant across cells for a step)
    let dec0 = 0.0, dec1 = 0.0, dec2 = 0.0, dec3 = 0.0;
    let sc0 = 0.0, sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
    if (useExpEuler) {
      let lk = lam[0];
      let xl = lk * dt;
      dec0 = Math.exp(-xl);
      sc0 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[1];
      xl = lk * dt;
      dec1 = Math.exp(-xl);
      sc1 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[2];
      xl = lk * dt;
      dec2 = Math.exp(-xl);
      sc2 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[3];
      xl = lk * dt;
      dec3 = Math.exp(-xl);
      sc3 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);
    }

    const l0 = W <= 64 ? _logits0 : new Float64Array(W);
    const l1 = W <= 64 ? _logits1 : new Float64Array(W);
    const strideH = W * 4;

    for (let i = 0; i < nCells; i++) {
      const off4 = i * 4;
      const offH = i * strideH;

      const u0 = uFlat[off4];
      const u1 = uFlat[off4 + 1];
      const u2 = uFlat[off4 + 2];
      const u3 = uFlat[off4 + 3];

      const z0 = zFlat[off4];
      const z1 = zFlat[off4 + 1];
      const z2 = zFlat[off4 + 2];
      const z3 = zFlat[off4 + 3];

      // 0. History Window Shift + sum for Stage 1 mean
      let sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
      for (let tau = 0; tau < W; tau++) {
        const dst = offH + tau * 4;
        let h0, h1, h2, h3;
        if (tau < W - 1) {
          const src = offH + (tau + 1) * 4;
          h0 = HFlat[src];
          h1 = HFlat[src + 1];
          h2 = HFlat[src + 2];
          h3 = HFlat[src + 3];
        } else {
          h0 = u0;
          h1 = u1;
          h2 = u2;
          h3 = u3;
        }
        HNextOut[dst] = h0;
        HNextOut[dst + 1] = h1;
        HNextOut[dst + 2] = h2;
        HNextOut[dst + 3] = h3;
        sum0 += h0;
        sum1 += h1;
        sum2 += h2;
        sum3 += h3;
      }

      // 1. Stage 1 — Rectified Surprise Gate
      let S0 = u0 - sum0 * invW - eps0;
      let S1 = u1 - sum1 * invW - eps1;
      let S2 = u2 - sum2 * invW - eps2;
      let S3 = u3 - sum3 * invW - eps3;
      if (S0 < 0.0) S0 = 0.0;
      if (S1 < 0.0) S1 = 0.0;
      if (S2 < 0.0) S2 = 0.0;
      if (S3 < 0.0) S3 = 0.0;

      // 2. Stage 2 — 2-Head P1-A 1D Metric Band-Pass Temporal Attention
      const q0 = qb0 +
        qw0[0] * z0 + qw0[1] * z1 + qw0[2] * z2 + qw0[3] * z3 +
        qw0[4] * u0 + qw0[5] * u1 + qw0[6] * u2 + qw0[7] * u3;
      const q1 = qb1 +
        qw1[0] * z0 + qw1[1] * z1 + qw1[2] * z2 + qw1[3] * z3 +
        qw1[4] * u0 + qw1[5] * u1 + qw1[6] * u2 + qw1[7] * u3;

      let max0 = -Infinity;
      let max1 = -Infinity;
      for (let tau = 0; tau < W; tau++) {
        const ptr = offH + tau * 4;
        const h0 = HNextOut[ptr];
        const h1 = HNextOut[ptr + 1];
        const h2 = HNextOut[ptr + 2];
        const h3 = HNextOut[ptr + 3];

        const k0 = kb0 + kw0[0] * h0 + kw0[1] * h1 + kw0[2] * h2 + kw0[3] * h3;
        const k1 = kb1 + kw1[0] * h0 + kw1[1] * h1 + kw1[2] * h2 + kw1[3] * h3;

        const d0 = q0 - k0;
        const d1 = q1 - k1;
        const v0 = -g0 * d0 * d0;
        const v1 = -g1 * d1 * d1;
        l0[tau] = v0;
        l1[tau] = v1;
        if (v0 > max0) max0 = v0;
        if (v1 > max1) max1 = v1;
      }

      let sumE0 = 0.0;
      let sumE1 = 0.0;
      for (let tau = 0; tau < W; tau++) {
        const e0 = Math.exp(l0[tau] - max0);
        const e1 = Math.exp(l1[tau] - max1);
        l0[tau] = e0;
        l1[tau] = e1;
        sumE0 += e0;
        sumE1 += e1;
      }

      const invSE0 = 1.0 / sumE0;
      const invSE1 = 1.0 / sumE1;
      let c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
      for (let tau = 0; tau < W; tau++) {
        const a0 = l0[tau] * invSE0;
        const a1 = l1[tau] * invSE1;
        const ptr = offH + tau * 4;
        const h0 = HNextOut[ptr];
        const h1 = HNextOut[ptr + 1];
        const h2 = HNextOut[ptr + 2];
        const h3 = HNextOut[ptr + 3];

        const v00 = vb0[0] + vw0[0] * h0 + vw0[1] * h1 + vw0[2] * h2 + vw0[3] * h3;
        const v01 = vb0[1] + vw0[4] * h0 + vw0[5] * h1 + vw0[6] * h2 + vw0[7] * h3;
        const v10 = vb1[0] + vw1[0] * h0 + vw1[1] * h1 + vw1[2] * h2 + vw1[3] * h3;
        const v11 = vb1[1] + vw1[4] * h0 + vw1[5] * h1 + vw1[6] * h2 + vw1[7] * h3;

        c0 += a0 * v00;
        c1 += a0 * v01;
        c2 += a1 * v10;
        c3 += a1 * v11;
      }

      // 3. Stage 3 — Bias-Free Surprise-Modulated Context Injection
      const g_0 = Math.tanh(Ws[0] * S0 + Ws[1] * S1 + Ws[2] * S2 + Ws[3] * S3);
      const g_1 = Math.tanh(Ws[4] * S0 + Ws[5] * S1 + Ws[6] * S2 + Ws[7] * S3);
      const g_2 = Math.tanh(Ws[8] * S0 + Ws[9] * S1 + Ws[10] * S2 + Ws[11] * S3);
      const g_3 = Math.tanh(Ws[12] * S0 + Ws[13] * S1 + Ws[14] * S2 + Ws[15] * S3);
      const as0 = g_0 * c0;
      const as1 = g_1 * c1;
      const as2 = g_2 * c2;
      const as3 = g_3 * c3;

      // 4. Stage 4 — Dissipative Latent State ODE Update
      let phi0 = sb1[0];
      let phi1 = sb1[1];
      let phi2 = sb1[2];
      let phi3 = sb1[3];
      for (let h = 0; h < 16; h++) {
        const wOff = h * 16;
        const acc = sb0[h] +
          sw0[wOff] * u0 + sw0[wOff + 1] * u1 + sw0[wOff + 2] * u2 + sw0[wOff + 3] * u3 +
          sw0[wOff + 4] * c0 + sw0[wOff + 5] * c1 + sw0[wOff + 6] * c2 + sw0[wOff + 7] * c3 +
          sw0[wOff + 8] * as0 + sw0[wOff + 9] * as1 + sw0[wOff + 10] * as2 + sw0[wOff + 11] * as3 +
          sw0[wOff + 12] * z0 + sw0[wOff + 13] * z1 + sw0[wOff + 14] * z2 + sw0[wOff + 15] * z3;
        const act = Math.tanh(acc);
        phi0 += sw1[h] * act;
        phi1 += sw1[16 + h] * act;
        phi2 += sw1[32 + h] * act;
        phi3 += sw1[48 + h] * act;
      }

      const p0 = Math.tanh(phi0);
      const p1 = Math.tanh(phi1);
      const p2 = Math.tanh(phi2);
      const p3 = Math.tanh(phi3);

      let zn0, zn1, zn2, zn3;
      if (useExpEuler) {
        zn0 = dec0 * z0 + sc0 * (az[0] * p0);
        zn1 = dec1 * z1 + sc1 * (az[1] * p1);
        zn2 = dec2 * z2 + sc2 * (az[2] * p2);
        zn3 = dec3 * z3 + sc3 * (az[3] * p3);
      } else {
        zn0 = z0 + dt * (-lam[0] * z0 + az[0] * p0);
        zn1 = z1 + dt * (-lam[1] * z1 + az[1] * p1);
        zn2 = z2 + dt * (-lam[2] * z2 + az[2] * p2);
        zn3 = z3 + dt * (-lam[3] * z3 + az[3] * p3);
      }

      zNextOut[off4] = zn0;
      zNextOut[off4 + 1] = zn1;
      zNextOut[off4 + 2] = zn2;
      zNextOut[off4 + 3] = zn3;

      // 5. Stage 5 — Physics-Locked Phenotypic Readout Head
      let lo0 = rob1[0];
      let lo1 = rob1[1];
      let lo2 = rob1[2];
      let lo3 = rob1[3];
      for (let h = 0; h < 12; h++) {
        const rOff = h * 8;
        const acc = rob0[h] +
          row0[rOff] * zn0 + row0[rOff + 1] * zn1 + row0[rOff + 2] * zn2 + row0[rOff + 3] * zn3 +
          row0[rOff + 4] * u0 + row0[rOff + 5] * u1 + row0[rOff + 6] * u2 + row0[rOff + 7] * u3;
        const act = Math.tanh(acc);
        lo0 += row1[h] * act;
        lo1 += row1[12 + h] * act;
        lo2 += row1[24 + h] * act;
        lo3 += row1[36 + h] * act;
      }

      vMaxOut[i] = V_max_cap * sigmoid(lo0);
      rProlOut[i] = r_prol_cap * sigmoid(lo1);
      rDeathOut[i] = r_death_cap * sigmoid(lo2);
      chiOut[i] = chi_cap * Math.tanh(lo3);
    }
  }

  function m3ForwardStep(u, z, H, dt, preparedWeights, integratorMode, outBuffers) {
    const pw = prepareWeights(preparedWeights);
    const mode = integratorMode === undefined ? 'euler' : String(integratorMode);
    if (mode !== 'euler' && mode !== 'exp_euler') {
      throw new Error("Unsupported integratorMode: " + mode + "; expected 'euler' or 'exp_euler'.");
    }
    const useExpEuler = mode === 'exp_euler';
    const W = pw.W;

    let nCells;
    let uFlat, zFlat, HFlat;

    if (outBuffers && typeof outBuffers.nCells === 'number') {
      nCells = outBuffers.nCells | 0;
    } else if (Array.isArray(u) && u.length > 0 && Array.isArray(u[0])) {
      nCells = u.length;
    } else {
      nCells = (u.length / 4) | 0;
    }

    if (Array.isArray(u) && (u.length === 0 || Array.isArray(u[0]))) {
      uFlat = new Float64Array(nCells * 4);
      for (let i = 0; i < nCells; i++) {
        const ui = u[i];
        const o = i * 4;
        uFlat[o] = Number(ui[0]);
        uFlat[o + 1] = Number(ui[1]);
        uFlat[o + 2] = Number(ui[2]);
        uFlat[o + 3] = Number(ui[3]);
      }
    } else if (u instanceof Float64Array) {
      uFlat = u;
    } else {
      uFlat = Float64Array.from(u);
    }

    if (Array.isArray(z) && (z.length === 0 || Array.isArray(z[0]))) {
      zFlat = new Float64Array(nCells * 4);
      for (let i = 0; i < nCells; i++) {
        const zi = z[i];
        const o = i * 4;
        zFlat[o] = Number(zi[0]);
        zFlat[o + 1] = Number(zi[1]);
        zFlat[o + 2] = Number(zi[2]);
        zFlat[o + 3] = Number(zi[3]);
      }
    } else if (z instanceof Float64Array) {
      zFlat = z;
    } else {
      zFlat = Float64Array.from(z);
    }

    if (Array.isArray(H) && (H.length === 0 || Array.isArray(H[0]))) {
      HFlat = new Float64Array(nCells * W * 4);
      for (let i = 0; i < nCells; i++) {
        const Hi = H[i];
        const oBase = i * W * 4;
        for (let tau = 0; tau < W; tau++) {
          const Htau = Hi[tau];
          const o = oBase + tau * 4;
          HFlat[o] = Number(Htau[0]);
          HFlat[o + 1] = Number(Htau[1]);
          HFlat[o + 2] = Number(Htau[2]);
          HFlat[o + 3] = Number(Htau[3]);
        }
      }
    } else if (H instanceof Float64Array) {
      HFlat = H;
    } else {
      HFlat = Float64Array.from(H);
    }

    const z_next = (outBuffers && outBuffers.z_next) ? outBuffers.z_next : new Float64Array(nCells * 4);
    const H_next = (outBuffers && outBuffers.H_next) ? outBuffers.H_next : new Float64Array(nCells * W * 4);
    const V_max = (outBuffers && outBuffers.V_max) ? outBuffers.V_max : new Float64Array(nCells);
    const r_prol = (outBuffers && outBuffers.r_prol) ? outBuffers.r_prol : new Float64Array(nCells);
    const r_death = (outBuffers && outBuffers.r_death) ? outBuffers.r_death : new Float64Array(nCells);
    const chi = (outBuffers && outBuffers.chi) ? outBuffers.chi : new Float64Array(nCells);

    if (nCells > 0) {
      _m3ForwardStepCore(
        uFlat, zFlat, HFlat, nCells, Number(dt), pw, useExpEuler,
        z_next, H_next, V_max, r_prol, r_death, chi
      );
    }

    return { z_next, H_next, V_max, r_prol, r_death, chi };
  }

  // ============================================================================
  // Spatial Cell-List, Mechanics, CIC & Patankar-IMEX RB-GS PDE Kernels
  // ============================================================================

  function buildCellList(x, n, L, invHBin, nBinsX, cellBin, binCounts, binOffsets, binCursor, sortedIdx) {
    const nBins = nBinsX * nBinsX;
    for (let b = 0; b < nBins; b++) {
      binCounts[b] = 0;
      binCursor[b] = 0;
    }

    for (let i = 0; i < n; i++) {
      const o = i * 2;
      let bx = Math.floor((x[o] + L) * invHBin) | 0;
      let by = Math.floor((x[o + 1] + L) * invHBin) | 0;
      if (bx < 0) bx = 0;
      else if (bx >= nBinsX) bx = nBinsX - 1;
      if (by < 0) by = 0;
      else if (by >= nBinsX) by = nBinsX - 1;
      const b = bx * nBinsX + by;
      cellBin[i] = b;
      binCounts[b] += 1;
    }

    let acc = 0;
    binOffsets[0] = 0;
    for (let b = 0; b < nBins; b++) {
      acc += binCounts[b];
      binOffsets[b + 1] = acc;
    }

    for (let i = 0; i < n; i++) {
      const b = cellBin[i];
      const pos = binOffsets[b] + binCursor[b];
      binCursor[b] += 1;
      sortedIdx[pos] = i;
    }
  }

  function computeForcesAndRhoLoc(
    x, m, n, nBinsX, cellBin, binOffsets, sortedIdx,
    rEq, rCut, kRep, kAdh, FMech, rhoLoc
  ) {
    const invREq = 1.0 / rEq;
    const invRCut = 1.0 / rCut;
    const halfBand = 0.5 * (rCut - rEq);
    const adhScale = kAdh / (halfBand * halfBand);
    const inv6 = 1.0 / 6.0;

    for (let i = 0; i < n; i++) {
      const o = i * 2;
      const xi = x[o];
      const yi = x[o + 1];
      const mi = m[i];
      const b = cellBin[i];
      const bx = (b / nBinsX) | 0;
      const by = b - bx * nBinsX;

      let fx = 0.0;
      let fy = 0.0;
      let rhoAcc = 0.0;

      const bxLo = bx > 0 ? bx - 1 : 0;
      const bxHi = bx + 1 < nBinsX ? bx + 1 : nBinsX - 1;
      const byLo = by > 0 ? by - 1 : 0;
      const byHi = by + 1 < nBinsX ? by + 1 : nBinsX - 1;

      for (let nbx = bxLo; nbx <= bxHi; nbx++) {
        const rowOff = nbx * nBinsX;
        for (let nby = byLo; nby <= byHi; nby++) {
          const nb = rowOff + nby;
          const start = binOffsets[nb];
          const end = binOffsets[nb + 1];
          for (let p = start; p < end; p++) {
            const j = sortedIdx[p];
            if (j === i) continue;
            const oj = j * 2;
            const dx = xi - x[oj];
            const dy = yi - x[oj + 1];
            const r = Math.sqrt(dx * dx + dy * dy + 1e-16) + 1e-8;
            if (r < rCut) {
              const mj = m[j];
              const fMag = r < rEq
                ? kRep * (1.0 - r * invREq)
                : -adhScale * (r - rEq) * (rCut - r);
              const scale = (mi * mj * fMag) / r;
              fx += scale * dx;
              fy += scale * dy;
              const tRho = 1.0 - r * invRCut;
              rhoAcc += mj * tRho * tRho;
            }
          }
        }
      }

      FMech[o] = fx;
      FMech[o + 1] = fy;
      rhoLoc[i] = rhoAcc * inv6;
    }
  }

  function computeGridGrad(field, G, dxGrid, gradX, gradY) {
    const invDx = 1.0 / dxGrid;
    const inv2Dx = 0.5 * invDx;
    for (let i = 0; i < G; i++) {
      const row = i * G;
      const rowM = (i - 1) * G;
      const rowP = (i + 1) * G;
      for (let j = 0; j < G; j++) {
        const idx = row + j;
        if (i === 0) {
          gradX[idx] = (field[G + j] - field[j]) * invDx;
        } else if (i === G - 1) {
          gradX[idx] = (field[row + j] - field[rowM + j]) * invDx;
        } else {
          gradX[idx] = (field[rowP + j] - field[rowM + j]) * inv2Dx;
        }

        if (j === 0) {
          gradY[idx] = (field[row + 1] - field[row]) * invDx;
        } else if (j === G - 1) {
          gradY[idx] = (field[row + G - 1] - field[row + G - 2]) * invDx;
        } else {
          gradY[idx] = (field[idx + 1] - field[idx - 1]) * inv2Dx;
        }
      }
    }
  }

  function cicGatherStage1(x, n, G, L, cGrid, pGrid, gradX, gradY, rhoLoc, uOut, gradCOut) {
    const dxGrid = (2.0 * L) / (G - 1);
    const invDx = 1.0 / dxGrid;
    const gMax = G - 1;
    const iMax = G - 2;

    for (let i = 0; i < n; i++) {
      const o2 = i * 2;
      let gx = (x[o2] + L) * invDx;
      let gy = (x[o2 + 1] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;

      let i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0;
      else if (i0 > iMax) i0 = iMax;

      let j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0;
      else if (j0 > iMax) j0 = iMax;

      let fx = gx - i0;
      let fy = gy - j0;
      if (fx < 0.0) fx = 0.0;
      else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0;
      else if (fy > 1.0) fy = 1.0;

      const omx = 1.0 - fx;
      const omy = 1.0 - fy;
      const a00 = omx * omy;
      const a10 = fx * omy;
      const a01 = omx * fy;
      const a11 = fx * fy;

      const row0 = i0 * G;
      const row1 = (i0 + 1) * G;
      const idx00 = row0 + j0;
      const idx01 = idx00 + 1;
      const idx10 = row1 + j0;
      const idx11 = idx10 + 1;

      const cVal = a00 * cGrid[idx00] + a10 * cGrid[idx10] + a01 * cGrid[idx01] + a11 * cGrid[idx11];
      const pVal = a00 * pGrid[idx00] + a10 * pGrid[idx10] + a01 * pGrid[idx01] + a11 * pGrid[idx11];
      const gcX = a00 * gradX[idx00] + a10 * gradX[idx10] + a01 * gradX[idx01] + a11 * gradX[idx11];
      const gcY = a00 * gradY[idx00] + a10 * gradY[idx10] + a01 * gradY[idx01] + a11 * gradY[idx11];

      gradCOut[o2] = gcX;
      gradCOut[o2 + 1] = gcY;

      const o4 = i * 4;
      uOut[o4] = cVal;
      uOut[o4 + 1] = pVal;
      uOut[o4 + 2] = rhoLoc[i];
      uOut[o4 + 3] = Math.sqrt(gcX * gcX + gcY * gcY + 1e-16);
    }
  }

  function cicSplatFields(
    x, w, m, u, vMax, n, G, L, K_m, K_mp, V_pmax,
    rhoM, kappaC, kappaP, sCNeg
  ) {
    const GG = G * G;
    rhoM.fill(0.0, 0, GG);
    kappaC.fill(0.0, 0, GG);
    kappaP.fill(0.0, 0, GG);
    sCNeg.fill(0.0, 0, GG);

    const dxGrid = (2.0 * L) / (G - 1);
    const invDx = 1.0 / dxGrid;
    const invDx2 = invDx * invDx;
    const gMax = G - 1;
    const iMax = G - 2;

    for (let i = 0; i < n; i++) {
      const o2 = i * 2;
      let gx = (x[o2] + L) * invDx;
      let gy = (x[o2 + 1] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;

      let i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0;
      else if (i0 > iMax) i0 = iMax;

      let j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0;
      else if (j0 > iMax) j0 = iMax;

      let fx = gx - i0;
      let fy = gy - j0;
      if (fx < 0.0) fx = 0.0;
      else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0;
      else if (fy > 1.0) fy = 1.0;

      const omx = 1.0 - fx;
      const omy = 1.0 - fy;
      const a00 = omx * omy * invDx2;
      const a10 = fx * omy * invDx2;
      const a01 = omx * fy * invDx2;
      const a11 = fx * fy * invDx2;

      const row0 = i0 * G;
      const row1 = (i0 + 1) * G;
      const idx00 = row0 + j0;
      const idx01 = idx00 + 1;
      const idx10 = row1 + j0;
      const idx11 = idx10 + 1;

      const mi = m[i];
      const wi = w[i];
      const o4 = i * 4;
      let ci = u[o4];
      if (ci < 0.0) ci = 0.0;
      let pi = u[o4 + 1];
      if (pi < 0.0) pi = 0.0;

      const vmaxI = vMax[i];
      const vPos = vmaxI > 0.0 ? vmaxI : 0.0;
      const vNeg = vmaxI < 0.0 ? -vmaxI : 0.0;
      const mmCDenom = K_m + ci;
      const kcI = wi * (vPos / mmCDenom);
      const scNegI = wi * (vNeg * ci / mmCDenom);
      const kpI = wi * (V_pmax / (K_mp + pi));

      rhoM[idx00] += a00 * mi;
      rhoM[idx10] += a10 * mi;
      rhoM[idx01] += a01 * mi;
      rhoM[idx11] += a11 * mi;

      kappaC[idx00] += a00 * kcI;
      kappaC[idx10] += a10 * kcI;
      kappaC[idx01] += a01 * kcI;
      kappaC[idx11] += a11 * kcI;

      kappaP[idx00] += a00 * kpI;
      kappaP[idx10] += a10 * kpI;
      kappaP[idx01] += a01 * kpI;
      kappaP[idx11] += a11 * kpI;

      if (scNegI > 0.0) {
        sCNeg[idx00] += a00 * scNegI;
        sCNeg[idx10] += a10 * scNegI;
        sCNeg[idx01] += a01 * scNegI;
        sCNeg[idx11] += a11 * scNegI;
      }
    }

    for (let idx = 0; idx < GG; idx++) {
      if (sCNeg[idx] > 20.0) sCNeg[idx] = 20.0;
    }
  }

  function solvePdePatankarRBGS(
    cGrid, pGrid, rhoM, gammaBath, kappaC, kappaP, sCNeg, rhsC, rhsP,
    cExt, pExt, gamma0, rhoSeal, alphaC, alphaP, dtSub, lambdaP, M_pde, K_rb, G
  ) {
    const GG = G * G;
    const invSeal = 1.0 / rhoSeal;
    for (let idx = 0; idx < GG; idx++) {
      gammaBath[idx] = gamma0 * Math.exp(-rhoM[idx] * invSeal);
    }

    // Fast-path if drug is identically 0 everywhere
    let pAllZero = pExt === 0.0;
    if (pAllZero) {
      for (let idx = 0; idx < GG; idx++) {
        if (pGrid[idx] !== 0.0) {
          pAllZero = false;
          break;
        }
      }
    }

    const fourAc = 4.0 * alphaC;
    const fourAp = 4.0 * alphaP;

    for (let sub = 0; sub < M_pde; sub++) {
      // Dirichlet boundaries
      const lastRow = (G - 1) * G;
      for (let j = 0; j < G; j++) {
        cGrid[j] = cExt;
        cGrid[lastRow + j] = cExt;
        if (!pAllZero) {
          pGrid[j] = pExt;
          pGrid[lastRow + j] = pExt;
        }
      }
      for (let i = 0; i < G; i++) {
        const r = i * G;
        cGrid[r] = cExt;
        cGrid[r + G - 1] = cExt;
        if (!pAllZero) {
          pGrid[r] = pExt;
          pGrid[r + G - 1] = pExt;
        }
      }

      // Interior RHS
      for (let i = 1; i < G - 1; i++) {
        const r = i * G;
        for (let j = 1; j < G - 1; j++) {
          const idx = r + j;
          const gb = gammaBath[idx];
          const sn = sCNeg[idx];
          rhsC[idx] = cGrid[idx] + dtSub * (gb * cExt + (sn > 0.0 ? sn : 0.0));
          if (!pAllZero) {
            rhsP[idx] = pGrid[idx] + dtSub * (gb * pExt);
          }
        }
      }

      // K_rb Red-Black Gauss-Seidel sweeps
      for (let sweep = 0; sweep < K_rb; sweep++) {
        // Red: (i + j) % 2 === 0
        for (let i = 1; i < G - 1; i++) {
          const r = i * G;
          const jStart = 1 + ((0 - (i + 1)) & 1);
          for (let j = jStart; j < G - 1; j += 2) {
            const idx = r + j;
            const gb = gammaBath[idx];
            const nbrC = cGrid[idx - G] + cGrid[idx + G] + cGrid[idx - 1] + cGrid[idx + 1];
            cGrid[idx] = (rhsC[idx] + alphaC * nbrC) / (1.0 + dtSub * (gb + kappaC[idx]) + fourAc);
            if (!pAllZero) {
              const nbrP = pGrid[idx - G] + pGrid[idx + G] + pGrid[idx - 1] + pGrid[idx + 1];
              pGrid[idx] = (rhsP[idx] + alphaP * nbrP) / (1.0 + dtSub * (gb + kappaP[idx] + lambdaP) + fourAp);
            }
          }
        }
        // Black: (i + j) % 2 === 1
        for (let i = 1; i < G - 1; i++) {
          const r = i * G;
          const jStart = 1 + ((1 - (i + 1)) & 1);
          for (let j = jStart; j < G - 1; j += 2) {
            const idx = r + j;
            const gb = gammaBath[idx];
            const nbrC = cGrid[idx - G] + cGrid[idx + G] + cGrid[idx - 1] + cGrid[idx + 1];
            cGrid[idx] = (rhsC[idx] + alphaC * nbrC) / (1.0 + dtSub * (gb + kappaC[idx]) + fourAc);
            if (!pAllZero) {
              const nbrP = pGrid[idx - G] + pGrid[idx + G] + pGrid[idx - 1] + pGrid[idx + 1];
              pGrid[idx] = (rhsP[idx] + alphaP * nbrP) / (1.0 + dtSub * (gb + kappaP[idx] + lambdaP) + fourAp);
            }
          }
        }
      }
    }
  }

  function stepPositionsOnly(x, w, FMech, gradC, chi, n, dtMech, muMech, epsG, bound, xOut) {
    const epsG2 = epsG * epsG;
    for (let i = 0; i < n; i++) {
      const o2 = i * 2;
      const gcx = gradC[o2];
      const gcy = gradC[o2 + 1];
      const invGn = 1.0 / Math.sqrt(gcx * gcx + gcy * gcy + epsG2);
      const chemo = w[i] * chi[i];

      let nx = x[o2] + dtMech * (muMech * FMech[o2] + chemo * gcx * invGn);
      let ny = x[o2 + 1] + dtMech * (muMech * FMech[o2 + 1] + chemo * gcy * invGn);
      if (nx < -bound) nx = -bound;
      else if (nx > bound) nx = bound;
      if (ny < -bound) ny = -bound;
      else if (ny > bound) ny = bound;
      xOut[o2] = nx;
      xOut[o2 + 1] = ny;
    }
  }

  function stepBiomassAndDebrisOnly(w, d, rProl, rDeath, n, dt, etaDeb, lambdaClr, wOut, dOut) {
    for (let i = 0; i < n; i++) {
      const wi = w[i];
      const di = d[i];
      const rp = rProl[i];
      const rd = rDeath[i];

      let wn = wi + dt * (rp - rd) * wi;
      if (wn < 0.0) wn = 0.0;
      else if (wn > 1.0) wn = 1.0;
      wOut[i] = wn;

      let dn = di + dt * (etaDeb * rd * wi - lambdaClr * di);
      if (dn < 0.0) dn = 0.0;
      else if (dn > 1.0) dn = 1.0;
      dOut[i] = dn;
    }
  }

  function distPointToSegment(px, py, ax, ay, bx, by) {
    const abx = bx - ax;
    const aby = by - ay;
    const lenSq = abx * abx + aby * aby;
    if (lenSq <= 1e-24) {
      const dx = px - ax;
      const dy = py - ay;
      return Math.sqrt(dx * dx + dy * dy);
    }
    let t = ((px - ax) * abx + (py - ay) * aby) / lenSq;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    const cx = ax + t * abx;
    const cy = ay + t * aby;
    const dx = px - cx;
    const dy = py - cy;
    return Math.sqrt(dx * dx + dy * dy);
  }

  function relativeOrAbsExcess(maxVal, bound, tol) {
    if (!Number.isFinite(maxVal) || !Number.isFinite(bound)) return 0.0;
    if (bound <= 1e-8) {
      return Math.max(0.0, maxVal - Math.max(0.0, bound) - tol);
    }
    return Math.max(0.0, (maxVal / bound) - 1.0 - tol);
  }

  // ============================================================================
  // TANTissueSimulator Class (Preallocated Zero-GC Hot Loop)
  // ============================================================================

  class TANTissueSimulator {
    constructor(weightsJson, options) {
      const opts = options || {};
      this.weights = prepareWeights(weightsJson);
      this.cfg = Object.assign({}, SIM_CONFIG, opts.cfg || {});

      this.G = opts.G !== undefined ? (opts.G | 0) : (this.cfg.G | 0);
      this.L = opts.L !== undefined ? Number(opts.L) : Number(this.cfg.L);
      this.maxCells = opts.maxCells !== undefined ? (opts.maxCells | 0) : 2500;
      if (this.maxCells < 1) {
        throw new Error('maxCells must be >= 1');
      }
      if (this.G < 3) {
        throw new Error('Grid size G must be >= 3');
      }

      const maxCells = this.maxCells;
      const W = this.weights.W;
      const G = this.G;
      const GG = G * G;

      // Persistent particle state arrays
      this.x = new Float64Array(maxCells * 2);
      this.z = new Float64Array(maxCells * 4);
      this.H = new Float64Array(maxCells * W * 4);
      this.w = new Float64Array(maxCells);
      this.d = new Float64Array(maxCells);

      // Persistent PDE grids
      this.cGrid = new Float64Array(GG);
      this.pGrid = new Float64Array(GG);

      // Per-step particle scratch buffers
      this._m = new Float64Array(maxCells);
      this._F_mech = new Float64Array(maxCells * 2);
      this._rho_loc = new Float64Array(maxCells);
      this._u = new Float64Array(maxCells * 4);
      this._grad_c = new Float64Array(maxCells * 2);
      this._z_next = new Float64Array(maxCells * 4);
      this._H_next = new Float64Array(maxCells * W * 4);
      this.V_max = new Float64Array(maxCells);
      this.r_prol = new Float64Array(maxCells);
      this.r_death = new Float64Array(maxCells);
      this.chi = new Float64Array(maxCells);
      this._x_sub = new Float64Array(maxCells * 2);
      this._x_post = new Float64Array(maxCells * 2);
      this._w_pre = new Float64Array(maxCells);
      this._d_next = new Float64Array(maxCells);

      // Preallocated mitosis & excision scratch buffers (zero GC)
      this._parentIdx = new Int32Array(maxCells);
      this._keepMask = new Uint8Array(maxCells);
      this._outBuffers = {
        nCells: 0,
        z_next: this._z_next,
        H_next: this._H_next,
        V_max: this.V_max,
        r_prol: this.r_prol,
        r_death: this.r_death,
        chi: this.chi
      };

      // CSR Cell-List buffers
      this._hBin = Number(this.cfg.r_cut);
      this._invHBin = 1.0 / this._hBin;
      this._nBinsX = Math.max(1, Math.ceil((2.0 * this.L) / this._hBin));
      const nBins = this._nBinsX * this._nBinsX;
      this._cellBin = new Int32Array(maxCells);
      this._sortedIdx = new Int32Array(maxCells);
      this._binCounts = new Int32Array(nBins);
      this._binOffsets = new Int32Array(nBins + 1);
      this._binCursor = new Int32Array(nBins);

      // PDE scratch grids
      this._gradX = new Float64Array(GG);
      this._gradY = new Float64Array(GG);
      this._rhoM = new Float64Array(GG);
      this._gammaBath = new Float64Array(GG);
      this._kappaC = new Float64Array(GG);
      this._kappaP = new Float64Array(GG);
      this._sCNeg = new Float64Array(GG);
      this._rhsC = new Float64Array(GG);
      this._rhsP = new Float64Array(GG);

      // Simulation counters & stateful conservation trackers
      this.nActive = 0;
      this.t = 0.0;
      this.stepCount = 0;
      this.slotOverflowCount = 0;
      this.lastCExt = this.cfg.c_ext_norm;
      this.lastPExt = 0.0;
      this.prevCMax = this.cfg.c_ext_norm;
      this.prevPMax = 0.0;

      this.cGrid.fill(this.cfg.c_ext_norm);
      this.pGrid.fill(0.0);
    }

    initSpheroid(nCells, radius, seed, cExt, pExt) {
      const n = nCells === undefined ? 220 : (nCells | 0);
      const rad = radius === undefined ? 0.28 : Number(radius);
      const sd = seed === undefined ? 0 : (seed | 0);
      const c0 = cExt === undefined ? 1.0 : Number(cExt);
      const p0 = pExt === undefined ? 0.0 : Number(pExt);

      if (n < 0 || n > this.maxCells) {
        throw new Error('nCells (' + n + ') out of range [0, ' + this.maxCells + ']');
      }

      const cfg = this.cfg;
      const L = this.L;
      const G = this.G;
      const W = this.weights.W;
      const bound = L - cfg.r_eq;

      this.x.fill(0.0);
      this.z.fill(0.0);
      this.H.fill(0.0);
      this.w.fill(0.0);
      this.d.fill(0.0);
      this.V_max.fill(0.0);
      this.r_prol.fill(0.0);
      this.r_death.fill(0.0);
      this.chi.fill(0.0);
      this.cGrid.fill(c0);
      this.pGrid.fill(p0);

      this.nActive = n;
      this.t = 0.0;
      this.stepCount = 0;
      this.slotOverflowCount = 0;
      this.lastCExt = c0;
      this.lastPExt = p0;
      this.prevCMax = c0;
      this.prevPMax = p0;

      if (n > 0) {
        const rand = createMulberry32(sd);
        const theta0 = rand() * 2.0 * Math.PI;
        const sigma = 0.015 * cfg.r_eq;

        if (n === 1) {
          this.x[0] = 0.0;
          this.x[1] = 0.0;
        } else {
          for (let k = 0; k < n; k++) {
            const rk = rad * Math.sqrt((k + 0.5) / n);
            const tk = theta0 + 2.0 * Math.PI * k * GOLDEN_ANGLE_INV;
            let xk = rk * Math.cos(tk);
            let yk = rk * Math.sin(tk);
            if (rad > 0.0) {
              // Box-Muller normal jitter N(0, (0.015 * r_eq)^2)
              let u1 = rand();
              if (u1 < 1e-12) u1 = 1e-12;
              const u2 = rand();
              const mag = sigma * Math.sqrt(-2.0 * Math.log(u1));
              const ang = 2.0 * Math.PI * u2;
              xk += mag * Math.cos(ang);
              yk += mag * Math.sin(ang);
            }
            this.x[k * 2] = clamp(xk, -bound, bound);
            this.x[k * 2 + 1] = clamp(yk, -bound, bound);
          }
        }

        for (let k = 0; k < n; k++) {
          this.w[k] = 0.65;
          this.d[k] = 0.0;
          this._m[k] = 0.65;
        }

        // Compute Stage 1 initial u(0)
        buildCellList(
          this.x, n, L, this._invHBin, this._nBinsX,
          this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
        );
        computeForcesAndRhoLoc(
          this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
          cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
        );
        const dxGrid = (2.0 * L) / (G - 1);
        computeGridGrad(this.cGrid, G, dxGrid, this._gradX, this._gradY);
        cicGatherStage1(
          this.x, n, G, L, this.cGrid, this.pGrid,
          this._gradX, this._gradY, this._rho_loc, this._u, this._grad_c
        );

        // Fill H(0) with W copies of u(0)
        const strideH = W * 4;
        for (let i = 0; i < n; i++) {
          const uOff = i * 4;
          const u0 = this._u[uOff];
          const u1 = this._u[uOff + 1];
          const u2 = this._u[uOff + 2];
          const u3 = this._u[uOff + 3];
          const hBase = i * strideH;
          for (let tau = 0; tau < W; tau++) {
            const hOff = hBase + tau * 4;
            this.H[hOff] = u0;
            this.H[hOff + 1] = u1;
            this.H[hOff + 2] = u2;
            this.H[hOff + 3] = u3;
          }
        }

        // dt = 0.0 readout pass so t = 0 phenotypes & observables are immediately valid
        this._outBuffers.nCells = n;
        m3ForwardStep(this._u, this.z, this.H, 0.0, this.weights, 'euler', this._outBuffers);
      }
    }

    step(cExt, pExt, options) {
      const cExtVal = cExt === undefined ? 1.0 : Number(cExt);
      const pExtVal = pExt === undefined ? 0.0 : Number(pExt);
      const opts = options || {};
      const mMech = opts.mMech !== undefined ? (opts.mMech | 0) : (this.cfg.M_mech | 0);
      const integrator = opts.integrator !== undefined ? String(opts.integrator) : 'euler';
      const dtVal = opts.dt !== undefined ? Number(opts.dt) : Number(this.cfg.dt);

      if (mMech < 1) {
        throw new Error('mMech must be >= 1');
      }
      if (integrator !== 'euler' && integrator !== 'exp_euler') {
        throw new Error("Unsupported integrator: " + integrator + "; expected 'euler' or 'exp_euler'.");
      }

      const cfg = this.cfg;
      const G = this.G;
      const L = this.L;
      const GG = G * G;
      const n = this.nActive;
      const dxGrid = (2.0 * L) / (G - 1);
      const dtSub = dtVal / cfg.M_pde;
      const alphaC = cfg.D_c * dtSub / (dxGrid * dxGrid);
      const alphaP = cfg.D_p * dtSub / (dxGrid * dxGrid);

      // Snapshot pre-PDE grid maxima & update external bounds before PDE substeps
      let preCMax = -Infinity;
      let prePMax = -Infinity;
      for (let idx = 0; idx < GG; idx++) {
        const cv = this.cGrid[idx];
        const pv = this.pGrid[idx];
        if (cv > preCMax) preCMax = cv;
        if (pv > prePMax) prePMax = pv;
      }
      this.prevCMax = preCMax;
      this.prevPMax = prePMax;
      this.lastCExt = cExtVal;
      this.lastPExt = pExtVal;

      if (n > 0) {
        // Stage 1: Sense & O(N) Cell-List Mechanics
        for (let i = 0; i < n; i++) {
          this._m[i] = clamp(this.w[i] + this.d[i], 0.0, 1.0);
        }
        buildCellList(
          this.x, n, L, this._invHBin, this._nBinsX,
          this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
        );
        computeForcesAndRhoLoc(
          this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
          cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
        );
        computeGridGrad(this.cGrid, G, dxGrid, this._gradX, this._gradY);
        cicGatherStage1(
          this.x, n, G, L, this.cGrid, this.pGrid,
          this._gradX, this._gradY, this._rho_loc, this._u, this._grad_c
        );

        // Stage 2: Window Shift & M3TANCell Micro-Model
        this._outBuffers.nCells = n;
        m3ForwardStep(this._u, this.z, this.H, dtVal, this.weights, integrator, this._outBuffers);

        // Stage 3: CIC Splat
        cicSplatFields(
          this.x, this.w, this._m, this._u, this.V_max,
          n, G, L, cfg.K_m, cfg.K_mp, cfg.V_pmax,
          this._rhoM, this._kappaC, this._kappaP, this._sCNeg
        );
      } else {
        this._rhoM.fill(0.0);
        this._kappaC.fill(0.0);
        this._kappaP.fill(0.0);
        this._sCNeg.fill(0.0);
      }

      // Stage 3 (cont.): Patankar-IMEX RB-GS PDE Sub-Stepping
      solvePdePatankarRBGS(
        this.cGrid, this.pGrid, this._rhoM, this._gammaBath,
        this._kappaC, this._kappaP, this._sCNeg, this._rhsC, this._rhsP,
        cExtVal, pExtVal, cfg.gamma_0, cfg.rho_seal,
        alphaC, alphaP, dtSub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G
      );

      let nNew = n;
      let kDiv = 0;

      if (n > 0) {
        const bound = L - cfg.r_eq;

        // Stage 4: Overdamped Position Substeps + Biomass/Debris Update
        const dtMech = dtVal / mMech;
        stepPositionsOnly(
          this.x, this.w, this._F_mech, this._grad_c, this.chi,
          n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
        );
        for (let subM = 1; subM < mMech; subM++) {
          this._x_sub.set(this._x_post.subarray(0, n * 2));
          buildCellList(
            this._x_sub, n, L, this._invHBin, this._nBinsX,
            this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
          );
          computeForcesAndRhoLoc(
            this._x_sub, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
            cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
          );
          stepPositionsOnly(
            this._x_sub, this.w, this._F_mech, this._grad_c, this.chi,
            n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
          );
        }

        stepBiomassAndDebrisOnly(
          this.w, this.d, this.r_prol, this.r_death,
          n, dtVal, cfg.eta_deb, cfg.lambda_clr, this._w_pre, this._d_next
        );

        // Commit state updates for active cells [0 .. n-1]
        const W = this.weights.W;
        this.x.set(this._x_post.subarray(0, n * 2));
        this.z.set(this._z_next.subarray(0, n * 4));
        this.H.set(this._H_next.subarray(0, n * W * 4));
        this.w.set(this._w_pre.subarray(0, n));
        this.d.set(this._d_next.subarray(0, n));

        // Stage 5: Deterministic Mitosis into [n .. maxCells - 1]
        let nParents = 0;
        const wDiv = cfg.w_div;
        for (let i = 0; i < n; i++) {
          if (this.w[i] >= wDiv) {
            this._parentIdx[nParents++] = i;
          }
        }

        if (nParents > 0) {
          // In-place insertion sort descending by w_pre, tie-break ascending index (zero allocation)
          const pArr = this._parentIdx;
          for (let a = 1; a < nParents; a++) {
            const keyIdx = pArr[a];
            const keyW = this.w[keyIdx];
            let b = a - 1;
            while (b >= 0) {
              const bIdx = pArr[b];
              const bW = this.w[bIdx];
              if (bW < keyW || (bW === keyW && bIdx > keyIdx)) {
                pArr[b + 1] = bIdx;
                b--;
              } else {
                break;
              }
            }
            pArr[b + 1] = keyIdx;
          }

          const nVacant = this.maxCells - n;
          kDiv = nParents < nVacant ? nParents : nVacant;
          if (nParents > nVacant) {
            this.slotOverflowCount += (nParents - nVacant);
          }

          const strideH = W * 4;
          for (let mIdx = 0; mIdx < kDiv; mIdx++) {
            const pIdx = pArr[mIdx];
            const dIdx = n + mIdx;

            const p2 = pIdx * 2;
            const d2 = dIdx * 2;
            const gcx = this._grad_c[p2];
            const gcy = this._grad_c[p2 + 1];
            const gNorm = Math.sqrt(gcx * gcx + gcy * gcy + 1e-16);
            let ux, uy;
            if (gNorm > 1e-6) {
              ux = gcx / gNorm;
              uy = gcy / gNorm;
            } else {
              const ang = 2.0 * Math.PI * pIdx * GOLDEN_ANGLE_INV;
              ux = Math.cos(ang);
              uy = Math.sin(ang);
            }

            this.x[d2] = clamp(this.x[p2] + 0.015 * ux, -bound, bound);
            this.x[d2 + 1] = clamp(this.x[p2 + 1] + 0.015 * uy, -bound, bound);

            const halfW = 0.5 * this.w[pIdx];
            this.w[pIdx] = halfW;
            this.w[dIdx] = halfW;
            this.d[dIdx] = 0.0;

            const p4 = pIdx * 4;
            const d4 = dIdx * 4;
            this.z[d4] = this.z[p4];
            this.z[d4 + 1] = this.z[p4 + 1];
            this.z[d4 + 2] = this.z[p4 + 2];
            this.z[d4 + 3] = this.z[p4 + 3];

            const pH = pIdx * strideH;
            const dH = dIdx * strideH;
            for (let k = 0; k < strideH; k++) {
              this.H[dH + k] = this.H[pH + k];
            }

            this.V_max[dIdx] = this.V_max[pIdx];
            this.r_prol[dIdx] = this.r_prol[pIdx];
            this.r_death[dIdx] = this.r_death[pIdx];
            this.chi[dIdx] = this.chi[pIdx];
          }

          nNew = n + kDiv;
        }
      }

      this.nActive = nNew;
      this.stepCount += 1;
      this.t += dtVal;

      let zMaxAbs = 0.0;
      const zLen = nNew * 4;
      for (let i = 0; i < zLen; i++) {
        const av = Math.abs(this.z[i]);
        if (av > zMaxAbs) zMaxAbs = av;
      }

      return {
        nActive: nNew,
        nDivisions: kDiv,
        slotOverflowCount: this.slotOverflowCount,
        t: this.t,
        stepCount: this.stepCount,
        zMaxAbs: zMaxAbs
      };
    }

    _compactActive(keepMask, oldN) {
      const W = this.weights.W;
      const strideH = W * 4;
      let writeIdx = 0;
      for (let readIdx = 0; readIdx < oldN; readIdx++) {
        if (keepMask[readIdx]) {
          if (writeIdx !== readIdx) {
            const w2 = writeIdx * 2, r2 = readIdx * 2;
            this.x[w2] = this.x[r2];
            this.x[w2 + 1] = this.x[r2 + 1];

            const w4 = writeIdx * 4, r4 = readIdx * 4;
            this.z[w4] = this.z[r4];
            this.z[w4 + 1] = this.z[r4 + 1];
            this.z[w4 + 2] = this.z[r4 + 2];
            this.z[w4 + 3] = this.z[r4 + 3];

            const wH = writeIdx * strideH, rH = readIdx * strideH;
            for (let k = 0; k < strideH; k++) {
              this.H[wH + k] = this.H[rH + k];
            }

            this.w[writeIdx] = this.w[readIdx];
            this.d[writeIdx] = this.d[readIdx];
            this.V_max[writeIdx] = this.V_max[readIdx];
            this.r_prol[writeIdx] = this.r_prol[readIdx];
            this.r_death[writeIdx] = this.r_death[readIdx];
            this.chi[writeIdx] = this.chi[readIdx];
          }
          writeIdx++;
        }
      }

      const nNew = writeIdx;
      const removed = oldN - nNew;
      if (removed === 0) return 0;

      // Zero vacated tail cleanly across state & cached rate buffers
      this.x.fill(0.0, nNew * 2, oldN * 2);
      this.z.fill(0.0, nNew * 4, oldN * 4);
      this.H.fill(0.0, nNew * strideH, oldN * strideH);
      this.w.fill(0.0, nNew, oldN);
      this.d.fill(0.0, nNew, oldN);
      this.V_max.fill(0.0, nNew, oldN);
      this.r_prol.fill(0.0, nNew, oldN);
      this.r_death.fill(0.0, nNew, oldN);
      this.chi.fill(0.0, nNew, oldN);

      this.nActive = nNew;
      return removed;
    }

    exciseWedge(thetaMin, thetaMax) {
      const n = this.nActive;
      if (n === 0) return 0;

      let mTot = 0.0;
      let mx = 0.0;
      let my = 0.0;
      let ux = 0.0;
      let uy = 0.0;
      for (let i = 0; i < n; i++) {
        const mi = clamp(this.w[i] + this.d[i], 0.0, 1.0);
        const xi = this.x[i * 2];
        const yi = this.x[i * 2 + 1];
        mTot += mi;
        mx += mi * xi;
        my += mi * yi;
        ux += xi;
        uy += yi;
      }

      const comX = mTot > 1e-12 ? mx / mTot : ux / n;
      const comY = mTot > 1e-12 ? my / mTot : uy / n;
      const wrapAround = thetaMin > thetaMax;

      let anyRemoved = false;
      for (let i = 0; i < n; i++) {
        const dx = this.x[i * 2] - comX;
        const dy = this.x[i * 2 + 1] - comY;
        const theta = Math.atan2(dy, dx);
        const inWedge = wrapAround
          ? (theta >= thetaMin || theta <= thetaMax)
          : (theta >= thetaMin && theta <= thetaMax);
        this._keepMask[i] = inWedge ? 0 : 1;
        if (inWedge) anyRemoved = true;
      }

      if (!anyRemoved) return 0;
      return this._compactActive(this._keepMask, n);
    }

    exciseBrush(points, brushRadius) {
      const n = this.nActive;
      if (n === 0 || !points || points.length === 0) return 0;
      const rad = Number(brushRadius);
      if (!(rad >= 0.0)) return 0;

      const nPts = points.length;
      let anyRemoved = false;

      if (nPts === 1) {
        const p0 = points[0];
        const px0 = Array.isArray(p0) ? Number(p0[0]) : Number(p0.x);
        const py0 = Array.isArray(p0) ? Number(p0[1]) : Number(p0.y);
        const radSq = rad * rad;
        for (let i = 0; i < n; i++) {
          const dx = this.x[i * 2] - px0;
          const dy = this.x[i * 2 + 1] - py0;
          const hit = (dx * dx + dy * dy) <= radSq;
          this._keepMask[i] = hit ? 0 : 1;
          if (hit) anyRemoved = true;
        }
      } else {
        for (let i = 0; i < n; i++) {
          const cx = this.x[i * 2];
          const cy = this.x[i * 2 + 1];
          let minD = Infinity;
          for (let k = 0; k < nPts - 1; k++) {
            const pk = points[k];
            const pk1 = points[k + 1];
            const ax = Array.isArray(pk) ? Number(pk[0]) : Number(pk.x);
            const ay = Array.isArray(pk) ? Number(pk[1]) : Number(pk.y);
            const bx = Array.isArray(pk1) ? Number(pk1[0]) : Number(pk1.x);
            const by = Array.isArray(pk1) ? Number(pk1[1]) : Number(pk1.y);
            const dSeg = distPointToSegment(cx, cy, ax, ay, bx, by);
            if (dSeg < minD) minD = dSeg;
            if (minD <= rad) break;
          }
          const hit = minD <= rad;
          this._keepMask[i] = hit ? 0 : 1;
          if (hit) anyRemoved = true;
        }
      }

      if (!anyRemoved) return 0;
      return this._compactActive(this._keepMask, n);
    }

    computeObservables() {
      const n = this.nActive;
      if (n === 0) {
        return {
          nActive: 0,
          nProl: 0,
          nQuiesc: 0,
          nNecr: 0,
          M_alive: 0.0,
          M_necr: 0.0,
          M_tot: 0.0,
          R_eff: 0.0,
          R_inhib: 0.0,
          R_necr: 0.0,
          phi: 0.0,
          eta: 0.0,
          comX: 0.0,
          comY: 0.0
        };
      }

      const betaObs = this.cfg.beta_obs;
      const rEq = this.cfg.r_eq;

      let nProl = 0;
      let nQuiesc = 0;
      let nNecr = 0;
      let mAlive = 0.0;
      let mNecr = 0.0;
      let mTot = 0.0;
      let mQuiescPlusNecr = 0.0;
      let mx = 0.0;
      let my = 0.0;

      for (let i = 0; i < n; i++) {
        const wi = this.w[i];
        const di = this.d[i];
        const mi = clamp(wi + di, 0.0, 1.0);
        const rp = this.r_prol[i];
        const rd = this.r_death[i];

        const aliveHard = wi > 0.15;
        if (!aliveHard) {
          nNecr++;
        } else if (rp - rd > 0.08) {
          nProl++;
        } else {
          nQuiesc++;
        }

        const a = aliveHard ? 1.0 : 0.0;
        const p = a * sigmoid(betaObs * (rp - rd - 0.08));
        const q = a - p;

        const mProlI = p * mi;
        const mQuiescI = q * mi;
        const mNecrI = (1.0 - a) * mi;

        mAlive += mProlI + mQuiescI;
        mNecr += mNecrI;
        mQuiescPlusNecr += mQuiescI + mNecrI;
        mTot += mi;
        mx += mi * this.x[i * 2];
        my += mi * this.x[i * 2 + 1];
      }

      if (mTot < 1e-6) {
        return {
          nActive: 0,
          nProl: 0,
          nQuiesc: 0,
          nNecr: 0,
          M_alive: 0.0,
          M_necr: 0.0,
          M_tot: 0.0,
          R_eff: 0.0,
          R_inhib: 0.0,
          R_necr: 0.0,
          phi: 0.0,
          eta: 0.0,
          comX: 0.0,
          comY: 0.0
        };
      }

      const denomTot = mTot + 1e-8;
      const comX = mx / denomTot;
      const comY = my / denomTot;

      let mR2 = 0.0;
      for (let i = 0; i < n; i++) {
        const mi = clamp(this.w[i] + this.d[i], 0.0, 1.0);
        const dx = this.x[i * 2] - comX;
        const dy = this.x[i * 2 + 1] - comY;
        const r2 = dx * dx + dy * dy + 1e-10;
        mR2 += mi * r2;
      }

      const halfReq = 0.5 * rEq;
      const R_eff = Math.sqrt((2.0 * mR2) / denomTot + halfReq * halfReq);
      const phi = Math.sqrt(mQuiescPlusNecr / denomTot);
      const eta = Math.sqrt(mNecr / denomTot);
      const R_inhib = phi * R_eff;
      const R_necr = eta * R_eff;

      return {
        nActive: n,
        nProl: nProl,
        nQuiesc: nQuiesc,
        nNecr: nNecr,
        M_alive: mAlive,
        M_necr: mNecr,
        M_tot: mTot,
        R_eff: R_eff,
        R_inhib: R_inhib,
        R_necr: R_necr,
        phi: phi,
        eta: eta,
        comX: comX,
        comY: comY
      };
    }

    computeDiagnostics() {
      const n = this.nActive;
      const GG = this.G * this.G;
      const tol = 1e-6;

      let nonfiniteCount = 0;
      let negVmaxCount = 0;
      let vFinCount = 0;
      let negRpCount = 0;
      let rpFinCount = 0;
      let negRdCount = 0;
      let rdFinCount = 0;

      for (let i = 0; i < n; i++) {
        const vm = this.V_max[i];
        if (Number.isFinite(vm)) {
          vFinCount++;
          if (vm < 0.0) negVmaxCount++;
        } else {
          nonfiniteCount++;
        }

        const rp = this.r_prol[i];
        if (Number.isFinite(rp)) {
          rpFinCount++;
          if (rp < 0.0) negRpCount++;
        } else {
          nonfiniteCount++;
        }

        const rd = this.r_death[i];
        if (Number.isFinite(rd)) {
          rdFinCount++;
          if (rd < 0.0) negRdCount++;
        } else {
          nonfiniteCount++;
        }
      }

      let cMin = Infinity;
      let cMax = -Infinity;
      let cFinCount = 0;
      let pMin = Infinity;
      let pMax = -Infinity;
      let pFinCount = 0;

      for (let idx = 0; idx < GG; idx++) {
        const cv = this.cGrid[idx];
        if (Number.isFinite(cv)) {
          cFinCount++;
          if (cv < cMin) cMin = cv;
          if (cv > cMax) cMax = cv;
        } else {
          nonfiniteCount++;
        }

        const pv = this.pGrid[idx];
        if (Number.isFinite(pv)) {
          pFinCount++;
          if (pv < pMin) pMin = pv;
          if (pv > pMax) pMax = pv;
        } else {
          nonfiniteCount++;
        }
      }

      if (cFinCount === 0) {
        cMin = 0.0;
        cMax = 0.0;
      }
      if (pFinCount === 0) {
        pMin = 0.0;
        pMax = 0.0;
      }

      const totalElems = 3 * n + 2 * GG;
      let nonfiniteViolation = totalElems > 0 ? nonfiniteCount / totalElems : 0.0;

      const cMaxBound = Math.max(this.lastCExt, this.prevCMax);
      const pMaxBound = Math.max(this.lastPExt, this.prevPMax);
      if (!Number.isFinite(cMaxBound) || !Number.isFinite(pMaxBound)) {
        nonfiniteViolation = Math.max(nonfiniteViolation, 1.0);
      }

      const negVmaxFrac = vFinCount > 0 ? negVmaxCount / vFinCount : 0.0;
      const negRateFrac =
        (rpFinCount > 0 ? negRpCount / rpFinCount : 0.0) +
        (rdFinCount > 0 ? negRdCount / rdFinCount : 0.0);

      const nutrientExcess = (cFinCount > 0 && Number.isFinite(cMaxBound))
        ? relativeOrAbsExcess(cMax, cMaxBound, tol)
        : 0.0;
      const drugExcess = (pFinCount > 0 && Number.isFinite(pMaxBound))
        ? relativeOrAbsExcess(pMax, pMaxBound, tol)
        : 0.0;
      const positivityViolation = Math.max(0.0, -cMin, -pMin);

      const R_cons =
        nonfiniteViolation +
        negVmaxFrac +
        negRateFrac +
        nutrientExcess +
        drugExcess +
        positivityViolation;

      let zMaxAbs = 0.0;
      const zLen = n * 4;
      for (let i = 0; i < zLen; i++) {
        const zv = this.z[i];
        if (!Number.isFinite(zv)) {
          zMaxAbs = Infinity;
          break;
        }
        const av = Math.abs(zv);
        if (av > zMaxAbs) zMaxAbs = av;
      }

      return {
        cMin: cMin,
        cMax: cMax,
        pMin: pMin,
        pMax: pMax,
        zMaxAbs: zMaxAbs,
        B_z: this.weights.B_z,
        R_cons: R_cons
      };
    }
  }

  return {
    SIM_CONFIG: SIM_CONFIG,
    GOLDEN_ANGLE_INV: GOLDEN_ANGLE_INV,
    prepareWeights: prepareWeights,
    m3ForwardStep: m3ForwardStep,
    TANTissueSimulator: TANTissueSimulator
  };
});
