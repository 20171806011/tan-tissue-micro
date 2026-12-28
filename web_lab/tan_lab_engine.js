/**
 * TAN-Tissue Interactive Web Lab v2 — Pure ES6 5-Mode Simulation Engine
 *
 * Zero-dependency UMD/IIFE module compatible with:
 *   - Browser <script> / standalone inline embedding (globals `TANLabEngine` and `TANEngine`)
 *   - Node.js `require('./tan_lab_engine.js')`
 *
 * Implements exact IEEE-754 Float64 numerical equivalence with PyTorch/Numba sources:
 *   - Micro-models:
 *       1. `m3ForwardStep` (578p M3TANCell, `euler` & `exp_euler`)
 *       2. `filmForwardStep` (802p branchless FiLMTANCell, `euler` & `exp_euler`,
 *          strictly zero conditional branching on `cellType`)
 *       3. `metabolicForwardStep` (699p MetabolicPKTANCell, `euler` & `exp_euler`)
 *       4. `cardiacForwardStep` (709p CardiacTANCell, `euler` & `exp_euler`)
 *   - Macro-simulators:
 *       1. Mode 1: `Spheroid2DSimulator` (alias `TANTissueSimulator`) — 2D spheroid + surgical scalpel
 *       2. Mode 2: `ImmuneTMESimulator` — 4-type Immune TME with 2-field O2 + CXCL9/10 Patankar PDE
 *       3. Mode 3: `Spheroid3DSimulator` — True 3D spheroid (G=24, FCC packing, 27-bin Cell-List, trilinear CIC)
 *       4. Mode 4: `MetabolicTissueSimulator` — 4-field Warburg Acidosis & Henderson-Hasselbalch PK
 *       5. Mode 5: `CardiacBOCFSimulator` — 4V Human BOCF Electrophysiology & S1-S2 Spiral Reentry
 *   - Unified Session Controller: `TANLabSession` (telemetry, isolated per-mode histories, schedules, CSV/JSON export)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    var api = factory();
    root.TANLabEngine = api;
    root.TANEngine = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var GOLDEN_ANGLE_INV = 0.6180339887498949;
  var PLASTIC_RATIO_INV = 0.7548776662466927;

  var CELL_TYPES = Object.freeze({
    TUMOR: 0,
    CD8_TCELL: 1,
    MACROPHAGE: 2,
    CAF: 3
  });
  var CELL_TYPE_NAMES = Object.freeze(['Tumor', 'CD8+ T-cell', 'Macrophage', 'CAF/Stroma']);

  var SIM_CONFIG = Object.freeze({
    L: 1.0,
    G: 64,
    dt: 0.25,
    l0_um: 550.0,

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

    M_mech: 5,
    r_eq: 0.035,
    r_cut: 0.055,
    k_rep: 0.80,
    k_adh: 0.04,
    mu_mech: 0.25,
    eps_g: 0.05,

    W: 5,
    d_u: 4,
    d_z: 4,
    V_max_cap: 0.0040,
    r_prol_cap: 0.60,
    r_death_cap: 0.80,
    chi_cap: 0.15,

    w_div: 0.85,
    eta_deb: 0.85,
    lambda_clr: 0.02,
    beta_obs: 20.0
  });

  var TME_DEFAULTS = Object.freeze({
    L: 1.0,
    G: 64,
    dt: 0.25,
    M_pde: 4,
    K_rb: 12,
    D_c: 0.025,
    K_m: 0.15,
    c_ext: 1.0,
    gamma_0: 20.0,
    rho_seal: 120.0,
    D_q: 0.030,
    lambda_q: 0.08,
    q_ext: 0.0,
    gamma_q_scale: 0.0,
    K_hyp: 0.35,
    beta_hyp: 1.5,

    r_eq: 0.035,
    r_cut: 0.055,
    k_rep: 0.80,
    k_adh: 0.04,
    mu_mech: 0.25,
    eps_g: 0.05,
    M_mech: 4,
    w_div: 0.85,
    eta_deb: 0.85,
    lambda_clr: 0.02,
    W: 5,
    R_tumor: 0.25,
    w_init: 0.65,

    kappa_mob: [0.35, 2.2, 0.9, 0.02],
    mech_mob: [1.0, 1.0, 1.0, 0.02],
    q_sec_base: [0.0020, 0.0, 0.0035, 0.0],
    w_c_grad: [0.15, 0.0, 0.0, 0.0],
    w_q_grad: [0.0, 1.0, 0.85, 0.0],
    prol_scale: [1.0, 0.05, 0.02, 0.02],
    death_scale: [1.0, 0.12, 0.10, 0.05],
    is_tumor_mask: [1.0, 0.0, 0.0, 0.0],
    is_caf_mask: [0.0, 0.0, 0.0, 1.0],
    is_infiltrating_mask: [0.0, 1.0, 0.5, 0.0]
  });

  var TME_PRESETS = Object.freeze({
    hot_inflamed: Object.freeze({
      name: 'hot_inflamed',
      n_tumor: 260,
      n_tcell: 140,
      n_macrophage: 45,
      n_caf: 16,
      chemokine_secretion_scale: 1.6,
      caf_barrier_strength: 0.15,
      caf_rep_extra: 0.0,
      killing_boost: 1.45
    }),
    cold_excluded: Object.freeze({
      name: 'cold_excluded',
      n_tumor: 260,
      n_tcell: 140,
      n_macrophage: 45,
      n_caf: 140,
      chemokine_secretion_scale: 0.55,
      caf_barrier_strength: 45.0,
      caf_rep_extra: 5.0,
      killing_boost: 1.0
    })
  });

  var INTERVENTION_KNOBS = Object.freeze({
    chemokine_secretion_scale: 1.8,
    caf_barrier_strength: 0.20,
    caf_rep_extra: 0.0,
    killing_boost: 1.55
  });

  var SPHEROID_3D_DEFAULTS = Object.freeze({
    L: 0.60,
    G: 24,
    dt: 0.25,
    M_pde: 4,
    K_rb: 12,
    M_mech: 5,
    D_c: 0.025,
    K_m: 0.15,
    c_ext_norm: 0.80,
    D_p: 0.025,
    K_mp: 0.25,
    lambda_p: 0.05,
    V_pmax: 0.0008,
    gamma_0: 20.0,
    rho_seal: 120.0,
    r_eq: 0.035,
    r_cut: 0.055,
    k_rep: 0.80,
    k_adh: 0.04,
    mu_mech: 0.25,
    eps_g: 0.05,
    W: 5,
    d_u: 4,
    d_z: 4,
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
    var ex = Math.exp(x);
    return ex / (1.0 + ex);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function flatten1DToFloat64(arr) {
    if (arr instanceof Float64Array) return new Float64Array(arr);
    if (ArrayBuffer.isView(arr)) return Float64Array.from(arr);
    var out = new Float64Array(arr.length);
    for (var i = 0; i < arr.length; i++) {
      out[i] = Number(arr[i]);
    }
    return out;
  }

  function flatten2DToFloat64(arr, rows, cols) {
    var out = new Float64Array(rows * cols);
    for (var r = 0; r < rows; r++) {
      var row = arr[r];
      var off = r * cols;
      for (var c = 0; c < cols; c++) {
        out[off + c] = Number(row[c]);
      }
    }
    return out;
  }

  function createMulberry32(seed) {
    var a = (seed >>> 0) || 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    };
  }

  function createNormalSampler(rand) {
    var hasSpare = false;
    var spare = 0.0;
    return function () {
      if (hasSpare) {
        hasSpare = false;
        return spare;
      }
      var u1 = rand();
      if (u1 < 1e-12) u1 = 1e-12;
      var u2 = rand();
      var mag = Math.sqrt(-2.0 * Math.log(u1));
      var ang = 2.0 * Math.PI * u2;
      spare = mag * Math.sin(ang);
      hasSpare = true;
      return mag * Math.cos(ang);
    };
  }

  function relativeOrAbsExcess(maxVal, bound, tol) {
    if (!Number.isFinite(maxVal) || !Number.isFinite(bound)) return 0.0;
    if (bound <= 1e-8) {
      return Math.max(0.0, maxVal - Math.max(0.0, bound) - tol);
    }
    return Math.max(0.0, (maxVal / bound) - 1.0 - tol);
  }

  function _normalizeBatchInput2D(arr, nCells, cols) {
    if (Array.isArray(arr) && (arr.length === 0 || Array.isArray(arr[0]))) {
      var flat = new Float64Array(nCells * cols);
      for (var i = 0; i < nCells; i++) {
        var row = arr[i];
        var o = i * cols;
        for (var c = 0; c < cols; c++) {
          flat[o + c] = Number(row[c]);
        }
      }
      return flat;
    }
    if (arr instanceof Float64Array) return arr;
    return Float64Array.from(arr);
  }

  function _normalizeBatchInput3D(arr, nCells, W, cols) {
    if (Array.isArray(arr) && (arr.length === 0 || Array.isArray(arr[0]))) {
      var flat = new Float64Array(nCells * W * cols);
      for (var i = 0; i < nCells; i++) {
        var slice = arr[i];
        var oBase = i * W * cols;
        for (var tau = 0; tau < W; tau++) {
          var row = slice[tau];
          var o = oBase + tau * cols;
          for (var c = 0; c < cols; c++) {
            flat[o + c] = Number(row[c]);
          }
        }
      }
      return flat;
    }
    if (arr instanceof Float64Array) return arr;
    return Float64Array.from(arr);
  }

  function _normalizeIntIndexArray(arr) {
    if (arr instanceof Int32Array || arr instanceof Uint8Array || arr instanceof Uint16Array) {
      return arr;
    }
    var n = arr.length;
    var out = new Int32Array(n);
    for (var i = 0; i < n; i++) {
      out[i] = arr[i] | 0;
    }
    return out;
  }

  // ============================================================================
  // Weight Preparation (M3 578p & FiLM 802p)
  // ============================================================================

  function _extractM3BackboneFromStateDict(sd, cfg, keyPrefix) {
    var p = keyPrefix || '';
    var W = Number(cfg.W !== undefined ? cfg.W : SIM_CONFIG.W);
    var d_u = Number(cfg.d_u !== undefined ? cfg.d_u : SIM_CONFIG.d_u);
    var d_z = Number(cfg.d_z !== undefined ? cfg.d_z : SIM_CONFIG.d_z);
    var V_max_cap = Number(cfg.V_max_cap !== undefined ? cfg.V_max_cap : SIM_CONFIG.V_max_cap);
    var r_prol_cap = Number(cfg.r_prol_cap !== undefined ? cfg.r_prol_cap : SIM_CONFIG.r_prol_cap);
    var r_death_cap = Number(cfg.r_death_cap !== undefined ? cfg.r_death_cap : SIM_CONFIG.r_death_cap);
    var chi_cap = Number(cfg.chi_cap !== undefined ? cfg.chi_cap : SIM_CONFIG.chi_cap);
    var lambdaMaxRaw = cfg.lambda_max !== undefined ? cfg.lambda_max : null;
    var lambda_max = lambdaMaxRaw === null ? null : Number(lambdaMaxRaw);
    if (lambda_max !== null && (!Number.isFinite(lambda_max) || lambda_max < 0.10)) {
      throw new Error('lambda_max must be finite and >= 0.10');
    }

    var epsRaw = flatten1DToFloat64(sd[p + 'eps_raw']);
    var gammaRaw = flatten1DToFloat64(sd[p + 'gamma_raw']);
    var alphaZRaw = flatten1DToFloat64(sd[p + 'alpha_z_raw']);
    var lambdaRaw = flatten1DToFloat64(sd[p + 'lambda_raw']);

    var eps = new Float64Array(d_u);
    for (var i = 0; i < d_u; i++) eps[i] = softplus(epsRaw[i]);

    var gamma = new Float64Array(2);
    for (var g = 0; g < 2; g++) gamma[g] = softplus(gammaRaw[g]);

    var alpha_z = new Float64Array(d_z);
    var lam = new Float64Array(d_z);
    var B_z = 0.0;
    for (var j = 0; j < d_z; j++) {
      alpha_z[j] = softplus(alphaZRaw[j]);
      var l = 0.10 + softplus(lambdaRaw[j]);
      if (lambda_max !== null && l > lambda_max) {
        l = lambda_max;
      }
      lam[j] = l;
      var ratio = alpha_z[j] / Math.max(l, 1e-12);
      if (ratio > B_z) B_z = ratio;
    }

    return {
      W: W,
      d_u: d_u,
      d_z: d_z,
      V_max_cap: V_max_cap,
      r_prol_cap: r_prol_cap,
      r_death_cap: r_death_cap,
      chi_cap: chi_cap,
      lambda_max: lambda_max,
      B_z: B_z,
      eps: eps,
      gamma: gamma,
      alpha_z: alpha_z,
      lam: lam,
      q_w0: flatten1DToFloat64(sd[p + 'q_projs.0.weight'][0]),
      q_b0: Number(sd[p + 'q_projs.0.bias'][0]),
      q_w1: flatten1DToFloat64(sd[p + 'q_projs.1.weight'][0]),
      q_b1: Number(sd[p + 'q_projs.1.bias'][0]),
      k_w0: flatten1DToFloat64(sd[p + 'k_projs.0.weight'][0]),
      k_b0: Number(sd[p + 'k_projs.0.bias'][0]),
      k_w1: flatten1DToFloat64(sd[p + 'k_projs.1.weight'][0]),
      k_b1: Number(sd[p + 'k_projs.1.bias'][0]),
      v_w0: flatten2DToFloat64(sd[p + 'v_projs.0.weight'], 2, 4),
      v_b0: flatten1DToFloat64(sd[p + 'v_projs.0.bias']),
      v_w1: flatten2DToFloat64(sd[p + 'v_projs.1.weight'], 2, 4),
      v_b1: flatten1DToFloat64(sd[p + 'v_projs.1.bias']),
      W_s: flatten2DToFloat64(sd[p + 'W_s.weight'], 4, 4),
      state_w0: flatten2DToFloat64(sd[p + 'state_mlp.0.weight'], 16, 16),
      state_b0: flatten1DToFloat64(sd[p + 'state_mlp.0.bias']),
      state_w1: flatten2DToFloat64(sd[p + 'state_mlp.2.weight'], 4, 16),
      state_b1: flatten1DToFloat64(sd[p + 'state_mlp.2.bias']),
      ro_w0: flatten2DToFloat64(sd[p + 'readout_mlp.0.weight'], 12, 8),
      ro_b0: flatten1DToFloat64(sd[p + 'readout_mlp.0.bias']),
      ro_w1: flatten2DToFloat64(sd[p + 'readout_mlp.2.weight'], 4, 12),
      ro_b1: flatten1DToFloat64(sd[p + 'readout_mlp.2.bias'])
    };
  }

  function prepareM3Weights(bundleOrModel) {
    if (!bundleOrModel || typeof bundleOrModel !== 'object') {
      throw new Error('bundleOrModel must be a non-null object');
    }
    if (bundleOrModel._prepared === true) {
      if (bundleOrModel._kind === 'FiLM') {
        throw new Error('Expected M3 weights, got prepared FiLM weights');
      }
      return bundleOrModel;
    }

    var src = bundleOrModel.m3_578 ? bundleOrModel.m3_578 : bundleOrModel;
    if (src._prepared === true) {
      return src;
    }

    var sd = src.state_dict ? src.state_dict : src;
    var cfg = src.config || {};
    var pw = _extractM3BackboneFromStateDict(sd, cfg, '');
    pw._prepared = true;
    pw._kind = 'M3';
    pw.n_params = src.n_params !== undefined ? Number(src.n_params) : 578;
    pw.fp32_bytes = src.fp32_bytes !== undefined ? Number(src.fp32_bytes) : 2312;
    pw.sha256_fp32_weights = src.sha256_fp32_weights || null;
    return pw;
  }

  function prepareFiLMWeights(bundleOrModel) {
    if (!bundleOrModel || typeof bundleOrModel !== 'object') {
      throw new Error('bundleOrModel must be a non-null object');
    }
    if (bundleOrModel._prepared === true) {
      if (bundleOrModel._kind === 'FiLM') {
        return bundleOrModel;
      }
      throw new Error('Expected FiLM weights, got prepared M3 weights');
    }

    var src = bundleOrModel.film_802 ? bundleOrModel.film_802 : bundleOrModel;
    if (src._prepared === true) {
      return src;
    }

    var sd = src.state_dict ? src.state_dict : src;
    var cfg = src.config || {};
    var keyPrefix = sd['backbone.eps_raw'] !== undefined ? 'backbone.' : '';
    var pw = _extractM3BackboneFromStateDict(sd, cfg, keyPrefix);

    var filmGammaRaw = sd['film_gamma'];
    var filmBetaRaw = sd['film_beta'];
    if (!filmGammaRaw || !filmBetaRaw) {
      throw new Error('Missing film_gamma or film_beta in FiLM state_dict');
    }

    var numCellTypes = src.num_cell_types !== undefined
      ? (src.num_cell_types | 0)
      : (cfg.num_cell_types !== undefined ? (cfg.num_cell_types | 0) : filmGammaRaw.length);
    var filmDim = src.film_dim !== undefined ? (src.film_dim | 0) : 28;
    var filmGamma = flatten2DToFloat64(filmGammaRaw, numCellTypes, filmDim);
    var filmBeta = flatten2DToFloat64(filmBetaRaw, numCellTypes, filmDim);

    var maskRaw = cfg.kill_type_mask !== undefined ? cfg.kill_type_mask : [0.0, 1.0, 0.15, 0.0];
    var killTypeMask = flatten1DToFloat64(maskRaw);
    var r_kill_cap = cfg.r_kill_cap !== undefined ? Number(cfg.r_kill_cap) : 1.20;

    pw._prepared = true;
    pw._kind = 'FiLM';
    pw.numCellTypes = numCellTypes;
    pw.filmDim = filmDim;
    pw.filmGamma = filmGamma;
    pw.filmBeta = filmBeta;
    pw.killTypeMask = killTypeMask;
    pw.r_kill_cap = r_kill_cap;
    pw.n_params = src.n_params !== undefined ? Number(src.n_params) : 802;
    pw.fp32_bytes = src.fp32_bytes !== undefined ? Number(src.fp32_bytes) : 3208;
    pw.sha256_fp32_weights = src.sha256_fp32_weights || null;
    return pw;
  }

  function prepareWeights(bundleOrModel) {
    if (!bundleOrModel || typeof bundleOrModel !== 'object') {
      throw new Error('bundleOrModel must be a non-null object');
    }
    if (bundleOrModel._prepared === true) {
      return bundleOrModel;
    }
    if (bundleOrModel.m3_578 && bundleOrModel.film_802) {
      return prepareM3Weights(bundleOrModel);
    }
    if (
      bundleOrModel.film_802 ||
      bundleOrModel.film_gamma ||
      (bundleOrModel.state_dict && bundleOrModel.state_dict.film_gamma)
    ) {
      return prepareFiLMWeights(bundleOrModel);
    }
    return prepareM3Weights(bundleOrModel);
  }

  // ============================================================================
  // Exact 5-Block M3TANCell & Strictly Branchless FiLMTANCell Forward Steps
  // ============================================================================

  var _logits0 = new Float64Array(64);
  var _logits1 = new Float64Array(64);

  function _m3ForwardStepCore(
    uFlat, zFlat, HFlat, nCells, dt, pw, useExpEuler,
    zNextOut, HNextOut, vMaxOut, rProlOut, rDeathOut, chiOut
  ) {
    var W = pw.W;
    var invW = 1.0 / W;
    var eps = pw.eps;
    var eps0 = eps[0], eps1 = eps[1], eps2 = eps[2], eps3 = eps[3];
    var g0 = pw.gamma[0];
    var g1 = pw.gamma[1];

    var qw0 = pw.q_w0, qb0 = pw.q_b0;
    var qw1 = pw.q_w1, qb1 = pw.q_b1;
    var kw0 = pw.k_w0, kb0 = pw.k_b0;
    var kw1 = pw.k_w1, kb1 = pw.k_b1;
    var vw0 = pw.v_w0, vb0 = pw.v_b0;
    var vw1 = pw.v_w1, vb1 = pw.v_b1;
    var Ws = pw.W_s;
    var sw0 = pw.state_w0, sb0 = pw.state_b0;
    var sw1 = pw.state_w1, sb1 = pw.state_b1;
    var az = pw.alpha_z, lam = pw.lam;
    var row0 = pw.ro_w0, rob0 = pw.ro_b0;
    var row1 = pw.ro_w1, rob1 = pw.ro_b1;

    var V_max_cap = pw.V_max_cap;
    var r_prol_cap = pw.r_prol_cap;
    var r_death_cap = pw.r_death_cap;
    var chi_cap = pw.chi_cap;

    var dec0 = 0.0, dec1 = 0.0, dec2 = 0.0, dec3 = 0.0;
    var sc0 = 0.0, sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
    if (useExpEuler) {
      var lk, xl;
      lk = lam[0]; xl = lk * dt;
      dec0 = Math.exp(-xl);
      sc0 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[1]; xl = lk * dt;
      dec1 = Math.exp(-xl);
      sc1 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[2]; xl = lk * dt;
      dec2 = Math.exp(-xl);
      sc2 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[3]; xl = lk * dt;
      dec3 = Math.exp(-xl);
      sc3 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);
    }

    var l0 = W <= 64 ? _logits0 : new Float64Array(W);
    var l1 = W <= 64 ? _logits1 : new Float64Array(W);
    var strideH = W * 4;

    for (var i = 0; i < nCells; i++) {
      var off4 = i * 4;
      var offH = i * strideH;

      var u0 = uFlat[off4];
      var u1 = uFlat[off4 + 1];
      var u2 = uFlat[off4 + 2];
      var u3 = uFlat[off4 + 3];

      var z0 = zFlat[off4];
      var z1 = zFlat[off4 + 1];
      var z2 = zFlat[off4 + 2];
      var z3 = zFlat[off4 + 3];

      var sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
      for (var tIdx = 0; tIdx < W; tIdx++) {
        var dst = offH + tIdx * 4;
        var h0, h1, h2, h3;
        if (tIdx < W - 1) {
          var src = offH + (tIdx + 1) * 4;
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

      var S0 = u0 - sum0 * invW - eps0; if (S0 < 0.0) S0 = 0.0;
      var S1 = u1 - sum1 * invW - eps1; if (S1 < 0.0) S1 = 0.0;
      var S2 = u2 - sum2 * invW - eps2; if (S2 < 0.0) S2 = 0.0;
      var S3 = u3 - sum3 * invW - eps3; if (S3 < 0.0) S3 = 0.0;

      var q0 = qb0 +
        qw0[0] * z0 + qw0[1] * z1 + qw0[2] * z2 + qw0[3] * z3 +
        qw0[4] * u0 + qw0[5] * u1 + qw0[6] * u2 + qw0[7] * u3;
      var q1 = qb1 +
        qw1[0] * z0 + qw1[1] * z1 + qw1[2] * z2 + qw1[3] * z3 +
        qw1[4] * u0 + qw1[5] * u1 + qw1[6] * u2 + qw1[7] * u3;

      var max0 = -Infinity;
      var max1 = -Infinity;
      for (var tIdx2 = 0; tIdx2 < W; tIdx2++) {
        var ptr = offH + tIdx2 * 4;
        var kh0 = HNextOut[ptr];
        var kh1 = HNextOut[ptr + 1];
        var kh2 = HNextOut[ptr + 2];
        var kh3 = HNextOut[ptr + 3];

        var k0 = kb0 + kw0[0] * kh0 + kw0[1] * kh1 + kw0[2] * kh2 + kw0[3] * kh3;
        var k1 = kb1 + kw1[0] * kh0 + kw1[1] * kh1 + kw1[2] * kh2 + kw1[3] * kh3;

        var d0 = q0 - k0;
        var d1 = q1 - k1;
        var v0 = -g0 * d0 * d0;
        var v1 = -g1 * d1 * d1;
        l0[tIdx2] = v0;
        l1[tIdx2] = v1;
        if (v0 > max0) max0 = v0;
        if (v1 > max1) max1 = v1;
      }

      var sumE0 = 0.0;
      var sumE1 = 0.0;
      for (var tIdx3 = 0; tIdx3 < W; tIdx3++) {
        var e0 = Math.exp(l0[tIdx3] - max0);
        var e1 = Math.exp(l1[tIdx3] - max1);
        l0[tIdx3] = e0;
        l1[tIdx3] = e1;
        sumE0 += e0;
        sumE1 += e1;
      }

      var invSE0 = 1.0 / sumE0;
      var invSE1 = 1.0 / sumE1;
      var c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
      for (var tIdx4 = 0; tIdx4 < W; tIdx4++) {
        var a0 = l0[tIdx4] * invSE0;
        var a1 = l1[tIdx4] * invSE1;
        var ptr4 = offH + tIdx4 * 4;
        var vh0 = HNextOut[ptr4];
        var vh1 = HNextOut[ptr4 + 1];
        var vh2 = HNextOut[ptr4 + 2];
        var vh3 = HNextOut[ptr4 + 3];

        var v00 = vb0[0] + vw0[0] * vh0 + vw0[1] * vh1 + vw0[2] * vh2 + vw0[3] * vh3;
        var v01 = vb0[1] + vw0[4] * vh0 + vw0[5] * vh1 + vw0[6] * vh2 + vw0[7] * vh3;
        var v10 = vb1[0] + vw1[0] * vh0 + vw1[1] * vh1 + vw1[2] * vh2 + vw1[3] * vh3;
        var v11 = vb1[1] + vw1[4] * vh0 + vw1[5] * vh1 + vw1[6] * vh2 + vw1[7] * vh3;

        c0 += a0 * v00;
        c1 += a0 * v01;
        c2 += a1 * v10;
        c3 += a1 * v11;
      }

      var g_0 = Math.tanh(Ws[0] * S0 + Ws[1] * S1 + Ws[2] * S2 + Ws[3] * S3);
      var g_1 = Math.tanh(Ws[4] * S0 + Ws[5] * S1 + Ws[6] * S2 + Ws[7] * S3);
      var g_2 = Math.tanh(Ws[8] * S0 + Ws[9] * S1 + Ws[10] * S2 + Ws[11] * S3);
      var g_3 = Math.tanh(Ws[12] * S0 + Ws[13] * S1 + Ws[14] * S2 + Ws[15] * S3);
      var as0 = g_0 * c0;
      var as1 = g_1 * c1;
      var as2 = g_2 * c2;
      var as3 = g_3 * c3;

      var phi0 = sb1[0], phi1 = sb1[1], phi2 = sb1[2], phi3 = sb1[3];
      for (var h = 0; h < 16; h++) {
        var wOff = h * 16;
        var acc = sb0[h] +
          sw0[wOff] * u0 + sw0[wOff + 1] * u1 + sw0[wOff + 2] * u2 + sw0[wOff + 3] * u3 +
          sw0[wOff + 4] * c0 + sw0[wOff + 5] * c1 + sw0[wOff + 6] * c2 + sw0[wOff + 7] * c3 +
          sw0[wOff + 8] * as0 + sw0[wOff + 9] * as1 + sw0[wOff + 10] * as2 + sw0[wOff + 11] * as3 +
          sw0[wOff + 12] * z0 + sw0[wOff + 13] * z1 + sw0[wOff + 14] * z2 + sw0[wOff + 15] * z3;
        var act = Math.tanh(acc);
        phi0 += sw1[h] * act;
        phi1 += sw1[16 + h] * act;
        phi2 += sw1[32 + h] * act;
        phi3 += sw1[48 + h] * act;
      }

      var p0 = Math.tanh(phi0);
      var p1 = Math.tanh(phi1);
      var p2 = Math.tanh(phi2);
      var p3 = Math.tanh(phi3);

      var zn0, zn1, zn2, zn3;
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

      var lo0 = rob1[0], lo1 = rob1[1], lo2 = rob1[2], lo3 = rob1[3];
      for (var r = 0; r < 12; r++) {
        var rOff = r * 8;
        var rAcc = rob0[r] +
          row0[rOff] * zn0 + row0[rOff + 1] * zn1 + row0[rOff + 2] * zn2 + row0[rOff + 3] * zn3 +
          row0[rOff + 4] * u0 + row0[rOff + 5] * u1 + row0[rOff + 6] * u2 + row0[rOff + 7] * u3;
        var rAct = Math.tanh(rAcc);
        lo0 += row1[r] * rAct;
        lo1 += row1[12 + r] * rAct;
        lo2 += row1[24 + r] * rAct;
        lo3 += row1[36 + r] * rAct;
      }

      vMaxOut[i] = V_max_cap * sigmoid(lo0);
      rProlOut[i] = r_prol_cap * sigmoid(lo1);
      rDeathOut[i] = r_death_cap * sigmoid(lo2);
      chiOut[i] = chi_cap * Math.tanh(lo3);
    }
  }

  function m3ForwardStep(u, z, H, dt, preparedWeights, integratorMode, outBuffers) {
    var pw = prepareM3Weights(preparedWeights);
    var mode = integratorMode === undefined ? 'euler' : String(integratorMode);
    if (mode !== 'euler' && mode !== 'exp_euler') {
      throw new Error("Unsupported integratorMode: " + mode + "; expected 'euler' or 'exp_euler'.");
    }
    var useExpEuler = mode === 'exp_euler';
    var W = pw.W;

    var nCells;
    if (outBuffers && typeof outBuffers.nCells === 'number') {
      nCells = outBuffers.nCells | 0;
    } else if (Array.isArray(u) && u.length > 0 && Array.isArray(u[0])) {
      nCells = u.length;
    } else {
      nCells = (u.length / 4) | 0;
    }

    var uFlat = _normalizeBatchInput2D(u, nCells, 4);
    var zFlat = _normalizeBatchInput2D(z, nCells, 4);
    var HFlat = _normalizeBatchInput3D(H, nCells, W, 4);

    var z_next = (outBuffers && outBuffers.z_next) ? outBuffers.z_next : new Float64Array(nCells * 4);
    var H_next = (outBuffers && outBuffers.H_next) ? outBuffers.H_next : new Float64Array(nCells * W * 4);
    var V_max = (outBuffers && outBuffers.V_max) ? outBuffers.V_max : new Float64Array(nCells);
    var r_prol = (outBuffers && outBuffers.r_prol) ? outBuffers.r_prol : new Float64Array(nCells);
    var r_death = (outBuffers && outBuffers.r_death) ? outBuffers.r_death : new Float64Array(nCells);
    var chi = (outBuffers && outBuffers.chi) ? outBuffers.chi : new Float64Array(nCells);

    if (nCells > 0) {
      _m3ForwardStepCore(
        uFlat, zFlat, HFlat, nCells, Number(dt), pw, useExpEuler,
        z_next, H_next, V_max, r_prol, r_death, chi
      );
    }

    return { z_next: z_next, H_next: H_next, V_max: V_max, r_prol: r_prol, r_death: r_death, chi: chi };
  }

  /**
   * Branchless FiLM forward kernel:
   * ZERO if/else or ternary ?: branching on cell type / index anywhere inside!
   */
  function _filmForwardStepCore(
    uFlat, zFlat, HFlat, ctFlat, nCells, dt, pw, useExpEuler,
    zNextOut, HNextOut, vMaxOut, rProlOut, rDeathOut, chiOut, rKillOut
  ) {
    var W = pw.W;
    var invW = 1.0 / W;
    var eps = pw.eps;
    var eps0 = eps[0], eps1 = eps[1], eps2 = eps[2], eps3 = eps[3];
    var g0 = pw.gamma[0];
    var g1 = pw.gamma[1];

    var qw0 = pw.q_w0, qb0 = pw.q_b0;
    var qw1 = pw.q_w1, qb1 = pw.q_b1;
    var kw0 = pw.k_w0, kb0 = pw.k_b0;
    var kw1 = pw.k_w1, kb1 = pw.k_b1;
    var vw0 = pw.v_w0, vb0 = pw.v_b0;
    var vw1 = pw.v_w1, vb1 = pw.v_b1;
    var Ws = pw.W_s;
    var sw0 = pw.state_w0, sb0 = pw.state_b0;
    var sw1 = pw.state_w1, sb1 = pw.state_b1;
    var az = pw.alpha_z, lam = pw.lam;
    var row0 = pw.ro_w0, rob0 = pw.ro_b0;
    var row1 = pw.ro_w1, rob1 = pw.ro_b1;

    var filmGamma = pw.filmGamma;
    var filmBeta = pw.filmBeta;
    var killTypeMask = pw.killTypeMask;
    var filmDim = pw.filmDim;
    var maxTypeIdx = pw.numCellTypes - 1;

    var V_max_cap = pw.V_max_cap;
    var r_prol_cap = pw.r_prol_cap;
    var r_death_cap = pw.r_death_cap;
    var chi_cap = pw.chi_cap;
    var r_kill_cap = pw.r_kill_cap;

    var dec0 = 0.0, dec1 = 0.0, dec2 = 0.0, dec3 = 0.0;
    var sc0 = 0.0, sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
    if (useExpEuler) {
      var lk, xl;
      lk = lam[0]; xl = lk * dt;
      dec0 = Math.exp(-xl);
      sc0 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[1]; xl = lk * dt;
      dec1 = Math.exp(-xl);
      sc1 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[2]; xl = lk * dt;
      dec2 = Math.exp(-xl);
      sc2 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[3]; xl = lk * dt;
      dec3 = Math.exp(-xl);
      sc3 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);
    }

    var l0 = W <= 64 ? _logits0 : new Float64Array(W);
    var l1 = W <= 64 ? _logits1 : new Float64Array(W);
    var strideH = W * 4;

    for (var i = 0; i < nCells; i++) {
      var lutIdx = Math.min(Math.max(ctFlat[i] | 0, 0), maxTypeIdx);
      var lutBase = lutIdx * filmDim;

      var off4 = i * 4;
      var offH = i * strideH;

      var u0 = uFlat[off4];
      var u1 = uFlat[off4 + 1];
      var u2 = uFlat[off4 + 2];
      var u3 = uFlat[off4 + 3];

      var z0 = zFlat[off4];
      var z1 = zFlat[off4 + 1];
      var z2 = zFlat[off4 + 2];
      var z3 = zFlat[off4 + 3];

      // 0. History shift (branchless loop split into [0..W-2] and W-1)
      var sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
      for (var tIdx = 0; tIdx < W - 1; tIdx++) {
        var src = offH + (tIdx + 1) * 4;
        var dst = offH + tIdx * 4;
        var h0 = HFlat[src];
        var h1 = HFlat[src + 1];
        var h2 = HFlat[src + 2];
        var h3 = HFlat[src + 3];
        HNextOut[dst] = h0;
        HNextOut[dst + 1] = h1;
        HNextOut[dst + 2] = h2;
        HNextOut[dst + 3] = h3;
        sum0 += h0;
        sum1 += h1;
        sum2 += h2;
        sum3 += h3;
      }
      var lastDst = offH + (W - 1) * 4;
      HNextOut[lastDst] = u0;
      HNextOut[lastDst + 1] = u1;
      HNextOut[lastDst + 2] = u2;
      HNextOut[lastDst + 3] = u3;
      sum0 += u0;
      sum1 += u1;
      sum2 += u2;
      sum3 += u3;

      // 1. Stage 1 Rectified Surprise Gate (branchless Math.max)
      var S0 = Math.max(u0 - sum0 * invW - eps0, 0.0);
      var S1 = Math.max(u1 - sum1 * invW - eps1, 0.0);
      var S2 = Math.max(u2 - sum2 * invW - eps2, 0.0);
      var S3 = Math.max(u3 - sum3 * invW - eps3, 0.0);

      // 2. Stage 2 2-Head P1-A Metric Band-Pass Temporal Attention
      var q0 = qb0 +
        qw0[0] * z0 + qw0[1] * z1 + qw0[2] * z2 + qw0[3] * z3 +
        qw0[4] * u0 + qw0[5] * u1 + qw0[6] * u2 + qw0[7] * u3;
      var q1 = qb1 +
        qw1[0] * z0 + qw1[1] * z1 + qw1[2] * z2 + qw1[3] * z3 +
        qw1[4] * u0 + qw1[5] * u1 + qw1[6] * u2 + qw1[7] * u3;

      var max0 = -Infinity;
      var max1 = -Infinity;
      for (var tIdx2 = 0; tIdx2 < W; tIdx2++) {
        var ptr = offH + tIdx2 * 4;
        var kh0 = HNextOut[ptr];
        var kh1 = HNextOut[ptr + 1];
        var kh2 = HNextOut[ptr + 2];
        var kh3 = HNextOut[ptr + 3];

        var k0 = kb0 + kw0[0] * kh0 + kw0[1] * kh1 + kw0[2] * kh2 + kw0[3] * kh3;
        var k1 = kb1 + kw1[0] * kh0 + kw1[1] * kh1 + kw1[2] * kh2 + kw1[3] * kh3;

        var d0 = q0 - k0;
        var d1 = q1 - k1;
        var v0 = -g0 * d0 * d0;
        var v1 = -g1 * d1 * d1;
        l0[tIdx2] = v0;
        l1[tIdx2] = v1;
        max0 = Math.max(max0, v0);
        max1 = Math.max(max1, v1);
      }

      var sumE0 = 0.0;
      var sumE1 = 0.0;
      for (var tIdx3 = 0; tIdx3 < W; tIdx3++) {
        var e0 = Math.exp(l0[tIdx3] - max0);
        var e1 = Math.exp(l1[tIdx3] - max1);
        l0[tIdx3] = e0;
        l1[tIdx3] = e1;
        sumE0 += e0;
        sumE1 += e1;
      }

      var invSE0 = 1.0 / sumE0;
      var invSE1 = 1.0 / sumE1;
      var c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
      for (var tIdx4 = 0; tIdx4 < W; tIdx4++) {
        var a0 = l0[tIdx4] * invSE0;
        var a1 = l1[tIdx4] * invSE1;
        var ptr4 = offH + tIdx4 * 4;
        var vh0 = HNextOut[ptr4];
        var vh1 = HNextOut[ptr4 + 1];
        var vh2 = HNextOut[ptr4 + 2];
        var vh3 = HNextOut[ptr4 + 3];

        var v00 = vb0[0] + vw0[0] * vh0 + vw0[1] * vh1 + vw0[2] * vh2 + vw0[3] * vh3;
        var v01 = vb0[1] + vw0[4] * vh0 + vw0[5] * vh1 + vw0[6] * vh2 + vw0[7] * vh3;
        var v10 = vb1[0] + vw1[0] * vh0 + vw1[1] * vh1 + vw1[2] * vh2 + vw1[3] * vh3;
        var v11 = vb1[1] + vw1[4] * vh0 + vw1[5] * vh1 + vw1[6] * vh2 + vw1[7] * vh3;

        c0 += a0 * v00;
        c1 += a0 * v01;
        c2 += a1 * v10;
        c3 += a1 * v11;
      }

      // 3. Stage 3 Bias-Free Surprise-Modulated Context Injection
      var g_0 = Math.tanh(Ws[0] * S0 + Ws[1] * S1 + Ws[2] * S2 + Ws[3] * S3);
      var g_1 = Math.tanh(Ws[4] * S0 + Ws[5] * S1 + Ws[6] * S2 + Ws[7] * S3);
      var g_2 = Math.tanh(Ws[8] * S0 + Ws[9] * S1 + Ws[10] * S2 + Ws[11] * S3);
      var g_3 = Math.tanh(Ws[12] * S0 + Ws[13] * S1 + Ws[14] * S2 + Ws[15] * S3);
      var as0 = g_0 * c0;
      var as1 = g_1 * c1;
      var as2 = g_2 * c2;
      var as3 = g_3 * c3;

      // 4. Stage 4 FiLM-Modulated Dissipative Latent ODE Update
      var phi0 = sb1[0], phi1 = sb1[1], phi2 = sb1[2], phi3 = sb1[3];
      for (var h = 0; h < 16; h++) {
        var wOff = h * 16;
        var pre = sb0[h] +
          sw0[wOff] * u0 + sw0[wOff + 1] * u1 + sw0[wOff + 2] * u2 + sw0[wOff + 3] * u3 +
          sw0[wOff + 4] * c0 + sw0[wOff + 5] * c1 + sw0[wOff + 6] * c2 + sw0[wOff + 7] * c3 +
          sw0[wOff + 8] * as0 + sw0[wOff + 9] * as1 + sw0[wOff + 10] * as2 + sw0[wOff + 11] * as3 +
          sw0[wOff + 12] * z0 + sw0[wOff + 13] * z1 + sw0[wOff + 14] * z2 + sw0[wOff + 15] * z3;
        var act = Math.tanh(filmGamma[lutBase + h] * pre + filmBeta[lutBase + h]);
        phi0 += sw1[h] * act;
        phi1 += sw1[16 + h] * act;
        phi2 += sw1[32 + h] * act;
        phi3 += sw1[48 + h] * act;
      }

      var p0 = Math.tanh(phi0);
      var p1 = Math.tanh(phi1);
      var p2 = Math.tanh(phi2);
      var p3 = Math.tanh(phi3);

      var zn0, zn1, zn2, zn3;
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

      // 5. Stage 5 FiLM-Modulated Physics-Locked Readout + Effector Cytotoxicity
      var lo0 = rob1[0], lo1 = rob1[1], lo2 = rob1[2], lo3 = rob1[3];
      for (var r = 0; r < 12; r++) {
        var rOff = r * 8;
        var rPre = rob0[r] +
          row0[rOff] * zn0 + row0[rOff + 1] * zn1 + row0[rOff + 2] * zn2 + row0[rOff + 3] * zn3 +
          row0[rOff + 4] * u0 + row0[rOff + 5] * u1 + row0[rOff + 6] * u2 + row0[rOff + 7] * u3;
        var rAct = Math.tanh(filmGamma[lutBase + 16 + r] * rPre + filmBeta[lutBase + 16 + r]);
        lo0 += row1[r] * rAct;
        lo1 += row1[12 + r] * rAct;
        lo2 += row1[24 + r] * rAct;
        lo3 += row1[36 + r] * rAct;
      }

      vMaxOut[i] = V_max_cap * sigmoid(lo0);
      rProlOut[i] = r_prol_cap * sigmoid(lo1);
      rDeathOut[i] = r_death_cap * sigmoid(lo2);
      chiOut[i] = chi_cap * Math.tanh(lo3);
      rKillOut[i] = (r_kill_cap * killTypeMask[lutIdx]) * sigmoid(lo1 - lo2);
    }
  }

  function filmForwardStep(u, z, H, cellType, dt, preparedFiLMWeights, integratorMode, outBuffers) {
    var pw = prepareFiLMWeights(preparedFiLMWeights);
    var mode = integratorMode === undefined ? 'exp_euler' : String(integratorMode);
    if (mode !== 'euler' && mode !== 'exp_euler') {
      throw new Error("Unsupported integratorMode: " + mode + "; expected 'euler' or 'exp_euler'.");
    }
    var useExpEuler = mode === 'exp_euler';
    var W = pw.W;

    var nCells;
    if (outBuffers && typeof outBuffers.nCells === 'number') {
      nCells = outBuffers.nCells | 0;
    } else if (Array.isArray(u) && u.length > 0 && Array.isArray(u[0])) {
      nCells = u.length;
    } else {
      nCells = (u.length / 4) | 0;
    }

    var uFlat = _normalizeBatchInput2D(u, nCells, 4);
    var zFlat = _normalizeBatchInput2D(z, nCells, 4);
    var HFlat = _normalizeBatchInput3D(H, nCells, W, 4);
    var ctFlat = _normalizeIntIndexArray(cellType);

    var z_next = (outBuffers && outBuffers.z_next) ? outBuffers.z_next : new Float64Array(nCells * 4);
    var H_next = (outBuffers && outBuffers.H_next) ? outBuffers.H_next : new Float64Array(nCells * W * 4);
    var V_max = (outBuffers && outBuffers.V_max) ? outBuffers.V_max : new Float64Array(nCells);
    var r_prol = (outBuffers && outBuffers.r_prol) ? outBuffers.r_prol : new Float64Array(nCells);
    var r_death = (outBuffers && outBuffers.r_death) ? outBuffers.r_death : new Float64Array(nCells);
    var chi = (outBuffers && outBuffers.chi) ? outBuffers.chi : new Float64Array(nCells);
    var r_kill = (outBuffers && outBuffers.r_kill) ? outBuffers.r_kill : new Float64Array(nCells);

    if (nCells > 0) {
      _filmForwardStepCore(
        uFlat, zFlat, HFlat, ctFlat, nCells, Number(dt), pw, useExpEuler,
        z_next, H_next, V_max, r_prol, r_death, chi, r_kill
      );
    }

    return {
      z_next: z_next,
      H_next: H_next,
      V_max: V_max,
      r_prol: r_prol,
      r_death: r_death,
      chi: chi,
      r_kill: r_kill
    };
  }

  // ============================================================================
  // Shared 2D Spatial Cell-List, CIC & Patankar-IMEX PDE Kernels
  // ============================================================================

  function buildCellList2D(x, n, L, invHBin, nBinsX, cellBin, binCounts, binOffsets, binCursor, sortedIdx) {
    var nBins = nBinsX * nBinsX;
    for (var b = 0; b < nBins; b++) {
      binCounts[b] = 0;
      binCursor[b] = 0;
    }

    for (var i = 0; i < n; i++) {
      var o = i * 2;
      var bx = Math.floor((x[o] + L) * invHBin) | 0;
      var by = Math.floor((x[o + 1] + L) * invHBin) | 0;
      if (bx < 0) bx = 0;
      else if (bx >= nBinsX) bx = nBinsX - 1;
      if (by < 0) by = 0;
      else if (by >= nBinsX) by = nBinsX - 1;
      var bin = bx * nBinsX + by;
      cellBin[i] = bin;
      binCounts[bin] += 1;
    }

    var acc = 0;
    binOffsets[0] = 0;
    for (var b2 = 0; b2 < nBins; b2++) {
      acc += binCounts[b2];
      binOffsets[b2 + 1] = acc;
    }

    for (var i2 = 0; i2 < n; i2++) {
      var bin2 = cellBin[i2];
      var pos = binOffsets[bin2] + binCursor[bin2];
      binCursor[bin2] += 1;
      sortedIdx[pos] = i2;
    }
  }

  function computeForcesAndRhoLoc2D(
    x, m, n, nBinsX, cellBin, binOffsets, sortedIdx,
    rEq, rCut, kRep, kAdh, FMech, rhoLoc
  ) {
    var invREq = 1.0 / rEq;
    var invRCut = 1.0 / rCut;
    var halfBand = 0.5 * (rCut - rEq);
    var adhScale = kAdh / (halfBand * halfBand);
    var inv6 = 1.0 / 6.0;

    for (var i = 0; i < n; i++) {
      var o = i * 2;
      var xi = x[o];
      var yi = x[o + 1];
      var mi = m[i];
      var b = cellBin[i];
      var bx = (b / nBinsX) | 0;
      var by = b - bx * nBinsX;

      var fx = 0.0;
      var fy = 0.0;
      var rhoAcc = 0.0;

      var bxLo = bx > 0 ? bx - 1 : 0;
      var bxHi = bx + 1 < nBinsX ? bx + 1 : nBinsX - 1;
      var byLo = by > 0 ? by - 1 : 0;
      var byHi = by + 1 < nBinsX ? by + 1 : nBinsX - 1;

      for (var nbx = bxLo; nbx <= bxHi; nbx++) {
        var rowOff = nbx * nBinsX;
        for (var nby = byLo; nby <= byHi; nby++) {
          var nb = rowOff + nby;
          var start = binOffsets[nb];
          var end = binOffsets[nb + 1];
          for (var p = start; p < end; p++) {
            var j = sortedIdx[p];
            if (j === i) continue;
            var oj = j * 2;
            var dx = xi - x[oj];
            var dy = yi - x[oj + 1];
            var r = Math.sqrt(dx * dx + dy * dy + 1e-16) + 1e-8;
            if (r < rCut) {
              var mj = m[j];
              var fMag = r < rEq
                ? kRep * (1.0 - r * invREq)
                : -adhScale * (r - rEq) * (rCut - r);
              var scale = (mi * mj * fMag) / r;
              fx += scale * dx;
              fy += scale * dy;
              var tRho = 1.0 - r * invRCut;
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

  function computeGridGrad2D(field, G, dxGrid, gradX, gradY) {
    var invDx = 1.0 / dxGrid;
    var inv2Dx = 0.5 * invDx;
    for (var i = 0; i < G; i++) {
      var row = i * G;
      var rowM = (i - 1) * G;
      var rowP = (i + 1) * G;
      for (var j = 0; j < G; j++) {
        var idx = row + j;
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

  function cicGatherStage1_2D(x, n, G, L, cGrid, pGrid, gradX, gradY, rhoLoc, uOut, gradCOut) {
    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var gMax = G - 1;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gx = (x[o2] + L) * invDx;
      var gy = (x[o2 + 1] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;

      var i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0;
      else if (i0 > iMax) i0 = iMax;

      var j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0;
      else if (j0 > iMax) j0 = iMax;

      var fx = gx - i0;
      var fy = gy - j0;
      if (fx < 0.0) fx = 0.0;
      else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0;
      else if (fy > 1.0) fy = 1.0;

      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var a00 = omx * omy;
      var a10 = fx * omy;
      var a01 = omx * fy;
      var a11 = fx * fy;

      var row0 = i0 * G;
      var row1 = (i0 + 1) * G;
      var idx00 = row0 + j0;
      var idx01 = idx00 + 1;
      var idx10 = row1 + j0;
      var idx11 = idx10 + 1;

      var cVal = a00 * cGrid[idx00] + a10 * cGrid[idx10] + a01 * cGrid[idx01] + a11 * cGrid[idx11];
      var pVal = a00 * pGrid[idx00] + a10 * pGrid[idx10] + a01 * pGrid[idx01] + a11 * pGrid[idx11];
      var gcX = a00 * gradX[idx00] + a10 * gradX[idx10] + a01 * gradX[idx01] + a11 * gradX[idx11];
      var gcY = a00 * gradY[idx00] + a10 * gradY[idx10] + a01 * gradY[idx01] + a11 * gradY[idx11];

      gradCOut[o2] = gcX;
      gradCOut[o2 + 1] = gcY;

      var o4 = i * 4;
      uOut[o4] = cVal;
      uOut[o4 + 1] = pVal;
      uOut[o4 + 2] = rhoLoc[i];
      uOut[o4 + 3] = Math.sqrt(gcX * gcX + gcY * gcY + 1e-16);
    }
  }

  function cicSplatFields2D(
    x, w, m, u, vMax, n, G, L, K_m, K_mp, V_pmax,
    rhoM, kappaC, kappaP, sCNeg
  ) {
    var GG = G * G;
    rhoM.fill(0.0, 0, GG);
    kappaC.fill(0.0, 0, GG);
    kappaP.fill(0.0, 0, GG);
    sCNeg.fill(0.0, 0, GG);

    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var invDx2 = invDx * invDx;
    var gMax = G - 1;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gx = (x[o2] + L) * invDx;
      var gy = (x[o2 + 1] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;

      var i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0;
      else if (i0 > iMax) i0 = iMax;

      var j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0;
      else if (j0 > iMax) j0 = iMax;

      var fx = gx - i0;
      var fy = gy - j0;
      if (fx < 0.0) fx = 0.0;
      else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0;
      else if (fy > 1.0) fy = 1.0;

      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var a00 = omx * omy * invDx2;
      var a10 = fx * omy * invDx2;
      var a01 = omx * fy * invDx2;
      var a11 = fx * fy * invDx2;

      var row0 = i0 * G;
      var row1 = (i0 + 1) * G;
      var idx00 = row0 + j0;
      var idx01 = idx00 + 1;
      var idx10 = row1 + j0;
      var idx11 = idx10 + 1;

      var mi = m[i];
      var wi = w[i];
      var o4 = i * 4;
      var ci = u[o4];
      if (ci < 0.0) ci = 0.0;
      var pi = u[o4 + 1];
      if (pi < 0.0) pi = 0.0;

      var vmaxI = vMax[i];
      var vPos = vmaxI > 0.0 ? vmaxI : 0.0;
      var vNeg = vmaxI < 0.0 ? -vmaxI : 0.0;
      var mmCDenom = K_m + ci;
      var kcI = wi * (vPos / mmCDenom);
      var scNegI = wi * (vNeg * ci / mmCDenom);
      var kpI = wi * (V_pmax / (K_mp + pi));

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

    for (var idx = 0; idx < GG; idx++) {
      if (sCNeg[idx] > 20.0) sCNeg[idx] = 20.0;
    }
  }

  function solvePdePatankarRBGS2D(
    cGrid, pGrid, rhoM, gammaBath, kappaC, kappaP, sCNeg, rhsC, rhsP,
    cExt, pExt, gamma0, rhoSeal, alphaC, alphaP, dtSub, lambdaP, M_pde, K_rb, G
  ) {
    var GG = G * G;
    var invSeal = 1.0 / rhoSeal;
    for (var idx = 0; idx < GG; idx++) {
      gammaBath[idx] = gamma0 * Math.exp(-rhoM[idx] * invSeal);
    }

    var pAllZero = pExt === 0.0;
    if (pAllZero) {
      for (var idx2 = 0; idx2 < GG; idx2++) {
        if (pGrid[idx2] !== 0.0) {
          pAllZero = false;
          break;
        }
      }
    }

    var fourAc = 4.0 * alphaC;
    var fourAp = 4.0 * alphaP;

    for (var sub = 0; sub < M_pde; sub++) {
      var lastRow = (G - 1) * G;
      for (var j = 0; j < G; j++) {
        cGrid[j] = cExt;
        cGrid[lastRow + j] = cExt;
        if (!pAllZero) {
          pGrid[j] = pExt;
          pGrid[lastRow + j] = pExt;
        }
      }
      for (var i = 0; i < G; i++) {
        var r = i * G;
        cGrid[r] = cExt;
        cGrid[r + G - 1] = cExt;
        if (!pAllZero) {
          pGrid[r] = pExt;
          pGrid[r + G - 1] = pExt;
        }
      }

      for (var ii = 1; ii < G - 1; ii++) {
        var rr = ii * G;
        for (var jj = 1; jj < G - 1; jj++) {
          var id = rr + jj;
          var gb = gammaBath[id];
          var sn = sCNeg[id];
          rhsC[id] = cGrid[id] + dtSub * (gb * cExt + (sn > 0.0 ? sn : 0.0));
          if (!pAllZero) {
            rhsP[id] = pGrid[id] + dtSub * (gb * pExt);
          }
        }
      }

      for (var sweep = 0; sweep < K_rb; sweep++) {
        for (var ir = 1; ir < G - 1; ir++) {
          var rOffR = ir * G;
          var jStartR = 1 + ((0 - (ir + 1)) & 1);
          for (var jr = jStartR; jr < G - 1; jr += 2) {
            var idxR = rOffR + jr;
            var gbR = gammaBath[idxR];
            var nbrCR = cGrid[idxR - G] + cGrid[idxR + G] + cGrid[idxR - 1] + cGrid[idxR + 1];
            cGrid[idxR] = (rhsC[idxR] + alphaC * nbrCR) / (1.0 + dtSub * (gbR + kappaC[idxR]) + fourAc);
            if (!pAllZero) {
              var nbrPR = pGrid[idxR - G] + pGrid[idxR + G] + pGrid[idxR - 1] + pGrid[idxR + 1];
              pGrid[idxR] = (rhsP[idxR] + alphaP * nbrPR) / (1.0 + dtSub * (gbR + kappaP[idxR] + lambdaP) + fourAp);
            }
          }
        }
        for (var ib = 1; ib < G - 1; ib++) {
          var rOffB = ib * G;
          var jStartB = 1 + ((1 - (ib + 1)) & 1);
          for (var jb = jStartB; jb < G - 1; jb += 2) {
            var idxB = rOffB + jb;
            var gbB = gammaBath[idxB];
            var nbrCB = cGrid[idxB - G] + cGrid[idxB + G] + cGrid[idxB - 1] + cGrid[idxB + 1];
            cGrid[idxB] = (rhsC[idxB] + alphaC * nbrCB) / (1.0 + dtSub * (gbB + kappaC[idxB]) + fourAc);
            if (!pAllZero) {
              var nbrPB = pGrid[idxB - G] + pGrid[idxB + G] + pGrid[idxB - 1] + pGrid[idxB + 1];
              pGrid[idxB] = (rhsP[idxB] + alphaP * nbrPB) / (1.0 + dtSub * (gbB + kappaP[idxB] + lambdaP) + fourAp);
            }
          }
        }
      }
    }
  }

  function stepPositionsOnly2D(x, w, FMech, gradC, chi, n, dtMech, muMech, epsG, bound, xOut) {
    var epsG2 = epsG * epsG;
    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gcx = gradC[o2];
      var gcy = gradC[o2 + 1];
      var invGn = 1.0 / Math.sqrt(gcx * gcx + gcy * gcy + epsG2);
      var chemo = w[i] * chi[i];

      var nx = x[o2] + dtMech * (muMech * FMech[o2] + chemo * gcx * invGn);
      var ny = x[o2 + 1] + dtMech * (muMech * FMech[o2 + 1] + chemo * gcy * invGn);
      if (nx < -bound) nx = -bound;
      else if (nx > bound) nx = bound;
      if (ny < -bound) ny = -bound;
      else if (ny > bound) ny = bound;
      xOut[o2] = nx;
      xOut[o2 + 1] = ny;
    }
  }

  function stepBiomassAndDebrisOnly(w, d, rProl, rDeath, n, dt, etaDeb, lambdaClr, wOut, dOut) {
    for (var i = 0; i < n; i++) {
      var wi = w[i];
      var di = d[i];
      var rp = rProl[i];
      var rd = rDeath[i];

      var wn = wi + dt * (rp - rd) * wi;
      if (wn < 0.0) wn = 0.0;
      else if (wn > 1.0) wn = 1.0;
      wOut[i] = wn;

      var dn = di + dt * (etaDeb * rd * wi - lambdaClr * di);
      if (dn < 0.0) dn = 0.0;
      else if (dn > 1.0) dn = 1.0;
      dOut[i] = dn;
    }
  }

  function distPointToSegment2D(px, py, ax, ay, bx, by) {
    var abx = bx - ax;
    var aby = by - ay;
    var lenSq = abx * abx + aby * aby;
    if (lenSq <= 1e-24) {
      var dx0 = px - ax;
      var dy0 = py - ay;
      return Math.sqrt(dx0 * dx0 + dy0 * dy0);
    }
    var t = ((px - ax) * abx + (py - ay) * aby) / lenSq;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    var cx = ax + t * abx;
    var cy = ay + t * aby;
    var dx = px - cx;
    var dy = py - cy;
    return Math.sqrt(dx * dx + dy * dy);
  }

  function _sortParentsDescByWeight(parentIdxArr, nParents, weightsArr) {
    for (var a = 1; a < nParents; a++) {
      var keyIdx = parentIdxArr[a];
      var keyW = weightsArr[keyIdx];
      var b = a - 1;
      while (b >= 0) {
        var bIdx = parentIdxArr[b];
        var bW = weightsArr[bIdx];
        if (bW < keyW || (bW === keyW && bIdx > keyIdx)) {
          parentIdxArr[b + 1] = bIdx;
          b--;
        } else {
          break;
        }
      }
      parentIdxArr[b + 1] = keyIdx;
    }
  }

  // ============================================================================
  // Mode 1: Spheroid2DSimulator (alias TANTissueSimulator)
  // ============================================================================

  function Spheroid2DSimulator(weightsBundleOrM3, options) {
    var opts = options || {};
    this.weights = prepareM3Weights(weightsBundleOrM3);
    this.cfg = Object.assign({}, SIM_CONFIG, opts.cfg || {});
    if (opts.mMech !== undefined) this.cfg.M_mech = opts.mMech | 0;

    this.G = opts.G !== undefined ? (opts.G | 0) : (this.cfg.G | 0);
    this.L = opts.L !== undefined ? Number(opts.L) : Number(this.cfg.L);
    this.defaultIntegrator = opts.integrator !== undefined ? String(opts.integrator) : 'exp_euler';
    this.maxCells = opts.maxCells !== undefined ? (opts.maxCells | 0) : 2500;
    if (this.maxCells < 1) throw new Error('maxCells must be >= 1');
    if (this.G < 3) throw new Error('Grid size G must be >= 3');
    if (this.defaultIntegrator !== 'euler' && this.defaultIntegrator !== 'exp_euler') {
      throw new Error('Unsupported default integrator: ' + this.defaultIntegrator);
    }

    var maxCells = this.maxCells;
    var W = this.weights.W;
    var G = this.G;
    var GG = G * G;

    this.x = new Float64Array(maxCells * 2);
    this.z = new Float64Array(maxCells * 4);
    this.H = new Float64Array(maxCells * W * 4);
    this.w = new Float64Array(maxCells);
    this.d = new Float64Array(maxCells);

    this.cGrid = new Float64Array(GG);
    this.pGrid = new Float64Array(GG);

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

    this._hBin = Number(this.cfg.r_cut);
    this._invHBin = 1.0 / this._hBin;
    this._nBinsX = Math.max(1, Math.ceil((2.0 * this.L) / this._hBin));
    var nBins = this._nBinsX * this._nBinsX;
    this._cellBin = new Int32Array(maxCells);
    this._sortedIdx = new Int32Array(maxCells);
    this._binCounts = new Int32Array(nBins);
    this._binOffsets = new Int32Array(nBins + 1);
    this._binCursor = new Int32Array(nBins);

    this._gradX = new Float64Array(GG);
    this._gradY = new Float64Array(GG);
    this._rhoM = new Float64Array(GG);
    this._gammaBath = new Float64Array(GG);
    this._kappaC = new Float64Array(GG);
    this._kappaP = new Float64Array(GG);
    this._sCNeg = new Float64Array(GG);
    this._rhsC = new Float64Array(GG);
    this._rhsP = new Float64Array(GG);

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

  Spheroid2DSimulator.prototype.initSpheroid = function (nCells, radius, seed, cExt, pExt) {
    var n = nCells === undefined ? 220 : (nCells | 0);
    var rad = radius === undefined ? 0.28 : Number(radius);
    var sd = seed === undefined ? 0 : (seed | 0);
    var c0 = cExt === undefined ? 1.0 : Number(cExt);
    var p0 = pExt === undefined ? 0.0 : Number(pExt);

    if (n < 0 || n > this.maxCells) {
      throw new Error('nCells (' + n + ') out of range [0, ' + this.maxCells + ']');
    }

    var cfg = this.cfg;
    var L = this.L;
    var G = this.G;
    var W = this.weights.W;
    var bound = L - cfg.r_eq;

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
      var rand = createMulberry32(sd);
      var theta0 = rand() * 2.0 * Math.PI;
      var sigma = 0.015 * cfg.r_eq;

      if (n === 1) {
        this.x[0] = 0.0;
        this.x[1] = 0.0;
      } else {
        for (var k = 0; k < n; k++) {
          var rk = rad * Math.sqrt((k + 0.5) / n);
          var tk = theta0 + 2.0 * Math.PI * k * GOLDEN_ANGLE_INV;
          var xk = rk * Math.cos(tk);
          var yk = rk * Math.sin(tk);
          if (rad > 0.0) {
            var u1 = rand();
            if (u1 < 1e-12) u1 = 1e-12;
            var u2 = rand();
            var mag = sigma * Math.sqrt(-2.0 * Math.log(u1));
            var ang = 2.0 * Math.PI * u2;
            xk += mag * Math.cos(ang);
            yk += mag * Math.sin(ang);
          }
          this.x[k * 2] = clamp(xk, -bound, bound);
          this.x[k * 2 + 1] = clamp(yk, -bound, bound);
        }
      }

      for (var mIdx = 0; mIdx < n; mIdx++) {
        this.w[mIdx] = 0.65;
        this.d[mIdx] = 0.0;
        this._m[mIdx] = 0.65;
      }

      buildCellList2D(
        this.x, n, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeForcesAndRhoLoc2D(
        this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
      );
      var dxGrid = (2.0 * L) / (G - 1);
      computeGridGrad2D(this.cGrid, G, dxGrid, this._gradX, this._gradY);
      cicGatherStage1_2D(
        this.x, n, G, L, this.cGrid, this.pGrid,
        this._gradX, this._gradY, this._rho_loc, this._u, this._grad_c
      );

      var strideH = W * 4;
      for (var i = 0; i < n; i++) {
        var uOff = i * 4;
        var u0 = this._u[uOff];
        var u1 = this._u[uOff + 1];
        var u2 = this._u[uOff + 2];
        var u3 = this._u[uOff + 3];
        var hBase = i * strideH;
        for (var tau = 0; tau < W; tau++) {
          var hOff = hBase + tau * 4;
          this.H[hOff] = u0;
          this.H[hOff + 1] = u1;
          this.H[hOff + 2] = u2;
          this.H[hOff + 3] = u3;
        }
      }

      this._outBuffers.nCells = n;
      m3ForwardStep(this._u, this.z, this.H, 0.0, this.weights, this.defaultIntegrator, this._outBuffers);
    }

    return this;
  };

  Spheroid2DSimulator.prototype.step = function (cExt, pExt, options) {
    var cExtVal = cExt === undefined ? 1.0 : Number(cExt);
    var pExtVal = pExt === undefined ? 0.0 : Number(pExt);
    var opts = options || {};
    var mMech = opts.mMech !== undefined ? (opts.mMech | 0) : (this.cfg.M_mech | 0);
    var integrator = opts.integrator !== undefined ? String(opts.integrator) : this.defaultIntegrator;
    var dtVal = opts.dt !== undefined ? Number(opts.dt) : Number(this.cfg.dt);

    if (mMech < 1) throw new Error('mMech must be >= 1');
    if (integrator !== 'euler' && integrator !== 'exp_euler') {
      throw new Error("Unsupported integrator: " + integrator + "; expected 'euler' or 'exp_euler'.");
    }

    var cfg = this.cfg;
    var G = this.G;
    var L = this.L;
    var GG = G * G;
    var n = this.nActive;
    var dxGrid = (2.0 * L) / (G - 1);
    var dtSub = dtVal / cfg.M_pde;
    var alphaC = cfg.D_c * dtSub / (dxGrid * dxGrid);
    var alphaP = cfg.D_p * dtSub / (dxGrid * dxGrid);

    var preCMax = -Infinity;
    var prePMax = -Infinity;
    for (var idx = 0; idx < GG; idx++) {
      var cv = this.cGrid[idx];
      var pv = this.pGrid[idx];
      if (cv > preCMax) preCMax = cv;
      if (pv > prePMax) prePMax = pv;
    }
    this.prevCMax = preCMax;
    this.prevPMax = prePMax;
    this.lastCExt = cExtVal;
    this.lastPExt = pExtVal;

    if (n > 0) {
      for (var i = 0; i < n; i++) {
        this._m[i] = clamp(this.w[i] + this.d[i], 0.0, 1.0);
      }
      buildCellList2D(
        this.x, n, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeForcesAndRhoLoc2D(
        this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
      );
      computeGridGrad2D(this.cGrid, G, dxGrid, this._gradX, this._gradY);
      cicGatherStage1_2D(
        this.x, n, G, L, this.cGrid, this.pGrid,
        this._gradX, this._gradY, this._rho_loc, this._u, this._grad_c
      );

      this._outBuffers.nCells = n;
      m3ForwardStep(this._u, this.z, this.H, dtVal, this.weights, integrator, this._outBuffers);

      cicSplatFields2D(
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

    solvePdePatankarRBGS2D(
      this.cGrid, this.pGrid, this._rhoM, this._gammaBath,
      this._kappaC, this._kappaP, this._sCNeg, this._rhsC, this._rhsP,
      cExtVal, pExtVal, cfg.gamma_0, cfg.rho_seal,
      alphaC, alphaP, dtSub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G
    );

    var nNew = n;
    var kDiv = 0;

    if (n > 0) {
      var bound = L - cfg.r_eq;
      var dtMech = dtVal / mMech;

      stepPositionsOnly2D(
        this.x, this.w, this._F_mech, this._grad_c, this.chi,
        n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
      );
      for (var subM = 1; subM < mMech; subM++) {
        this._x_sub.set(this._x_post.subarray(0, n * 2));
        buildCellList2D(
          this._x_sub, n, L, this._invHBin, this._nBinsX,
          this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
        );
        computeForcesAndRhoLoc2D(
          this._x_sub, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
          cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
        );
        stepPositionsOnly2D(
          this._x_sub, this.w, this._F_mech, this._grad_c, this.chi,
          n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
        );
      }

      stepBiomassAndDebrisOnly(
        this.w, this.d, this.r_prol, this.r_death,
        n, dtVal, cfg.eta_deb, cfg.lambda_clr, this._w_pre, this._d_next
      );

      var W = this.weights.W;
      this.x.set(this._x_post.subarray(0, n * 2));
      this.z.set(this._z_next.subarray(0, n * 4));
      this.H.set(this._H_next.subarray(0, n * W * 4));
      this.w.set(this._w_pre.subarray(0, n));
      this.d.set(this._d_next.subarray(0, n));

      var nParents = 0;
      var wDiv = cfg.w_div;
      for (var ip = 0; ip < n; ip++) {
        if (this.w[ip] >= wDiv) {
          this._parentIdx[nParents++] = ip;
        }
      }

      if (nParents > 0) {
        _sortParentsDescByWeight(this._parentIdx, nParents, this.w);
        var nVacant = this.maxCells - n;
        kDiv = nParents < nVacant ? nParents : nVacant;
        if (nParents > nVacant) {
          this.slotOverflowCount += (nParents - nVacant);
        }

        var strideH = W * 4;
        for (var mIdx = 0; mIdx < kDiv; mIdx++) {
          var pIdx = this._parentIdx[mIdx];
          var dIdx = n + mIdx;

          var p2 = pIdx * 2;
          var d2 = dIdx * 2;
          var gcx = this._grad_c[p2];
          var gcy = this._grad_c[p2 + 1];
          var gNorm = Math.sqrt(gcx * gcx + gcy * gcy + 1e-16);
          var ux, uy;
          if (gNorm > 1e-6) {
            ux = gcx / gNorm;
            uy = gcy / gNorm;
          } else {
            var ang = 2.0 * Math.PI * pIdx * GOLDEN_ANGLE_INV;
            ux = Math.cos(ang);
            uy = Math.sin(ang);
          }

          this.x[d2] = clamp(this.x[p2] + 0.015 * ux, -bound, bound);
          this.x[d2 + 1] = clamp(this.x[p2 + 1] + 0.015 * uy, -bound, bound);

          var halfW = 0.5 * this.w[pIdx];
          this.w[pIdx] = halfW;
          this.w[dIdx] = halfW;
          this.d[dIdx] = 0.0;

          var p4 = pIdx * 4;
          var d4 = dIdx * 4;
          this.z[d4] = this.z[p4];
          this.z[d4 + 1] = this.z[p4 + 1];
          this.z[d4 + 2] = this.z[p4 + 2];
          this.z[d4 + 3] = this.z[p4 + 3];

          var pH = pIdx * strideH;
          var dH = dIdx * strideH;
          for (var kh = 0; kh < strideH; kh++) {
            this.H[dH + kh] = this.H[pH + kh];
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

    var zMaxAbs = 0.0;
    var zLen = nNew * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var av = Math.abs(this.z[iz]);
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
  };

  Spheroid2DSimulator.prototype._compactActive = function (keepMask, oldN) {
    var W = this.weights.W;
    var strideH = W * 4;
    var writeIdx = 0;
    for (var readIdx = 0; readIdx < oldN; readIdx++) {
      if (keepMask[readIdx]) {
        if (writeIdx !== readIdx) {
          var w2 = writeIdx * 2, r2 = readIdx * 2;
          this.x[w2] = this.x[r2];
          this.x[w2 + 1] = this.x[r2 + 1];

          var w4 = writeIdx * 4, r4 = readIdx * 4;
          this.z[w4] = this.z[r4];
          this.z[w4 + 1] = this.z[r4 + 1];
          this.z[w4 + 2] = this.z[r4 + 2];
          this.z[w4 + 3] = this.z[r4 + 3];

          var wH = writeIdx * strideH, rH = readIdx * strideH;
          for (var k = 0; k < strideH; k++) {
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

    var nNew = writeIdx;
    var removed = oldN - nNew;
    if (removed === 0) return 0;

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
  };

  Spheroid2DSimulator.prototype.exciseWedge = function (thetaMin, thetaMax) {
    var n = this.nActive;
    if (n === 0) return 0;

    var mTot = 0.0, mx = 0.0, my = 0.0, ux = 0.0, uy = 0.0;
    for (var i = 0; i < n; i++) {
      var mi = clamp(this.w[i] + this.d[i], 0.0, 1.0);
      var xi = this.x[i * 2];
      var yi = this.x[i * 2 + 1];
      mTot += mi;
      mx += mi * xi;
      my += mi * yi;
      ux += xi;
      uy += yi;
    }

    var comX = mTot > 1e-12 ? mx / mTot : ux / n;
    var comY = mTot > 1e-12 ? my / mTot : uy / n;
    var wrapAround = thetaMin > thetaMax;

    var anyRemoved = false;
    for (var i2 = 0; i2 < n; i2++) {
      var dx = this.x[i2 * 2] - comX;
      var dy = this.x[i2 * 2 + 1] - comY;
      var theta = Math.atan2(dy, dx);
      var inWedge = wrapAround
        ? (theta >= thetaMin || theta <= thetaMax)
        : (theta >= thetaMin && theta <= thetaMax);
      this._keepMask[i2] = inWedge ? 0 : 1;
      if (inWedge) anyRemoved = true;
    }

    if (!anyRemoved) return 0;
    return this._compactActive(this._keepMask, n);
  };

  Spheroid2DSimulator.prototype.exciseBrush = function (points, brushRadius) {
    var n = this.nActive;
    if (n === 0 || !points || points.length === 0) return 0;
    var rad = Number(brushRadius);
    if (!(rad >= 0.0)) return 0;

    var nPts = points.length;
    var anyRemoved = false;

    if (nPts === 1) {
      var p0 = points[0];
      var px0 = Array.isArray(p0) ? Number(p0[0]) : Number(p0.x);
      var py0 = Array.isArray(p0) ? Number(p0[1]) : Number(p0.y);
      var radSq = rad * rad;
      for (var i = 0; i < n; i++) {
        var dx = this.x[i * 2] - px0;
        var dy = this.x[i * 2 + 1] - py0;
        var hit = (dx * dx + dy * dy) <= radSq;
        this._keepMask[i] = hit ? 0 : 1;
        if (hit) anyRemoved = true;
      }
    } else {
      for (var i2 = 0; i2 < n; i2++) {
        var cx = this.x[i2 * 2];
        var cy = this.x[i2 * 2 + 1];
        var minD = Infinity;
        for (var k = 0; k < nPts - 1; k++) {
          var pk = points[k];
          var pk1 = points[k + 1];
          var ax = Array.isArray(pk) ? Number(pk[0]) : Number(pk.x);
          var ay = Array.isArray(pk) ? Number(pk[1]) : Number(pk.y);
          var bx = Array.isArray(pk1) ? Number(pk1[0]) : Number(pk1.x);
          var by = Array.isArray(pk1) ? Number(pk1[1]) : Number(pk1.y);
          var dSeg = distPointToSegment2D(cx, cy, ax, ay, bx, by);
          if (dSeg < minD) minD = dSeg;
          if (minD <= rad) break;
        }
        var hitSeg = minD <= rad;
        this._keepMask[i2] = hitSeg ? 0 : 1;
        if (hitSeg) anyRemoved = true;
      }
    }

    if (!anyRemoved) return 0;
    return this._compactActive(this._keepMask, n);
  };

  Spheroid2DSimulator.prototype.computeObservables = function () {
    var n = this.nActive;
    if (n === 0) {
      return {
        nActive: 0, nProl: 0, nQuiesc: 0, nNecr: 0,
        M_alive: 0.0, M_necr: 0.0, M_tot: 0.0,
        R_eff: 0.0, R_inhib: 0.0, R_necr: 0.0,
        phi: 0.0, eta: 0.0, comX: 0.0, comY: 0.0
      };
    }

    var betaObs = this.cfg.beta_obs;
    var rEq = this.cfg.r_eq;

    var nProl = 0, nQuiesc = 0, nNecr = 0;
    var mAlive = 0.0, mNecr = 0.0, mTot = 0.0, mQuiescPlusNecr = 0.0;
    var mx = 0.0, my = 0.0;

    for (var i = 0; i < n; i++) {
      var wi = this.w[i];
      var di = this.d[i];
      var mi = clamp(wi + di, 0.0, 1.0);
      var rp = this.r_prol[i];
      var rd = this.r_death[i];

      var aliveHard = wi > 0.15;
      if (!aliveHard) {
        nNecr++;
      } else if (rp - rd > 0.08) {
        nProl++;
      } else {
        nQuiesc++;
      }

      var a = aliveHard ? 1.0 : 0.0;
      var p = a * sigmoid(betaObs * (rp - rd - 0.08));
      var q = a - p;

      var mProlI = p * mi;
      var mQuiescI = q * mi;
      var mNecrI = (1.0 - a) * mi;

      mAlive += mProlI + mQuiescI;
      mNecr += mNecrI;
      mQuiescPlusNecr += mQuiescI + mNecrI;
      mTot += mi;
      mx += mi * this.x[i * 2];
      my += mi * this.x[i * 2 + 1];
    }

    if (mTot < 1e-6) {
      return {
        nActive: 0, nProl: 0, nQuiesc: 0, nNecr: 0,
        M_alive: 0.0, M_necr: 0.0, M_tot: 0.0,
        R_eff: 0.0, R_inhib: 0.0, R_necr: 0.0,
        phi: 0.0, eta: 0.0, comX: 0.0, comY: 0.0
      };
    }

    var denomTot = mTot + 1e-8;
    var comX = mx / denomTot;
    var comY = my / denomTot;

    var mR2 = 0.0;
    for (var i2 = 0; i2 < n; i2++) {
      var mi2 = clamp(this.w[i2] + this.d[i2], 0.0, 1.0);
      var dx = this.x[i2 * 2] - comX;
      var dy = this.x[i2 * 2 + 1] - comY;
      var r2 = dx * dx + dy * dy + 1e-10;
      mR2 += mi2 * r2;
    }

    var halfReq = 0.5 * rEq;
    var R_eff = Math.sqrt((2.0 * mR2) / denomTot + halfReq * halfReq);
    var phi = Math.sqrt(mQuiescPlusNecr / denomTot);
    var eta = Math.sqrt(mNecr / denomTot);

    return {
      nActive: n,
      nProl: nProl,
      nQuiesc: nQuiesc,
      nNecr: nNecr,
      M_alive: mAlive,
      M_necr: mNecr,
      M_tot: mTot,
      R_eff: R_eff,
      R_inhib: phi * R_eff,
      R_necr: eta * R_eff,
      phi: phi,
      eta: eta,
      comX: comX,
      comY: comY
    };
  };

  Spheroid2DSimulator.prototype.computeDiagnostics = function () {
    var n = this.nActive;
    var GG = this.G * this.G;
    var tol = 1e-6;

    var nonfiniteCount = 0;
    var negVmaxCount = 0, vFinCount = 0;
    var negRpCount = 0, rpFinCount = 0;
    var negRdCount = 0, rdFinCount = 0;

    for (var i = 0; i < n; i++) {
      var vm = this.V_max[i];
      if (Number.isFinite(vm)) { vFinCount++; if (vm < 0.0) negVmaxCount++; }
      else nonfiniteCount++;

      var rp = this.r_prol[i];
      if (Number.isFinite(rp)) { rpFinCount++; if (rp < 0.0) negRpCount++; }
      else nonfiniteCount++;

      var rd = this.r_death[i];
      if (Number.isFinite(rd)) { rdFinCount++; if (rd < 0.0) negRdCount++; }
      else nonfiniteCount++;
    }

    var cMin = Infinity, cMax = -Infinity, cFinCount = 0;
    var pMin = Infinity, pMax = -Infinity, pFinCount = 0;
    for (var idx = 0; idx < GG; idx++) {
      var cv = this.cGrid[idx];
      if (Number.isFinite(cv)) {
        cFinCount++;
        if (cv < cMin) cMin = cv;
        if (cv > cMax) cMax = cv;
      } else nonfiniteCount++;

      var pv = this.pGrid[idx];
      if (Number.isFinite(pv)) {
        pFinCount++;
        if (pv < pMin) pMin = pv;
        if (pv > pMax) pMax = pv;
      } else nonfiniteCount++;
    }

    if (cFinCount === 0) { cMin = 0.0; cMax = 0.0; }
    if (pFinCount === 0) { pMin = 0.0; pMax = 0.0; }

    var totalElems = 3 * n + 2 * GG;
    var nonfiniteViolation = totalElems > 0 ? nonfiniteCount / totalElems : 0.0;
    var cMaxBound = Math.max(this.lastCExt, this.prevCMax);
    var pMaxBound = Math.max(this.lastPExt, this.prevPMax);
    if (!Number.isFinite(cMaxBound) || !Number.isFinite(pMaxBound)) {
      nonfiniteViolation = Math.max(nonfiniteViolation, 1.0);
    }

    var negVmaxFrac = vFinCount > 0 ? negVmaxCount / vFinCount : 0.0;
    var negRateFrac =
      (rpFinCount > 0 ? negRpCount / rpFinCount : 0.0) +
      (rdFinCount > 0 ? negRdCount / rdFinCount : 0.0);

    var nutrientExcess = (cFinCount > 0 && Number.isFinite(cMaxBound))
      ? relativeOrAbsExcess(cMax, cMaxBound, tol)
      : 0.0;
    var drugExcess = (pFinCount > 0 && Number.isFinite(pMaxBound))
      ? relativeOrAbsExcess(pMax, pMaxBound, tol)
      : 0.0;
    var positivityViolation = Math.max(0.0, -cMin, -pMin);

    var R_cons =
      nonfiniteViolation +
      negVmaxFrac +
      negRateFrac +
      nutrientExcess +
      drugExcess +
      positivityViolation;

    var zMaxAbs = 0.0;
    var zLen = n * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var zv = this.z[iz];
      if (!Number.isFinite(zv)) { zMaxAbs = Infinity; break; }
      var av = Math.abs(zv);
      if (av > zMaxAbs) zMaxAbs = av;
    }

    return {
      cMin: cMin,
      cMax: cMax,
      pMin: pMin,
      pMax: pMax,
      cMaxBound: cMaxBound,
      pMaxBound: pMaxBound,
      zMaxAbs: zMaxAbs,
      B_z: this.weights.B_z,
      R_cons: R_cons
    };
  };

  // ============================================================================
  // Mode 2: ImmuneTMESimulator (4-Type Branchless FiLM + 2-Field Patankar PDE)
  // ============================================================================

  function computeTMEForcesAndRho(
    x, m, cellType, n, maxTypeIdx, isCafMask, isInfMask,
    nBinsX, cellBin, binOffsets, sortedIdx,
    rEq, rCut, kRep, kAdh, cafRepExtra, FMech, rhoLoc, rhoCaf
  ) {
    var invREq = 1.0 / rEq;
    var invRCut = 1.0 / rCut;
    var halfBand = 0.5 * (rCut - rEq);
    var adhScale = kAdh / (halfBand * halfBand);
    var inv6 = 1.0 / 6.0;

    for (var i = 0; i < n; i++) {
      var o = i * 2;
      var xi = x[o];
      var yi = x[o + 1];
      var mi = m[i];
      var ti = Math.min(Math.max(cellType[i] | 0, 0), maxTypeIdx);
      var cafI = isCafMask[ti];
      var infI = isInfMask[ti];

      var b = cellBin[i];
      var bx = (b / nBinsX) | 0;
      var by = b - bx * nBinsX;

      var fx = 0.0;
      var fy = 0.0;
      var rhoAcc = 0.0;
      var rhoCafAcc = 0.0;

      var bxLo = bx > 0 ? bx - 1 : 0;
      var bxHi = bx + 1 < nBinsX ? bx + 1 : nBinsX - 1;
      var byLo = by > 0 ? by - 1 : 0;
      var byHi = by + 1 < nBinsX ? by + 1 : nBinsX - 1;

      for (var nbx = bxLo; nbx <= bxHi; nbx++) {
        var rowOff = nbx * nBinsX;
        for (var nby = byLo; nby <= byHi; nby++) {
          var nb = rowOff + nby;
          var start = binOffsets[nb];
          var end = binOffsets[nb + 1];
          for (var p = start; p < end; p++) {
            var j = sortedIdx[p];
            if (j === i) continue;
            var oj = j * 2;
            var dx = xi - x[oj];
            var dy = yi - x[oj + 1];
            var r = Math.sqrt(dx * dx + dy * dy + 1e-16) + 1e-8;
            if (r < rCut) {
              var mj = m[j];
              var tj = Math.min(Math.max(cellType[j] | 0, 0), maxTypeIdx);
              var cafJ = isCafMask[tj];
              var infJ = isInfMask[tj];
              var isCafInf = cafI * infJ + cafJ * infI;
              var pairRepMult = 1.0 + cafRepExtra * isCafInf;
              var tRho = 1.0 - r * invRCut;
              var fMag;
              if (r < rEq) {
                fMag = kRep * pairRepMult * (1.0 - r * invREq);
              } else {
                var adhWeight = 1.0 - Math.min(1.0, cafRepExtra * isCafInf);
                fMag = -adhWeight * adhScale * (r - rEq) * (rCut - r) +
                  0.35 * kRep * cafRepExtra * isCafInf * tRho;
              }
              var scale = (mi * mj * fMag) / r;
              fx += scale * dx;
              fy += scale * dy;
              var tRho2 = tRho * tRho;
              rhoAcc += mj * tRho2;
              rhoCafAcc += cafJ * mj * tRho2;
            }
          }
        }
      }

      FMech[o] = fx;
      FMech[o + 1] = fy;
      rhoLoc[i] = rhoAcc * inv6;
      rhoCaf[i] = rhoCafAcc * inv6;
    }
  }

  function computeTMEJuxKill(
    x, w, rKill, rhoCaf, cellType, n, maxTypeIdx, isTumorMask,
    nBinsX, cellBin, binOffsets, sortedIdx,
    rCut, cafBarrierStrength, killingBoost, juxKillOut
  ) {
    var invRCut = 1.0 / rCut;
    for (var i = 0; i < n; i++) {
      var ti = Math.min(Math.max(cellType[i] | 0, 0), maxTypeIdx);
      var tumI = isTumorMask[ti];
      var barrierDenom = 1.0 + 0.5 * cafBarrierStrength * rhoCaf[i];
      var prefactor = tumI / barrierDenom;

      var xi = x[i * 2];
      var yi = x[i * 2 + 1];
      var b = cellBin[i];
      var bx = (b / nBinsX) | 0;
      var by = b - bx * nBinsX;

      var bxLo = bx > 0 ? bx - 1 : 0;
      var bxHi = bx + 1 < nBinsX ? bx + 1 : nBinsX - 1;
      var byLo = by > 0 ? by - 1 : 0;
      var byHi = by + 1 < nBinsX ? by + 1 : nBinsX - 1;

      var killAcc = 0.0;
      for (var nbx = bxLo; nbx <= bxHi; nbx++) {
        var rowOff = nbx * nBinsX;
        for (var nby = byLo; nby <= byHi; nby++) {
          var nb = rowOff + nby;
          var start = binOffsets[nb];
          var end = binOffsets[nb + 1];
          for (var p = start; p < end; p++) {
            var j = sortedIdx[p];
            if (j === i) continue;
            var dx = xi - x[j * 2];
            var dy = yi - x[j * 2 + 1];
            var r = Math.sqrt(dx * dx + dy * dy + 1e-16) + 1e-8;
            if (r < rCut) {
              killAcc += killingBoost * w[j] * rKill[j] * (1.0 - r * invRCut);
            }
          }
        }
      }

      juxKillOut[i] = prefactor * killAcc;
    }
  }

  function cicGatherTME2D(
    x, cellType, n, maxTypeIdx, wCGrad, wQGrad,
    G, L, cGrid, qGrid, gradCX, gradCY, gradQX, gradQY, rhoLoc,
    uOut, gradDriveOut
  ) {
    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var gMax = G - 1;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gx = (x[o2] + L) * invDx;
      var gy = (x[o2 + 1] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;

      var i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0;
      else if (i0 > iMax) i0 = iMax;

      var j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0;
      else if (j0 > iMax) j0 = iMax;

      var fx = gx - i0;
      var fy = gy - j0;
      if (fx < 0.0) fx = 0.0;
      else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0;
      else if (fy > 1.0) fy = 1.0;

      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var a00 = omx * omy;
      var a10 = fx * omy;
      var a01 = omx * fy;
      var a11 = fx * fy;

      var row0 = i0 * G;
      var row1 = (i0 + 1) * G;
      var idx00 = row0 + j0;
      var idx01 = idx00 + 1;
      var idx10 = row1 + j0;
      var idx11 = idx10 + 1;

      var cVal = a00 * cGrid[idx00] + a10 * cGrid[idx10] + a01 * cGrid[idx01] + a11 * cGrid[idx11];
      var qVal = a00 * qGrid[idx00] + a10 * qGrid[idx10] + a01 * qGrid[idx01] + a11 * qGrid[idx11];

      var gcx = a00 * gradCX[idx00] + a10 * gradCX[idx10] + a01 * gradCX[idx01] + a11 * gradCX[idx11];
      var gcy = a00 * gradCY[idx00] + a10 * gradCY[idx10] + a01 * gradCY[idx01] + a11 * gradCY[idx11];
      var gqx = a00 * gradQX[idx00] + a10 * gradQX[idx10] + a01 * gradQX[idx01] + a11 * gradQX[idx11];
      var gqy = a00 * gradQY[idx00] + a10 * gradQY[idx10] + a01 * gradQY[idx01] + a11 * gradQY[idx11];

      var ti = Math.min(Math.max(cellType[i] | 0, 0), maxTypeIdx);
      var wc = wCGrad[ti];
      var wq = wQGrad[ti];
      var gdx = wc * gcx + wq * gqx;
      var gdy = wc * gcy + wq * gqy;

      gradDriveOut[o2] = gdx;
      gradDriveOut[o2 + 1] = gdy;

      var o4 = i * 4;
      uOut[o4] = cVal;
      uOut[o4 + 1] = qVal;
      uOut[o4 + 2] = rhoLoc[i];
      uOut[o4 + 3] = Math.sqrt(gdx * gdx + gdy * gdy + 1e-16);
    }
  }

  function cicSplatTME2D(
    x, w, m, u, VMax, cellType, n, maxTypeIdx,
    qSecBase, chemokineSecretionScale, KHyp, betaHyp,
    G, L, Km, rhoM, kappaC, sQ
  ) {
    var GG = G * G;
    rhoM.fill(0.0, 0, GG);
    kappaC.fill(0.0, 0, GG);
    sQ.fill(0.0, 0, GG);

    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var invDx2 = invDx * invDx;
    var gMax = G - 1;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gx = (x[o2] + L) * invDx;
      var gy = (x[o2 + 1] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;

      var i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0;
      else if (i0 > iMax) i0 = iMax;

      var j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0;
      else if (j0 > iMax) j0 = iMax;

      var fx = gx - i0;
      var fy = gy - j0;
      if (fx < 0.0) fx = 0.0;
      else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0;
      else if (fy > 1.0) fy = 1.0;

      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var a00 = omx * omy * invDx2;
      var a10 = fx * omy * invDx2;
      var a01 = omx * fy * invDx2;
      var a11 = fx * fy * invDx2;

      var row0 = i0 * G;
      var row1 = (i0 + 1) * G;
      var idx00 = row0 + j0;
      var idx01 = idx00 + 1;
      var idx10 = row1 + j0;
      var idx11 = idx10 + 1;

      var mi = m[i];
      var wi = w[i];
      var ci = u[i * 4];
      if (ci < 0.0) ci = 0.0;

      var vmaxI = VMax[i];
      var vPos = vmaxI > 0.0 ? vmaxI : 0.0;
      var kcI = wi * (vPos / (Km + ci));

      var ti = Math.min(Math.max(cellType[i] | 0, 0), maxTypeIdx);
      var hypFactor = 1.0 + betaHyp * (KHyp / (KHyp + ci));
      var sqI = chemokineSecretionScale * qSecBase[ti] * hypFactor * wi;
      if (sqI < 0.0) sqI = 0.0;

      rhoM[idx00] += a00 * mi;
      rhoM[idx10] += a10 * mi;
      rhoM[idx01] += a01 * mi;
      rhoM[idx11] += a11 * mi;

      kappaC[idx00] += a00 * kcI;
      kappaC[idx10] += a10 * kcI;
      kappaC[idx01] += a01 * kcI;
      kappaC[idx11] += a11 * kcI;

      if (sqI > 0.0) {
        sQ[idx00] += a00 * sqI;
        sQ[idx10] += a10 * sqI;
        sQ[idx01] += a01 * sqI;
        sQ[idx11] += a11 * sqI;
      }
    }
  }

  function solvePdeTME2D(
    cGrid, qGrid, rhoM, gammaBath, kappaC, sQ, rhsC, rhsQ,
    cExt, qExt, gamma0, rhoSeal, gammaQScale, alphaC, alphaQ, dtSub, lambdaQ, M_pde, K_rb, G
  ) {
    var GG = G * G;
    var invSeal = 1.0 / rhoSeal;
    for (var idx = 0; idx < GG; idx++) {
      gammaBath[idx] = gamma0 * Math.exp(-rhoM[idx] * invSeal);
    }

    var fourAc = 4.0 * alphaC;
    var fourAq = 4.0 * alphaQ;

    for (var sub = 0; sub < M_pde; sub++) {
      var lastRow = (G - 1) * G;
      for (var j = 0; j < G; j++) {
        cGrid[j] = cExt;
        cGrid[lastRow + j] = cExt;
        qGrid[j] = qExt;
        qGrid[lastRow + j] = qExt;
      }
      for (var i = 0; i < G; i++) {
        var r = i * G;
        cGrid[r] = cExt;
        cGrid[r + G - 1] = cExt;
        qGrid[r] = qExt;
        qGrid[r + G - 1] = qExt;
      }

      for (var ii = 1; ii < G - 1; ii++) {
        var rr = ii * G;
        for (var jj = 1; jj < G - 1; jj++) {
          var id = rr + jj;
          var gb = gammaBath[id];
          rhsC[id] = cGrid[id] + dtSub * (gb * cExt);
          rhsQ[id] = qGrid[id] + dtSub * (gammaQScale * gb * qExt + sQ[id]);
        }
      }

      for (var sweep = 0; sweep < K_rb; sweep++) {
        for (var ir = 1; ir < G - 1; ir++) {
          var rOffR = ir * G;
          var jStartR = 1 + ((0 - (ir + 1)) & 1);
          for (var jr = jStartR; jr < G - 1; jr += 2) {
            var idxR = rOffR + jr;
            var gbR = gammaBath[idxR];
            var nbrCR = cGrid[idxR - G] + cGrid[idxR + G] + cGrid[idxR - 1] + cGrid[idxR + 1];
            cGrid[idxR] = (rhsC[idxR] + alphaC * nbrCR) / (1.0 + dtSub * (gbR + kappaC[idxR]) + fourAc);
            var nbrQR = qGrid[idxR - G] + qGrid[idxR + G] + qGrid[idxR - 1] + qGrid[idxR + 1];
            qGrid[idxR] = (rhsQ[idxR] + alphaQ * nbrQR) / (1.0 + dtSub * (gammaQScale * gbR + lambdaQ) + fourAq);
          }
        }
        for (var ib = 1; ib < G - 1; ib++) {
          var rOffB = ib * G;
          var jStartB = 1 + ((1 - (ib + 1)) & 1);
          for (var jb = jStartB; jb < G - 1; jb += 2) {
            var idxB = rOffB + jb;
            var gbB = gammaBath[idxB];
            var nbrCB = cGrid[idxB - G] + cGrid[idxB + G] + cGrid[idxB - 1] + cGrid[idxB + 1];
            cGrid[idxB] = (rhsC[idxB] + alphaC * nbrCB) / (1.0 + dtSub * (gbB + kappaC[idxB]) + fourAc);
            var nbrQB = qGrid[idxB - G] + qGrid[idxB + G] + qGrid[idxB - 1] + qGrid[idxB + 1];
            qGrid[idxB] = (rhsQ[idxB] + alphaQ * nbrQB) / (1.0 + dtSub * (gammaQScale * gbB + lambdaQ) + fourAq);
          }
        }
      }
    }
  }

  function stepTMEPositions(
    x, w, FMech, gradDrive, chi, rhoCaf, cellType, n, maxTypeIdx,
    kappaMob, mechMob, isInfMask, cafBarrierStrength,
    dtMech, muMech, epsG, bound, xOut
  ) {
    var epsG2 = epsG * epsG;
    for (var i = 0; i < n; i++) {
      var ti = Math.min(Math.max(cellType[i] | 0, 0), maxTypeIdx);
      var o2 = i * 2;
      var gdx = gradDrive[o2];
      var gdy = gradDrive[o2 + 1];
      var invGn = 1.0 / Math.sqrt(gdx * gdx + gdy * gdy + epsG2);
      var chemo = w[i] * kappaMob[ti] * chi[i];
      var mobDamp = 1.0 / (1.0 + cafBarrierStrength * rhoCaf[i] * isInfMask[ti]);
      var mmob = mechMob[ti];

      var vx = mmob * muMech * FMech[o2] + mobDamp * chemo * gdx * invGn;
      var vy = mmob * muMech * FMech[o2 + 1] + mobDamp * chemo * gdy * invGn;
      var nx = x[o2] + dtMech * vx;
      var ny = x[o2 + 1] + dtMech * vy;
      if (nx < -bound) nx = -bound;
      else if (nx > bound) nx = bound;
      if (ny < -bound) ny = -bound;
      else if (ny > bound) ny = bound;
      xOut[o2] = nx;
      xOut[o2 + 1] = ny;
    }
  }

  function stepTMEBiomass(
    w, d, rProl, rDeath, juxKillFlux, cellType, n, maxTypeIdx,
    prolScale, deathScale, dt, etaDeb, lambdaClr,
    wOut, dOut, rProlEffOut, rDeathEffOut
  ) {
    for (var i = 0; i < n; i++) {
      var ti = Math.min(Math.max(cellType[i] | 0, 0), maxTypeIdx);
      var wi = w[i];
      var di = d[i];
      var live = wi >= 1e-3 ? 1.0 : 0.0;
      var rpEff = live * prolScale[ti] * rProl[i];
      var rdEff = live * (deathScale[ti] * rDeath[i] + juxKillFlux[i]);

      var wn = wi + dt * (rpEff - rdEff) * wi;
      if (wn < 0.0) wn = 0.0;
      else if (wn > 1.0) wn = 1.0;
      wOut[i] = wn;

      var dn = di + dt * (etaDeb * rdEff * wi - lambdaClr * di);
      if (dn < 0.0) dn = 0.0;
      else if (dn > 1.0) dn = 1.0;
      dOut[i] = dn;

      rProlEffOut[i] = rpEff;
      rDeathEffOut[i] = rdEff;
    }
  }

  function ImmuneTMESimulator(weightsBundleOrFilm, options) {
    var opts = options || {};
    this.weights = prepareFiLMWeights(weightsBundleOrFilm);
    this.cfg = Object.assign({}, TME_DEFAULTS, opts.cfg || {});
    if (opts.mMech !== undefined) this.cfg.M_mech = opts.mMech | 0;

    this.G = opts.G !== undefined ? (opts.G | 0) : (this.cfg.G | 0);
    this.L = opts.L !== undefined ? Number(opts.L) : Number(this.cfg.L);
    this.defaultIntegrator = opts.integrator !== undefined ? String(opts.integrator) : 'exp_euler';
    this.maxCells = opts.maxCells !== undefined ? (opts.maxCells | 0) : 2048;
    if (this.maxCells < 1) throw new Error('maxCells must be >= 1');
    if (this.G < 3) throw new Error('Grid size G must be >= 3');
    if (this.defaultIntegrator !== 'euler' && this.defaultIntegrator !== 'exp_euler') {
      throw new Error('Unsupported default integrator: ' + this.defaultIntegrator);
    }

    // Branchless typed-array LUTs indexed by cellType
    this._kappaMob = Float64Array.from(this.cfg.kappa_mob);
    this._mechMob = Float64Array.from(this.cfg.mech_mob);
    this._qSecBase = Float64Array.from(this.cfg.q_sec_base);
    this._wCGrad = Float64Array.from(this.cfg.w_c_grad);
    this._wQGrad = Float64Array.from(this.cfg.w_q_grad);
    this._prolScale = Float64Array.from(this.cfg.prol_scale);
    this._deathScale = Float64Array.from(this.cfg.death_scale);
    this._isTumorMask = Float64Array.from(this.cfg.is_tumor_mask);
    this._isCafMask = Float64Array.from(this.cfg.is_caf_mask);
    this._isInfMask = Float64Array.from(this.cfg.is_infiltrating_mask);

    var maxCells = this.maxCells;
    var W = this.weights.W;
    var G = this.G;
    var GG = G * G;

    this.x = new Float64Array(maxCells * 2);
    this.z = new Float64Array(maxCells * 4);
    this.H = new Float64Array(maxCells * W * 4);
    this.w = new Float64Array(maxCells);
    this.d = new Float64Array(maxCells);
    this.cellType = new Uint8Array(maxCells);

    this.cGrid = new Float64Array(GG);
    this.qGrid = new Float64Array(GG);

    this._m = new Float64Array(maxCells);
    this._F_mech = new Float64Array(maxCells * 2);
    this._rho_loc = new Float64Array(maxCells);
    this._rho_caf = new Float64Array(maxCells);
    this._u = new Float64Array(maxCells * 4);
    this._grad_drive = new Float64Array(maxCells * 2);
    this._z_next = new Float64Array(maxCells * 4);
    this._H_next = new Float64Array(maxCells * W * 4);

    this.V_max = new Float64Array(maxCells);
    this.r_prol = new Float64Array(maxCells);
    this.r_death = new Float64Array(maxCells);
    this.chi = new Float64Array(maxCells);
    this.r_kill = new Float64Array(maxCells);
    this._r_prol_eff = new Float64Array(maxCells);
    this._r_death_eff = new Float64Array(maxCells);
    this._jux_kill = new Float64Array(maxCells);

    this._x_sub = new Float64Array(maxCells * 2);
    this._x_post = new Float64Array(maxCells * 2);
    this._w_pre = new Float64Array(maxCells);
    this._d_next = new Float64Array(maxCells);
    this._parentIdx = new Int32Array(maxCells);
    this._aliveIdx = new Int32Array(maxCells);

    this._outBuffers = {
      nCells: 0,
      z_next: this._z_next,
      H_next: this._H_next,
      V_max: this.V_max,
      r_prol: this.r_prol,
      r_death: this.r_death,
      chi: this.chi,
      r_kill: this.r_kill
    };

    this._hBin = Number(this.cfg.r_cut);
    this._invHBin = 1.0 / this._hBin;
    this._nBinsX = Math.max(1, Math.ceil((2.0 * this.L) / this._hBin));
    var nBins = this._nBinsX * this._nBinsX;
    this._cellBin = new Int32Array(maxCells);
    this._sortedIdx = new Int32Array(maxCells);
    this._binCounts = new Int32Array(nBins);
    this._binOffsets = new Int32Array(nBins + 1);
    this._binCursor = new Int32Array(nBins);

    this._gradCX = new Float64Array(GG);
    this._gradCY = new Float64Array(GG);
    this._gradQX = new Float64Array(GG);
    this._gradQY = new Float64Array(GG);
    this._rhoM = new Float64Array(GG);
    this._gammaBath = new Float64Array(GG);
    this._kappaC = new Float64Array(GG);
    this._sQ = new Float64Array(GG);
    this._rhsC = new Float64Array(GG);
    this._rhsQ = new Float64Array(GG);

    this.preset = 'hot_inflamed';
    this.chemokineSecretionScale = TME_PRESETS.hot_inflamed.chemokine_secretion_scale;
    this.cafBarrierStrength = TME_PRESETS.hot_inflamed.caf_barrier_strength;
    this.cafRepExtra = TME_PRESETS.hot_inflamed.caf_rep_extra;
    this.killingBoost = TME_PRESETS.hot_inflamed.killing_boost;
    this.interventionActive = false;
    this.interventionStep = null;

    this.nActive = 0;
    this.t = 0.0;
    this.stepCount = 0;
    this.slotOverflowCount = 0;
    this.R_core = this.cfg.R_tumor;
    this.initialTumorBiomass = 0.0;
    this.lastCExt = this.cfg.c_ext;
    this.prevCMax = this.cfg.c_ext;

    this.cGrid.fill(this.cfg.c_ext);
    this.qGrid.fill(this.cfg.q_ext);
  }

  ImmuneTMESimulator.prototype.initTME = function (preset, options) {
    var presetKey = preset === undefined ? 'hot_inflamed' : String(preset).trim().toLowerCase();
    var presetCfg = TME_PRESETS[presetKey];
    if (!presetCfg) {
      throw new Error("Unknown TME preset: '" + presetKey + "'; expected 'hot_inflamed' or 'cold_excluded'.");
    }

    var opts = options || {};
    var seed = opts.seed !== undefined ? (opts.seed | 0) : 0;
    var c0 = opts.cExt !== undefined ? Number(opts.cExt) : Number(this.cfg.c_ext);
    var q0 = Number(this.cfg.q_ext);

    this.preset = presetKey;
    this.chemokineSecretionScale = opts.chemokine_secretion_scale !== undefined
      ? Number(opts.chemokine_secretion_scale)
      : presetCfg.chemokine_secretion_scale;
    this.cafBarrierStrength = opts.caf_barrier_strength !== undefined
      ? Number(opts.caf_barrier_strength)
      : presetCfg.caf_barrier_strength;
    this.cafRepExtra = opts.caf_rep_extra !== undefined
      ? Number(opts.caf_rep_extra)
      : presetCfg.caf_rep_extra;
    this.killingBoost = opts.killing_boost !== undefined
      ? Number(opts.killing_boost)
      : presetCfg.killing_boost;
    this.interventionActive = false;
    this.interventionStep = null;

    var cfg = this.cfg;
    var nTum = opts.n_tumor !== undefined ? (opts.n_tumor | 0) : presetCfg.n_tumor;
    var nTc = opts.n_tcell !== undefined ? (opts.n_tcell | 0) : presetCfg.n_tcell;
    var nMac = opts.n_macrophage !== undefined ? (opts.n_macrophage | 0) : presetCfg.n_macrophage;
    var nCaf = opts.n_caf !== undefined ? (opts.n_caf | 0) : presetCfg.n_caf;
    var nTotal = nTum + nMac + nTc + nCaf;
    if (nTotal > this.maxCells) {
      throw new Error('Total TME cells (' + nTotal + ') exceeds maxCells=' + this.maxCells);
    }

    this.x.fill(0.0);
    this.z.fill(0.0);
    this.H.fill(0.0);
    this.w.fill(0.0);
    this.d.fill(0.0);
    this.cellType.fill(0);
    this.V_max.fill(0.0);
    this.r_prol.fill(0.0);
    this.r_death.fill(0.0);
    this.chi.fill(0.0);
    this.r_kill.fill(0.0);
    this._r_prol_eff.fill(0.0);
    this._r_death_eff.fill(0.0);
    this.cGrid.fill(c0);
    this.qGrid.fill(q0);

    var L = this.L;
    var G = this.G;
    var W = this.weights.W;
    var rEq = cfg.r_eq;
    var bound = L - rEq;
    var R_tumor = cfg.R_tumor;
    var wInit = cfg.w_init;

    var rand = createMulberry32(seed);
    var randn = createNormalSampler(rand);
    var cursor = 0;

    // 1. Tumor Core: Vogel golden-angle disk inside [0, R_tumor]
    if (nTum > 0) {
      var theta0Tum = rand() * 2.0 * Math.PI;
      var sigTum = 0.015 * rEq;
      for (var k = 0; k < nTum; k++) {
        var rk = R_tumor * Math.sqrt((k + 0.5) / nTum);
        var tk = theta0Tum + 2.0 * Math.PI * k * GOLDEN_ANGLE_INV;
        this.x[cursor * 2] = rk * Math.cos(tk) + sigTum * randn();
        this.x[cursor * 2 + 1] = rk * Math.sin(tk) + sigTum * randn();
        this.cellType[cursor] = CELL_TYPES.TUMOR;
        this.w[cursor] = wInit;
        cursor++;
      }
    }

    // 2. Macrophages inside [0.06, R_tumor + 0.03]
    if (nMac > 0) {
      var theta0Mac = rand() * 2.0 * Math.PI;
      var sigMac = 0.015 * rEq;
      var rLoM = 0.06;
      var rHiM = R_tumor + 0.03;
      var rSpanM2 = rHiM * rHiM - rLoM * rLoM;
      for (var km = 0; km < nMac; km++) {
        var rm = Math.sqrt(rLoM * rLoM + ((km + 0.5) / nMac) * rSpanM2);
        var tm = theta0Mac + 2.0 * Math.PI * km * GOLDEN_ANGLE_INV;
        this.x[cursor * 2] = rm * Math.cos(tm) + sigMac * randn();
        this.x[cursor * 2 + 1] = rm * Math.sin(tm) + sigMac * randn();
        this.cellType[cursor] = CELL_TYPES.MACROPHAGE;
        this.w[cursor] = wInit;
        cursor++;
      }
    }

    // 3. CD8+ T-cells inside peritumoral surveillance annulus [R_tumor + 0.12, R_tumor + 0.28]
    if (nTc > 0) {
      var theta0Tc = rand() * 2.0 * Math.PI;
      var sigTc = 0.02 * rEq;
      var rLoT = R_tumor + 0.12;
      var rHiT = R_tumor + 0.28;
      var rSpanT2 = rHiT * rHiT - rLoT * rLoT;
      for (var kt = 0; kt < nTc; kt++) {
        var rt = Math.sqrt(rLoT * rLoT + ((kt + 0.5) / nTc) * rSpanT2);
        var tt = theta0Tc + 2.0 * Math.PI * kt * GOLDEN_ANGLE_INV;
        this.x[cursor * 2] = rt * Math.cos(tt) + sigTc * randn();
        this.x[cursor * 2 + 1] = rt * Math.sin(tt) + sigTc * randn();
        this.cellType[cursor] = CELL_TYPES.CD8_TCELL;
        this.w[cursor] = wInit;
        cursor++;
      }
    }

    // 4. CAF / Stroma ring inside [R_tumor + 0.03, R_tumor + 0.11]
    if (nCaf > 0) {
      var theta0Caf = rand() * 2.0 * Math.PI;
      var sigCaf = 0.01 * rEq;
      var rLoC = R_tumor + 0.03;
      var rHiC = R_tumor + 0.11;
      var rSpanC2 = rHiC * rHiC - rLoC * rLoC;
      for (var kc = 0; kc < nCaf; kc++) {
        var rc = Math.sqrt(rLoC * rLoC + ((kc + 0.5) / nCaf) * rSpanC2);
        var tc = theta0Caf + 2.0 * Math.PI * kc * GOLDEN_ANGLE_INV;
        this.x[cursor * 2] = rc * Math.cos(tc) + sigCaf * randn();
        this.x[cursor * 2 + 1] = rc * Math.sin(tc) + sigCaf * randn();
        this.cellType[cursor] = CELL_TYPES.CAF;
        this.w[cursor] = wInit;
        cursor++;
      }
    }

    for (var i = 0; i < nTotal; i++) {
      this.x[i * 2] = clamp(this.x[i * 2], -bound, bound);
      this.x[i * 2 + 1] = clamp(this.x[i * 2 + 1], -bound, bound);
      this._m[i] = wInit;
    }

    this.nActive = nTotal;
    this.t = 0.0;
    this.stepCount = 0;
    this.slotOverflowCount = 0;
    this.R_core = R_tumor;
    this.initialTumorBiomass = nTum * wInit;
    this.lastCExt = c0;
    this.prevCMax = c0;

    if (nTotal > 0) {
      var maxTypeIdx = this.weights.numCellTypes - 1;
      buildCellList2D(
        this.x, nTotal, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeTMEForcesAndRho(
        this.x, this._m, this.cellType, nTotal, maxTypeIdx,
        this._isCafMask, this._isInfMask,
        this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, 0.0,
        this._F_mech, this._rho_loc, this._rho_caf
      );
      var dxGrid = (2.0 * L) / (G - 1);
      computeGridGrad2D(this.cGrid, G, dxGrid, this._gradCX, this._gradCY);
      computeGridGrad2D(this.qGrid, G, dxGrid, this._gradQX, this._gradQY);
      cicGatherTME2D(
        this.x, this.cellType, nTotal, maxTypeIdx, this._wCGrad, this._wQGrad,
        G, L, this.cGrid, this.qGrid,
        this._gradCX, this._gradCY, this._gradQX, this._gradQY,
        this._rho_loc, this._u, this._grad_drive
      );

      var strideH = W * 4;
      for (var ih = 0; ih < nTotal; ih++) {
        var uOff = ih * 4;
        var u0 = this._u[uOff];
        var u1 = this._u[uOff + 1];
        var u2 = this._u[uOff + 2];
        var u3 = this._u[uOff + 3];
        var hBase = ih * strideH;
        for (var tw = 0; tw < W; tw++) {
          var hOff = hBase + tw * 4;
          this.H[hOff] = u0;
          this.H[hOff + 1] = u1;
          this.H[hOff + 2] = u2;
          this.H[hOff + 3] = u3;
        }
      }

      this._outBuffers.nCells = nTotal;
      filmForwardStep(
        this._u, this.z, this.H, this.cellType, 0.0,
        this.weights, this.defaultIntegrator, this._outBuffers
      );
      for (var ir = 0; ir < nTotal; ir++) {
        var ti = Math.min(Math.max(this.cellType[ir] | 0, 0), maxTypeIdx);
        this._r_prol_eff[ir] = this._prolScale[ti] * this.r_prol[ir];
        this._r_death_eff[ir] = this._deathScale[ti] * this.r_death[ir];
      }
    }

    return this;
  };

  ImmuneTMESimulator.prototype.triggerIntervention = function () {
    this.chemokineSecretionScale = INTERVENTION_KNOBS.chemokine_secretion_scale;
    this.cafBarrierStrength = INTERVENTION_KNOBS.caf_barrier_strength;
    this.cafRepExtra = INTERVENTION_KNOBS.caf_rep_extra;
    this.killingBoost = INTERVENTION_KNOBS.killing_boost;
    this.interventionActive = true;
    this.interventionStep = this.stepCount;
    return {
      interventionActive: true,
      interventionStep: this.interventionStep,
      knobs: {
        chemokine_secretion_scale: this.chemokineSecretionScale,
        caf_barrier_strength: this.cafBarrierStrength,
        caf_rep_extra: this.cafRepExtra,
        killing_boost: this.killingBoost
      }
    };
  };

  ImmuneTMESimulator.prototype.step = function (cExt, options) {
    var cExtVal = cExt === undefined ? Number(this.cfg.c_ext) : Number(cExt);
    var opts = options || {};
    var mMech = opts.mMech !== undefined ? (opts.mMech | 0) : (this.cfg.M_mech | 0);
    var integrator = opts.integrator !== undefined ? String(opts.integrator) : this.defaultIntegrator;
    var dtVal = opts.dt !== undefined ? Number(opts.dt) : Number(this.cfg.dt);

    if (mMech < 1) throw new Error('mMech must be >= 1');
    if (integrator !== 'euler' && integrator !== 'exp_euler') {
      throw new Error("Unsupported integrator: " + integrator + "; expected 'euler' or 'exp_euler'.");
    }

    var cfg = this.cfg;
    var G = this.G;
    var L = this.L;
    var GG = G * G;
    var n = this.nActive;
    var dxGrid = (2.0 * L) / (G - 1);
    var dtSub = dtVal / cfg.M_pde;
    var dtMech = dtVal / mMech;
    var alphaC = cfg.D_c * dtSub / (dxGrid * dxGrid);
    var alphaQ = cfg.D_q * dtSub / (dxGrid * dxGrid);
    var maxTypeIdx = this.weights.numCellTypes - 1;

    var preCMax = -Infinity;
    for (var idx = 0; idx < GG; idx++) {
      var cv = this.cGrid[idx];
      if (cv > preCMax) preCMax = cv;
    }
    this.prevCMax = preCMax;
    this.lastCExt = cExtVal;

    if (n > 0) {
      for (var i = 0; i < n; i++) {
        this._m[i] = clamp(this.w[i] + this.d[i], 0.0, 1.0);
      }

      // Stage 1: O(N) Cell-List Mechanics + CAF Density + 2-Field CIC Sense
      buildCellList2D(
        this.x, n, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeTMEForcesAndRho(
        this.x, this._m, this.cellType, n, maxTypeIdx,
        this._isCafMask, this._isInfMask,
        this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this.cafRepExtra,
        this._F_mech, this._rho_loc, this._rho_caf
      );
      computeGridGrad2D(this.cGrid, G, dxGrid, this._gradCX, this._gradCY);
      computeGridGrad2D(this.qGrid, G, dxGrid, this._gradQX, this._gradQY);
      cicGatherTME2D(
        this.x, this.cellType, n, maxTypeIdx, this._wCGrad, this._wQGrad,
        G, L, this.cGrid, this.qGrid,
        this._gradCX, this._gradCY, this._gradQX, this._gradQY,
        this._rho_loc, this._u, this._grad_drive
      );

      // Stage 2: Branchless FiLM-TAN Micro-Model
      this._outBuffers.nCells = n;
      filmForwardStep(
        this._u, this.z, this.H, this.cellType, dtVal,
        this.weights, integrator, this._outBuffers
      );

      // Contact-dependent juxtacrine killing
      computeTMEJuxKill(
        this.x, this.w, this.r_kill, this._rho_caf, this.cellType, n, maxTypeIdx,
        this._isTumorMask, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_cut, this.cafBarrierStrength, this.killingBoost, this._jux_kill
      );

      // Stage 3: 2-Field CIC Splat
      cicSplatTME2D(
        this.x, this.w, this._m, this._u, this.V_max, this.cellType, n, maxTypeIdx,
        this._qSecBase, this.chemokineSecretionScale, cfg.K_hyp, cfg.beta_hyp,
        G, L, cfg.K_m, this._rhoM, this._kappaC, this._sQ
      );
    } else {
      this._rhoM.fill(0.0);
      this._kappaC.fill(0.0);
      this._sQ.fill(0.0);
    }

    // Stage 3 (cont.): 2-Field Patankar-IMEX RB-GS PDE
    solvePdeTME2D(
      this.cGrid, this.qGrid, this._rhoM, this._gammaBath,
      this._kappaC, this._sQ, this._rhsC, this._rhsQ,
      cExtVal, cfg.q_ext, cfg.gamma_0, cfg.rho_seal,
      cfg.gamma_q_scale, alphaC, alphaQ, dtSub, cfg.lambda_q,
      cfg.M_pde, cfg.K_rb, G
    );

    var nNew = n;
    var kDiv = 0;

    if (n > 0) {
      var bound = L - cfg.r_eq;

      // Stage 4: Overdamped Barrier-Damped Position Substeps
      stepTMEPositions(
        this.x, this.w, this._F_mech, this._grad_drive, this.chi, this._rho_caf, this.cellType,
        n, maxTypeIdx, this._kappaMob, this._mechMob, this._isInfMask, this.cafBarrierStrength,
        dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
      );
      for (var subM = 1; subM < mMech; subM++) {
        this._x_sub.set(this._x_post.subarray(0, n * 2));
        buildCellList2D(
          this._x_sub, n, L, this._invHBin, this._nBinsX,
          this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
        );
        computeTMEForcesAndRho(
          this._x_sub, this._m, this.cellType, n, maxTypeIdx,
          this._isCafMask, this._isInfMask,
          this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
          cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this.cafRepExtra,
          this._F_mech, this._rho_loc, this._rho_caf
        );
        stepTMEPositions(
          this._x_sub, this.w, this._F_mech, this._grad_drive, this.chi, this._rho_caf, this.cellType,
          n, maxTypeIdx, this._kappaMob, this._mechMob, this._isInfMask, this.cafBarrierStrength,
          dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
        );
      }

      // Stage 5: Biomass, Debris & Slot Reuse Mitosis
      stepTMEBiomass(
        this.w, this.d, this.r_prol, this.r_death, this._jux_kill, this.cellType, n, maxTypeIdx,
        this._prolScale, this._deathScale, dtVal, cfg.eta_deb, cfg.lambda_clr,
        this._w_pre, this._d_next, this._r_prol_eff, this._r_death_eff
      );

      var W = this.weights.W;
      var strideH = W * 4;
      this.x.set(this._x_post.subarray(0, n * 2));
      this.z.set(this._z_next.subarray(0, n * 4));
      this.H.set(this._H_next.subarray(0, n * strideH));
      this.w.set(this._w_pre.subarray(0, n));
      this.d.set(this._d_next.subarray(0, n));

      // Identify vacant (completely cleared) slots & parents eligible for mitosis
      var nSurvivors = 0;
      var nParents = 0;
      var wDiv = cfg.w_div;
      for (var ic = 0; ic < n; ic++) {
        var mPost = clamp(this.w[ic] + this.d[ic], 0.0, 1.0);
        if (mPost >= 1e-3) {
          this._aliveIdx[nSurvivors++] = ic;
          if (this.w[ic] >= wDiv) {
            this._parentIdx[nParents++] = ic;
          }
        }
      }

      // First perform mitosis into vacant tail [n .. maxCells + recycled], keeping daughters compact
      var nVacant = this.maxCells - nSurvivors;
      if (nParents > 0) {
        _sortParentsDescByWeight(this._parentIdx, nParents, this.w);
        kDiv = nParents < nVacant ? nParents : nVacant;
        if (nParents > nVacant) {
          this.slotOverflowCount += (nParents - nVacant);
        }
      }

      // Compact surviving slots [0..nSurvivors-1] if any cells decayed below 1e-3
      // Note: compute daughter payloads BEFORE compacting so pIdx references remain exact
      if (kDiv > 0) {
        var dBase = n;
        // Temporarily place daughters starting at n (if n + kDiv <= maxCells) OR compact survivors first
        // To safely handle when n + kDiv > maxCells while nSurvivors + kDiv <= maxCells,
        // compute daughter coordinates/weights into scratch or compact survivors first with parent index map.
        var pDaughterX = new Float64Array(kDiv * 2);
        var pHalfW = new Float64Array(kDiv);
        for (var md = 0; md < kDiv; md++) {
          var pIdx = this._parentIdx[md];
          var p2 = pIdx * 2;
          var gdx = this._grad_drive[p2];
          var gdy = this._grad_drive[p2 + 1];
          var gNorm = Math.sqrt(gdx * gdx + gdy * gdy + 1e-16);
          var ux, uy;
          if (gNorm > 1e-6) {
            ux = gdx / gNorm;
            uy = gdy / gNorm;
          } else {
            var ang = 2.0 * Math.PI * pIdx * GOLDEN_ANGLE_INV;
            ux = Math.cos(ang);
            uy = Math.sin(ang);
          }
          pDaughterX[md * 2] = clamp(this.x[p2] + 0.015 * ux, -bound, bound);
          pDaughterX[md * 2 + 1] = clamp(this.x[p2 + 1] + 0.015 * uy, -bound, bound);
          var hw = 0.5 * this.w[pIdx];
          pHalfW[md] = hw;
          this.w[pIdx] = hw;
        }

        // Write daughters right after current n? Wait: if we compact dead slots first, we must copy daughter z/H/rates before overwriting parent slots!
        // Use simple temporary arrays for daughter z/H/rates when dead slots exist, or copy before compacting.
        var dZ = new Float64Array(kDiv * 4);
        var dH = new Float64Array(kDiv * strideH);
        var dCt = new Uint8Array(kDiv);
        var dV = new Float64Array(kDiv);
        var dRp = new Float64Array(kDiv);
        var dRd = new Float64Array(kDiv);
        var dChi = new Float64Array(kDiv);
        var dRk = new Float64Array(kDiv);
        var dRpEff = new Float64Array(kDiv);
        var dRdEff = new Float64Array(kDiv);

        for (var md2 = 0; md2 < kDiv; md2++) {
          var pi = this._parentIdx[md2];
          var pi4 = pi * 4, md4 = md2 * 4;
          dZ[md4] = this.z[pi4];
          dZ[md4 + 1] = this.z[pi4 + 1];
          dZ[md4 + 2] = this.z[pi4 + 2];
          dZ[md4 + 3] = this.z[pi4 + 3];
          var piH = pi * strideH, mdH = md2 * strideH;
          for (var kh = 0; kh < strideH; kh++) {
            dH[mdH + kh] = this.H[piH + kh];
          }
          dCt[md2] = this.cellType[pi];
          dV[md2] = this.V_max[pi];
          dRp[md2] = this.r_prol[pi];
          dRd[md2] = this.r_death[pi];
          dChi[md2] = this.chi[pi];
          dRk[md2] = this.r_kill[pi];
          dRpEff[md2] = this._r_prol_eff[pi];
          dRdEff[md2] = this._r_death_eff[pi];
        }

        // Compact surviving slots [0 .. nSurvivors-1]
        if (nSurvivors < n) {
          for (var s = 0; s < nSurvivors; s++) {
            var rIdx = this._aliveIdx[s];
            if (s !== rIdx) {
              this.x[s * 2] = this.x[rIdx * 2];
              this.x[s * 2 + 1] = this.x[rIdx * 2 + 1];
              this.z[s * 4] = this.z[rIdx * 4];
              this.z[s * 4 + 1] = this.z[rIdx * 4 + 1];
              this.z[s * 4 + 2] = this.z[rIdx * 4 + 2];
              this.z[s * 4 + 3] = this.z[rIdx * 4 + 3];
              var sH = s * strideH, rH = rIdx * strideH;
              for (var kh2 = 0; kh2 < strideH; kh2++) this.H[sH + kh2] = this.H[rH + kh2];
              this.w[s] = this.w[rIdx];
              this.d[s] = this.d[rIdx];
              this.cellType[s] = this.cellType[rIdx];
              this.V_max[s] = this.V_max[rIdx];
              this.r_prol[s] = this.r_prol[rIdx];
              this.r_death[s] = this.r_death[rIdx];
              this.chi[s] = this.chi[rIdx];
              this.r_kill[s] = this.r_kill[rIdx];
              this._r_prol_eff[s] = this._r_prol_eff[rIdx];
              this._r_death_eff[s] = this._r_death_eff[rIdx];
            }
          }
        }

        // Append daughters at [nSurvivors .. nSurvivors + kDiv - 1]
        for (var md3 = 0; md3 < kDiv; md3++) {
          var dst = nSurvivors + md3;
          this.x[dst * 2] = pDaughterX[md3 * 2];
          this.x[dst * 2 + 1] = pDaughterX[md3 * 2 + 1];
          this.z[dst * 4] = dZ[md3 * 4];
          this.z[dst * 4 + 1] = dZ[md3 * 4 + 1];
          this.z[dst * 4 + 2] = dZ[md3 * 4 + 2];
          this.z[dst * 4 + 3] = dZ[md3 * 4 + 3];
          var dstH = dst * strideH, srcH = md3 * strideH;
          for (var kh3 = 0; kh3 < strideH; kh3++) this.H[dstH + kh3] = dH[srcH + kh3];
          this.w[dst] = pHalfW[md3];
          this.d[dst] = 0.0;
          this.cellType[dst] = dCt[md3];
          this.V_max[dst] = dV[md3];
          this.r_prol[dst] = dRp[md3];
          this.r_death[dst] = dRd[md3];
          this.chi[dst] = dChi[md3];
          this.r_kill[dst] = dRk[md3];
          this._r_prol_eff[dst] = dRpEff[md3];
          this._r_death_eff[dst] = dRdEff[md3];
        }
        dBase = nSurvivors + kDiv;
        nNew = dBase;
      } else {
        if (nSurvivors < n) {
          for (var s2 = 0; s2 < nSurvivors; s2++) {
            var rIdx2 = this._aliveIdx[s2];
            if (s2 !== rIdx2) {
              this.x[s2 * 2] = this.x[rIdx2 * 2];
              this.x[s2 * 2 + 1] = this.x[rIdx2 * 2 + 1];
              this.z[s2 * 4] = this.z[rIdx2 * 4];
              this.z[s2 * 4 + 1] = this.z[rIdx2 * 4 + 1];
              this.z[s2 * 4 + 2] = this.z[rIdx2 * 4 + 2];
              this.z[s2 * 4 + 3] = this.z[rIdx2 * 4 + 3];
              var sH2 = s2 * strideH, rH2 = rIdx2 * strideH;
              for (var kh4 = 0; kh4 < strideH; kh4++) this.H[sH2 + kh4] = this.H[rH2 + kh4];
              this.w[s2] = this.w[rIdx2];
              this.d[s2] = this.d[rIdx2];
              this.cellType[s2] = this.cellType[rIdx2];
              this.V_max[s2] = this.V_max[rIdx2];
              this.r_prol[s2] = this.r_prol[rIdx2];
              this.r_death[s2] = this.r_death[rIdx2];
              this.chi[s2] = this.chi[rIdx2];
              this.r_kill[s2] = this.r_kill[rIdx2];
              this._r_prol_eff[s2] = this._r_prol_eff[rIdx2];
              this._r_death_eff[s2] = this._r_death_eff[rIdx2];
            }
          }
        }
        nNew = nSurvivors;
      }

      if (nNew < n) {
        this.x.fill(0.0, nNew * 2, n * 2);
        this.z.fill(0.0, nNew * 4, n * 4);
        this.H.fill(0.0, nNew * strideH, n * strideH);
        this.w.fill(0.0, nNew, n);
        this.d.fill(0.0, nNew, n);
        this.cellType.fill(0, nNew, n);
        this.V_max.fill(0.0, nNew, n);
        this.r_prol.fill(0.0, nNew, n);
        this.r_death.fill(0.0, nNew, n);
        this.chi.fill(0.0, nNew, n);
        this.r_kill.fill(0.0, nNew, n);
        this._r_prol_eff.fill(0.0, nNew, n);
        this._r_death_eff.fill(0.0, nNew, n);
      }
    }

    this.nActive = nNew;
    this.stepCount += 1;
    this.t += dtVal;

    var zMaxAbs = 0.0;
    var zLen = nNew * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var av = Math.abs(this.z[iz]);
      if (av > zMaxAbs) zMaxAbs = av;
    }

    return {
      nActive: nNew,
      nDivisions: kDiv,
      slotOverflowCount: this.slotOverflowCount,
      t: this.t,
      stepCount: this.stepCount,
      zMaxAbs: zMaxAbs,
      interventionActive: this.interventionActive
    };
  };

  ImmuneTMESimulator.prototype.computeObservables = function () {
    var n = this.nActive;
    var GG = this.G * this.G;
    var cSum = 0.0, qSum = 0.0, maxQ = -Infinity;
    for (var idx = 0; idx < GG; idx++) {
      var cv = this.cGrid[idx];
      var qv = this.qGrid[idx];
      cSum += cv;
      qSum += qv;
      if (qv > maxQ) maxQ = qv;
    }
    var meanC = GG > 0 ? cSum / GG : 0.0;
    var meanQ = GG > 0 ? qSum / GG : 0.0;
    if (GG === 0) maxQ = 0.0;

    var tumorBiomass = 0.0;
    var tumorCount = 0;
    var tcellCount = 0;
    var macrophageCount = 0;
    var cafCount = 0;
    var tcellInCore = 0;
    var tcellRadSum = 0.0;
    var rCore = this.R_core;

    for (var i = 0; i < n; i++) {
      var wi = this.w[i];
      if (wi >= 1e-3) {
        var ct = this.cellType[i];
        if (ct === CELL_TYPES.TUMOR) {
          tumorBiomass += wi;
          tumorCount++;
        } else if (ct === CELL_TYPES.CD8_TCELL) {
          tcellCount++;
          var rx = this.x[i * 2];
          var ry = this.x[i * 2 + 1];
          var r = Math.sqrt(rx * rx + ry * ry);
          tcellRadSum += r;
          if (r <= rCore) tcellInCore++;
        } else if (ct === CELL_TYPES.MACROPHAGE) {
          macrophageCount++;
        } else if (ct === CELL_TYPES.CAF) {
          cafCount++;
        }
      }
    }

    var tumorSurvival = this.initialTumorBiomass > 1e-12
      ? tumorBiomass / this.initialTumorBiomass
      : 0.0;
    var coreTcellInfiltration = tcellCount > 0 ? tcellInCore / tcellCount : 0.0;
    var meanTcellRadius = tcellCount > 0 ? tcellRadSum / tcellCount : 0.0;
    var marginTcellFraction = tcellCount > 0 ? 1.0 - coreTcellInfiltration : 0.0;

    return {
      nActive: n,
      tumorBiomass: tumorBiomass,
      tumorSurvival: tumorSurvival,
      tumorCount: tumorCount,
      tcellCount: tcellCount,
      macrophageCount: macrophageCount,
      cafCount: cafCount,
      coreTcellInfiltration: coreTcellInfiltration,
      meanTcellRadius: meanTcellRadius,
      marginTcellFraction: marginTcellFraction,
      meanC: meanC,
      meanQ: meanQ,
      maxQ: maxQ
    };
  };

  ImmuneTMESimulator.prototype.computeDiagnostics = function () {
    var n = this.nActive;
    var GG = this.G * this.G;
    var tol = 1e-6;

    var nonfiniteCount = 0;
    var negVmaxCount = 0, vFinCount = 0;
    var negRpCount = 0, rpFinCount = 0;
    var negRdCount = 0, rdFinCount = 0;

    for (var i = 0; i < n; i++) {
      var vm = this.V_max[i];
      if (Number.isFinite(vm)) { vFinCount++; if (vm < 0.0) negVmaxCount++; }
      else nonfiniteCount++;

      var rp = this._r_prol_eff[i];
      if (Number.isFinite(rp)) { rpFinCount++; if (rp < 0.0) negRpCount++; }
      else nonfiniteCount++;

      var rd = this._r_death_eff[i];
      if (Number.isFinite(rd)) { rdFinCount++; if (rd < 0.0) negRdCount++; }
      else nonfiniteCount++;
    }

    var cMin = Infinity, cMax = -Infinity, cFinCount = 0;
    var qMin = Infinity, qMax = -Infinity, qFinCount = 0;
    for (var idx = 0; idx < GG; idx++) {
      var cv = this.cGrid[idx];
      if (Number.isFinite(cv)) {
        cFinCount++;
        if (cv < cMin) cMin = cv;
        if (cv > cMax) cMax = cv;
      } else nonfiniteCount++;

      var qv = this.qGrid[idx];
      if (Number.isFinite(qv)) {
        qFinCount++;
        if (qv < qMin) qMin = qv;
        if (qv > qMax) qMax = qv;
      } else nonfiniteCount++;
    }

    if (cFinCount === 0) { cMin = 0.0; cMax = 0.0; }
    if (qFinCount === 0) { qMin = 0.0; qMax = 0.0; }

    var totalElems = 3 * n + 2 * GG;
    var nonfiniteViolation = totalElems > 0 ? nonfiniteCount / totalElems : 0.0;
    var cMaxBound = Math.max(this.lastCExt, this.prevCMax);
    if (!Number.isFinite(cMaxBound)) {
      nonfiniteViolation = Math.max(nonfiniteViolation, 1.0);
    }

    var negVmaxFrac = vFinCount > 0 ? negVmaxCount / vFinCount : 0.0;
    var negRateFrac =
      (rpFinCount > 0 ? negRpCount / rpFinCount : 0.0) +
      (rdFinCount > 0 ? negRdCount / rdFinCount : 0.0);

    var nutrientExcess = (cFinCount > 0 && Number.isFinite(cMaxBound))
      ? relativeOrAbsExcess(cMax, cMaxBound, tol)
      : 0.0;
    var positivityViolation = Math.max(0.0, -cMin, -qMin);

    var R_cons =
      nonfiniteViolation +
      negVmaxFrac +
      negRateFrac +
      nutrientExcess +
      positivityViolation;

    var zMaxAbs = 0.0;
    var zLen = n * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var zv = this.z[iz];
      if (!Number.isFinite(zv)) { zMaxAbs = Infinity; break; }
      var av = Math.abs(zv);
      if (av > zMaxAbs) zMaxAbs = av;
    }

    return {
      cMin: cMin,
      cMax: cMax,
      qMin: qMin,
      qMax: qMax,
      cMaxBound: cMaxBound,
      zMaxAbs: zMaxAbs,
      B_z: this.weights.B_z,
      R_cons: R_cons
    };
  };

  // ============================================================================
  // Mode 3: Spheroid3DSimulator (True 3D FCC + 27-Bin Cell-List + Trilinear CIC)
  // ============================================================================

  function pack3DSpheroid(nCells, radius, rEq, seed, jitterFrac) {
    if (nCells !== null && nCells !== undefined && nCells <= 0) {
      return new Float64Array(0);
    }
    if (nCells === 1) {
      return new Float64Array([0.0, 0.0, 0.0]);
    }

    var rad = Number(radius);
    var vol = (4.0 / 3.0) * Math.PI * (rad * rad * rad);
    var aFcc;
    if (nCells === null || nCells === undefined) {
      aFcc = Math.SQRT2 * rEq;
    } else {
      var rhoEff = nCells / Math.max(vol, 1e-12);
      aFcc = Math.cbrt(4.0 / Math.max(rhoEff, 1e-12));
    }

    var rSearch = (nCells === null || nCells === undefined) ? rad : (rad * 1.15 + aFcc);
    var rBound = rSearch + 1.5 * aFcc;
    var mMin = Math.floor(-rBound / aFcc) - 1;
    var mMax = Math.ceil(rBound / aFcc) + 1;

    var candX = [];
    var candY = [];
    var candZ = [];
    var candR2 = [];
    var halfA = 0.5 * aFcc;
    var shift = 0.25 * aFcc;
    var offX = [0.0, 0.0, halfA, halfA];
    var offY = [0.0, halfA, 0.0, halfA];
    var offZ = [0.0, halfA, halfA, 0.0];

    for (var ix = mMin; ix <= mMax; ix++) {
      var bx = ix * aFcc - shift;
      for (var iy = mMin; iy <= mMax; iy++) {
        var by = iy * aFcc - shift;
        for (var iz = mMin; iz <= mMax; iz++) {
          var bz = iz * aFcc - shift;
          for (var f = 0; f < 4; f++) {
            var px = bx + offX[f];
            var py = by + offY[f];
            var pz = bz + offZ[f];
            var r2 = px * px + py * py + pz * pz;
            if (nCells === null || nCells === undefined) {
              if (r2 <= rad * rad) {
                candX.push(px); candY.push(py); candZ.push(pz); candR2.push(r2);
              }
            } else {
              candX.push(px); candY.push(py); candZ.push(pz); candR2.push(r2);
            }
          }
        }
      }
    }

    var nOut;
    var pts;
    if (nCells === null || nCells === undefined) {
      nOut = candX.length;
      if (nOut === 0) return new Float64Array([0.0, 0.0, 0.0]);
      pts = new Float64Array(nOut * 3);
      for (var i = 0; i < nOut; i++) {
        pts[i * 3] = candX[i];
        pts[i * 3 + 1] = candY[i];
        pts[i * 3 + 2] = candZ[i];
      }
    } else {
      nOut = Math.min(nCells, candX.length);
      var indices = new Int32Array(candX.length);
      for (var ii = 0; ii < candX.length; ii++) indices[ii] = ii;
      indices.sort(function (a, b) { return candR2[a] - candR2[b]; });
      pts = new Float64Array(nOut * 3);
      for (var k = 0; k < nOut; k++) {
        var idx = indices[k];
        pts[k * 3] = candX[idx];
        pts[k * 3 + 1] = candY[idx];
        pts[k * 3 + 2] = candZ[idx];
      }
    }

    if (nOut > 1 && rad > 0.0 && jitterFrac > 0.0) {
      var rand = createMulberry32(seed);
      var randn = createNormalSampler(rand);

      // Random 3x3 orthogonal rotation via Gram-Schmidt + positive determinant
      var r0 = [randn(), randn(), randn()];
      var n0 = Math.sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]) || 1.0;
      r0[0] /= n0; r0[1] /= n0; r0[2] /= n0;

      var r1 = [randn(), randn(), randn()];
      var dot01 = r1[0] * r0[0] + r1[1] * r0[1] + r1[2] * r0[2];
      r1[0] -= dot01 * r0[0]; r1[1] -= dot01 * r0[1]; r1[2] -= dot01 * r0[2];
      var n1 = Math.sqrt(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]) || 1.0;
      r1[0] /= n1; r1[1] /= n1; r1[2] /= n1;

      // Cross product guarantees right-handed det = +1
      var r2 = [
        r0[1] * r1[2] - r0[2] * r1[1],
        r0[2] * r1[0] - r0[0] * r1[2],
        r0[0] * r1[1] - r0[1] * r1[0]
      ];

      var sigma = jitterFrac * rEq;
      var meanX = 0.0, meanY = 0.0, meanZ = 0.0;
      for (var p = 0; p < nOut; p++) {
        var o = p * 3;
        var vx = pts[o], vy = pts[o + 1], vz = pts[o + 2];
        var rx = r0[0] * vx + r1[0] * vy + r2[0] * vz + sigma * randn();
        var ry = r0[1] * vx + r1[1] * vy + r2[1] * vz + sigma * randn();
        var rz = r0[2] * vx + r1[2] * vy + r2[2] * vz + sigma * randn();
        pts[o] = rx;
        pts[o + 1] = ry;
        pts[o + 2] = rz;
        meanX += rx;
        meanY += ry;
        meanZ += rz;
      }
      meanX /= nOut;
      meanY /= nOut;
      meanZ /= nOut;
      for (var p2 = 0; p2 < nOut; p2++) {
        var o2 = p2 * 3;
        pts[o2] -= meanX;
        pts[o2 + 1] -= meanY;
        pts[o2 + 2] -= meanZ;
      }
    }

    return pts;
  }

  function buildCellList3D(x, n, L, invHBin, nBinsX, cellBin, binCounts, binOffsets, binCursor, sortedIdx) {
    var nBins = nBinsX * nBinsX * nBinsX;
    for (var b = 0; b < nBins; b++) {
      binCounts[b] = 0;
      binCursor[b] = 0;
    }

    for (var i = 0; i < n; i++) {
      var o = i * 3;
      var bx = Math.floor((x[o] + L) * invHBin) | 0;
      var by = Math.floor((x[o + 1] + L) * invHBin) | 0;
      var bz = Math.floor((x[o + 2] + L) * invHBin) | 0;
      if (bx < 0) bx = 0;
      else if (bx >= nBinsX) bx = nBinsX - 1;
      if (by < 0) by = 0;
      else if (by >= nBinsX) by = nBinsX - 1;
      if (bz < 0) bz = 0;
      else if (bz >= nBinsX) bz = nBinsX - 1;
      var bin = (bx * nBinsX + by) * nBinsX + bz;
      cellBin[i] = bin;
      binCounts[bin] += 1;
    }

    var acc = 0;
    binOffsets[0] = 0;
    for (var b2 = 0; b2 < nBins; b2++) {
      acc += binCounts[b2];
      binOffsets[b2 + 1] = acc;
    }

    for (var i2 = 0; i2 < n; i2++) {
      var bin2 = cellBin[i2];
      var pos = binOffsets[bin2] + binCursor[bin2];
      binCursor[bin2] += 1;
      sortedIdx[pos] = i2;
    }
  }

  function computeForcesAndRhoLoc3D(
    x, m, n, nBinsX, cellBin, binOffsets, sortedIdx,
    rEq, rCut, kRep, kAdh, FMech, rhoLoc
  ) {
    var invREq = 1.0 / rEq;
    var invRCut = 1.0 / rCut;
    var halfBand = 0.5 * (rCut - rEq);
    var adhScale = kAdh / (halfBand * halfBand);
    var inv12 = 1.0 / 12.0;
    var nPlane = nBinsX * nBinsX;

    for (var i = 0; i < n; i++) {
      var o = i * 3;
      var xi = x[o];
      var yi = x[o + 1];
      var zi = x[o + 2];
      var mi = m[i];

      var b = cellBin[i];
      var bx = (b / nPlane) | 0;
      var rem = b - bx * nPlane;
      var by = (rem / nBinsX) | 0;
      var bz = rem - by * nBinsX;

      var fx = 0.0, fy = 0.0, fz = 0.0;
      var rhoAcc = 0.0;

      var bxLo = bx > 0 ? bx - 1 : 0;
      var bxHi = bx + 1 < nBinsX ? bx + 1 : nBinsX - 1;
      var byLo = by > 0 ? by - 1 : 0;
      var byHi = by + 1 < nBinsX ? by + 1 : nBinsX - 1;
      var bzLo = bz > 0 ? bz - 1 : 0;
      var bzHi = bz + 1 < nBinsX ? bz + 1 : nBinsX - 1;

      for (var nbx = bxLo; nbx <= bxHi; nbx++) {
        var planeOff = nbx * nPlane;
        for (var nby = byLo; nby <= byHi; nby++) {
          var rowOff = planeOff + nby * nBinsX;
          for (var nbz = bzLo; nbz <= bzHi; nbz++) {
            var nb = rowOff + nbz;
            var start = binOffsets[nb];
            var end = binOffsets[nb + 1];
            for (var p = start; p < end; p++) {
              var j = sortedIdx[p];
              if (j === i) continue;
              var oj = j * 3;
              var dx = xi - x[oj];
              var dy = yi - x[oj + 1];
              var dz = zi - x[oj + 2];
              var r = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-16) + 1e-8;
              if (r < rCut) {
                var mj = m[j];
                var fMag = r < rEq
                  ? kRep * (1.0 - r * invREq)
                  : -adhScale * (r - rEq) * (rCut - r);
                var scale = (mi * mj * fMag) / r;
                fx += scale * dx;
                fy += scale * dy;
                fz += scale * dz;
                var tRho = 1.0 - r * invRCut;
                rhoAcc += mj * tRho * tRho;
              }
            }
          }
        }
      }

      FMech[o] = fx;
      FMech[o + 1] = fy;
      FMech[o + 2] = fz;
      rhoLoc[i] = rhoAcc * inv12;
    }
  }

  function computeGridGrad3D(field, G, dxGrid, gradX, gradY, gradZ) {
    var invDx = 1.0 / dxGrid;
    var inv2Dx = 0.5 * invDx;
    var GG = G * G;
    for (var i = 0; i < G; i++) {
      var pBase = i * GG;
      var pMinus = (i - 1) * GG;
      var pPlus = (i + 1) * GG;
      for (var j = 0; j < G; j++) {
        var rowBase = pBase + j * G;
        var rowMinusY = rowBase - G;
        var rowPlusY = rowBase + G;
        for (var k = 0; k < G; k++) {
          var idx = rowBase + k;
          if (i === 0) {
            gradX[idx] = (field[GG + j * G + k] - field[j * G + k]) * invDx;
          } else if (i === G - 1) {
            gradX[idx] = (field[rowBase + k] - field[pMinus + j * G + k]) * invDx;
          } else {
            gradX[idx] = (field[pPlus + j * G + k] - field[pMinus + j * G + k]) * inv2Dx;
          }

          if (j === 0) {
            gradY[idx] = (field[pBase + G + k] - field[pBase + k]) * invDx;
          } else if (j === G - 1) {
            gradY[idx] = (field[rowBase + k] - field[rowMinusY + k]) * invDx;
          } else {
            gradY[idx] = (field[rowPlusY + k] - field[rowMinusY + k]) * inv2Dx;
          }

          if (k === 0) {
            gradZ[idx] = (field[rowBase + 1] - field[rowBase]) * invDx;
          } else if (k === G - 1) {
            gradZ[idx] = (field[rowBase + G - 1] - field[rowBase + G - 2]) * invDx;
          } else {
            gradZ[idx] = (field[idx + 1] - field[idx - 1]) * inv2Dx;
          }
        }
      }
    }
  }

  function cicGatherStage1_3D(
    x, n, G, L, cGrid, pGrid, gradX, gradY, gradZ, rhoLoc, uOut, gradCOut
  ) {
    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var gMax = G - 1;
    var iMax = G - 2;
    var GG = G * G;

    for (var i = 0; i < n; i++) {
      var o3 = i * 3;
      var gx = (x[o3] + L) * invDx;
      var gy = (x[o3 + 1] + L) * invDx;
      var gz = (x[o3 + 2] + L) * invDx;
      if (gx < 0.0) gx = 0.0;
      else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0;
      else if (gy > gMax) gy = gMax;
      if (gz < 0.0) gz = 0.0;
      else if (gz > gMax) gz = gMax;

      var i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0; else if (i0 > iMax) i0 = iMax;
      var j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0; else if (j0 > iMax) j0 = iMax;
      var k0 = Math.floor(gz) | 0;
      if (k0 < 0) k0 = 0; else if (k0 > iMax) k0 = iMax;

      var fx = gx - i0;
      var fy = gy - j0;
      var fz = gz - k0;
      if (fx < 0.0) fx = 0.0; else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0; else if (fy > 1.0) fy = 1.0;
      if (fz < 0.0) fz = 0.0; else if (fz > 1.0) fz = 1.0;

      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var omz = 1.0 - fz;

      var a000 = omx * omy * omz;
      var a100 = fx * omy * omz;
      var a010 = omx * fy * omz;
      var a110 = fx * fy * omz;
      var a001 = omx * omy * fz;
      var a101 = fx * omy * fz;
      var a011 = omx * fy * fz;
      var a111 = fx * fy * fz;

      var p0 = i0 * GG + j0 * G + k0;
      var idx000 = p0;
      var idx100 = p0 + GG;
      var idx010 = p0 + G;
      var idx110 = p0 + GG + G;
      var idx001 = idx000 + 1;
      var idx101 = idx100 + 1;
      var idx011 = idx010 + 1;
      var idx111 = idx110 + 1;

      var cVal =
        a000 * cGrid[idx000] + a100 * cGrid[idx100] +
        a010 * cGrid[idx010] + a110 * cGrid[idx110] +
        a001 * cGrid[idx001] + a101 * cGrid[idx101] +
        a011 * cGrid[idx011] + a111 * cGrid[idx111];
      var pVal =
        a000 * pGrid[idx000] + a100 * pGrid[idx100] +
        a010 * pGrid[idx010] + a110 * pGrid[idx110] +
        a001 * pGrid[idx001] + a101 * pGrid[idx101] +
        a011 * pGrid[idx011] + a111 * pGrid[idx111];
      var gcX =
        a000 * gradX[idx000] + a100 * gradX[idx100] +
        a010 * gradX[idx010] + a110 * gradX[idx110] +
        a001 * gradX[idx001] + a101 * gradX[idx101] +
        a011 * gradX[idx011] + a111 * gradX[idx111];
      var gcY =
        a000 * gradY[idx000] + a100 * gradY[idx100] +
        a010 * gradY[idx010] + a110 * gradY[idx110] +
        a001 * gradY[idx001] + a101 * gradY[idx101] +
        a011 * gradY[idx011] + a111 * gradY[idx111];
      var gcZ =
        a000 * gradZ[idx000] + a100 * gradZ[idx100] +
        a010 * gradZ[idx010] + a110 * gradZ[idx110] +
        a001 * gradZ[idx001] + a101 * gradZ[idx101] +
        a011 * gradZ[idx011] + a111 * gradZ[idx111];

      gradCOut[o3] = gcX;
      gradCOut[o3 + 1] = gcY;
      gradCOut[o3 + 2] = gcZ;

      var o4 = i * 4;
      uOut[o4] = cVal;
      uOut[o4 + 1] = pVal;
      uOut[o4 + 2] = rhoLoc[i];
      uOut[o4 + 3] = Math.sqrt(gcX * gcX + gcY * gcY + gcZ * gcZ + 1e-16);
    }
  }

  function cicSplatFields3D(
    x, w, m, u, VMax, n, G, L, K_m, K_mp, V_pmax, uptakeScale3d,
    rhoM, kappaC, kappaP, sCNeg
  ) {
    var GGG = G * G * G;
    rhoM.fill(0.0, 0, GGG);
    kappaC.fill(0.0, 0, GGG);
    kappaP.fill(0.0, 0, GGG);
    sCNeg.fill(0.0, 0, GGG);

    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var invDx3 = invDx * invDx * invDx;
    var gMax = G - 1;
    var iMax = G - 2;
    var GG = G * G;

    for (var i = 0; i < n; i++) {
      var o3 = i * 3;
      var gx = (x[o3] + L) * invDx;
      var gy = (x[o3 + 1] + L) * invDx;
      var gz = (x[o3 + 2] + L) * invDx;
      if (gx < 0.0) gx = 0.0; else if (gx > gMax) gx = gMax;
      if (gy < 0.0) gy = 0.0; else if (gy > gMax) gy = gMax;
      if (gz < 0.0) gz = 0.0; else if (gz > gMax) gz = gMax;

      var i0 = Math.floor(gx) | 0;
      if (i0 < 0) i0 = 0; else if (i0 > iMax) i0 = iMax;
      var j0 = Math.floor(gy) | 0;
      if (j0 < 0) j0 = 0; else if (j0 > iMax) j0 = iMax;
      var k0 = Math.floor(gz) | 0;
      if (k0 < 0) k0 = 0; else if (k0 > iMax) k0 = iMax;

      var fx = gx - i0;
      var fy = gy - j0;
      var fz = gz - k0;
      if (fx < 0.0) fx = 0.0; else if (fx > 1.0) fx = 1.0;
      if (fy < 0.0) fy = 0.0; else if (fy > 1.0) fy = 1.0;
      if (fz < 0.0) fz = 0.0; else if (fz > 1.0) fz = 1.0;

      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var omz = 1.0 - fz;

      var a000 = omx * omy * omz * invDx3;
      var a100 = fx * omy * omz * invDx3;
      var a010 = omx * fy * omz * invDx3;
      var a110 = fx * fy * omz * invDx3;
      var a001 = omx * omy * fz * invDx3;
      var a101 = fx * omy * fz * invDx3;
      var a011 = omx * fy * fz * invDx3;
      var a111 = fx * fy * fz * invDx3;

      var p0 = i0 * GG + j0 * G + k0;
      var idx000 = p0;
      var idx100 = p0 + GG;
      var idx010 = p0 + G;
      var idx110 = p0 + GG + G;
      var idx001 = idx000 + 1;
      var idx101 = idx100 + 1;
      var idx011 = idx010 + 1;
      var idx111 = idx110 + 1;

      var mi = m[i];
      var wi = w[i];
      var o4 = i * 4;
      var ci = u[o4];
      if (ci < 0.0) ci = 0.0;
      var pi = u[o4 + 1];
      if (pi < 0.0) pi = 0.0;

      var vmaxI = VMax[i];
      var vPos = vmaxI > 0.0 ? vmaxI : 0.0;
      var vNeg = vmaxI < 0.0 ? -vmaxI : 0.0;
      var mmCDenom = K_m + ci;
      var kcI = uptakeScale3d * wi * (vPos / mmCDenom);
      var scNegI = uptakeScale3d * wi * (vNeg * ci / mmCDenom);
      var kpI = uptakeScale3d * wi * (V_pmax / (K_mp + pi));

      rhoM[idx000] += a000 * mi; rhoM[idx100] += a100 * mi;
      rhoM[idx010] += a010 * mi; rhoM[idx110] += a110 * mi;
      rhoM[idx001] += a001 * mi; rhoM[idx101] += a101 * mi;
      rhoM[idx011] += a011 * mi; rhoM[idx111] += a111 * mi;

      kappaC[idx000] += a000 * kcI; kappaC[idx100] += a100 * kcI;
      kappaC[idx010] += a010 * kcI; kappaC[idx110] += a110 * kcI;
      kappaC[idx001] += a001 * kcI; kappaC[idx101] += a101 * kcI;
      kappaC[idx011] += a011 * kcI; kappaC[idx111] += a111 * kcI;

      kappaP[idx000] += a000 * kpI; kappaP[idx100] += a100 * kpI;
      kappaP[idx010] += a010 * kpI; kappaP[idx110] += a110 * kpI;
      kappaP[idx001] += a001 * kpI; kappaP[idx101] += a101 * kpI;
      kappaP[idx011] += a011 * kpI; kappaP[idx111] += a111 * kpI;

      if (scNegI > 0.0) {
        sCNeg[idx000] += a000 * scNegI; sCNeg[idx100] += a100 * scNegI;
        sCNeg[idx010] += a010 * scNegI; sCNeg[idx110] += a110 * scNegI;
        sCNeg[idx001] += a001 * scNegI; sCNeg[idx101] += a101 * scNegI;
        sCNeg[idx011] += a011 * scNegI; sCNeg[idx111] += a111 * scNegI;
      }
    }

    for (var idx = 0; idx < GGG; idx++) {
      if (sCNeg[idx] > 20.0) sCNeg[idx] = 20.0;
    }
  }

  function solvePdePatankarRBGS3D(
    cGrid, pGrid, rhoM, gammaBath, kappaC, kappaP, sCNeg, rhsC, rhsP,
    cExt, pExt, gamma0, rhoSeal3d, alphaC, alphaP, dtSub, lambdaP, M_pde, K_rb, G
  ) {
    var GG = G * G;
    var GGG = GG * G;
    var invSeal = 1.0 / rhoSeal3d;
    for (var idx = 0; idx < GGG; idx++) {
      gammaBath[idx] = gamma0 * Math.exp(-rhoM[idx] * invSeal);
    }

    var pAllZero = pExt === 0.0;
    if (pAllZero) {
      for (var idx2 = 0; idx2 < GGG; idx2++) {
        if (pGrid[idx2] !== 0.0) {
          pAllZero = false;
          break;
        }
      }
    }

    var sixAc = 6.0 * alphaC;
    var sixAp = 6.0 * alphaP;
    var lastPlane = (G - 1) * GG;
    var lastRow = (G - 1) * G;

    for (var sub = 0; sub < M_pde; sub++) {
      // 6 Dirichlet boundary faces
      for (var j = 0; j < G; j++) {
        var rOff = j * G;
        for (var k = 0; k < G; k++) {
          cGrid[rOff + k] = cExt;
          cGrid[lastPlane + rOff + k] = cExt;
          if (!pAllZero) {
            pGrid[rOff + k] = pExt;
            pGrid[lastPlane + rOff + k] = pExt;
          }
        }
      }
      for (var i = 0; i < G; i++) {
        var pOff = i * GG;
        for (var k2 = 0; k2 < G; k2++) {
          cGrid[pOff + k2] = cExt;
          cGrid[pOff + lastRow + k2] = cExt;
          if (!pAllZero) {
            pGrid[pOff + k2] = pExt;
            pGrid[pOff + lastRow + k2] = pExt;
          }
        }
      }
      for (var i2 = 0; i2 < G; i2++) {
        var pOff2 = i2 * GG;
        for (var j2 = 0; j2 < G; j2++) {
          var rowOff = pOff2 + j2 * G;
          cGrid[rowOff] = cExt;
          cGrid[rowOff + G - 1] = cExt;
          if (!pAllZero) {
            pGrid[rowOff] = pExt;
            pGrid[rowOff + G - 1] = pExt;
          }
        }
      }

      // Interior RHS
      for (var ii = 1; ii < G - 1; ii++) {
        var pp = ii * GG;
        for (var jj = 1; jj < G - 1; jj++) {
          var rr = pp + jj * G;
          for (var kk = 1; kk < G - 1; kk++) {
            var id = rr + kk;
            var gb = gammaBath[id];
            var sn = sCNeg[id];
            rhsC[id] = cGrid[id] + dtSub * (gb * cExt + (sn > 0.0 ? sn : 0.0));
            if (!pAllZero) {
              rhsP[id] = pGrid[id] + dtSub * (gb * pExt);
            }
          }
        }
      }

      // K_rb 3D 7-point Red-Black Gauss-Seidel sweeps: (i + j + k) & 1 === parity
      for (var sweep = 0; sweep < K_rb; sweep++) {
        for (var parity = 0; parity < 2; parity++) {
          for (var ir = 1; ir < G - 1; ir++) {
            var pR = ir * GG;
            for (var jr = 1; jr < G - 1; jr++) {
              var rR = pR + jr * G;
              var kStart = (((ir + jr + 1) & 1) === parity) ? 1 : 2;
              for (var kr = kStart; kr < G - 1; kr += 2) {
                var idR = rR + kr;
                var gbR = gammaBath[idR];
                var nbrC =
                  cGrid[idR - GG] + cGrid[idR + GG] +
                  cGrid[idR - G] + cGrid[idR + G] +
                  cGrid[idR - 1] + cGrid[idR + 1];
                cGrid[idR] = (rhsC[idR] + alphaC * nbrC) / (1.0 + dtSub * (gbR + kappaC[idR]) + sixAc);
                if (!pAllZero) {
                  var nbrP =
                    pGrid[idR - GG] + pGrid[idR + GG] +
                    pGrid[idR - G] + pGrid[idR + G] +
                    pGrid[idR - 1] + pGrid[idR + 1];
                  pGrid[idR] = (rhsP[idR] + alphaP * nbrP) / (1.0 + dtSub * (gbR + kappaP[idR] + lambdaP) + sixAp);
                }
              }
            }
          }
        }
      }
    }
  }

  function stepPositionsOnly3D(x, w, FMech, gradC, chi, n, dtMech, muMech, epsG, bound, xOut) {
    var epsG2 = epsG * epsG;
    for (var i = 0; i < n; i++) {
      var o3 = i * 3;
      var gx = gradC[o3];
      var gy = gradC[o3 + 1];
      var gz = gradC[o3 + 2];
      var invGn = 1.0 / Math.sqrt(gx * gx + gy * gy + gz * gz + epsG2);
      var chemo = w[i] * chi[i];

      var nx = x[o3] + dtMech * (muMech * FMech[o3] + chemo * gx * invGn);
      var ny = x[o3 + 1] + dtMech * (muMech * FMech[o3 + 1] + chemo * gy * invGn);
      var nz = x[o3 + 2] + dtMech * (muMech * FMech[o3 + 2] + chemo * gz * invGn);
      if (nx < -bound) nx = -bound; else if (nx > bound) nx = bound;
      if (ny < -bound) ny = -bound; else if (ny > bound) ny = bound;
      if (nz < -bound) nz = -bound; else if (nz > bound) nz = bound;

      xOut[o3] = nx;
      xOut[o3 + 1] = ny;
      xOut[o3 + 2] = nz;
    }
  }

  function Spheroid3DSimulator(weightsBundleOrM3, options) {
    var opts = options || {};
    this.weights = prepareM3Weights(weightsBundleOrM3);
    this.cfg = Object.assign({}, SPHEROID_3D_DEFAULTS, opts.cfg || {});
    if (opts.mMech !== undefined) this.cfg.M_mech = opts.mMech | 0;

    this.G = opts.G !== undefined ? (opts.G | 0) : (this.cfg.G | 0);
    this.L = opts.L !== undefined ? Number(opts.L) : Number(this.cfg.L);
    this.defaultIntegrator = opts.integrator !== undefined ? String(opts.integrator) : 'exp_euler';
    this.maxCells = opts.maxCells !== undefined ? (opts.maxCells | 0) : 2500;
    if (this.maxCells < 1) throw new Error('maxCells must be >= 1');
    if (this.G < 3) throw new Error('Grid size G must be >= 3');
    if (this.defaultIntegrator !== 'euler' && this.defaultIntegrator !== 'exp_euler') {
      throw new Error('Unsupported default integrator: ' + this.defaultIntegrator);
    }

    this.h_eff = (2.0 / Math.sqrt(6.0)) * Number(this.cfg.r_eq);
    this.uptake_scale_3d = opts.uptake_scale_3d !== undefined ? Number(opts.uptake_scale_3d) : this.h_eff;
    this.rho_seal_3d = opts.rho_seal_3d !== undefined
      ? Number(opts.rho_seal_3d)
      : (Number(this.cfg.rho_seal) / this.h_eff);

    var maxCells = this.maxCells;
    var W = this.weights.W;
    var G = this.G;
    var GGG = G * G * G;

    this.x = new Float64Array(maxCells * 3);
    this.z = new Float64Array(maxCells * 4);
    this.H = new Float64Array(maxCells * W * 4);
    this.w = new Float64Array(maxCells);
    this.d = new Float64Array(maxCells);

    this.cGrid = new Float64Array(GGG);
    this.pGrid = new Float64Array(GGG);

    this._m = new Float64Array(maxCells);
    this._F_mech = new Float64Array(maxCells * 3);
    this._rho_loc = new Float64Array(maxCells);
    this._u = new Float64Array(maxCells * 4);
    this._grad_c = new Float64Array(maxCells * 3);
    this._z_next = new Float64Array(maxCells * 4);
    this._H_next = new Float64Array(maxCells * W * 4);
    this.V_max = new Float64Array(maxCells);
    this.r_prol = new Float64Array(maxCells);
    this.r_death = new Float64Array(maxCells);
    this.chi = new Float64Array(maxCells);
    this._x_sub = new Float64Array(maxCells * 3);
    this._x_post = new Float64Array(maxCells * 3);
    this._w_pre = new Float64Array(maxCells);
    this._d_next = new Float64Array(maxCells);
    this._parentIdx = new Int32Array(maxCells);

    this._outBuffers = {
      nCells: 0,
      z_next: this._z_next,
      H_next: this._H_next,
      V_max: this.V_max,
      r_prol: this.r_prol,
      r_death: this.r_death,
      chi: this.chi
    };

    this._hBin = Number(this.cfg.r_cut);
    this._invHBin = 1.0 / this._hBin;
    this._nBinsX = Math.max(1, Math.ceil((2.0 * this.L) / this._hBin));
    var nBins = this._nBinsX * this._nBinsX * this._nBinsX;
    this._cellBin = new Int32Array(maxCells);
    this._sortedIdx = new Int32Array(maxCells);
    this._binCounts = new Int32Array(nBins);
    this._binOffsets = new Int32Array(nBins + 1);
    this._binCursor = new Int32Array(nBins);

    this._gradX = new Float64Array(GGG);
    this._gradY = new Float64Array(GGG);
    this._gradZ = new Float64Array(GGG);
    this._rhoM = new Float64Array(GGG);
    this._gammaBath = new Float64Array(GGG);
    this._kappaC = new Float64Array(GGG);
    this._kappaP = new Float64Array(GGG);
    this._sCNeg = new Float64Array(GGG);
    this._rhsC = new Float64Array(GGG);
    this._rhsP = new Float64Array(GGG);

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

  Spheroid3DSimulator.prototype.initSpheroid = function (nCells, radius, seed, cExt, pExt) {
    var n = nCells === undefined ? 900 : (nCells | 0);
    var rad = radius === undefined ? 0.20 : Number(radius);
    var sd = seed === undefined ? 0 : (seed | 0);
    var c0 = cExt === undefined ? 0.80 : Number(cExt);
    var p0 = pExt === undefined ? 0.0 : Number(pExt);

    if (n < 0 || n > this.maxCells) {
      throw new Error('nCells (' + n + ') out of range [0, ' + this.maxCells + ']');
    }

    var cfg = this.cfg;
    var L = this.L;
    var G = this.G;
    var W = this.weights.W;
    var bound = L - cfg.r_eq;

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

    var pts = pack3DSpheroid(n, rad, cfg.r_eq, sd, 0.015);
    var actualN = (pts.length / 3) | 0;

    this.nActive = actualN;
    this.t = 0.0;
    this.stepCount = 0;
    this.slotOverflowCount = 0;
    this.lastCExt = c0;
    this.lastPExt = p0;
    this.prevCMax = c0;
    this.prevPMax = p0;

    if (actualN > 0) {
      for (var i = 0; i < actualN; i++) {
        var o = i * 3;
        this.x[o] = clamp(pts[o], -bound, bound);
        this.x[o + 1] = clamp(pts[o + 1], -bound, bound);
        this.x[o + 2] = clamp(pts[o + 2], -bound, bound);
        this.w[i] = 0.65;
        this.d[i] = 0.0;
        this._m[i] = 0.65;
      }

      buildCellList3D(
        this.x, actualN, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeForcesAndRhoLoc3D(
        this.x, this._m, actualN, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
      );
      var dxGrid = (2.0 * L) / (G - 1);
      computeGridGrad3D(this.cGrid, G, dxGrid, this._gradX, this._gradY, this._gradZ);
      cicGatherStage1_3D(
        this.x, actualN, G, L, this.cGrid, this.pGrid,
        this._gradX, this._gradY, this._gradZ, this._rho_loc, this._u, this._grad_c
      );

      var strideH = W * 4;
      for (var ih = 0; ih < actualN; ih++) {
        var uOff = ih * 4;
        var u0 = this._u[uOff];
        var u1 = this._u[uOff + 1];
        var u2 = this._u[uOff + 2];
        var u3 = this._u[uOff + 3];
        var hBase = ih * strideH;
        for (var tau = 0; tau < W; tau++) {
          var hOff = hBase + tau * 4;
          this.H[hOff] = u0;
          this.H[hOff + 1] = u1;
          this.H[hOff + 2] = u2;
          this.H[hOff + 3] = u3;
        }
      }

      this._outBuffers.nCells = actualN;
      m3ForwardStep(this._u, this.z, this.H, 0.0, this.weights, this.defaultIntegrator, this._outBuffers);
    }

    return this;
  };

  Spheroid3DSimulator.prototype.step = function (cExt, pExt, options) {
    var cExtVal = cExt === undefined ? 0.80 : Number(cExt);
    var pExtVal = pExt === undefined ? 0.0 : Number(pExt);
    var opts = options || {};
    var mMech = opts.mMech !== undefined ? (opts.mMech | 0) : (this.cfg.M_mech | 0);
    var integrator = opts.integrator !== undefined ? String(opts.integrator) : this.defaultIntegrator;
    var dtVal = opts.dt !== undefined ? Number(opts.dt) : Number(this.cfg.dt);

    if (mMech < 1) throw new Error('mMech must be >= 1');
    if (integrator !== 'euler' && integrator !== 'exp_euler') {
      throw new Error("Unsupported integrator: " + integrator + "; expected 'euler' or 'exp_euler'.");
    }

    var cfg = this.cfg;
    var G = this.G;
    var L = this.L;
    var GGG = G * G * G;
    var n = this.nActive;
    var dxGrid = (2.0 * L) / (G - 1);
    var dtSub = dtVal / cfg.M_pde;
    var alphaC = cfg.D_c * dtSub / (dxGrid * dxGrid);
    var alphaP = cfg.D_p * dtSub / (dxGrid * dxGrid);

    var preCMax = -Infinity;
    var prePMax = -Infinity;
    for (var idx = 0; idx < GGG; idx++) {
      var cv = this.cGrid[idx];
      var pv = this.pGrid[idx];
      if (cv > preCMax) preCMax = cv;
      if (pv > prePMax) prePMax = pv;
    }
    this.prevCMax = preCMax;
    this.prevPMax = prePMax;
    this.lastCExt = cExtVal;
    this.lastPExt = pExtVal;

    if (n > 0) {
      for (var i = 0; i < n; i++) {
        this._m[i] = clamp(this.w[i] + this.d[i], 0.0, 1.0);
      }

      buildCellList3D(
        this.x, n, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeForcesAndRhoLoc3D(
        this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
      );
      computeGridGrad3D(this.cGrid, G, dxGrid, this._gradX, this._gradY, this._gradZ);
      cicGatherStage1_3D(
        this.x, n, G, L, this.cGrid, this.pGrid,
        this._gradX, this._gradY, this._gradZ, this._rho_loc, this._u, this._grad_c
      );

      this._outBuffers.nCells = n;
      m3ForwardStep(this._u, this.z, this.H, dtVal, this.weights, integrator, this._outBuffers);

      cicSplatFields3D(
        this.x, this.w, this._m, this._u, this.V_max,
        n, G, L, cfg.K_m, cfg.K_mp, cfg.V_pmax, this.uptake_scale_3d,
        this._rhoM, this._kappaC, this._kappaP, this._sCNeg
      );
    } else {
      this._rhoM.fill(0.0);
      this._kappaC.fill(0.0);
      this._kappaP.fill(0.0);
      this._sCNeg.fill(0.0);
    }

    solvePdePatankarRBGS3D(
      this.cGrid, this.pGrid, this._rhoM, this._gammaBath,
      this._kappaC, this._kappaP, this._sCNeg, this._rhsC, this._rhsP,
      cExtVal, pExtVal, cfg.gamma_0, this.rho_seal_3d,
      alphaC, alphaP, dtSub, cfg.lambda_p, cfg.M_pde, cfg.K_rb, G
    );

    var nNew = n;
    var kDiv = 0;

    if (n > 0) {
      var bound = L - cfg.r_eq;
      var dtMech = dtVal / mMech;

      stepPositionsOnly3D(
        this.x, this.w, this._F_mech, this._grad_c, this.chi,
        n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
      );
      for (var subM = 1; subM < mMech; subM++) {
        this._x_sub.set(this._x_post.subarray(0, n * 3));
        buildCellList3D(
          this._x_sub, n, L, this._invHBin, this._nBinsX,
          this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
        );
        computeForcesAndRhoLoc3D(
          this._x_sub, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
          cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
        );
        stepPositionsOnly3D(
          this._x_sub, this.w, this._F_mech, this._grad_c, this.chi,
          n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
        );
      }

      stepBiomassAndDebrisOnly(
        this.w, this.d, this.r_prol, this.r_death,
        n, dtVal, cfg.eta_deb, cfg.lambda_clr, this._w_pre, this._d_next
      );

      var W = this.weights.W;
      var strideH = W * 4;
      this.x.set(this._x_post.subarray(0, n * 3));
      this.z.set(this._z_next.subarray(0, n * 4));
      this.H.set(this._H_next.subarray(0, n * strideH));
      this.w.set(this._w_pre.subarray(0, n));
      this.d.set(this._d_next.subarray(0, n));

      var nParents = 0;
      var wDiv = cfg.w_div;
      for (var ip = 0; ip < n; ip++) {
        if (this.w[ip] >= wDiv) {
          this._parentIdx[nParents++] = ip;
        }
      }

      if (nParents > 0) {
        _sortParentsDescByWeight(this._parentIdx, nParents, this.w);
        var nVacant = this.maxCells - n;
        kDiv = nParents < nVacant ? nParents : nVacant;
        if (nParents > nVacant) {
          this.slotOverflowCount += (nParents - nVacant);
        }

        for (var mIdx = 0; mIdx < kDiv; mIdx++) {
          var pIdx = this._parentIdx[mIdx];
          var dIdx = n + mIdx;

          var p3 = pIdx * 3;
          var d3 = dIdx * 3;
          var gcx = this._grad_c[p3];
          var gcy = this._grad_c[p3 + 1];
          var gcz = this._grad_c[p3 + 2];
          var gNorm = Math.sqrt(gcx * gcx + gcy * gcy + gcz * gcz + 1e-16);
          var ux, uy, uz;
          if (gNorm > 1e-6) {
            ux = gcx / gNorm;
            uy = gcy / gNorm;
            uz = gcz / gNorm;
          } else {
            var phiU = 2.0 * Math.PI * pIdx * GOLDEN_ANGLE_INV;
            var fracZ = (pIdx * PLASTIC_RATIO_INV) % 1.0;
            uz = 1.0 - 2.0 * fracZ;
            var rXY = Math.sqrt(Math.max(0.0, 1.0 - uz * uz));
            ux = rXY * Math.cos(phiU);
            uy = rXY * Math.sin(phiU);
          }

          this.x[d3] = clamp(this.x[p3] + 0.015 * ux, -bound, bound);
          this.x[d3 + 1] = clamp(this.x[p3 + 1] + 0.015 * uy, -bound, bound);
          this.x[d3 + 2] = clamp(this.x[p3 + 2] + 0.015 * uz, -bound, bound);

          var halfW = 0.5 * this.w[pIdx];
          this.w[pIdx] = halfW;
          this.w[dIdx] = halfW;
          this.d[dIdx] = 0.0;

          var p4 = pIdx * 4;
          var d4 = dIdx * 4;
          this.z[d4] = this.z[p4];
          this.z[d4 + 1] = this.z[p4 + 1];
          this.z[d4 + 2] = this.z[p4 + 2];
          this.z[d4 + 3] = this.z[p4 + 3];

          var pH = pIdx * strideH;
          var dH = dIdx * strideH;
          for (var kh = 0; kh < strideH; kh++) {
            this.H[dH + kh] = this.H[pH + kh];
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

    var zMaxAbs = 0.0;
    var zLen = nNew * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var av = Math.abs(this.z[iz]);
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
  };

  Spheroid3DSimulator.prototype.computeObservables = function () {
    var n = this.nActive;
    if (n === 0) {
      return {
        nActive: 0, nProl: 0, nQuiesc: 0, nNecr: 0,
        M_alive: 0.0, M_necr: 0.0, M_tot: 0.0,
        R_eff_3d: 0.0, phi_3d: 0.0, eta_3d: 0.0,
        r_mean_prol: 0.0, r_mean_quiesc: 0.0, r_mean_necr: 0.0,
        three_layer_ordered: false,
        comX: 0.0, comY: 0.0, comZ: 0.0
      };
    }

    var betaObs = this.cfg.beta_obs;
    var rEq = this.cfg.r_eq;

    var nProl = 0, nQuiesc = 0, nNecr = 0;
    var sumProl = 0.0, sumQuiesc = 0.0, sumNecr = 0.0, mTot = 0.0;
    var mx = 0.0, my = 0.0, mz = 0.0;

    for (var i = 0; i < n; i++) {
      var wi = this.w[i];
      var di = this.d[i];
      var mi = clamp(wi + di, 0.0, 1.0);
      var rp = this.r_prol[i];
      var rd = this.r_death[i];

      var aliveHard = wi > 0.15;
      if (!aliveHard) {
        nNecr++;
      } else if (rp - rd > 0.08) {
        nProl++;
      } else {
        nQuiesc++;
      }

      var a = aliveHard ? 1.0 : 0.0;
      var p = a * sigmoid(betaObs * (rp - rd - 0.08));
      var q = a - p;

      sumProl += p * mi;
      sumQuiesc += q * mi;
      sumNecr += (1.0 - a) * mi;
      mTot += mi;

      var o3 = i * 3;
      mx += mi * this.x[o3];
      my += mi * this.x[o3 + 1];
      mz += mi * this.x[o3 + 2];
    }

    var mAlive = sumProl + sumQuiesc;
    if (mTot < 1e-6) {
      return {
        nActive: 0, nProl: 0, nQuiesc: 0, nNecr: 0,
        M_alive: 0.0, M_necr: 0.0, M_tot: 0.0,
        R_eff_3d: 0.0, phi_3d: 0.0, eta_3d: 0.0,
        r_mean_prol: 0.0, r_mean_quiesc: 0.0, r_mean_necr: 0.0,
        three_layer_ordered: false,
        comX: 0.0, comY: 0.0, comZ: 0.0
      };
    }

    var denomTot = mTot + 1e-8;
    var comX = mx / denomTot;
    var comY = my / denomTot;
    var comZ = mz / denomTot;

    var mR2 = 0.0;
    var rProlAcc = 0.0;
    var rQuiescAcc = 0.0;
    var rNecrAcc = 0.0;

    for (var i2 = 0; i2 < n; i2++) {
      var wi2 = this.w[i2];
      var mi2 = clamp(wi2 + this.d[i2], 0.0, 1.0);
      var rp2 = this.r_prol[i2];
      var rd2 = this.r_death[i2];

      var a2 = wi2 > 0.15 ? 1.0 : 0.0;
      var p2 = a2 * sigmoid(betaObs * (rp2 - rd2 - 0.08));
      var q2 = a2 - p2;

      var o3b = i2 * 3;
      var dx = this.x[o3b] - comX;
      var dy = this.x[o3b + 1] - comY;
      var dz = this.x[o3b + 2] - comZ;
      var r2 = dx * dx + dy * dy + dz * dz + 1e-10;
      var r = Math.sqrt(r2);

      mR2 += mi2 * r2;
      rProlAcc += (p2 * mi2) * r;
      rQuiescAcc += (q2 * mi2) * r;
      rNecrAcc += ((1.0 - a2) * mi2) * r;
    }

    var halfReq = 0.5 * rEq;
    var R_eff_3d = Math.sqrt((5.0 / 3.0) * mR2 / denomTot + halfReq * halfReq);
    var phi_3d = Math.cbrt(Math.max(0.0, sumQuiesc + sumNecr) / denomTot);
    var eta_3d = Math.cbrt(Math.max(0.0, sumNecr) / denomTot);

    var r_mean_prol = sumProl > 1e-6 ? rProlAcc / Math.max(sumProl, 1e-8) : 0.0;
    var r_mean_quiesc = sumQuiesc > 1e-6 ? rQuiescAcc / Math.max(sumQuiesc, 1e-8) : 0.0;
    var r_mean_necr = sumNecr > 1e-6 ? rNecrAcc / Math.max(sumNecr, 1e-8) : 0.0;
    var three_layer_ordered =
      sumProl > 1e-3 &&
      sumQuiesc > 1e-3 &&
      sumNecr > 1e-3 &&
      r_mean_prol > r_mean_quiesc &&
      r_mean_quiesc > r_mean_necr;

    return {
      nActive: n,
      nProl: nProl,
      nQuiesc: nQuiesc,
      nNecr: nNecr,
      M_alive: mAlive,
      M_necr: sumNecr,
      M_tot: mTot,
      R_eff_3d: R_eff_3d,
      phi_3d: phi_3d,
      eta_3d: eta_3d,
      r_mean_prol: r_mean_prol,
      r_mean_quiesc: r_mean_quiesc,
      r_mean_necr: r_mean_necr,
      three_layer_ordered: three_layer_ordered,
      comX: comX,
      comY: comY,
      comZ: comZ
    };
  };

  Spheroid3DSimulator.prototype.computeDiagnostics = function () {
    var n = this.nActive;
    var GGG = this.G * this.G * this.G;
    var tol = 1e-6;

    var nonfiniteCount = 0;
    var negVmaxCount = 0, vFinCount = 0;
    var negRpCount = 0, rpFinCount = 0;
    var negRdCount = 0, rdFinCount = 0;

    for (var i = 0; i < n; i++) {
      var vm = this.V_max[i];
      if (Number.isFinite(vm)) { vFinCount++; if (vm < 0.0) negVmaxCount++; }
      else nonfiniteCount++;

      var rp = this.r_prol[i];
      if (Number.isFinite(rp)) { rpFinCount++; if (rp < 0.0) negRpCount++; }
      else nonfiniteCount++;

      var rd = this.r_death[i];
      if (Number.isFinite(rd)) { rdFinCount++; if (rd < 0.0) negRdCount++; }
      else nonfiniteCount++;
    }

    var cMin = Infinity, cMax = -Infinity, cFinCount = 0;
    var pMin = Infinity, pMax = -Infinity, pFinCount = 0;
    for (var idx = 0; idx < GGG; idx++) {
      var cv = this.cGrid[idx];
      if (Number.isFinite(cv)) {
        cFinCount++;
        if (cv < cMin) cMin = cv;
        if (cv > cMax) cMax = cv;
      } else nonfiniteCount++;

      var pv = this.pGrid[idx];
      if (Number.isFinite(pv)) {
        pFinCount++;
        if (pv < pMin) pMin = pv;
        if (pv > pMax) pMax = pv;
      } else nonfiniteCount++;
    }

    if (cFinCount === 0) { cMin = 0.0; cMax = 0.0; }
    if (pFinCount === 0) { pMin = 0.0; pMax = 0.0; }

    var totalElems = 3 * n + 2 * GGG;
    var nonfiniteViolation = totalElems > 0 ? nonfiniteCount / totalElems : 0.0;
    var cMaxBound = Math.max(this.lastCExt, this.prevCMax);
    var pMaxBound = Math.max(this.lastPExt, this.prevPMax);
    if (!Number.isFinite(cMaxBound) || !Number.isFinite(pMaxBound)) {
      nonfiniteViolation = Math.max(nonfiniteViolation, 1.0);
    }

    var negVmaxFrac = vFinCount > 0 ? negVmaxCount / vFinCount : 0.0;
    var negRateFrac =
      (rpFinCount > 0 ? negRpCount / rpFinCount : 0.0) +
      (rdFinCount > 0 ? negRdCount / rdFinCount : 0.0);

    var nutrientExcess = (cFinCount > 0 && Number.isFinite(cMaxBound))
      ? relativeOrAbsExcess(cMax, cMaxBound, tol)
      : 0.0;
    var drugExcess = (pFinCount > 0 && Number.isFinite(pMaxBound))
      ? relativeOrAbsExcess(pMax, pMaxBound, tol)
      : 0.0;
    var positivityViolation = Math.max(0.0, -cMin, -pMin);

    var R_cons =
      nonfiniteViolation +
      negVmaxFrac +
      negRateFrac +
      nutrientExcess +
      drugExcess +
      positivityViolation;

    var zMaxAbs = 0.0;
    var zLen = n * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var zv = this.z[iz];
      if (!Number.isFinite(zv)) { zMaxAbs = Infinity; break; }
      var av = Math.abs(zv);
      if (av > zMaxAbs) zMaxAbs = av;
    }

    return {
      cMin: cMin,
      cMax: cMax,
      pMin: pMin,
      pMax: pMax,
      cMaxBound: cMaxBound,
      pMaxBound: pMaxBound,
      zMaxAbs: zMaxAbs,
      B_z: this.weights.B_z,
      R_cons: R_cons
    };
  };

  // ============================================================================
  // Mode 4: MetabolicPKTANCell (699p) & 4-Field Warburg Acidosis / PK Simulator
  // ============================================================================

  var METABOLIC_CONS_TOL = 1e-12;

  var DRUG_CLASSES = Object.freeze({
    weak_base: Object.freeze({ name: 'weak_base', label: 'Weak Base (pKa=8.4)', pKa: 8.40, id: 0 }),
    neutral: Object.freeze({ name: 'neutral', label: 'Neutral', pKa: 7.00, id: 1 }),
    weak_acid: Object.freeze({ name: 'weak_acid', label: 'Weak Acid (pKa=4.8)', pKa: 4.80, id: 2 })
  });

  var METABOLIC_DEFAULTS = Object.freeze({
    L: 1.0,
    G: 64,
    dt: 0.25,
    l0_um: 550.0,
    M_pde: 4,
    K_rb: 12,
    M_mech: 5,
    r_eq: 0.035,
    r_cut: 0.055,
    k_rep: 0.80,
    k_adh: 0.04,
    mu_mech: 0.25,
    eps_g: 0.05,
    w_div: 0.85,
    eta_deb: 0.85,
    lambda_clr: 0.02,
    gamma_0: 20.0,
    rho_seal: 120.0,
    D_c: 0.025,
    K_m_c: 0.15,
    c_ext: 1.0,
    D_g: 0.018,
    K_m_g: 0.15,
    g_ext: 1.0,
    D_h: 0.025,
    h_ext: 0.0,
    psi_base: 0.25,
    K_Past: 0.20,
    lambda_h_clear: 0.08,
    gamma_buf: 1.0,
    pH_bath: 7.40,
    beta_pH: 1.0,
    h_scale: 0.10,
    pH_floor: 6.0,
    D_p: 0.025,
    lambda_p: 0.05,
    p_ext: 1.0,
    alpha_pk: 0.004,
    k_met: 0.08,
    pH_i: 7.20,
    drug_type: 'weak_base',
    W: 5,
    d_u: 6,
    d_z: 4,
    d_out: 7,
    V_O2_cap: 0.0040,
    V_Glc_cap: 0.0040,
    r_prol_cap: 0.60,
    r_death_cap: 0.80,
    chi_cap: 0.15,
    k_in_cap: 0.80,
    k_eff_cap: 0.60,
    w_init: 0.65
  });

  function warburgFactor(c, psiBase, kPast) {
    var pb = psiBase !== undefined ? Number(psiBase) : METABOLIC_DEFAULTS.psi_base;
    var kp = kPast !== undefined ? Number(kPast) : METABOLIC_DEFAULTS.K_Past;
    var cPos = c > 0.0 ? c : 0.0;
    return pb + (1.0 - pb) * (kp / (kp + cPos));
  }

  function acidToPH(h, pHBath, betaPH, hScale, pHFloor) {
    var phB = pHBath !== undefined ? Number(pHBath) : METABOLIC_DEFAULTS.pH_bath;
    var beta = betaPH !== undefined ? Number(betaPH) : METABOLIC_DEFAULTS.beta_pH;
    var hs = hScale !== undefined ? Number(hScale) : METABOLIC_DEFAULTS.h_scale;
    var phF = pHFloor !== undefined ? Number(pHFloor) : METABOLIC_DEFAULTS.pH_floor;
    var hPos = h > 0.0 ? h : 0.0;
    var ph = phB - beta * Math.log10(1.0 + hPos / hs);
    return clamp(ph, phF, phB);
  }

  function pHToAcidCue(pHE, pHBath) {
    var phB = pHBath !== undefined ? Number(pHBath) : METABOLIC_DEFAULTS.pH_bath;
    return clamp((phB - pHE) / 1.5, 0.0, 1.0);
  }

  function ionTrappingFactor(pHE, drugType, pHi, pKa) {
    var dt = drugType || 'weak_base';
    var phi = pHi !== undefined ? Number(pHi) : METABOLIC_DEFAULTS.pH_i;
    if (dt === 'neutral') {
      return 1.0;
    }
    if (dt === 'weak_base') {
      var pkB = pKa !== undefined ? Number(pKa) : DRUG_CLASSES.weak_base.pKa;
      return (1.0 + Math.pow(10.0, pkB - phi)) / (1.0 + Math.pow(10.0, pkB - pHE));
    }
    if (dt === 'weak_acid') {
      var pkA = pKa !== undefined ? Number(pKa) : DRUG_CLASSES.weak_acid.pKa;
      return (1.0 + Math.pow(10.0, phi - pkA)) / (1.0 + Math.pow(10.0, pHE - pkA));
    }
    throw new Error('Unsupported drugType: ' + dt);
  }

  function prepareMetabolicWeights(bundleOrModel) {
    if (!bundleOrModel || typeof bundleOrModel !== 'object') {
      throw new Error('bundleOrModel must be a non-null object');
    }
    if (bundleOrModel._prepared === true) {
      if (bundleOrModel._kind === 'Metabolic') {
        return bundleOrModel;
      }
      throw new Error('Expected Metabolic weights, got prepared ' + bundleOrModel._kind + ' weights');
    }

    var src = bundleOrModel.metabolic_699 ? bundleOrModel.metabolic_699 : bundleOrModel;
    if (src._prepared === true) {
      return src;
    }

    var sd = src.state_dict ? src.state_dict : src;
    var cfg = src.config || {};
    var W = Number(cfg.W !== undefined ? cfg.W : METABOLIC_DEFAULTS.W);
    var d_u = Number(cfg.d_u !== undefined ? cfg.d_u : METABOLIC_DEFAULTS.d_u);
    var d_z = Number(cfg.d_z !== undefined ? cfg.d_z : METABOLIC_DEFAULTS.d_z);
    var d_out = Number(cfg.d_out !== undefined ? cfg.d_out : METABOLIC_DEFAULTS.d_out);
    var h_state = Number(cfg.h_state !== undefined ? cfg.h_state : 16);
    var h_ro = Number(cfg.h_ro !== undefined ? cfg.h_ro : 12);

    var V_O2_cap = Number(cfg.V_O2_cap !== undefined ? cfg.V_O2_cap : METABOLIC_DEFAULTS.V_O2_cap);
    var V_Glc_cap = Number(cfg.V_Glc_cap !== undefined ? cfg.V_Glc_cap : METABOLIC_DEFAULTS.V_Glc_cap);
    var r_prol_cap = Number(cfg.r_prol_cap !== undefined ? cfg.r_prol_cap : METABOLIC_DEFAULTS.r_prol_cap);
    var r_death_cap = Number(cfg.r_death_cap !== undefined ? cfg.r_death_cap : METABOLIC_DEFAULTS.r_death_cap);
    var chi_cap = Number(cfg.chi_cap !== undefined ? cfg.chi_cap : METABOLIC_DEFAULTS.chi_cap);
    var k_in_cap = Number(cfg.k_in_cap !== undefined ? cfg.k_in_cap : METABOLIC_DEFAULTS.k_in_cap);
    var k_eff_cap = Number(cfg.k_eff_cap !== undefined ? cfg.k_eff_cap : METABOLIC_DEFAULTS.k_eff_cap);
    var lambdaMaxRaw = cfg.lambda_max !== undefined ? cfg.lambda_max : null;
    var lambda_max = lambdaMaxRaw === null ? null : Number(lambdaMaxRaw);
    if (lambda_max !== null && (!Number.isFinite(lambda_max) || lambda_max < 0.10)) {
      throw new Error('lambda_max must be finite and >= 0.10');
    }

    var epsRaw = flatten1DToFloat64(sd['eps_raw']);
    var gammaRaw = flatten1DToFloat64(sd['gamma_raw']);
    var alphaZRaw = flatten1DToFloat64(sd['alpha_z_raw']);
    var lambdaRaw = flatten1DToFloat64(sd['lambda_raw']);

    var eps = new Float64Array(d_u);
    for (var i = 0; i < d_u; i++) eps[i] = softplus(epsRaw[i]);

    var gamma = new Float64Array(2);
    for (var g = 0; g < 2; g++) gamma[g] = softplus(gammaRaw[g]);

    var alpha_z = new Float64Array(d_z);
    var lam = new Float64Array(d_z);
    var B_z = 0.0;
    for (var j = 0; j < d_z; j++) {
      alpha_z[j] = softplus(alphaZRaw[j]);
      var l = 0.10 + softplus(lambdaRaw[j]);
      if (lambda_max !== null && l > lambda_max) l = lambda_max;
      lam[j] = l;
      var ratio = alpha_z[j] / Math.max(l, 1e-12);
      if (ratio > B_z) B_z = ratio;
    }

    return {
      _prepared: true,
      _kind: 'Metabolic',
      n_params: src.n_params !== undefined ? Number(src.n_params) : 699,
      fp32_bytes: src.fp32_bytes !== undefined ? Number(src.fp32_bytes) : 2796,
      sha256_fp32_weights: src.sha256_fp32_weights || null,
      W: W,
      d_u: d_u,
      d_z: d_z,
      d_out: d_out,
      h_state: h_state,
      h_ro: h_ro,
      V_O2_cap: V_O2_cap,
      V_Glc_cap: V_Glc_cap,
      r_prol_cap: r_prol_cap,
      r_death_cap: r_death_cap,
      chi_cap: chi_cap,
      k_in_cap: k_in_cap,
      k_eff_cap: k_eff_cap,
      lambda_max: lambda_max,
      B_z: B_z,
      eps: eps,
      gamma: gamma,
      alpha_z: alpha_z,
      lam: lam,
      q_w0: flatten1DToFloat64(sd['q_projs.0.weight'][0]),
      q_b0: Number(sd['q_projs.0.bias'][0]),
      q_w1: flatten1DToFloat64(sd['q_projs.1.weight'][0]),
      q_b1: Number(sd['q_projs.1.bias'][0]),
      k_w0: flatten1DToFloat64(sd['k_projs.0.weight'][0]),
      k_b0: Number(sd['k_projs.0.bias'][0]),
      k_w1: flatten1DToFloat64(sd['k_projs.1.weight'][0]),
      k_b1: Number(sd['k_projs.1.bias'][0]),
      v_w0: flatten2DToFloat64(sd['v_projs.0.weight'], 2, d_u),
      v_b0: flatten1DToFloat64(sd['v_projs.0.bias']),
      v_w1: flatten2DToFloat64(sd['v_projs.1.weight'], 2, d_u),
      v_b1: flatten1DToFloat64(sd['v_projs.1.bias']),
      W_s: flatten2DToFloat64(sd['W_s.weight'], 4, d_u),
      state_w0: flatten2DToFloat64(sd['state_mlp.0.weight'], h_state, d_u + 8 + d_z),
      state_b0: flatten1DToFloat64(sd['state_mlp.0.bias']),
      state_w1: flatten2DToFloat64(sd['state_mlp.2.weight'], d_z, h_state),
      state_b1: flatten1DToFloat64(sd['state_mlp.2.bias']),
      ro_w0: flatten2DToFloat64(sd['readout_mlp.0.weight'], h_ro, d_z + d_u),
      ro_b0: flatten1DToFloat64(sd['readout_mlp.0.bias']),
      ro_w1: flatten2DToFloat64(sd['readout_mlp.2.weight'], d_out, h_ro),
      ro_b1: flatten1DToFloat64(sd['readout_mlp.2.bias'])
    };
  }

  function _metabolicForwardStepCore(
    uFlat, zFlat, HFlat, nCells, dt, pw, useExpEuler,
    zNextOut, HNextOut, vO2Out, vGlcOut, rProlOut, rDeathOut, chiOut, kInOut, kEffOut
  ) {
    var W = pw.W;
    var invW = 1.0 / W;
    var eps = pw.eps;
    var eps0 = eps[0], eps1 = eps[1], eps2 = eps[2], eps3 = eps[3], eps4 = eps[4], eps5 = eps[5];
    var g0 = pw.gamma[0];
    var g1 = pw.gamma[1];

    var qw0 = pw.q_w0, qb0 = pw.q_b0;
    var qw1 = pw.q_w1, qb1 = pw.q_b1;
    var kw0 = pw.k_w0, kb0 = pw.k_b0;
    var kw1 = pw.k_w1, kb1 = pw.k_b1;
    var vw0 = pw.v_w0, vb0 = pw.v_b0;
    var vw1 = pw.v_w1, vb1 = pw.v_b1;
    var Ws = pw.W_s;
    var sw0 = pw.state_w0, sb0 = pw.state_b0;
    var sw1 = pw.state_w1, sb1 = pw.state_b1;
    var az = pw.alpha_z, lam = pw.lam;
    var row0 = pw.ro_w0, rob0 = pw.ro_b0;
    var row1 = pw.ro_w1, rob1 = pw.ro_b1;

    var V_O2_cap = pw.V_O2_cap;
    var V_Glc_cap = pw.V_Glc_cap;
    var r_prol_cap = pw.r_prol_cap;
    var r_death_cap = pw.r_death_cap;
    var chi_cap = pw.chi_cap;
    var k_in_cap = pw.k_in_cap;
    var k_eff_cap = pw.k_eff_cap;

    var dec0 = 0.0, dec1 = 0.0, dec2 = 0.0, dec3 = 0.0;
    var sc0 = 0.0, sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
    if (useExpEuler) {
      var lk, xl;
      lk = lam[0]; xl = lk * dt;
      dec0 = Math.exp(-xl);
      sc0 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[1]; xl = lk * dt;
      dec1 = Math.exp(-xl);
      sc1 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[2]; xl = lk * dt;
      dec2 = Math.exp(-xl);
      sc2 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[3]; xl = lk * dt;
      dec3 = Math.exp(-xl);
      sc3 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);
    }

    var l0 = W <= 64 ? _logits0 : new Float64Array(W);
    var l1 = W <= 64 ? _logits1 : new Float64Array(W);
    var strideH = W * 6;

    for (var i = 0; i < nCells; i++) {
      var off6 = i * 6;
      var off4 = i * 4;
      var offH = i * strideH;

      var u0 = uFlat[off6];
      var u1 = uFlat[off6 + 1];
      var u2 = uFlat[off6 + 2];
      var u3 = uFlat[off6 + 3];
      var u4 = uFlat[off6 + 4];
      var u5 = uFlat[off6 + 5];

      var z0 = zFlat[off4];
      var z1 = zFlat[off4 + 1];
      var z2 = zFlat[off4 + 2];
      var z3 = zFlat[off4 + 3];

      var sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0, sum4 = 0.0, sum5 = 0.0;
      for (var tIdx = 0; tIdx < W; tIdx++) {
        var dst = offH + tIdx * 6;
        var h0, h1, h2, h3, h4, h5;
        if (tIdx < W - 1) {
          var src = offH + (tIdx + 1) * 6;
          h0 = HFlat[src];
          h1 = HFlat[src + 1];
          h2 = HFlat[src + 2];
          h3 = HFlat[src + 3];
          h4 = HFlat[src + 4];
          h5 = HFlat[src + 5];
        } else {
          h0 = u0;
          h1 = u1;
          h2 = u2;
          h3 = u3;
          h4 = u4;
          h5 = u5;
        }
        HNextOut[dst] = h0;
        HNextOut[dst + 1] = h1;
        HNextOut[dst + 2] = h2;
        HNextOut[dst + 3] = h3;
        HNextOut[dst + 4] = h4;
        HNextOut[dst + 5] = h5;
        sum0 += h0;
        sum1 += h1;
        sum2 += h2;
        sum3 += h3;
        sum4 += h4;
        sum5 += h5;
      }

      var S0 = u0 - sum0 * invW - eps0; if (S0 < 0.0) S0 = 0.0;
      var S1 = u1 - sum1 * invW - eps1; if (S1 < 0.0) S1 = 0.0;
      var S2 = u2 - sum2 * invW - eps2; if (S2 < 0.0) S2 = 0.0;
      var S3 = u3 - sum3 * invW - eps3; if (S3 < 0.0) S3 = 0.0;
      var S4 = u4 - sum4 * invW - eps4; if (S4 < 0.0) S4 = 0.0;
      var S5 = u5 - sum5 * invW - eps5; if (S5 < 0.0) S5 = 0.0;

      var q0 = qb0 +
        qw0[0] * z0 + qw0[1] * z1 + qw0[2] * z2 + qw0[3] * z3 +
        qw0[4] * u0 + qw0[5] * u1 + qw0[6] * u2 + qw0[7] * u3 + qw0[8] * u4 + qw0[9] * u5;
      var q1 = qb1 +
        qw1[0] * z0 + qw1[1] * z1 + qw1[2] * z2 + qw1[3] * z3 +
        qw1[4] * u0 + qw1[5] * u1 + qw1[6] * u2 + qw1[7] * u3 + qw1[8] * u4 + qw1[9] * u5;

      var max0 = -Infinity;
      var max1 = -Infinity;
      for (var tIdx2 = 0; tIdx2 < W; tIdx2++) {
        var ptr = offH + tIdx2 * 6;
        var kh0 = HNextOut[ptr];
        var kh1 = HNextOut[ptr + 1];
        var kh2 = HNextOut[ptr + 2];
        var kh3 = HNextOut[ptr + 3];
        var kh4 = HNextOut[ptr + 4];
        var kh5 = HNextOut[ptr + 5];

        var k0 = kb0 + kw0[0] * kh0 + kw0[1] * kh1 + kw0[2] * kh2 + kw0[3] * kh3 + kw0[4] * kh4 + kw0[5] * kh5;
        var k1 = kb1 + kw1[0] * kh0 + kw1[1] * kh1 + kw1[2] * kh2 + kw1[3] * kh3 + kw1[4] * kh4 + kw1[5] * kh5;

        var d0 = q0 - k0;
        var d1 = q1 - k1;
        var v0 = -g0 * d0 * d0;
        var v1 = -g1 * d1 * d1;
        l0[tIdx2] = v0;
        l1[tIdx2] = v1;
        if (v0 > max0) max0 = v0;
        if (v1 > max1) max1 = v1;
      }

      var sumE0 = 0.0;
      var sumE1 = 0.0;
      for (var tIdx3 = 0; tIdx3 < W; tIdx3++) {
        var e0 = Math.exp(l0[tIdx3] - max0);
        var e1 = Math.exp(l1[tIdx3] - max1);
        l0[tIdx3] = e0;
        l1[tIdx3] = e1;
        sumE0 += e0;
        sumE1 += e1;
      }

      var invSE0 = 1.0 / sumE0;
      var invSE1 = 1.0 / sumE1;
      var c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
      for (var tIdx4 = 0; tIdx4 < W; tIdx4++) {
        var a0 = l0[tIdx4] * invSE0;
        var a1 = l1[tIdx4] * invSE1;
        var ptr4 = offH + tIdx4 * 6;
        var vh0 = HNextOut[ptr4];
        var vh1 = HNextOut[ptr4 + 1];
        var vh2 = HNextOut[ptr4 + 2];
        var vh3 = HNextOut[ptr4 + 3];
        var vh4 = HNextOut[ptr4 + 4];
        var vh5 = HNextOut[ptr4 + 5];

        var v00 = vb0[0] + vw0[0] * vh0 + vw0[1] * vh1 + vw0[2] * vh2 + vw0[3] * vh3 + vw0[4] * vh4 + vw0[5] * vh5;
        var v01 = vb0[1] + vw0[6] * vh0 + vw0[7] * vh1 + vw0[8] * vh2 + vw0[9] * vh3 + vw0[10] * vh4 + vw0[11] * vh5;
        var v10 = vb1[0] + vw1[0] * vh0 + vw1[1] * vh1 + vw1[2] * vh2 + vw1[3] * vh3 + vw1[4] * vh4 + vw1[5] * vh5;
        var v11 = vb1[1] + vw1[6] * vh0 + vw1[7] * vh1 + vw1[8] * vh2 + vw1[9] * vh3 + vw1[10] * vh4 + vw1[11] * vh5;

        c0 += a0 * v00;
        c1 += a0 * v01;
        c2 += a1 * v10;
        c3 += a1 * v11;
      }

      var g_0 = Math.tanh(Ws[0] * S0 + Ws[1] * S1 + Ws[2] * S2 + Ws[3] * S3 + Ws[4] * S4 + Ws[5] * S5);
      var g_1 = Math.tanh(Ws[6] * S0 + Ws[7] * S1 + Ws[8] * S2 + Ws[9] * S3 + Ws[10] * S4 + Ws[11] * S5);
      var g_2 = Math.tanh(Ws[12] * S0 + Ws[13] * S1 + Ws[14] * S2 + Ws[15] * S3 + Ws[16] * S4 + Ws[17] * S5);
      var g_3 = Math.tanh(Ws[18] * S0 + Ws[19] * S1 + Ws[20] * S2 + Ws[21] * S3 + Ws[22] * S4 + Ws[23] * S5);
      var as0 = g_0 * c0;
      var as1 = g_1 * c1;
      var as2 = g_2 * c2;
      var as3 = g_3 * c3;

      var phi0 = sb1[0], phi1 = sb1[1], phi2 = sb1[2], phi3 = sb1[3];
      for (var h = 0; h < 16; h++) {
        var wOff = h * 18;
        var acc = sb0[h] +
          sw0[wOff] * u0 + sw0[wOff + 1] * u1 + sw0[wOff + 2] * u2 +
          sw0[wOff + 3] * u3 + sw0[wOff + 4] * u4 + sw0[wOff + 5] * u5 +
          sw0[wOff + 6] * c0 + sw0[wOff + 7] * c1 + sw0[wOff + 8] * c2 + sw0[wOff + 9] * c3 +
          sw0[wOff + 10] * as0 + sw0[wOff + 11] * as1 + sw0[wOff + 12] * as2 + sw0[wOff + 13] * as3 +
          sw0[wOff + 14] * z0 + sw0[wOff + 15] * z1 + sw0[wOff + 16] * z2 + sw0[wOff + 17] * z3;
        var act = Math.tanh(acc);
        phi0 += sw1[h] * act;
        phi1 += sw1[16 + h] * act;
        phi2 += sw1[32 + h] * act;
        phi3 += sw1[48 + h] * act;
      }

      var p0 = Math.tanh(phi0);
      var p1 = Math.tanh(phi1);
      var p2 = Math.tanh(phi2);
      var p3 = Math.tanh(phi3);

      var zn0, zn1, zn2, zn3;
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

      var lo0 = rob1[0], lo1 = rob1[1], lo2 = rob1[2], lo3 = rob1[3];
      var lo4 = rob1[4], lo5 = rob1[5], lo6 = rob1[6];
      for (var r = 0; r < 12; r++) {
        var rOff = r * 10;
        var rAcc = rob0[r] +
          row0[rOff] * zn0 + row0[rOff + 1] * zn1 + row0[rOff + 2] * zn2 + row0[rOff + 3] * zn3 +
          row0[rOff + 4] * u0 + row0[rOff + 5] * u1 + row0[rOff + 6] * u2 +
          row0[rOff + 7] * u3 + row0[rOff + 8] * u4 + row0[rOff + 9] * u5;
        var rAct = Math.tanh(rAcc);
        lo0 += row1[r] * rAct;
        lo1 += row1[12 + r] * rAct;
        lo2 += row1[24 + r] * rAct;
        lo3 += row1[36 + r] * rAct;
        lo4 += row1[48 + r] * rAct;
        lo5 += row1[60 + r] * rAct;
        lo6 += row1[72 + r] * rAct;
      }

      vO2Out[i] = V_O2_cap * sigmoid(lo0);
      vGlcOut[i] = V_Glc_cap * sigmoid(lo1);
      rProlOut[i] = r_prol_cap * sigmoid(lo2);
      rDeathOut[i] = r_death_cap * sigmoid(lo3);
      chiOut[i] = chi_cap * Math.tanh(lo4);
      kInOut[i] = k_in_cap * sigmoid(lo5);
      kEffOut[i] = k_eff_cap * sigmoid(lo6);
    }
  }

  function metabolicForwardStep(u, z, H, dt, preparedWeights, integratorMode, outBuffers) {
    var pw = prepareMetabolicWeights(preparedWeights);
    var mode = integratorMode === undefined ? 'exp_euler' : String(integratorMode);
    if (mode !== 'euler' && mode !== 'exp_euler') {
      throw new Error("Unsupported integratorMode: " + mode + "; expected 'euler' or 'exp_euler'.");
    }
    var useExpEuler = mode === 'exp_euler';
    var W = pw.W;

    var nCells;
    if (outBuffers && typeof outBuffers.nCells === 'number') {
      nCells = outBuffers.nCells | 0;
    } else if (Array.isArray(u) && u.length > 0 && Array.isArray(u[0])) {
      nCells = u.length;
    } else {
      nCells = (u.length / 6) | 0;
    }

    var uFlat = _normalizeBatchInput2D(u, nCells, 6);
    var zFlat = _normalizeBatchInput2D(z, nCells, 4);
    var HFlat = _normalizeBatchInput3D(H, nCells, W, 6);

    var z_next = (outBuffers && outBuffers.z_next) ? outBuffers.z_next : new Float64Array(nCells * 4);
    var H_next = (outBuffers && outBuffers.H_next) ? outBuffers.H_next : new Float64Array(nCells * W * 6);
    var V_O2 = (outBuffers && outBuffers.V_O2) ? outBuffers.V_O2 : new Float64Array(nCells);
    var V_Glc = (outBuffers && outBuffers.V_Glc) ? outBuffers.V_Glc : new Float64Array(nCells);
    var r_prol = (outBuffers && outBuffers.r_prol) ? outBuffers.r_prol : new Float64Array(nCells);
    var r_death = (outBuffers && outBuffers.r_death) ? outBuffers.r_death : new Float64Array(nCells);
    var chi = (outBuffers && outBuffers.chi) ? outBuffers.chi : new Float64Array(nCells);
    var k_in = (outBuffers && outBuffers.k_in) ? outBuffers.k_in : new Float64Array(nCells);
    var k_eff = (outBuffers && outBuffers.k_eff) ? outBuffers.k_eff : new Float64Array(nCells);

    if (nCells > 0) {
      _metabolicForwardStepCore(
        uFlat, zFlat, HFlat, nCells, Number(dt), pw, useExpEuler,
        z_next, H_next, V_O2, V_Glc, r_prol, r_death, chi, k_in, k_eff
      );
    }

    return {
      z_next: z_next,
      H_next: H_next,
      V_O2: V_O2,
      V_Glc: V_Glc,
      r_prol: r_prol,
      r_death: r_death,
      chi: chi,
      k_in: k_in,
      k_eff: k_eff
    };
  }

  function _cicGatherScalar2D(xi, yi, L, invDx, gMax, iMax, grid, G) {
    var gx = clamp((xi + L) * invDx, 0.0, gMax);
    var gy = clamp((yi + L) * invDx, 0.0, gMax);
    var i0 = Math.floor(gx);
    if (i0 < 0) i0 = 0; else if (i0 > iMax) i0 = iMax;
    var j0 = Math.floor(gy);
    if (j0 < 0) j0 = 0; else if (j0 > iMax) j0 = iMax;
    var fx = clamp(gx - i0, 0.0, 1.0);
    var fy = clamp(gy - j0, 0.0, 1.0);
    var omx = 1.0 - fx;
    var omy = 1.0 - fy;
    var idx00 = i0 * G + j0;
    var idx10 = (i0 + 1) * G + j0;
    return (omx * omy) * grid[idx00] + (fx * omy) * grid[idx10] +
      (omx * fy) * grid[idx00 + 1] + (fx * fy) * grid[idx10 + 1];
  }

  function _cicGather4Field2D(
    x, n, G, L, cGrid, gGrid, hGrid, pGrid, gradX, gradY, rhoLoc, pInt,
    pHBath, betaPH, hScale, pHFloor, uOut, gradCOut, pHEOut
  ) {
    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var gMax = G - 1.0;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gx = clamp((x[o2] + L) * invDx, 0.0, gMax);
      var gy = clamp((x[o2 + 1] + L) * invDx, 0.0, gMax);

      var i0 = Math.floor(gx);
      if (i0 < 0) i0 = 0; else if (i0 > iMax) i0 = iMax;
      var j0 = Math.floor(gy);
      if (j0 < 0) j0 = 0; else if (j0 > iMax) j0 = iMax;

      var fx = clamp(gx - i0, 0.0, 1.0);
      var fy = clamp(gy - j0, 0.0, 1.0);
      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var a00 = omx * omy;
      var a10 = fx * omy;
      var a01 = omx * fy;
      var a11 = fx * fy;

      var idx00 = i0 * G + j0;
      var idx10 = (i0 + 1) * G + j0;
      var idx01 = idx00 + 1;
      var idx11 = idx10 + 1;

      var cVal = a00 * cGrid[idx00] + a10 * cGrid[idx10] + a01 * cGrid[idx01] + a11 * cGrid[idx11];
      var gVal = a00 * gGrid[idx00] + a10 * gGrid[idx10] + a01 * gGrid[idx01] + a11 * gGrid[idx11];
      var hVal = a00 * hGrid[idx00] + a10 * hGrid[idx10] + a01 * hGrid[idx01] + a11 * hGrid[idx11];
      var pVal = a00 * pGrid[idx00] + a10 * pGrid[idx10] + a01 * pGrid[idx01] + a11 * pGrid[idx11];

      gradCOut[o2] = a00 * gradX[idx00] + a10 * gradX[idx10] + a01 * gradX[idx01] + a11 * gradX[idx11];
      gradCOut[o2 + 1] = a00 * gradY[idx00] + a10 * gradY[idx10] + a01 * gradY[idx01] + a11 * gradY[idx11];

      var pHE = acidToPH(hVal, pHBath, betaPH, hScale, pHFloor);
      pHEOut[i] = pHE;

      var uOff = i * 6;
      uOut[uOff] = cVal;
      uOut[uOff + 1] = gVal;
      uOut[uOff + 2] = pHToAcidCue(pHE, pHBath);
      uOut[uOff + 3] = pVal;
      uOut[uOff + 4] = pInt[i];
      uOut[uOff + 5] = rhoLoc[i];
    }
  }

  function _cicSplat4Field2D(
    x, w, m, u, pHE, V_O2, V_Glc, kIn, n, G, L,
    Kmc, Kmg, psiBase, kPast, alphaPk, drugType, pHi, pKa, skipPSplat,
    rhoM, kappaC, kappaG, sAcid, kappaP, JAcidOut, phiTrapOut
  ) {
    rhoM.fill(0.0);
    kappaC.fill(0.0);
    kappaG.fill(0.0);
    sAcid.fill(0.0);
    kappaP.fill(0.0);

    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var invDx2 = invDx * invDx;
    var gMax = G - 1.0;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var o2 = i * 2;
      var gx = clamp((x[o2] + L) * invDx, 0.0, gMax);
      var gy = clamp((x[o2 + 1] + L) * invDx, 0.0, gMax);

      var i0 = Math.floor(gx);
      if (i0 < 0) i0 = 0; else if (i0 > iMax) i0 = iMax;
      var j0 = Math.floor(gy);
      if (j0 < 0) j0 = 0; else if (j0 > iMax) j0 = iMax;

      var fx = clamp(gx - i0, 0.0, 1.0);
      var fy = clamp(gy - j0, 0.0, 1.0);
      var omx = 1.0 - fx;
      var omy = 1.0 - fy;
      var a00 = omx * omy * invDx2;
      var a10 = fx * omy * invDx2;
      var a01 = omx * fy * invDx2;
      var a11 = fx * fy * invDx2;

      var idx00 = i0 * G + j0;
      var idx10 = (i0 + 1) * G + j0;
      var idx01 = idx00 + 1;
      var idx11 = idx10 + 1;

      var mi = m[i];
      var wi = w[i];
      var uOff = i * 6;
      var ciPos = u[uOff] > 0.0 ? u[uOff] : 0.0;
      var giPos = u[uOff + 1] > 0.0 ? u[uOff + 1] : 0.0;

      var vo2Pos = V_O2[i] > 0.0 ? V_O2[i] : 0.0;
      var vglcPos = V_Glc[i] > 0.0 ? V_Glc[i] : 0.0;
      var kcI = wi * (vo2Pos / (Kmc + ciPos));
      var kgI = wi * (vglcPos / (Kmg + giPos));

      var psi = warburgFactor(ciPos, psiBase, kPast);
      var jAcidI = 2.0 * psi * vglcPos * (giPos / (Kmg + giPos));
      JAcidOut[i] = jAcidI;
      var sAcidI = wi * jAcidI;

      var phiT = ionTrappingFactor(pHE[i], drugType, pHi, pKa);
      phiTrapOut[i] = phiT;

      rhoM[idx00] += a00 * mi; rhoM[idx10] += a10 * mi; rhoM[idx01] += a01 * mi; rhoM[idx11] += a11 * mi;
      kappaC[idx00] += a00 * kcI; kappaC[idx10] += a10 * kcI; kappaC[idx01] += a01 * kcI; kappaC[idx11] += a11 * kcI;
      kappaG[idx00] += a00 * kgI; kappaG[idx10] += a10 * kgI; kappaG[idx01] += a01 * kgI; kappaG[idx11] += a11 * kgI;
      sAcid[idx00] += a00 * sAcidI; sAcid[idx10] += a10 * sAcidI; sAcid[idx01] += a01 * sAcidI; sAcid[idx11] += a11 * sAcidI;

      if (!skipPSplat) {
        var kinPos = kIn[i] > 0.0 ? kIn[i] : 0.0;
        var kpI = wi * alphaPk * phiT * kinPos;
        kappaP[idx00] += a00 * kpI; kappaP[idx10] += a10 * kpI; kappaP[idx01] += a01 * kpI; kappaP[idx11] += a11 * kpI;
      }
    }
  }

  function _solve4FieldRBGS2D(
    cGrid, gGrid, hGrid, pGrid, rhoM, gammaBath, gammaH,
    kappaC, kappaG, sAcid, kappaP, rhsC, rhsG, rhsH, rhsP,
    skipPSolve, cExt, gExt, hExt, pExt, gamma0, rhoSeal, gammaBuf, lambdaHClear, lambdaP,
    alphaC, alphaG, alphaH, alphaP, dtSub, MPde, KRb, G
  ) {
    var invSeal = 1.0 / rhoSeal;
    var GG = G * G;
    for (var id0 = 0; id0 < GG; id0++) {
      var gb0 = gamma0 * Math.exp(-rhoM[id0] * invSeal);
      gammaBath[id0] = gb0;
      gammaH[id0] = gammaBuf * (gb0 + lambdaHClear);
    }

    var fourAc = 4.0 * alphaC;
    var fourAg = 4.0 * alphaG;
    var fourAh = 4.0 * alphaH;
    var fourAp = 4.0 * alphaP;

    for (var sub = 0; sub < MPde; sub++) {
      for (var k = 0; k < G; k++) {
        var top = k;
        var bot = (G - 1) * G + k;
        cGrid[top] = cExt; cGrid[bot] = cExt;
        gGrid[top] = gExt; gGrid[bot] = gExt;
        hGrid[top] = hExt; hGrid[bot] = hExt;

        var left = k * G;
        var right = k * G + (G - 1);
        cGrid[left] = cExt; cGrid[right] = cExt;
        gGrid[left] = gExt; gGrid[right] = gExt;
        hGrid[left] = hExt; hGrid[right] = hExt;

        if (!skipPSolve) {
          pGrid[top] = pExt; pGrid[bot] = pExt;
          pGrid[left] = pExt; pGrid[right] = pExt;
        }
      }

      for (var ii = 1; ii < G - 1; ii++) {
        var rr = ii * G;
        for (var jj = 1; jj < G - 1; jj++) {
          var id = rr + jj;
          var gb = gammaBath[id];
          var gh = gammaH[id];
          rhsC[id] = cGrid[id] + dtSub * (gb * cExt);
          rhsG[id] = gGrid[id] + dtSub * (gb * gExt);
          rhsH[id] = hGrid[id] + dtSub * (gh * hExt + sAcid[id]);
          if (!skipPSolve) {
            rhsP[id] = pGrid[id] + dtSub * (gb * pExt);
          }
        }
      }

      for (var sweep = 0; sweep < KRb; sweep++) {
        for (var ir = 1; ir < G - 1; ir++) {
          var rOffR = ir * G;
          var jStartR = 1 + ((0 - (ir + 1)) & 1);
          for (var jr = jStartR; jr < G - 1; jr += 2) {
            var idxR = rOffR + jr;
            var gbR = gammaBath[idxR];
            var ghR = gammaH[idxR];
            var nbrCR = cGrid[idxR - G] + cGrid[idxR + G] + cGrid[idxR - 1] + cGrid[idxR + 1];
            cGrid[idxR] = (rhsC[idxR] + alphaC * nbrCR) / (1.0 + dtSub * (gbR + kappaC[idxR]) + fourAc);

            var nbrGR = gGrid[idxR - G] + gGrid[idxR + G] + gGrid[idxR - 1] + gGrid[idxR + 1];
            gGrid[idxR] = (rhsG[idxR] + alphaG * nbrGR) / (1.0 + dtSub * (gbR + kappaG[idxR]) + fourAg);

            var nbrHR = hGrid[idxR - G] + hGrid[idxR + G] + hGrid[idxR - 1] + hGrid[idxR + 1];
            hGrid[idxR] = (rhsH[idxR] + alphaH * nbrHR) / (1.0 + dtSub * ghR + fourAh);

            if (!skipPSolve) {
              var nbrPR = pGrid[idxR - G] + pGrid[idxR + G] + pGrid[idxR - 1] + pGrid[idxR + 1];
              pGrid[idxR] = (rhsP[idxR] + alphaP * nbrPR) / (1.0 + dtSub * (gbR + kappaP[idxR] + lambdaP) + fourAp);
            }
          }
        }

        for (var ib = 1; ib < G - 1; ib++) {
          var rOffB = ib * G;
          var jStartB = 1 + ((1 - (ib + 1)) & 1);
          for (var jb = jStartB; jb < G - 1; jb += 2) {
            var idxB = rOffB + jb;
            var gbB = gammaBath[idxB];
            var ghB = gammaH[idxB];
            var nbrCB = cGrid[idxB - G] + cGrid[idxB + G] + cGrid[idxB - 1] + cGrid[idxB + 1];
            cGrid[idxB] = (rhsC[idxB] + alphaC * nbrCB) / (1.0 + dtSub * (gbB + kappaC[idxB]) + fourAc);

            var nbrGB = gGrid[idxB - G] + gGrid[idxB + G] + gGrid[idxB - 1] + gGrid[idxB + 1];
            gGrid[idxB] = (rhsG[idxB] + alphaG * nbrGB) / (1.0 + dtSub * (gbB + kappaG[idxB]) + fourAg);

            var nbrHB = hGrid[idxB - G] + hGrid[idxB + G] + hGrid[idxB - 1] + hGrid[idxB + 1];
            hGrid[idxB] = (rhsH[idxB] + alphaH * nbrHB) / (1.0 + dtSub * ghB + fourAh);

            if (!skipPSolve) {
              var nbrPB = pGrid[idxB - G] + pGrid[idxB + G] + pGrid[idxB - 1] + pGrid[idxB + 1];
              pGrid[idxB] = (rhsP[idxB] + alphaP * nbrPB) / (1.0 + dtSub * (gbB + kappaP[idxB] + lambdaP) + fourAp);
            }
          }
        }
      }
    }
  }

  function _updatePInt2D(
    x, hGrid, pGrid, pInt, kIn, kEff, n, kMet, dt, G, L,
    pHBath, betaPH, hScale, pHFloor, drugType, pHi, pKa, skipPSolve,
    pIntOut, pLocOut, pHEPostOut
  ) {
    var dxGrid = (2.0 * L) / (G - 1);
    var invDx = 1.0 / dxGrid;
    var gMax = G - 1.0;
    var iMax = G - 2;

    for (var i = 0; i < n; i++) {
      var xi = x[i * 2];
      var yi = x[i * 2 + 1];
      var hPost = _cicGatherScalar2D(xi, yi, L, invDx, gMax, iMax, hGrid, G);
      var pHEPost = acidToPH(hPost, pHBath, betaPH, hScale, pHFloor);
      pHEPostOut[i] = pHEPost;

      var pLoc = skipPSolve ? 0.0 : _cicGatherScalar2D(xi, yi, L, invDx, gMax, iMax, pGrid, G);
      pLocOut[i] = pLoc;

      var phiTrap = ionTrappingFactor(pHEPost, drugType, pHi, pKa);
      var rLoss = kEff[i] + kMet;
      var xStep = rLoss * dt;
      if (xStep < -20.0) xStep = -20.0;

      var phi1Dt;
      if (Math.abs(xStep) <= 1e-6) {
        phi1Dt = dt * (1.0 - 0.5 * xStep + (xStep * xStep) / 6.0);
      } else {
        phi1Dt = -Math.expm1(-xStep) / rLoss;
      }

      var pNext = Math.exp(-xStep) * pInt[i] + phi1Dt * phiTrap * kIn[i] * pLoc;
      if (pNext < 0.0 && pNext > -1e-15) pNext = 0.0;
      pIntOut[i] = pNext;
    }
  }

  function MetabolicTissueSimulator(weightsBundleOrMetabolic, options) {
    var opts = options || {};
    this.weights = prepareMetabolicWeights(weightsBundleOrMetabolic);
    this.cfg = Object.assign({}, METABOLIC_DEFAULTS, opts.cfg || {});
    if (opts.mMech !== undefined) this.cfg.M_mech = opts.mMech | 0;

    this.G = opts.G !== undefined ? (opts.G | 0) : (this.cfg.G | 0);
    this.L = opts.L !== undefined ? Number(opts.L) : Number(this.cfg.L);
    this.defaultIntegrator = opts.integrator !== undefined ? String(opts.integrator) : 'exp_euler';
    this.maxCells = opts.maxCells !== undefined ? (opts.maxCells | 0) : 4096;
    if (this.maxCells < 1) throw new Error('maxCells must be >= 1');
    if (this.G < 3) throw new Error('Grid size G must be >= 3');
    if (this.defaultIntegrator !== 'euler' && this.defaultIntegrator !== 'exp_euler') {
      throw new Error('Unsupported default integrator: ' + this.defaultIntegrator);
    }

    var maxCells = this.maxCells;
    var W = this.weights.W;
    var G = this.G;
    var GG = G * G;

    this.x = new Float64Array(maxCells * 2);
    this.z = new Float64Array(maxCells * 4);
    this.H = new Float64Array(maxCells * W * 6);
    this.w = new Float64Array(maxCells);
    this.d = new Float64Array(maxCells);
    this.p_int = new Float64Array(maxCells);

    this.cGrid = new Float64Array(GG);
    this.gGrid = new Float64Array(GG);
    this.hGrid = new Float64Array(GG);
    this.pGrid = new Float64Array(GG);
    this.pHGrid = new Float64Array(GG);

    this._m = new Float64Array(maxCells);
    this._F_mech = new Float64Array(maxCells * 2);
    this._rho_loc = new Float64Array(maxCells);
    this._u = new Float64Array(maxCells * 6);
    this._grad_c = new Float64Array(maxCells * 2);
    this._pH_e = new Float64Array(maxCells);
    this._pH_e_post = new Float64Array(maxCells);
    this._p_loc = new Float64Array(maxCells);
    this._phi_trap = new Float64Array(maxCells);
    this._z_next = new Float64Array(maxCells * 4);
    this._H_next = new Float64Array(maxCells * W * 6);

    this.V_O2 = new Float64Array(maxCells);
    this.V_Glc = new Float64Array(maxCells);
    this.r_prol = new Float64Array(maxCells);
    this.r_death = new Float64Array(maxCells);
    this.chi = new Float64Array(maxCells);
    this.k_in = new Float64Array(maxCells);
    this.k_eff = new Float64Array(maxCells);
    this.J_acid = new Float64Array(maxCells);

    this._p_int_next = new Float64Array(maxCells);
    this._x_sub = new Float64Array(maxCells * 2);
    this._x_post = new Float64Array(maxCells * 2);
    this._w_pre = new Float64Array(maxCells);
    this._d_next = new Float64Array(maxCells);
    this._parentIdx = new Int32Array(maxCells);

    this._outBuffers = {
      nCells: 0,
      z_next: this._z_next,
      H_next: this._H_next,
      V_O2: this.V_O2,
      V_Glc: this.V_Glc,
      r_prol: this.r_prol,
      r_death: this.r_death,
      chi: this.chi,
      k_in: this.k_in,
      k_eff: this.k_eff
    };

    this._hBin = Number(this.cfg.r_cut);
    this._invHBin = 1.0 / this._hBin;
    this._nBinsX = Math.max(1, Math.ceil((2.0 * this.L) / this._hBin));
    var nBins = this._nBinsX * this._nBinsX;
    this._cellBin = new Int32Array(maxCells);
    this._sortedIdx = new Int32Array(maxCells);
    this._binCounts = new Int32Array(nBins);
    this._binOffsets = new Int32Array(nBins + 1);
    this._binCursor = new Int32Array(nBins);

    this._gradX = new Float64Array(GG);
    this._gradY = new Float64Array(GG);
    this._rhoM = new Float64Array(GG);
    this._gammaBath = new Float64Array(GG);
    this._gammaH = new Float64Array(GG);
    this._kappaC = new Float64Array(GG);
    this._kappaG = new Float64Array(GG);
    this._sAcid = new Float64Array(GG);
    this._kappaP = new Float64Array(GG);
    this._rhsC = new Float64Array(GG);
    this._rhsG = new Float64Array(GG);
    this._rhsH = new Float64Array(GG);
    this._rhsP = new Float64Array(GG);

    this.nActive = 0;
    this.t = 0.0;
    this.stepCount = 0;
    this.slotOverflowCount = 0;
    this.drugType = String(this.cfg.drug_type);
    this.gammaBuf = Number(this.cfg.gamma_buf);
    this.initialBiomass = 0.0;
    this.lastCExt = this.cfg.c_ext;
    this.lastGExt = this.cfg.g_ext;
    this.lastHExt = this.cfg.h_ext;
    this.lastPExt = this.cfg.p_ext;
    this.prevCMax = this.cfg.c_ext;
    this.prevGMax = this.cfg.g_ext;
    this.prevPMax = this.cfg.p_ext;
    this._lastNPre = 0;
    this._hasRates = false;
    this._lastDeltaWMit = 0.0;
    this._lastDeltaMDrugMit = 0.0;

    this.cGrid.fill(this.cfg.c_ext);
    this.gGrid.fill(this.cfg.g_ext);
    this.hGrid.fill(this.cfg.h_ext);
    this.pGrid.fill(this.cfg.p_ext);
    this.pHGrid.fill(this.cfg.pH_bath);
  }

  MetabolicTissueSimulator.prototype._syncPHGrid = function () {
    var GG = this.G * this.G;
    var cfg = this.cfg;
    for (var i = 0; i < GG; i++) {
      this.pHGrid[i] = acidToPH(this.hGrid[i], cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor);
    }
  };

  MetabolicTissueSimulator.prototype.setDrugType = function (drugType) {
    var dt = String(drugType);
    if (!DRUG_CLASSES[dt]) {
      throw new Error('Unsupported drugType: ' + dt + '; expected weak_base, neutral, or weak_acid');
    }
    this.drugType = dt;
    return dt;
  };

  MetabolicTissueSimulator.prototype.setBufferAlkalization = function (enabledOrGamma) {
    if (typeof enabledOrGamma === 'boolean') {
      this.gammaBuf = enabledOrGamma ? 10.0 : 1.0;
    } else {
      var val = Number(enabledOrGamma);
      if (!Number.isFinite(val) || val < 1.0) {
        throw new Error('gammaBuf must be >= 1.0');
      }
      this.gammaBuf = val;
    }
    return this.gammaBuf;
  };

  MetabolicTissueSimulator.prototype.getFieldGrid = function (fieldKey) {
    var k = String(fieldKey || 'pH');
    if (k === 'pH') {
      this._syncPHGrid();
      return this.pHGrid;
    }
    if (k === 'c') return this.cGrid;
    if (k === 'g') return this.gGrid;
    if (k === 'h') return this.hGrid;
    if (k === 'p') return this.pGrid;
    throw new Error('Unknown fieldKey: ' + fieldKey);
  };

  MetabolicTissueSimulator.prototype.initSpheroid = function (nCells, radius, seed, optsOrCExt) {
    var n = nCells === undefined ? 500 : (nCells | 0);
    var rad = radius === undefined ? 0.45 : Number(radius);
    var sd = seed === undefined ? 0 : (seed | 0);
    var opts = (optsOrCExt && typeof optsOrCExt === 'object') ? optsOrCExt : {};
    var cfg = this.cfg;

    var c0 = opts.cExt !== undefined ? Number(opts.cExt) : (typeof optsOrCExt === 'number' ? Number(optsOrCExt) : cfg.c_ext);
    var g0 = opts.gExt !== undefined ? Number(opts.gExt) : cfg.g_ext;
    var h0 = opts.hExt !== undefined ? Number(opts.hExt) : cfg.h_ext;
    var p0 = opts.pExt !== undefined ? Number(opts.pExt) : cfg.p_ext;
    var wInit = opts.wInit !== undefined ? Number(opts.wInit) : cfg.w_init;
    if (opts.drugType !== undefined) this.setDrugType(opts.drugType);
    if (opts.gammaBuf !== undefined) this.setBufferAlkalization(opts.gammaBuf);

    if (n < 0 || n > this.maxCells) {
      throw new Error('nCells (' + n + ') out of range [0, ' + this.maxCells + ']');
    }

    var L = this.L;
    var G = this.G;
    var W = this.weights.W;
    var bound = L - cfg.r_eq;

    this.x.fill(0.0);
    this.z.fill(0.0);
    this.H.fill(0.0);
    this.w.fill(0.0);
    this.d.fill(0.0);
    this.p_int.fill(0.0);
    this.V_O2.fill(0.0);
    this.V_Glc.fill(0.0);
    this.r_prol.fill(0.0);
    this.r_death.fill(0.0);
    this.chi.fill(0.0);
    this.k_in.fill(0.0);
    this.k_eff.fill(0.0);
    this.J_acid.fill(0.0);

    this.cGrid.fill(c0);
    this.gGrid.fill(g0);
    this.hGrid.fill(h0);
    this.pGrid.fill(p0);
    this._syncPHGrid();

    this.nActive = n;
    this.t = 0.0;
    this.stepCount = 0;
    this.slotOverflowCount = 0;
    this.lastCExt = c0;
    this.lastGExt = g0;
    this.lastHExt = h0;
    this.lastPExt = p0;
    this.prevCMax = c0;
    this.prevGMax = g0;
    this.prevPMax = p0;
    this._lastNPre = n;
    this._hasRates = false;
    this._lastDeltaWMit = 0.0;
    this._lastDeltaMDrugMit = 0.0;

    if (n > 0) {
      var rand = createMulberry32(sd);
      var theta0 = rand() * 2.0 * Math.PI;
      var sigma = 0.015 * cfg.r_eq;

      if (n === 1) {
        this.x[0] = 0.0;
        this.x[1] = 0.0;
      } else {
        for (var k = 0; k < n; k++) {
          var rk = rad * Math.sqrt((k + 0.5) / n);
          var tk = theta0 + 2.0 * Math.PI * k * GOLDEN_ANGLE_INV;
          var xk = rk * Math.cos(tk);
          var yk = rk * Math.sin(tk);
          if (rad > 0.0) {
            var u1 = rand();
            if (u1 < 1e-12) u1 = 1e-12;
            var u2 = rand();
            var mag = sigma * Math.sqrt(-2.0 * Math.log(u1));
            var ang = 2.0 * Math.PI * u2;
            xk += mag * Math.cos(ang);
            yk += mag * Math.sin(ang);
          }
          this.x[k * 2] = clamp(xk, -bound, bound);
          this.x[k * 2 + 1] = clamp(yk, -bound, bound);
        }
      }

      var mSum = 0.0;
      for (var i = 0; i < n; i++) {
        this.w[i] = wInit;
        this.d[i] = 0.0;
        this._m[i] = wInit;
        mSum += wInit;
      }
      this.initialBiomass = mSum;

      buildCellList2D(
        this.x, n, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeForcesAndRhoLoc2D(
        this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
      );
      var dxGrid = (2.0 * L) / (G - 1);
      computeGridGrad2D(this.cGrid, G, dxGrid, this._gradX, this._gradY);
      _cicGather4Field2D(
        this.x, n, G, L, this.cGrid, this.gGrid, this.hGrid, this.pGrid,
        this._gradX, this._gradY, this._rho_loc, this.p_int,
        cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
        this._u, this._grad_c, this._pH_e
      );
      this._pH_e_post.set(this._pH_e.subarray(0, n));

      var strideH = W * 6;
      for (var ih = 0; ih < n; ih++) {
        var uOff = ih * 6;
        var hBase = ih * strideH;
        for (var tau = 0; tau < W; tau++) {
          var hOff = hBase + tau * 6;
          this.H[hOff] = this._u[uOff];
          this.H[hOff + 1] = this._u[uOff + 1];
          this.H[hOff + 2] = this._u[uOff + 2];
          this.H[hOff + 3] = this._u[uOff + 3];
          this.H[hOff + 4] = this._u[uOff + 4];
          this.H[hOff + 5] = this._u[uOff + 5];
        }
      }

      this._outBuffers.nCells = n;
      metabolicForwardStep(this._u, this.z, this.H, 0.0, this.weights, this.defaultIntegrator, this._outBuffers);
      this._hasRates = true;
    } else {
      this.initialBiomass = 0.0;
    }

    return this;
  };

  MetabolicTissueSimulator.prototype.step = function (cExt, pExt, stepOptions) {
    var cfg = this.cfg;
    var opts = stepOptions || {};
    var cExtVal = (cExt !== undefined && cExt !== null) ? Number(cExt) : this.lastCExt;
    var pExtVal = (pExt !== undefined && pExt !== null) ? Number(pExt) : this.lastPExt;
    var gExtVal = opts.gExt !== undefined ? Number(opts.gExt) : this.lastGExt;
    var hExtVal = opts.hExt !== undefined ? Number(opts.hExt) : this.lastHExt;
    if (opts.gammaBuf !== undefined) this.setBufferAlkalization(opts.gammaBuf);
    if (opts.drugType !== undefined) this.setDrugType(opts.drugType);
    var gammaBufVal = this.gammaBuf;
    var drugTypeVal = this.drugType;
    var pKa = DRUG_CLASSES[drugTypeVal].pKa;

    var mMech = opts.mMech !== undefined ? (opts.mMech | 0) : (cfg.M_mech | 0);
    var integrator = opts.integrator !== undefined ? String(opts.integrator) : this.defaultIntegrator;
    var dtVal = opts.dt !== undefined ? Number(opts.dt) : Number(cfg.dt);

    if (mMech < 1) throw new Error('mMech must be >= 1');
    if (integrator !== 'euler' && integrator !== 'exp_euler') {
      throw new Error("Unsupported integrator: " + integrator + "; expected 'euler' or 'exp_euler'.");
    }

    var G = this.G;
    var L = this.L;
    var GG = G * G;
    var n = this.nActive;
    var dxGrid = (2.0 * L) / (G - 1);
    var dtSub = dtVal / cfg.M_pde;
    var invDx2 = 1.0 / (dxGrid * dxGrid);
    var alphaC = cfg.D_c * dtSub * invDx2;
    var alphaG = cfg.D_g * dtSub * invDx2;
    var alphaH = cfg.D_h * dtSub * invDx2;
    var alphaP = cfg.D_p * dtSub * invDx2;

    // Pre-PDE Bound Capture
    var preCMax = -Infinity, preGMax = -Infinity, prePMax = -Infinity;
    var pAllZero = pExtVal === 0.0;
    for (var idx = 0; idx < GG; idx++) {
      var cv = this.cGrid[idx];
      var gv = this.gGrid[idx];
      var pv = this.pGrid[idx];
      if (cv > preCMax) preCMax = cv;
      if (gv > preGMax) preGMax = gv;
      if (pv > prePMax) prePMax = pv;
      if (pv !== 0.0) pAllZero = false;
    }
    this.prevCMax = preCMax;
    this.prevGMax = preGMax;
    this.prevPMax = prePMax;
    this.lastCExt = cExtVal;
    this.lastGExt = gExtVal;
    this.lastHExt = hExtVal;
    this.lastPExt = pExtVal;

    var skipPSolve = pAllZero;

    if (n > 0) {
      for (var i = 0; i < n; i++) {
        this._m[i] = clamp(this.w[i] + this.d[i], 0.0, 1.0);
      }

      buildCellList2D(
        this.x, n, L, this._invHBin, this._nBinsX,
        this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
      );
      computeForcesAndRhoLoc2D(
        this.x, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
        cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
      );
      computeGridGrad2D(this.cGrid, G, dxGrid, this._gradX, this._gradY);
      _cicGather4Field2D(
        this.x, n, G, L, this.cGrid, this.gGrid, this.hGrid, this.pGrid,
        this._gradX, this._gradY, this._rho_loc, this.p_int,
        cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
        this._u, this._grad_c, this._pH_e
      );

      this._outBuffers.nCells = n;
      metabolicForwardStep(this._u, this.z, this.H, dtVal, this.weights, integrator, this._outBuffers);

      _cicSplat4Field2D(
        this.x, this.w, this._m, this._u, this._pH_e,
        this.V_O2, this.V_Glc, this.k_in, n, G, L,
        cfg.K_m_c, cfg.K_m_g, cfg.psi_base, cfg.K_Past, cfg.alpha_pk,
        drugTypeVal, cfg.pH_i, pKa, skipPSolve,
        this._rhoM, this._kappaC, this._kappaG, this._sAcid, this._kappaP,
        this.J_acid, this._phi_trap
      );
    } else {
      this._rhoM.fill(0.0);
      this._kappaC.fill(0.0);
      this._kappaG.fill(0.0);
      this._sAcid.fill(0.0);
      this._kappaP.fill(0.0);
    }

    _solve4FieldRBGS2D(
      this.cGrid, this.gGrid, this.hGrid, this.pGrid,
      this._rhoM, this._gammaBath, this._gammaH,
      this._kappaC, this._kappaG, this._sAcid, this._kappaP,
      this._rhsC, this._rhsG, this._rhsH, this._rhsP,
      skipPSolve, cExtVal, gExtVal, hExtVal, pExtVal,
      cfg.gamma_0, cfg.rho_seal, gammaBufVal, cfg.lambda_h_clear, cfg.lambda_p,
      alphaC, alphaG, alphaH, alphaP, dtSub, cfg.M_pde, cfg.K_rb, G
    );
    this._syncPHGrid();

    var nNew = n;
    var kDiv = 0;
    var deltaWMit = 0.0;
    var deltaMDrugMit = 0.0;

    if (n > 0) {
      _updatePInt2D(
        this.x, this.hGrid, this.pGrid, this.p_int, this.k_in, this.k_eff,
        n, cfg.k_met, dtVal, G, L,
        cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor,
        drugTypeVal, cfg.pH_i, pKa, skipPSolve,
        this._p_int_next, this._p_loc, this._pH_e_post
      );

      var bound = L - cfg.r_eq;
      var dtMech = dtVal / mMech;

      stepPositionsOnly2D(
        this.x, this.w, this._F_mech, this._grad_c, this.chi,
        n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
      );
      for (var subM = 1; subM < mMech; subM++) {
        this._x_sub.set(this._x_post.subarray(0, n * 2));
        buildCellList2D(
          this._x_sub, n, L, this._invHBin, this._nBinsX,
          this._cellBin, this._binCounts, this._binOffsets, this._binCursor, this._sortedIdx
        );
        computeForcesAndRhoLoc2D(
          this._x_sub, this._m, n, this._nBinsX, this._cellBin, this._binOffsets, this._sortedIdx,
          cfg.r_eq, cfg.r_cut, cfg.k_rep, cfg.k_adh, this._F_mech, this._rho_loc
        );
        stepPositionsOnly2D(
          this._x_sub, this.w, this._F_mech, this._grad_c, this.chi,
          n, dtMech, cfg.mu_mech, cfg.eps_g, bound, this._x_post
        );
      }

      stepBiomassAndDebrisOnly(
        this.w, this.d, this.r_prol, this.r_death,
        n, dtVal, cfg.eta_deb, cfg.lambda_clr, this._w_pre, this._d_next
      );

      var W = this.weights.W;
      var strideH = W * 6;
      this.x.set(this._x_post.subarray(0, n * 2));
      this.z.set(this._z_next.subarray(0, n * 4));
      this.H.set(this._H_next.subarray(0, n * strideH));
      this.w.set(this._w_pre.subarray(0, n));
      this.d.set(this._d_next.subarray(0, n));
      this.p_int.set(this._p_int_next.subarray(0, n));

      var nParents = 0;
      var wDiv = cfg.w_div;
      for (var ip = 0; ip < n; ip++) {
        if (this.w[ip] >= wDiv) {
          this._parentIdx[nParents++] = ip;
        }
      }

      if (nParents > 0) {
        _sortParentsDescByWeight(this._parentIdx, nParents, this.w);
        var nVacant = this.maxCells - n;
        kDiv = nParents < nVacant ? nParents : nVacant;
        if (nParents > nVacant) {
          this.slotOverflowCount += (nParents - nVacant);
        }

        var wTotPre = 0.0;
        var mDrugPre = 0.0;
        var wTotPost = 0.0;
        var mDrugPost = 0.0;

        for (var mIdx = 0; mIdx < kDiv; mIdx++) {
          var pIdx = this._parentIdx[mIdx];
          var dIdx = n + mIdx;

          var p2 = pIdx * 2;
          var d2 = dIdx * 2;
          var gcx = this._grad_c[p2];
          var gcy = this._grad_c[p2 + 1];
          var gNorm = Math.sqrt(gcx * gcx + gcy * gcy + 1e-16);
          var ux, uy;
          if (gNorm > 1e-6) {
            ux = gcx / gNorm;
            uy = gcy / gNorm;
          } else {
            var ang = 2.0 * Math.PI * pIdx * GOLDEN_ANGLE_INV;
            ux = Math.cos(ang);
            uy = Math.sin(ang);
          }

          this.x[d2] = clamp(this.x[p2] + 0.015 * ux, -bound, bound);
          this.x[d2 + 1] = clamp(this.x[p2 + 1] + 0.015 * uy, -bound, bound);

          var wPre = this.w[pIdx];
          var pIntPre = this.p_int[pIdx];
          wTotPre += wPre;
          mDrugPre += wPre * pIntPre;

          var halfW = 0.5 * wPre;
          this.w[pIdx] = halfW;
          this.w[dIdx] = halfW;
          this.p_int[dIdx] = pIntPre;
          this.d[dIdx] = 0.0;

          wTotPost += halfW + halfW;
          mDrugPost += halfW * pIntPre + halfW * pIntPre;

          var p4 = pIdx * 4;
          var d4 = dIdx * 4;
          this.z[d4] = this.z[p4];
          this.z[d4 + 1] = this.z[p4 + 1];
          this.z[d4 + 2] = this.z[p4 + 2];
          this.z[d4 + 3] = this.z[p4 + 3];

          var pH = pIdx * strideH;
          var dH = dIdx * strideH;
          for (var kh = 0; kh < strideH; kh++) {
            this.H[dH + kh] = this.H[pH + kh];
          }

          this.V_O2[dIdx] = this.V_O2[pIdx];
          this.V_Glc[dIdx] = this.V_Glc[pIdx];
          this.r_prol[dIdx] = this.r_prol[pIdx];
          this.r_death[dIdx] = this.r_death[pIdx];
          this.chi[dIdx] = this.chi[pIdx];
          this.k_in[dIdx] = this.k_in[pIdx];
          this.k_eff[dIdx] = this.k_eff[pIdx];
          this.J_acid[dIdx] = this.J_acid[pIdx];
        }

        deltaWMit = wTotPost - wTotPre;
        deltaMDrugMit = mDrugPost - mDrugPre;
        nNew = n + kDiv;
      }
    }

    this._lastNPre = n;
    this._hasRates = n > 0;
    this._lastDeltaWMit = deltaWMit;
    this._lastDeltaMDrugMit = deltaMDrugMit;
    this.nActive = nNew;
    this.stepCount += 1;
    this.t += dtVal;

    var zMaxAbs = 0.0;
    var zLen = nNew * 4;
    for (var iz = 0; iz < zLen; iz++) {
      var av = Math.abs(this.z[iz]);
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
  };

  MetabolicTissueSimulator.prototype._computeCoreRimPartition = function () {
    var n = this.nActive;
    if (n === 0) {
      return { coreIdx: [], rimIdx: [], R_sph: 0.0, comX: 0.0, comY: 0.0 };
    }
    var mTot = 0.0, mx = 0.0, my = 0.0, ux = 0.0, uy = 0.0;
    for (var i = 0; i < n; i++) {
      var mi = clamp(this.w[i] + this.d[i], 0.0, 1.0);
      var xi = this.x[i * 2];
      var yi = this.x[i * 2 + 1];
      mTot += mi;
      mx += mi * xi;
      my += mi * yi;
      ux += xi;
      uy += yi;
    }
    var comX = mTot > 1e-12 ? mx / mTot : ux / n;
    var comY = mTot > 1e-12 ? my / mTot : uy / n;

    var radii = new Float64Array(n);
    var order = new Int32Array(n);
    for (var j = 0; j < n; j++) {
      var dx = this.x[j * 2] - comX;
      var dy = this.x[j * 2 + 1] - comY;
      radii[j] = Math.sqrt(dx * dx + dy * dy);
      order[j] = j;
    }

    order.sort(function (a, b) { return radii[a] - radii[b]; });
    var qPos = 0.95 * (n - 1);
    var qLo = Math.floor(qPos);
    var qHi = Math.min(n - 1, qLo + 1);
    var qFrac = qPos - qLo;
    var R_sph = radii[order[qLo]] * (1.0 - qFrac) + radii[order[qHi]] * qFrac;

    var coreIdx = [];
    var rCoreCut = 0.40 * R_sph;
    for (var k1 = 0; k1 < n; k1++) {
      var idx1 = order[k1];
      if (radii[idx1] <= rCoreCut) coreIdx.push(idx1);
      else break;
    }
    if (coreIdx.length < 5) {
      var kCore = Math.min(n, Math.max(5, Math.floor(0.15 * n)));
      coreIdx = [];
      for (var c = 0; c < kCore; c++) coreIdx.push(order[c]);
    }

    var rimIdx = [];
    var rRimCut = 0.70 * R_sph;
    for (var k2 = n - 1; k2 >= 0; k2--) {
      var idx2 = order[k2];
      if (radii[idx2] >= rRimCut) rimIdx.push(idx2);
      else break;
    }
    if (rimIdx.length < 5) {
      var kRim = Math.min(n, Math.max(5, Math.floor(0.25 * n)));
      rimIdx = [];
      for (var r = n - kRim; r < n; r++) rimIdx.push(order[r]);
    }

    return { coreIdx: coreIdx, rimIdx: rimIdx, R_sph: R_sph, comX: comX, comY: comY };
  };

  MetabolicTissueSimulator.prototype.computeObservables = function () {
    var n = this.nActive;
    var cfg = this.cfg;
    this._syncPHGrid();
    var GG = this.G * this.G;
    var pHMin = Infinity;
    for (var gi = 0; gi < GG; gi++) {
      if (this.pHGrid[gi] < pHMin) pHMin = this.pHGrid[gi];
    }
    if (!Number.isFinite(pHMin)) pHMin = cfg.pH_bath;

    if (n === 0) {
      return {
        nActive: 0,
        initialBiomass: this.initialBiomass,
        totalViableBiomass: 0.0,
        M_alive: 0.0,
        M_necr: 0.0,
        M_tot: 0.0,
        viableTumorFraction: 0.0,
        survivalRatio: 0.0,
        viableCellFraction: 0.0,
        drugType: this.drugType,
        gammaBuf: this.gammaBuf,
        pH_core_mean: cfg.pH_bath,
        pH_rim_mean: cfg.pH_bath,
        pH_min: pHMin,
        c_core_mean: this.lastCExt,
        c_rim_mean: this.lastCExt,
        g_core_mean: this.lastGExt,
        g_rim_mean: this.lastGExt,
        p_core_mean: this.lastPExt,
        p_rim_mean: this.lastPExt,
        p_int_core_mean: 0.0,
        p_int_rim_mean: 0.0,
        corePIntUptakeRatio: 0.0,
        R_sph: 0.0,
        comX: 0.0,
        comY: 0.0
      };
    }

    var mAlive = 0.0, mNecr = 0.0, mTot = 0.0;
    var nAlive = 0;
    for (var i = 0; i < n; i++) {
      var wi = this.w[i];
      var di = this.d[i];
      mAlive += wi;
      mNecr += di;
      mTot += wi + di;
      if (wi > 0.15) nAlive++;
    }

    var part = this._computeCoreRimPartition();
    var dxGrid = (2.0 * this.L) / (this.G - 1);
    var invDx = 1.0 / dxGrid;
    var gMax = this.G - 1.0;
    var iMax = this.G - 2;

    var coreLen = part.coreIdx.length;
    var rimLen = part.rimIdx.length;

    var pHCoreSum = 0.0, cCoreSum = 0.0, gCoreSum = 0.0, pCoreSum = 0.0, pIntCoreSum = 0.0;
    for (var ic = 0; ic < coreLen; ic++) {
      var cIdx = part.coreIdx[ic];
      var xc = this.x[cIdx * 2];
      var yc = this.x[cIdx * 2 + 1];
      var cc = _cicGatherScalar2D(xc, yc, this.L, invDx, gMax, iMax, this.cGrid, this.G);
      var gc = _cicGatherScalar2D(xc, yc, this.L, invDx, gMax, iMax, this.gGrid, this.G);
      var hc = _cicGatherScalar2D(xc, yc, this.L, invDx, gMax, iMax, this.hGrid, this.G);
      var pc = _cicGatherScalar2D(xc, yc, this.L, invDx, gMax, iMax, this.pGrid, this.G);
      var phc = acidToPH(hc, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor);
      if (phc < pHMin) pHMin = phc;
      pHCoreSum += phc;
      cCoreSum += cc;
      gCoreSum += gc;
      pCoreSum += pc;
      pIntCoreSum += this.p_int[cIdx];
    }

    var pHRimSum = 0.0, cRimSum = 0.0, gRimSum = 0.0, pRimSum = 0.0, pIntRimSum = 0.0;
    for (var ir = 0; ir < rimLen; ir++) {
      var rIdx = part.rimIdx[ir];
      var xr = this.x[rIdx * 2];
      var yr = this.x[rIdx * 2 + 1];
      var cr = _cicGatherScalar2D(xr, yr, this.L, invDx, gMax, iMax, this.cGrid, this.G);
      var gr = _cicGatherScalar2D(xr, yr, this.L, invDx, gMax, iMax, this.gGrid, this.G);
      var hr = _cicGatherScalar2D(xr, yr, this.L, invDx, gMax, iMax, this.hGrid, this.G);
      var pr = _cicGatherScalar2D(xr, yr, this.L, invDx, gMax, iMax, this.pGrid, this.G);
      var phr = acidToPH(hr, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor);
      if (phr < pHMin) pHMin = phr;
      pHRimSum += phr;
      cRimSum += cr;
      gRimSum += gr;
      pRimSum += pr;
      pIntRimSum += this.p_int[rIdx];
    }

    var pCoreMean = pCoreSum / Math.max(coreLen, 1);
    var pIntCoreMean = pIntCoreSum / Math.max(coreLen, 1);
    var uptakeRatio = pCoreMean > 1e-6 ? (pIntCoreMean / pCoreMean) : 0.0;

    return {
      nActive: n,
      initialBiomass: this.initialBiomass,
      totalViableBiomass: mAlive,
      M_alive: mAlive,
      M_necr: mNecr,
      M_tot: mTot,
      viableTumorFraction: mAlive / Math.max(mTot, 1e-12),
      survivalRatio: mAlive / Math.max(this.initialBiomass, 1e-12),
      viableCellFraction: nAlive / Math.max(n, 1),
      drugType: this.drugType,
      gammaBuf: this.gammaBuf,
      pH_core_mean: pHCoreSum / Math.max(coreLen, 1),
      pH_rim_mean: pHRimSum / Math.max(rimLen, 1),
      pH_min: pHMin,
      c_core_mean: cCoreSum / Math.max(coreLen, 1),
      c_rim_mean: cRimSum / Math.max(rimLen, 1),
      g_core_mean: gCoreSum / Math.max(coreLen, 1),
      g_rim_mean: gRimSum / Math.max(rimLen, 1),
      p_core_mean: pCoreMean,
      p_rim_mean: pRimSum / Math.max(rimLen, 1),
      p_int_core_mean: pIntCoreMean,
      p_int_rim_mean: pIntRimSum / Math.max(rimLen, 1),
      corePIntUptakeRatio: uptakeRatio,
      R_sph: part.R_sph,
      comX: part.comX,
      comY: part.comY
    };
  };

  MetabolicTissueSimulator.prototype.computeDiagnostics = function () {
    var cfg = this.cfg;
    var tol = METABOLIC_CONS_TOL;
    var n = this.nActive;
    var nPre = this._lastNPre;
    var GG = this.G * this.G;

    var nonfiniteCount = 0;
    var totalElems = 4 * GG + n * 9;

    var cMin = Infinity, cMax = -Infinity, cFin = 0;
    var gMin = Infinity, gMax = -Infinity, gFin = 0;
    var hMin = Infinity, hMax = -Infinity, hFin = 0;
    var pMin = Infinity, pMax = -Infinity, pFin = 0;
    var pHMin = Infinity, pHMax = -Infinity;

    for (var gi = 0; gi < GG; gi++) {
      var cv = this.cGrid[gi];
      if (Number.isFinite(cv)) { cFin++; if (cv < cMin) cMin = cv; if (cv > cMax) cMax = cv; } else nonfiniteCount++;

      var gv = this.gGrid[gi];
      if (Number.isFinite(gv)) { gFin++; if (gv < gMin) gMin = gv; if (gv > gMax) gMax = gv; } else nonfiniteCount++;

      var hv = this.hGrid[gi];
      if (Number.isFinite(hv)) {
        hFin++;
        if (hv < hMin) hMin = hv;
        if (hv > hMax) hMax = hv;
        var phv = acidToPH(hv, cfg.pH_bath, cfg.beta_pH, cfg.h_scale, cfg.pH_floor);
        this.pHGrid[gi] = phv;
        if (phv < pHMin) pHMin = phv;
        if (phv > pHMax) pHMax = phv;
      } else {
        nonfiniteCount++;
      }

      var pv = this.pGrid[gi];
      if (Number.isFinite(pv)) { pFin++; if (pv < pMin) pMin = pv; if (pv > pMax) pMax = pv; } else nonfiniteCount++;
    }

    if (cFin === 0) { cMin = 0.0; cMax = 0.0; }
    if (gFin === 0) { gMin = 0.0; gMax = 0.0; }
    if (hFin === 0) { hMin = 0.0; hMax = 0.0; pHMin = cfg.pH_bath; pHMax = cfg.pH_bath; }
    if (pFin === 0) { pMin = 0.0; pMax = 0.0; }

    var pIntMin = Infinity, pIntMax = -Infinity, pIntFin = 0;
    var zMaxAbs = 0.0;
    for (var i = 0; i < n; i++) {
      var x0 = this.x[i * 2], x1 = this.x[i * 2 + 1];
      if (!Number.isFinite(x0)) nonfiniteCount++;
      if (!Number.isFinite(x1)) nonfiniteCount++;
      if (!Number.isFinite(this.w[i])) nonfiniteCount++;
      if (!Number.isFinite(this.d[i])) nonfiniteCount++;

      var piv = this.p_int[i];
      if (Number.isFinite(piv)) {
        pIntFin++;
        if (piv < pIntMin) pIntMin = piv;
        if (piv > pIntMax) pIntMax = piv;
      } else nonfiniteCount++;

      for (var k = 0; k < 4; k++) {
        var zv = this.z[i * 4 + k];
        if (!Number.isFinite(zv)) {
          nonfiniteCount++;
          zMaxAbs = Infinity;
        } else {
          var av = Math.abs(zv);
          if (av > zMaxAbs) zMaxAbs = av;
        }
      }
    }
    if (pIntFin === 0) { pIntMin = 0.0; pIntMax = 0.0; }

    var rateViol = 0.0;
    if (this._hasRates && nPre > 0) {
      totalElems += nPre * 8;
      var pw = this.weights;
      var checkRate = function (arr, lo, hi) {
        var rMin = Infinity, rMax = -Infinity, rFin = 0;
        for (var idx = 0; idx < nPre; idx++) {
          var v = arr[idx];
          if (Number.isFinite(v)) {
            rFin++;
            if (v < rMin) rMin = v;
            if (v > rMax) rMax = v;
          } else {
            nonfiniteCount++;
          }
        }
        if (rFin > 0) {
          rateViol += Math.max(0.0, lo - rMin - tol);
          if (hi !== null) rateViol += Math.max(0.0, rMax - hi - tol);
        }
      };
      checkRate(this.V_O2, 0.0, pw.V_O2_cap);
      checkRate(this.V_Glc, 0.0, pw.V_Glc_cap);
      checkRate(this.r_prol, 0.0, pw.r_prol_cap);
      checkRate(this.r_death, 0.0, pw.r_death_cap);
      checkRate(this.k_in, 0.0, pw.k_in_cap);
      checkRate(this.k_eff, 0.0, pw.k_eff_cap);
      checkRate(this.J_acid, 0.0, null);

      var chiMaxAbs = 0.0;
      for (var ic = 0; ic < nPre; ic++) {
        var chiv = this.chi[ic];
        if (Number.isFinite(chiv)) {
          var ach = Math.abs(chiv);
          if (ach > chiMaxAbs) chiMaxAbs = ach;
        } else {
          nonfiniteCount++;
        }
      }
      rateViol += Math.max(0.0, chiMaxAbs - pw.chi_cap - tol);
    }

    var cMaxBoundRaw = Math.max(this.lastCExt, this.prevCMax);
    var gMaxBoundRaw = Math.max(this.lastGExt, this.prevGMax);
    var pMaxBoundRaw = Math.max(this.lastPExt, this.prevPMax);
    var nonfiniteViolation = totalElems > 0 ? nonfiniteCount / totalElems : 0.0;
    if (!Number.isFinite(cMaxBoundRaw) || !Number.isFinite(gMaxBoundRaw) || !Number.isFinite(pMaxBoundRaw)) {
      nonfiniteViolation = Math.max(nonfiniteViolation, 1.0);
    }

    var fieldViol = 0.0;
    if (cFin > 0 && Number.isFinite(cMaxBoundRaw)) {
      fieldViol += Math.max(0.0, -cMin - tol) + Math.max(0.0, cMax - cMaxBoundRaw - tol);
    }
    if (gFin > 0 && Number.isFinite(gMaxBoundRaw)) {
      fieldViol += Math.max(0.0, -gMin - tol) + Math.max(0.0, gMax - gMaxBoundRaw - tol);
    }
    if (pFin > 0 && Number.isFinite(pMaxBoundRaw)) {
      fieldViol += Math.max(0.0, -pMin - tol) + Math.max(0.0, pMax - pMaxBoundRaw - tol);
    }
    if (hFin > 0) {
      fieldViol += Math.max(0.0, -hMin - tol);
    }

    var phViol = Math.max(0.0, cfg.pH_floor - pHMin - tol) + Math.max(0.0, pHMax - cfg.pH_bath - tol);
    var cellViol = Math.max(0.0, -pIntMin - tol) +
      Math.max(0.0, Math.abs(this._lastDeltaWMit) - tol) +
      Math.max(0.0, Math.abs(this._lastDeltaMDrugMit) - tol);

    var R_cons = nonfiniteViolation + rateViol + fieldViol + phViol + cellViol;

    return {
      cMin: cMin,
      cMax: cMax,
      cMaxBound: Math.max(cMaxBoundRaw, 1e-9),
      gMin: gMin,
      gMax: gMax,
      gMaxBound: Math.max(gMaxBoundRaw, 1e-9),
      hMin: hMin,
      hMax: hMax,
      pMin: pMin,
      pMax: pMax,
      pMaxBound: Math.max(pMaxBoundRaw, 1e-9),
      pH_min: pHMin,
      pH_max: pHMax,
      pIntMin: pIntMin,
      pIntMax: pIntMax,
      zMaxAbs: zMaxAbs,
      B_z: this.weights.B_z,
      R_cons: R_cons
    };
  };

  // ============================================================================
  // Mode 5: CardiacTANCell (709p) & 4V Human BOCF Electrophysiology Simulator
  // ============================================================================

  var DEFAULT_BOCF_PARAMS = Object.freeze({
    u_o: 0.0,
    u_u: 1.55,
    theta_v: 0.30,
    theta_w: 0.13,
    theta_vm: 0.006,
    theta_o: 0.006,
    u_max_cap: 2.0,
    tau_v1m: 60.0,
    tau_v2m: 1150.0,
    tau_vp: 1.4506,
    tau_fi: 0.11,
    tau_o1: 400.0,
    tau_o2: 6.0,
    tau_so1: 30.0181,
    tau_so2: 0.9957,
    k_so: 2.0458,
    u_so: 0.65,
    g_Ks: 0.50,
    tau_s1: 18.0,
    tau_s2: 360.0,
    k_s_act: 8.0,
    u_s_act: 0.35,
    tau_w1m: 60.0,
    tau_w2m: 15.0,
    k_wm: 65.0,
    u_wm: 0.03,
    tau_wp_lo: 28.0,
    tau_wp_hi: 115.0,
    k_wp: 12.0,
    u_wp: 0.78,
    tau_winf: 0.07,
    w_infstar: 0.94,
    w_win_amp: 0.75,
    k_w_rec: 10.0,
    u_w_rec: 0.62,
    u_d: 0.62,
    k_d: 14.0,
    j_si_scale: 1.45,
    tau_si: 1.8875,
    u_ca_rev: 1.62,
    u_ca_ref: 0.90
  });

  var CARDIAC_DEFAULTS = Object.freeze({
    Nx: 64,
    Ny: 64,
    dx: 0.052,
    dt_ep: 0.05,
    dt_macro: 0.25,
    bcl_ms: 1000.0,
    substepsPerStep: 80,
    D_par_aniso: 0.0016,
    D_perp_aniso: 0.0004,
    D_iso: 0.0010,
    theta: 0.0,
    V_o2_cap: 0.0040,
    u_max_cap: 2.0,
    G_KR_MIN: 0.15,
    G_KR_MAX: 1.20,
    G_CAL_MIN: 0.50,
    G_CAL_MAX: 1.80,
    D_FIB_MIN: 0.10,
    D_FIB_MAX: 1.00,
    W: 5,
    d_u: 6,
    d_z: 5,
    d_out: 4
  });

  var CARDIAC_PRESETS = Object.freeze({
    healthy_control: Object.freeze({
      name: 'healthy_control',
      label: 'Healthy Control',
      b_hERG: 0.00,
      c_O2: 0.96,
      stretch: 0.10
    }),
    herg_blockade: Object.freeze({
      name: 'herg_blockade',
      label: 'hERG Blockade — Long-QT / EAD',
      b_hERG: 0.82,
      c_O2: 0.42,
      stretch: 0.64
    }),
    s1s2_spiral: Object.freeze({
      name: 's1s2_spiral',
      label: 'S1-S2 Premature Beat -> Spiral Reentry',
      b_hERG: 0.78,
      c_O2: 0.45,
      stretch: 0.60
    })
  });

  function prepareCardiacWeights(bundleOrModel) {
    if (!bundleOrModel || typeof bundleOrModel !== 'object') {
      throw new Error('bundleOrModel must be a non-null object');
    }
    if (bundleOrModel._prepared === true) {
      if (bundleOrModel._kind === 'Cardiac') {
        return bundleOrModel;
      }
      throw new Error('Expected Cardiac weights, got prepared ' + bundleOrModel._kind + ' weights');
    }

    var src = bundleOrModel.cardiac_709 ? bundleOrModel.cardiac_709 : bundleOrModel;
    if (src._prepared === true) {
      return src;
    }

    var sd = src.state_dict ? src.state_dict : src;
    var cfg = src.config || {};
    var W = Number(cfg.W !== undefined ? cfg.W : CARDIAC_DEFAULTS.W);
    var d_u = Number(cfg.d_u !== undefined ? cfg.d_u : CARDIAC_DEFAULTS.d_u);
    var d_z = Number(cfg.d_z !== undefined ? cfg.d_z : CARDIAC_DEFAULTS.d_z);
    var d_out = Number(cfg.d_out !== undefined ? cfg.d_out : CARDIAC_DEFAULTS.d_out);
    var h_state = Number(cfg.h_state !== undefined ? cfg.h_state : 16);
    var h_ro = Number(cfg.h_ro !== undefined ? cfg.h_ro : 12);

    var V_o2_cap = Number(cfg.V_o2_cap !== undefined ? cfg.V_o2_cap : CARDIAC_DEFAULTS.V_o2_cap);
    var G_KR_MIN = Number(cfg.G_KR_MIN !== undefined ? cfg.G_KR_MIN : CARDIAC_DEFAULTS.G_KR_MIN);
    var G_KR_MAX = Number(cfg.G_KR_MAX !== undefined ? cfg.G_KR_MAX : CARDIAC_DEFAULTS.G_KR_MAX);
    var G_CAL_MIN = Number(cfg.G_CAL_MIN !== undefined ? cfg.G_CAL_MIN : CARDIAC_DEFAULTS.G_CAL_MIN);
    var G_CAL_MAX = Number(cfg.G_CAL_MAX !== undefined ? cfg.G_CAL_MAX : CARDIAC_DEFAULTS.G_CAL_MAX);
    var D_FIB_MIN = Number(cfg.D_FIB_MIN !== undefined ? cfg.D_FIB_MIN : CARDIAC_DEFAULTS.D_FIB_MIN);
    var D_FIB_MAX = Number(cfg.D_FIB_MAX !== undefined ? cfg.D_FIB_MAX : CARDIAC_DEFAULTS.D_FIB_MAX);
    var lambdaMaxRaw = cfg.lambda_max !== undefined ? cfg.lambda_max : null;
    var lambda_max = lambdaMaxRaw === null ? null : Number(lambdaMaxRaw);
    if (lambda_max !== null && (!Number.isFinite(lambda_max) || lambda_max < 0.10)) {
      throw new Error('lambda_max must be finite and >= 0.10');
    }

    var epsRaw = flatten1DToFloat64(sd['eps_raw']);
    var gammaRaw = flatten1DToFloat64(sd['gamma_raw']);
    var alphaZRaw = flatten1DToFloat64(sd['alpha_z_raw']);
    var lambdaRaw = flatten1DToFloat64(sd['lambda_raw']);

    var eps = new Float64Array(d_u);
    for (var i = 0; i < d_u; i++) eps[i] = softplus(epsRaw[i]);

    var gamma = new Float64Array(2);
    for (var g = 0; g < 2; g++) gamma[g] = softplus(gammaRaw[g]);

    var alpha_z = new Float64Array(d_z);
    var lam = new Float64Array(d_z);
    var B_z = 0.0;
    for (var j = 0; j < d_z; j++) {
      alpha_z[j] = softplus(alphaZRaw[j]);
      var l = 0.10 + softplus(lambdaRaw[j]);
      if (lambda_max !== null && l > lambda_max) l = lambda_max;
      lam[j] = l;
      var ratio = alpha_z[j] / Math.max(l, 1e-12);
      if (ratio > B_z) B_z = ratio;
    }

    return {
      _prepared: true,
      _kind: 'Cardiac',
      n_params: src.n_params !== undefined ? Number(src.n_params) : 709,
      fp32_bytes: src.fp32_bytes !== undefined ? Number(src.fp32_bytes) : 2836,
      sha256_fp32_weights: src.sha256_fp32_weights || null,
      W: W,
      d_u: d_u,
      d_z: d_z,
      d_out: d_out,
      h_state: h_state,
      h_ro: h_ro,
      V_o2_cap: V_o2_cap,
      G_KR_MIN: G_KR_MIN,
      G_KR_MAX: G_KR_MAX,
      G_KR_SPAN: G_KR_MAX - G_KR_MIN,
      G_CAL_MIN: G_CAL_MIN,
      G_CAL_MAX: G_CAL_MAX,
      G_CAL_SPAN: G_CAL_MAX - G_CAL_MIN,
      D_FIB_MIN: D_FIB_MIN,
      D_FIB_MAX: D_FIB_MAX,
      D_FIB_SPAN: D_FIB_MAX - D_FIB_MIN,
      lambda_max: lambda_max,
      B_z: B_z,
      eps: eps,
      gamma: gamma,
      alpha_z: alpha_z,
      lam: lam,
      q_w0: flatten1DToFloat64(sd['q_projs.0.weight'][0]),
      q_b0: Number(sd['q_projs.0.bias'][0]),
      q_w1: flatten1DToFloat64(sd['q_projs.1.weight'][0]),
      q_b1: Number(sd['q_projs.1.bias'][0]),
      k_w0: flatten1DToFloat64(sd['k_projs.0.weight'][0]),
      k_b0: Number(sd['k_projs.0.bias'][0]),
      k_w1: flatten1DToFloat64(sd['k_projs.1.weight'][0]),
      k_b1: Number(sd['k_projs.1.bias'][0]),
      v_w0: flatten2DToFloat64(sd['v_projs.0.weight'], 2, d_u),
      v_b0: flatten1DToFloat64(sd['v_projs.0.bias']),
      v_w1: flatten2DToFloat64(sd['v_projs.1.weight'], 2, d_u),
      v_b1: flatten1DToFloat64(sd['v_projs.1.bias']),
      W_s: flatten2DToFloat64(sd['W_s.weight'], 4, d_u),
      state_w0: flatten2DToFloat64(sd['state_mlp.0.weight'], h_state, d_u + 8 + d_z),
      state_b0: flatten1DToFloat64(sd['state_mlp.0.bias']),
      state_w1: flatten2DToFloat64(sd['state_mlp.2.weight'], d_z, h_state),
      state_b1: flatten1DToFloat64(sd['state_mlp.2.bias']),
      ro_w0: flatten2DToFloat64(sd['readout_mlp.0.weight'], h_ro, d_z + d_u),
      ro_b0: flatten1DToFloat64(sd['readout_mlp.0.bias']),
      ro_w1: flatten2DToFloat64(sd['readout_mlp.2.weight'], d_out, h_ro),
      ro_b1: flatten1DToFloat64(sd['readout_mlp.2.bias'])
    };
  }

  function _cardiacForwardStepCore(
    uFlat, zFlat, HFlat, nCells, dt, pw, useExpEuler,
    zNextOut, HNextOut, vO2Out, gKrOut, gCaLOut, dFibOut
  ) {
    var W = pw.W;
    var invW = 1.0 / W;
    var eps = pw.eps;
    var eps0 = eps[0], eps1 = eps[1], eps2 = eps[2], eps3 = eps[3], eps4 = eps[4], eps5 = eps[5];
    var g0 = pw.gamma[0];
    var g1 = pw.gamma[1];

    var qw0 = pw.q_w0, qb0 = pw.q_b0;
    var qw1 = pw.q_w1, qb1 = pw.q_b1;
    var kw0 = pw.k_w0, kb0 = pw.k_b0;
    var kw1 = pw.k_w1, kb1 = pw.k_b1;
    var vw0 = pw.v_w0, vb0 = pw.v_b0;
    var vw1 = pw.v_w1, vb1 = pw.v_b1;
    var Ws = pw.W_s;
    var sw0 = pw.state_w0, sb0 = pw.state_b0;
    var sw1 = pw.state_w1, sb1 = pw.state_b1;
    var az = pw.alpha_z, lam = pw.lam;
    var row0 = pw.ro_w0, rob0 = pw.ro_b0;
    var row1 = pw.ro_w1, rob1 = pw.ro_b1;

    var V_o2_cap = pw.V_o2_cap;
    var G_KR_MIN = pw.G_KR_MIN, G_KR_SPAN = pw.G_KR_SPAN;
    var G_CAL_MIN = pw.G_CAL_MIN, G_CAL_SPAN = pw.G_CAL_SPAN;
    var D_FIB_MIN = pw.D_FIB_MIN, D_FIB_SPAN = pw.D_FIB_SPAN;

    var dec0 = 0.0, dec1 = 0.0, dec2 = 0.0, dec3 = 0.0, dec4 = 0.0;
    var sc0 = 0.0, sc1 = 0.0, sc2 = 0.0, sc3 = 0.0, sc4 = 0.0;
    if (useExpEuler) {
      var lk, xl;
      lk = lam[0]; xl = lk * dt;
      dec0 = Math.exp(-xl);
      sc0 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[1]; xl = lk * dt;
      dec1 = Math.exp(-xl);
      sc1 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[2]; xl = lk * dt;
      dec2 = Math.exp(-xl);
      sc2 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[3]; xl = lk * dt;
      dec3 = Math.exp(-xl);
      sc3 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);

      lk = lam[4]; xl = lk * dt;
      dec4 = Math.exp(-xl);
      sc4 = xl > 1e-6 ? -Math.expm1(-xl) / Math.max(lk, 1e-12) : dt * (1.0 - 0.5 * xl + (xl * xl) / 6.0);
    }

    var l0 = W <= 64 ? _logits0 : new Float64Array(W);
    var l1 = W <= 64 ? _logits1 : new Float64Array(W);
    var strideH = W * 6;

    for (var i = 0; i < nCells; i++) {
      var off6 = i * 6;
      var off5 = i * 5;
      var offH = i * strideH;

      var u0 = uFlat[off6];
      var u1 = uFlat[off6 + 1];
      var u2 = uFlat[off6 + 2];
      var u3 = uFlat[off6 + 3];
      var u4 = uFlat[off6 + 4];
      var u5 = uFlat[off6 + 5];

      var z0 = zFlat[off5];
      var z1 = zFlat[off5 + 1];
      var z2 = zFlat[off5 + 2];
      var z3 = zFlat[off5 + 3];
      var z4 = zFlat[off5 + 4];

      var sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0, sum4 = 0.0, sum5 = 0.0;
      for (var tIdx = 0; tIdx < W; tIdx++) {
        var dst = offH + tIdx * 6;
        var h0, h1, h2, h3, h4, h5;
        if (tIdx < W - 1) {
          var src = offH + (tIdx + 1) * 6;
          h0 = HFlat[src];
          h1 = HFlat[src + 1];
          h2 = HFlat[src + 2];
          h3 = HFlat[src + 3];
          h4 = HFlat[src + 4];
          h5 = HFlat[src + 5];
        } else {
          h0 = u0;
          h1 = u1;
          h2 = u2;
          h3 = u3;
          h4 = u4;
          h5 = u5;
        }
        HNextOut[dst] = h0;
        HNextOut[dst + 1] = h1;
        HNextOut[dst + 2] = h2;
        HNextOut[dst + 3] = h3;
        HNextOut[dst + 4] = h4;
        HNextOut[dst + 5] = h5;
        sum0 += h0;
        sum1 += h1;
        sum2 += h2;
        sum3 += h3;
        sum4 += h4;
        sum5 += h5;
      }

      var S0 = u0 - sum0 * invW - eps0; if (S0 < 0.0) S0 = 0.0;
      var S1 = u1 - sum1 * invW - eps1; if (S1 < 0.0) S1 = 0.0;
      var S2 = u2 - sum2 * invW - eps2; if (S2 < 0.0) S2 = 0.0;
      var S3 = u3 - sum3 * invW - eps3; if (S3 < 0.0) S3 = 0.0;
      var S4 = u4 - sum4 * invW - eps4; if (S4 < 0.0) S4 = 0.0;
      var S5 = u5 - sum5 * invW - eps5; if (S5 < 0.0) S5 = 0.0;

      var q0 = qb0 +
        qw0[0] * z0 + qw0[1] * z1 + qw0[2] * z2 + qw0[3] * z3 + qw0[4] * z4 +
        qw0[5] * u0 + qw0[6] * u1 + qw0[7] * u2 + qw0[8] * u3 + qw0[9] * u4 + qw0[10] * u5;
      var q1 = qb1 +
        qw1[0] * z0 + qw1[1] * z1 + qw1[2] * z2 + qw1[3] * z3 + qw1[4] * z4 +
        qw1[5] * u0 + qw1[6] * u1 + qw1[7] * u2 + qw1[8] * u3 + qw1[9] * u4 + qw1[10] * u5;

      var max0 = -Infinity;
      var max1 = -Infinity;
      for (var tIdx2 = 0; tIdx2 < W; tIdx2++) {
        var ptr = offH + tIdx2 * 6;
        var kh0 = HNextOut[ptr];
        var kh1 = HNextOut[ptr + 1];
        var kh2 = HNextOut[ptr + 2];
        var kh3 = HNextOut[ptr + 3];
        var kh4 = HNextOut[ptr + 4];
        var kh5 = HNextOut[ptr + 5];

        var k0 = kb0 + kw0[0] * kh0 + kw0[1] * kh1 + kw0[2] * kh2 + kw0[3] * kh3 + kw0[4] * kh4 + kw0[5] * kh5;
        var k1 = kb1 + kw1[0] * kh0 + kw1[1] * kh1 + kw1[2] * kh2 + kw1[3] * kh3 + kw1[4] * kh4 + kw1[5] * kh5;

        var d0 = q0 - k0;
        var d1 = q1 - k1;
        var v0 = -g0 * d0 * d0;
        var v1 = -g1 * d1 * d1;
        l0[tIdx2] = v0;
        l1[tIdx2] = v1;
        if (v0 > max0) max0 = v0;
        if (v1 > max1) max1 = v1;
      }

      var sumE0 = 0.0;
      var sumE1 = 0.0;
      for (var tIdx3 = 0; tIdx3 < W; tIdx3++) {
        var e0 = Math.exp(l0[tIdx3] - max0);
        var e1 = Math.exp(l1[tIdx3] - max1);
        l0[tIdx3] = e0;
        l1[tIdx3] = e1;
        sumE0 += e0;
        sumE1 += e1;
      }

      var invSE0 = 1.0 / sumE0;
      var invSE1 = 1.0 / sumE1;
      var c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
      for (var tIdx4 = 0; tIdx4 < W; tIdx4++) {
        var a0 = l0[tIdx4] * invSE0;
        var a1 = l1[tIdx4] * invSE1;
        var ptr4 = offH + tIdx4 * 6;
        var vh0 = HNextOut[ptr4];
        var vh1 = HNextOut[ptr4 + 1];
        var vh2 = HNextOut[ptr4 + 2];
        var vh3 = HNextOut[ptr4 + 3];
        var vh4 = HNextOut[ptr4 + 4];
        var vh5 = HNextOut[ptr4 + 5];

        var v00 = vb0[0] + vw0[0] * vh0 + vw0[1] * vh1 + vw0[2] * vh2 + vw0[3] * vh3 + vw0[4] * vh4 + vw0[5] * vh5;
        var v01 = vb0[1] + vw0[6] * vh0 + vw0[7] * vh1 + vw0[8] * vh2 + vw0[9] * vh3 + vw0[10] * vh4 + vw0[11] * vh5;
        var v10 = vb1[0] + vw1[0] * vh0 + vw1[1] * vh1 + vw1[2] * vh2 + vw1[3] * vh3 + vw1[4] * vh4 + vw1[5] * vh5;
        var v11 = vb1[1] + vw1[6] * vh0 + vw1[7] * vh1 + vw1[8] * vh2 + vw1[9] * vh3 + vw1[10] * vh4 + vw1[11] * vh5;

        c0 += a0 * v00;
        c1 += a0 * v01;
        c2 += a1 * v10;
        c3 += a1 * v11;
      }

      var g_0 = Math.tanh(Ws[0] * S0 + Ws[1] * S1 + Ws[2] * S2 + Ws[3] * S3 + Ws[4] * S4 + Ws[5] * S5);
      var g_1 = Math.tanh(Ws[6] * S0 + Ws[7] * S1 + Ws[8] * S2 + Ws[9] * S3 + Ws[10] * S4 + Ws[11] * S5);
      var g_2 = Math.tanh(Ws[12] * S0 + Ws[13] * S1 + Ws[14] * S2 + Ws[15] * S3 + Ws[16] * S4 + Ws[17] * S5);
      var g_3 = Math.tanh(Ws[18] * S0 + Ws[19] * S1 + Ws[20] * S2 + Ws[21] * S3 + Ws[22] * S4 + Ws[23] * S5);
      var as0 = g_0 * c0;
      var as1 = g_1 * c1;
      var as2 = g_2 * c2;
      var as3 = g_3 * c3;

      var phi0 = sb1[0], phi1 = sb1[1], phi2 = sb1[2], phi3 = sb1[3], phi4 = sb1[4];
      for (var h = 0; h < 16; h++) {
        var wOff = h * 19;
        var acc = sb0[h] +
          sw0[wOff] * u0 + sw0[wOff + 1] * u1 + sw0[wOff + 2] * u2 +
          sw0[wOff + 3] * u3 + sw0[wOff + 4] * u4 + sw0[wOff + 5] * u5 +
          sw0[wOff + 6] * c0 + sw0[wOff + 7] * c1 + sw0[wOff + 8] * c2 + sw0[wOff + 9] * c3 +
          sw0[wOff + 10] * as0 + sw0[wOff + 11] * as1 + sw0[wOff + 12] * as2 + sw0[wOff + 13] * as3 +
          sw0[wOff + 14] * z0 + sw0[wOff + 15] * z1 + sw0[wOff + 16] * z2 + sw0[wOff + 17] * z3 + sw0[wOff + 18] * z4;
        var act = Math.tanh(acc);
        phi0 += sw1[h] * act;
        phi1 += sw1[16 + h] * act;
        phi2 += sw1[32 + h] * act;
        phi3 += sw1[48 + h] * act;
        phi4 += sw1[64 + h] * act;
      }

      var p0 = Math.tanh(phi0);
      var p1 = Math.tanh(phi1);
      var p2 = Math.tanh(phi2);
      var p3 = Math.tanh(phi3);
      var p4 = Math.tanh(phi4);

      var zn0, zn1, zn2, zn3, zn4;
      if (useExpEuler) {
        zn0 = dec0 * z0 + sc0 * (az[0] * p0);
        zn1 = dec1 * z1 + sc1 * (az[1] * p1);
        zn2 = dec2 * z2 + sc2 * (az[2] * p2);
        zn3 = dec3 * z3 + sc3 * (az[3] * p3);
        zn4 = dec4 * z4 + sc4 * (az[4] * p4);
      } else {
        zn0 = z0 + dt * (-lam[0] * z0 + az[0] * p0);
        zn1 = z1 + dt * (-lam[1] * z1 + az[1] * p1);
        zn2 = z2 + dt * (-lam[2] * z2 + az[2] * p2);
        zn3 = z3 + dt * (-lam[3] * z3 + az[3] * p3);
        zn4 = z4 + dt * (-lam[4] * z4 + az[4] * p4);
      }

      zNextOut[off5] = zn0;
      zNextOut[off5 + 1] = zn1;
      zNextOut[off5 + 2] = zn2;
      zNextOut[off5 + 3] = zn3;
      zNextOut[off5 + 4] = zn4;

      var lo0 = rob1[0], lo1 = rob1[1], lo2 = rob1[2], lo3 = rob1[3];
      for (var r = 0; r < 12; r++) {
        var rOff = r * 11;
        var rAcc = rob0[r] +
          row0[rOff] * zn0 + row0[rOff + 1] * zn1 + row0[rOff + 2] * zn2 + row0[rOff + 3] * zn3 + row0[rOff + 4] * zn4 +
          row0[rOff + 5] * u0 + row0[rOff + 6] * u1 + row0[rOff + 7] * u2 +
          row0[rOff + 8] * u3 + row0[rOff + 9] * u4 + row0[rOff + 10] * u5;
        var rAct = Math.tanh(rAcc);
        lo0 += row1[r] * rAct;
        lo1 += row1[12 + r] * rAct;
        lo2 += row1[24 + r] * rAct;
        lo3 += row1[36 + r] * rAct;
      }

      vO2Out[i] = V_o2_cap * sigmoid(lo0);
      gKrOut[i] = G_KR_MIN + G_KR_SPAN * sigmoid(lo1);
      gCaLOut[i] = G_CAL_MIN + G_CAL_SPAN * sigmoid(lo2);
      dFibOut[i] = D_FIB_MIN + D_FIB_SPAN * sigmoid(lo3);
    }
  }

  function cardiacForwardStep(u, z, H, dt, preparedWeights, integratorMode, outBuffers) {
    var pw = prepareCardiacWeights(preparedWeights);
    var mode = integratorMode === undefined ? 'exp_euler' : String(integratorMode);
    if (mode !== 'euler' && mode !== 'exp_euler') {
      throw new Error("Unsupported integratorMode: " + mode + "; expected 'euler' or 'exp_euler'.");
    }
    var useExpEuler = mode === 'exp_euler';
    var W = pw.W;

    var nCells;
    if (outBuffers && typeof outBuffers.nCells === 'number') {
      nCells = outBuffers.nCells | 0;
    } else if (Array.isArray(u) && u.length > 0 && Array.isArray(u[0])) {
      nCells = u.length;
    } else {
      nCells = (u.length / 6) | 0;
    }

    var uFlat = _normalizeBatchInput2D(u, nCells, 6);
    var zFlat = _normalizeBatchInput2D(z, nCells, 5);
    var HFlat = _normalizeBatchInput3D(H, nCells, W, 6);

    var z_next = (outBuffers && outBuffers.z_next) ? outBuffers.z_next : new Float64Array(nCells * 5);
    var H_next = (outBuffers && outBuffers.H_next) ? outBuffers.H_next : new Float64Array(nCells * W * 6);
    var V_o2 = (outBuffers && outBuffers.V_o2) ? outBuffers.V_o2 : new Float64Array(nCells);
    var g_Kr_factor = (outBuffers && outBuffers.g_Kr_factor) ? outBuffers.g_Kr_factor : new Float64Array(nCells);
    var g_CaL_factor = (outBuffers && outBuffers.g_CaL_factor) ? outBuffers.g_CaL_factor : new Float64Array(nCells);
    var D_fibrosis_factor = (outBuffers && outBuffers.D_fibrosis_factor) ? outBuffers.D_fibrosis_factor : new Float64Array(nCells);

    if (nCells > 0) {
      _cardiacForwardStepCore(
        uFlat, zFlat, HFlat, nCells, Number(dt), pw, useExpEuler,
        z_next, H_next, V_o2, g_Kr_factor, g_CaL_factor, D_fibrosis_factor
      );
    }

    return {
      z_next: z_next,
      H_next: H_next,
      V_o2: V_o2,
      g_Kr_factor: g_Kr_factor,
      g_CaL_factor: g_CaL_factor,
      D_fibrosis_factor: D_fibrosis_factor
    };
  }

  function bocfIonicStepScalar(u, v, w, s, gKr, gCaL, istim, luTerm, dtEp, params) {
    var p = params || DEFAULT_BOCF_PARAMS;
    var gkr = gKr !== undefined ? Number(gKr) : 1.0;
    var gcal = gCaL !== undefined ? Number(gCaL) : 1.0;
    var i_stim = istim !== undefined ? Number(istim) : 0.0;
    var lu = luTerm !== undefined ? Number(luTerm) : 0.0;
    var dt = dtEp !== undefined ? Number(dtEp) : 0.05;

    var h_vm = u >= p.theta_vm ? 1.0 : 0.0;
    var h_v = u >= p.theta_v ? 1.0 : 0.0;
    var h_w = u >= p.theta_w ? 1.0 : 0.0;
    var h_o = u >= p.theta_o ? 1.0 : 0.0;

    var tau_vm = (1.0 - h_vm) * p.tau_v1m + h_vm * p.tau_v2m;
    var v_inf = u < p.theta_vm ? 1.0 : 0.0;

    var tau_wm = p.tau_w1m + 0.5 * (p.tau_w2m - p.tau_w1m) * (1.0 + Math.tanh(p.k_wm * (u - p.u_wm)));
    var w_inf_rest = clamp((1.0 - h_o) * (1.0 - u / p.tau_winf) + h_o * p.w_infstar, 0.0, 1.0);
    var w_inf_plat = clamp(p.w_win_amp * 0.5 * (1.0 - Math.tanh(p.k_w_rec * (u - p.u_w_rec))), 0.0, 1.0);

    var tau_wp_eff = p.tau_wp_lo + 0.5 * (p.tau_wp_hi - p.tau_wp_lo) * (1.0 + Math.tanh(p.k_wp * (u - p.u_wp)));
    var tau_so = p.tau_so1 + 0.5 * (p.tau_so2 - p.tau_so1) * (1.0 + Math.tanh(p.k_so * (u - p.u_so)));
    var tau_s = (1.0 - h_w) * p.tau_s1 + h_w * p.tau_s2;
    var s_inf = 0.5 * (1.0 + Math.tanh(p.k_s_act * (u - p.u_s_act)));
    var tau_o = (1.0 - h_o) * p.tau_o1 + h_o * p.tau_o2;

    var v_next = h_v < 0.5
      ? v_inf + (v - v_inf) * Math.exp(-dt / tau_vm)
      : v * Math.exp(-dt / p.tau_vp);
    v_next = clamp(v_next, 0.0, 1.0);

    var w_next = h_w < 0.5
      ? w_inf_rest + (w - w_inf_rest) * Math.exp(-dt / tau_wm)
      : w_inf_plat + (w - w_inf_plat) * Math.exp(-dt / tau_wp_eff);
    w_next = clamp(w_next, 0.0, 1.0);

    var s_next = clamp(s_inf + (s - s_inf) * Math.exp(-dt / tau_s), 0.0, 1.0);

    var j_fi = -v_next * h_v * (u - p.theta_v) * (p.u_u - u) / p.tau_fi;
    var s4 = s_next * s_next;
    s4 = s4 * s4;
    var j_so = (u - p.u_o) * (1.0 - h_w) / tau_o + gkr * h_w / tau_so + p.g_Ks * h_w * s4 * u;

    var c_drive = u <= p.u_ca_ref ? 1.0 : Math.max(0.0, (p.u_ca_rev - u) / (p.u_ca_rev - p.u_ca_ref));
    var d_inf = 0.5 * (1.0 + Math.tanh(p.k_d * (u - p.u_d)));
    var j_si = -gcal * p.j_si_scale * h_w * w_next * d_inf * c_drive / p.tau_si;

    var u_next = clamp(u + dt * (lu + i_stim - (j_fi + j_so + j_si)), 0.0, p.u_max_cap);
    return { u: u_next, v: v_next, w: w_next, s: s_next };
  }

  function computeAPD90WithStatus(uTrace, dtMs) {
    var n = uTrace ? uTrace.length : 0;
    var dt = Number(dtMs);
    if (n < 2 || !(dt > 0.0)) {
      return {
        apd90Ms: 0.0, apd90_ms: 0.0,
        repolarized: false,
        incompleteRepolarization: true, incomplete_repolarization: true,
        uRest: n > 0 ? Number(uTrace[0]) : 0.0, u_rest: n > 0 ? Number(uTrace[0]) : 0.0,
        uPeak: 0.0, u_peak: 0.0,
        u90: 0.0
      };
    }

    var uRest = Number(uTrace[0]);
    var uPeak = -Infinity;
    for (var i = 0; i < n; i++) {
      var val = Number(uTrace[i]);
      if (val > uPeak) uPeak = val;
    }

    if (uRest >= 0.25 || (uPeak - uRest) < 0.50) {
      var u90Guard = uRest + 0.10 * Math.max(0.0, uPeak - uRest);
      return {
        apd90Ms: 0.0, apd90_ms: 0.0,
        repolarized: false,
        incompleteRepolarization: true, incomplete_repolarization: true,
        uRest: uRest, u_rest: uRest,
        uPeak: uPeak, u_peak: uPeak,
        u90: u90Guard
      };
    }

    var u90 = uRest + 0.10 * (uPeak - uRest);
    var iFirst = -1;
    var iLast = -1;
    for (var j = 0; j < n; j++) {
      if (uTrace[j] > u90) {
        if (iFirst === -1) iFirst = j;
        iLast = j;
      }
    }

    if (iFirst === -1) {
      return {
        apd90Ms: 0.0, apd90_ms: 0.0,
        repolarized: false,
        incompleteRepolarization: true, incomplete_repolarization: true,
        uRest: uRest, u_rest: uRest,
        uPeak: uPeak, u_peak: uPeak,
        u90: u90
      };
    }

    var tStart;
    if (iFirst > 0) {
      var denom1 = uTrace[iFirst] - uTrace[iFirst - 1];
      var frac1 = Math.abs(denom1) > 1e-15 ? (u90 - uTrace[iFirst - 1]) / denom1 : 0.0;
      tStart = ((iFirst - 1) + clamp(frac1, 0.0, 1.0)) * dt;
    } else {
      tStart = iFirst * dt;
    }

    var tEnd;
    if (iLast + 1 < n) {
      var denom2 = uTrace[iLast] - uTrace[iLast + 1];
      var frac2 = Math.abs(denom2) > 1e-15 ? (uTrace[iLast] - u90) / denom2 : 0.0;
      tEnd = (iLast + clamp(frac2, 0.0, 1.0)) * dt;
    } else {
      tEnd = iLast * dt;
    }

    var apd90Ms = Math.max(0.0, tEnd - tStart);
    var repolarized = uTrace[n - 1] <= u90;
    return {
      apd90Ms: apd90Ms, apd90_ms: apd90Ms,
      repolarized: repolarized,
      incompleteRepolarization: !repolarized, incomplete_repolarization: !repolarized,
      uRest: uRest, u_rest: uRest,
      uPeak: uPeak, u_peak: uPeak,
      u90: u90
    };
  }

  function computeAPD90(uTrace, dtMs) {
    return computeAPD90WithStatus(uTrace, dtMs).apd90_ms;
  }

  function detectEAD(uTrace, dtMs, optsOrSkip) {
    var notchSkipMs = 50.0, minEadAmp = 0.04, minDudt = 0.0005;
    if (optsOrSkip && typeof optsOrSkip === 'object') {
      if (optsOrSkip.notchSkipMs !== undefined) notchSkipMs = Number(optsOrSkip.notchSkipMs);
      if (optsOrSkip.minEadAmp !== undefined) minEadAmp = Number(optsOrSkip.minEadAmp);
      if (optsOrSkip.minDudt !== undefined) minDudt = Number(optsOrSkip.minDudt);
    } else if (optsOrSkip !== undefined) {
      notchSkipMs = Number(optsOrSkip);
      if (arguments[3] !== undefined) minEadAmp = Number(arguments[3]);
      if (arguments[4] !== undefined) minDudt = Number(arguments[4]);
    }

    var n = uTrace ? uTrace.length : 0;
    var dt = Number(dtMs);
    if (n < 4 || !(dt > 0.0)) {
      return {
        eadDetected: false, EAD_detected: false,
        eadAmplitude: 0.0, ead_amplitude: 0.0,
        eadMaxDudt: 0.0, ead_max_dudt: 0.0,
        eadPeakCount: 0, ead_peak_count: 0
      };
    }

    var idxPeak = 0;
    var peakVal = -Infinity;
    for (var i = 0; i < n; i++) {
      if (uTrace[i] > peakVal) {
        peakVal = uTrace[i];
        idxPeak = i;
      }
    }

    var skipSteps = Math.round(notchSkipMs / dt);
    var idxStart = Math.min(n - 2, idxPeak + Math.max(1, skipSteps));
    var invDt = 1.0 / dt;

    var idxRepol = -1;
    for (var j = idxStart; j < n - 1; j++) {
      var dv = (uTrace[j + 1] - uTrace[j]) * invDt;
      if (dv < -minDudt) {
        idxRepol = j;
        break;
      }
    }

    if (idxRepol === -1 || (n - idxRepol) < 3) {
      return {
        eadDetected: false, EAD_detected: false,
        eadAmplitude: 0.0, ead_amplitude: 0.0,
        eadMaxDudt: 0.0, ead_max_dudt: 0.0,
        eadPeakCount: 0, ead_peak_count: 0
      };
    }

    var uMinRun = uTrace[idxRepol];
    var eadAmplitude = 0.0;
    var eadMaxDudt = -Infinity;
    var eadPeakCount = 0;
    var inRebound = false;
    var localMin = uTrace[idxRepol];

    for (var k = idxRepol; k < n; k++) {
      var uv = uTrace[k];
      if (uv < uMinRun) uMinRun = uv;
      var reb = uv - uMinRun;
      if (reb > eadAmplitude) eadAmplitude = reb;
      if (k < n - 1) {
        var dudt = (uTrace[k + 1] - uv) * invDt;
        if (dudt > eadMaxDudt) eadMaxDudt = dudt;
      }
      if (k > idxRepol) {
        if (uv < localMin) {
          localMin = uv;
          if (inRebound) inRebound = false;
        } else if (!inRebound && (uv - localMin) >= minEadAmp) {
          eadPeakCount++;
          inRebound = true;
        } else if (inRebound && uv < localMin + 0.5 * minEadAmp) {
          inRebound = false;
        }
      }
    }

    var eadDetected = Boolean(eadAmplitude >= minEadAmp && eadMaxDudt >= minDudt);
    var clippedDudt = Math.max(0.0, eadMaxDudt);
    return {
      eadDetected: eadDetected, EAD_detected: eadDetected,
      eadAmplitude: eadAmplitude, ead_amplitude: eadAmplitude,
      eadMaxDudt: clippedDudt, ead_max_dudt: clippedDudt,
      eadPeakCount: eadPeakCount, ead_peak_count: eadPeakCount
    };
  }

  function runBocf0DBurst(gKr, gCaL, nBeats, bclMs, dtEp, stimAmp, stimDurMs, params) {
    var gkr = 1.0, gcal = 1.0, nb = 3, bcl = 1000.0, dt = 0.05, amp = 1.2, dur = 2.0, p = DEFAULT_BOCF_PARAMS;
    var u0 = 0.0, v0 = 1.0, w0 = 1.0, s0 = 0.0;
    if (gKr && typeof gKr === 'object') {
      var o = gKr;
      if (o.gKr !== undefined) gkr = Number(o.gKr);
      else if (o.g_Kr !== undefined) gkr = Number(o.g_Kr);
      if (o.gCaL !== undefined) gcal = Number(o.gCaL);
      else if (o.g_CaL !== undefined) gcal = Number(o.g_CaL);
      if (o.nBeats !== undefined) nb = o.nBeats | 0;
      else if (o.n_beats !== undefined) nb = o.n_beats | 0;
      if (o.bclMs !== undefined) bcl = Number(o.bclMs);
      else if (o.bcl_ms !== undefined) bcl = Number(o.bcl_ms);
      if (o.dtEp !== undefined) dt = Number(o.dtEp);
      else if (o.dt_ep !== undefined) dt = Number(o.dt_ep);
      if (o.stimAmp !== undefined) amp = Number(o.stimAmp);
      else if (o.stim_amp !== undefined) amp = Number(o.stim_amp);
      if (o.stimDurMs !== undefined) dur = Number(o.stimDurMs);
      else if (o.stim_dur_ms !== undefined) dur = Number(o.stim_dur_ms);
      if (o.params) p = o.params;
    } else {
      if (gKr !== undefined) gkr = Number(gKr);
      if (gCaL !== undefined) gcal = Number(gCaL);
      if (nBeats !== undefined) nb = nBeats | 0;
      if (bclMs !== undefined) bcl = Number(bclMs);
      if (dtEp !== undefined) dt = Number(dtEp);
      if (stimAmp !== undefined) amp = Number(stimAmp);
      if (stimDurMs !== undefined) dur = Number(stimDurMs);
      if (params) p = params;
    }

    var stepsPerBeat = Math.max(1, Math.round(bcl / dt));
    var totalSteps = nb * stepsPerBeat;
    var stimSteps = Math.max(1, Math.round(dur / dt));
    var lastStart = (nb - 1) * stepsPerBeat;

    var uAll = new Float64Array(totalSteps + 1);
    var vAll = new Float64Array(totalSteps + 1);
    var wAll = new Float64Array(totalSteps + 1);
    var sAll = new Float64Array(totalSteps + 1);

    var u = u0, v = v0, w = w0, s = s0;
    uAll[0] = u; vAll[0] = v; wAll[0] = w; sAll[0] = s;

    var u_o = p.u_o, u_u = p.u_u, theta_v = p.theta_v, theta_w = p.theta_w;
    var theta_vm = p.theta_vm, theta_o = p.theta_o, u_max_cap = p.u_max_cap;
    var tau_v1m = p.tau_v1m, tau_v2m = p.tau_v2m, tau_vp = p.tau_vp, tau_fi = p.tau_fi;
    var tau_o1 = p.tau_o1, tau_o2 = p.tau_o2, tau_so1 = p.tau_so1, tau_so2 = p.tau_so2;
    var k_so = p.k_so, u_so = p.u_so, g_Ks = p.g_Ks, tau_s1 = p.tau_s1, tau_s2 = p.tau_s2;
    var k_s_act = p.k_s_act, u_s_act = p.u_s_act;
    var tau_w1m = p.tau_w1m, tau_w2m = p.tau_w2m, k_wm = p.k_wm, u_wm = p.u_wm;
    var tau_wp_lo = p.tau_wp_lo, tau_wp_hi = p.tau_wp_hi, k_wp = p.k_wp, u_wp = p.u_wp;
    var tau_winf = p.tau_winf, w_infstar = p.w_infstar, w_win_amp = p.w_win_amp;
    var k_w_rec = p.k_w_rec, u_w_rec = p.u_w_rec;
    var u_d = p.u_d, k_d = p.k_d, j_si_scale = p.j_si_scale, tau_si = p.tau_si;
    var u_ca_rev = p.u_ca_rev, u_ca_ref = p.u_ca_ref;
    var caSpanInv = 1.0 / (u_ca_rev - u_ca_ref);

    for (var step = 0; step < totalSteps; step++) {
      var beatStep = step % stepsPerBeat;
      var i_stim = beatStep < stimSteps ? amp : 0.0;

      var h_vm = u >= theta_vm ? 1.0 : 0.0;
      var h_v = u >= theta_v ? 1.0 : 0.0;
      var h_w = u >= theta_w ? 1.0 : 0.0;
      var h_o = u >= theta_o ? 1.0 : 0.0;

      var tau_vm = (1.0 - h_vm) * tau_v1m + h_vm * tau_v2m;
      var v_inf = u < theta_vm ? 1.0 : 0.0;

      var tau_wm = tau_w1m + 0.5 * (tau_w2m - tau_w1m) * (1.0 + Math.tanh(k_wm * (u - u_wm)));
      var w_inf_rest = (1.0 - h_o) * (1.0 - u / tau_winf) + h_o * w_infstar;
      if (w_inf_rest < 0.0) w_inf_rest = 0.0; else if (w_inf_rest > 1.0) w_inf_rest = 1.0;

      var w_inf_plat = w_win_amp * 0.5 * (1.0 - Math.tanh(k_w_rec * (u - u_w_rec)));
      if (w_inf_plat < 0.0) w_inf_plat = 0.0; else if (w_inf_plat > 1.0) w_inf_plat = 1.0;

      var tau_wp_eff = tau_wp_lo + 0.5 * (tau_wp_hi - tau_wp_lo) * (1.0 + Math.tanh(k_wp * (u - u_wp)));
      var tau_so = tau_so1 + 0.5 * (tau_so2 - tau_so1) * (1.0 + Math.tanh(k_so * (u - u_so)));
      var tau_s = (1.0 - h_w) * tau_s1 + h_w * tau_s2;
      var s_inf = 0.5 * (1.0 + Math.tanh(k_s_act * (u - u_s_act)));
      var tau_o = (1.0 - h_o) * tau_o1 + h_o * tau_o2;

      v = h_v < 0.5 ? v_inf + (v - v_inf) * Math.exp(-dt / tau_vm) : v * Math.exp(-dt / tau_vp);
      if (v < 0.0) v = 0.0; else if (v > 1.0) v = 1.0;

      w = h_w < 0.5 ? w_inf_rest + (w - w_inf_rest) * Math.exp(-dt / tau_wm) : w_inf_plat + (w - w_inf_plat) * Math.exp(-dt / tau_wp_eff);
      if (w < 0.0) w = 0.0; else if (w > 1.0) w = 1.0;

      s = s_inf + (s - s_inf) * Math.exp(-dt / tau_s);
      if (s < 0.0) s = 0.0; else if (s > 1.0) s = 1.0;

      var j_fi = -v * h_v * (u - theta_v) * (u_u - u) / tau_fi;
      var s4 = s * s;
      s4 = s4 * s4;
      var j_so = (u - u_o) * (1.0 - h_w) / tau_o + gkr * h_w / tau_so + g_Ks * h_w * s4 * u;
      var c_drive = u <= u_ca_ref ? 1.0 : Math.max(0.0, (u_ca_rev - u) * caSpanInv);
      var d_inf = 0.5 * (1.0 + Math.tanh(k_d * (u - u_d)));
      var j_si = -gcal * j_si_scale * h_w * w * d_inf * c_drive / tau_si;

      u = u + dt * (i_stim - (j_fi + j_so + j_si));
      if (u < 0.0) u = 0.0; else if (u > u_max_cap) u = u_max_cap;

      uAll[step + 1] = u;
      vAll[step + 1] = v;
      wAll[step + 1] = w;
      sAll[step + 1] = s;
    }

    var uLast = uAll.subarray(lastStart);
    var apdInfo = computeAPD90WithStatus(uLast, dt);
    var eadInfo = detectEAD(uLast, dt);

    var stride = Math.max(1, Math.round(0.5 / dt));
    var refTrace = [];
    for (var idx = lastStart; idx <= totalSteps; idx += stride) {
      refTrace.push({
        tMs: (idx - lastStart) * dt,
        u: uAll[idx],
        v: vAll[idx],
        w: wAll[idx],
        s: sAll[idx]
      });
    }

    return {
      u_trace: uLast,
      u_all: uAll,
      v_all: vAll,
      w_all: wAll,
      s_all: sAll,
      refTrace: refTrace,
      apd90_ms: apdInfo.apd90_ms,
      repolarized: apdInfo.repolarized,
      incomplete_repolarization: apdInfo.incomplete_repolarization,
      u_peak: apdInfo.u_peak,
      u_rest: apdInfo.u_rest,
      u90: apdInfo.u90,
      EAD_detected: eadInfo.EAD_detected,
      ead_detected: eadInfo.ead_detected,
      ead_amplitude: eadInfo.ead_amplitude,
      ead_max_dudt: eadInfo.ead_max_dudt,
      ead_peak_count: eadInfo.ead_peak_count
    };
  }

  function _normalizeCardiacField(fieldOrScalar, N, name) {
    if (typeof fieldOrScalar === 'number') {
      var arr = new Float64Array(N);
      arr.fill(fieldOrScalar);
      return arr;
    }
    if (ArrayBuffer.isView(fieldOrScalar) || Array.isArray(fieldOrScalar)) {
      if (fieldOrScalar.length !== N) {
        throw new Error(name + ' length mismatch: ' + fieldOrScalar.length + ' vs ' + N);
      }
      return fieldOrScalar instanceof Float64Array ? fieldOrScalar : Float64Array.from(fieldOrScalar);
    }
    throw new Error('Invalid field ' + name);
  }

  function buildAnisotropicMyofibrilCSR(Nx, Ny, dx, theta, D_par, D_perp, D_fib, dt_ep) {
    var nx = Nx | 0;
    var ny = Ny | 0;
    var h = dx !== undefined ? Number(dx) : 0.052;
    var th = theta !== undefined ? theta : 0.0;
    var dPar = D_par !== undefined ? Number(D_par) : 0.0016;
    var dPerp = D_perp !== undefined ? Number(D_perp) : 0.0004;
    var dFib = D_fib !== undefined ? D_fib : 1.0;
    var dt = dt_ep !== undefined ? Number(dt_ep) : 0.05;

    if (nx <= 0 || ny <= 0) throw new Error('Nx and Ny must be positive');
    if (!(h > 0.0)) throw new Error('dx must be positive');
    if (dPar < 0.0 || dPerp < 0.0) throw new Error('D_par and D_perp must be non-negative');

    var N = nx * ny;
    var theta1d = _normalizeCardiacField(th, N, 'theta');
    var dfib1d = _normalizeCardiacField(dFib, N, 'D_fib');

    var wx = new Float64Array(N);
    var wy = new Float64Array(N);
    var wd1 = new Float64Array(N);
    var wd2 = new Float64Array(N);
    var dDiff = dPar - dPerp;

    for (var i = 0; i < N; i++) {
      var df = dfib1d[i];
      if (df < 0.0) throw new Error('D_fib must be non-negative');
      var ct = Math.cos(theta1d[i]);
      var st = Math.sin(theta1d[i]);
      var dxx = df * (dPerp + dDiff * ct * ct);
      var dyy = df * (dPerp + dDiff * st * st);
      var dxy = df * (dDiff * st * ct);
      var absDxy = Math.abs(dxy);
      var maxAllowed = Math.min(dxx, dyy);
      if (absDxy > maxAllowed && absDxy > 0.0) {
        dxy = dxy * (maxAllowed / absDxy);
        absDxy = Math.abs(dxy);
      }
      wx[i] = Math.max(0.0, dxx - absDxy);
      wy[i] = Math.max(0.0, dyy - absDxy);
      wd1[i] = Math.max(0.0, dxy);
      wd2[i] = Math.max(0.0, -dxy);
    }

    var inv2h2 = 1.0 / (2.0 * h * h);
    var rowPtr = new Int32Array(N + 1);
    var tmpCol = new Int32Array(N * 9);
    var tmpVal = new Float64Array(N * 9);
    var nnz = 0;
    var maxDiagAbs = 0.0;

    for (var ix = 0; ix < nx; ix++) {
      for (var iy = 0; iy < ny; iy++) {
        var u = ix * ny + iy;
        rowPtr[u] = nnz;
        var offSum = 0.0;
        var e;

        // Ordered strictly by column index j = jx * ny + jy
        if (ix > 0) {
          if (iy > 0) {
            e = (wd1[u] + wd1[u - ny - 1]) * inv2h2;
            if (e > 0.0) { tmpCol[nnz] = u - ny - 1; tmpVal[nnz++] = e; offSum += e; }
          }
          e = (wx[u] + wx[u - ny]) * inv2h2;
          if (e > 0.0) { tmpCol[nnz] = u - ny; tmpVal[nnz++] = e; offSum += e; }
          if (iy + 1 < ny) {
            e = (wd2[u] + wd2[u - ny + 1]) * inv2h2;
            if (e > 0.0) { tmpCol[nnz] = u - ny + 1; tmpVal[nnz++] = e; offSum += e; }
          }
        }

        if (iy > 0) {
          e = (wy[u] + wy[u - 1]) * inv2h2;
          if (e > 0.0) { tmpCol[nnz] = u - 1; tmpVal[nnz++] = e; offSum += e; }
        }

        var diagPos = nnz++;
        tmpCol[diagPos] = u;

        if (iy + 1 < ny) {
          e = (wy[u] + wy[u + 1]) * inv2h2;
          if (e > 0.0) { tmpCol[nnz] = u + 1; tmpVal[nnz++] = e; offSum += e; }
        }

        if (ix + 1 < nx) {
          if (iy > 0) {
            e = (wd2[u] + wd2[u + ny - 1]) * inv2h2;
            if (e > 0.0) { tmpCol[nnz] = u + ny - 1; tmpVal[nnz++] = e; offSum += e; }
          }
          e = (wx[u] + wx[u + ny]) * inv2h2;
          if (e > 0.0) { tmpCol[nnz] = u + ny; tmpVal[nnz++] = e; offSum += e; }
          if (iy + 1 < ny) {
            e = (wd1[u] + wd1[u + ny + 1]) * inv2h2;
            if (e > 0.0) { tmpCol[nnz] = u + ny + 1; tmpVal[nnz++] = e; offSum += e; }
          }
        }

        tmpVal[diagPos] = -offSum;
        if (offSum > maxDiagAbs) maxDiagAbs = offSum;
      }
    }
    rowPtr[N] = nnz;

    var colIdx = tmpCol.slice(0, nnz);
    var val = tmpVal.slice(0, nnz);
    var cflNumber = dt * maxDiagAbs;
    var nDiffSub = cflNumber < 0.90 ? 1 : Math.ceil(cflNumber / 0.85);

    return {
      Nx: nx,
      Ny: ny,
      N: N,
      dx: h,
      D_par: dPar,
      D_perp: dPerp,
      isUniformAxisAligned: (typeof th === 'number' && th === 0.0 && typeof dFib === 'number'),
      kx: (typeof th === 'number' && th === 0.0 && typeof dFib === 'number') ? (dFib * dPar) / (h * h) : 0.0,
      ky: (typeof th === 'number' && th === 0.0 && typeof dFib === 'number') ? (dFib * dPerp) / (h * h) : 0.0,
      rowPtr: rowPtr,
      colIdx: colIdx,
      val: val,
      maxDiagAbs: maxDiagAbs,
      cflNumber: cflNumber,
      nDiffSub: nDiffSub,
      dtDiff: dt / nDiffSub
    };
  }

  function verifyLaplacianInvariants(csr, tol) {
    var epsTol = tol !== undefined ? Number(tol) : 1e-12;
    var N = csr.N !== undefined ? (csr.N | 0) : (csr.rowPtr.length - 1);
    var rowPtr = csr.rowPtr;
    var colIdx = csr.colIdx;
    var val = csr.val;

    var rowsumMax = 0.0;
    var symErrMax = 0.0;
    var offdiagMin = Infinity;
    var diagMax = -Infinity;
    var nonfiniteCount = 0;

    for (var i = 0; i < N; i++) {
      var p0 = rowPtr[i];
      var p1 = rowPtr[i + 1];
      var rSum = 0.0;
      for (var p = p0; p < p1; p++) {
        var j = colIdx[p];
        var v = val[p];
        if (!Number.isFinite(v)) {
          nonfiniteCount++;
          continue;
        }
        rSum += v;
        if (j === i) {
          if (v > diagMax) diagMax = v;
        } else {
          if (v < offdiagMin) offdiagMin = v;
          // Binary search for (j, i)
          var lo = rowPtr[j];
          var hi = rowPtr[j + 1] - 1;
          var vT = 0.0;
          while (lo <= hi) {
            var mid = (lo + hi) >> 1;
            var cMid = colIdx[mid];
            if (cMid === i) { vT = val[mid]; break; }
            if (cMid < i) lo = mid + 1;
            else hi = mid - 1;
          }
          var sErr = Math.abs(v - vT);
          if (sErr > symErrMax) symErrMax = sErr;
        }
      }
      var absSum = Math.abs(rSum);
      if (absSum > rowsumMax) rowsumMax = absSum;
    }

    if (offdiagMin === Infinity) offdiagMin = 0.0;
    if (diagMax === -Infinity) diagMax = 0.0;

    var passed = (
      nonfiniteCount === 0 &&
      rowsumMax <= epsTol &&
      symErrMax <= epsTol &&
      offdiagMin >= -epsTol &&
      diagMax <= epsTol
    );

    return {
      passed: passed,
      rowsumMax: rowsumMax,
      symErrMax: symErrMax,
      offdiagMin: offdiagMin,
      diagMax: diagMax,
      nonfiniteCount: nonfiniteCount,
      nnz: val.length,
      maxDiagAbs: csr.maxDiagAbs
    };
  }

  function computeReentryMetrics(snapshots, uThresh, activeFracThresh) {
    var thresh = uThresh !== undefined ? Number(uThresh) : 0.25;
    var fracThresh = activeFracThresh !== undefined ? Number(activeFracThresh) : 0.05;
    var T = snapshots ? snapshots.length : 0;
    if (T < 1) {
      return {
        reentryActiveFraction: 0.0, reentry_active_fraction: 0.0,
        finalActiveFraction: 0.0, final_active_fraction: 0.0,
        activeFraction: 0.0,
        activeFracMax: 0.0, active_frac_max: 0.0,
        spatialSpan: 0.0, finalSpatialSpan: 0.0, final_spatial_span: 0.0,
        reentrySustained: false, reentry_sustained: false
      };
    }

    var sumFrac = 0.0;
    var finalFrac = 0.0;
    var activeFracMax = 0.0;
    var finalMin = Infinity;
    var finalMax = -Infinity;

    for (var t = 0; t < T; t++) {
      var snap = snapshots[t];
      var len = snap.length;
      var activeCnt = 0;
      for (var i = 0; i < len; i++) {
        var val = snap[i];
        if (val > thresh) activeCnt++;
        if (t === T - 1) {
          if (val < finalMin) finalMin = val;
          if (val > finalMax) finalMax = val;
        }
      }
      var frac = len > 0 ? (activeCnt / len) : 0.0;
      sumFrac += frac;
      if (frac > activeFracMax) activeFracMax = frac;
      if (t === T - 1) finalFrac = frac;
    }

    var lateMean = sumFrac / T;
    var finalSpan = (finalMax > -Infinity && finalMin < Infinity) ? (finalMax - finalMin) : 0.0;
    var sustained = Boolean(
      lateMean >= fracThresh &&
      finalFrac >= fracThresh &&
      activeFracMax < 0.95 &&
      finalSpan > 0.50
    );

    return {
      reentryActiveFraction: lateMean, reentry_active_fraction: lateMean,
      finalActiveFraction: finalFrac, final_active_fraction: finalFrac,
      activeFraction: finalFrac,
      activeFracMax: activeFracMax, active_frac_max: activeFracMax,
      spatialSpan: finalSpan, finalSpatialSpan: finalSpan, final_spatial_span: finalSpan,
      reentrySustained: sustained, reentry_sustained: sustained
    };
  }

  var _bocfLutCache = {};

  function _getBocfLut(p, dtEp) {
    var key = [
      dtEp, p.k_wm, p.u_wm, p.tau_w1m, p.tau_w2m,
      p.k_w_rec, p.u_w_rec, p.w_win_amp,
      p.k_wp, p.u_wp, p.tau_wp_lo, p.tau_wp_hi,
      p.k_so, p.u_so, p.tau_so1, p.tau_so2,
      p.k_s_act, p.u_s_act, p.k_d, p.u_d,
      p.tau_v1m, p.tau_v2m, p.tau_vp, p.tau_s1, p.tau_s2
    ].join('|');
    if (_bocfLutCache[key]) return _bocfLutCache[key];

    var nBins = 8192;
    var uMax = p.u_max_cap;
    var invDu = nBins / uMax;
    var du = uMax / nBins;
    var stride = 6;
    var tbl = new Float64Array((nBins + 2) * stride);

    for (var i = 0; i <= nBins + 1; i++) {
      var u = i * du;
      if (u > uMax) u = uMax;
      var tau_wm = p.tau_w1m + 0.5 * (p.tau_w2m - p.tau_w1m) * (1.0 + Math.tanh(p.k_wm * (u - p.u_wm)));
      var exp_wm = Math.exp(-dtEp / tau_wm);

      var tau_wp_eff = p.tau_wp_lo + 0.5 * (p.tau_wp_hi - p.tau_wp_lo) * (1.0 + Math.tanh(p.k_wp * (u - p.u_wp)));
      var exp_wp = Math.exp(-dtEp / tau_wp_eff);

      var w_inf_plat = p.w_win_amp * 0.5 * (1.0 - Math.tanh(p.k_w_rec * (u - p.u_w_rec)));
      if (w_inf_plat < 0.0) w_inf_plat = 0.0; else if (w_inf_plat > 1.0) w_inf_plat = 1.0;

      var tau_so = p.tau_so1 + 0.5 * (p.tau_so2 - p.tau_so1) * (1.0 + Math.tanh(p.k_so * (u - p.u_so)));
      var inv_tau_so = 1.0 / tau_so;
      var s_inf = 0.5 * (1.0 + Math.tanh(p.k_s_act * (u - p.u_s_act)));
      var d_inf = 0.5 * (1.0 + Math.tanh(p.k_d * (u - p.u_d)));

      var off = i * stride;
      tbl[off] = exp_wm;
      tbl[off + 1] = exp_wp;
      tbl[off + 2] = w_inf_plat;
      tbl[off + 3] = inv_tau_so;
      tbl[off + 4] = s_inf;
      tbl[off + 5] = d_inf;
    }

    var res = {
      nBins: nBins,
      invDu: invDu,
      tbl: tbl,
      exp_v1m: Math.exp(-dtEp / p.tau_v1m),
      exp_v2m: Math.exp(-dtEp / p.tau_v2m),
      exp_vp: Math.exp(-dtEp / p.tau_vp),
      exp_s1: Math.exp(-dtEp / p.tau_s1),
      exp_s2: Math.exp(-dtEp / p.tau_s2)
    };
    _bocfLutCache[key] = res;
    return res;
  }

  function _advanceBocfCsrSteps(
    csr, uArr, uScratch, vArr, wArr, sArr, gKr, gCaL, istimArr, dtEp, nSteps, params,
    probeIdx, onProbeSample, probeSampleStride, probeStepRef
  ) {
    var N = csr.N;
    var rowPtr = csr.rowPtr;
    var colIdx = csr.colIdx;
    var val = csr.val;
    var nDiffSub = csr.nDiffSub;
    var dtDiff = csr.dtDiff;
    var p = params || DEFAULT_BOCF_PARAMS;

    var lut = _getBocfLut(p, dtEp);
    var tbl = lut.tbl;
    var invDu = lut.invDu;
    var nBins = lut.nBins;
    var exp_v1m = lut.exp_v1m, exp_v2m = lut.exp_v2m, exp_vp = lut.exp_vp;
    var exp_s1 = lut.exp_s1, exp_s2 = lut.exp_s2;

    var u_o = p.u_o, u_u = p.u_u, theta_v = p.theta_v, theta_w = p.theta_w;
    var theta_vm = p.theta_vm, theta_o = p.theta_o, u_max_cap = p.u_max_cap;
    var tau_fi = p.tau_fi, inv_tau_fi = 1.0 / tau_fi;
    var inv_tau_o1 = 1.0 / p.tau_o1, inv_tau_o2 = 1.0 / p.tau_o2;
    var g_Ks = p.g_Ks;
    var tau_winf = p.tau_winf, inv_tau_winf = 1.0 / tau_winf, w_infstar = p.w_infstar;
    var j_si_scale = p.j_si_scale, inv_tau_si = 1.0 / p.tau_si;
    var u_ca_rev = p.u_ca_rev, u_ca_ref = p.u_ca_ref;
    var caSpanInv = 1.0 / (u_ca_rev - u_ca_ref);
    var gKrOverTau = gKr;
    var gCaLScale = gCaL * j_si_scale * inv_tau_si;

    var uCurr = uArr;
    var uNext = uScratch;
    var currIsA = true;
    var hasStim = istimArr !== null;
    var isAxis5 = Boolean(csr.isUniformAxisAligned);
    var nx = csr.Nx, ny = csr.Ny;
    var dtKx = dtDiff * csr.kx;
    var dtKy = dtDiff * csr.ky;

    for (var step = 0; step < nSteps; step++) {
      for (var dsub = 0; dsub < nDiffSub; dsub++) {
        if (isAxis5 && nx >= 3 && ny >= 3) {
          // Interior nodes: completely branchless 5-point stencil
          for (var ix = 1; ix < nx - 1; ix++) {
            var rOff = ix * ny;
            for (var iy = 1; iy < ny - 1; iy++) {
              var idx = rOff + iy;
              var uc = uCurr[idx];
              uNext[idx] = uc +
                dtKx * (uCurr[idx - ny] + uCurr[idx + ny] - 2.0 * uc) +
                dtKy * (uCurr[idx - 1] + uCurr[idx + 1] - 2.0 * uc);
            }
          }
          // Boundary rows ix = 0, ix = nx - 1
          var lastRow = (nx - 1) * ny;
          for (var iyB = 0; iyB < ny; iyB++) {
            var ucTop = uCurr[iyB];
            var duyTop = (iyB > 0 ? (uCurr[iyB - 1] - ucTop) : 0.0) + (iyB + 1 < ny ? (uCurr[iyB + 1] - ucTop) : 0.0);
            uNext[iyB] = ucTop + dtKx * (uCurr[iyB + ny] - ucTop) + dtKy * duyTop;

            var idxBot = lastRow + iyB;
            var ucBot = uCurr[idxBot];
            var duyBot = (iyB > 0 ? (uCurr[idxBot - 1] - ucBot) : 0.0) + (iyB + 1 < ny ? (uCurr[idxBot + 1] - ucBot) : 0.0);
            uNext[idxBot] = ucBot + dtKx * (uCurr[idxBot - ny] - ucBot) + dtKy * duyBot;
          }
          // Boundary cols iy = 0, iy = ny - 1 (interior ix)
          for (var ixB = 1; ixB < nx - 1; ixB++) {
            var idxL = ixB * ny;
            var ucL = uCurr[idxL];
            uNext[idxL] = ucL + dtKx * (uCurr[idxL - ny] + uCurr[idxL + ny] - 2.0 * ucL) + dtKy * (uCurr[idxL + 1] - ucL);

            var idxR = idxL + ny - 1;
            var ucR = uCurr[idxR];
            uNext[idxR] = ucR + dtKx * (uCurr[idxR - ny] + uCurr[idxR + ny] - 2.0 * ucR) + dtKy * (uCurr[idxR - 1] - ucR);
          }
        } else {
          for (var i = 0; i < N; i++) {
            var p0 = rowPtr[i];
            var p1 = rowPtr[i + 1];
            var lu = 0.0;
            for (var pp = p0; pp < p1; pp++) {
              lu += val[pp] * uCurr[colIdx[pp]];
            }
            uNext[i] = uCurr[i] + dtDiff * lu;
          }
        }
        var tmp = uCurr; uCurr = uNext; uNext = tmp;
        currIsA = !currIsA;
      }

      for (var j = 0; j < N; j++) {
        var u = uCurr[j];
        var v = vArr[j];
        var w = wArr[j];
        var s = sArr[j];
        var i_stim = hasStim ? istimArr[j] : 0.0;

        if (u === 0.0 && i_stim === 0.0 && v === 1.0 && w === 1.0 && s === 0.0) {
          continue;
        }

        var uPos = u * invDu;
        var idx0 = uPos | 0;
        if (idx0 < 0) idx0 = 0; else if (idx0 > nBins) idx0 = nBins;
        var f = uPos - idx0;
        var o0 = idx0 * 6;
        var o1 = o0 + 6;

        if (u < theta_v) {
          var v_inf = u < theta_vm ? 1.0 : 0.0;
          var exp_vm = u >= theta_vm ? exp_v2m : exp_v1m;
          v = v_inf + (v - v_inf) * exp_vm;
        } else {
          v = v * exp_vp;
        }
        if (v < 0.0) v = 0.0; else if (v > 1.0) v = 1.0;

        var s_inf = tbl[o0 + 4] + f * (tbl[o1 + 4] - tbl[o0 + 4]);
        var j_fi = u >= theta_v ? (-v * (u - theta_v) * (u_u - u) * inv_tau_fi) : 0.0;

        if (u < theta_w) {
          var exp_wm = tbl[o0] + f * (tbl[o1] - tbl[o0]);
          var w_inf_rest = u >= theta_o ? w_infstar : (1.0 - u * inv_tau_winf);
          if (w_inf_rest < 0.0) w_inf_rest = 0.0; else if (w_inf_rest > 1.0) w_inf_rest = 1.0;
          w = w_inf_rest + (w - w_inf_rest) * exp_wm;
          if (w < 0.0) w = 0.0; else if (w > 1.0) w = 1.0;

          s = s_inf + (s - s_inf) * exp_s1;
          if (s < 0.0) s = 0.0; else if (s > 1.0) s = 1.0;

          var inv_tau_o = u >= theta_o ? inv_tau_o2 : inv_tau_o1;
          var j_so_lo = (u - u_o) * inv_tau_o;
          u = u + dtEp * (i_stim - (j_fi + j_so_lo));
        } else {
          var exp_wp = tbl[o0 + 1] + f * (tbl[o1 + 1] - tbl[o0 + 1]);
          var w_inf_plat = tbl[o0 + 2] + f * (tbl[o1 + 2] - tbl[o0 + 2]);
          var inv_tau_so = tbl[o0 + 3] + f * (tbl[o1 + 3] - tbl[o0 + 3]);
          var d_inf = tbl[o0 + 5] + f * (tbl[o1 + 5] - tbl[o0 + 5]);

          w = w_inf_plat + (w - w_inf_plat) * exp_wp;
          if (w < 0.0) w = 0.0; else if (w > 1.0) w = 1.0;

          s = s_inf + (s - s_inf) * exp_s2;
          if (s < 0.0) s = 0.0; else if (s > 1.0) s = 1.0;

          var s4 = s * s;
          s4 = s4 * s4;
          var j_so_hi = gKrOverTau * inv_tau_so + g_Ks * s4 * u;
          var c_drive = u <= u_ca_ref ? 1.0 : (u < u_ca_rev ? (u_ca_rev - u) * caSpanInv : 0.0);
          var j_si = -gCaLScale * w * d_inf * c_drive;
          u = u + dtEp * (i_stim - (j_fi + j_so_hi + j_si));
        }

        if (u < 0.0) u = 0.0; else if (u > u_max_cap) u = u_max_cap;

        uCurr[j] = u;
        vArr[j] = v;
        wArr[j] = w;
        sArr[j] = s;
      }

      if (probeStepRef && onProbeSample) {
        probeStepRef.epStep++;
        probeStepRef.tMs += dtEp;
        if ((probeStepRef.epStep % probeSampleStride) === 0) {
          onProbeSample(probeStepRef.tMs, uCurr[probeIdx], vArr[probeIdx], wArr[probeIdx], sArr[probeIdx]);
        }
      }
    }

    if (!currIsA) {
      uArr.set(uCurr);
    }
  }

  function CardiacBOCFSimulator(weightsBundleOrCardiac, options) {
    var opts = options || {};
    this.weights = prepareCardiacWeights(weightsBundleOrCardiac);
    this.bocfParams = Object.assign({}, DEFAULT_BOCF_PARAMS, opts.bocfParams || {});
    this.integrator = opts.integrator !== undefined ? String(opts.integrator) : 'exp_euler';
    if (this.integrator !== 'euler' && this.integrator !== 'exp_euler') {
      throw new Error('Unsupported integrator: ' + this.integrator);
    }

    this.Nx = opts.Nx !== undefined ? (opts.Nx | 0) : CARDIAC_DEFAULTS.Nx;
    this.Ny = opts.Ny !== undefined ? (opts.Ny | 0) : CARDIAC_DEFAULTS.Ny;
    this.dx = opts.dx !== undefined ? Number(opts.dx) : CARDIAC_DEFAULTS.dx;
    this.dt_ep = opts.dt_ep !== undefined ? Number(opts.dt_ep) : CARDIAC_DEFAULTS.dt_ep;
    this.dt_macro = opts.dt_macro !== undefined ? Number(opts.dt_macro) : CARDIAC_DEFAULTS.dt_macro;
    this.bcl_ms = CARDIAC_DEFAULTS.bcl_ms;
    this.substepsPerStep = opts.substepsPerStep !== undefined ? (opts.substepsPerStep | 0) : CARDIAC_DEFAULTS.substepsPerStep;
    this.anisotropic = opts.anisotropic !== undefined ? Boolean(opts.anisotropic) : true;
    this.theta = opts.theta !== undefined ? Number(opts.theta) : CARDIAC_DEFAULTS.theta;

    var N = this.Nx * this.Ny;
    this.u = new Float64Array(N);
    this._uScratch = new Float64Array(N);
    this.v = new Float64Array(N);
    this.w = new Float64Array(N);
    this.s = new Float64Array(N);
    this._istimS1 = new Float64Array(N);
    this._istimS2 = new Float64Array(N);
    this._istimLoc = new Float64Array(N);

    for (var ix = 0; ix < this.Nx; ix++) {
      for (var iy = 0; iy < this.Ny; iy++) {
        var idx = ix * this.Ny + iy;
        if (iy < Math.min(4, this.Ny)) this._istimS1[idx] = 1.5;
        if (ix < Math.max(1, Math.floor(this.Nx / 2))) this._istimS2[idx] = 1.5;
      }
    }

    this.probeIx = Math.floor(this.Nx * 0.65);
    this.probeIy = Math.floor(this.Ny * 0.5);
    this.probeIdx = this.probeIx * this.Ny + this.probeIy;

    this.preset = 'healthy_control';
    this.b_hERG = CARDIAC_PRESETS.healthy_control.b_hERG;
    this.c_O2 = CARDIAC_PRESETS.healthy_control.c_O2;
    this.stretch = CARDIAC_PRESETS.healthy_control.stretch;

    this.z = new Float64Array(5);
    this.zMaxAbs = 0.0;
    this.V_o2 = 0.0015;
    this.g_Kr_factor = 1.0;
    this.g_CaL_factor = 1.0;
    this.D_fibrosis_factor = 1.0;
    this.refApd90Ms = 250.0;
    this.refEadDetected = false;
    this.refEadAmplitude = 0.0;
    this.refU90 = 0.15;
    this.refTrace = [];

    this.probeTrace = [];
    this.probeMaxLen = 2400; // 1200 ms at 0.5 ms resolution
    this.probeSampleStride = Math.max(1, Math.round(0.5 / this.dt_ep));
    this.probeApd90Ms = 0.0;
    this.probeRepolarized = false;
    this.probeEadDetected = false;

    this.reentrySnapshots = [];
    this.maxSnapshots = 25; // 250 ms at 10 ms resolution
    this.snapshotIntervalMs = 10.0;
    this._msSinceLastSnapshot = 0.0;

    this.s1PacingEnabled = true;
    this.activeStimuli = [];
    this.lastStimulus = null;

    this._cachedDFib = -1.0;
    this._cachedAnisotropic = null;
    this.csr = null;
    this.lapInvariants = null;

    this.tMs = 0.0;
    this.t = 0.0;
    this.epStepCount = 0;
    this.stepCount = 0;
  }

  CardiacBOCFSimulator.prototype._rebuildCSR = function () {
    var dPar = this.anisotropic ? CARDIAC_DEFAULTS.D_par_aniso : CARDIAC_DEFAULTS.D_iso;
    var dPerp = this.anisotropic ? CARDIAC_DEFAULTS.D_perp_aniso : CARDIAC_DEFAULTS.D_iso;
    this.csr = buildAnisotropicMyofibrilCSR(
      this.Nx, this.Ny, this.dx, this.theta, dPar, dPerp, this.D_fibrosis_factor, this.dt_ep
    );
    this.lapInvariants = verifyLaplacianInvariants(this.csr, 1e-12);
    this._cachedDFib = this.D_fibrosis_factor;
    this._cachedAnisotropic = this.anisotropic;
    return this.csr;
  };

  CardiacBOCFSimulator.prototype._pushProbeSample = function (tMs, u, v, w, s) {
    this.probeTrace.push({ tMs: tMs, u: u, v: v, w: w, s: s });
    if (this.probeTrace.length > this.probeMaxLen) {
      this.probeTrace.shift();
    }
  };

  CardiacBOCFSimulator.prototype._pushReentrySnapshot = function () {
    var snap;
    if (this.reentrySnapshots.length >= this.maxSnapshots) {
      snap = this.reentrySnapshots.shift();
      snap.set(this.u);
    } else {
      snap = new Float64Array(this.u);
    }
    this.reentrySnapshots.push(snap);
  };

  CardiacBOCFSimulator.prototype._updateProbeBiomarkers = function () {
    var len = this.probeTrace.length;
    if (len < 10) return;

    var dtSample = 0.5;
    // Scan probeTrace for the latest complete beat cycle: rest (<0.25) -> peak (>0.5) -> repolarized (<= u90)
    var bestStart = -1;
    var bestEnd = -1;
    var state = 0; // 0=seeking rest, 1=seeking upstroke, 2=in AP seeking repolarization
    var curStart = 0;
    var curPeak = 0.0;
    var curRest = 0.0;

    for (var i = 0; i < len; i++) {
      var uv = this.probeTrace[i].u;
      if (state === 0) {
        if (uv < 0.25) {
          curStart = i;
          curRest = uv;
          state = 1;
        }
      } else if (state === 1) {
        if (uv < 0.25) {
          curStart = i;
          curRest = uv;
        } else if (uv >= 0.50) {
          curPeak = uv;
          state = 2;
        }
      } else {
        if (uv > curPeak) curPeak = uv;
        var u90Est = curRest + 0.10 * (curPeak - curRest);
        if (uv <= u90Est && (i - curStart) > 40) {
          bestStart = curStart;
          bestEnd = i;
          curStart = i;
          curRest = uv;
          state = 1;
        }
      }
    }

    if (bestStart >= 0 && bestEnd > bestStart) {
      var winLen = bestEnd - bestStart + 1;
      var uWin = new Float64Array(winLen);
      for (var k = 0; k < winLen; k++) {
        uWin[k] = this.probeTrace[bestStart + k].u;
      }
      var apdInfo = computeAPD90WithStatus(uWin, dtSample);
      if (apdInfo.repolarized) {
        var eadInfo = detectEAD(uWin, dtSample);
        this.probeApd90Ms = apdInfo.apd90_ms;
        this.probeRepolarized = true;
        this.probeEadDetected = eadInfo.ead_detected;
      }
    }
  };

  CardiacBOCFSimulator.prototype._updateCoupledRemodeling = function () {
    var bcl = this.bcl_ms;
    var dtMacro = this.dt_macro;
    var apd90Ms = 250.0;
    var diMs = Math.max(0.0, bcl - apd90Ms);
    var eadLoad = 0.0;
    var eadDetected = false;
    var eadAmplitude = 0.0;

    var W = this.weights.W;
    var uTan = new Float64Array(6);
    var z = new Float64Array(5);
    var H = new Float64Array(W * 6);
    var zNext = new Float64Array(5);
    var HNext = new Float64Array(W * 6);
    var outBuf = {
      nCells: 1,
      z_next: zNext,
      H_next: HNext,
      V_o2: new Float64Array(1),
      g_Kr_factor: new Float64Array(1),
      g_CaL_factor: new Float64Array(1),
      D_fibrosis_factor: new Float64Array(1)
    };

    var initU = [this.c_O2, this.b_hERG, this.stretch, apd90Ms / 300.0, diMs / 500.0, eadLoad];
    for (var tau = 0; tau < W; tau++) {
      for (var c = 0; c < 6; c++) H[tau * 6 + c] = initU[c];
    }

    var lastEpRes = null;
    var vO2Val = 0.0015, gKrVal = 1.0, gCaLVal = 1.0, dFibVal = 1.0;

    for (var macroStep = 0; macroStep < 6; macroStep++) {
      uTan[0] = this.c_O2;
      uTan[1] = this.b_hERG;
      uTan[2] = this.stretch;
      uTan[3] = apd90Ms / 300.0;
      uTan[4] = diMs / 500.0;
      uTan[5] = eadLoad;

      cardiacForwardStep(uTan, z, H, dtMacro, this.weights, this.integrator, outBuf);
      z.set(zNext);
      H.set(HNext);

      vO2Val = outBuf.V_o2[0];
      gKrVal = outBuf.g_Kr_factor[0];
      gCaLVal = outBuf.g_CaL_factor[0];
      dFibVal = outBuf.D_fibrosis_factor[0];

      lastEpRes = runBocf0DBurst(gKrVal, gCaLVal, 3, bcl, this.dt_ep, 1.2, 2.0, this.bocfParams);
      apd90Ms = lastEpRes.apd90_ms;
      diMs = Math.max(0.0, bcl - apd90Ms);
      eadDetected = lastEpRes.EAD_detected;
      eadAmplitude = lastEpRes.ead_amplitude;
      eadLoad = Math.min(2.0, eadAmplitude * 5.0 + Math.max(0.0, (apd90Ms - 320.0) / 200.0));
    }

    this.z.set(z);
    var zMax = 0.0;
    for (var iz = 0; iz < 5; iz++) {
      var az = Math.abs(z[iz]);
      if (az > zMax) zMax = az;
    }
    this.zMaxAbs = zMax;

    this.V_o2 = vO2Val;
    this.g_Kr_factor = gKrVal;
    this.g_CaL_factor = gCaLVal;
    this.D_fibrosis_factor = dFibVal;
    this.refApd90Ms = apd90Ms;
    this.refEadDetected = eadDetected;
    this.refEadAmplitude = eadAmplitude;
    this.refU90 = lastEpRes ? lastEpRes.u90 : 0.15;
    this.refTrace = lastEpRes ? lastEpRes.refTrace : [];

    if (!this.csr || Math.abs(this.D_fibrosis_factor - this._cachedDFib) > 1e-9 || this.anisotropic !== this._cachedAnisotropic) {
      this._rebuildCSR();
    }
  };

  var _s1s2Cache = {};
  var _s1s2CacheKeys = [];

  CardiacBOCFSimulator.prototype._runDeterministicS1S2Sequence = function (opts) {
    var o = opts || {};
    var tS1Dur = o.tS1Dur !== undefined ? Number(o.tS1Dur) : 2.0;
    var tS2 = o.tS2 !== undefined ? Number(o.tS2) : 495.0;
    var tS2Dur = o.tS2Dur !== undefined ? Number(o.tS2Dur) : 3.0;
    var tPre = o.tPre !== undefined ? Number(o.tPre) : 560.0;

    var dt = this.dt_ep;
    var canUseCache = this.epStepCount === 0 && this.tMs === 0.0 && this.probeTrace.length <= 1;
    var cacheKey = canUseCache ? [
      this.Nx, this.Ny, this.dx, this.anisotropic ? 1 : 0, this.theta, dt,
      this.g_Kr_factor.toFixed(10), this.g_CaL_factor.toFixed(10), this.D_fibrosis_factor.toFixed(10),
      tS1Dur, tS2, tS2Dur, tPre
    ].join('|') : null;

    if (cacheKey && _s1s2Cache[cacheKey]) {
      var hit = _s1s2Cache[cacheKey];
      this.u.set(hit.u);
      this.v.set(hit.v);
      this.w.set(hit.w);
      this.s.set(hit.s);
      this.epStepCount = hit.epStepCount;
      this.tMs = hit.tMs;
      this.t = hit.tMs;
      this._msSinceLastSnapshot = 0.0;
      this.s1PacingEnabled = false;
      this.probeTrace = hit.probeTrace.map(function (pt) {
        return { tMs: pt.tMs, u: pt.u, v: pt.v, w: pt.w, s: pt.s };
      });
      this.reentrySnapshots = hit.reentrySnapshots.map(function (sn) {
        return new Float64Array(sn);
      });
      this._updateProbeBiomarkers();
      return;
    }

    var nS1 = Math.max(1, Math.round(tS1Dur / dt));
    var nGap = Math.max(0, Math.round((tS2 - tS1Dur) / dt));
    var nS2 = Math.max(1, Math.round(tS2Dur / dt));
    var nPost = Math.max(1, Math.round((tPre - (tS2 + tS2Dur)) / dt));

    var self = this;
    var probeRef = { epStep: this.epStepCount, tMs: this.tMs };
    var onProbe = function (tMs, u, v, w, s) {
      self._pushProbeSample(tMs, u, v, w, s);
    };

    // Phase 1: S1 along iy < 4
    _advanceBocfCsrSteps(
      this.csr, this.u, this._uScratch, this.v, this.w, this.s,
      this.g_Kr_factor, this.g_CaL_factor, this._istimS1, dt, nS1, this.bocfParams,
      this.probeIdx, onProbe, this.probeSampleStride, probeRef
    );
    // Phase 2: Vulnerable-window gap
    _advanceBocfCsrSteps(
      this.csr, this.u, this._uScratch, this.v, this.w, this.s,
      this.g_Kr_factor, this.g_CaL_factor, null, dt, nGap, this.bocfParams,
      this.probeIdx, onProbe, this.probeSampleStride, probeRef
    );
    // Phase 3: Cross-field S2 on ix < Nx / 2
    _advanceBocfCsrSteps(
      this.csr, this.u, this._uScratch, this.v, this.w, this.s,
      this.g_Kr_factor, this.g_CaL_factor, this._istimS2, dt, nS2, this.bocfParams,
      this.probeIdx, onProbe, this.probeSampleStride, probeRef
    );

    // Phase 4: Spiral formation & 6 late-window snapshots every 10 ms
    this.reentrySnapshots = [];
    var snapSteps = Math.max(1, Math.round(this.snapshotIntervalMs / dt));
    var done = 0;
    while (done < nPost) {
      var chunk = Math.min(snapSteps, nPost - done);
      _advanceBocfCsrSteps(
        this.csr, this.u, this._uScratch, this.v, this.w, this.s,
        this.g_Kr_factor, this.g_CaL_factor, null, dt, chunk, this.bocfParams,
        this.probeIdx, onProbe, this.probeSampleStride, probeRef
      );
      done += chunk;
      this._pushReentrySnapshot();
    }

    this.epStepCount = probeRef.epStep;
    this.tMs = probeRef.tMs;
    this.t = this.tMs;
    this._msSinceLastSnapshot = 0.0;
    this.s1PacingEnabled = false;
    this._updateProbeBiomarkers();

    if (cacheKey) {
      if (_s1s2CacheKeys.length >= 4) {
        var oldKey = _s1s2CacheKeys.shift();
        delete _s1s2Cache[oldKey];
      }
      _s1s2CacheKeys.push(cacheKey);
      _s1s2Cache[cacheKey] = {
        u: new Float64Array(this.u),
        v: new Float64Array(this.v),
        w: new Float64Array(this.w),
        s: new Float64Array(this.s),
        epStepCount: this.epStepCount,
        tMs: this.tMs,
        probeTrace: this.probeTrace.map(function (pt) {
          return { tMs: pt.tMs, u: pt.u, v: pt.v, w: pt.w, s: pt.s };
        }),
        reentrySnapshots: this.reentrySnapshots.map(function (sn) {
          return new Float64Array(sn);
        })
      };
    }
  };

  CardiacBOCFSimulator.prototype.initCardiac = function (preset, opts) {
    var presetName = preset || 'healthy_control';
    var pCfg = CARDIAC_PRESETS[presetName];
    if (!pCfg) {
      throw new Error('Unknown cardiac preset: ' + presetName);
    }
    var o = opts || {};
    var needGeomRebuild = false;
    if (o.Nx !== undefined && (o.Nx | 0) !== this.Nx) { this.Nx = o.Nx | 0; needGeomRebuild = true; }
    if (o.Ny !== undefined && (o.Ny | 0) !== this.Ny) { this.Ny = o.Ny | 0; needGeomRebuild = true; }
    if (o.dx !== undefined && Number(o.dx) !== this.dx) { this.dx = Number(o.dx); needGeomRebuild = true; }
    if (o.anisotropic !== undefined) { this.anisotropic = Boolean(o.anisotropic); }

    if (needGeomRebuild) {
      var N = this.Nx * this.Ny;
      this.u = new Float64Array(N);
      this._uScratch = new Float64Array(N);
      this.v = new Float64Array(N);
      this.w = new Float64Array(N);
      this.s = new Float64Array(N);
      this._istimS1 = new Float64Array(N);
      this._istimS2 = new Float64Array(N);
      this._istimLoc = new Float64Array(N);
      for (var ix = 0; ix < this.Nx; ix++) {
        for (var iy = 0; iy < this.Ny; iy++) {
          var idx = ix * this.Ny + iy;
          if (iy < Math.min(4, this.Ny)) this._istimS1[idx] = 1.5;
          if (ix < Math.max(1, Math.floor(this.Nx / 2))) this._istimS2[idx] = 1.5;
        }
      }
      this.probeIx = Math.floor(this.Nx * 0.65);
      this.probeIy = Math.floor(this.Ny * 0.5);
      this.probeIdx = this.probeIx * this.Ny + this.probeIy;
      this.csr = null;
    }

    this.preset = presetName;
    this.b_hERG = o.b_hERG !== undefined ? Number(o.b_hERG) : pCfg.b_hERG;
    this.c_O2 = o.c_O2 !== undefined ? Number(o.c_O2) : pCfg.c_O2;
    this.stretch = o.stretch !== undefined ? Number(o.stretch) : pCfg.stretch;

    this.u.fill(0.0);
    this.v.fill(1.0);
    this.w.fill(1.0);
    this.s.fill(0.0);
    this.probeTrace = [];
    this.probeApd90Ms = 0.0;
    this.probeRepolarized = false;
    this.probeEadDetected = false;
    this.reentrySnapshots = [];
    this._msSinceLastSnapshot = 0.0;
    this.activeStimuli = [];
    this.lastStimulus = null;
    this.tMs = 0.0;
    this.t = 0.0;
    this.epStepCount = 0;
    this.stepCount = 0;

    this._updateCoupledRemodeling();
    if (needGeomRebuild || !this.csr || this.anisotropic !== this._cachedAnisotropic) {
      this._rebuildCSR();
    }

    this._pushProbeSample(0.0, this.u[this.probeIdx], this.v[this.probeIdx], this.w[this.probeIdx], this.s[this.probeIdx]);

    if (presetName === 's1s2_spiral') {
      this._runDeterministicS1S2Sequence(o);
    } else {
      this.s1PacingEnabled = true;
      this._pushReentrySnapshot();
    }

    return this;
  };

  CardiacBOCFSimulator.prototype.setHerGBlockade = function (severity, opts) {
    var sev = clamp(Number(severity), 0.0, 1.0);
    this.b_hERG = sev;
    if (opts && typeof opts === 'object') {
      if (opts.c_O2 !== undefined) this.c_O2 = Number(opts.c_O2);
      if (opts.stretch !== undefined) this.stretch = Number(opts.stretch);
    }
    this._updateCoupledRemodeling();
    return {
      b_hERG: this.b_hERG,
      g_Kr_factor: this.g_Kr_factor,
      g_CaL_factor: this.g_CaL_factor,
      D_fibrosis_factor: this.D_fibrosis_factor,
      refApd90Ms: this.refApd90Ms,
      refEadDetected: this.refEadDetected
    };
  };

  CardiacBOCFSimulator.prototype.setAnisotropic = function (enabled) {
    var flag = Boolean(enabled);
    if (flag !== this.anisotropic || !this.csr) {
      this.anisotropic = flag;
      this._rebuildCSR();
    }
    return this.anisotropic;
  };

  CardiacBOCFSimulator.prototype.triggerS2 = function (opts) {
    var o = opts || {};
    var N = this.Nx * this.Ny;
    var uMax = -Infinity;
    for (var i = 0; i < N; i++) {
      if (this.u[i] > uMax) uMax = this.u[i];
    }

    var amp = o.amp !== undefined ? Number(o.amp) : 1.5;
    var durMs = o.durMs !== undefined ? Number(o.durMs) : 3.0;

    if (uMax >= 0.1) {
      // Case A: Active tissue -> cross-field premature S2
      this.s1PacingEnabled = false;
      if (amp !== 1.5) {
        var halfX = Math.max(1, Math.floor(this.Nx / 2));
        for (var ix = 0; ix < halfX; ix++) {
          for (var iy = 0; iy < this.Ny; iy++) {
            this._istimS2[ix * this.Ny + iy] = amp;
          }
        }
      }
      var remSteps = Math.max(1, Math.round(durMs / this.dt_ep));
      if (o.advanceMs !== undefined) {
        var advSteps = Math.max(1, Math.round(Number(o.advanceMs) / this.dt_ep));
        var stimN = Math.min(remSteps, advSteps);
        var self = this;
        var probeRef = { epStep: this.epStepCount, tMs: this.tMs };
        var onProbe = function (tMs, u, v, w, s) { self._pushProbeSample(tMs, u, v, w, s); };
        _advanceBocfCsrSteps(
          this.csr, this.u, this._uScratch, this.v, this.w, this.s,
          this.g_Kr_factor, this.g_CaL_factor, this._istimS2, this.dt_ep, stimN, this.bocfParams,
          this.probeIdx, onProbe, this.probeSampleStride, probeRef
        );
        if (advSteps > stimN) {
          _advanceBocfCsrSteps(
            this.csr, this.u, this._uScratch, this.v, this.w, this.s,
            this.g_Kr_factor, this.g_CaL_factor, null, this.dt_ep, advSteps - stimN, this.bocfParams,
            this.probeIdx, onProbe, this.probeSampleStride, probeRef
          );
        }
        this.epStepCount = probeRef.epStep;
        this.tMs = probeRef.tMs;
        this.t = this.tMs;
        this._pushReentrySnapshot();
        this._updateProbeBiomarkers();
      } else {
        this.activeStimuli.push({ kind: 's2_crossfield', amp: amp, remSteps: remSteps });
      }
      return { mode: 'active_crossfield', tMs: this.tMs };
    }

    // Case B: Quiescent tissue -> ensure proarrhythmic spiral substrate if currently healthy,
    // then run automatic S1 -> vulnerable-window gap -> cross-field S2 -> spiral formation
    if (this.D_fibrosis_factor > 0.45 || this.b_hERG < 0.65) {
      this.b_hERG = Math.max(this.b_hERG, 0.78);
      this.c_O2 = Math.min(this.c_O2, 0.45);
      this.stretch = Math.max(this.stretch, 0.60);
      this.preset = 's1s2_spiral';
      this._updateCoupledRemodeling();
    }
    this._runDeterministicS1S2Sequence(o);
    var reMetrics = computeReentryMetrics(this.reentrySnapshots, 0.25, 0.05);
    return {
      mode: 'quiescent_s1s2_sequence',
      tMs: this.tMs,
      reentrySustained: reMetrics.reentrySustained
    };
  };

  CardiacBOCFSimulator.prototype.stimulateAt = function (normX, normY, radiusNodes, amp, durMs, opts) {
    var nx = clamp(Number(normX), 0.0, 1.0);
    var ny = clamp(Number(normY), 0.0, 1.0);
    var rad = radiusNodes !== undefined ? Number(radiusNodes) : 3.0;
    var stimAmp = amp !== undefined ? Number(amp) : 1.5;
    var dur = durMs !== undefined ? Number(durMs) : 2.5;
    var o = opts || {};

    var cx = Math.round(nx * (this.Nx - 1));
    var cy = Math.round(ny * (this.Ny - 1));
    var r2 = rad * rad;

    this._istimLoc.fill(0.0);
    for (var ix = 0; ix < this.Nx; ix++) {
      var dx = ix - cx;
      for (var iy = 0; iy < this.Ny; iy++) {
        var dy = iy - cy;
        if (dx * dx + dy * dy <= r2) {
          this._istimLoc[ix * this.Ny + iy] = stimAmp;
        }
      }
    }

    var nStimSteps = Math.max(1, Math.round(dur / this.dt_ep));
    this.lastStimulus = { normX: nx, normY: ny, ix: cx, iy: cy, radiusNodes: rad, tMs: this.tMs };

    if (o.immediateSubsteps !== false) {
      var stepsImm = typeof o.immediateSubsteps === 'number' ? Math.max(1, o.immediateSubsteps | 0) : nStimSteps;
      var self = this;
      var probeRef = { epStep: this.epStepCount, tMs: this.tMs };
      var onProbe = function (tMs, u, v, w, s) { self._pushProbeSample(tMs, u, v, w, s); };
      _advanceBocfCsrSteps(
        this.csr, this.u, this._uScratch, this.v, this.w, this.s,
        this.g_Kr_factor, this.g_CaL_factor, this._istimLoc, this.dt_ep, stepsImm, this.bocfParams,
        this.probeIdx, onProbe, this.probeSampleStride, probeRef
      );
      this.epStepCount = probeRef.epStep;
      this.tMs = probeRef.tMs;
      this.t = this.tMs;
      this._msSinceLastSnapshot += stepsImm * this.dt_ep;
      if (this._msSinceLastSnapshot >= this.snapshotIntervalMs - 1e-9) {
        this._pushReentrySnapshot();
        this._msSinceLastSnapshot = 0.0;
      }
      this._updateProbeBiomarkers();
      if (nStimSteps > stepsImm) {
        this.activeStimuli.push({ kind: 'local', remSteps: nStimSteps - stepsImm });
      }
    } else {
      this.activeStimuli.push({ kind: 'local', remSteps: nStimSteps });
    }

    var maxU = 0.0;
    for (var k = 0; k < this.u.length; k++) {
      if (this.u[k] > maxU) maxU = this.u[k];
    }
    return { ix: cx, iy: cy, normX: nx, normY: ny, tMs: this.tMs, uMax: maxU };
  };

  CardiacBOCFSimulator.prototype.step = function (stepOptions) {
    var o = stepOptions || {};
    var nSub = o.substeps !== undefined ? (o.substeps | 0) :
      (o.nEpSteps !== undefined ? (o.nEpSteps | 0) : this.substepsPerStep);
    if (nSub < 1) throw new Error('substeps must be >= 1');
    if (o.anisotropic !== undefined) this.setAnisotropic(o.anisotropic);

    if (!this.csr || Math.abs(this.D_fibrosis_factor - this._cachedDFib) > 1e-9 || this.anisotropic !== this._cachedAnisotropic) {
      this._rebuildCSR();
    }

    var dt = this.dt_ep;
    var stepsPerBeat = Math.max(1, Math.round(this.bcl_ms / dt));
    var s1StimSteps = Math.max(1, Math.round(2.0 / dt));

    var self = this;
    var probeRef = { epStep: this.epStepCount, tMs: this.tMs };
    var onProbe = function (tMs, u, v, w, s) { self._pushProbeSample(tMs, u, v, w, s); };

    var rem = nSub;
    while (rem > 0) {
      var istimPtr = null;
      var chunk = rem;

      if (this.activeStimuli.length > 0) {
        var stim = this.activeStimuli[0];
        chunk = Math.min(rem, stim.remSteps);
        istimPtr = stim.kind === 's2_crossfield' ? this._istimS2 : this._istimLoc;
        stim.remSteps -= chunk;
        if (stim.remSteps <= 0) this.activeStimuli.shift();
      } else if (this.s1PacingEnabled) {
        var beatPhase = probeRef.epStep % stepsPerBeat;
        if (beatPhase < s1StimSteps) {
          chunk = Math.min(rem, s1StimSteps - beatPhase);
          istimPtr = this._istimS1;
        } else {
          chunk = Math.min(rem, stepsPerBeat - beatPhase);
          istimPtr = null;
        }
      }

      _advanceBocfCsrSteps(
        this.csr, this.u, this._uScratch, this.v, this.w, this.s,
        this.g_Kr_factor, this.g_CaL_factor, istimPtr, dt, chunk, this.bocfParams,
        this.probeIdx, onProbe, this.probeSampleStride, probeRef
      );

      this._msSinceLastSnapshot += chunk * dt;
      if (this._msSinceLastSnapshot >= this.snapshotIntervalMs - 1e-9) {
        this._pushReentrySnapshot();
        this._msSinceLastSnapshot = 0.0;
      }
      rem -= chunk;
    }

    this.epStepCount = probeRef.epStep;
    this.tMs = probeRef.tMs;
    this.t = this.tMs;
    this.stepCount += 1;
    this._updateProbeBiomarkers();

    return {
      stepCount: this.stepCount,
      epStepCount: this.epStepCount,
      tMs: this.tMs,
      t: this.tMs,
      zMaxAbs: this.zMaxAbs
    };
  };

  CardiacBOCFSimulator.prototype.measureConductionVelocity = function (opts) {
    var o = opts || {};
    var nx = o.Nx !== undefined ? (o.Nx | 0) : this.Nx;
    var ny = o.Ny !== undefined ? (o.Ny | 0) : this.Ny;
    var dx = o.dx !== undefined ? Number(o.dx) : this.dx;
    var aniso = o.anisotropic !== undefined ? Boolean(o.anisotropic) : this.anisotropic;
    var dPar = o.D_par !== undefined ? Number(o.D_par) : (aniso ? CARDIAC_DEFAULTS.D_par_aniso : CARDIAC_DEFAULTS.D_iso);
    var dPerp = o.D_perp !== undefined ? Number(o.D_perp) : (aniso ? CARDIAC_DEFAULTS.D_perp_aniso : CARDIAC_DEFAULTS.D_iso);
    var dFib = o.D_fib !== undefined ? Number(o.D_fib) : 1.0;
    var th = o.theta !== undefined ? Number(o.theta) : 0.0;
    var dtEp = o.dt_ep !== undefined ? Number(o.dt_ep) : 0.05;

    var csr = buildAnisotropicMyofibrilCSR(nx, ny, dx, th, dPar, dPerp, dFib, dtEp);
    var N = nx * ny;
    var u = new Float64Array(N);
    var uScratch = new Float64Array(N);
    var v = new Float64Array(N);
    var w = new Float64Array(N);
    var s = new Float64Array(N);
    v.fill(1.0);
    w.fill(1.0);

    var tAct = new Float64Array(N);
    tAct.fill(-1.0);

    var cx = Math.floor(nx / 2);
    var cy = Math.floor(ny / 2);
    var rStim = 3;
    var rStim2 = rStim * rStim;
    var istim = new Float64Array(N);
    for (var ix = 0; ix < nx; ix++) {
      var dx0 = ix - cx;
      for (var iy = 0; iy < ny; iy++) {
        var dy0 = iy - cy;
        if (dx0 * dx0 + dy0 * dy0 <= rStim2) {
          istim[ix * ny + iy] = 1.2;
        }
      }
    }

    var halfMin = Math.floor(Math.min(nx, ny) / 2);
    var rLo = Math.max(4, o.rLo !== undefined ? (o.rLo | 0) : Math.min(8, halfMin - 10));
    var rHi = Math.min(halfMin - 4, o.rHi !== undefined ? (o.rHi | 0) : 26);

    var stimSteps = Math.max(1, Math.round(2.0 / dtEp));
    var tTrackBase = o.T_track_ms !== undefined ? Number(o.T_track_ms) : 80.0;
    var tTrackMax = Math.max(tTrackBase, 120.0);
    var maxSteps = Math.round(tTrackMax / dtEp);
    var baseSteps = Math.round(tTrackBase / dtEp);

    var cosT = Math.cos(th);
    var sinT = Math.sin(th);

    var countAxisSamples = function (dirX, dirY) {
      var cnt = 0;
      for (var r = rLo; r <= rHi; r++) {
        for (var sgn = -1; sgn <= 1; sgn += 2) {
          var sx = Math.round(cx + sgn * r * dirX);
          var sy = Math.round(cy + sgn * r * dirY);
          if (sx >= 0 && sx < nx && sy >= 0 && sy < ny) {
            if (tAct[sx * ny + sy] >= 0.0) cnt++;
          }
        }
      }
      return cnt;
    };

    var tNow = 0.0;
    for (var st = 0; st < maxSteps; st++) {
      _advanceBocfCsrSteps(
        csr, u, uScratch, v, w, s, 1.0, 1.0, st < stimSteps ? istim : null,
        dtEp, 1, this.bocfParams, 0, null, 1, null
      );
      tNow += dtEp;
      for (var i = 0; i < N; i++) {
        if (tAct[i] < 0.0 && u[i] >= 0.5) {
          tAct[i] = tNow;
        }
      }
      if (st + 1 >= baseSteps && (st % 20 === 0 || st + 1 === baseSteps)) {
        var parReady = countAxisSamples(cosT, sinT) >= Math.min(10, 2 * (rHi - rLo + 1));
        var perpReady = countAxisSamples(-sinT, cosT) >= Math.min(10, 2 * (rHi - rLo + 1));
        if (parReady && perpReady) break;
      }
    }

    var fitAxis = function (dirX, dirY) {
      var seen = {};
      var dists = [];
      var times = [];
      for (var r = rLo; r <= rHi; r++) {
        for (var sgn = -1; sgn <= 1; sgn += 2) {
          var sx = Math.round(cx + sgn * r * dirX);
          var sy = Math.round(cy + sgn * r * dirY);
          if (sx < 0 || sx >= nx || sy < 0 || sy >= ny) continue;
          var key = sx + ',' + sy;
          if (seen[key]) continue;
          seen[key] = true;
          var tv = tAct[sx * ny + sy];
          if (Number.isFinite(tv) && tv >= 0.0) {
            var d = Math.hypot(sx - cx, sy - cy) * dx;
            if (d > 0.0) {
              dists.push(d);
              times.push(tv);
            }
          }
        }
      }
      if (dists.length < 5) {
        throw new Error('Insufficient CV samples: ' + dists.length);
      }
      var m = dists.length;
      var meanD = 0.0, meanT = 0.0;
      for (var a = 0; a < m; a++) { meanD += dists[a]; meanT += times[a]; }
      meanD /= m; meanT /= m;
      var num = 0.0, den = 0.0;
      for (var b = 0; b < m; b++) {
        var dd = dists[b] - meanD;
        num += dd * (times[b] - meanT);
        den += dd * dd;
      }
      var slope = num / Math.max(den, 1e-18);
      if (!(slope > 1e-12)) {
        throw new Error('Non-positive activation time slope: ' + slope);
      }
      return { cv: 1000.0 / slope, count: m };
    };

    var parRes = fitAxis(cosT, sinT);
    var perpRes = fitAxis(-sinT, cosT);
    return {
      cvParallelCmS: parRes.cv,
      cvPerpCmS: perpRes.cv,
      cvRatio: parRes.cv / perpRes.cv,
      rLo: rLo,
      rHi: rHi,
      sampleCountPar: parRes.count,
      sampleCountPerp: perpRes.count
    };
  };

  CardiacBOCFSimulator.prototype.computeObservables = function () {
    var reMetrics = computeReentryMetrics(this.reentrySnapshots, 0.25, 0.05);
    var N = this.Nx * this.Ny;
    var activeNowCnt = 0;
    var uMin = Infinity, uMax = -Infinity;
    for (var i = 0; i < N; i++) {
      var uv = this.u[i];
      if (uv > 0.25) activeNowCnt++;
      if (uv < uMin) uMin = uv;
      if (uv > uMax) uMax = uv;
    }
    var curActiveFrac = N > 0 ? (activeNowCnt / N) : 0.0;
    var curSpan = (uMax > -Infinity && uMin < Infinity) ? (uMax - uMin) : 0.0;

    var apd90Ms = (this.probeRepolarized && !reMetrics.reentrySustained && this.probeApd90Ms > 0.0)
      ? this.probeApd90Ms
      : this.refApd90Ms;
    var eadDetected = Boolean(this.probeEadDetected || this.refEadDetected);

    return {
      apd90Ms: apd90Ms,
      refApd90Ms: this.refApd90Ms,
      probeApd90Ms: this.probeApd90Ms,
      probeRepolarized: this.probeRepolarized,
      eadDetected: eadDetected,
      refEadDetected: this.refEadDetected,
      probeEadDetected: this.probeEadDetected,
      refEadAmplitude: this.refEadAmplitude,
      reentryActiveFraction: reMetrics.reentryActiveFraction,
      activeFraction: curActiveFrac,
      spatialSpan: curSpan,
      reentrySustained: reMetrics.reentrySustained,
      b_hERG: this.b_hERG,
      c_O2: this.c_O2,
      stretch: this.stretch,
      g_Kr_factor: this.g_Kr_factor,
      g_CaL_factor: this.g_CaL_factor,
      D_fibrosis_factor: this.D_fibrosis_factor,
      V_o2: this.V_o2,
      preset: this.preset,
      anisotropic: this.anisotropic,
      bcl_ms: this.bcl_ms
    };
  };

  CardiacBOCFSimulator.prototype.computeDiagnostics = function () {
    var N = this.Nx * this.Ny;
    var tol = 1e-6;
    var uMin = Infinity, uMax = -Infinity;
    var vMin = Infinity, vMax = -Infinity;
    var wMin = Infinity, wMax = -Infinity;
    var sMin = Infinity, sMax = -Infinity;
    var nonfiniteCount = 0;

    for (var i = 0; i < N; i++) {
      var uv = this.u[i];
      if (Number.isFinite(uv)) { if (uv < uMin) uMin = uv; if (uv > uMax) uMax = uv; } else nonfiniteCount++;
      var vv = this.v[i];
      if (Number.isFinite(vv)) { if (vv < vMin) vMin = vv; if (vv > vMax) vMax = vv; } else nonfiniteCount++;
      var wv = this.w[i];
      if (Number.isFinite(wv)) { if (wv < wMin) wMin = wv; if (wv > wMax) wMax = wv; } else nonfiniteCount++;
      var sv = this.s[i];
      if (Number.isFinite(sv)) { if (sv < sMin) sMin = sv; if (sv > sMax) sMax = sv; } else nonfiniteCount++;
    }

    var scalarOk = (
      Number.isFinite(this.V_o2) &&
      Number.isFinite(this.g_Kr_factor) &&
      Number.isFinite(this.g_CaL_factor) &&
      Number.isFinite(this.D_fibrosis_factor) &&
      Number.isFinite(this.zMaxAbs)
    );
    if (!scalarOk) nonfiniteCount++;

    var nonfiniteViolation = (N > 0) ? (nonfiniteCount / (4 * N + 5)) : (scalarOk ? 0.0 : 1.0);

    var gMin = Math.min(vMin, wMin, sMin);
    var gMax = Math.max(vMax, wMax, sMax);
    var gatingViol = Math.max(0.0, -gMin, gMax - 1.0 - tol);
    var voltageViol = Math.max(0.0, -uMin, uMax - this.bocfParams.u_max_cap - tol);

    var pw = this.weights;
    var vo2Viol = Math.max(0.0, -this.V_o2, this.V_o2 - pw.V_o2_cap - tol);
    var gkrViol = Math.max(0.0, pw.G_KR_MIN - this.g_Kr_factor - tol, this.g_Kr_factor - pw.G_KR_MAX - tol);
    var gcalViol = Math.max(0.0, pw.G_CAL_MIN - this.g_CaL_factor - tol, this.g_CaL_factor - pw.G_CAL_MAX - tol);
    var dfibViol = Math.max(0.0, pw.D_FIB_MIN - this.D_fibrosis_factor - tol, this.D_fibrosis_factor - pw.D_FIB_MAX - tol);
    var condViol = vo2Viol + gkrViol + gcalViol + dfibViol;

    var lapInv = this.lapInvariants || (this.csr ? verifyLaplacianInvariants(this.csr, 1e-12) : {
      passed: true, rowsumMax: 0.0, symErrMax: 0.0, offdiagMin: 0.0, maxDiagAbs: 0.0
    });
    var lapTol = 1e-10;
    var lapRowViol = lapInv.rowsumMax > lapTol ? lapInv.rowsumMax : 0.0;
    var lapSymViol = lapInv.symErrMax > lapTol ? lapInv.symErrMax : 0.0;
    var lapOffViol = lapInv.offdiagMin < -lapTol ? -lapInv.offdiagMin : 0.0;

    var R_cons = nonfiniteViolation + gatingViol + voltageViol + condViol + lapRowViol + lapSymViol + lapOffViol;

    return {
      uMin: uMin,
      uMax: uMax,
      vMin: vMin,
      vMax: vMax,
      wMin: wMin,
      wMax: wMax,
      sMin: sMin,
      sMax: sMax,
      cMaxBound: Math.max(this.c_O2, 1.0),
      lapRowsumMax: lapInv.rowsumMax,
      lapSymErrMax: lapInv.symErrMax,
      lapOffdiagMin: lapInv.offdiagMin,
      maxDiagAbs: this.csr ? this.csr.maxDiagAbs : 0.0,
      cflNumber: this.csr ? this.csr.cflNumber : 0.0,
      nDiffSub: this.csr ? this.csr.nDiffSub : 1,
      zMaxAbs: this.zMaxAbs,
      B_z: this.weights.B_z,
      R_cons: R_cons
    };
  };

  // ============================================================================
  // TANLabSession — Unified 5-Mode Controller, Schedule & Scientific Exporters
  // ============================================================================

  var SCHEDULE_PRESETS = Object.freeze({
    normoxia: [],
    hypoxia_shock: [
      { startStep: 2, endStep: 12, cExt: 0.35, pExt: 0.0 }
    ],
    double_pulse: [
      { startStep: 2, endStep: 4, cExt: 0.42, pExt: 0.0 },
      { startStep: 5, endStep: 7, cExt: 0.42, pExt: 1.10 },
      { startStep: 8, endStep: 8, cExt: 1.00, pExt: 1.10 },
      { startStep: 13, endStep: 14, cExt: 0.40, pExt: 0.0 },
      { startStep: 15, endStep: 18, cExt: 0.40, pExt: 1.10 }
    ]
  });

  function _cloneSchedule(phases) {
    if (!Array.isArray(phases)) return [];
    var out = [];
    for (var i = 0; i < phases.length; i++) {
      var ph = phases[i];
      out.push({
        startStep: ph.startStep | 0,
        endStep: ph.endStep | 0,
        cExt: Number(ph.cExt),
        pExt: ph.pExt === null || ph.pExt === undefined ? null : Number(ph.pExt)
      });
    }
    return out;
  }

  function _csvEscape(val) {
    if (val === null || val === undefined) return '';
    var s = String(val);
    if (s.indexOf(',') !== -1 || s.indexOf('"') !== -1 || s.indexOf('\n') !== -1 || s.indexOf('\r') !== -1) {
      return '"' + s.replace(/"/g, '""') + '"';
    }
    return s;
  }

  function TANLabSession(weightsBundle, options) {
    if (!weightsBundle || typeof weightsBundle !== 'object') {
      throw new Error('TANLabSession requires weightsBundle');
    }
    var opts = options || {};
    this.m3Weights = prepareM3Weights(weightsBundle);
    this.filmWeights = prepareFiLMWeights(weightsBundle);
    this.metabolicWeights = prepareMetabolicWeights(weightsBundle);
    this.cardiacWeights = prepareCardiacWeights(weightsBundle);

    this.sim1 = new Spheroid2DSimulator(this.m3Weights, opts.mode1Options || {});
    this.sim2 = new ImmuneTMESimulator(this.filmWeights, opts.mode2Options || {});
    this.sim3 = new Spheroid3DSimulator(this.m3Weights, opts.mode3Options || {});
    this.sim4 = new MetabolicTissueSimulator(this.metabolicWeights, opts.mode4Options || {});
    this.sim5 = new CardiacBOCFSimulator(this.cardiacWeights, opts.mode5Options || {});

    this._baselines = {
      mode1_2d: { cExt: 1.0, pExt: 0.0 },
      mode2_tme: { cExt: 1.0, pExt: null },
      mode3_3d: { cExt: 0.80, pExt: 0.0 },
      mode4_warburg: { cExt: 1.0, pExt: 1.0 },
      mode5_cardiac: { cExt: 0.96, pExt: null }
    };
    this._currentSupply = {
      mode1_2d: { cExt: 1.0, pExt: 0.0 },
      mode2_tme: { cExt: 1.0, pExt: null },
      mode3_3d: { cExt: 0.80, pExt: 0.0 },
      mode4_warburg: { cExt: 1.0, pExt: 1.0 },
      mode5_cardiac: { cExt: 0.96, pExt: null }
    };
    this._schedules = {
      mode1_2d: [],
      mode2_tme: [],
      mode3_3d: [],
      mode4_warburg: [],
      mode5_cardiac: []
    };
    this._scheduleEnabled = {
      mode1_2d: false,
      mode2_tme: false,
      mode3_3d: false,
      mode4_warburg: false,
      mode5_cardiac: false
    };
    this._histories = {
      mode1_2d: [],
      mode2_tme: [],
      mode3_3d: [],
      mode4_warburg: [],
      mode5_cardiac: []
    };

    this.mode = 'mode1_2d';
    this.resetMode('mode1_2d', { seed: opts.seed || 0 });
    this.resetMode('mode2_tme', { preset: 'hot_inflamed', seed: opts.seed || 0 });
    this.resetMode('mode3_3d', { seed: opts.seed || 0 });
    this.resetMode('mode4_warburg', { seed: opts.seed || 0 });
    this.resetMode('mode5_cardiac', { preset: 'healthy_control', seed: opts.seed || 0 });

    if (opts.mode) {
      this.setMode(opts.mode);
    }
  }

  TANLabSession.prototype.getSimulator = function (mode) {
    var m = mode || this.mode;
    if (m === 'mode1_2d') return this.sim1;
    if (m === 'mode2_tme') return this.sim2;
    if (m === 'mode3_3d') return this.sim3;
    if (m === 'mode4_warburg') return this.sim4;
    if (m === 'mode5_cardiac') return this.sim5;
    throw new Error('Unknown mode: ' + m);
  };

  TANLabSession.prototype.getMode = function () {
    return this.mode;
  };

  TANLabSession.prototype.setMode = function (mode) {
    if (
      mode !== 'mode1_2d' &&
      mode !== 'mode2_tme' &&
      mode !== 'mode3_3d' &&
      mode !== 'mode4_warburg' &&
      mode !== 'mode5_cardiac'
    ) {
      throw new Error(
        "Unsupported mode: '" + mode +
        "'; expected 'mode1_2d', 'mode2_tme', 'mode3_3d', 'mode4_warburg', or 'mode5_cardiac'."
      );
    }
    this.mode = mode;
    return this.getTelemetry();
  };

  TANLabSession.prototype.setBaseline = function (cExt, pExt, mode) {
    var m = mode || this.mode;
    if (!this._baselines[m]) throw new Error('Unknown mode: ' + m);
    if (cExt !== undefined && cExt !== null) {
      this._baselines[m].cExt = Number(cExt);
    }
    var noPExt = m === 'mode2_tme' || m === 'mode5_cardiac';
    if (!noPExt && pExt !== undefined && pExt !== null) {
      this._baselines[m].pExt = Number(pExt);
    }
    if (noPExt) {
      this._baselines[m].pExt = null;
    }
    return Object.assign({}, this._baselines[m]);
  };

  TANLabSession.prototype.setSchedule = function (phases, enabled, mode) {
    var m = mode || this.mode;
    if (!this._schedules[m]) throw new Error('Unknown mode: ' + m);
    this._schedules[m] = _cloneSchedule(phases);
    if (enabled !== undefined) {
      this._scheduleEnabled[m] = Boolean(enabled);
    }
    return _cloneSchedule(this._schedules[m]);
  };

  TANLabSession.prototype.setScheduleEnabled = function (enabled, mode) {
    var m = mode || this.mode;
    if (!this._schedules[m]) throw new Error('Unknown mode: ' + m);
    this._scheduleEnabled[m] = Boolean(enabled);
    return this._scheduleEnabled[m];
  };

  TANLabSession.prototype.applySchedulePreset = function (presetName, enabled, mode) {
    var key = String(presetName).trim().toLowerCase();
    var preset = SCHEDULE_PRESETS[key];
    if (!preset) {
      throw new Error("Unknown schedule preset: '" + presetName + "'");
    }
    return this.setSchedule(preset, enabled !== undefined ? enabled : true, mode);
  };

  TANLabSession.prototype.resolveSupplyForStep = function (stepIdx, overrideSupply, mode) {
    var m = mode || this.mode;
    var base = this._baselines[m];
    var noPExt = m === 'mode2_tme' || m === 'mode5_cardiac';
    var cExt = base.cExt;
    var pExt = noPExt ? null : base.pExt;

    if (this._scheduleEnabled[m]) {
      var sched = this._schedules[m];
      for (var i = 0; i < sched.length; i++) {
        var ph = sched[i];
        if (ph.startStep <= stepIdx && stepIdx <= ph.endStep) {
          cExt = Number(ph.cExt);
          if (!noPExt && ph.pExt !== null && ph.pExt !== undefined) {
            pExt = Number(ph.pExt);
          }
          break;
        }
      }
    }

    if (overrideSupply && typeof overrideSupply === 'object') {
      if (overrideSupply.cExt !== undefined && overrideSupply.cExt !== null) {
        cExt = Number(overrideSupply.cExt);
      }
      if (!noPExt && overrideSupply.pExt !== undefined && overrideSupply.pExt !== null) {
        pExt = Number(overrideSupply.pExt);
      }
    }

    return { cExt: cExt, pExt: pExt };
  };

  TANLabSession.prototype._buildTelemetryForMode = function (m) {
    var sim = this.getSimulator(m);
    var obs = sim.computeObservables();
    var diag = sim.computeDiagnostics();
    var sup = this._currentSupply[m];

    if (m === 'mode5_cardiac') {
      return {
        mode: m,
        stepCount: sim.stepCount,
        t: sim.tMs,
        nActive: sim.Nx * sim.Ny,
        nParams: this.cardiacWeights.n_params,
        fp32Bytes: this.cardiacWeights.fp32_bytes,
        R_cons: diag.R_cons,
        cMin: sim.c_O2,
        cMax: sim.c_O2,
        cExt: sim.c_O2,
        pExt: null,
        zMaxAbs: diag.zMaxAbs,
        B_z: diag.B_z,
        observables: obs,
        diagnostics: diag
      };
    }

    var isTme = m === 'mode2_tme';
    var w = isTme ? this.filmWeights : (m === 'mode4_warburg' ? this.metabolicWeights : this.m3Weights);

    return {
      mode: m,
      stepCount: sim.stepCount,
      t: sim.t,
      nActive: sim.nActive,
      nParams: w.n_params,
      fp32Bytes: w.fp32_bytes,
      R_cons: diag.R_cons,
      cMin: diag.cMin,
      cMax: diag.cMax,
      cExt: sup.cExt,
      pExt: isTme ? null : sup.pExt,
      zMaxAbs: diag.zMaxAbs,
      B_z: diag.B_z,
      observables: obs,
      diagnostics: diag
    };
  };

  TANLabSession.prototype.resetMode = function (mode, options) {
    var m = mode || this.mode;
    var opts = options || {};
    var seed = opts.seed !== undefined ? (opts.seed | 0) : 0;

    if (m === 'mode1_2d') {
      var c1 = opts.cExt !== undefined ? Number(opts.cExt) : 1.0;
      var p1 = opts.pExt !== undefined ? Number(opts.pExt) : 0.0;
      this._baselines.mode1_2d = { cExt: c1, pExt: p1 };
      this._currentSupply.mode1_2d = { cExt: c1, pExt: p1 };
      this.sim1.initSpheroid(
        opts.nCells !== undefined ? opts.nCells : 220,
        opts.radius !== undefined ? opts.radius : 0.28,
        seed,
        c1,
        p1
      );
    } else if (m === 'mode2_tme') {
      var c2 = opts.cExt !== undefined ? Number(opts.cExt) : 1.0;
      var preset = opts.preset !== undefined ? opts.preset : this.sim2.preset || 'hot_inflamed';
      this._baselines.mode2_tme = { cExt: c2, pExt: null };
      this._currentSupply.mode2_tme = { cExt: c2, pExt: null };
      this.sim2.initTME(preset, Object.assign({}, opts, { seed: seed, cExt: c2 }));
    } else if (m === 'mode3_3d') {
      var c3 = opts.cExt !== undefined ? Number(opts.cExt) : 0.80;
      var p3 = opts.pExt !== undefined ? Number(opts.pExt) : 0.0;
      this._baselines.mode3_3d = { cExt: c3, pExt: p3 };
      this._currentSupply.mode3_3d = { cExt: c3, pExt: p3 };
      this.sim3.initSpheroid(
        opts.nCells !== undefined ? opts.nCells : 900,
        opts.radius !== undefined ? opts.radius : 0.20,
        seed,
        c3,
        p3
      );
    } else if (m === 'mode4_warburg') {
      var c4 = opts.cExt !== undefined ? Number(opts.cExt) : 1.0;
      var p4 = opts.pExt !== undefined ? Number(opts.pExt) : 1.0;
      var g4 = opts.gExt !== undefined ? Number(opts.gExt) : 1.0;
      var h4 = opts.hExt !== undefined ? Number(opts.hExt) : 0.0;
      var dt4 = opts.drugType !== undefined ? opts.drugType : (this.sim4.drugType || 'weak_base');
      var gb4 = opts.gammaBuf !== undefined ? opts.gammaBuf : (this.sim4.gammaBuf || 1.0);
      this._baselines.mode4_warburg = { cExt: c4, pExt: p4 };
      this._currentSupply.mode4_warburg = { cExt: c4, pExt: p4 };
      this.sim4.initSpheroid(
        opts.nCells !== undefined ? opts.nCells : 500,
        opts.radius !== undefined ? opts.radius : 0.45,
        seed,
        { cExt: c4, gExt: g4, hExt: h4, pExt: p4, drugType: dt4, gammaBuf: gb4 }
      );
    } else if (m === 'mode5_cardiac') {
      var cPreset = opts.preset !== undefined ? opts.preset : (this.sim5.preset || 'healthy_control');
      this.sim5.initCardiac(cPreset, Object.assign({}, opts, { seed: seed }));
      this._baselines.mode5_cardiac = { cExt: this.sim5.c_O2, pExt: null };
      this._currentSupply.mode5_cardiac = { cExt: this.sim5.c_O2, pExt: null };
    } else {
      throw new Error('Unknown mode: ' + m);
    }

    this._histories[m] = [this._buildTelemetryForMode(m)];
    return this._histories[m][0];
  };

  TANLabSession.prototype.step = function (nSteps, overrideSupply, stepOptions) {
    var steps = nSteps === undefined ? 1 : (nSteps | 0);
    if (steps < 0) throw new Error('nSteps must be >= 0');
    var m = this.mode;
    var sim = this.getSimulator(m);

    for (var s = 0; s < steps; s++) {
      if (m === 'mode5_cardiac') {
        sim.step(stepOptions);
        this._currentSupply.mode5_cardiac = { cExt: sim.c_O2, pExt: null };
      } else {
        var sup = this.resolveSupplyForStep(sim.stepCount, overrideSupply, m);
        this._currentSupply[m] = sup;
        if (m === 'mode2_tme') {
          sim.step(sup.cExt, stepOptions);
        } else {
          sim.step(sup.cExt, sup.pExt, stepOptions);
        }
      }
      this._histories[m].push(this._buildTelemetryForMode(m));
    }

    return this.getTelemetry();
  };

  TANLabSession.prototype.triggerIntervention = function () {
    var res = this.sim2.triggerIntervention();
    var hist = this._histories.mode2_tme;
    if (hist.length > 0) {
      hist[hist.length - 1] = this._buildTelemetryForMode('mode2_tme');
    } else {
      hist.push(this._buildTelemetryForMode('mode2_tme'));
    }
    return res;
  };

  TANLabSession.prototype.setMode4DrugType = function (drugType) {
    var res = this.sim4.setDrugType(drugType);
    var hist = this._histories.mode4_warburg;
    if (hist.length > 0) {
      hist[hist.length - 1] = this._buildTelemetryForMode('mode4_warburg');
    } else {
      hist.push(this._buildTelemetryForMode('mode4_warburg'));
    }
    return res;
  };

  TANLabSession.prototype.setMode4BufferAlkalization = function (enabledOrGamma) {
    var res = this.sim4.setBufferAlkalization(enabledOrGamma);
    var hist = this._histories.mode4_warburg;
    if (hist.length > 0) {
      hist[hist.length - 1] = this._buildTelemetryForMode('mode4_warburg');
    } else {
      hist.push(this._buildTelemetryForMode('mode4_warburg'));
    }
    return res;
  };

  TANLabSession.prototype.setMode5HerGBlockade = function (severity, opts) {
    var res = this.sim5.setHerGBlockade(severity, opts);
    this._baselines.mode5_cardiac = { cExt: this.sim5.c_O2, pExt: null };
    this._currentSupply.mode5_cardiac = { cExt: this.sim5.c_O2, pExt: null };
    var hist = this._histories.mode5_cardiac;
    if (hist.length > 0) {
      hist[hist.length - 1] = this._buildTelemetryForMode('mode5_cardiac');
    } else {
      hist.push(this._buildTelemetryForMode('mode5_cardiac'));
    }
    return res;
  };

  TANLabSession.prototype.setMode5Anisotropic = function (enabled) {
    var res = this.sim5.setAnisotropic(enabled);
    var hist = this._histories.mode5_cardiac;
    if (hist.length > 0) {
      hist[hist.length - 1] = this._buildTelemetryForMode('mode5_cardiac');
    } else {
      hist.push(this._buildTelemetryForMode('mode5_cardiac'));
    }
    return res;
  };

  TANLabSession.prototype.triggerS2 = function (opts) {
    var res = this.sim5.triggerS2(opts);
    this._baselines.mode5_cardiac = { cExt: this.sim5.c_O2, pExt: null };
    this._currentSupply.mode5_cardiac = { cExt: this.sim5.c_O2, pExt: null };
    var hist = this._histories.mode5_cardiac;
    var rec = this._buildTelemetryForMode('mode5_cardiac');
    if (hist.length > 0) {
      hist[hist.length - 1] = rec;
    } else {
      hist.push(rec);
    }
    return res;
  };

  TANLabSession.prototype.stimulateCardiac = function (normX, normY, radiusNodes, amp, durMs, opts) {
    var res = this.sim5.stimulateAt(normX, normY, radiusNodes, amp, durMs, opts);
    var hist = this._histories.mode5_cardiac;
    var rec = this._buildTelemetryForMode('mode5_cardiac');
    if (hist.length > 0) {
      hist[hist.length - 1] = rec;
    } else {
      hist.push(rec);
    }
    return res;
  };

  TANLabSession.prototype.getTelemetry = function (mode) {
    return this._buildTelemetryForMode(mode || this.mode);
  };

  TANLabSession.prototype.getHistory = function (mode) {
    var m = mode || this.mode;
    if (!this._histories[m]) throw new Error('Unknown mode: ' + m);
    return this._histories[m].slice();
  };

  TANLabSession.prototype.exportCSV = function (mode) {
    var m = mode || this.mode;
    var hist = this._histories[m];
    if (!hist || hist.length === 0) {
      hist = [this._buildTelemetryForMode(m)];
    }

    var baseCols = ['mode', 'step', 't', 'nActive', 'cExt', 'pExt', 'cMin', 'cMax', 'R_cons', 'zMaxAbs', 'B_z'];
    var modeCols;
    if (m === 'mode1_2d') {
      modeCols = ['nProl', 'nQuiesc', 'nNecr', 'M_alive', 'M_necr', 'M_tot', 'R_eff', 'R_inhib', 'R_necr', 'phi', 'eta', 'pMin', 'pMax'];
    } else if (m === 'mode2_tme') {
      modeCols = ['tumorBiomass', 'tumorSurvival', 'tumorCount', 'tcellCount', 'macrophageCount', 'cafCount', 'coreTcellInfiltration', 'meanTcellRadius', 'marginTcellFraction', 'meanC', 'meanQ', 'maxQ', 'qMin', 'qMax'];
    } else if (m === 'mode3_3d') {
      modeCols = ['nProl', 'nQuiesc', 'nNecr', 'M_alive', 'M_necr', 'M_tot', 'R_eff_3d', 'phi_3d', 'eta_3d', 'r_mean_prol', 'r_mean_quiesc', 'r_mean_necr', 'three_layer_ordered', 'pMin', 'pMax'];
    } else if (m === 'mode4_warburg') {
      modeCols = ['pH_core_mean', 'pH_rim_mean', 'pH_min', 'c_core_mean', 'c_rim_mean', 'g_core_mean', 'g_rim_mean', 'p_core_mean', 'p_int_core_mean', 'p_int_rim_mean', 'corePIntUptakeRatio', 'viableTumorFraction', 'viableCellFraction', 'survivalRatio', 'totalViableBiomass', 'gMin', 'gMax', 'pMin', 'pMax'];
    } else if (m === 'mode5_cardiac') {
      modeCols = ['apd90Ms', 'refApd90Ms', 'probeApd90Ms', 'eadDetected', 'reentrySustained', 'activeFraction', 'spatialSpan', 'b_hERG', 'c_O2', 'stretch', 'g_Kr_factor', 'g_CaL_factor', 'D_fibrosis_factor', 'V_o2', 'uMin', 'uMax', 'vMin', 'wMin', 'sMin'];
    } else {
      throw new Error('Unknown mode: ' + m);
    }

    var allCols = baseCols.concat(modeCols);
    var lines = [allCols.join(',')];

    for (var i = 0; i < hist.length; i++) {
      var rec = hist[i];
      var obs = rec.observables || {};
      var diag = rec.diagnostics || {};
      var row = [
        rec.mode,
        rec.stepCount,
        rec.t,
        rec.nActive,
        rec.cExt,
        rec.pExt === null ? '' : rec.pExt,
        rec.cMin,
        rec.cMax,
        rec.R_cons,
        rec.zMaxAbs,
        rec.B_z
      ];
      for (var c = 0; c < modeCols.length; c++) {
        var key = modeCols[c];
        var val = obs[key] !== undefined ? obs[key] : diag[key];
        row.push(_csvEscape(val));
      }
      lines.push(row.join(','));
    }

    return lines.join('\n');
  };

  TANLabSession.prototype.exportScenarioJSON = function (mode) {
    var m = mode || this.mode;
    var w = m === 'mode2_tme' ? this.filmWeights
      : (m === 'mode4_warburg' ? this.metabolicWeights
        : (m === 'mode5_cardiac' ? this.cardiacWeights : this.m3Weights));
    var hist = this._histories[m];
    if (!hist || hist.length === 0) {
      hist = [this._buildTelemetryForMode(m)];
    }

    var payload = {
      schema_version: 'tan_lab_scenario_v2',
      mode: m,
      model: {
        n_params: w.n_params,
        fp32_bytes: w.fp32_bytes,
        weights_sha256: w.sha256_fp32_weights
      },
      schedule: _cloneSchedule(this._schedules[m]),
      schedule_enabled: this._scheduleEnabled[m],
      baseline: Object.assign({}, this._baselines[m]),
      current_telemetry: this._buildTelemetryForMode(m),
      history: hist
    };

    return JSON.stringify(payload, null, 2);
  };

  return {
    GOLDEN_ANGLE_INV: GOLDEN_ANGLE_INV,
    PLASTIC_RATIO_INV: PLASTIC_RATIO_INV,
    CELL_TYPES: CELL_TYPES,
    CELL_TYPE_NAMES: CELL_TYPE_NAMES,
    SIM_CONFIG: SIM_CONFIG,
    TME_DEFAULTS: TME_DEFAULTS,
    TME_PRESETS: TME_PRESETS,
    SPHEROID_3D_DEFAULTS: SPHEROID_3D_DEFAULTS,
    METABOLIC_DEFAULTS: METABOLIC_DEFAULTS,
    METABOLIC_CONS_TOL: METABOLIC_CONS_TOL,
    DRUG_CLASSES: DRUG_CLASSES,
    DEFAULT_BOCF_PARAMS: DEFAULT_BOCF_PARAMS,
    CARDIAC_DEFAULTS: CARDIAC_DEFAULTS,
    CARDIAC_PRESETS: CARDIAC_PRESETS,
    SCHEDULE_PRESETS: SCHEDULE_PRESETS,
    softplus: softplus,
    sigmoid: sigmoid,
    clamp: clamp,
    createMulberry32: createMulberry32,
    prepareM3Weights: prepareM3Weights,
    prepareFiLMWeights: prepareFiLMWeights,
    prepareMetabolicWeights: prepareMetabolicWeights,
    prepareCardiacWeights: prepareCardiacWeights,
    prepareWeights: prepareWeights,
    m3ForwardStep: m3ForwardStep,
    filmForwardStep: filmForwardStep,
    metabolicForwardStep: metabolicForwardStep,
    cardiacForwardStep: cardiacForwardStep,
    warburgFactor: warburgFactor,
    acidToPH: acidToPH,
    pHToAcidCue: pHToAcidCue,
    ionTrappingFactor: ionTrappingFactor,
    bocfIonicStepScalar: bocfIonicStepScalar,
    runBocf0DBurst: runBocf0DBurst,
    buildAnisotropicMyofibrilCSR: buildAnisotropicMyofibrilCSR,
    verifyLaplacianInvariants: verifyLaplacianInvariants,
    computeAPD90WithStatus: computeAPD90WithStatus,
    computeAPD90: computeAPD90,
    detectEAD: detectEAD,
    computeReentryMetrics: computeReentryMetrics,
    Spheroid2DSimulator: Spheroid2DSimulator,
    TANTissueSimulator: Spheroid2DSimulator,
    ImmuneTMESimulator: ImmuneTMESimulator,
    Spheroid3DSimulator: Spheroid3DSimulator,
    MetabolicTissueSimulator: MetabolicTissueSimulator,
    CardiacBOCFSimulator: CardiacBOCFSimulator,
    pack3DSpheroid: pack3DSpheroid,
    TANLabSession: TANLabSession
  };
});
