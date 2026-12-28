"""Black-box acceptance, equivalence, and smoke test suite for demo_web/.

Covers SPEC.md §4.4:
1. Weights & Checksum Integrity (weights_m3_578.json vs step1_M3_best.pt).
2. JS-vs-PyTorch Equivalence (max_abs_err < 1e-5 in 'euler' and 'exp_euler',
   tested with both nested JS arrays and flat Float64Array buffers, plus
   independent live PyTorch M3TANCell cross-check of ref_step_fixture.json).
3. JS Engine Behavioral & Invariant Smoke Tests (t=0 readout, M_mech=1 & 5
   multi-step mitosis/dissipation/conservation, normal & wrap-around
   exciseWedge, exciseBrush segment distance + rate-buffer compaction,
   empty-tissue guard, Hypoxia Shock & Double-Pulse Drug stateful prevCMax /
   prevPMax bounds, and 50-step ~700-cell performance benchmark).
4. HTML & file:// / GitHub-Pages Readiness (inline weights JSON parity, zero
   ES modules, zero external http/https dependencies, local tan_engine.js link,
   Lean 4 / R_cons badge, and all 5 presets).

Runnable via:
    python demo_web/test_web_equivalence.py
    pytest demo_web/test_web_equivalence.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


DEMO_WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_WEB_DIR.parent
CHECKPOINT_PATH = REPO_ROOT / "results" / "checkpoints" / "step1_M3_best.pt"
WEIGHTS_JSON_PATH = DEMO_WEB_DIR / "weights_m3_578.json"
FIXTURE_JSON_PATH = DEMO_WEB_DIR / "ref_step_fixture.json"
ENGINE_JS_PATH = DEMO_WEB_DIR / "tan_engine.js"
INDEX_HTML_PATH = DEMO_WEB_DIR / "index.html"

EXPECTED_N_TENSORS = 25
EXPECTED_N_PARAMS = 578
EXPECTED_FP32_BYTES = 2312
EXPECTED_BZ = 1.375733733177185
EQUIV_TOL = 1e-5

REQUIRED_BADGE = "578 params (2.3 KB) · Formally Verified in Lean 4 · R_cons = 0.0000"
REQUIRED_PRESETS = (
    "1/3 Surgical Wedge Cut",
    "Normoxia Growth",
    "Hypoxia Shock",
    "Double-Pulse Drug",
    "Reset Spheroid",
)


def _compute_sorted_fp32_sha256(state_dict: Dict[str, Any]) -> Tuple[str, int, int]:
    """Compute SHA-256 over sorted keys in contiguous <f4 C-order bytes."""
    h = hashlib.sha256()
    n_params = 0
    total_bytes = 0
    for key in sorted(state_dict.keys()):
        val = state_dict[key]
        if isinstance(val, torch.Tensor):
            arr = val.detach().cpu().numpy()
        else:
            arr = np.asarray(val, dtype=np.float32)
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        raw = arr_f32.tobytes(order="C")
        h.update(raw)
        n_params += int(arr_f32.size)
        total_bytes += len(raw)
    return h.hexdigest(), n_params, total_bytes


def _extract_fixture_inputs(fixture: Dict[str, Any]) -> Tuple[Any, Any, Any, float]:
    src = fixture.get("inputs", fixture)
    u = src.get("u")
    z = src.get("z")
    H = src.get("H")
    dt = src.get("dt", fixture.get("dt", 0.25))
    if u is None or z is None or H is None:
        raise KeyError("ref_step_fixture.json must contain u, z, H inputs")
    return u, z, H, float(dt)


def _extract_fixture_mode_outputs(fixture: Dict[str, Any], mode: str) -> Dict[str, Any]:
    if mode in fixture and isinstance(fixture[mode], dict):
        return fixture[mode]
    for container_key in ("outputs", "modes", "reference", "results"):
        container = fixture.get(container_key)
        if isinstance(container, dict) and mode in container:
            return container[mode]
    raise KeyError(f"Could not locate reference outputs for mode={mode!r} in ref_step_fixture.json")


def _run_node_script(js_body: str, timeout: int = 60) -> Dict[str, Any]:
    """Execute a Node.js script via stdin and parse its JSON stdout."""
    preamble = (
        "const path = require('path');\n"
        "const fs = require('fs');\n"
        f"const DEMO_WEB_DIR = {json.dumps(str(DEMO_WEB_DIR))};\n"
        "const TANEngine = require(path.join(DEMO_WEB_DIR, 'tan_engine.js'));\n"
        "function resolvePreparedWeights(weightsJson) {\n"
        "  if (typeof TANEngine.prepareWeights === 'function') {\n"
        "    return TANEngine.prepareWeights(weightsJson);\n"
        "  }\n"
        "  if (typeof TANEngine.TANTissueSimulator === 'function') {\n"
        "    const s = new TANEngine.TANTissueSimulator(weightsJson);\n"
        "    if (s && s.weights) return s.weights;\n"
        "  }\n"
        "  return weightsJson;\n"
        "}\n"
    )
    proc = subprocess.run(
        ["node", "-"],
        input=preamble + "\n" + js_body,
        text=True,
        capture_output=True,
        cwd=str(DEMO_WEB_DIR),
        timeout=timeout,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node.js execution failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    stdout = proc.stdout.strip()
    if not stdout:
        raise AssertionError(f"Node.js produced empty stdout. STDERR:\n{proc.stderr}")
    last_line = stdout.splitlines()[-1]
    return json.loads(last_line)


class _AssetAuditHTMLParser(HTMLParser):
    """Lightweight HTML parser for offline/asset/inline-weights auditing."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.scripts: List[Dict[str, Any]] = []
        self.links: List[Dict[str, str]] = []
        self.external_attrs: List[Tuple[str, str, str]] = []
        self.style_blocks: List[str] = []
        self._in_script = False
        self._current_script: Optional[Dict[str, Any]] = None
        self._script_chunks: List[str] = []
        self._in_style = False
        self._style_chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        for attr_name in ("src", "href", "poster", "data"):
            if attr_name in attr_map and attr_map[attr_name]:
                self.external_attrs.append((tag_l, attr_name, attr_map[attr_name].strip()))

        if tag_l == "script":
            self._in_script = True
            self._current_script = dict(attr_map)
            self._script_chunks = []
        elif tag_l == "link":
            self.links.append(attr_map)
        elif tag_l == "style":
            self._in_style = True
            self._style_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_chunks.append(data)
        elif self._in_style:
            self._style_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script" and self._in_script:
            assert self._current_script is not None
            self._current_script["text"] = "".join(self._script_chunks)
            self.scripts.append(self._current_script)
            self._in_script = False
            self._current_script = None
            self._script_chunks = []
        elif tag_l == "style" and self._in_style:
            self.style_blocks.append("".join(self._style_chunks))
            self._in_style = False
            self._style_chunks = []


class TestWebEquivalence(unittest.TestCase):
    """Acceptance, equivalence, and smoke test suite for demo_web/."""

    def test_01_weights_and_checksum_integrity(self) -> None:
        self.assertTrue(CHECKPOINT_PATH.is_file(), f"Missing checkpoint: {CHECKPOINT_PATH}")
        self.assertTrue(WEIGHTS_JSON_PATH.is_file(), f"Missing exported weights: {WEIGHTS_JSON_PATH}")

        weights_json = json.loads(WEIGHTS_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(weights_json.get("model_name"), "M3")
        self.assertEqual(weights_json.get("n_params"), EXPECTED_N_PARAMS)
        self.assertEqual(weights_json.get("fp32_bytes"), EXPECTED_FP32_BYTES)

        cfg = weights_json.get("config", {})
        self.assertEqual(cfg.get("W"), 5)
        self.assertEqual(cfg.get("d_u"), 4)
        self.assertEqual(cfg.get("d_z"), 4)
        self.assertAlmostEqual(float(cfg.get("V_max_cap", 0.0)), 0.004, places=9)
        self.assertAlmostEqual(float(cfg.get("r_prol_cap", 0.0)), 0.6, places=9)
        self.assertAlmostEqual(float(cfg.get("r_death_cap", 0.0)), 0.8, places=9)
        self.assertAlmostEqual(float(cfg.get("chi_cap", 0.0)), 0.15, places=9)
        self.assertAlmostEqual(float(cfg.get("B_z", 0.0)), EXPECTED_BZ, places=6)

        json_sd = weights_json.get("state_dict")
        self.assertIsInstance(json_sd, dict)
        self.assertEqual(len(json_sd), EXPECTED_N_TENSORS)

        json_sha, json_n_params, json_fp32_bytes = _compute_sorted_fp32_sha256(json_sd)
        self.assertEqual(json_n_params, EXPECTED_N_PARAMS)
        self.assertEqual(json_fp32_bytes, EXPECTED_FP32_BYTES)
        self.assertEqual(weights_json.get("sha256_fp32_weights"), json_sha)

        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        self.assertEqual(ckpt.get("model_name"), "M3")
        self.assertEqual(ckpt.get("n_params"), EXPECTED_N_PARAMS)
        ckpt_sd = ckpt["state_dict"]
        self.assertEqual(len(ckpt_sd), EXPECTED_N_TENSORS)
        self.assertEqual(sorted(json_sd.keys()), sorted(ckpt_sd.keys()))

        ckpt_sha, ckpt_n_params, ckpt_fp32_bytes = _compute_sorted_fp32_sha256(ckpt_sd)
        self.assertEqual(ckpt_n_params, EXPECTED_N_PARAMS)
        self.assertEqual(ckpt_fp32_bytes, EXPECTED_FP32_BYTES)
        self.assertEqual(ckpt_sha, json_sha)

        for key in sorted(ckpt_sd.keys()):
            t_ckpt = np.ascontiguousarray(ckpt_sd[key].detach().cpu().numpy(), dtype="<f4")
            t_json = np.ascontiguousarray(np.asarray(json_sd[key], dtype=np.float32), dtype="<f4")
            self.assertEqual(t_json.shape, t_ckpt.shape, f"Shape mismatch on {key}")
            np.testing.assert_array_equal(t_json, t_ckpt, err_msg=f"FP32 bit mismatch on {key}")

        print(
            f"[OK] test_01_weights_and_checksum_integrity: "
            f"{EXPECTED_N_TENSORS} tensors, {json_n_params} params ({json_fp32_bytes} B), "
            f"sha256={json_sha[:16]}..."
        )

    def test_02_js_vs_pytorch_equivalence(self) -> None:
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing JS engine: {ENGINE_JS_PATH}")
        self.assertTrue(WEIGHTS_JSON_PATH.is_file(), f"Missing weights JSON: {WEIGHTS_JSON_PATH}")
        self.assertTrue(FIXTURE_JSON_PATH.is_file(), f"Missing fixture JSON: {FIXTURE_JSON_PATH}")

        fixture = json.loads(FIXTURE_JSON_PATH.read_text(encoding="utf-8"))
        u_raw, z_raw, H_raw, dt = _extract_fixture_inputs(fixture)
        u_np = np.asarray(u_raw, dtype=np.float64)
        z_np = np.asarray(z_raw, dtype=np.float64)
        H_np = np.asarray(H_raw, dtype=np.float64)
        self.assertEqual(u_np.shape, (8, 4))
        self.assertEqual(z_np.shape, (8, 4))
        self.assertEqual(H_np.shape, (8, 5, 4))

        # Independent PyTorch M3TANCell verification against fixture
        sys_src = str(REPO_ROOT / "src")
        if sys_src not in sys.path:
            sys.path.insert(0, sys_src)
        from tan_tissue.models import M3TANCell

        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        u_t = torch.tensor(u_np, dtype=torch.float32)
        z_t = torch.tensor(z_np, dtype=torch.float32)
        H_t = torch.tensor(H_np, dtype=torch.float32)

        for mode in ("euler", "exp_euler"):
            ref_mode = _extract_fixture_mode_outputs(fixture, mode)
            model = M3TANCell(latent_integrator=mode)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            with torch.no_grad():
                pt_z_next, pt_H_next, pt_out = model.forward_step(u_t, z_t, H_t, dt)
            pt_map = {
                "z_next": pt_z_next.numpy(),
                "H_next": pt_H_next.numpy(),
                "V_max": pt_out["V_max"].numpy(),
                "r_prol": pt_out["r_prol"].numpy(),
                "r_death": pt_out["r_death"].numpy(),
                "chi": pt_out["chi"].numpy(),
            }
            for k, pt_arr in pt_map.items():
                fix_arr = np.asarray(ref_mode[k], dtype=np.float64)
                self.assertEqual(fix_arr.shape, pt_arr.shape, f"Fixture shape mismatch for {mode}.{k}")
                err = float(np.max(np.abs(fix_arr - pt_arr.astype(np.float64))))
                self.assertLess(err, 1e-6, f"Fixture diverges from live PyTorch on {mode}.{k}: {err}")

        # Execute JS m3ForwardStep in Node.js for BOTH 'euler' and 'exp_euler'
        # and BOTH nested-array and flat-Float64Array input forms.
        js_code = r"""
const weightsJson = JSON.parse(fs.readFileSync(path.join(DEMO_WEB_DIR, 'weights_m3_578.json'), 'utf8'));
const fixture = JSON.parse(fs.readFileSync(path.join(DEMO_WEB_DIR, 'ref_step_fixture.json'), 'utf8'));
const prep = resolvePreparedWeights(weightsJson);

const inp = fixture.inputs || fixture;
const uNested = inp.u;
const zNested = inp.z;
const HNested = inp.H;
const dt = Number(inp.dt !== undefined ? inp.dt : (fixture.dt !== undefined ? fixture.dt : 0.25));
const N = uNested.length;
const W = HNested[0].length;

function flatten2D(a) {
  const rows = a.length, cols = a[0].length;
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[i * cols + j] = a[i][j];
  }
  return out;
}
function flatten3D(a) {
  const d0 = a.length, d1 = a[0].length, d2 = a[0][0].length;
  const out = new Float64Array(d0 * d1 * d2);
  for (let i = 0; i < d0; i++) {
    for (let j = 0; j < d1; j++) {
      for (let k = 0; k < d2; k++) out[(i * d1 + j) * d2 + k] = a[i][j][k];
    }
  }
  return out;
}
function getRef(mode) {
  if (fixture[mode]) return fixture[mode];
  for (const ck of ['outputs', 'modes', 'reference', 'results']) {
    if (fixture[ck] && fixture[ck][mode]) return fixture[ck][mode];
  }
  throw new Error('Missing fixture outputs for ' + mode);
}
function maxAbsErr(actualTyped, expectedNested) {
  let flatExp;
  if (Array.isArray(expectedNested[0])) {
    if (Array.isArray(expectedNested[0][0])) flatExp = flatten3D(expectedNested);
    else flatExp = flatten2D(expectedNested);
  } else {
    flatExp = Float64Array.from(expectedNested);
  }
  if (actualTyped.length !== flatExp.length) {
    throw new Error('Length mismatch: ' + actualTyped.length + ' vs ' + flatExp.length);
  }
  let m = 0.0;
  for (let i = 0; i < flatExp.length; i++) {
    const v = actualTyped[i];
    if (!Number.isFinite(v)) throw new Error('Non-finite JS output at index ' + i);
    const d = Math.abs(v - flatExp[i]);
    if (d > m) m = d;
  }
  return m;
}
function maxDiffTyped(a, b) {
  if (a.length !== b.length) throw new Error('Typed length mismatch');
  let m = 0.0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

const uFlat = flatten2D(uNested);
const zFlat = flatten2D(zNested);
const HFlat = flatten3D(HNested);
const outBuffers = {
  z_next: new Float64Array(N * 4),
  H_next: new Float64Array(N * W * 4),
  V_max: new Float64Array(N),
  r_prol: new Float64Array(N),
  r_death: new Float64Array(N),
  chi: new Float64Array(N),
};

const keys = ['z_next', 'H_next', 'V_max', 'r_prol', 'r_death', 'chi'];
const report = {};
for (const mode of ['euler', 'exp_euler']) {
  const ref = getRef(mode);
  const resNested = TANEngine.m3ForwardStep(uNested, zNested, HNested, dt, prep, mode, null);
  const resFlat = TANEngine.m3ForwardStep(uFlat, zFlat, HFlat, dt, prep, mode, outBuffers);

  const perKeyNested = {};
  const perKeyFlat = {};
  const nestedVsFlat = {};
  let modeMax = 0.0;
  for (const k of keys) {
    const eN = maxAbsErr(resNested[k], ref[k]);
    const eF = maxAbsErr(resFlat[k], ref[k]);
    const eNF = maxDiffTyped(resNested[k], resFlat[k]);
    perKeyNested[k] = eN;
    perKeyFlat[k] = eF;
    nestedVsFlat[k] = eNF;
    if (eN > modeMax) modeMax = eN;
    if (eF > modeMax) modeMax = eF;
  }
  report[mode] = {
    nested: perKeyNested,
    flat: perKeyFlat,
    nested_vs_flat: nestedVsFlat,
    mode_max_abs_err: modeMax,
  };
}
console.log(JSON.stringify(report));
"""
        report = _run_node_script(js_code)

        overall_max_err = 0.0
        for mode in ("euler", "exp_euler"):
            self.assertIn(mode, report)
            mode_rep = report[mode]
            overall_max_err = max(overall_max_err, float(mode_rep["mode_max_abs_err"]))
            for form in ("nested", "flat"):
                for tensor_name, err_val in mode_rep[form].items():
                    self.assertLess(
                        float(err_val),
                        EQUIV_TOL,
                        f"JS vs PyTorch error too large for {mode} ({form}) {tensor_name}: {err_val}",
                    )
            for tensor_name, nf_err in mode_rep["nested_vs_flat"].items():
                self.assertLess(
                    float(nf_err),
                    1e-12,
                    f"Nested vs Float64Array mismatch for {mode}.{tensor_name}: {nf_err}",
                )

        self.assertLess(overall_max_err, EQUIV_TOL)
        print(
            f"[OK] test_02_js_vs_pytorch_equivalence: "
            f"euler_max_err={report['euler']['mode_max_abs_err']:.3e}, "
            f"exp_euler_max_err={report['exp_euler']['mode_max_abs_err']:.3e}, "
            f"overall_max_abs_err={overall_max_err:.3e} (< {EQUIV_TOL:.1e})"
        )

    def test_03_js_engine_behavioral_and_invariants(self) -> None:
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing JS engine: {ENGINE_JS_PATH}")
        self.assertTrue(WEIGHTS_JSON_PATH.is_file(), f"Missing weights JSON: {WEIGHTS_JSON_PATH}")

        js_code = r"""
const { performance } = require('perf_hooks');
const weightsJson = JSON.parse(fs.readFileSync(path.join(DEMO_WEB_DIR, 'weights_m3_578.json'), 'utf8'));

function assert(cond, msg) {
  if (!cond) throw new Error('Assertion failed: ' + msg);
}
function pointToSegDist(px, py, ax, ay, bx, by) {
  const vx = bx - ax, vy = by - ay;
  const wx = px - ax, wy = py - ay;
  const len2 = vx * vx + vy * vy;
  if (len2 <= 1e-24) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0.0, Math.min(1.0, (wx * vx + wy * vy) / len2));
  const cx = ax + t * vx, cy = ay + t * vy;
  return Math.hypot(px - cx, py - cy);
}
function pointToPolylineDist(px, py, pts) {
  if (pts.length === 1) {
    const p0 = Array.isArray(pts[0]) ? { x: pts[0][0], y: pts[0][1] } : pts[0];
    return Math.hypot(px - p0.x, py - p0.y);
  }
  let best = Infinity;
  for (let i = 0; i < pts.length - 1; i++) {
    const a = Array.isArray(pts[i]) ? { x: pts[i][0], y: pts[i][1] } : pts[i];
    const b = Array.isArray(pts[i + 1]) ? { x: pts[i + 1][0], y: pts[i + 1][1] } : pts[i + 1];
    const d = pointToSegDist(px, py, a.x, a.y, b.x, b.y);
    if (d < best) best = d;
  }
  return best;
}
function computeCom(sim, n) {
  let mTot = 0.0, sx = 0.0, sy = 0.0;
  for (let i = 0; i < n; i++) {
    const m = Math.max(0.0, Math.min(1.0, sim.w[i] + sim.d[i]));
    mTot += m;
    sx += m * sim.x[2 * i];
    sy += m * sim.x[2 * i + 1];
  }
  if (mTot > 1e-12) return [sx / mTot, sy / mTot];
  let ux = 0.0, uy = 0.0;
  for (let i = 0; i < n; i++) { ux += sim.x[2 * i]; uy += sim.x[2 * i + 1]; }
  return [ux / n, uy / n];
}
function verifyAllFiniteAndBounds(sim, tag) {
  const n = sim.nActive;
  const L = sim.L;
  for (let i = 0; i < n; i++) {
    assert(Number.isFinite(sim.x[2 * i]) && Math.abs(sim.x[2 * i]) <= L + 1e-9, tag + ': x out of bounds');
    assert(Number.isFinite(sim.x[2 * i + 1]) && Math.abs(sim.x[2 * i + 1]) <= L + 1e-9, tag + ': y out of bounds');
    assert(Number.isFinite(sim.w[i]) && sim.w[i] >= -1e-12 && sim.w[i] <= 1.0 + 1e-12, tag + ': w out of [0,1]');
    assert(Number.isFinite(sim.d[i]) && sim.d[i] >= -1e-12 && sim.d[i] <= 1.0 + 1e-12, tag + ': d out of [0,1]');
    assert(Number.isFinite(sim.V_max[i]) && sim.V_max[i] >= 0.0 && sim.V_max[i] <= 0.0040 + 1e-9, tag + ': V_max bound');
    assert(Number.isFinite(sim.r_prol[i]) && sim.r_prol[i] >= 0.0 && sim.r_prol[i] <= 0.60 + 1e-9, tag + ': r_prol bound');
    assert(Number.isFinite(sim.r_death[i]) && sim.r_death[i] >= 0.0 && sim.r_death[i] <= 0.80 + 1e-9, tag + ': r_death bound');
    assert(Number.isFinite(sim.chi[i]) && Math.abs(sim.chi[i]) <= 0.15 + 1e-9, tag + ': chi bound');
  }
  const diag = sim.computeDiagnostics();
  assert(Number.isFinite(diag.R_cons) && diag.R_cons === 0.0, tag + ': R_cons=' + diag.R_cons);
  assert(Number.isFinite(diag.zMaxAbs) && diag.zMaxAbs <= diag.B_z + 1e-6, tag + ': zMaxAbs=' + diag.zMaxAbs + ' > B_z=' + diag.B_z);
  assert(diag.cMin >= 0.0 && diag.pMin >= 0.0, tag + ': negative PDE grid');
  return diag;
}

// 1. initSpheroid t=0 readout & observables
const sim0 = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
sim0.initSpheroid(220, 0.28, 0, 1.0, 0.0);
assert(sim0.t === 0, 'init t !== 0');
assert(sim0.stepCount === 0, 'init stepCount !== 0');
assert(sim0.nActive === 220, 'init nActive !== 220');
for (let i = 0; i < sim0.nActive; i++) {
  assert(sim0.V_max[i] > 0 && sim0.r_prol[i] > 0 && sim0.r_death[i] > 0, 't=0 readout rates not populated');
  assert(Number.isFinite(sim0.chi[i]), 't=0 chi not finite');
}
const obs0 = sim0.computeObservables();
assert(obs0.nActive === 220, 'obs0.nActive !== 220');
assert(obs0.nProl + obs0.nQuiesc + obs0.nNecr === obs0.nActive, 't=0 phenotype count sum mismatch');
assert(obs0.R_eff > 0 && obs0.M_tot > 0, 't=0 R_eff or M_tot <= 0');
verifyAllFiniteAndBounds(sim0, 't0');

// 2. Multi-step rollout across M_mech=1,5 and euler,exp_euler
const rolloutSummary = {};
for (const integrator of ['euler', 'exp_euler']) {
  for (const mMech of [1, 5]) {
    const s = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
    s.initSpheroid(220, 0.28, 0, 1.0, 0.0);
    let totalDiv = 0;
    let maxZ = 0.0;
    for (let k = 0; k < 24; k++) {
      const st = s.step(1.0, 0.0, { mMech, integrator });
      totalDiv += st.nDivisions;
      const d = verifyAllFiniteAndBounds(s, integrator + '_m' + mMech + '_k' + k);
      if (d.zMaxAbs > maxZ) maxZ = d.zMaxAbs;
      const ob = s.computeObservables();
      assert(ob.nProl + ob.nQuiesc + ob.nNecr === ob.nActive, 'phenotype sum mismatch during rollout');
    }
    assert(s.nActive > 220 && totalDiv > 0, 'Expected mitosis growth for ' + integrator + ' mMech=' + mMech);
    rolloutSummary[integrator + '_m' + mMech] = {
      nActive: s.nActive,
      totalDivisions: totalDiv,
      maxZAbs: maxZ,
    };
  }
}

// 3. exciseWedge (normal & wrap-around)
const simW = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
simW.initSpheroid(220, 0.28, 0, 1.0, 0.0);
for (let k = 0; k < 12; k++) simW.step(1.0, 0.0, { mMech: 1, integrator: 'euler' });

// 3a. Normal wedge (-pi/3, pi/3)
const nBefore1 = simW.nActive;
const [comX1, comY1] = computeCom(simW, nBefore1);
const keepMask1 = [];
const snapRates1 = [];
let expRem1 = 0;
for (let i = 0; i < nBefore1; i++) {
  const th = Math.atan2(simW.x[2 * i + 1] - comY1, simW.x[2 * i] - comX1);
  const inW = (th >= -Math.PI / 3 && th <= Math.PI / 3);
  keepMask1.push(!inW);
  if (inW) expRem1++;
  else snapRates1.push([simW.V_max[i], simW.r_prol[i], simW.r_death[i], simW.chi[i]]);
}
const rem1 = simW.exciseWedge(-Math.PI / 3, Math.PI / 3);
assert(rem1 > 0 && rem1 === expRem1, 'normal wedge removed mismatch: ' + rem1 + ' vs ' + expRem1);
assert(simW.nActive === nBefore1 - rem1, 'normal wedge nActive mismatch');
for (let i = 0; i < simW.nActive; i++) {
  const th = Math.atan2(simW.x[2 * i + 1] - comY1, simW.x[2 * i] - comX1);
  assert(!(th >= -Math.PI / 3 && th <= Math.PI / 3), 'cell remained inside normal wedge');
  assert(simW.V_max[i] === snapRates1[i][0] && simW.r_prol[i] === snapRates1[i][1] &&
         simW.r_death[i] === snapRates1[i][2] && simW.chi[i] === snapRates1[i][3],
         'normal wedge rate compaction mismatch');
}
for (let i = simW.nActive; i < nBefore1; i++) {
  assert(simW.x[2 * i] === 0 && simW.x[2 * i + 1] === 0 && simW.w[i] === 0 && simW.d[i] === 0 &&
         simW.V_max[i] === 0 && simW.r_prol[i] === 0 && simW.r_death[i] === 0 && simW.chi[i] === 0,
         'normal wedge vacated tail not zeroed');
}
verifyAllFiniteAndBounds(simW, 'after_normal_wedge');

// 3b. Wrap-around wedge (2.5, -2.5)
const nBefore2 = simW.nActive;
const [comX2, comY2] = computeCom(simW, nBefore2);
let expRem2 = 0;
for (let i = 0; i < nBefore2; i++) {
  const th = Math.atan2(simW.x[2 * i + 1] - comY2, simW.x[2 * i] - comX2);
  if (th >= 2.5 || th <= -2.5) expRem2++;
}
const rem2 = simW.exciseWedge(2.5, -2.5);
assert(rem2 > 0 && rem2 === expRem2, 'wrap wedge removed mismatch: ' + rem2 + ' vs ' + expRem2);
assert(simW.nActive === nBefore2 - rem2, 'wrap wedge nActive mismatch');
for (let i = 0; i < simW.nActive; i++) {
  const th = Math.atan2(simW.x[2 * i + 1] - comY2, simW.x[2 * i] - comX2);
  assert(!(th >= 2.5 || th <= -2.5), 'cell remained inside wrap wedge');
}
verifyAllFiniteAndBounds(simW, 'after_wrap_wedge');

// 4. exciseBrush (segment distance + rate buffer compaction + tuple single-point)
const simB = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
simB.initSpheroid(220, 0.28, 0, 1.0, 0.0);
for (let k = 0; k < 10; k++) simB.step(1.0, 0.0, { mMech: 1, integrator: 'exp_euler' });

const brushPts = [{ x: -0.28, y: -0.04 }, { x: 0.0, y: 0.0 }, { x: 0.28, y: 0.04 }];
const brushR = 0.07;
const nBeforeB = simB.nActive;
const snapRatesB = [];
let expRemB = 0;
for (let i = 0; i < nBeforeB; i++) {
  const dist = pointToPolylineDist(simB.x[2 * i], simB.x[2 * i + 1], brushPts);
  if (dist <= brushR) expRemB++;
  else snapRatesB.push([simB.V_max[i], simB.r_prol[i], simB.r_death[i], simB.chi[i]]);
}
const remB = simB.exciseBrush(brushPts, brushR);
assert(remB > 0 && remB === expRemB, 'exciseBrush removed mismatch: ' + remB + ' vs ' + expRemB);
assert(simB.nActive === nBeforeB - remB, 'exciseBrush nActive mismatch');
for (let i = 0; i < simB.nActive; i++) {
  const dist = pointToPolylineDist(simB.x[2 * i], simB.x[2 * i + 1], brushPts);
  assert(dist > brushR - 1e-12, 'cell remained within brush radius');
  assert(simB.V_max[i] === snapRatesB[i][0] && simB.r_prol[i] === snapRatesB[i][1] &&
         simB.r_death[i] === snapRatesB[i][2] && simB.chi[i] === snapRatesB[i][3],
         'exciseBrush rate compaction mismatch');
}
for (let i = simB.nActive; i < nBeforeB; i++) {
  assert(simB.V_max[i] === 0 && simB.r_prol[i] === 0 && simB.r_death[i] === 0 && simB.chi[i] === 0,
         'exciseBrush vacated rate tail not zeroed');
}
// Single tuple point form
const remTuple = simB.exciseBrush([[0.0, 0.15]], 0.06);
assert(remTuple >= 0, 'tuple exciseBrush failed');
const obsAfterBrush = simB.computeObservables();
assert(obsAfterBrush.nProl + obsAfterBrush.nQuiesc + obsAfterBrush.nNecr === obsAfterBrush.nActive,
       'observables phenotype sum broken after brush');
verifyAllFiniteAndBounds(simB, 'after_brush');

// 5. Full excision empty-tissue guard
const nBeforeEmpty = simB.nActive;
const remAll = simB.exciseBrush([{ x: 0.0, y: 0.0 }], 2.0);
assert(remAll === nBeforeEmpty && simB.nActive === 0, 'full excision failed to empty tissue');
const emptyObs = simB.computeObservables();
for (const k of ['nActive', 'nProl', 'nQuiesc', 'nNecr', 'M_alive', 'M_necr', 'M_tot',
                 'R_eff', 'R_inhib', 'R_necr', 'phi', 'eta', 'comX', 'comY']) {
  assert(emptyObs[k] === 0, 'emptyObs.' + k + ' !== 0 (got ' + emptyObs[k] + ')');
}
simB.step(1.0, 0.0);
const emptyDiagAfterStep = simB.computeDiagnostics();
assert(emptyDiagAfterStep.R_cons === 0.0, 'empty tissue step R_cons !== 0');

// 6. Hypoxia Shock & Double-Pulse Drug stateful prevCMax/prevPMax
const simH = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
simH.initSpheroid(220, 0.28, 0, 1.0, 0.0);
for (let k = 0; k < 10; k++) {
  simH.step(1.0, 0.0, { mMech: 1, integrator: 'exp_euler' });
  verifyAllFiniteAndBounds(simH, 'normoxia_' + k);
}
const cMaxBeforeShock = simH.computeDiagnostics().cMax;
for (let k = 0; k < 10; k++) {
  assert(simH.prevCMax !== undefined && simH.lastCExt !== undefined, 'missing prevCMax/lastCExt');
  simH.step(0.35, 0.0, { mMech: 1, integrator: 'exp_euler' });
  const d = verifyAllFiniteAndBounds(simH, 'hypoxia_shock_' + k);
  assert(d.R_cons === 0.0, 'Hypoxia shock triggered false R_cons');
}
const cMaxAfterShock = simH.computeDiagnostics().cMax;
assert(cMaxAfterShock < cMaxBeforeShock, 'Hypoxia shock did not reduce oxygen grid');

const simD = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
simD.initSpheroid(240, 0.25, 0, 1.0, 0.0);
for (let k = 0; k < 28; k++) {
  const cExt = (k >= 2 && k <= 7) ? 0.42 : ((k >= 13 && k <= 18) ? 0.40 : 1.00);
  const pExt = ((k >= 5 && k <= 8) || (k >= 15 && k <= 18)) ? 1.10 : 0.00;
  simD.step(cExt, pExt, { mMech: 1, integrator: 'exp_euler' });
  verifyAllFiniteAndBounds(simD, 'double_pulse_' + k);
}

// 7. Performance benchmark (~700 cells, 50 steps)
const simBench = new TANEngine.TANTissueSimulator(weightsJson, { maxCells: 2500 });
simBench.initSpheroid(700, 0.45, 0, 1.0, 0.0);
const benchStartCells = simBench.nActive;
const t0 = performance.now();
for (let k = 0; k < 50; k++) {
  simBench.step(1.0, 0.0, { mMech: 1, integrator: 'exp_euler' });
}
const elapsedMs = performance.now() - t0;
const diagBench = verifyAllFiniteAndBounds(simBench, 'bench_50');
assert(elapsedMs < 5000.0, 'Benchmark too slow: ' + elapsedMs + ' ms for 50 steps');

console.log(JSON.stringify({
  rolloutSummary,
  wedge: { normalRemoved: rem1, wrapRemoved: rem2 },
  brush: { removed: remB, emptyAfterFull: simB.nActive },
  hypoxia: { cMaxBeforeShock, cMaxAfterShock },
  doublePulseFinalN: simD.nActive,
  benchmark: {
    startCells: benchStartCells,
    endCells: simBench.nActive,
    steps: 50,
    totalMs: elapsedMs,
    msPerStep: elapsedMs / 50.0,
    rCons: diagBench.R_cons,
  },
}));
"""
        res = _run_node_script(js_code, timeout=120)
        bench = res["benchmark"]
        self.assertGreaterEqual(bench["startCells"], 600)
        self.assertLess(bench["totalMs"], 5000.0)
        self.assertEqual(bench["rCons"], 0.0)
        print(
            f"[OK] test_03_js_engine_behavioral_and_invariants: "
            f"rollouts={res['rolloutSummary']}, "
            f"wedge={res['wedge']}, brush={res['brush']}, "
            f"bench({bench['startCells']}->{bench['endCells']} cells, 50 steps)="
            f"{bench['totalMs']:.1f} ms ({bench['msPerStep']:.2f} ms/step)"
        )

    def test_04_html_and_offline_readiness(self) -> None:
        self.assertTrue(INDEX_HTML_PATH.is_file(), f"Missing index.html: {INDEX_HTML_PATH}")
        self.assertTrue(WEIGHTS_JSON_PATH.is_file(), f"Missing weights JSON: {WEIGHTS_JSON_PATH}")
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing tan_engine.js: {ENGINE_JS_PATH}")

        html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
        weights_json = json.loads(WEIGHTS_JSON_PATH.read_text(encoding="utf-8"))

        parser = _AssetAuditHTMLParser()
        parser.feed(html_text)
        parser.close()

        # 1. Inline weights JSON exact parity
        inline_scripts = [
            s for s in parser.scripts
            if s.get("id") == "m3-weights" and s.get("type", "").strip().lower() == "application/json"
        ]
        self.assertEqual(
            len(inline_scripts),
            1,
            'Expected exactly one <script id="m3-weights" type="application/json"> tag in index.html',
        )
        inline_weights = json.loads(inline_scripts[0]["text"])
        self.assertEqual(inline_weights.get("n_params"), EXPECTED_N_PARAMS)
        self.assertEqual(inline_weights, weights_json)

        # 2. Zero <script type="module">
        module_scripts = [
            s for s in parser.scripts
            if s.get("type", "").strip().lower() == "module"
        ]
        self.assertEqual(len(module_scripts), 0, "index.html must not use <script type=\"module\">")

        # 3. Zero external http://, https://, or protocol-relative // dependencies
        for tag, attr, url in parser.external_attrs:
            lower_url = url.lower()
            self.assertFalse(
                lower_url.startswith("http://")
                or lower_url.startswith("https://")
                or lower_url.startswith("//"),
                f"External URL forbidden in offline index.html (<{tag} {attr}={url!r}>)",
            )
        for style_css in parser.style_blocks:
            self.assertIsNone(
                re.search(r"(?:url\s*\(\s*['\"]?|@import\s+['\"]?)\s*(?:https?:)?//", style_css, re.I),
                "External CSS URL/@import forbidden in offline index.html",
            )

        # 4. Valid relative <script src="tan_engine.js"> pointing to existing file
        engine_srcs = [
            s.get("src", "").strip()
            for s in parser.scripts
            if s.get("src", "").strip() in ("tan_engine.js", "./tan_engine.js")
        ]
        self.assertGreaterEqual(
            len(engine_srcs),
            1,
            'index.html must include <script src="tan_engine.js"></script>',
        )
        self.assertTrue((DEMO_WEB_DIR / engine_srcs[0]).is_file())

        # 5. Verification badge & all 5 preset labels
        self.assertIn(
            REQUIRED_BADGE,
            html_text,
            f"Missing required badge text: {REQUIRED_BADGE!r}",
        )
        for preset in REQUIRED_PRESETS:
            self.assertIn(preset, html_text, f"Missing preset label in index.html: {preset!r}")

        print(
            f"[OK] test_04_html_and_offline_readiness: "
            f"inline_weights=578 params exact match, zero module/CDN deps, "
            f"badge + {len(REQUIRED_PRESETS)} presets verified."
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
