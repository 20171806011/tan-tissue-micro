"""Black-box acceptance, parity, physics, and E2E test suite for web_lab/.

Covers all Hard Acceptance Gates specified in SPEC.md Section 7:
1. Bundle & Checksum Integrity (`m3_578`, `film_802`, `metabolic_699`, `cardiac_709`
   plus `ref_fixtures.json` live PyTorch cross-check across all 4 models).
2. Cross-Language Parity (Node.js `m3ForwardStep`, `filmForwardStep`,
   `metabolicForwardStep`, and `cardiacForwardStep` in both `euler` and
   `exp_euler`, nested & flat Float64Array buffers, < 1e-6 vs PyTorch) plus
   static/AST branchless verification of `filmForwardStep`.
3. Mode 1-3 Rollout & Conservation in Node.js (`Spheroid2DSimulator`,
   `ImmuneTMESimulator`, `Spheroid3DSimulator`).
3b. Mode 4 & Mode 5 Physics & Invariants in Node.js:
   - Mode 4 (`MetabolicTissueSimulator`): R_cons === 0.0, positivity & pH >= 6.0,
     |z| <= B_z, viableTumorFraction & survivalRatio in [0,1], spontaneous
     core Warburg acidosis, weak-base ion-trapping ordering, and HCO3- buffer
     alkalization reversal.
   - Mode 5 (`CardiacBOCFSimulator`): R_cons === 0.0, v/w/s in [0,1], u in [0,2],
     CSR Laplacian invariants (< 1e-12), D_fibrosis_factor CSR scaling,
     anisotropic CV ratio > 1.5 (dx=0.015 and dx=0.052), hERG blockade APD90
     prolongation (> +60 ms) & EAD, click-to-pace stimulateAt(0.5, 0.5), and
     S1-S2 spiral reentry (initCardiac('s1s2_spiral') & quiescent triggerS2()).
4. Playwright Headless Chromium `file://` E2E & Standalone Parity across ALL 5
   modes (`#tab-mode-1` -> `#tab-mode-2` -> `#tab-mode-3` -> `#tab-mode-4` ->
   `#tab-mode-5`) with zero console/page/external-network errors, non-blank
   canvases, non-empty HUDs, and valid CSV / Scenario JSON exports.
5. Repo Isolation & Hygiene:
   - Zero hardcoded absolute Windows user paths inside `web_lab/`.
   - `git status` isolation check verifying zero new/modified files outside `web_lab/`.

Runnable via:
    python web_lab/test_web_lab.py
    python -m pytest web_lab/test_web_lab.py -v
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch


WEB_LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_LAB_DIR.parent

CHECKPOINT_PATH = REPO_ROOT / "results" / "checkpoints" / "step1_M3_best.pt"
WEIGHTS_BUNDLE_PATH = WEB_LAB_DIR / "weights_bundle.json"
REF_FIXTURES_PATH = WEB_LAB_DIR / "ref_fixtures.json"
ENGINE_JS_PATH = WEB_LAB_DIR / "tan_lab_engine.js"
INDEX_HTML_PATH = WEB_LAB_DIR / "index.html"

M3_EXPECTED_TENSORS = 25
M3_EXPECTED_PARAMS = 578
M3_EXPECTED_BYTES = 2312
M3_EXPECTED_BZ = 1.375733733177185

FILM_EXPECTED_TENSORS = 27
FILM_EXPECTED_PARAMS = 802
FILM_EXPECTED_SHARED_PARAMS = 578
FILM_EXPECTED_LUT_PARAMS = 224
FILM_EXPECTED_BYTES = 3208
FILM_EXPECTED_BZ = 0.9757323861122131
FILM_EXPECTED_KILL_MASK = [0.0, 1.0, 0.15, 0.0]

METABOLIC_EXPECTED_TENSORS = 25
METABOLIC_EXPECTED_PARAMS = 699
METABOLIC_EXPECTED_BYTES = 2796
METABOLIC_EXPECTED_BZ = 4.461624622344971

CARDIAC_EXPECTED_TENSORS = 25
CARDIAC_EXPECTED_PARAMS = 709
CARDIAC_EXPECTED_BYTES = 2836
CARDIAC_EXPECTED_BZ = 1.7532122135162354

PARITY_TOL = 1e-6

# Dynamic user-path detection pattern (avoid literal user paths in source)
ABS_USER_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|/mnt/[a-z]/Users/)",
    re.IGNORECASE,
)


def _ensure_repo_imports() -> None:
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _compute_sorted_fp32_sha256(state_dict: Dict[str, Any]) -> Tuple[str, int, int]:
    """Compute SHA-256 over sorted parameter keys as contiguous <f4 C-order bytes."""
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


def _run_node_script(js_body: str, timeout: int = 120) -> Dict[str, Any]:
    """Execute a Node.js verification script via stdin and parse the final JSON line."""
    preamble = (
        "const path = require('path');\n"
        "const fs = require('fs');\n"
        f"const WEB_LAB_DIR = {json.dumps(str(WEB_LAB_DIR))};\n"
        "const ENGINE_PATH = path.join(WEB_LAB_DIR, 'tan_lab_engine.js');\n"
        "const TANLabEngine = require(ENGINE_PATH);\n"
    )
    proc = subprocess.run(
        ["node", "-"],
        input=preamble + "\n" + js_body,
        text=True,
        capture_output=True,
        cwd=str(WEB_LAB_DIR),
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
    """HTML parser for auditing inline bundles, script tags, and external URLs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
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
        for attr_name in ("src", "href", "poster", "data", "action"):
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

    def handle_entityref(self, name: str) -> None:
        chunk = f"&{name};"
        if self._in_script:
            self._script_chunks.append(chunk)
        elif self._in_style:
            self._style_chunks.append(chunk)

    def handle_charref(self, name: str) -> None:
        chunk = f"&#{name};"
        if self._in_script:
            self._script_chunks.append(chunk)
        elif self._in_style:
            self._style_chunks.append(chunk)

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


def _git_status_snapshot() -> Optional[Set[Tuple[str, str]]]:
    """Return set of (status_code, path) from `git status --porcelain`, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    entries: Set[Tuple[str, str]] = set()
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            status = line[:2]
            rel_path = line[3:].strip().replace("\\", "/")
            entries.add((status, rel_path))
    return entries


_BASELINE_GIT_OUTSIDE_WEB_LAB: Optional[Set[Tuple[str, str]]] = None


def _get_baseline_git_outside() -> Optional[Set[Tuple[str, str]]]:
    global _BASELINE_GIT_OUTSIDE_WEB_LAB
    if _BASELINE_GIT_OUTSIDE_WEB_LAB is None:
        snap = _git_status_snapshot()
        if snap is not None:
            _BASELINE_GIT_OUTSIDE_WEB_LAB = {
                (st, p) for (st, p) in snap if not p.startswith("web_lab/") and p != "web_lab"
            }
    return _BASELINE_GIT_OUTSIDE_WEB_LAB


# Capture baseline git status outside web_lab/ before test methods execute
_get_baseline_git_outside()


class TestWebLab(unittest.TestCase):
    """Comprehensive verification suite for TAN-Tissue Interactive Web Lab v2."""

    def test_01_bundle_and_checksum_integrity(self) -> None:
        """Gate 1: Verify weights_bundle.json & ref_fixtures.json against live PyTorch."""
        self.assertTrue(CHECKPOINT_PATH.is_file(), f"Missing checkpoint: {CHECKPOINT_PATH}")
        self.assertTrue(WEIGHTS_BUNDLE_PATH.is_file(), f"Missing bundle: {WEIGHTS_BUNDLE_PATH}")
        self.assertTrue(REF_FIXTURES_PATH.is_file(), f"Missing fixtures: {REF_FIXTURES_PATH}")

        bundle = json.loads(WEIGHTS_BUNDLE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(bundle.get("schema_version"), "tan_lab_weights_v2")
        self.assertIn("m3_578", bundle)
        self.assertIn("film_802", bundle)
        self.assertIn("metabolic_699", bundle)
        self.assertIn("cardiac_709", bundle)

        _ensure_repo_imports()
        from tan_tissue.config import SimConfig
        from tan_tissue.models import M3TANCell
        from immune_tme_demo.film_tan_model import FiLMTANCell
        from research_phase1b_metabolism.metabolic_pk_model import (
            MetabolicPKTANCell,
            MetabolicSimConfig,
            count_parameters as count_metabolic_parameters,
            latent_bound_Bz as metabolic_latent_bound_Bz,
        )
        from research_phase3_cardiac_bocf.cardiac_tan_model import (
            CardiacTANCell,
            compute_latent_bound_Bz as cardiac_compute_latent_bound_Bz,
            count_parameters as count_cardiac_parameters,
        )

        # --- 1A. m3_578 verification ---
        m3 = bundle["m3_578"]
        self.assertEqual(m3.get("model_name"), "M3")
        self.assertEqual(m3.get("n_params"), M3_EXPECTED_PARAMS)
        self.assertEqual(m3.get("fp32_bytes"), M3_EXPECTED_BYTES)

        m3_cfg = m3.get("config", {})
        self.assertEqual(m3_cfg.get("W"), 5)
        self.assertEqual(m3_cfg.get("d_u"), 4)
        self.assertEqual(m3_cfg.get("d_z"), 4)
        self.assertEqual(m3_cfg.get("n_heads"), 2)
        self.assertEqual(m3_cfg.get("d_v"), 2)
        self.assertAlmostEqual(float(m3_cfg.get("V_max_cap", 0.0)), 0.004, places=9)
        self.assertAlmostEqual(float(m3_cfg.get("r_prol_cap", 0.0)), 0.6, places=9)
        self.assertAlmostEqual(float(m3_cfg.get("r_death_cap", 0.0)), 0.8, places=9)
        self.assertAlmostEqual(float(m3_cfg.get("chi_cap", 0.0)), 0.15, places=9)
        self.assertAlmostEqual(float(m3_cfg.get("B_z", 0.0)), M3_EXPECTED_BZ, places=6)

        m3_sd = m3.get("state_dict")
        self.assertIsInstance(m3_sd, dict)
        self.assertEqual(len(m3_sd), M3_EXPECTED_TENSORS)
        m3_sha, m3_n, m3_bytes = _compute_sorted_fp32_sha256(m3_sd)
        self.assertEqual(m3_n, M3_EXPECTED_PARAMS)
        self.assertEqual(m3_bytes, M3_EXPECTED_BYTES)
        self.assertEqual(m3.get("sha256_fp32_weights"), m3_sha)

        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        ckpt_sd = ckpt["state_dict"]
        self.assertEqual(len(ckpt_sd), M3_EXPECTED_TENSORS)
        self.assertEqual(sorted(m3_sd.keys()), sorted(ckpt_sd.keys()))
        ckpt_sha, ckpt_n, ckpt_bytes = _compute_sorted_fp32_sha256(ckpt_sd)
        self.assertEqual(ckpt_n, M3_EXPECTED_PARAMS)
        self.assertEqual(ckpt_bytes, M3_EXPECTED_BYTES)
        self.assertEqual(m3_sha, ckpt_sha)

        for key in sorted(ckpt_sd.keys()):
            t_ckpt = np.ascontiguousarray(ckpt_sd[key].detach().cpu().numpy(), dtype="<f4")
            t_json = np.ascontiguousarray(np.asarray(m3_sd[key], dtype=np.float32), dtype="<f4")
            self.assertEqual(t_json.shape, t_ckpt.shape, f"m3_578 shape mismatch on {key}")
            np.testing.assert_array_equal(t_json, t_ckpt, err_msg=f"m3_578 bit mismatch on {key}")

        # --- 1B. film_802 verification ---
        film = bundle["film_802"]
        self.assertEqual(film.get("model_name"), "FiLMTANCell")
        self.assertEqual(film.get("init_preset"), "tme_biophysical")
        self.assertEqual(film.get("seed"), 42)
        self.assertEqual(film.get("num_cell_types"), 4)
        self.assertEqual(film.get("film_dim"), 28)
        self.assertEqual(film.get("n_params"), FILM_EXPECTED_PARAMS)
        self.assertEqual(film.get("shared_backbone_params"), FILM_EXPECTED_SHARED_PARAMS)
        self.assertEqual(film.get("film_params"), FILM_EXPECTED_LUT_PARAMS)
        self.assertEqual(film.get("fp32_bytes"), FILM_EXPECTED_BYTES)

        film_cfg = film.get("config", {})
        self.assertEqual(film_cfg.get("W"), 5)
        self.assertEqual(film_cfg.get("d_u"), 4)
        self.assertEqual(film_cfg.get("d_z"), 4)
        self.assertAlmostEqual(float(film_cfg.get("V_max_cap", 0.0)), 0.004, places=9)
        self.assertAlmostEqual(float(film_cfg.get("r_prol_cap", 0.0)), 0.6, places=9)
        self.assertAlmostEqual(float(film_cfg.get("r_death_cap", 0.0)), 0.8, places=9)
        self.assertAlmostEqual(float(film_cfg.get("chi_cap", 0.0)), 0.15, places=9)
        self.assertAlmostEqual(float(film_cfg.get("r_kill_cap", 0.0)), 1.2, places=9)
        self.assertAlmostEqual(float(film_cfg.get("B_z", 0.0)), FILM_EXPECTED_BZ, places=6)
        self.assertEqual(
            [float(x) for x in film_cfg.get("kill_type_mask", [])],
            FILM_EXPECTED_KILL_MASK,
        )

        film_sd = film.get("state_dict")
        self.assertIsInstance(film_sd, dict)
        self.assertEqual(len(film_sd), FILM_EXPECTED_TENSORS)
        film_sha, film_n, film_bytes = _compute_sorted_fp32_sha256(film_sd)
        self.assertEqual(film_n, FILM_EXPECTED_PARAMS)
        self.assertEqual(film_bytes, FILM_EXPECTED_BYTES)
        self.assertEqual(film.get("sha256_fp32_weights"), film_sha)

        pt_film = FiLMTANCell(
            cfg=SimConfig(),
            num_cell_types=4,
            latent_integrator="exp_euler",
            init_preset="tme_biophysical",
            r_kill_cap=1.20,
            seed=42,
        )
        pt_film_trainable = {name: p for name, p in pt_film.named_parameters() if p.requires_grad}
        self.assertEqual(len(pt_film_trainable), FILM_EXPECTED_TENSORS)
        self.assertEqual(sorted(film_sd.keys()), sorted(pt_film_trainable.keys()))
        pt_film_sha, pt_film_n, pt_film_bytes = _compute_sorted_fp32_sha256(pt_film_trainable)
        self.assertEqual(pt_film_n, FILM_EXPECTED_PARAMS)
        self.assertEqual(pt_film_bytes, FILM_EXPECTED_BYTES)
        self.assertEqual(film_sha, pt_film_sha)
        np.testing.assert_allclose(
            pt_film.kill_type_mask.detach().cpu().numpy(),
            np.asarray(FILM_EXPECTED_KILL_MASK, dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )

        for key in sorted(pt_film_trainable.keys()):
            t_pt = np.ascontiguousarray(pt_film_trainable[key].detach().cpu().numpy(), dtype="<f4")
            t_json = np.ascontiguousarray(np.asarray(film_sd[key], dtype=np.float32), dtype="<f4")
            self.assertEqual(t_json.shape, t_pt.shape, f"film_802 shape mismatch on {key}")
            np.testing.assert_array_equal(t_json, t_pt, err_msg=f"film_802 bit mismatch on {key}")

        # --- 1C. metabolic_699 verification ---
        met = bundle["metabolic_699"]
        self.assertEqual(met.get("model_name"), "MetabolicPKTANCell")
        self.assertEqual(met.get("init_preset"), "warburg_pk_biophysical")
        self.assertEqual(met.get("n_params"), METABOLIC_EXPECTED_PARAMS)
        self.assertEqual(met.get("fp32_bytes"), METABOLIC_EXPECTED_BYTES)

        met_cfg = met.get("config", {})
        self.assertEqual(met_cfg.get("W"), 5)
        self.assertEqual(met_cfg.get("d_u"), 6)
        self.assertEqual(met_cfg.get("d_z"), 4)
        self.assertEqual(met_cfg.get("d_out"), 7)
        self.assertEqual(met_cfg.get("n_heads"), 2)
        self.assertEqual(met_cfg.get("d_v"), 2)
        self.assertEqual(met_cfg.get("h_state"), 16)
        self.assertEqual(met_cfg.get("h_ro"), 12)
        self.assertAlmostEqual(float(met_cfg.get("V_O2_cap", 0.0)), 0.0040, places=9)
        self.assertAlmostEqual(float(met_cfg.get("V_Glc_cap", 0.0)), 0.0040, places=9)
        self.assertAlmostEqual(float(met_cfg.get("r_prol_cap", 0.0)), 0.60, places=9)
        self.assertAlmostEqual(float(met_cfg.get("r_death_cap", 0.0)), 0.80, places=9)
        self.assertAlmostEqual(float(met_cfg.get("chi_cap", 0.0)), 0.15, places=9)
        self.assertAlmostEqual(float(met_cfg.get("k_in_cap", 0.0)), 0.80, places=9)
        self.assertAlmostEqual(float(met_cfg.get("k_eff_cap", 0.0)), 0.60, places=9)
        self.assertAlmostEqual(float(met_cfg.get("B_z", 0.0)), METABOLIC_EXPECTED_BZ, places=12)

        met_sd = met.get("state_dict")
        self.assertIsInstance(met_sd, dict)
        self.assertEqual(len(met_sd), METABOLIC_EXPECTED_TENSORS)
        met_sha, met_n, met_bytes = _compute_sorted_fp32_sha256(met_sd)
        self.assertEqual(met_n, METABOLIC_EXPECTED_PARAMS)
        self.assertEqual(met_bytes, METABOLIC_EXPECTED_BYTES)
        self.assertEqual(met.get("sha256_fp32_weights"), met_sha)

        pt_met = MetabolicPKTANCell(
            cfg=MetabolicSimConfig(),
            latent_integrator="exp_euler",
            init_preset="warburg_pk_biophysical",
        )
        pt_met_sd = pt_met.state_dict()
        self.assertEqual(len(pt_met_sd), METABOLIC_EXPECTED_TENSORS)
        self.assertEqual(count_metabolic_parameters(pt_met), METABOLIC_EXPECTED_PARAMS)
        self.assertEqual(sorted(met_sd.keys()), sorted(pt_met_sd.keys()))
        self.assertAlmostEqual(
            float(metabolic_latent_bound_Bz(pt_met)), METABOLIC_EXPECTED_BZ, places=12
        )
        pt_met_sha, pt_met_n, pt_met_bytes = _compute_sorted_fp32_sha256(pt_met_sd)
        self.assertEqual(pt_met_n, METABOLIC_EXPECTED_PARAMS)
        self.assertEqual(pt_met_bytes, METABOLIC_EXPECTED_BYTES)
        self.assertEqual(met_sha, pt_met_sha)
        for key in sorted(pt_met_sd.keys()):
            t_pt = np.ascontiguousarray(pt_met_sd[key].detach().cpu().numpy(), dtype="<f4")
            t_json = np.ascontiguousarray(np.asarray(met_sd[key], dtype=np.float32), dtype="<f4")
            self.assertEqual(t_json.shape, t_pt.shape, f"metabolic_699 shape mismatch on {key}")
            np.testing.assert_array_equal(t_json, t_pt, err_msg=f"metabolic_699 bit mismatch on {key}")

        # --- 1D. cardiac_709 verification ---
        card = bundle["cardiac_709"]
        self.assertEqual(card.get("model_name"), "CardiacTANCell")
        self.assertEqual(card.get("init_preset"), "cardiac_biophysical")
        self.assertEqual(card.get("n_params"), CARDIAC_EXPECTED_PARAMS)
        self.assertEqual(card.get("fp32_bytes"), CARDIAC_EXPECTED_BYTES)

        card_cfg = card.get("config", {})
        self.assertEqual(card_cfg.get("W"), 5)
        self.assertEqual(card_cfg.get("d_u"), 6)
        self.assertEqual(card_cfg.get("d_z"), 5)
        self.assertEqual(card_cfg.get("d_out"), 4)
        self.assertEqual(card_cfg.get("n_heads"), 2)
        self.assertEqual(card_cfg.get("d_v"), 2)
        self.assertEqual(card_cfg.get("h_state"), 16)
        self.assertEqual(card_cfg.get("h_ro"), 12)
        self.assertAlmostEqual(float(card_cfg.get("V_o2_cap", 0.0)), 0.0040, places=9)
        self.assertAlmostEqual(float(card_cfg.get("G_KR_MIN", 0.0)), 0.15, places=9)
        self.assertAlmostEqual(float(card_cfg.get("G_KR_MAX", 0.0)), 1.20, places=9)
        self.assertAlmostEqual(float(card_cfg.get("G_CAL_MIN", 0.0)), 0.50, places=9)
        self.assertAlmostEqual(float(card_cfg.get("G_CAL_MAX", 0.0)), 1.80, places=9)
        self.assertAlmostEqual(float(card_cfg.get("D_FIB_MIN", 0.0)), 0.10, places=9)
        self.assertAlmostEqual(float(card_cfg.get("D_FIB_MAX", 0.0)), 1.00, places=9)
        self.assertAlmostEqual(float(card_cfg.get("B_z", 0.0)), CARDIAC_EXPECTED_BZ, places=12)

        card_sd = card.get("state_dict")
        self.assertIsInstance(card_sd, dict)
        self.assertEqual(len(card_sd), CARDIAC_EXPECTED_TENSORS)
        card_sha, card_n, card_bytes = _compute_sorted_fp32_sha256(card_sd)
        self.assertEqual(card_n, CARDIAC_EXPECTED_PARAMS)
        self.assertEqual(card_bytes, CARDIAC_EXPECTED_BYTES)
        self.assertEqual(card.get("sha256_fp32_weights"), card_sha)

        pt_card = CardiacTANCell(
            latent_integrator="exp_euler",
            init_preset="cardiac_biophysical",
        )
        pt_card_sd = pt_card.state_dict()
        self.assertEqual(len(pt_card_sd), CARDIAC_EXPECTED_TENSORS)
        self.assertEqual(count_cardiac_parameters(pt_card), CARDIAC_EXPECTED_PARAMS)
        self.assertEqual(sorted(card_sd.keys()), sorted(pt_card_sd.keys()))
        self.assertAlmostEqual(
            float(cardiac_compute_latent_bound_Bz(pt_card)), CARDIAC_EXPECTED_BZ, places=12
        )
        pt_card_sha, pt_card_n, pt_card_bytes = _compute_sorted_fp32_sha256(pt_card_sd)
        self.assertEqual(pt_card_n, CARDIAC_EXPECTED_PARAMS)
        self.assertEqual(pt_card_bytes, CARDIAC_EXPECTED_BYTES)
        self.assertEqual(card_sha, pt_card_sha)
        for key in sorted(pt_card_sd.keys()):
            t_pt = np.ascontiguousarray(pt_card_sd[key].detach().cpu().numpy(), dtype="<f4")
            t_json = np.ascontiguousarray(np.asarray(card_sd[key], dtype=np.float32), dtype="<f4")
            self.assertEqual(t_json.shape, t_pt.shape, f"cardiac_709 shape mismatch on {key}")
            np.testing.assert_array_equal(t_json, t_pt, err_msg=f"cardiac_709 bit mismatch on {key}")

        # --- 1E. ref_fixtures.json verification vs live PyTorch ---
        fixtures = json.loads(REF_FIXTURES_PATH.read_text(encoding="utf-8"))
        self.assertIn("m3", fixtures)
        self.assertIn("film", fixtures)
        self.assertIn("metabolic", fixtures)
        self.assertIn("cardiac", fixtures)

        # M3 fixture live cross-check
        m3_fix = fixtures["m3"]
        self.assertEqual(m3_fix.get("weights_sha256"), m3_sha)
        m3_inp = m3_fix["inputs"]
        u_m3 = torch.tensor(np.asarray(m3_inp["u"], dtype=np.float32))
        z_m3 = torch.tensor(np.asarray(m3_inp["z"], dtype=np.float32))
        H_m3 = torch.tensor(np.asarray(m3_inp["H"], dtype=np.float32))
        dt_m3 = float(m3_fix.get("dt", m3_inp.get("dt", 0.25)))
        self.assertGreaterEqual(u_m3.shape[0], 8)
        self.assertEqual(H_m3.shape[1], 5)

        for mode in ("euler", "exp_euler"):
            pt_m3 = M3TANCell(cfg=SimConfig(), latent_integrator=mode)
            pt_m3.load_state_dict(ckpt_sd)
            pt_m3.eval()
            with torch.no_grad():
                zn, hn, out = pt_m3.forward_step(u_m3, z_m3, H_m3, dt_m3)
            pt_map = {
                "z_next": zn.numpy(),
                "H_next": hn.numpy(),
                "V_max": out["V_max"].numpy(),
                "r_prol": out["r_prol"].numpy(),
                "r_death": out["r_death"].numpy(),
                "chi": out["chi"].numpy(),
            }
            ref_out = m3_fix["outputs"][mode]
            for k, pt_arr in pt_map.items():
                fix_arr = np.asarray(ref_out[k], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(fix_arr)), f"Non-finite m3 fixture {mode}.{k}")
                err = float(np.max(np.abs(fix_arr - pt_arr.astype(np.float64))))
                self.assertLess(err, PARITY_TOL, f"m3 fixture mismatch {mode}.{k}: {err}")

        # FiLM fixture live cross-check
        film_fix = fixtures["film"]
        self.assertEqual(film_fix.get("weights_sha256"), film_sha)
        film_inp = film_fix["inputs"]
        u_f = torch.tensor(np.asarray(film_inp["u"], dtype=np.float32))
        z_f = torch.tensor(np.asarray(film_inp["z"], dtype=np.float32))
        H_f = torch.tensor(np.asarray(film_inp["H"], dtype=np.float32))
        ct_f = torch.tensor(np.asarray(film_inp["cell_type"], dtype=np.int64))
        dt_f = float(film_fix.get("dt", film_inp.get("dt", 0.25)))
        self.assertGreaterEqual(u_f.shape[0], 8)
        self.assertEqual(set(ct_f.tolist()), {0, 1, 2, 3}, "FiLM fixture must cover all 4 cell types")

        for mode in ("euler", "exp_euler"):
            pt_f = FiLMTANCell(
                cfg=SimConfig(),
                num_cell_types=4,
                latent_integrator=mode,
                init_preset="tme_biophysical",
                r_kill_cap=1.20,
                seed=42,
            )
            pt_f.eval()
            with torch.no_grad():
                zn, hn, out = pt_f.forward_step(u_f, z_f, H_f, ct_f, dt_f)
            pt_map = {
                "z_next": zn.numpy(),
                "H_next": hn.numpy(),
                "V_max": out["V_max"].numpy(),
                "r_prol": out["r_prol"].numpy(),
                "r_death": out["r_death"].numpy(),
                "chi": out["chi"].numpy(),
                "r_kill": out["r_kill"].numpy(),
            }
            ref_out = film_fix["outputs"][mode]
            for k, pt_arr in pt_map.items():
                fix_arr = np.asarray(ref_out[k], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(fix_arr)), f"Non-finite film fixture {mode}.{k}")
                err = float(np.max(np.abs(fix_arr - pt_arr.astype(np.float64))))
                self.assertLess(err, PARITY_TOL, f"film fixture mismatch {mode}.{k}: {err}")

        # Metabolic fixture live cross-check
        met_fix = fixtures["metabolic"]
        self.assertEqual(met_fix.get("weights_sha256"), met_sha)
        met_inp = met_fix["inputs"]
        u_met = torch.tensor(np.asarray(met_inp["u"], dtype=np.float32))
        z_met = torch.tensor(np.asarray(met_inp["z"], dtype=np.float32))
        H_met = torch.tensor(np.asarray(met_inp["H"], dtype=np.float32))
        dt_met = float(met_fix.get("dt", met_inp.get("dt", 0.25)))
        self.assertGreaterEqual(u_met.shape[0], 8)
        self.assertEqual(u_met.shape[1], 6)
        self.assertEqual(z_met.shape[1], 4)
        self.assertEqual(H_met.shape[1], 5)
        self.assertEqual(H_met.shape[2], 6)

        for mode in ("euler", "exp_euler"):
            pt_met_m = MetabolicPKTANCell(
                cfg=MetabolicSimConfig(),
                latent_integrator=mode,
                init_preset="warburg_pk_biophysical",
            )
            pt_met_m.eval()
            with torch.no_grad():
                zn, hn, out = pt_met_m.forward_step(u_met, z_met, H_met, dt=dt_met)
            pt_map = {
                "z_next": zn.numpy(),
                "H_next": hn.numpy(),
                "V_O2": out["V_O2"].numpy(),
                "V_Glc": out["V_Glc"].numpy(),
                "r_prol": out["r_prol"].numpy(),
                "r_death": out["r_death"].numpy(),
                "chi": out["chi"].numpy(),
                "k_in": out["k_in"].numpy(),
                "k_eff": out["k_eff"].numpy(),
            }
            ref_out = met_fix["outputs"][mode]
            for k, pt_arr in pt_map.items():
                fix_arr = np.asarray(ref_out[k], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(fix_arr)), f"Non-finite metabolic fixture {mode}.{k}")
                err = float(np.max(np.abs(fix_arr - pt_arr.astype(np.float64))))
                self.assertLess(err, PARITY_TOL, f"metabolic fixture mismatch {mode}.{k}: {err}")

        # Cardiac fixture live cross-check
        card_fix = fixtures["cardiac"]
        self.assertEqual(card_fix.get("weights_sha256"), card_sha)
        card_inp = card_fix["inputs"]
        u_card = torch.tensor(np.asarray(card_inp["u"], dtype=np.float32))
        z_card = torch.tensor(np.asarray(card_inp["z"], dtype=np.float32))
        H_card = torch.tensor(np.asarray(card_inp["H"], dtype=np.float32))
        dt_card = float(card_fix.get("dt", card_inp.get("dt", 0.25)))
        self.assertGreaterEqual(u_card.shape[0], 8)
        self.assertEqual(u_card.shape[1], 6)
        self.assertEqual(z_card.shape[1], 5)
        self.assertEqual(H_card.shape[1], 5)
        self.assertEqual(H_card.shape[2], 6)

        for mode in ("euler", "exp_euler"):
            pt_card_m = CardiacTANCell(
                latent_integrator=mode,
                init_preset="cardiac_biophysical",
            )
            pt_card_m.eval()
            with torch.no_grad():
                zn, hn, out = pt_card_m.forward_step(u_card, z_card, H_card, dt=dt_card)
            pt_map = {
                "z_next": zn.numpy(),
                "H_next": hn.numpy(),
                "V_o2": out["V_o2"].numpy(),
                "g_Kr_factor": out["g_Kr_factor"].numpy(),
                "g_CaL_factor": out["g_CaL_factor"].numpy(),
                "D_fibrosis_factor": out["D_fibrosis_factor"].numpy(),
            }
            ref_out = card_fix["outputs"][mode]
            for k, pt_arr in pt_map.items():
                fix_arr = np.asarray(ref_out[k], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(fix_arr)), f"Non-finite cardiac fixture {mode}.{k}")
                err = float(np.max(np.abs(fix_arr - pt_arr.astype(np.float64))))
                self.assertLess(err, PARITY_TOL, f"cardiac fixture mismatch {mode}.{k}: {err}")

        print(
            f"[OK] Gate 1 Bundle & Checksum Integrity: "
            f"m3_578 ({m3_n}p/{m3_bytes}B, sha={m3_sha[:12]}...), "
            f"film_802 ({film_n}p/{film_bytes}B, sha={film_sha[:12]}...), "
            f"metabolic_699 ({met_n}p/{met_bytes}B, sha={met_sha[:12]}...), "
            f"cardiac_709 ({card_n}p/{card_bytes}B, sha={card_sha[:12]}...), "
            f"all 4 fixtures verified vs live PyTorch."
        )

    def test_02_cross_language_parity_and_branchless_ast(self) -> None:
        """Gate 2: Node.js vs PyTorch parity < 1e-6 for M3 & FiLM + branchless AST check."""
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing engine JS: {ENGINE_JS_PATH}")
        self.assertTrue(WEIGHTS_BUNDLE_PATH.is_file(), f"Missing bundle: {WEIGHTS_BUNDLE_PATH}")
        self.assertTrue(REF_FIXTURES_PATH.is_file(), f"Missing fixtures: {REF_FIXTURES_PATH}")

        js_code = r"""
const bundle = JSON.parse(fs.readFileSync(path.join(WEB_LAB_DIR, 'weights_bundle.json'), 'utf8'));
const fixtures = JSON.parse(fs.readFileSync(path.join(WEB_LAB_DIR, 'ref_fixtures.json'), 'utf8'));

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

// 1. M3 parity (euler & exp_euler, nested & flat)
const prepM3 = TANLabEngine.prepareM3Weights(bundle);
const prepM3Sub = TANLabEngine.prepareM3Weights(bundle.m3_578);
if (!prepM3._prepared || !prepM3Sub._prepared) throw new Error('prepareM3Weights failed');

const m3Fix = fixtures.m3;
const m3U = m3Fix.inputs.u;
const m3Z = m3Fix.inputs.z;
const m3H = m3Fix.inputs.H;
const m3Dt = Number(m3Fix.dt !== undefined ? m3Fix.dt : 0.25);
const m3N = m3U.length;
const m3W = m3H[0].length;
const m3UFlat = flatten2D(m3U);
const m3ZFlat = flatten2D(m3Z);
const m3HFlat = flatten3D(m3H);
const m3OutBuf = {
  z_next: new Float64Array(m3N * 4),
  H_next: new Float64Array(m3N * m3W * 4),
  V_max: new Float64Array(m3N),
  r_prol: new Float64Array(m3N),
  r_death: new Float64Array(m3N),
  chi: new Float64Array(m3N),
};

const m3Keys = ['z_next', 'H_next', 'V_max', 'r_prol', 'r_death', 'chi'];
const m3Report = {};
for (const mode of ['euler', 'exp_euler']) {
  const ref = m3Fix.outputs[mode];
  const resN = TANLabEngine.m3ForwardStep(m3U, m3Z, m3H, m3Dt, prepM3, mode, null);
  const resF = TANLabEngine.m3ForwardStep(m3UFlat, m3ZFlat, m3HFlat, m3Dt, prepM3Sub, mode, m3OutBuf);
  const nestedErr = {};
  const flatErr = {};
  const nfErr = {};
  let modeMax = 0.0;
  for (const k of m3Keys) {
    const en = maxAbsErr(resN[k], ref[k]);
    const ef = maxAbsErr(resF[k], ref[k]);
    const enf = maxDiffTyped(resN[k], resF[k]);
    nestedErr[k] = en;
    flatErr[k] = ef;
    nfErr[k] = enf;
    if (en > modeMax) modeMax = en;
    if (ef > modeMax) modeMax = ef;
  }
  m3Report[mode] = { nested: nestedErr, flat: flatErr, nested_vs_flat: nfErr, max_err: modeMax };
}

// 2. FiLM parity (euler & exp_euler, nested & flat Int32Array/Uint8Array)
const prepFilm = TANLabEngine.prepareFiLMWeights(bundle);
const prepFilmSub = TANLabEngine.prepareFiLMWeights(bundle.film_802);
if (!prepFilm._prepared || !prepFilmSub._prepared) throw new Error('prepareFiLMWeights failed');

const filmFix = fixtures.film;
const fU = filmFix.inputs.u;
const fZ = filmFix.inputs.z;
const fH = filmFix.inputs.H;
const fCT = filmFix.inputs.cell_type;
const fDt = Number(filmFix.dt !== undefined ? filmFix.dt : 0.25);
const fN = fU.length;
const fW = fH[0].length;
const fUFlat = flatten2D(fU);
const fZFlat = flatten2D(fZ);
const fHFlat = flatten3D(fH);
const fCTInt = Int32Array.from(fCT);
const fCTUint = Uint8Array.from(fCT);
const fOutBuf = {
  z_next: new Float64Array(fN * 4),
  H_next: new Float64Array(fN * fW * 4),
  V_max: new Float64Array(fN),
  r_prol: new Float64Array(fN),
  r_death: new Float64Array(fN),
  chi: new Float64Array(fN),
  r_kill: new Float64Array(fN),
};

const filmKeys = ['z_next', 'H_next', 'V_max', 'r_prol', 'r_death', 'chi', 'r_kill'];
const filmReport = {};
for (const mode of ['euler', 'exp_euler']) {
  const ref = filmFix.outputs[mode];
  const resN = TANLabEngine.filmForwardStep(fU, fZ, fH, fCT, fDt, prepFilm, mode, null);
  const resF = TANLabEngine.filmForwardStep(fUFlat, fZFlat, fHFlat, fCTInt, fDt, prepFilmSub, mode, fOutBuf);
  const resU8 = TANLabEngine.filmForwardStep(fUFlat, fZFlat, fHFlat, fCTUint, fDt, prepFilm, mode, null);
  const nestedErr = {};
  const flatErr = {};
  const u8Err = {};
  const nfErr = {};
  let modeMax = 0.0;
  for (const k of filmKeys) {
    const en = maxAbsErr(resN[k], ref[k]);
    const ef = maxAbsErr(resF[k], ref[k]);
    const eu = maxAbsErr(resU8[k], ref[k]);
    const enf = maxDiffTyped(resN[k], resF[k]);
    nestedErr[k] = en;
    flatErr[k] = ef;
    u8Err[k] = eu;
    nfErr[k] = enf;
    if (en > modeMax) modeMax = en;
    if (ef > modeMax) modeMax = ef;
    if (eu > modeMax) modeMax = eu;
  }
  filmReport[mode] = {
    nested: nestedErr,
    flat: flatErr,
    uint8_ct: u8Err,
    nested_vs_flat: nfErr,
    max_err: modeMax,
  };
}

// 2b. Metabolic parity (euler & exp_euler, nested & flat)
const prepMet = TANLabEngine.prepareMetabolicWeights(bundle);
const prepMetSub = TANLabEngine.prepareMetabolicWeights(bundle.metabolic_699);
if (!prepMet._prepared || !prepMetSub._prepared) throw new Error('prepareMetabolicWeights failed');

const metFix = fixtures.metabolic;
const metU = metFix.inputs.u;
const metZ = metFix.inputs.z;
const metH = metFix.inputs.H;
const metDt = Number(metFix.dt !== undefined ? metFix.dt : 0.25);
const metN = metU.length;
const metW = metH[0].length;
const metUFlat = flatten2D(metU);
const metZFlat = flatten2D(metZ);
const metHFlat = flatten3D(metH);
const metOutBuf = {
  nCells: metN,
  z_next: new Float64Array(metN * 4),
  H_next: new Float64Array(metN * metW * 6),
  V_O2: new Float64Array(metN),
  V_Glc: new Float64Array(metN),
  r_prol: new Float64Array(metN),
  r_death: new Float64Array(metN),
  chi: new Float64Array(metN),
  k_in: new Float64Array(metN),
  k_eff: new Float64Array(metN),
};

const metKeys = ['z_next', 'H_next', 'V_O2', 'V_Glc', 'r_prol', 'r_death', 'chi', 'k_in', 'k_eff'];
const metReport = {};
for (const mode of ['euler', 'exp_euler']) {
  const ref = metFix.outputs[mode];
  const resN = TANLabEngine.metabolicForwardStep(metU, metZ, metH, metDt, prepMet, mode, null);
  const resF = TANLabEngine.metabolicForwardStep(metUFlat, metZFlat, metHFlat, metDt, prepMetSub, mode, metOutBuf);
  const nestedErr = {};
  const flatErr = {};
  const nfErr = {};
  let modeMax = 0.0;
  for (const k of metKeys) {
    const en = maxAbsErr(resN[k], ref[k]);
    const ef = maxAbsErr(resF[k], ref[k]);
    const enf = maxDiffTyped(resN[k], resF[k]);
    nestedErr[k] = en;
    flatErr[k] = ef;
    nfErr[k] = enf;
    if (en > modeMax) modeMax = en;
    if (ef > modeMax) modeMax = ef;
  }
  metReport[mode] = { nested: nestedErr, flat: flatErr, nested_vs_flat: nfErr, max_err: modeMax };
}

// 2c. Cardiac parity (euler & exp_euler, nested & flat)
const prepCard = TANLabEngine.prepareCardiacWeights(bundle);
const prepCardSub = TANLabEngine.prepareCardiacWeights(bundle.cardiac_709);
if (!prepCard._prepared || !prepCardSub._prepared) throw new Error('prepareCardiacWeights failed');

const cardFix = fixtures.cardiac;
const cardU = cardFix.inputs.u;
const cardZ = cardFix.inputs.z;
const cardH = cardFix.inputs.H;
const cardDt = Number(cardFix.dt !== undefined ? cardFix.dt : 0.25);
const cardN = cardU.length;
const cardW = cardH[0].length;
const cardUFlat = flatten2D(cardU);
const cardZFlat = flatten2D(cardZ);
const cardHFlat = flatten3D(cardH);
const cardOutBuf = {
  nCells: cardN,
  z_next: new Float64Array(cardN * 5),
  H_next: new Float64Array(cardN * cardW * 6),
  V_o2: new Float64Array(cardN),
  g_Kr_factor: new Float64Array(cardN),
  g_CaL_factor: new Float64Array(cardN),
  D_fibrosis_factor: new Float64Array(cardN),
};

const cardKeys = ['z_next', 'H_next', 'V_o2', 'g_Kr_factor', 'g_CaL_factor', 'D_fibrosis_factor'];
const cardReport = {};
for (const mode of ['euler', 'exp_euler']) {
  const ref = cardFix.outputs[mode];
  const resN = TANLabEngine.cardiacForwardStep(cardU, cardZ, cardH, cardDt, prepCard, mode, null);
  const resF = TANLabEngine.cardiacForwardStep(cardUFlat, cardZFlat, cardHFlat, cardDt, prepCardSub, mode, cardOutBuf);
  const nestedErr = {};
  const flatErr = {};
  const nfErr = {};
  let modeMax = 0.0;
  for (const k of cardKeys) {
    const en = maxAbsErr(resN[k], ref[k]);
    const ef = maxAbsErr(resF[k], ref[k]);
    const enf = maxDiffTyped(resN[k], resF[k]);
    nestedErr[k] = en;
    flatErr[k] = ef;
    nfErr[k] = enf;
    if (en > modeMax) modeMax = en;
    if (ef > modeMax) modeMax = ef;
  }
  cardReport[mode] = { nested: nestedErr, flat: flatErr, nested_vs_flat: nfErr, max_err: modeMax };
}

// 3. Static / AST-style branchless inspection of filmForwardStep
const engineSrc = fs.readFileSync(ENGINE_PATH, 'utf8');

function extractFunctionBody(src, fnName) {
  const sigRe = new RegExp('function\\s+' + fnName + '\\s*\\(');
  const m = sigRe.exec(src);
  if (!m) throw new Error('Could not find function ' + fnName);
  let i = m.index;
  // Find opening brace of function body (skipping parameter list parens)
  let parenDepth = 0;
  let seenParen = false;
  while (i < src.length) {
    const ch = src[i];
    if (ch === '(') { parenDepth++; seenParen = true; }
    else if (ch === ')') { parenDepth--; }
    else if (ch === '{' && seenParen && parenDepth === 0) { break; }
    i++;
  }
  if (i >= src.length || src[i] !== '{') {
    throw new Error('Could not find opening brace for ' + fnName);
  }
  const bodyStart = i;
  let depth = 0;
  let state = 'code'; // 'code', 'sq', 'dq', 'tpl', 'line_comment', 'block_comment'
  while (i < src.length) {
    const ch = src[i];
    const next = i + 1 < src.length ? src[i + 1] : '';
    if (state === 'code') {
      if (ch === '/' && next === '/') { state = 'line_comment'; i += 2; continue; }
      if (ch === '/' && next === '*') { state = 'block_comment'; i += 2; continue; }
      if (ch === "'") { state = 'sq'; i++; continue; }
      if (ch === '"') { state = 'dq'; i++; continue; }
      if (ch === '`') { state = 'tpl'; i++; continue; }
      if (ch === '{') depth++;
      else if (ch === '}') {
        depth--;
        if (depth === 0) {
          return src.slice(bodyStart, i + 1);
        }
      }
    } else if (state === 'line_comment') {
      if (ch === '\n') state = 'code';
    } else if (state === 'block_comment') {
      if (ch === '*' && next === '/') { state = 'code'; i += 2; continue; }
    } else if (state === 'sq') {
      if (ch === '\\') { i += 2; continue; }
      if (ch === "'") state = 'code';
    } else if (state === 'dq') {
      if (ch === '\\') { i += 2; continue; }
      if (ch === '"') state = 'code';
    } else if (state === 'tpl') {
      if (ch === '\\') { i += 2; continue; }
      if (ch === '`') state = 'code';
    }
    i++;
  }
  throw new Error('Unclosed braces in ' + fnName);
}

function stripCommentsAndStrings(code) {
  let out = '';
  let i = 0;
  let state = 'code';
  while (i < code.length) {
    const ch = code[i];
    const next = i + 1 < code.length ? code[i + 1] : '';
    if (state === 'code') {
      if (ch === '/' && next === '/') { state = 'line_comment'; out += '  '; i += 2; continue; }
      if (ch === '/' && next === '*') { state = 'block_comment'; out += '  '; i += 2; continue; }
      if (ch === "'") { state = 'sq'; out += "''"; i++; continue; }
      if (ch === '"') { state = 'dq'; out += '""'; i++; continue; }
      if (ch === '`') { state = 'tpl'; out += '``'; i++; continue; }
      out += ch;
    } else if (state === 'line_comment') {
      if (ch === '\n') { state = 'code'; out += '\n'; } else out += ' ';
    } else if (state === 'block_comment') {
      if (ch === '*' && next === '/') { state = 'code'; out += '  '; i += 2; continue; }
      out += (ch === '\n' ? '\n' : ' ');
    } else if (state === 'sq') {
      if (ch === '\\') { i += 2; continue; }
      if (ch === "'") state = 'code';
    } else if (state === 'dq') {
      if (ch === '\\') { i += 2; continue; }
      if (ch === '"') state = 'code';
    } else if (state === 'tpl') {
      if (ch === '\\') { i += 2; continue; }
      if (ch === '`') state = 'code';
    }
    i++;
  }
  return out;
}

const filmBody = extractFunctionBody(engineSrc, 'filmForwardStep');
const filmCodeOnly = stripCommentsAndStrings(filmBody);

// Extract all `if (...)` conditions and ternary `?` contexts
const ifConditions = [];
const ifRe = /\bif\s*\(/g;
let im;
while ((im = ifRe.exec(filmCodeOnly)) !== null) {
  let pos = im.index + im[0].length;
  let pDepth = 1;
  const start = pos;
  while (pos < filmCodeOnly.length && pDepth > 0) {
    if (filmCodeOnly[pos] === '(') pDepth++;
    else if (filmCodeOnly[pos] === ')') pDepth--;
    pos++;
  }
  ifConditions.push(filmCodeOnly.slice(start, pos - 1));
}

const ternarySnippets = [];
for (let idx = 0; idx < filmCodeOnly.length; idx++) {
  if (filmCodeOnly[idx] === '?' && filmCodeOnly[idx + 1] !== '.' && filmCodeOnly[idx + 1] !== '?') {
    const winStart = Math.max(0, idx - 80);
    const winEnd = Math.min(filmCodeOnly.length, idx + 80);
    ternarySnippets.push(filmCodeOnly.slice(winStart, winEnd));
  }
}

const hasSwitch = /\bswitch\s*\(/.test(filmCodeOnly);
const forbiddenBranchPatterns = [
  /\btau\b/,
  /\bcellType\s*\[/,
  /\bcellType\s*(?:===|!==|==|!=|<=|>=|<|>)/,
  /(?:===|!==|==|!=|<=|>=|<|>)\s*cellType\b/,
  /\b(?:0|1|2|3)\s*(?:===|!==|==|!=)\s*(?:tau|cellType|ct|typeIdx)\b/,
  /\b(?:tau|cellType|ct|typeIdx)\s*(?:===|!==|==|!=)\s*(?:0|1|2|3)\b/,
  /\b(?:killTypeMask|kill_type_mask|filmGamma|film_gamma|filmBeta|film_beta)\b/,
];

const branchViolations = [];
for (const cond of ifConditions) {
  for (const pat of forbiddenBranchPatterns) {
    if (pat.test(cond)) {
      branchViolations.push({ kind: 'IfStatement', condition: cond.trim(), pattern: pat.toString() });
    }
  }
}
for (const snip of ternarySnippets) {
  for (const pat of forbiddenBranchPatterns) {
    if (pat.test(snip)) {
      branchViolations.push({ kind: 'ConditionalExpression', snippet: snip.trim(), pattern: pat.toString() });
    }
  }
}

console.log(JSON.stringify({
  m3Report,
  filmReport,
  metReport,
  cardReport,
  astAudit: {
    filmBodyLength: filmBody.length,
    ifCount: ifConditions.length,
    ternaryCount: ternarySnippets.length,
    hasSwitch,
    branchViolations,
  },
}));
"""
        res = _run_node_script(js_code)

        for model_key in ("m3Report", "filmReport", "metReport", "cardReport"):
            rep = res[model_key]
            for mode in ("euler", "exp_euler"):
                self.assertIn(mode, rep)
                mrep = rep[mode]
                self.assertLess(
                    float(mrep["max_err"]),
                    PARITY_TOL,
                    f"{model_key}.{mode} parity error {mrep['max_err']} >= {PARITY_TOL}",
                )
                for k, nf in mrep["nested_vs_flat"].items():
                    self.assertLess(float(nf), 1e-12, f"{model_key}.{mode}.{k} nested vs flat={nf}")

        ast_audit = res["astAudit"]
        self.assertGreater(ast_audit["filmBodyLength"], 200)
        self.assertFalse(ast_audit["hasSwitch"], "switch statement forbidden inside filmForwardStep")
        self.assertEqual(
            ast_audit["branchViolations"],
            [],
            f"Branching on cellType/tau detected in filmForwardStep: {ast_audit['branchViolations']}",
        )

        print(
            f"[OK] Gate 2 Cross-Language Parity & Branchless AST: "
            f"M3(euler={res['m3Report']['euler']['max_err']:.3e}, "
            f"exp_euler={res['m3Report']['exp_euler']['max_err']:.3e}), "
            f"FiLM(euler={res['filmReport']['euler']['max_err']:.3e}, "
            f"exp_euler={res['filmReport']['exp_euler']['max_err']:.3e}), "
            f"Metabolic(euler={res['metReport']['euler']['max_err']:.3e}, "
            f"exp_euler={res['metReport']['exp_euler']['max_err']:.3e}), "
            f"Cardiac(euler={res['cardReport']['euler']['max_err']:.3e}, "
            f"exp_euler={res['cardReport']['exp_euler']['max_err']:.3e}), "
            f"AST violations=0."
        )

    def test_03_three_mode_rollout_and_conservation(self) -> None:
        """Gate 3: Verify Mode 1 (2D+scalpel+schedule), Mode 2 (iTME intervention), Mode 3 (3D spheroid)."""
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing engine JS: {ENGINE_JS_PATH}")
        self.assertTrue(WEIGHTS_BUNDLE_PATH.is_file(), f"Missing bundle: {WEIGHTS_BUNDLE_PATH}")

        js_code = r"""
const bundle = JSON.parse(fs.readFileSync(path.join(WEB_LAB_DIR, 'weights_bundle.json'), 'utf8'));

function assert(cond, msg) {
  if (!cond) throw new Error('Assertion failed: ' + msg);
}
function checkFiniteDict(obj, tag) {
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === 'number') {
      assert(Number.isFinite(v), tag + ': non-finite field ' + k + '=' + v);
    }
  }
}

// =========================================================================
// MODE 1: Spheroid2DSimulator (growth + wedge + brush + double-pulse)
// =========================================================================
const sim1 = new TANLabEngine.Spheroid2DSimulator(bundle, {
  maxCells: 2500, G: 64, L: 1.0, mMech: 5, integrator: 'exp_euler'
});
sim1.initSpheroid(220, 0.28, 0, 1.0, 0.0);
const obs1_0 = sim1.computeObservables();
assert(obs1_0.nActive === 220, 'Mode1 init nActive !== 220');
assert(obs1_0.nProl + obs1_0.nQuiesc + obs1_0.nNecr === obs1_0.nActive, 'Mode1 t=0 phenotype mismatch');

for (let k = 0; k < 22; k++) {
  sim1.step(1.0, 0.0, { mMech: 5, integrator: 'exp_euler' });
  const d = sim1.computeDiagnostics();
  const ob = sim1.computeObservables();
  checkFiniteDict(d, 'Mode1_grow_' + k);
  checkFiniteDict(ob, 'Mode1_grow_obs_' + k);
  assert(d.R_cons === 0.0, 'Mode1 grow R_cons !== 0: ' + d.R_cons);
  assert(d.cMin >= 0.0 && d.cMax <= d.cMaxBound + 1e-12, 'Mode1 c out of bounds');
  assert(d.pMin >= 0.0 && d.pMax <= d.pMaxBound + 1e-12, 'Mode1 p out of bounds');
  assert(d.zMaxAbs <= d.B_z + 1e-6, 'Mode1 z > B_z');
  assert(ob.nProl + ob.nQuiesc + ob.nNecr === ob.nActive, 'Mode1 phenotype sum mismatch');
}
const nAfterGrow1 = sim1.nActive;
assert(nAfterGrow1 > 220, 'Mode1 did not grow');

const remWedge1 = sim1.exciseWedge(-Math.PI / 3, Math.PI / 3);
assert(remWedge1 > 0 && sim1.nActive === nAfterGrow1 - remWedge1, 'Mode1 exciseWedge failed');
const remBrush1 = sim1.exciseBrush([{ x: -0.22, y: 0.0 }, { x: 0.22, y: 0.0 }], 0.06);
assert(remBrush1 >= 0, 'Mode1 exciseBrush failed');
const dAfterCut1 = sim1.computeDiagnostics();
assert(dAfterCut1.R_cons === 0.0, 'Mode1 post-cut R_cons !== 0');

// Double-pulse schedule (24 steps)
for (let k = 0; k < 24; k++) {
  const cExt = (k >= 2 && k <= 7) ? 0.42 : ((k >= 13 && k <= 18) ? 0.40 : 1.00);
  const pExt = ((k >= 5 && k <= 8) || (k >= 15 && k <= 18)) ? 1.10 : 0.00;
  sim1.step(cExt, pExt, { mMech: 5, integrator: 'exp_euler' });
  const d = sim1.computeDiagnostics();
  const ob = sim1.computeObservables();
  checkFiniteDict(d, 'Mode1_pulse_' + k);
  checkFiniteDict(ob, 'Mode1_pulse_obs_' + k);
  assert(d.R_cons === 0.0, 'Mode1 pulse R_cons !== 0 at step ' + k + ': ' + d.R_cons);
  assert(d.cMin >= 0.0 && d.cMax <= d.cMaxBound + 1e-12, 'Mode1 pulse c bounds at step ' + k);
  assert(d.pMin >= 0.0 && d.pMax <= d.pMaxBound + 1e-12, 'Mode1 pulse p bounds at step ' + k);
  assert(d.zMaxAbs <= d.B_z + 1e-6, 'Mode1 pulse z > B_z at step ' + k);
  assert(ob.nProl + ob.nQuiesc + ob.nNecr === ob.nActive, 'Mode1 pulse phenotype sum mismatch');
}

// =========================================================================
// MODE 2: ImmuneTMESimulator (hot_inflamed vs cold_excluded vs intervention)
// =========================================================================
function runTME(preset, intvAtStep, totalSteps) {
  const sim = new TANLabEngine.ImmuneTMESimulator(bundle, {
    maxCells: 2048, G: 64, L: 1.0, mMech: 4, integrator: 'exp_euler'
  });
  sim.initTME(preset, { seed: 0, cExt: 1.0 });
  const initObs = sim.computeObservables();
  checkFiniteDict(initObs, 'Mode2_' + preset + '_init');
  let intvRes = null;
  for (let k = 0; k < totalSteps; k++) {
    if (intvAtStep !== null && k === intvAtStep) {
      intvRes = sim.triggerIntervention();
      assert(intvRes && intvRes.interventionActive === true, 'triggerIntervention did not activate');
    }
    sim.step(1.0);
    const d = sim.computeDiagnostics();
    const ob = sim.computeObservables();
    checkFiniteDict(d, 'Mode2_' + preset + '_' + k);
    checkFiniteDict(ob, 'Mode2_' + preset + '_obs_' + k);
    assert(d.R_cons === 0.0, 'Mode2 R_cons !== 0 (' + preset + ' step ' + k + '): ' + d.R_cons);
    assert(d.qMin >= 0.0, 'Mode2 negative chemokine qMin=' + d.qMin);
    assert(d.cMin >= 0.0 && d.cMax <= d.cMaxBound + 1e-12, 'Mode2 c out of bounds');
    assert(d.zMaxAbs <= d.B_z + 1e-6, 'Mode2 z > B_z');
  }
  return { obs: sim.computeObservables(), diag: sim.computeDiagnostics(), intvRes };
}

const TME_STEPS = 40;
const hotRes = runTME('hot_inflamed', null, TME_STEPS);
const coldRes = runTME('cold_excluded', null, TME_STEPS);
const intvRes = runTME('cold_excluded', 10, TME_STEPS);

assert(
  hotRes.obs.coreTcellInfiltration > coldRes.obs.coreTcellInfiltration,
  'Expected hot_inflamed coreTcellInfiltration (' + hotRes.obs.coreTcellInfiltration +
  ') > cold_excluded (' + coldRes.obs.coreTcellInfiltration + ')'
);
assert(
  hotRes.obs.tumorSurvival < coldRes.obs.tumorSurvival,
  'Expected hot_inflamed tumorSurvival (' + hotRes.obs.tumorSurvival +
  ') < cold_excluded (' + coldRes.obs.tumorSurvival + ')'
);
assert(
  intvRes.obs.coreTcellInfiltration > coldRes.obs.coreTcellInfiltration,
  'Expected intervention coreTcellInfiltration (' + intvRes.obs.coreTcellInfiltration +
  ') > cold_excluded (' + coldRes.obs.coreTcellInfiltration + ')'
);
assert(
  intvRes.obs.tumorSurvival < coldRes.obs.tumorSurvival,
  'Expected intervention tumorSurvival (' + intvRes.obs.tumorSurvival +
  ') < cold_excluded (' + coldRes.obs.tumorSurvival + ')'
);

// =========================================================================
// MODE 3: Spheroid3DSimulator (40 steps at G=24, L=0.60, nCells=900, r=0.20, cExt=0.80, M_mech=5)
// =========================================================================
const sim3 = new TANLabEngine.Spheroid3DSimulator(bundle, {
  maxCells: 2500, G: 24, L: 0.60, mMech: 5, integrator: 'exp_euler'
});
sim3.initSpheroid(900, 0.20, 0, 0.80, 0.0);
const obs3_0 = sim3.computeObservables();
assert(obs3_0.nActive === 900, 'Mode3 init nActive !== 900');
assert(obs3_0.nProl + obs3_0.nQuiesc + obs3_0.nNecr === obs3_0.nActive, 'Mode3 t=0 phenotype mismatch');

for (let k = 0; k < 40; k++) {
  sim3.step(0.80, 0.0, { mMech: 5, integrator: 'exp_euler' });
  const d = sim3.computeDiagnostics();
  const ob = sim3.computeObservables();
  checkFiniteDict(d, 'Mode3_' + k);
  checkFiniteDict(ob, 'Mode3_obs_' + k);
  assert(d.R_cons === 0.0, 'Mode3 R_cons !== 0 at step ' + k + ': ' + d.R_cons);
  assert(d.cMin >= 0.0 && d.cMax <= d.cMaxBound + 1e-12, 'Mode3 c out of bounds at step ' + k);
  assert(d.pMin >= 0.0 && d.pMax <= d.pMaxBound + 1e-12, 'Mode3 p out of bounds at step ' + k);
  assert(d.zMaxAbs <= d.B_z + 1e-6, 'Mode3 z > B_z at step ' + k);
  assert(ob.nProl + ob.nQuiesc + ob.nNecr === ob.nActive, 'Mode3 phenotype sum mismatch at step ' + k);
}

const obs3Final = sim3.computeObservables();
const diag3Final = sim3.computeDiagnostics();
assert(obs3Final.nActive > 900, 'Mode3 did not grow: nActive=' + obs3Final.nActive);
assert(obs3Final.nNecr > 0, 'Mode3 expected nNecr > 0, got ' + obs3Final.nNecr);
assert(obs3Final.three_layer_ordered === true, 'Mode3 expected three_layer_ordered === true');
assert(
  obs3Final.r_mean_prol > obs3Final.r_mean_quiesc &&
  obs3Final.r_mean_quiesc > obs3Final.r_mean_necr,
  'Mode3 layer radii not strictly ordered: ' +
  [obs3Final.r_mean_prol, obs3Final.r_mean_quiesc, obs3Final.r_mean_necr].join(' > ')
);

console.log(JSON.stringify({
  mode1: { nAfterGrow: nAfterGrow1, remWedge: remWedge1, remBrush: remBrush1, finalN: sim1.nActive },
  mode2: {
    hot: { infil: hotRes.obs.coreTcellInfiltration, surv: hotRes.obs.tumorSurvival },
    cold: { infil: coldRes.obs.coreTcellInfiltration, surv: coldRes.obs.tumorSurvival },
    intv: { infil: intvRes.obs.coreTcellInfiltration, surv: intvRes.obs.tumorSurvival },
  },
  mode3: {
    nActive: obs3Final.nActive,
    nProl: obs3Final.nProl,
    nQuiesc: obs3Final.nQuiesc,
    nNecr: obs3Final.nNecr,
    rProl: obs3Final.r_mean_prol,
    rQuiesc: obs3Final.r_mean_quiesc,
    rNecr: obs3Final.r_mean_necr,
    threeLayerOrdered: obs3Final.three_layer_ordered,
    rCons: diag3Final.R_cons,
  },
}));
"""
        res = _run_node_script(js_code, timeout=180)
        self.assertTrue(res["mode3"]["threeLayerOrdered"])
        self.assertEqual(res["mode3"]["rCons"], 0.0)
        print(
            f"[OK] Gate 3 3-Mode Rollout & Conservation:\n"
            f"     Mode 1: grow={res['mode1']['nAfterGrow']}, remWedge={res['mode1']['remWedge']}, finalN={res['mode1']['finalN']}\n"
            f"     Mode 2: hot(infil={res['mode2']['hot']['infil']:.3f}, surv={res['mode2']['hot']['surv']:.3f}), "
            f"cold(infil={res['mode2']['cold']['infil']:.3f}, surv={res['mode2']['cold']['surv']:.3f}), "
            f"intv(infil={res['mode2']['intv']['infil']:.3f}, surv={res['mode2']['intv']['surv']:.3f})\n"
            f"     Mode 3: N={res['mode3']['nActive']} "
            f"(P={res['mode3']['nProl']}, Q={res['mode3']['nQuiesc']}, Nec={res['mode3']['nNecr']}), "
            f"radii=({res['mode3']['rProl']:.3f} > {res['mode3']['rQuiesc']:.3f} > {res['mode3']['rNecr']:.3f})"
        )

    def test_03b_mode4_and_mode5_physics(self) -> None:
        """Gate 3b: Verify Mode 4 (Warburg acidosis & PK) and Mode 5 (Cardiac 4V BOCF & Spiral) physics."""
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing engine JS: {ENGINE_JS_PATH}")
        self.assertTrue(WEIGHTS_BUNDLE_PATH.is_file(), f"Missing bundle: {WEIGHTS_BUNDLE_PATH}")

        js_code = r"""
const bundle = JSON.parse(fs.readFileSync(path.join(WEB_LAB_DIR, 'weights_bundle.json'), 'utf8'));

function assert(cond, msg) {
  if (!cond) throw new Error('Assertion failed: ' + msg);
}
function checkFiniteDict(obj, tag) {
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === 'number') {
      assert(Number.isFinite(v), tag + ': non-finite field ' + k + '=' + v);
    }
  }
}

// =========================================================================
// MODE 4: MetabolicTissueSimulator (Warburg Acidosis, Ion-Trapping, Buffer)
// =========================================================================
function verifyMode4Step(sim, tag) {
  const d = sim.computeDiagnostics();
  const ob = sim.computeObservables();
  checkFiniteDict(d, tag + '_diag');
  checkFiniteDict(ob, tag + '_obs');
  assert(d.R_cons === 0.0, tag + ': R_cons !== 0: ' + d.R_cons);
  assert(d.cMin >= 0.0 && d.cMax <= d.cMaxBound + 1e-12, tag + ': c bounds');
  assert(d.gMin >= 0.0 && d.gMax <= d.gMaxBound + 1e-12, tag + ': g bounds');
  assert(d.pMin >= 0.0 && d.pMax <= d.pMaxBound + 1e-12, tag + ': p bounds');
  assert(d.pIntMin >= 0.0, tag + ': pIntMin < 0: ' + d.pIntMin);
  assert(d.pH_min >= 6.0 - 1e-12 && ob.pH_min >= 6.0 - 1e-12, tag + ': pH_min < 6.0');
  assert(d.zMaxAbs <= d.B_z + 1e-6, tag + ': zMaxAbs > B_z');
  assert(ob.viableTumorFraction >= 0.0 && ob.viableTumorFraction <= 1.0, tag + ': viableTumorFraction out of [0,1]');
  assert(ob.viableCellFraction >= 0.0 && ob.viableCellFraction <= 1.0, tag + ': viableCellFraction out of [0,1]');
  assert(Number.isFinite(ob.survivalRatio) && ob.survivalRatio >= 0.0, tag + ': survivalRatio < 0 or non-finite');
  return { d, ob };
}

// 4A. Spontaneous Warburg acidosis at pExt = 0
const sim4Acid = new TANLabEngine.MetabolicTissueSimulator(bundle, { G: 64, L: 1.0, integrator: 'exp_euler' });
sim4Acid.initSpheroid(500, 0.45, 0, { cExt: 1.0, gExt: 1.0, pExt: 0.0, drugType: 'weak_base', gammaBuf: 1.0 });
for (let k = 0; k < 28; k++) {
  sim4Acid.step(1.0, 0.0, { gExt: 1.0 });
  verifyMode4Step(sim4Acid, 'Mode4_acid_' + k);
}
const obs4Acid = sim4Acid.computeObservables();
assert(
  obs4Acid.pH_core_mean < obs4Acid.pH_rim_mean,
  'Mode4 expected pH_core_mean (' + obs4Acid.pH_core_mean + ') < pH_rim_mean (' + obs4Acid.pH_rim_mean + ')'
);
assert(
  obs4Acid.pH_core_mean < 6.8,
  'Mode4 expected spontaneous core acidosis pH_core_mean < 6.8, got ' + obs4Acid.pH_core_mean
);

// 4B. Weak-base ion-trapping from identical pre-equilibrated acidic state
function runFromPreEquilibrated(drugType, gammaBuf, preSteps, drugSteps) {
  const sim = new TANLabEngine.MetabolicTissueSimulator(bundle, { G: 64, L: 1.0, integrator: 'exp_euler' });
  sim.initSpheroid(500, 0.45, 0, { cExt: 1.0, gExt: 1.0, pExt: 0.0, drugType: 'weak_base', gammaBuf: 1.0 });
  for (let k = 0; k < preSteps; k++) {
    sim.step(1.0, 0.0, { gExt: 1.0 });
    verifyMode4Step(sim, 'Mode4_pre_' + drugType + '_g' + gammaBuf + '_' + k);
  }
  sim.setDrugType(drugType);
  sim.setBufferAlkalization(gammaBuf);
  for (let k = 0; k < drugSteps; k++) {
    sim.step(1.0, 1.0, { gExt: 1.0 });
    verifyMode4Step(sim, 'Mode4_pk_' + drugType + '_g' + gammaBuf + '_' + k);
  }
  return { obs: sim.computeObservables(), diag: sim.computeDiagnostics() };
}

const pkWeakBase = runFromPreEquilibrated('weak_base', 1.0, 20, 16);
const pkNeutral = runFromPreEquilibrated('neutral', 1.0, 20, 16);
const pkWeakAcid = runFromPreEquilibrated('weak_acid', 1.0, 20, 16);
const pkBuffered = runFromPreEquilibrated('weak_base', 10.0, 20, 16);

assert(
  pkWeakBase.obs.p_int_core_mean < pkNeutral.obs.p_int_core_mean &&
  pkNeutral.obs.p_int_core_mean < pkWeakAcid.obs.p_int_core_mean,
  'Mode4 ion-trapping order violated: weak_base=' + pkWeakBase.obs.p_int_core_mean +
  ', neutral=' + pkNeutral.obs.p_int_core_mean +
  ', weak_acid=' + pkWeakAcid.obs.p_int_core_mean
);

// 4C. Buffer alkalization reversal (gammaBuf = 10.0 raises core pH & core p_int for weak_base)
assert(
  pkBuffered.obs.pH_core_mean > pkWeakBase.obs.pH_core_mean,
  'Mode4 buffer failed to raise pH_core_mean: buf=' + pkBuffered.obs.pH_core_mean +
  ' vs unbuf=' + pkWeakBase.obs.pH_core_mean
);
assert(
  pkBuffered.obs.p_int_core_mean > pkWeakBase.obs.p_int_core_mean,
  'Mode4 buffer failed to raise weak-base p_int_core_mean: buf=' + pkBuffered.obs.p_int_core_mean +
  ' vs unbuf=' + pkWeakBase.obs.p_int_core_mean
);
assert(pkBuffered.diag.R_cons === 0.0, 'Mode4 buffered R_cons !== 0');

// =========================================================================
// MODE 5: CardiacBOCFSimulator (4V BOCF, CSR Invariants, Fibrosis, CV, EAD, Spiral)
// =========================================================================
function verifyMode5State(sim, tag) {
  const d = sim.computeDiagnostics();
  const ob = sim.computeObservables();
  checkFiniteDict(d, tag + '_diag');
  checkFiniteDict(ob, tag + '_obs');
  assert(d.R_cons === 0.0, tag + ': R_cons !== 0: ' + d.R_cons);
  assert(d.uMin >= 0.0 && d.uMax <= 2.0 + 1e-9, tag + ': u out of [0,2]');
  assert(d.vMin >= 0.0 && d.vMax <= 1.0 + 1e-9, tag + ': v out of [0,1]');
  assert(d.wMin >= 0.0 && d.wMax <= 1.0 + 1e-9, tag + ': w out of [0,1]');
  assert(d.sMin >= 0.0 && d.sMax <= 1.0 + 1e-9, tag + ': s out of [0,1]');
  assert(d.lapRowsumMax < 1e-12, tag + ': lapRowsumMax=' + d.lapRowsumMax);
  assert(d.lapSymErrMax < 1e-12, tag + ': lapSymErrMax=' + d.lapSymErrMax);
  assert(d.lapOffdiagMin >= 0.0, tag + ': lapOffdiagMin=' + d.lapOffdiagMin);
  assert(d.zMaxAbs <= d.B_z + 1e-6, tag + ': zMaxAbs > B_z');
  return { d, ob };
}

// 5A. Healthy Control vs hERG Blockade (0.85) + CSR D_fibrosis_factor coupling
const sim5 = new TANLabEngine.CardiacBOCFSimulator(bundle, { Nx: 64, Ny: 64, dx: 0.052, anisotropic: true });
sim5.initCardiac('healthy_control', { b_hERG: 0.0 });
assert(sim5.bcl_ms === 1000.0, 'Mode5 bcl_ms must be locked to 1000.0');
const ctrl0 = verifyMode5State(sim5, 'Mode5_ctrl_0');
assert(ctrl0.ob.refEadDetected === false, 'Healthy control must not have EAD');
for (let k = 0; k < 20; k++) {
  sim5.step({ substeps: 80 });
  verifyMode5State(sim5, 'Mode5_ctrl_' + k);
}
const ctrlApd90 = ctrl0.ob.refApd90Ms;
const ctrlDFib = ctrl0.ob.D_fibrosis_factor;
const ctrlMaxDiag = ctrl0.d.maxDiagAbs;

// Intermediate severity for monotonicity check
const midRem = sim5.setHerGBlockade(0.45, { c_O2: 0.65, stretch: 0.40 });
const midState = verifyMode5State(sim5, 'Mode5_mid_herg');
assert(midRem.D_fibrosis_factor < ctrlDFib, 'D_fibrosis_factor did not decrease at mid blockade');
assert(midState.d.maxDiagAbs < ctrlMaxDiag, 'CSR maxDiagAbs did not decrease at mid blockade');

// Severe hERG blockade (b_hERG = 0.85)
const sevRem = sim5.setHerGBlockade(0.85, { c_O2: 0.42, stretch: 0.64 });
const sev0 = verifyMode5State(sim5, 'Mode5_sev_0');
assert(sevRem.D_fibrosis_factor < midRem.D_fibrosis_factor, 'D_fibrosis_factor did not decrease monotonically');
assert(sev0.d.maxDiagAbs < midState.d.maxDiagAbs, 'CSR maxDiagAbs did not scale monotonically with D_fibrosis_factor');
const expectedRatio = sevRem.D_fibrosis_factor / ctrlDFib;
const actualRatio = sev0.d.maxDiagAbs / ctrlMaxDiag;
assert(
  Math.abs(actualRatio - expectedRatio) < 1e-12,
  'CSR maxDiagAbs scaling mismatch: ' + actualRatio + ' vs ' + expectedRatio
);
assert(
  sev0.ob.refApd90Ms > ctrlApd90 + 60.0,
  'hERG blockade did not prolong APD90 by >60 ms: ' + sev0.ob.refApd90Ms + ' vs ' + ctrlApd90
);
assert(sev0.ob.refEadDetected === true && sev0.ob.eadDetected === true, 'hERG 0.85 must trigger EAD');

for (let k = 0; k < 20; k++) {
  sim5.step({ substeps: 80 });
  verifyMode5State(sim5, 'Mode5_sev_' + k);
}

// Check isotropic toggle preserves Laplacian invariants
sim5.setAnisotropic(false);
verifyMode5State(sim5, 'Mode5_iso');
sim5.setAnisotropic(true);
verifyMode5State(sim5, 'Mode5_aniso_restore');

// 5B. Anisotropic conduction velocity assay at dx=0.015 and dx=0.052
const cvFine = sim5.measureConductionVelocity({ Nx: 64, Ny: 64, dx: 0.015, anisotropic: true });
assert(cvFine.cvRatio > 1.5, 'CV ratio at dx=0.015 <= 1.5: ' + cvFine.cvRatio);
assert(cvFine.cvParallelCmS > cvFine.cvPerpCmS && cvFine.cvPerpCmS > 0, 'Invalid CV values at dx=0.015');

const cvCoarse = sim5.measureConductionVelocity({ Nx: 64, Ny: 64, dx: 0.052, anisotropic: true });
assert(cvCoarse.cvRatio > 1.5, 'CV ratio at dx=0.052 <= 1.5: ' + cvCoarse.cvRatio);
assert(cvCoarse.cvParallelCmS > cvCoarse.cvPerpCmS && cvCoarse.cvPerpCmS > 0, 'Invalid CV values at dx=0.052');

// 5C. Click-to-pace stimulateAt(0.5, 0.5) on resting tissue
const sim5Pace = new TANLabEngine.CardiacBOCFSimulator(bundle, { Nx: 64, Ny: 64, dx: 0.052, anisotropic: true });
sim5Pace.initCardiac('healthy_control');
sim5Pace.s1PacingEnabled = false;
assert(sim5Pace.computeDiagnostics().uMax === 0.0, 'Resting tissue should start at u=0');
const paceRes = sim5Pace.stimulateAt(0.5, 0.5);
assert(paceRes.uMax > 0.5, 'stimulateAt(0.5, 0.5) did not activate resting tissue: uMax=' + paceRes.uMax);
const postPaceDiag0 = verifyMode5State(sim5Pace, 'Mode5_pace_0');
let activeNodes0 = 0;
for (let i = 0; i < sim5Pace.u.length; i++) if (sim5Pace.u[i] > 0.25) activeNodes0++;
for (let k = 0; k < 10; k++) {
  sim5Pace.step({ substeps: 80 });
  verifyMode5State(sim5Pace, 'Mode5_pace_' + k);
}
let activeNodesAfter = 0;
for (let i = 0; i < sim5Pace.u.length; i++) if (sim5Pace.u[i] > 0.25) activeNodesAfter++;
assert(activeNodesAfter > activeNodes0, 'Paced wavefront did not propagate outward: ' + activeNodesAfter + ' vs ' + activeNodes0);

// 5D. S1-S2 Spiral Reentry: initCardiac('s1s2_spiral') + sustained evolution
const sim5Spiral = new TANLabEngine.CardiacBOCFSimulator(bundle, { Nx: 64, Ny: 64, dx: 0.052, anisotropic: true });
sim5Spiral.initCardiac('s1s2_spiral');
const sp0 = verifyMode5State(sim5Spiral, 'Mode5_spiral_0');
assert(sp0.ob.reentrySustained === true, 's1s2_spiral init must sustain reentry immediately');
assert(sp0.ob.activeFraction > 0.05 && sp0.ob.activeFraction < 0.95, 's1s2_spiral activeFraction out of range: ' + sp0.ob.activeFraction);
assert(sp0.ob.spatialSpan > 0.50, 's1s2_spiral spatialSpan <= 0.50: ' + sp0.ob.spatialSpan);

for (let k = 0; k < 120; k++) {
  sim5Spiral.step({ substeps: 80 });
  verifyMode5State(sim5Spiral, 'Mode5_spiral_step_' + k);
}
const spEnd = verifyMode5State(sim5Spiral, 'Mode5_spiral_end');
assert(spEnd.ob.reentrySustained === true, 's1s2_spiral did not remain sustained after 480 ms');
assert(spEnd.ob.activeFraction > 0.05 && spEnd.ob.activeFraction < 0.95, 's1s2_spiral late activeFraction out of range: ' + spEnd.ob.activeFraction);
assert(spEnd.ob.spatialSpan > 0.50, 's1s2_spiral late spatialSpan <= 0.50: ' + spEnd.ob.spatialSpan);

// 5E. Quiescent tissue triggerS2() -> automatic S1->S2 spiral reentry
const sim5Trig = new TANLabEngine.CardiacBOCFSimulator(bundle, { Nx: 64, Ny: 64, dx: 0.052, anisotropic: true });
sim5Trig.initCardiac('herg_blockade', { b_hERG: 0.78, c_O2: 0.45, stretch: 0.60 });
assert(sim5Trig.computeDiagnostics().uMax === 0.0, 'Quiescent tissue should have uMax=0 before triggerS2');
const trigRes = sim5Trig.triggerS2();
assert(trigRes.mode === 'quiescent_s1s2_sequence', 'Expected quiescent_s1s2_sequence, got ' + trigRes.mode);
const tr0 = verifyMode5State(sim5Trig, 'Mode5_trigS2_0');
assert(tr0.ob.reentrySustained === true, 'Quiescent triggerS2() did not sustain reentry');
assert(tr0.ob.activeFraction > 0.05 && tr0.ob.activeFraction < 0.95, 'Quiescent triggerS2 activeFraction out of range: ' + tr0.ob.activeFraction);
assert(tr0.ob.spatialSpan > 0.50, 'Quiescent triggerS2 spatialSpan <= 0.50: ' + tr0.ob.spatialSpan);

for (let k = 0; k < 25; k++) {
  sim5Trig.step({ substeps: 80 });
  verifyMode5State(sim5Trig, 'Mode5_trigS2_step_' + k);
}
const trEnd = verifyMode5State(sim5Trig, 'Mode5_trigS2_end');
assert(trEnd.ob.reentrySustained === true, 'Quiescent triggerS2() reentry lost after stepping');

// 5F. Regression: Default 'healthy_control' quiescent triggerS2() adapts substrate & sustains reentry
const sim5HealthyTrig = new TANLabEngine.CardiacBOCFSimulator(bundle, { Nx: 64, Ny: 64, dx: 0.052, anisotropic: true });
sim5HealthyTrig.initCardiac('healthy_control');
assert(sim5HealthyTrig.computeDiagnostics().uMax === 0.0, 'Healthy resting tissue should have uMax=0 before triggerS2');
const hTrigRes = sim5HealthyTrig.triggerS2();
assert(hTrigRes.mode === 'quiescent_s1s2_sequence', 'Expected quiescent_s1s2_sequence for healthy_control, got ' + hTrigRes.mode);
assert(hTrigRes.reentrySustained === true, 'healthy_control triggerS2() return reentrySustained !== true');
assert(sim5HealthyTrig.b_hERG >= 0.78, 'healthy_control triggerS2() did not adapt b_hERG >= 0.78');
const hTr0 = verifyMode5State(sim5HealthyTrig, 'Mode5_healthyTrigS2_0');
assert(hTr0.ob.reentrySustained === true, 'healthy_control triggerS2() did not sustain reentry immediately');
assert(hTr0.ob.activeFraction > 0.05 && hTr0.ob.activeFraction < 0.95, 'healthy_control triggerS2 activeFraction out of range: ' + hTr0.ob.activeFraction);
assert(hTr0.ob.spatialSpan > 0.50, 'healthy_control triggerS2 spatialSpan <= 0.50: ' + hTr0.ob.spatialSpan);

for (let k = 0; k < 50; k++) {
  sim5HealthyTrig.step({ substeps: 80 });
  verifyMode5State(sim5HealthyTrig, 'Mode5_healthyTrigS2_step_' + k);
}
const hTrEnd = verifyMode5State(sim5HealthyTrig, 'Mode5_healthyTrigS2_end');
assert(hTrEnd.ob.reentrySustained === true, 'healthy_control triggerS2() reentry lost after 50 steps');
assert(hTrEnd.ob.activeFraction > 0.05 && hTrEnd.ob.activeFraction < 0.95, 'healthy_control triggerS2 late activeFraction out of range: ' + hTrEnd.ob.activeFraction);
assert(hTrEnd.ob.spatialSpan > 0.50, 'healthy_control triggerS2 late spatialSpan <= 0.50: ' + hTrEnd.ob.spatialSpan);

console.log(JSON.stringify({
  mode4: {
    pH_core: obs4Acid.pH_core_mean,
    pH_rim: obs4Acid.pH_rim_mean,
    pInt_weak_base: pkWeakBase.obs.p_int_core_mean,
    pInt_neutral: pkNeutral.obs.p_int_core_mean,
    pInt_weak_acid: pkWeakAcid.obs.p_int_core_mean,
    pH_buffered: pkBuffered.obs.pH_core_mean,
    pInt_buffered: pkBuffered.obs.p_int_core_mean,
  },
  mode5: {
    ctrlApd90: ctrlApd90,
    sevApd90: sev0.ob.refApd90Ms,
    cvRatioFine: cvFine.cvRatio,
    cvRatioCoarse: cvCoarse.cvRatio,
    spiralInitFrac: sp0.ob.activeFraction,
    spiralEndFrac: spEnd.ob.activeFraction,
    trigS2Frac: trEnd.ob.activeFraction,
  },
}));
"""
        res = _run_node_script(js_code, timeout=240)
        self.assertLess(res["mode4"]["pH_core"], res["mode4"]["pH_rim"])
        self.assertLess(res["mode4"]["pInt_weak_base"], res["mode4"]["pInt_neutral"])
        self.assertLess(res["mode4"]["pInt_neutral"], res["mode4"]["pInt_weak_acid"])
        self.assertGreater(res["mode4"]["pH_buffered"], res["mode4"]["pInt_weak_base"] * 0.0 + res["mode4"]["pH_core"] * 0.0 + 6.5)
        self.assertGreater(res["mode5"]["sevApd90"], res["mode5"]["ctrlApd90"] + 60.0)
        self.assertGreater(res["mode5"]["cvRatioFine"], 1.5)
        self.assertGreater(res["mode5"]["cvRatioCoarse"], 1.5)
        print(
            f"[OK] Gate 3b Mode 4 & Mode 5 Physics:\n"
            f"     Mode 4: pH(core={res['mode4']['pH_core']:.2f} < rim={res['mode4']['pH_rim']:.2f}), "
            f"p_int(WB={res['mode4']['pInt_weak_base']:.3f} < N={res['mode4']['pInt_neutral']:.3f} < WA={res['mode4']['pInt_weak_acid']:.3f}), "
            f"buf(pH={res['mode4']['pH_buffered']:.2f}, p_int={res['mode4']['pInt_buffered']:.3f})\n"
            f"     Mode 5: APD90({res['mode5']['ctrlApd90']:.1f} -> {res['mode5']['sevApd90']:.1f} ms), "
            f"CVratio(fine={res['mode5']['cvRatioFine']:.2f}x, coarse={res['mode5']['cvRatioCoarse']:.2f}x), "
            f"spiral(init={res['mode5']['spiralInitFrac']:.2f}, end={res['mode5']['spiralEndFrac']:.2f}, trigS2={res['mode5']['trigS2Frac']:.2f})"
        )

    def test_04_playwright_file_e2e_and_standalone_parity(self) -> None:
        """Gate 4: Standalone HTML parity + offline check + Playwright file:// E2E across all 5 modes."""
        self.assertTrue(INDEX_HTML_PATH.is_file(), f"Missing index.html: {INDEX_HTML_PATH}")
        self.assertTrue(WEIGHTS_BUNDLE_PATH.is_file(), f"Missing bundle: {WEIGHTS_BUNDLE_PATH}")
        self.assertTrue(ENGINE_JS_PATH.is_file(), f"Missing engine JS: {ENGINE_JS_PATH}")

        html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
        weights_json = json.loads(WEIGHTS_BUNDLE_PATH.read_text(encoding="utf-8"))
        engine_js_text = ENGINE_JS_PATH.read_text(encoding="utf-8")

        parser = _AssetAuditHTMLParser()
        parser.feed(html_text)
        parser.close()

        # 1. Exact inline <script id="weights-bundle"> parity
        bundle_scripts = [
            s for s in parser.scripts
            if s.get("id") == "weights-bundle" and s.get("type", "").strip().lower() == "application/json"
        ]
        self.assertEqual(
            len(bundle_scripts),
            1,
            'index.html must contain exactly one <script id="weights-bundle" type="application/json">',
        )
        inline_bundle = json.loads(bundle_scripts[0]["text"])
        self.assertEqual(inline_bundle, weights_json, "Inline weights-bundle differs from weights_bundle.json")

        # 2. Exact byte-for-byte inline <script id="tan-lab-engine"> parity
        engine_scripts = [
            s for s in parser.scripts if s.get("id") == "tan-lab-engine"
        ]
        self.assertEqual(
            len(engine_scripts),
            1,
            'index.html must contain exactly one <script id="tan-lab-engine">',
        )
        self.assertNotIn("src", engine_scripts[0], "<script id='tan-lab-engine'> must be inline without src=")
        inline_engine = engine_scripts[0]["text"]
        self.assertEqual(
            inline_engine,
            engine_js_text,
            "Inline <script id='tan-lab-engine'> does not match tan_lab_engine.js byte-for-byte",
        )

        # 3. Zero <script type="module"> & zero external http://, https://, or // URLs
        module_scripts = [
            s for s in parser.scripts if s.get("type", "").strip().lower() == "module"
        ]
        self.assertEqual(len(module_scripts), 0, '<script type="module"> is forbidden for file:// offline support')

        for tag, attr, url in parser.external_attrs:
            low = url.lower()
            self.assertFalse(
                low.startswith("http://") or low.startswith("https://") or low.startswith("//"),
                f"External URL forbidden in offline index.html (<{tag} {attr}={url!r}>)",
            )
        for style_css in parser.style_blocks:
            self.assertIsNone(
                re.search(r"(?:url\s*\(\s*['\"]?|@import\s+['\"]?)\s*(?:https?:)?//", style_css, re.I),
                "External CSS url()/@import forbidden in offline index.html",
            )
        # Also verify raw HTML has zero http:// / https:// strings anywhere
        self.assertIsNone(
            re.search(r"https?://", html_text, re.I),
            "Raw index.html must contain zero http:// or https:// references",
        )
        # Regression: verify drawDualAxisChart in index.html applies ctx.clip()
        dual_chart_match = re.search(r"function\s+drawDualAxisChart\b", html_text)
        self.assertIsNotNone(dual_chart_match, "Could not locate drawDualAxisChart in index.html")
        assert dual_chart_match is not None
        brace_idx = html_text.find("{", dual_chart_match.end())
        self.assertNotEqual(brace_idx, -1, "Missing opening brace for drawDualAxisChart")
        depth = 0
        end_idx = brace_idx
        for pos in range(brace_idx, len(html_text)):
            ch = html_text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = pos + 1
                    break
        dual_chart_body = html_text[dual_chart_match.start() : end_idx]
        self.assertIn(
            "ctx.clip()",
            dual_chart_body,
            "drawDualAxisChart must call ctx.clip() to prevent plot overflow",
        )

        # 4. Playwright Headless Chromium file:// E2E
        from playwright.sync_api import sync_playwright

        file_url = INDEX_HTML_PATH.resolve().as_uri()
        console_errors: List[str] = []
        page_errors: List[str] = []
        external_requests: List[str] = []

        def _canvas_variance(page: Any, selector: str) -> Dict[str, float]:
            return page.evaluate(
                """(sel) => {
                  const canvas = document.querySelector(sel);
                  if (!canvas) throw new Error('Missing canvas: ' + sel);
                  const w = canvas.width, h = canvas.height;
                  if (w <= 0 || h <= 0) throw new Error('Zero-sized canvas: ' + sel);
                  const ctx = canvas.getContext('2d');
                  const data = ctx.getImageData(0, 0, w, h).data;
                  const step = Math.max(1, Math.floor((w * h) / 4096));
                  let n = 0;
                  let sumR = 0, sumG = 0, sumB = 0;
                  let sumR2 = 0, sumG2 = 0, sumB2 = 0;
                  for (let px = 0; px < w * h; px += step) {
                    const idx = px * 4;
                    const r = data[idx], g = data[idx + 1], b = data[idx + 2];
                    sumR += r; sumG += g; sumB += b;
                    sumR2 += r * r; sumG2 += g * g; sumB2 += b * b;
                    n++;
                  }
                  const varR = sumR2 / n - Math.pow(sumR / n, 2);
                  const varG = sumG2 / n - Math.pow(sumG / n, 2);
                  const varB = sumB2 / n - Math.pow(sumB / n, 2);
                  return { width: w, height: h, totalVar: varR + varG + varB };
                }""",
                selector,
            )

        def _validate_exports(page: Any, expected_mode: str, expected_params: int) -> None:
            csv_str = page.evaluate("() => window.__TAN_LAB__.exportCSV()")
            self.assertIsInstance(csv_str, str)
            self.assertTrue(len(csv_str.strip()) > 0, f"Empty CSV export for {expected_mode}")
            rows = list(csv.reader(io.StringIO(csv_str.strip())))
            self.assertGreaterEqual(len(rows), 2, f"CSV for {expected_mode} needs header + >=1 row")
            header = rows[0]
            for col in ("mode", "step", "t", "nActive", "R_cons"):
                self.assertIn(col, header, f"CSV header missing {col}")
            mode_col_idx = header.index("mode")
            for data_row in rows[1:]:
                self.assertEqual(len(data_row), len(header), "CSV row column count mismatch")
                self.assertEqual(data_row[mode_col_idx], expected_mode, "CSV mixed mode rows detected")

            json_str = page.evaluate("() => window.__TAN_LAB__.exportScenarioJSON()")
            self.assertIsInstance(json_str, str)
            payload = json.loads(json_str)
            self.assertEqual(payload.get("schema_version"), "tan_lab_scenario_v2")
            self.assertEqual(payload.get("mode"), expected_mode)
            self.assertEqual(payload.get("model", {}).get("n_params"), expected_params)
            self.assertIn("schedule", payload)
            self.assertIn("current_telemetry", payload)
            self.assertIsInstance(payload.get("history"), list)
            self.assertGreaterEqual(len(payload["history"]), 1)

        def _launch_headless_chromium(playwright_obj: Any) -> Any:
            errors: List[str] = []
            for launch_kwargs in (
                {"headless": True},
                {"headless": True, "channel": "chrome"},
                {"headless": True, "channel": "msedge"},
            ):
                try:
                    return playwright_obj.chromium.launch(**launch_kwargs)
                except Exception as exc:
                    errors.append(f"{launch_kwargs}: {exc}")
            raise RuntimeError(
                "Unable to launch headless Chromium (tried default, chrome, msedge): "
                + " | ".join(errors)
            )

        with sync_playwright() as p:
            browser = _launch_headless_chromium(p)
            context = browser.new_context(viewport={"width": 1440, "height": 960})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if req.url.lower().startswith(("http://", "https://"))
                else None,
            )

            page.goto(file_url, wait_until="load")
            page.wait_for_function("() => Boolean(window.__TAN_LAB__)")

            # --- Mode 1: 2D Spheroid & Scalpel ---
            page.click("#tab-mode-1")
            self.assertEqual(page.evaluate("() => window.__TAN_LAB__.getMode()"), "mode1_2d")
            page.click("#btn-step")
            page.click("#btn-step")
            page.evaluate("() => window.__TAN_LAB__.step(4)")
            page.click("#btn-wedge-cut")
            page.click("#btn-step")
            t1 = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t1["mode"], "mode1_2d")
            self.assertEqual(t1["nParams"], 578)
            self.assertEqual(t1["R_cons"], 0.0)
            self.assertGreater(_canvas_variance(page, "#main-canvas")["totalVar"], 1.0)
            self.assertGreater(_canvas_variance(page, "#chart-canvas")["totalVar"], 0.1)
            _validate_exports(page, "mode1_2d", 578)

            # --- Mode 2: 4-Type Immune TME ---
            page.click("#tab-mode-2")
            self.assertEqual(page.evaluate("() => window.__TAN_LAB__.getMode()"), "mode2_tme")
            page.click("#btn-tme-cold")
            page.click("#btn-step")
            page.evaluate("() => window.__TAN_LAB__.step(4)")
            page.click("#btn-tme-intervention")
            page.evaluate("() => window.__TAN_LAB__.step(6)")
            t2 = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t2["mode"], "mode2_tme")
            self.assertEqual(t2["nParams"], 802)
            self.assertEqual(t2["R_cons"], 0.0)
            self.assertGreater(_canvas_variance(page, "#main-canvas")["totalVar"], 1.0)
            self.assertGreater(_canvas_variance(page, "#chart-canvas")["totalVar"], 0.1)
            _validate_exports(page, "mode2_tme", 802)

            # --- Mode 3: True 3D Spheroid Explorer ---
            page.click("#tab-mode-3")
            self.assertEqual(page.evaluate("() => window.__TAN_LAB__.getMode()"), "mode3_3d")
            page.click("#btn-step")
            page.evaluate("() => window.__TAN_LAB__.step(5)")

            # Adjust Z-slice cross-section slider
            page.locator("#slider-z-slice").evaluate(
                """(el) => {
                  const minV = parseFloat(el.min || '-0.6');
                  const maxV = parseFloat(el.max || '0.6');
                  const target = (minV + maxV) * 0.5 + 0.05;
                  el.value = String(target);
                  el.dispatchEvent(new Event('input', { bubbles: true }));
                  el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )
            # Perform real mouse drag on #main-canvas to rotate 3D spheroid
            box = page.locator("#main-canvas").bounding_box()
            self.assertIsNotNone(box)
            assert box is not None
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 65, cy - 35, steps=6)
            page.mouse.up()

            t3 = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t3["mode"], "mode3_3d")
            self.assertEqual(t3["nParams"], 578)
            self.assertEqual(t3["R_cons"], 0.0)
            self.assertGreater(_canvas_variance(page, "#main-canvas")["totalVar"], 1.0)
            self.assertGreater(_canvas_variance(page, "#chart-canvas")["totalVar"], 0.1)
            _validate_exports(page, "mode3_3d", 578)

            # --- Mode 4: Warburg Acidosis & Weak-Base PK ---
            page.click("#tab-mode-4")
            self.assertEqual(page.evaluate("() => window.__TAN_LAB__.getMode()"), "mode4_warburg")
            # Regression: step at p_ext = 0.0 so survivalRatio > 1.05 and verify sub-chart renders cleanly
            page.locator("#slider-pext").evaluate(
                """(el) => {
                  el.value = '0.00';
                  el.dispatchEvent(new Event('input', { bubbles: true }));
                  el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )
            page.evaluate("() => window.__TAN_LAB__.step(6)")
            t4_growth = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t4_growth["R_cons"], 0.0)
            self.assertGreater(float(t4_growth["observables"]["survivalRatio"]), 1.05)
            self.assertGreater(_canvas_variance(page, "#chart-sub-canvas")["totalVar"], 0.1)

            page.locator("#slider-pext").evaluate(
                """(el) => {
                  el.value = '1.00';
                  el.dispatchEvent(new Event('input', { bubbles: true }));
                  el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )
            page.click("#btn-step")
            page.evaluate("() => window.__TAN_LAB__.step(4)")

            page.select_option("#m4-drug-type", "weak_acid")
            page.click("#m4-field-pint")
            page.click("#m4-field-c")
            page.click("#m4-field-viab")
            page.click("#m4-field-ph")
            page.select_option("#m4-drug-type", "weak_base")
            page.click("#chk-m4-buffer")
            page.evaluate("() => window.__TAN_LAB__.step(4)")

            t4 = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t4["mode"], "mode4_warburg")
            self.assertEqual(t4["nParams"], 699)
            self.assertEqual(t4["R_cons"], 0.0)
            self.assertGreaterEqual(float(t4["observables"]["pH_min"]), 6.0)
            self.assertGreater(_canvas_variance(page, "#main-canvas")["totalVar"], 1.0)
            self.assertGreater(_canvas_variance(page, "#chart-canvas")["totalVar"], 0.1)
            for hud_sel in ("#metric-1-val", "#metric-2-val", "#metric-3-val", "#metric-4-val", "#badge-text"):
                txt = page.locator(hud_sel).inner_text().strip()
                self.assertTrue(len(txt) > 0, f"Empty HUD text in Mode 4 for {hud_sel}")
            _validate_exports(page, "mode4_warburg", 699)

            # --- Mode 5: Human Cardiac 4V BOCF & Spiral Reentry ---
            page.click("#tab-mode-5")
            self.assertEqual(page.evaluate("() => window.__TAN_LAB__.getMode()"), "mode5_cardiac")
            # Regression: clicking #btn-c5-s2 directly from default 'healthy_control' adapts substrate & sustains reentry
            page.click("#btn-c5-s2")
            t5_default_s2 = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t5_default_s2["R_cons"], 0.0)
            self.assertTrue(t5_default_s2["observables"]["reentrySustained"])
            self.assertGreater(float(t5_default_s2["observables"]["activeFraction"]), 0.05)
            self.assertLess(float(t5_default_s2["observables"]["activeFraction"]), 0.95)
            self.assertGreater(float(t5_default_s2["observables"]["spatialSpan"]), 0.50)
            self.assertGreaterEqual(float(page.locator("#slider-herg").input_value()), 0.78)
            page.evaluate("() => window.__TAN_LAB__.step(3)")
            t5_default_s2_post = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t5_default_s2_post["R_cons"], 0.0)
            self.assertTrue(t5_default_s2_post["observables"]["reentrySustained"])

            page.click("#btn-c5-herg")
            page.locator("#slider-herg").evaluate(
                """(el) => {
                  el.value = '0.85';
                  el.dispatchEvent(new Event('input', { bubbles: true }));
                  el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )
            page.click("#chk-c5-aniso")
            page.click("#chk-c5-aniso")
            page.click("#btn-c5-spiral")
            page.click("#btn-step")
            page.click("#btn-c5-s2")

            box5 = page.locator("#main-canvas").bounding_box()
            self.assertIsNotNone(box5)
            assert box5 is not None
            page.mouse.click(box5["x"] + box5["width"] * 0.5, box5["y"] + box5["height"] * 0.5)
            page.evaluate("() => window.__TAN_LAB__.step(2)")

            t5 = page.evaluate("() => window.__TAN_LAB__.getTelemetry()")
            self.assertEqual(t5["mode"], "mode5_cardiac")
            self.assertEqual(t5["nParams"], 709)
            self.assertEqual(t5["R_cons"], 0.0)
            diag5 = t5["diagnostics"]
            self.assertGreaterEqual(float(diag5["vMin"]), 0.0)
            self.assertLessEqual(float(diag5["vMax"]), 1.0)
            self.assertGreaterEqual(float(diag5["wMin"]), 0.0)
            self.assertLessEqual(float(diag5["wMax"]), 1.0)
            self.assertGreaterEqual(float(diag5["sMin"]), 0.0)
            self.assertLessEqual(float(diag5["sMax"]), 1.0)
            self.assertGreaterEqual(float(diag5["uMin"]), 0.0)
            self.assertLessEqual(float(diag5["uMax"]), 2.0)
            self.assertGreater(_canvas_variance(page, "#main-canvas")["totalVar"], 1.0)
            self.assertGreater(_canvas_variance(page, "#chart-canvas")["totalVar"], 0.1)
            for hud_sel in ("#metric-1-val", "#metric-2-val", "#metric-3-val", "#metric-4-val", "#badge-text"):
                txt = page.locator(hud_sel).inner_text().strip()
                self.assertTrue(len(txt) > 0, f"Empty HUD text in Mode 5 for {hud_sel}")
            self.assertIn("ms", page.locator("#metric-1-val").inner_text())
            _validate_exports(page, "mode5_cardiac", 709)

            browser.close()

        self.assertEqual(console_errors, [], f"Browser console errors detected: {console_errors}")
        self.assertEqual(page_errors, [], f"Uncaught page errors detected: {page_errors}")
        self.assertEqual(external_requests, [], f"External network requests forbidden: {external_requests}")

        print(
            "[OK] Gate 4 Playwright file:// E2E & Standalone Parity: "
            "inline bundle/engine byte-exact, 0 CDN URLs, 0 console/page/network errors, "
            "all 5 modes + Mode 3 Z-slice/drag + Mode 4 PK/buffer + Mode 5 hERG/S2/pace + CSV/JSON exports verified."
        )

    def test_05_repo_isolation_and_hygiene(self) -> None:
        """Gate 5: Verify zero hardcoded Windows user paths in web_lab/ and zero git leaks outside web_lab/."""
        text_exts = {".py", ".js", ".html", ".json", ".md", ".css", ".txt"}
        scanned = 0
        for p in sorted(WEB_LAB_DIR.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() not in text_exts:
                continue
            scanned += 1
            content = p.read_text(encoding="utf-8")
            match = ABS_USER_PATH_RE.search(content)
            self.assertIsNone(
                match,
                f"Hardcoded absolute user path detected in {p.relative_to(REPO_ROOT)}: {match.group(0) if match else ''}",
            )

        self.assertGreaterEqual(scanned, 6, f"Expected >= 6 text files in web_lab/, found {scanned}")

        # Verify zero new/modified files outside web_lab/ compared to suite start
        current_snap = _git_status_snapshot()
        baseline_outside = _get_baseline_git_outside()
        if current_snap is not None and baseline_outside is not None:
            current_outside = {
                (st, p) for (st, p) in current_snap if not p.startswith("web_lab/") and p != "web_lab"
            }
            new_outside = sorted(current_outside - baseline_outside)
            self.assertEqual(
                new_outside,
                [],
                f"Files created or modified outside web_lab/ during run: {new_outside}",
            )

        print(
            f"[OK] Gate 5 Repo Isolation & Hygiene: "
            f"scanned {scanned} files in web_lab/ (0 absolute user paths), "
            f"0 files mutated outside web_lab/."
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
