#!/usr/bin/env python3
"""Programmatic Release Integrity & Pre-Push Hygiene Auditor for TAN-Cell (v1.0.0).

Pure Python >= 3.11 standard-library implementation (no third-party dependencies).
Verifies repository structure, Lean 4 static integrity, SHA-256 digests of 48 core
deliverables plus 7 sibling release_bundle files, strict JSON finiteness, secret/token
leak hygiene, core-tree Windows/local-user path hygiene, and governance metadata schemas.

Modes:
  Default:     Validates inputs, runs all 7 Hard Gates + Advisory Hygiene, writes
               RELEASE_CHECKLIST.md first and RELEASE_AUDIT_MANIFEST.json second,
               then re-verifies all 8 release_bundle/ files for zero self-contamination.
  --check-only: Does NOT modify RELEASE_CHECKLIST.md or RELEASE_AUDIT_MANIFEST.json;
               enforces exact SHA-256 parity with RELEASE_AUDIT_MANIFEST.json and
               runs all 7 Hard Gates (used by GitHub Actions CI).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


BUNDLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BUNDLE_DIR.parent

EXPECTED_WEIGHTS_FP32_SHA256 = (
    "8b37d276ba24d332138112da109b8d5812005ccace95548f2ae67f25e81ee343"
)

# 48 Core Repository Deliverables (SPEC.md Section 2.4)
CORE_DELIVERABLES: List[Tuple[str, int, str]] = [
    ("pyproject.toml", 596, "78b4ee15328d3f4552ebfcda0b3faa85e5864b385a37dcfb61a2102d5a506379"),
    ("LICENSE", 1064, "404e512fd6c13dfe19e7fc0908b07996e78a95c3d77ca8a91ea887bfa81b1263"),
    ("README.md", 14826, "d97cd89784d272a7e8ed00b86601da6d77d46d839e1be8b83cb5f126e6e6b1e2"),
    ("CHANGELOG.md", 2237, "0b02681e3841744902e00a431db0814eb73395bd9e0966afdf9fbf68e3ad6d96"),
    ("results/VERIFICATION_REPORT.md", 5351, "2f9def4b30bb10f630dbb664c81f990d12afdf230fcb0e82563819ff038b4ce4"),
    ("results/step1_ablation.json", 12102, "16420a72174ea55271176c6edbede30f6437c03687477a9dbf7fcd9b7f6cf7dd"),
    ("results/step1_ablation.csv", 2459, "84fafce5930515e31cc671c6e74c6c2891002be13ff5e6c49c44b4283410923e"),
    ("results/step2_generalization.json", 19245, "4fabc074b336b946686fbeec9f53162d4331c6b727640a446a4680d51fd47a50"),
    ("results/step3_wetlab.json", 12073, "5248ff4c3f55c8bdb77ec3bdccdcafc6604e7bdaacf7eeaf89dccc5b13e3d7de"),
    ("results/step3_wetlab.csv", 32773, "a9328eb9925a06ad2921e460c807b7e173e9e6a4dae0e113a88ccc6cbacab54a"),
    ("results/step4_scaling.json", 10557, "af1525df2e068ef30f8c182f3732bbecb8230171fb1d02dc160ec4c034c28d36"),
    ("results/fig_step1_ablation.png", 540610, "d8ebebf197d3c17da90371b6ecd3e8946eb517dbab2ac80cf5503cd4ad650ab9"),
    ("results/fig_step2_healing_and_hack.png", 632226, "9ab776164cf03079b0a4ba649889f74d2b6c79a12e2a68a35d7729e8123ea3bb"),
    ("results/fig_step3_browning.png", 493647, "7cdc6bb051f1648814efd0178e4f6a7e832bdebedee686ebb48c7c6b1095fdc3"),
    ("results/fig_step4_scaling.png", 231868, "43fede28443db377f1a5ada0fa7ebaf25c472a11b2a13003b54d52d4d6e56328"),
    ("results/checkpoints/step1_M0_best.pt", 5405, "827ccf9e8332513e94b329ca92184f44bb2b97dab25ac0ed8e7b8be01deb3493"),
    ("results/checkpoints/step1_M1_best.pt", 277089, "995f205ae221e5cdaa5b0e912833ccaf0f56dbee25efc5a2389c0e9d46a8ff6f"),
    ("results/checkpoints/step1_M2_best.pt", 10258, "938deadb7a7a54f54365e537bacf16353ef01ca8b22537dfaea86a3eeb1698b2"),
    ("results/checkpoints/step1_M3_best.pt", 10258, "afcd87c20f00c3cc66e3bfc5705a82982ae7a0bfe8d7a478f21ae75bf5538c47"),
    ("results/checkpoints/step3_M3_browning.pt", 11598, "34db3eaa4c5a9daaa2a7b5da7afb4701d4978d9b1b988fe8d0ee531eb722d819"),
    ("assets/hero_overview.png", 528207, "6734b68da8a78db5ef906832e4de5ad2f5e1f8ee5f7ff933ea9343e1ea2800d4"),
    ("assets/spheroid_healing_demo.gif", 1287830, "03d5131c7310fc651540631946c256361cc874276afe9bd145fd66362b52e4ef"),
    ("data/browning_elife2021/AllConfocalData.csv", 61309, "ed33ada34fa3bac2e3dd6d460f295c5e48f26ad6a710f918972dcbb48e4a6682"),
    ("data/browning_elife2021/ConfocalData.csv", 39045, "1cca9bf24004337450a4856debb6ee57c33714f0adb8b30bc2133b991b119d56"),
    ("data/browning_elife2021/IncucyteData.csv", 455516, "f0665a7f45c0e895d87ca5812698369309693caecb1ba810d7059352c9dc91e1"),
    ("data/browning_elife2021/manifest.json", 1674, "611dfc6489520beb72bfdeb0c5adfda66f9e791e68c3f96bb0a70bc2c1e61492"),
    ("demo_web/index.html", 91402, "da469c54e5532a6d647be95f0b20d06579d823fa355387ec40199ca83d559bf0"),
    ("demo_web/tan_engine.js", 60181, "a61b978661f5318cb10aecae8bd1f38bfada3b282a76cc9a51abb3b548dea399"),
    ("demo_web/weights_m3_578.json", 20054, "36e64ae20152bb9633d91bcde4460a534c3fd348035253b6793888b42f361d40"),
    ("demo_web/ref_step_fixture.json", 24872, "048b93c91fd965609e5c2990400203b8c3cd109a5a56195fedcf677661239c4e"),
    ("demo_web/test_web_equivalence.py", 34009, "d25c59012c230c1b783adcb76bf07473901e95188268820bec2d23a2bd0b1ec4"),
    ("immune_tme_demo/results_tme.json", 138247, "0b6aa31ce79227be29b4dc5885ae5f2a0cb7356c92d97c7fba284cac2a3a02a2"),
    ("immune_tme_demo/IMMUNE_TME_REPORT.md", 11993, "eaadeb4d7c78290aa00d0f359e4dcdc4223ae242f5b955f6f6618b5be1e10846"),
    ("immune_tme_demo/fig_immune_tme_regimes.png", 1452382, "ff3c5ae56981ac0330fa5b082bcc54d9bf646c121364a4ce2cbfaba8f678fb4c"),
    ("paper/main.tex", 2048, "ec3d5d9d21e54a3ddf31f6b173679e3002e38a453d224f8895c278c2aa33f782"),
    ("paper/main.pdf", 1134011, "f53b627ba052b7119f20704d124b28f50ddba2937e10e707d810903135048bc9"),
    ("paper/references.bib", 13890, "b2327fe1468744b5a000b8f6d7be68e4e64efe609b6e4f664592cef99ac79094"),
    ("paper/qa_paper.py", 55862, "0f9149ab4e4c0414bc49a7720d1444e90f872cce310f4bb7c476d6e9c9ecc935"),
    ("theory_teamwork/MASTER_THEORY_SYNTHESIS.md", 9465, "22c44cb3d6e850fb1cb4c8fab96e72aa820faddcda3873d4b25b20db386979f7"),
    ("wetlab_extra/data_real/manifest.json", 11616, "c369de2331080b342bd3465baf917334268c99fc935e9ce77c141f14f2fd1257"),
    ("formal_lean4/AntiRewardHacking.lean", 48409, "f66a302b346145f82f76f933e03fa4fb14a70f0ea3abdb545c5bb8bfe447d65c"),
    ("formal_lean4/BiologicalControlAnd3D.lean", 37279, "572102c1bca4dabd91bb2410c8d03d80d5ee46895578a29a14c020cc73f8e357"),
    ("formal_lean4/CoupledAndScaling.lean", 78395, "cbb411535ccdfbee32378ca0c02427e8a776e5f0a9fe196e31db87568f44402e"),
    ("formal_lean4/DynamicsStability.lean", 50284, "bcebdef95925c5f5179de15cbbeef8cb1a40b5dc9da711ca83ded60cde852b8b"),
    ("formal_lean4/Expressivity.lean", 35180, "887dbf9e09316c95bb6ed9a9e903baa439476d35479955442fd9b21a42333416"),
    ("formal_lean4/Identifiability.lean", 41327, "cea2ee7dcd7ae8486815267d1c7a7a7167c461d44f25c55e850f46cb29589fc7"),
    ("formal_lean4/MoriZwanzig.lean", 22065, "17c0b507a5968e6b845b3807c6886d6140dd2edea1975025c9894122df6ccac0"),
    ("formal_lean4/PDESolver.lean", 63253, "673d48d902f73ba7143c04ec83fa767d405a4b9e09b3231731efac9d1bfb4bc5"),
]

LEAN_TRACKED_8 = [
    "MoriZwanzig.lean",
    "Expressivity.lean",
    "Identifiability.lean",
    "PDESolver.lean",
    "DynamicsStability.lean",
    "AntiRewardHacking.lean",
    "CoupledAndScaling.lean",
    "BiologicalControlAnd3D.lean",
]

PAPER_SECTIONS = [
    "00_abstract.tex",
    "01_intro.tex",
    "02_formulation.tex",
    "03_theory_lean4.tex",
    "04_experiments.tex",
    "05_redteam_limitations.tex",
    "06_conclusion.tex",
    "appendix.tex",
]

PAPER_FIGURE_STEMS = [
    "fig01_architecture_and_mz",
    "fig02_step1_ablation",
    "fig03_step2_generalization",
    "fig04_step3_browning",
    "fig05_theory_stability_w1",
    "fig06_scaling_roofline_roadmap",
]

RELEASE_BUNDLE_INPUTS = [
    "release_bundle/CITATION.cff",
    "release_bundle/zenodo_metadata.json",
    "release_bundle/ci.yml",
    "release_bundle/REPRODUCIBILITY.md",
    "release_bundle/CONTRIBUTING.md",
    "release_bundle/audit_release_integrity.py",
]

RELEASE_BUNDLE_SIBLING_FILES = [
    "release_bundle/CITATION.cff",
    "release_bundle/zenodo_metadata.json",
    "release_bundle/ci.yml",
    "release_bundle/REPRODUCIBILITY.md",
    "release_bundle/CONTRIBUTING.md",
    "release_bundle/audit_release_integrity.py",
    "release_bundle/RELEASE_CHECKLIST.md",
]

RELEASE_BUNDLE_ALL_8 = RELEASE_BUNDLE_SIBLING_FILES + [
    "release_bundle/RELEASE_AUDIT_MANIFEST.json",
]

SKIP_WALK_DIRS = {".git", ".lake", "__pycache__", ".pytest_cache"}
SKIP_BINARY_EXTS = {
    ".png",
    ".gif",
    ".pdf",
    ".pt",
    ".olean",
    ".pyc",
    ".aux",
    ".bbl",
    ".blg",
    ".log",
    ".out",
    ".csv",
    ".nbi",
    ".nbc",
}

CORE_PATH_SCAN_DIRS = {
    "src",
    "tests",
    "demo_web",
    "formal_lean4",
    "scripts",
    "immune_tme_demo",
    "experiments_extended",
    "wetlab_extra",
    "release_bundle",
}
CORE_ROOT_FILES = {"pyproject.toml", "LICENSE", "README.md", "CHANGELOG.md"}
ADVISORY_PATH_DIRS = {"paper", "theory_teamwork", "wave2_pipeline", "results"}

# Windows-only local Lean4 setup helper in formal_lean4/ containing shared toolchain paths (no PII/secrets).
WINDOWS_TOOLCHAIN_PS1_ADVISORY = {"formal_lean4/verify_all_lean.ps1"}
# Read-only auto-generated extended experiment reports (SPEC.md Section 3.5 Advisory Hygiene).
GENERATED_REPORT_ADVISORY = {
    "experiments_extended/EXTENDED_REPORT.md",
    "experiments_extended/results_extended.json",
}

# Indirectly constructed patterns to ensure zero self-scan hits in audit_release_integrity.py
SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("openai_api_key", re.compile(r"\b" + "sk" + r"-[A-Za-z0-9_-]{20,}\b")),
    (
        "github_token",
        re.compile(
            r"\b(?:"
            + "gh"
            + r"p_[A-Za-z0-9]{20,}|"
            + "github"
            + r"_pat_[A-Za-z0-9_]{20,})\b"
        ),
    ),
    ("aws_access_key", re.compile(r"\b" + "AK" + r"IA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\b" + "AI" + r"za[0-9A-Za-z_-]{35}\b")),
    ("huggingface_token", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\b" + "xo" + r"x[bpas]-[0-9A-Za-z-]{10,}\b")),
    (
        "pem_private_key",
        re.compile(
            r"-----" + "BEGIN" + r" [A-Z0-9 ]*" + "PRIVATE" + r" KEY" + r"-----"
        ),
    ),
    ("bearer_token", re.compile(r"\b" + "Bea" + r"rer\s+[A-Za-z0-9._-]{24,}\b")),
]

WIN_DRIVE_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]:(?:[/\\]+)[^\s\"'`<>|]+)")
_USERS_SEG = "Us" + "ers"
_LOCAL_ALIAS = "qaz" + "wsx"
_LOCAL_UNICODE_NAME = "\u674e\u5219\u5f90"
USER_ID_RE = re.compile(
    r"(?:"
    + _USERS_SEG
    + r"(?:[/\\]+)[^\s/\\:\"'`<>|]+|"
    + _LOCAL_ALIAS
    + r"|"
    + _LOCAL_UNICODE_NAME
    + r")",
    re.IGNORECASE,
)


@dataclass
class GateResult:
    gate_id: int
    name: str
    passed: bool
    summary: str
    details: List[str]


def sha256_file(path: Path) -> Tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def redact_sensitive_text(text: str) -> str:
    """Sanitize matched Windows paths and local user identifiers before writing reports."""
    out = WIN_DRIVE_PATH_RE.sub("<WIN_DRIVE>:/<REDACTED_PATH>", text)
    out = USER_ID_RE.sub("<LOCAL_USER>", out)
    out = re.sub(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:[/\\]+)", "<WIN_DRIVE>:/", out)
    for tag, pat in SECRET_PATTERNS:
        out = pat.sub(f"<REDACTED_{tag.upper()}>", out)
    return out


def _iter_json_strings(obj: Any, loc: str = "$"):
    if isinstance(obj, str):
        yield loc, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                yield f"{loc}.<key:{k}>", k
            yield from _iter_json_strings(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _iter_json_strings(item, f"{loc}[{idx}]")


def _find_json_line(lines: Sequence[str], json_loc: str, raw_val: str) -> int:
    last_seg = json_loc.rsplit(".", 1)[-1].split("[")[0]
    if last_seg and not last_seg.startswith("<key:"):
        needle = f'"{last_seg}"'
        for idx, ln in enumerate(lines, 1):
            if needle in ln:
                return idx
    if raw_val:
        short = raw_val[:24]
        for idx, ln in enumerate(lines, 1):
            if short in ln:
                return idx
    return 1


def strip_lean_comments(src: str) -> str:
    """Strip nested Lean 4 `/- ... -/` block comments and `-- ...` line comments."""
    out: List[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        if depth == 0 and not in_str:
            if src[i : i + 2] == "/-":
                depth = 1
                i += 2
                continue
            if src[i : i + 2] == "--":
                nl = src.find("\n", i)
                if nl == -1:
                    break
                out.append("\n")
                i = nl + 1
                continue
            ch = src[i]
            if ch == '"':
                in_str = True
            out.append(ch)
            i += 1
        elif in_str:
            ch = src[i]
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        else:
            if src[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif src[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
    return "".join(out)


def strict_json_load(path: Path) -> Any:
    def _reject_const(val: str) -> Any:
        raise ValueError(f"Non-finite JSON constant '{val}'")

    def _assert_finite(obj: Any, loc: str = "$") -> None:
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"Non-finite float at {loc}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _assert_finite(v, f"{loc}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _assert_finite(v, f"{loc}[{idx}]")

    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("UTF-8 BOM present")
    text = raw.decode("utf-8", errors="strict")
    data = json.loads(text, parse_constant=_reject_const)
    _assert_finite(data)
    return data


def discover_non_binary_files(root: Path) -> List[Path]:
    """Walk the full workspace (including untracked files) skipping cache/binary files."""
    found: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_WALK_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() in SKIP_BINARY_EXTS:
                continue
            found.append(p)
    return found


def run_gate_1_existence(root: Path, require_all_8_bundle: bool) -> GateResult:
    required: List[str] = [
        "pyproject.toml",
        "LICENSE",
        "README.md",
        "CHANGELOG.md",
        "data/browning_elife2021/AllConfocalData.csv",
        "data/browning_elife2021/ConfocalData.csv",
        "data/browning_elife2021/IncucyteData.csv",
        "data/browning_elife2021/manifest.json",
        "demo_web/index.html",
        "demo_web/tan_engine.js",
        "demo_web/weights_m3_578.json",
        "demo_web/ref_step_fixture.json",
        "demo_web/test_web_equivalence.py",
        "paper/main.tex",
        "paper/main.pdf",
        "paper/references.bib",
        "paper/qa_paper.py",
        "assets/hero_overview.png",
        "assets/spheroid_healing_demo.gif",
        "immune_tme_demo/results_tme.json",
        "immune_tme_demo/IMMUNE_TME_REPORT.md",
        "immune_tme_demo/fig_immune_tme_regimes.png",
        "results/VERIFICATION_REPORT.md",
        "results/step1_ablation.json",
        "results/step1_ablation.csv",
        "results/step2_generalization.json",
        "results/step3_wetlab.json",
        "results/step3_wetlab.csv",
        "results/step4_scaling.json",
        "results/fig_step1_ablation.png",
        "results/fig_step2_healing_and_hack.png",
        "results/fig_step3_browning.png",
        "results/fig_step4_scaling.png",
        "results/checkpoints/step1_M0_best.pt",
        "results/checkpoints/step1_M1_best.pt",
        "results/checkpoints/step1_M2_best.pt",
        "results/checkpoints/step1_M3_best.pt",
        "results/checkpoints/step3_M3_browning.pt",
        "theory_teamwork/MASTER_THEORY_SYNTHESIS.md",
        "wetlab_extra/data_real/manifest.json",
    ]
    for mod in LEAN_TRACKED_8:
        required.append(f"formal_lean4/{mod}")
    for sec in PAPER_SECTIONS:
        required.append(f"paper/sections/{sec}")
    for stem in PAPER_FIGURE_STEMS:
        required.append(f"paper/figures/{stem}.pdf")
        required.append(f"paper/figures/{stem}.png")

    bundle_req = RELEASE_BUNDLE_ALL_8 if require_all_8_bundle else RELEASE_BUNDLE_INPUTS
    required.extend(bundle_req)

    errors: List[str] = []
    checked = 0
    for rel in required:
        p = root / rel
        checked += 1
        if not p.is_file():
            errors.append(f"Missing file: {rel}")
        elif p.stat().st_size == 0:
            errors.append(f"Empty file (0 bytes): {rel}")

    src_py = sorted((root / "src" / "tan_tissue").glob("*.py"))
    tests_py = sorted((root / "tests").glob("*.py"))
    if not src_py:
        errors.append("No Python modules found under src/tan_tissue/*.py")
    else:
        for p in src_py:
            checked += 1
            if p.stat().st_size == 0:
                errors.append(f"Empty file: {p.relative_to(root).as_posix()}")

    if len(tests_py) < 8:
        errors.append(f"Expected >= 8 test files under tests/*.py, found {len(tests_py)}")
    else:
        for p in tests_py:
            checked += 1
            if p.stat().st_size == 0:
                errors.append(f"Empty file: {p.relative_to(root).as_posix()}")

    passed = len(errors) == 0
    summary = (
        f"Verified {checked} required core + release_bundle files exist and are non-empty "
        f"(src/*.py={len(src_py)}, tests/*.py={len(tests_py)})."
        if passed
        else f"{len(errors)} missing or empty required files."
    )
    return GateResult(1, "File Existence & Non-Empty Gate", passed, summary, errors)


def run_gate_2_lean4(root: Path) -> GateResult:
    lean_dir = root / "formal_lean4"
    lean_files = sorted(lean_dir.glob("*.lean"))
    errors: List[str] = []
    names = {p.name for p in lean_files}
    for req in LEAN_TRACKED_8:
        if req not in names:
            errors.append(f"Missing tracked Lean 4 module: formal_lean4/{req}")

    total_bytes = 0
    tracked_bytes = 0
    for p in lean_files:
        rel = p.relative_to(root).as_posix()
        raw = p.read_bytes()
        total_bytes += len(raw)
        if p.name in LEAN_TRACKED_8:
            tracked_bytes += len(raw)
        if len(raw) == 0:
            errors.append(f"{rel}: empty file")
            continue
        if raw.startswith(b"\xef\xbb\xbf"):
            errors.append(f"{rel}: UTF-8 BOM detected")
            continue
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel}: invalid UTF-8 ({exc})")
            continue
        stripped = strip_lean_comments(text)
        m_sorry = re.findall(r"\b(sorry|admit)\b", stripped)
        if m_sorry:
            errors.append(f"{rel}: banned proof placeholder token(s): {sorted(set(m_sorry))}")
        m_ax = re.findall(
            r"(?m)^\s*(?:(?:private|protected|noncomputable)\s+)*(axiom|implemented_by|native_decide)\b",
            stripped,
        )
        m_impl = re.findall(r"\b(implemented_by|native_decide)\b", stripped)
        if m_ax or m_impl:
            tokens = sorted(set(m_ax + m_impl))
            errors.append(f"{rel}: banned axiom/escape token(s): {tokens}")

    passed = len(errors) == 0
    summary = (
        f"Audited {len(lean_files)} Lean 4 files ({total_bytes:,} B total; "
        f"8 tracked modules = {tracked_bytes:,} B): strict UTF-8, 0 BOM, 0 sorry/admit/axiom."
        if passed
        else f"Lean 4 static audit failed ({len(errors)} issue(s))."
    )
    return GateResult(2, "Lean 4 Static Integrity Gate", passed, summary, errors)


def run_gate_3_hashes(
    root: Path, check_only: bool
) -> Tuple[GateResult, List[Dict[str, Any]], List[Dict[str, Any]]]:
    errors: List[str] = []
    core_records: List[Dict[str, Any]] = []
    bundle_records: List[Dict[str, Any]] = []

    for rel, exp_bytes, exp_sha in CORE_DELIVERABLES:
        p = root / rel
        if not p.is_file():
            errors.append(f"Missing core deliverable: {rel}")
            continue
        actual_bytes, actual_sha = sha256_file(p)
        core_records.append(
            {
                "path": rel,
                "bytes": actual_bytes,
                "sha256": actual_sha,
            }
        )
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            errors.append(
                f"Core digest mismatch on {rel}: disk=({actual_bytes}, {actual_sha}) "
                f"vs expected=({exp_bytes}, {exp_sha})"
            )

    # Cross-check Browning eLife 2021 manifest CSV hashes
    browning_manifest_path = root / "data/browning_elife2021/manifest.json"
    browning_checked = 0
    if browning_manifest_path.is_file():
        try:
            bm = strict_json_load(browning_manifest_path)
            for fname, meta in bm.get("files", {}).items():
                csv_p = root / "data/browning_elife2021" / fname
                if not csv_p.is_file():
                    errors.append(f"Missing Browning CSV from manifest: {fname}")
                    continue
                b_sz, b_sha = sha256_file(csv_p)
                browning_checked += 1
                if b_sz != meta.get("bytes") or b_sha != meta.get("sha256"):
                    errors.append(f"Browning manifest mismatch on {fname}")
        except Exception as exc:
            errors.append(f"Failed cross-checking browning manifest: {exc}")

    # Cross-check wetlab_extra/data_real manifest CSV hashes
    wetlab_manifest_path = root / "wetlab_extra/data_real/manifest.json"
    wetlab_checked = 0
    if wetlab_manifest_path.is_file():
        try:
            wm = strict_json_load(wetlab_manifest_path)
            for rel_csv, meta in wm.get("files", {}).items():
                csv_p = root / "wetlab_extra/data_real" / rel_csv
                if not csv_p.is_file():
                    errors.append(f"Missing wetlab_extra CSV from manifest: {rel_csv}")
                    continue
                w_sz, w_sha = sha256_file(csv_p)
                wetlab_checked += 1
                if w_sz != meta.get("bytes") or w_sha != meta.get("sha256"):
                    errors.append(f"wetlab_extra manifest mismatch on {rel_csv}")
        except Exception as exc:
            errors.append(f"Failed cross-checking wetlab_extra manifest: {exc}")

    # Cross-check demo_web/weights_m3_578.json fp32 weights SHA-256
    weights_path = root / "demo_web/weights_m3_578.json"
    if weights_path.is_file():
        try:
            wj = strict_json_load(weights_path)
            if wj.get("n_params") != 578:
                errors.append(f"weights_m3_578.json n_params={wj.get('n_params')} != 578")
            if wj.get("fp32_bytes") != 2312:
                errors.append(f"weights_m3_578.json fp32_bytes={wj.get('fp32_bytes')} != 2312")
            if wj.get("sha256_fp32_weights") != EXPECTED_WEIGHTS_FP32_SHA256:
                errors.append(
                    f"weights_m3_578.json sha256_fp32_weights mismatch: {wj.get('sha256_fp32_weights')}"
                )
            sd = wj.get("state_dict", {})

            def _iter_floats(node: Any):
                if isinstance(node, list):
                    for item in node:
                        yield from _iter_floats(item)
                else:
                    yield float(node)

            buf = bytearray()
            count = 0
            for k in sorted(sd.keys()):
                for val in _iter_floats(sd[k]):
                    buf.extend(struct.pack("<f", val))
                    count += 1
            computed_sha = hashlib.sha256(buf).hexdigest()
            if count != 578 or len(buf) != 2312 or computed_sha != EXPECTED_WEIGHTS_FP32_SHA256:
                errors.append(
                    f"weights_m3_578.json packed <f4 check failed: "
                    f"count={count}, bytes={len(buf)}, sha256={computed_sha}"
                )
        except Exception as exc:
            errors.append(f"Failed verifying weights_m3_578.json: {exc}")

    # Hash sibling release_bundle files (existing at check time)
    for rel in RELEASE_BUNDLE_SIBLING_FILES:
        p = root / rel
        if p.is_file():
            sz, dig = sha256_file(p)
            bundle_records.append({"path": rel, "bytes": sz, "sha256": dig})
        elif check_only:
            errors.append(f"Missing release_bundle file in --check-only: {rel}")

    if check_only:
        manifest_path = root / "release_bundle/RELEASE_AUDIT_MANIFEST.json"
        if not manifest_path.is_file():
            errors.append("Missing release_bundle/RELEASE_AUDIT_MANIFEST.json in --check-only mode")
        else:
            try:
                manifest = strict_json_load(manifest_path)
                recorded_core = {
                    item["path"]: (item["bytes"], item["sha256"])
                    for item in manifest.get("core_deliverables", [])
                }
                recorded_bundle = {
                    item["path"]: (item["bytes"], item["sha256"])
                    for item in manifest.get("release_bundle_files", [])
                }
                if len(recorded_core) != len(CORE_DELIVERABLES):
                    errors.append(
                        f"Manifest core_deliverables count {len(recorded_core)} != {len(CORE_DELIVERABLES)}"
                    )
                for rec in core_records:
                    exp = recorded_core.get(rec["path"])
                    if exp != (rec["bytes"], rec["sha256"]):
                        errors.append(f"Manifest core parity mismatch on {rec['path']}")
                if len(recorded_bundle) != len(RELEASE_BUNDLE_SIBLING_FILES):
                    errors.append(
                        f"Manifest release_bundle_files count {len(recorded_bundle)} != {len(RELEASE_BUNDLE_SIBLING_FILES)}"
                    )
                for rec in bundle_records:
                    exp = recorded_bundle.get(rec["path"])
                    if exp != (rec["bytes"], rec["sha256"]):
                        errors.append(f"Manifest bundle parity mismatch on {rec['path']}")
            except Exception as exc:
                errors.append(f"Failed verifying RELEASE_AUDIT_MANIFEST.json parity: {exc}")

    passed = len(errors) == 0
    summary = (
        f"Verified {len(core_records)}/{len(CORE_DELIVERABLES)} core SHA-256 digests, "
        f"{browning_checked} Browning CSVs, {wetlab_checked} PC-3 scratch CSVs, "
        f"weights_m3_578.json (<f4 578 params / 2,312 B), and {len(bundle_records)} sibling bundle files."
        if passed
        else f"SHA-256 / manifest verification failed ({len(errors)} issue(s))."
    )
    return (
        GateResult(3, "Core Deliverable SHA-256 & Cross-Check Gate", passed, summary, errors),
        core_records,
        bundle_records,
    )


def run_gate_4_json_finiteness(root: Path, include_manifest: bool) -> GateResult:
    patterns = [
        "results/*.json",
        "data/**/*.json",
        "demo_web/*.json",
        "immune_tme_demo/*.json",
        "wetlab_extra/**/*.json",
        "formal_lean4/*.json",
    ]
    json_files: Dict[str, Path] = {}
    for pat in patterns:
        for p in root.glob(pat):
            if p.is_file():
                json_files[p.relative_to(root).as_posix()] = p

    zenodo_p = root / "release_bundle/zenodo_metadata.json"
    if zenodo_p.is_file():
        json_files["release_bundle/zenodo_metadata.json"] = zenodo_p
    else:
        return GateResult(
            4,
            "Strict JSON Finiteness Gate",
            False,
            "Missing release_bundle/zenodo_metadata.json.",
            ["Missing release_bundle/zenodo_metadata.json"],
        )

    if include_manifest:
        man_p = root / "release_bundle/RELEASE_AUDIT_MANIFEST.json"
        if man_p.is_file():
            json_files["release_bundle/RELEASE_AUDIT_MANIFEST.json"] = man_p
        else:
            return GateResult(
                4,
                "Strict JSON Finiteness Gate",
                False,
                "Missing release_bundle/RELEASE_AUDIT_MANIFEST.json.",
                ["Missing release_bundle/RELEASE_AUDIT_MANIFEST.json"],
            )

    errors: List[str] = []
    for rel in sorted(json_files):
        try:
            strict_json_load(json_files[rel])
        except Exception as exc:
            errors.append(f"{rel}: {exc}")

    passed = len(errors) == 0
    summary = (
        f"Verified {len(json_files)} core & release JSON files strictly finite (0 NaN/Infinity)."
        if passed
        else f"Strict JSON finiteness check failed ({len(errors)} issue(s))."
    )
    return GateResult(4, "Strict JSON Finiteness Gate", passed, summary, errors)


def run_gate_5_and_6_and_advisory(
    root: Path,
    all_text_files: Sequence[Path],
    exclude_paths: Optional[set[str]] = None,
) -> Tuple[GateResult, GateResult, Dict[str, Any]]:
    secret_errors: List[str] = []
    core_path_errors: List[str] = []
    advisory_path_hits: List[Dict[str, Any]] = []
    ps1_advisory_hits: List[Dict[str, Any]] = []
    gen_report_advisory_hits: List[Dict[str, Any]] = []
    scanned_count = 0
    excluded = exclude_paths or set()

    for p in all_text_files:
        rel = p.relative_to(root).as_posix()
        if rel in excluded:
            continue
        top = rel.split("/")[0]
        scanned_count += 1
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            secret_errors.append(f"{rel}: failed reading file ({exc})")
            continue

        lines = text.splitlines()
        line_hits: Dict[int, Tuple[bool, bool, str]] = {}

        for lineno, line in enumerate(lines, 1):
            for tag, pat in SECRET_PATTERNS:
                if pat.search(line):
                    secret_errors.append(f"{rel}:{lineno} matched secret pattern [{tag}]")

            has_user = bool(USER_ID_RE.search(line))
            has_win = bool(WIN_DRIVE_PATH_RE.search(line))
            if has_user or has_win:
                redacted = redact_sensitive_text(line.strip())
                if len(redacted) > 160:
                    redacted = redacted[:157] + "..."
                line_hits[lineno] = (has_win, has_user, redacted)

        # Challenger Probe 7A: For .json files, inspect decoded \uXXXX string values recursively
        if p.suffix.lower() == ".json":
            try:
                parsed = json.loads(text)
            except Exception:
                parsed = None
            if parsed is not None:
                for json_loc, val in _iter_json_strings(parsed):
                    for tag, pat in SECRET_PATTERNS:
                        if pat.search(val):
                            ln = _find_json_line(lines, json_loc, val)
                            msg = f"{rel}:{ln} ({json_loc}) matched secret pattern [{tag}]"
                            if msg not in secret_errors:
                                secret_errors.append(msg)
                    j_user = bool(USER_ID_RE.search(val))
                    j_win = bool(WIN_DRIVE_PATH_RE.search(val))
                    if j_user or j_win:
                        ln = _find_json_line(lines, json_loc, val)
                        j_red = redact_sensitive_text(val.strip())
                        if len(j_red) > 160:
                            j_red = j_red[:157] + "..."
                        if ln in line_hits:
                            prev_win, prev_user, _ = line_hits[ln]
                            line_hits[ln] = (
                                prev_win or j_win,
                                prev_user or j_user,
                                f"{json_loc}: {j_red}"[:160],
                            )
                        else:
                            line_hits[ln] = (j_win, j_user, f"{json_loc}: {j_red}"[:160])

        for lineno in sorted(line_hits):
            has_win, has_user, redacted = line_hits[lineno]
            tags: List[str] = []
            if has_win:
                tags.append("win_drive_path")
            if has_user:
                tags.append("local_user_id")
            tag_str = ",".join(tags)

            if rel in WINDOWS_TOOLCHAIN_PS1_ADVISORY:
                if has_user:
                    core_path_errors.append(
                        f"{rel}:{lineno} personal identifier detected: {redacted}"
                    )
                if has_win:
                    ps1_advisory_hits.append(
                        {
                            "path": rel,
                            "line": lineno,
                            "tag": "windows_toolchain_ps1_default",
                            "redacted_excerpt": redacted,
                        }
                    )
            elif rel in GENERATED_REPORT_ADVISORY:
                gen_report_advisory_hits.append(
                    {
                        "path": rel,
                        "line": lineno,
                        "tag": tag_str,
                        "redacted_excerpt": redacted,
                    }
                )
            elif top in CORE_PATH_SCAN_DIRS or rel in CORE_ROOT_FILES:
                core_path_errors.append(
                    f"{rel}:{lineno} [{tag_str}]: {redacted}"
                )
            else:
                advisory_path_hits.append(
                    {
                        "path": rel,
                        "line": lineno,
                        "tag": tag_str,
                        "redacted_excerpt": redacted,
                    }
                )

    gate5 = GateResult(
        5,
        "Secret / Token / Credential Leak Gate",
        len(secret_errors) == 0,
        (
            f"Scanned {scanned_count} non-binary workspace files across tracked & untracked trees: 0 credential leaks."
            if not secret_errors
            else f"Detected {len(secret_errors)} potential secret/credential leak(s)."
        ),
        secret_errors,
    )

    gate6 = GateResult(
        6,
        "Core-Tree Hardcoded Windows / Local-User Path Gate",
        len(core_path_errors) == 0,
        (
            f"Scanned core directories & release_bundle/ ({scanned_count} workspace files inspected, "
            f"including JSON decoded \\uXXXX strings): 0 core runtime/code/test/web/Lean4/release_bundle hardcoded paths or local user IDs "
            f"({len(ps1_advisory_hits)} Windows-only .ps1 toolchain defaults & {len(gen_report_advisory_hits)} generated extended report entries logged in Advisory Hygiene)."
            if not core_path_errors
            else f"Detected {len(core_path_errors)} hardcoded Windows/local-user path violation(s) in core tree."
        ),
        core_path_errors,
    )

    # Advisory JSON check on theory_teamwork/scripts_t*/**/*.json
    advisory_nonfinite_jsons: List[Dict[str, str]] = []
    for p in sorted(root.glob("theory_teamwork/scripts_t*/**/*.json")):
        if not p.is_file():
            continue
        try:
            strict_json_load(p)
        except Exception as exc:
            advisory_nonfinite_jsons.append(
                {
                    "path": p.relative_to(root).as_posix(),
                    "issue": redact_sensitive_text(str(exc)),
                }
            )

    advisory = {
        "windows_paths_in_auxiliary_dirs": advisory_path_hits,
        "windows_toolchain_ps1_defaults": ps1_advisory_hits,
        "generated_reports_extended": gen_report_advisory_hits,
        "non_finite_jsons_in_theory_teamwork": advisory_nonfinite_jsons,
    }
    return gate5, gate6, advisory


def _validate_citation_cff(path: Path) -> List[str]:
    errs: List[str] = []
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errs.append("CITATION.cff: UTF-8 BOM detected")
        return errs
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        errs.append(f"CITATION.cff: invalid UTF-8 ({exc})")
        return errs

    lines = text.splitlines()
    for idx, line in enumerate(lines, 1):
        if "\t" in line:
            errs.append(f"CITATION.cff:{idx}: tab character detected in YAML")

    required_patterns = [
        ("cff-version: 1.2.0", r"(?m)^cff-version:\s*[\"']?1\.2\.0[\"']?\s*$"),
        ("type: software", r"(?m)^type:\s*[\"']?software[\"']?\s*$"),
        ("title", r"(?m)^title:\s*.+$"),
        ('version: "1.0.0"', r"(?m)^version:\s*[\"']?1\.0\.0[\"']?\s*$"),
        ('date-released: "2026-12-26"', r"(?m)^date-released:\s*[\"']?2026-12-26[\"']?\s*$"),
        ("license: MIT", r"(?m)^license:\s*[\"']?MIT[\"']?\s*$"),
        ("authors family-names: Li", r"(?m)^\s*-?\s*family-names:\s*[\"']?Li[\"']?\s*$"),
        ("authors given-names: Zexu", r"(?m)^\s*given-names:\s*[\"']?Zexu[\"']?\s*$"),
        ("University of Leeds", r"University of Leeds"),
    ]
    for label, pat in required_patterns:
        if not re.search(pat, text):
            errs.append(f"CITATION.cff: missing or mismatched {label}")

    # Extract references block and validate CFF v1.2.0 structure without PyYAML
    ref_match = re.search(r"(?ms)^references:\s*\n(.*)\Z", text)
    if not ref_match:
        errs.append("CITATION.cff: missing references: block")
        return errs

    ref_block = ref_match.group(1)
    # Split top-level list items inside references: (`  - type: ...` or `- type: ...`)
    entries = re.split(r"(?m)^(?=\s{0,2}-\s+\S)", ref_block.strip())
    entries = [e for e in entries if e.strip()]
    if len(entries) < 5:
        errs.append(f"CITATION.cff: expected >= 5 reference entries, found {len(entries)}")

    for idx, entry in enumerate(entries, 1):
        if not re.search(r"(?m)^\s*-\s*type:\s*(article|software|report)\b", entry):
            errs.append(f"CITATION.cff reference #{idx}: missing valid type (article/software/report)")
        if not re.search(r"(?m)^\s+title:\s*.+$", entry):
            errs.append(f"CITATION.cff reference #{idx}: missing title")
        if not re.search(r"(?m)^\s+authors:\s*$", entry) or not re.search(
            r"(?m)^\s+-\s*family-names:\s*.+$", entry
        ):
            errs.append(
                f"CITATION.cff reference #{idx}: authors must be structured entity dicts with family-names"
            )
        if re.search(r"(?m)^\s+pages:\s*", entry):
            errs.append(f"CITATION.cff reference #{idx}: forbidden BibTeX key 'pages:'")
        doi_m = re.search(r"(?m)^\s+doi:\s*(.+)$", entry)
        if doi_m and "doi.org/" in doi_m.group(1):
            errs.append(f"CITATION.cff reference #{idx}: doi must be bare DOI without URL prefix")

    return errs


def _validate_zenodo_metadata(path: Path) -> List[str]:
    errs: List[str] = []
    try:
        data = strict_json_load(path)
    except Exception as exc:
        return [f"zenodo_metadata.json: {exc}"]

    if not isinstance(data, dict) or not isinstance(data.get("metadata"), dict):
        return ["zenodo_metadata.json: top-level object must contain 'metadata' dict"]

    meta = data["metadata"]
    for key in ["title", "upload_type", "publication_date", "version", "license", "creators", "description", "keywords", "related_identifiers"]:
        if key not in meta:
            errs.append(f"zenodo_metadata.json: missing metadata.{key}")

    if meta.get("upload_type") != "software":
        errs.append(f"zenodo_metadata.json: metadata.upload_type={meta.get('upload_type')} != 'software'")
    if meta.get("publication_date") != "2026-12-26":
        errs.append(f"zenodo_metadata.json: metadata.publication_date={meta.get('publication_date')} != '2026-12-26'")
    if meta.get("version") != "1.0.0":
        errs.append(f"zenodo_metadata.json: metadata.version={meta.get('version')} != '1.0.0'")
    if meta.get("license") != "mit":
        errs.append(f"zenodo_metadata.json: metadata.license={meta.get('license')} != 'mit'")
    if meta.get("prereserve_doi") is not True:
        errs.append("zenodo_metadata.json: metadata.prereserve_doi must be true")

    creators = meta.get("creators")
    if not isinstance(creators, list) or not creators:
        errs.append("zenodo_metadata.json: metadata.creators must be a non-empty list")
    else:
        c0 = creators[0]
        if not isinstance(c0, dict) or "Li" not in str(c0.get("name", "")) or "Leeds" not in str(c0.get("affiliation", "")):
            errs.append("zenodo_metadata.json: creators[0] must reference Li, Zexu and University of Leeds")

    rel_ids = meta.get("related_identifiers")
    if not isinstance(rel_ids, list) or not rel_ids:
        errs.append("zenodo_metadata.json: metadata.related_identifiers must be a non-empty list")
    else:
        for idx, item in enumerate(rel_ids, 1):
            if not isinstance(item, dict):
                errs.append(f"zenodo_metadata.json: related_identifiers[{idx}] must be an object")
                continue
            for rk in ("identifier", "relation", "scheme"):
                if not item.get(rk):
                    errs.append(f"zenodo_metadata.json: related_identifiers[{idx}] missing {rk}")
            if item.get("relation") in {"isSupplementedBy", "isContinuedBy"}:
                errs.append(
                    f"zenodo_metadata.json: related_identifiers[{idx}] uses reversed relation '{item.get('relation')}'"
                )

    return errs


def _validate_ci_yml(path: Path) -> List[str]:
    errs: List[str] = []
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errs.append("ci.yml: UTF-8 BOM detected")
        return errs
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        errs.append(f"ci.yml: invalid UTF-8 ({exc})")
        return errs

    for idx, line in enumerate(text.splitlines(), 1):
        if "\t" in line:
            errs.append(f"ci.yml:{idx}: tab character detected in YAML")

    required_tokens = [
        "pytest",
        "tan-tissue verify",
        "test_web_equivalence.py",
        "qa_paper.py --skip-compile",
        "audit_release_integrity.py --check-only",
        "actions/setup-node",
        "NUMBA_THREADING_LAYER",
        "formal_lean4",
        "sorry",
        "axiom",
    ]
    for tok in required_tokens:
        if tok not in text:
            errs.append(f"ci.yml: missing required CI directive/check '{tok}'")

    if "--no-deps" in text:
        errs.append("ci.yml: forbidden '--no-deps' flag found in CI workflow")

    return errs


def run_gate_7_schemas(root: Path) -> GateResult:
    errors: List[str] = []
    cff_p = root / "release_bundle/CITATION.cff"
    zen_p = root / "release_bundle/zenodo_metadata.json"
    ci_p = root / "release_bundle/ci.yml"

    if cff_p.is_file():
        errors.extend(_validate_citation_cff(cff_p))
    else:
        errors.append("Missing release_bundle/CITATION.cff")

    if zen_p.is_file():
        errors.extend(_validate_zenodo_metadata(zen_p))
    else:
        errors.append("Missing release_bundle/zenodo_metadata.json")

    if ci_p.is_file():
        errors.extend(_validate_ci_yml(ci_p))
    else:
        errors.append("Missing release_bundle/ci.yml")

    passed = len(errors) == 0
    summary = (
        "Validated CITATION.cff (CFF v1.2.0), zenodo_metadata.json (REST v1 payload), "
        "and ci.yml (GitHub Actions CI workflow) via pure-stdlib schema checks."
        if passed
        else f"Governance metadata schema check failed ({len(errors)} issue(s))."
    )
    return GateResult(7, "Release Governance Metadata Schema Gate", passed, summary, errors)


def collect_git_summary(root: Path) -> Dict[str, Any]:
    def _run_git(args: List[str]) -> Optional[List[str]]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode != 0:
                return None
            return [ln for ln in proc.stdout.splitlines() if ln.strip()]
        except Exception:
            return None

    tracked = _run_git(["ls-files"])
    untracked = _run_git(["ls-files", "--others", "--exclude-standard"])
    ignored = _run_git(["ls-files", "--others", "--ignored", "--exclude-standard"])
    status = _run_git(["status", "--porcelain"])

    if tracked is None:
        return {"git_available": False}

    modified = [ln[3:] for ln in (status or []) if ln[:2] in (" M", "M ", "MM")]
    untracked_tops: Dict[str, int] = {}
    for item in untracked or []:
        top = item.split("/")[0]
        untracked_tops[top] = untracked_tops.get(top, 0) + 1

    paper_aux = [
        p.relative_to(root).as_posix()
        for p in (root / "paper").glob("*")
        if p.is_file() and p.suffix.lower() in {".aux", ".bbl", ".blg", ".log", ".out"}
    ]

    return {
        "git_available": True,
        "tracked_count": len(tracked),
        "modified_tracked_count": len(modified),
        "modified_tracked_files": sorted(modified),
        "untracked_unignored_count": len(untracked or []),
        "untracked_by_top_level": dict(sorted(untracked_tops.items())),
        "ignored_count": len(ignored or []),
        "paper_latex_aux_files": sorted(paper_aux),
    }


def render_checklist_markdown(
    timestamp_utc: str,
    gates: Sequence[GateResult],
    core_records: Sequence[Dict[str, Any]],
    bundle_records: Sequence[Dict[str, Any]],
    advisory: Dict[str, Any],
    git_summary: Dict[str, Any],
) -> str:
    all_passed = all(g.passed for g in gates)
    status_badge = "PASS (ALL 7 HARD GATES PASSED)" if all_passed else "FAIL"

    aux_hits = advisory.get("windows_paths_in_auxiliary_dirs", [])
    ps1_hits = advisory.get("windows_toolchain_ps1_defaults", [])
    gen_ext_hits = advisory.get("generated_reports_extended", [])
    nonfinite_tt = advisory.get("non_finite_jsons_in_theory_teamwork", [])

    aux_by_file: Dict[str, int] = {}
    for item in aux_hits:
        aux_by_file[item["path"]] = aux_by_file.get(item["path"], 0) + 1
    gen_ext_by_file: Dict[str, int] = {}
    for item in gen_ext_hits:
        gen_ext_by_file[item["path"]] = gen_ext_by_file.get(item["path"], 0) + 1

    lines: List[str] = [
        "# TAN-Cell (`tan-tissue-micro`) Open-Source Release v1.0.0 Audit Checklist",
        "",
        f"- **Audit Timestamp (UTC):** `{timestamp_utc}`",
        f"- **Package / CLI Version:** `tan-tissue` `v0.2.0` (`pyproject.toml`)",
        f"- **Release Archive Version:** `v1.0.0` (`2026-12-26`)",
        f"- **Overall Verdict:** **{status_badge}**",
        "",
        "## 1. Hard Integrity Gates Summary",
        "",
        "| Gate | Check | Status | Summary |",
        "|---:|---|---|---|",
    ]
    for g in gates:
        st = "PASS" if g.passed else "FAIL"
        lines.append(f"| {g.gate_id} | {g.name} | **{st}** | {g.summary} |")

    lines.extend(
        [
            "",
            "## 2. Release Bundle Deliverables (`release_bundle/`)",
            "",
            "| File | Bytes | SHA-256 |",
            "|---|---:|---|",
        ]
    )
    for rec in bundle_records:
        if rec["path"] == "release_bundle/RELEASE_CHECKLIST.md":
            continue
        lines.append(f"| `{rec['path']}` | {rec['bytes']:,} | `{rec['sha256']}` |")
    lines.append(
        "| `release_bundle/RELEASE_CHECKLIST.md` | *(generated first)* | *(exact SHA-256 recorded in `RELEASE_AUDIT_MANIFEST.json`)* |"
    )
    lines.append(
        "| `release_bundle/RELEASE_AUDIT_MANIFEST.json` | *(generated second)* | *(self-excluded from manifest hash cycle)* |"
    )

    lines.extend(
        [
            "",
            "## 3. Core Deliverable Cryptographic Verification (48 Tracked Artifacts)",
            "",
            f"- Verified **{len(core_records)} / {len(CORE_DELIVERABLES)}** core artifacts against `SPEC.md` §2.4 byte counts & SHA-256 digests.",
            "- Cross-checked `data/browning_elife2021/manifest.json` (3 CSVs), `wetlab_extra/data_real/manifest.json` (27 PC-3 scratch CSVs), and `demo_web/weights_m3_578.json` (`578` parameters / `2,312` FP32 `<f4` bytes / SHA-256 `8b37d276ba24d332138112da109b8d5812005ccace95548f2ae67f25e81ee343`).",
            "",
            "## 4. Advisory Hygiene Report (Non-Failing, Redacted)",
            "",
            "### 4.1 Non-Finite JSON Constants in Historical Theory Scripts",
            "",
        ]
    )
    if nonfinite_tt:
        for item in nonfinite_tt:
            lines.append(f"- `{item['path']}`: `{item['issue']}` (read-only research artifact; excluded from core release JSON gate).")
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "### 4.2 Redacted Windows Path Mentions in Auxiliary / Historical Trees & Generated Reports",
            "",
            f"- Total redacted matches in generated extended experiment reports (`experiments_extended/EXTENDED_REPORT.md`, `experiments_extended/results_extended.json`): **{len(gen_ext_hits)}** across **{len(gen_ext_by_file)}** files (**High-Priority Pre-Push Cleanup**).",
            f"- Total redacted matches in auxiliary trees (`paper/`, `theory_teamwork/`, `wave2_pipeline/`, `results/`): **{len(aux_hits)}** across **{len(aux_by_file)}** files.",
            f"- Total redacted Windows-only `.ps1` toolchain defaults (`formal_lean4/verify_all_lean.ps1`): **{len(ps1_hits)}** (0 personal identifiers, 0 secrets).",
            "",
            "| Relative File | Redacted Match Count | Classification |",
            "|---|---:|---|",
        ]
    )
    for fpath, cnt in sorted(gen_ext_by_file.items()):
        lines.append(f"| `{fpath}` | {cnt} | Auto-generated read-only experiment report (absolute checkpoint path — sanitize/re-run before push) |")
    for item_path in sorted({x["path"] for x in ps1_hits}):
        cnt = sum(1 for x in ps1_hits if x["path"] == item_path)
        lines.append(f"| `{item_path}` | {cnt} | Windows-only local Lean4 verification helper |")
    for fpath, cnt in sorted(aux_by_file.items()):
        lines.append(f"| `{fpath}` | {cnt} | Auxiliary / historical research artifact |")

    lines.extend(
        [
            "",
            "## 5. Git Workspace & Pre-Push Hygiene Recommendations",
            "",
        ]
    )
    if git_summary.get("git_available"):
        lines.extend(
            [
                f"- Tracked files: **{git_summary['tracked_count']}** (modified: **{git_summary['modified_tracked_count']}**)",
                f"- Untracked non-ignored files: **{git_summary['untracked_unignored_count']}**",
                f"- Git-ignored files: **{git_summary['ignored_count']}**",
                "",
                "Before running `git push` or cutting the public v1.0.0 tag, review the following items:",
                "",
                "- [ ] **[HIGH-PRIORITY PRE-PUSH ACTION ITEM]** Re-run `python experiments_extended/run_all_extended.py` or sanitize `experiments_extended/EXTENDED_REPORT.md` and `experiments_extended/results_extended.json` with a relative checkpoint path (`results/checkpoints/step1_M3_best.pt`) so no local absolute path or local user escape remains in generated experiment reports before `git push`.",
                "- [ ] Decide whether historical agent logs/prompts (`theory_teamwork/logs/`, `theory_teamwork/prompts/`, `wave2_pipeline/logs/`, `wave2_pipeline/prompts/`) should be committed for archival transparency or added to `.gitignore`.",
                f"- [ ] Clean or `.gitignore` compiled LaTeX auxiliary files in `paper/` ({len(git_summary.get('paper_latex_aux_files', []))} files currently present: `{', '.join(git_summary.get('paper_latex_aux_files', []))}`).",
                "- [ ] Copy `release_bundle/CITATION.cff` to repo root `CITATION.cff` and `release_bundle/ci.yml` to `.github/workflows/ci.yml` when ready to activate GitHub citation & CI.",
                "- [ ] Run `python -m pytest tests/ -v`, `tan-tissue verify`, `python demo_web/test_web_equivalence.py`, `python paper/qa_paper.py --skip-compile`, and `python release_bundle/audit_release_integrity.py --check-only` on a clean checkout.",
                "- [ ] Upload repository snapshot + `release_bundle/zenodo_metadata.json` to Zenodo (`license: mit` in REST API / `license_id: mit` in `zenodo-mcp`) and verify reserved DOI.",
            ]
        )
    else:
        lines.extend(
            [
                "- `git` CLI unavailable in this environment; verify tracked/untracked status manually before pushing.",
                "- [ ] **[HIGH-PRIORITY PRE-PUSH ACTION ITEM]** Re-run or sanitize `experiments_extended/EXTENDED_REPORT.md` and `experiments_extended/results_extended.json` with relative checkpoint paths before `git push`.",
            ]
        )

    lines.append("")
    content = "\n".join(lines)
    # Final self-contamination guard before returning
    return redact_sensitive_text(content)


def build_manifest_payload(
    timestamp_utc: str,
    gates: Sequence[GateResult],
    core_records: Sequence[Dict[str, Any]],
    bundle_records: Sequence[Dict[str, Any]],
    advisory: Dict[str, Any],
    git_summary: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "release_version": "1.0.0",
        "package_version": "0.2.0",
        "generated_at_utc": timestamp_utc,
        "overall_passed": all(g.passed for g in gates),
        "hard_gates": [asdict(g) for g in gates],
        "core_deliverables_count": len(core_records),
        "core_deliverables": list(core_records),
        "release_bundle_files_count": len(bundle_records),
        "release_bundle_files": list(bundle_records),
        "advisory_hygiene": {
            "windows_paths_auxiliary_count": len(
                advisory.get("windows_paths_in_auxiliary_dirs", [])
            ),
            "windows_paths_auxiliary": advisory.get(
                "windows_paths_in_auxiliary_dirs", []
            ),
            "windows_toolchain_ps1_defaults_count": len(
                advisory.get("windows_toolchain_ps1_defaults", [])
            ),
            "windows_toolchain_ps1_defaults": advisory.get(
                "windows_toolchain_ps1_defaults", []
            ),
            "generated_reports_extended_count": len(
                advisory.get("generated_reports_extended", [])
            ),
            "generated_reports_extended": advisory.get(
                "generated_reports_extended", []
            ),
            "non_finite_jsons_in_theory_teamwork": advisory.get(
                "non_finite_jsons_in_theory_teamwork", []
            ),
        },
        "git_summary": git_summary,
    }


def self_check_generated_bundle(root: Path) -> List[str]:
    """Verify all 8 files in release_bundle/ exist, are non-empty, and have zero self-contamination."""
    errs: List[str] = []
    for rel in RELEASE_BUNDLE_ALL_8:
        p = root / rel
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"Post-generation check: missing or empty {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="strict")
        if p.suffix.lower() == ".json":
            try:
                parsed = strict_json_load(p)
                for json_loc, val in _iter_json_strings(parsed):
                    for tag, pat in SECRET_PATTERNS:
                        if pat.search(val):
                            errs.append(f"Post-generation secret hit in {rel} ({json_loc}) [{tag}]")
                    if USER_ID_RE.search(val):
                        errs.append(f"Post-generation local user ID hit in {rel} ({json_loc})")
                    if WIN_DRIVE_PATH_RE.search(val):
                        errs.append(f"Post-generation Windows drive path hit in {rel} ({json_loc})")
            except Exception as exc:
                errs.append(f"Post-generation strict JSON check failed on {rel}: {exc}")
        for lineno, line in enumerate(text.splitlines(), 1):
            for tag, pat in SECRET_PATTERNS:
                if pat.search(line):
                    errs.append(f"Post-generation secret hit in {rel}:{lineno} [{tag}]")
            if USER_ID_RE.search(line):
                errs.append(f"Post-generation local user ID hit in {rel}:{lineno}")
            if WIN_DRIVE_PATH_RE.search(line):
                errs.append(f"Post-generation Windows drive path hit in {rel}:{lineno}")
    return errs


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="TAN-Cell (tan-tissue-micro) Open-Source Release Integrity Auditor"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing manifest, checklist, and all 7 hard gates without rewriting files.",
    )
    args = parser.parse_args(argv)

    if not (REPO_ROOT / "pyproject.toml").is_file() or BUNDLE_DIR.name != "release_bundle":
        print(
            "[FAIL] audit_release_integrity.py must reside inside <repo_root>/release_bundle/",
            file=sys.stderr,
        )
        return 1

    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    g1 = run_gate_1_existence(REPO_ROOT, require_all_8_bundle=args.check_only)
    g2 = run_gate_2_lean4(REPO_ROOT)
    g3, core_records, bundle_records = run_gate_3_hashes(
        REPO_ROOT, check_only=args.check_only
    )
    g4 = run_gate_4_json_finiteness(REPO_ROOT, include_manifest=args.check_only)
    all_text_files = discover_non_binary_files(REPO_ROOT)
    exclude_for_precheck = (
        set()
        if args.check_only
        else {
            "release_bundle/RELEASE_CHECKLIST.md",
            "release_bundle/RELEASE_AUDIT_MANIFEST.json",
        }
    )
    g5, g6, advisory = run_gate_5_and_6_and_advisory(
        REPO_ROOT, all_text_files, exclude_paths=exclude_for_precheck
    )
    g7 = run_gate_7_schemas(REPO_ROOT)

    gates = [g1, g2, g3, g4, g5, g6, g7]

    for g in gates:
        tag = "PASS" if g.passed else "FAIL"
        print(f"[{tag}] Gate {g.gate_id} ({g.name}): {g.summary}")
        for d in g.details[:20]:
            print(f"       - {d}")
        if len(g.details) > 20:
            print(f"       ... and {len(g.details) - 20} more issue(s)")

    if not all(g.passed for g in gates):
        print("[FAIL] Release integrity audit failed.", file=sys.stderr)
        return 1

    if args.check_only:
        self_errs = self_check_generated_bundle(REPO_ROOT)
        if self_errs:
            for e in self_errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(
            "[PASS] --check-only completed: all 7 Hard Gates and 8/8 release_bundle files verified."
        )
        return 0

    git_summary = collect_git_summary(REPO_ROOT)

    # Step 3: Write RELEASE_CHECKLIST.md FIRST (lists 6 input hashes; checklist & manifest hashes avoid self-cycles)
    checklist_path = BUNDLE_DIR / "RELEASE_CHECKLIST.md"
    manifest_path = BUNDLE_DIR / "RELEASE_AUDIT_MANIFEST.json"

    prelim_bundle = [
        rec
        for rec in bundle_records
        if rec["path"] != "release_bundle/RELEASE_CHECKLIST.md"
    ]
    checklist_text = render_checklist_markdown(
        timestamp_utc, gates, core_records, prelim_bundle, advisory, git_summary
    )
    checklist_path.write_text(checklist_text, encoding="utf-8", newline="\n")

    # Step 4: Hash all 7 sibling release_bundle files (6 inputs + RELEASE_CHECKLIST.md) and write RELEASE_AUDIT_MANIFEST.json SECOND
    final_bundle_records: List[Dict[str, Any]] = []
    for rel in RELEASE_BUNDLE_SIBLING_FILES:
        p = REPO_ROOT / rel
        sz, dig = sha256_file(p)
        final_bundle_records.append({"path": rel, "bytes": sz, "sha256": dig})

    # Step 4: Write RELEASE_AUDIT_MANIFEST.json SECOND (allow_nan=False)
    manifest_payload = build_manifest_payload(
        timestamp_utc,
        gates,
        core_records,
        final_bundle_records,
        advisory,
        git_summary,
    )
    manifest_json = json.dumps(
        manifest_payload, indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    manifest_path.write_text(manifest_json, encoding="utf-8", newline="\n")

    # Step 5: Verify all 8 files inside release_bundle/ exist, are non-empty, and pass strict Gates 4-6
    self_errs = self_check_generated_bundle(REPO_ROOT)
    if self_errs:
        for e in self_errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(
        "[PASS] Generated RELEASE_CHECKLIST.md & RELEASE_AUDIT_MANIFEST.json and verified all 8/8 release_bundle files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
