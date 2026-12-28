#!/usr/bin/env python3
"""Programmatic Verification of Lean 4 Formal Verification Certificate & Disk Sources.

Audits:
  1. `formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json` schema and summary invariants
     (sorry_count == 0, admit_count == 0, custom_axiom_count == 0).
  2. Live byte-size and SHA-256 parity on disk for all certificate-pinned modules.
  3. Comment- and string-stripped UTF-8 no-BOM + zero sorry/admit/native_decide/custom-axiom
     audit across ALL `.lean` files dynamically discovered in `formal_lean4/`,
     transparently distinguishing certificate-certified modules from static-clean extensions.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _path in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean 4 `--` comments, nested `/- ... -/` block comments, and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def main() -> None:
    t0 = time.perf_counter()
    formal_dir = _REPO_ROOT / "formal_lean4"
    cert_path = formal_dir / "FORMAL_VERIFICATION_CERTIFICATE.json"
    assert cert_path.is_file(), "Missing formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json"

    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    for key in ("project", "lean_toolchain", "mathlib_rev", "verification_status", "summary", "modules"):
        assert key in cert, f"Certificate missing required key: {key!r}"

    summary = cert["summary"]
    total_cert_files = int(summary["total_files"])
    assert total_cert_files >= 15, f"Expected >= 15 certified files, got {total_cert_files}"
    assert summary["sorry_count"] == 0, f"Certificate sorry_count={summary['sorry_count']}"
    assert summary["admit_count"] == 0, f"Certificate admit_count={summary['admit_count']}"
    assert summary["native_decide_count"] == 0, f"Certificate native_decide_count={summary['native_decide_count']}"
    assert summary["custom_axiom_count"] == 0, f"Certificate custom_axiom_count={summary['custom_axiom_count']}"

    cert_modules = cert["modules"]
    assert len(cert_modules) == total_cert_files, (
        f"Expected {total_cert_files} module entries, got {len(cert_modules)}"
    )
    cert_by_file: Dict[str, dict] = {m["file"]: m for m in cert_modules}

    # Verify live SHA-256 & byte size for all kernel-certified modules
    for mod in cert_modules:
        fname = mod["file"]
        fpath = formal_dir / fname
        assert fpath.is_file(), f"Missing certified module on disk: formal_lean4/{fname}"
        raw_bytes = fpath.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest().upper()
        assert len(raw_bytes) == int(mod["source_bytes"]), (
            f"Byte size mismatch for {fname}: disk={len(raw_bytes)} vs cert={mod['source_bytes']}"
        )
        assert sha256_hex == str(mod["sha256"]).upper(), (
            f"SHA-256 mismatch for {fname}: disk={sha256_hex} vs cert={mod['sha256']}"
        )

    # Audit ALL `.lean` files dynamically discovered on disk
    decl_re = re.compile(r"^(?:private\s+|protected\s+)?(theorem|lemma)\s+([A-Za-z0-9_'\.]+)", re.M)
    sorry_re = re.compile(r"\bsorry\b")
    admit_re = re.compile(r"\badmit\b")
    native_re = re.compile(r"\bnative_decide\b")
    axiom_re = re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\s+", re.M)

    disk_files = sorted(formal_dir.glob("*.lean"), key=lambda p: p.name)
    assert len(disk_files) >= len(cert_modules), (
        f"Expected at least {len(cert_modules)} .lean files in formal_lean4/, found {len(disk_files)}"
    )

    ordered_names = [m["file"] for m in cert_modules] + [
        p.name for p in disk_files if p.name not in cert_by_file
    ]

    total_decls = 0
    total_sorry = 0
    total_admit = 0
    total_native = 0
    total_axiom = 0
    certified_count = 0
    extension_count = 0

    print("=== TAN-Cell 04: Lean 4 Formal Verification Certificate Audit ===")
    print(f"Toolchain : {cert['lean_toolchain']} | Mathlib: {cert['mathlib_rev']}")
    print(f"Status    : {cert['verification_status']}")
    print(
        f"{'File':<38} {'Class':<18} {'Bytes':>7} {'Decls':>5} {'SHA256[:12]':<12}  Audit"
    )
    print("-" * 96)

    for fname in ordered_names:
        fpath = formal_dir / fname
        raw_bytes = fpath.read_bytes()
        assert not raw_bytes.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {fname}"
        text = raw_bytes.decode("utf-8")
        stripped = strip_lean_comments_and_strings(text)

        n_decls = len(decl_re.findall(stripped))
        n_sorry = len(sorry_re.findall(stripped))
        n_admit = len(admit_re.findall(stripped))
        n_native = len(native_re.findall(stripped))
        n_axiom = len(axiom_re.findall(stripped))

        assert n_sorry == 0, f"Found sorry in {fname}"
        assert n_admit == 0, f"Found admit in {fname}"
        assert n_native == 0, f"Found native_decide in {fname}"
        assert n_axiom == 0, f"Found custom axiom in {fname}"

        total_decls += n_decls
        total_sorry += n_sorry
        total_admit += n_admit
        total_native += n_native
        total_axiom += n_axiom

        sha_prefix = hashlib.sha256(raw_bytes).hexdigest().upper()[:12]
        if fname in cert_by_file:
            certified_count += 1
            cls_label = "kernel-certified"
        else:
            extension_count += 1
            cls_label = "disk-static-clean"

        print(
            f"{fname:<38} {cls_label:<18} {len(raw_bytes):>7} {n_decls:>5} {sha_prefix:<12}  "
            f"0 sorry / 0 admit / 0 axiom"
        )

    assert certified_count == len(cert_modules)
    assert extension_count == len(disk_files) - certified_count
    assert total_sorry == 0 and total_admit == 0 and total_native == 0 and total_axiom == 0

    elapsed = time.perf_counter() - t0
    source_mb = float(summary.get("total_source_bytes", 0)) / 1_000_000.0
    cloud_run = summary.get("cloud_kernel_run_id") or cert.get("cloud_ci_verification", {}).get("github_actions_run_id")
    declared_decls = int(summary.get("total_theorems_and_lemmas_declared", total_decls))
    print("-" * 96)
    print(
        f"Certificate : {certified_count}/{total_cert_files} cloud-kernel-certified modules "
        f"(SHA-256 & byte-size 100% matched, {source_mb:.2f} MB source, {declared_decls} declared decls"
        + (f", GitHub Actions Run {cloud_run})" if cloud_run else ")")
    )
    print(
        f"Disk audit  : {len(disk_files)}/{len(disk_files)} .lean files "
        f"({certified_count} certified + {extension_count} static-clean extension modules), "
        f"{total_decls} theorem/lemma decls scanned"
    )
    print(
        f"Hygiene     : 0 sorry (sorry_count={total_sorry}), admit_count={total_admit}, "
        f"native_decide={total_native}, custom_axiom={total_axiom} | elapsed={elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
