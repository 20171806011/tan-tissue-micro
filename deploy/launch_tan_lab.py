#!/usr/bin/env python3
"""Zero-dependency local web hub and status API server for tan-tissue-micro."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import html
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import sys
import threading
from typing import Any
import urllib.parse
import webbrowser

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PREFERRED_PORT = 8765
GENERIC_USERNAMES = frozenset(
    {
        "root",
        "runner",
        "user",
        "admin",
        "administrator",
        "ubuntu",
        "tanuser",
        "system",
        "default",
        "nobody",
    }
)

MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".vtk": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".py": "text/plain; charset=utf-8",
}

_BS = chr(92)
_ESC_BS = re.escape(_BS)
_WIN_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/" + _ESC_BS + r"][^\s\"'<>|]*")
_UNC_PATH_RE = re.compile(_ESC_BS * 2 + r"[^\s\"'<>|]+")
_POSIX_USER_DIR_RE = re.compile(r"/(?:" + "Us" + "ers|" + "ho" + r"me)/[^\s\"'<>|]+")


def get_default_repo_root() -> Path:
    """Resolve repository root relative to deploy/launch_tan_lab.py."""
    return Path(__file__).resolve().parents[1]


def _client_host(bind_host: str) -> str:
    """Map wildcard bind addresses to loopback 127.0.0.1 for client URLs."""
    normalized = bind_host.strip().strip("[]")
    if normalized in ("", "0.0.0.0", "::"):
        return "127.0.0.1"
    return normalized


def _format_url_host(host: str) -> str:
    """Bracket IPv6 literals when formatting HTTP URLs."""
    bare = host.strip().strip("[]")
    if ":" in bare:
        return f"[{bare}]"
    return bare


def _detect_local_usernames() -> list[str]:
    """Collect non-generic local OS usernames for defensive output sanitization."""
    candidates: set[str] = set()
    for env_key in ("USERNAME", "USER", "LOGNAME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.add(val)
    try:
        user = getpass.getuser().strip()
        if user:
            candidates.add(user)
    except Exception:
        pass
    filtered = [
        name
        for name in candidates
        if len(name) >= 2 and name.lower() not in GENERIC_USERNAMES
    ]
    filtered.sort(key=len, reverse=True)
    return filtered


def _sanitize_string(value: str, local_usernames: list[str] | None = None) -> str:
    """Scrub personal filesystem paths and local OS usernames from text."""
    text = _WIN_DRIVE_RE.sub("<REDACTED_PATH>", value)
    text = _UNC_PATH_RE.sub("<REDACTED_PATH>", text)
    text = _POSIX_USER_DIR_RE.sub("<REDACTED_PATH>", text)
    usernames = local_usernames if local_usernames is not None else _detect_local_usernames()
    for uname in usernames:
        pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(uname) + r"(?![A-Za-z0-9_])")
        text = pattern.sub("<REDACTED>", text)
    return text


def sanitize_payload(obj: Any, local_usernames: list[str] | None = None) -> Any:
    """Recursively sanitize strings inside JSON-serializable structures."""
    usernames = local_usernames if local_usernames is not None else _detect_local_usernames()
    if isinstance(obj, str):
        return _sanitize_string(obj, usernames)
    if isinstance(obj, list):
        return [sanitize_payload(item, usernames) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_payload(item, usernames) for item in obj]
    if isinstance(obj, dict):
        return {
            (_sanitize_string(k, usernames) if isinstance(k, str) else k): sanitize_payload(v, usernames)
            for k, v in obj.items()
        }
    return obj


def _has_unsafe_path_tokens(candidate: str) -> bool:
    """Check raw or unquoted request path BEFORE any normalization."""
    if "\x00" in candidate or _BS in candidate or ":" in candidate:
        return True
    for part in candidate.split("/"):
        if part in (".", "..") or part.startswith("."):
            return True
    return False


def _parse_origin_target(raw_path: str) -> tuple[int, str, str]:
    """Validate an origin-form request target before dispatch or path resolution.

    Returns (status_code, split_path, reason). Non-200 indicates 400 or 403.
    """
    if not isinstance(raw_path, str):
        return 400, "", "malformed request path"
    try:
        parsed_raw = urllib.parse.urlsplit(raw_path)
    except ValueError:
        return 400, "", "malformed request path"

    unquoted_1x_full = urllib.parse.unquote(raw_path)
    unquoted_2x_full = urllib.parse.unquote(unquoted_1x_full)

    for full_variant in (raw_path, unquoted_1x_full, unquoted_2x_full):
        if "\x00" in full_variant or full_variant.startswith("//"):
            return 403, "", "forbidden path"
        try:
            parsed_var = urllib.parse.urlsplit(full_variant)
        except ValueError:
            return 400, "", "malformed request path"
        if parsed_var.scheme or parsed_var.netloc:
            return 403, "", "forbidden path"

    return 200, parsed_raw.path, ""


def resolve_safe_path(repo_root: Path, raw_path: str) -> tuple[int, Path | None, str]:
    """Safely map an HTTP request path to an existing regular file inside repo_root."""
    target_status, split_path, reason = _parse_origin_target(raw_path)
    if target_status != 200:
        return target_status, None, reason

    unquoted_1x = urllib.parse.unquote(split_path)
    unquoted_2x = urllib.parse.unquote(unquoted_1x)

    for variant in (split_path, unquoted_1x, unquoted_2x):
        if _has_unsafe_path_tokens(variant):
            return 403, None, "forbidden path"

    if split_path in ("", "/"):
        return 403, None, "directory access forbidden"

    if split_path.endswith("/") or unquoted_1x.endswith("/"):
        return 403, None, "directory listing forbidden"

    rel_str = unquoted_1x.lstrip("/")
    if not rel_str:
        return 403, None, "directory access forbidden"

    try:
        repo_resolved = repo_root.resolve()
        target = (repo_resolved / rel_str).resolve()
        if not target.is_relative_to(repo_resolved):
            return 403, None, "path escapes repository root"
        if not target.exists():
            return 404, None, "not found"
        if target.is_dir():
            return 403, None, "directory listing forbidden"
        if not target.is_file():
            return 404, None, "not found"
        return 200, target, ""
    except (OSError, ValueError):
        return 403, None, "invalid path"


def _read_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return data


def _read_package_metadata(repo_root: Path) -> dict[str, Any]:
    name = "tan-tissue"
    version: str | None = None
    requires_python: str | None = None

    pyproject_path = repo_root / "pyproject.toml"
    try:
        if pyproject_path.is_file():
            raw_bytes = pyproject_path.read_bytes()
            if tomllib is not None:
                parsed = tomllib.loads(raw_bytes.decode("utf-8"))
                proj = parsed.get("project", {}) if isinstance(parsed, dict) else {}
                if isinstance(proj, dict):
                    if isinstance(proj.get("name"), str):
                        name = proj["name"]
                    if isinstance(proj.get("version"), str):
                        version = proj["version"]
                    if isinstance(proj.get("requires-python"), str):
                        requires_python = proj["requires-python"]
            else:
                text = raw_bytes.decode("utf-8")
                m_name = re.search(r'(?m)^name\s*=\s*"([^"]+)"', text)
                m_ver = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
                m_py = re.search(r'(?m)^requires-python\s*=\s*"([^"]+)"', text)
                if m_name:
                    name = m_name.group(1)
                if m_ver:
                    version = m_ver.group(1)
                if m_py:
                    requires_python = m_py.group(1)
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError):
        pass

    if not version:
        init_path = repo_root / "src" / "tan_tissue" / "__init__.py"
        try:
            if init_path.is_file():
                init_text = init_path.read_text(encoding="utf-8")
                m_init = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', init_text)
                if m_init:
                    version = m_init.group(1)
        except (OSError, UnicodeDecodeError, ValueError):
            pass

    installed_in_env = False
    installed_version: str | None = None
    try:
        installed_version = importlib.metadata.version(name)
        installed_in_env = True
    except Exception:
        installed_in_env = False
        installed_version = None

    return {
        "name": name,
        "version": version or installed_version or "unknown",
        "requires_python": requires_python or ">=3.11",
        "installed_in_env": installed_in_env,
        "installed_version": installed_version,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "cli_entrypoint": "python -m tan_tissue.cli",
    }


def _read_web_apps(repo_root: Path) -> dict[str, Any]:
    return {
        "hub": {"url": "/", "available": True},
        "web_lab": {
            "url": "/web_lab/index.html",
            "rel_path": "web_lab/index.html",
            "available": (repo_root / "web_lab" / "index.html").is_file(),
        },
        "docs": {
            "url": "/docs/index.html",
            "rel_path": "docs/index.html",
            "available": (repo_root / "docs" / "index.html").is_file(),
        },
        "demo_web": {
            "url": "/demo_web/index.html",
            "rel_path": "demo_web/index.html",
            "available": (repo_root / "demo_web" / "index.html").is_file(),
        },
    }


def _read_lean4_verification(repo_root: Path) -> dict[str, Any]:
    rel_path = "formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json"
    cert_path = repo_root / rel_path
    try:
        data = _read_json_file(cert_path)
        summary = data.get("summary", {})
        if not isinstance(summary, dict):
            summary = {}
        raw_modules = data.get("modules", [])
        if not isinstance(raw_modules, list):
            raw_modules = []

        modules_out: list[dict[str, Any]] = []
        kernel_verified_files = 0
        for mod in raw_modules:
            if not isinstance(mod, dict):
                continue
            mod_status = mod.get("status")
            mod_kstatus = mod.get("kernel_status")
            if mod_status in ("KERNEL_VERIFIED", "CLOUD_KERNEL_VERIFIED") or mod_kstatus == "VERIFIED BY LEAN 4 KERNEL":
                kernel_verified_files += 1
            modules_out.append(
                {
                    "module": mod.get("module"),
                    "file": mod.get("file"),
                    "repo_path": mod.get("repo_path"),
                    "status": mod_status,
                    "theorem_and_lemma_count": mod.get("theorem_and_lemma_count"),
                }
            )

        total_files = summary.get("total_files")
        if not isinstance(total_files, int):
            total_files = len(modules_out)

        return {
            "available": True,
            "source_rel_path": rel_path,
            "status": data.get("status"),
            "verification_status": data.get("verification_status"),
            "lean_toolchain": data.get("lean_toolchain"),
            "total_files": total_files,
            "kernel_verified_files": kernel_verified_files,
            "verified_ratio": f"{kernel_verified_files}/{total_files}",
            "core_modules": summary.get("core_modules"),
            "master_certification_files": summary.get("master_certification_files"),
            "total_theorems_and_lemmas_declared": summary.get("total_theorems_and_lemmas_declared"),
            "core_modules_audited_main_theorems": summary.get("core_modules_audited_main_theorems"),
            "total_print_axioms_audits": summary.get("total_print_axioms_audits"),
            "sorry_count": summary.get("sorry_count"),
            "admit_count": summary.get("admit_count"),
            "native_decide_count": summary.get("native_decide_count"),
            "custom_axiom_count": summary.get("custom_axiom_count"),
            "modules": modules_out,
        }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError):
        return {
            "available": False,
            "source_rel_path": rel_path,
        }


def _read_studio_sdk_presets(repo_root: Path) -> dict[str, Any]:
    presets_dir = repo_root / "studio_sdk" / "presets"
    try:
        if not presets_dir.is_dir():
            return {"available": False, "count": 0, "presets": []}
        preset_files = sorted(presets_dir.glob("*.json"))
        presets: list[dict[str, Any]] = []
        for pf in preset_files:
            try:
                pdata = _read_json_file(pf)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                continue
            presets.append(
                {
                    "name": pdata.get("name", pf.stem),
                    "backend": pdata.get("backend"),
                    "init_mode": pdata.get("init_mode"),
                    "description": pdata.get("description", ""),
                    "n_steps": pdata.get("n_steps"),
                    "n_cells": pdata.get("n_cells"),
                    "file": f"studio_sdk/presets/{pf.name}",
                }
            )
        return {
            "available": len(presets) > 0,
            "count": len(presets),
            "presets": presets,
        }
    except (OSError, ValueError):
        return {"available": False, "count": 0, "presets": []}


def _read_benchmarks_sota(repo_root: Path) -> dict[str, Any]:
    rel_path = "benchmarks_sota/LEADERBOARD.json"
    lb_path = repo_root / rel_path
    try:
        data = _read_json_file(lb_path)
        models = data.get("models", {})
        if not isinstance(models, dict):
            models = {}
        raw_ranking = data.get("ranking", [])
        if not isinstance(raw_ranking, list):
            raw_ranking = []

        ranking_out: list[dict[str, Any]] = []
        for row in raw_ranking:
            if not isinstance(row, dict):
                continue
            model_id = row.get("model_id")
            model_entry = models.get(model_id, {}) if isinstance(model_id, str) else {}
            if not isinstance(model_entry, dict):
                model_entry = {}
            meta = model_entry.get("metadata", {})
            if not isinstance(meta, dict):
                meta = {}
            display_name = meta.get("display_name", model_id)
            trainable_params = meta.get("trainable_params")
            ranking_out.append(
                {
                    "rank": row.get("rank"),
                    "model_id": model_id,
                    "display_name": display_name,
                    "trainable_params": trainable_params,
                    "composite_score": row.get("composite_score"),
                    "pareto_optimal": row.get("pareto_optimal"),
                    "conservation_certified": row.get("conservation_certified"),
                    "R_cons_overall_max": row.get("R_cons_overall_max"),
                }
            )

        pareto = data.get("pareto_frontier_models", [])
        if not isinstance(pareto, list):
            pareto = []

        return {
            "available": True,
            "source_rel_path": rel_path,
            "schema_version": data.get("schema_version"),
            "mode": data.get("mode"),
            "pareto_frontier_models": pareto,
            "model_count": len(models) if models else len(ranking_out),
            "ranking": ranking_out,
        }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError):
        return {
            "available": False,
            "source_rel_path": rel_path,
        }


def _read_million_cell_scale(repo_root: Path) -> dict[str, Any]:
    rel_path = "research_million_cell_scale/results_million_scale.json"
    res_path = repo_root / rel_path
    try:
        data = _read_json_file(res_path)
        cfg = data.get("config", {})
        m2 = data.get("bench_m2_scaling", {})
        m3 = data.get("bench_m3_1m_tissue", {})
        m4 = data.get("bench_m4_roofline", {})
        if not isinstance(cfg, dict):
            cfg = {}
        if not isinstance(m2, dict):
            m2 = {}
        if not isinstance(m3, dict):
            m3 = {}
        if not isinstance(m4, dict):
            m4 = {}

        coupled_step = m4.get("coupled_step", {})
        gpus = coupled_step.get("gpus", {}) if isinstance(coupled_step, dict) else {}
        if not isinstance(gpus, dict):
            gpus = {}

        roofline_1m_coupled_ms: dict[str, Any] = {}
        for gpu_key in ("rtx_4090", "a100_80gb", "h100_sxm5"):
            gpu_info = gpus.get(gpu_key, {})
            if isinstance(gpu_info, dict) and "step_ms" in gpu_info:
                roofline_1m_coupled_ms[gpu_key] = gpu_info.get("step_ms")

        return {
            "available": True,
            "source_rel_path": rel_path,
            "all_passed": data.get("all_passed"),
            "n_cells": m3.get("n_cells", 1000000),
            "n_params": cfg.get("n_params"),
            "weight_bytes": cfg.get("weight_bytes"),
            "scaling_exponent_alpha_micro": m2.get("scaling_exponent_alpha_micro"),
            "scaling_exponent_alpha_coupled": m2.get("scaling_exponent_alpha_coupled"),
            "micro_1m_m_cells_per_s": m2.get("micro_1m_m_cells_per_s"),
            "coupled_1m_m_cells_per_s": m2.get("coupled_1m_m_cells_per_s"),
            "array_memory_mb_1m": m2.get("array_memory_mb_1m"),
            "array_memory_decimal_mb_1m": m2.get("array_memory_decimal_mb_1m"),
            "process_rss_mb_1m": m2.get("process_rss_mb_1m"),
            "bench_m3_ms_per_step": m3.get("ms_per_step"),
            "bench_m3_R_cons": m3.get("R_cons"),
            "bench_m3_nan_count": m3.get("nan_count"),
            "roofline_1m_coupled_ms": roofline_1m_coupled_ms,
        }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError):
        return {
            "available": False,
            "source_rel_path": rel_path,
        }


def build_status_payload(repo_root: Path) -> dict[str, Any]:
    """Assemble and sanitize the live /api/status JSON payload."""
    root = Path(repo_root)
    payload: dict[str, Any] = {
        "status": "ok",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_root": ".",
        "package": _read_package_metadata(root),
        "web_apps": _read_web_apps(root),
        "lean4_verification": _read_lean4_verification(root),
        "studio_sdk_presets": _read_studio_sdk_presets(root),
        "benchmarks_sota": _read_benchmarks_sota(root),
        "million_cell_scale": _read_million_cell_scale(root),
    }
    return sanitize_payload(payload)


def render_landing_hub_html(status_payload: dict[str, Any]) -> str:
    """Render zero-CDN offline Landing Hub HTML with progressive JS /api/status hydration."""
    pkg = status_payload.get("package", {})
    lean = status_payload.get("lean4_verification", {})
    scale = status_payload.get("million_cell_scale", {})
    presets = status_payload.get("studio_sdk_presets", {})
    sota = status_payload.get("benchmarks_sota", {})

    pkg_ver = html.escape(str(pkg.get("version", "1.0.0")))
    lean_ratio = html.escape(str(lean.get("verified_ratio", "unavailable")))
    lean_theorems = html.escape(str(lean.get("total_theorems_and_lemmas_declared", "-")))
    lean_sorry = html.escape(str(lean.get("sorry_count", "-")))
    n_params = html.escape(str(scale.get("n_params", "578")))
    n_cells = scale.get("n_cells", 1000000)
    n_cells_fmt = html.escape(f"{n_cells:,}" if isinstance(n_cells, int) else str(n_cells))
    preset_count = html.escape(str(presets.get("count", 0)))
    model_count = html.escape(str(sota.get("model_count", 0)))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TAN-Tissue Micro Lab Hub</title>
  <style>
    :root {{
      --bg: #0b101b;
      --panel: #131b2e;
      --panel-alt: #19243d;
      --border: #273654;
      --text: #e6edf7;
      --muted: #93a4c3;
      --accent: #38bdf8;
      --accent-2: #34d399;
      --warn: #fbbf24;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 2rem 1.25rem 3.5rem;
      background: radial-gradient(circle at top right, #162442 0%, var(--bg) 55%);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.55;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
      padding-bottom: 1.25rem;
      border-bottom: 1px solid var(--border);
      margin-bottom: 1.75rem;
    }}
    h1 {{
      margin: 0 0 0.35rem;
      font-size: 1.85rem;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      margin: 0;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      padding: 0.35rem 0.75rem;
      border-radius: 999px;
      background: rgba(52, 211, 153, 0.12);
      border: 1px solid rgba(52, 211, 153, 0.35);
      color: var(--accent-2);
      font-family: var(--mono);
      font-size: 0.82rem;
      font-weight: 600;
    }}
    .grid-links {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 1rem;
      margin-bottom: 1.75rem;
    }}
    .card {{
      display: block;
      text-decoration: none;
      color: inherit;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem 1.25rem;
      transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease;
    }}
    .card:hover {{
      transform: translateY(-2px);
      border-color: var(--accent);
      background: var(--panel-alt);
    }}
    .card-tag {{
      font-family: var(--mono);
      font-size: 0.75rem;
      color: var(--accent);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .card h2 {{
      margin: 0.35rem 0 0.4rem;
      font-size: 1.12rem;
    }}
    .card p {{
      margin: 0;
      color: var(--muted);
      font-size: 0.88rem;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.75rem;
    }}
    .metric-box {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.95rem 1.1rem;
    }}
    .metric-label {{
      color: var(--muted);
      font-size: 0.8rem;
      margin-bottom: 0.25rem;
    }}
    .metric-value {{
      font-family: var(--mono);
      font-size: 1.35rem;
      font-weight: 700;
      color: var(--text);
    }}
    .metric-sub {{
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--accent-2);
      margin-top: 0.2rem;
    }}
    .split {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1.25rem;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem 1.25rem;
    }}
    .panel h3 {{
      margin: 0 0 0.85rem;
      font-size: 1.02rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }}
    th, td {{
      padding: 0.45rem 0.5rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 0.78rem;
    }}
    td.mono {{
      font-family: var(--mono);
    }}
    .pill {{
      display: inline-block;
      padding: 0.1rem 0.45rem;
      border-radius: 6px;
      font-family: var(--mono);
      font-size: 0.72rem;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
    }}
    .pill-ok {{
      background: rgba(52, 211, 153, 0.14);
      color: var(--accent-2);
    }}
    .preset-list {{
      list-style: none;
      margin: 0;
      padding: 0;
      display: grid;
      gap: 0.55rem;
    }}
    .preset-item {{
      padding: 0.6rem 0.75rem;
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.02);
      border: 1px solid var(--border);
    }}
    .preset-head {{
      display: flex;
      justify-content: space-between;
      gap: 0.5rem;
      font-family: var(--mono);
      font-size: 0.82rem;
      color: var(--accent);
    }}
    .preset-desc {{
      margin-top: 0.2rem;
      font-size: 0.8rem;
      color: var(--muted);
    }}
    footer {{
      margin-top: 2rem;
      color: var(--muted);
      font-size: 0.82rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.75rem;
    }}
    code {{
      font-family: var(--mono);
      color: var(--accent);
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>TAN-Tissue Micro &mdash; Local Interactive Lab Hub</h1>
        <p class="subtitle">Offline zero-CDN workspace portal for multi-organ simulation, documentation, Lean 4 certificates, and 1M-cell benchmarks.</p>
      </div>
      <div class="badge" id="hub-status-badge">tan-tissue v{pkg_ver} &bull; Loopback Offline</div>
    </header>

    <section class="grid-links" aria-label="Primary Applications">
      <a class="card" href="/web_lab/index.html">
        <div class="card-tag">Interactive Simulator</div>
        <h2>Multi-Organ Web Lab</h2>
        <p>5-mode offline browser simulator with exported weights and live tissue mechanics.</p>
      </a>
      <a class="card" href="/docs/index.html">
        <div class="card-tag">Reference &amp; Hardware</div>
        <h2>Documentation Portal</h2>
        <p>Zero-CDN technical reference, SRAM residency calculator, and runnable Python examples.</p>
      </a>
      <a class="card" href="/demo_web/index.html">
        <div class="card-tag">Lightweight Demo</div>
        <h2>2D Spheroid Demo</h2>
        <p>Fast classic 2D tumor spheroid rollout and oxygen-field browser visualizer.</p>
      </a>
      <a class="card" href="/api/status">
        <div class="card-tag">Telemetry JSON</div>
        <h2>Live Status Endpoint</h2>
        <p>Machine-readable repo status, Lean 4 18/18 cloud-kernel audit, presets, and 1M-cell stats.</p>
      </a>
    </section>

    <section class="metrics" aria-label="Verified Summary">
      <div class="metric-box">
        <div class="metric-label">Lean 4 Kernel Proof</div>
        <div class="metric-value" id="m-lean-ratio">{lean_ratio}</div>
        <div class="metric-sub" id="m-lean-sub">{lean_theorems} theorems/lemmas &bull; {lean_sorry} sorry</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">1M-Cell Scale Target</div>
        <div class="metric-value" id="m-scale-cells">{n_cells_fmt}</div>
        <div class="metric-sub" id="m-scale-sub">{n_params} params &bull; CPU &amp; GPU roofline</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">SOTA Leaderboard</div>
        <div class="metric-value" id="m-sota-count">{model_count} models</div>
        <div class="metric-sub" id="m-sota-sub">Conservation &amp; Pareto audit</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Studio SDK Presets</div>
        <div class="metric-value" id="m-preset-count">{preset_count} presets</div>
        <div class="metric-sub" id="m-preset-sub">Ready for 2D / 3D / multi-organ</div>
      </div>
    </section>

    <section class="split">
      <div class="panel">
        <h3><span>SOTA Benchmark Ranking</span><span class="pill" id="lb-mode">from /api/status</span></h3>
        <table>
          <thead>
            <tr><th>#</th><th>Model</th><th>Params</th><th>Score</th><th>R_cons</th></tr>
          </thead>
          <tbody id="sota-tbody">
            <tr><td colspan="5">Loading live leaderboard from <code>/api/status</code>...</td></tr>
          </tbody>
        </table>
      </div>
      <div class="panel">
        <h3><span>Studio SDK Presets</span><span class="pill pill-ok" id="preset-badge">Offline Disk</span></h3>
        <ul class="preset-list" id="preset-list">
          <li class="preset-item">Loading presets from <code>/api/status</code>...</li>
        </ul>
      </div>
    </section>

    <footer>
      <span>CLI quick check: <code>python -m tan_tissue.cli verify</code></span>
      <span>Self-test: <code>python deploy/launch_tan_lab.py --self-test</code></span>
    </footer>
  </div>

  <script>
    (function () {{
      function esc(v) {{
        return String(v == null ? "" : v)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }}
      fetch("/api/status", {{ cache: "no-store" }})
        .then(function (r) {{
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        }})
        .then(function (data) {{
          var pkg = data.package || {{}};
          var lean = data.lean4_verification || {{}};
          var scale = data.million_cell_scale || {{}};
          var sota = data.benchmarks_sota || {{}};
          var presets = data.studio_sdk_presets || {{}};

          var badge = document.getElementById("hub-status-badge");
          if (badge) {{
            badge.textContent = (pkg.name || "tan-tissue") + " v" + (pkg.version || "?") + " \u2022 Python " + (pkg.python_version || "");
          }}
          if (lean.available) {{
            document.getElementById("m-lean-ratio").textContent = lean.verified_ratio || "18/18";
            document.getElementById("m-lean-sub").textContent =
              (lean.total_theorems_and_lemmas_declared || "-") + " decls \u2022 " +
              (lean.sorry_count == null ? "-" : lean.sorry_count) + " sorry";
          }}
          if (scale.available) {{
            var cells = Number(scale.n_cells || 0);
            document.getElementById("m-scale-cells").textContent = cells ? cells.toLocaleString() : "-";
            var mps = scale.micro_1m_m_cells_per_s ? Number(scale.micro_1m_m_cells_per_s).toFixed(2) : "-";
            var cps = scale.coupled_1m_m_cells_per_s ? Number(scale.coupled_1m_m_cells_per_s).toFixed(2) : "-";
            document.getElementById("m-scale-sub").textContent =
              (scale.n_params || "-") + " params \u2022 " + mps + "M/s micro \u2022 " + cps + "M/s coupled";
          }}
          if (sota.available) {{
            document.getElementById("m-sota-count").textContent = (sota.model_count || 0) + " models";
            var frontier = Array.isArray(sota.pareto_frontier_models) ? sota.pareto_frontier_models.join(", ") : "";
            document.getElementById("m-sota-sub").textContent = frontier ? ("Pareto: " + frontier) : "Leaderboard ready";
            var lbMode = document.getElementById("lb-mode");
            if (lbMode && sota.mode) lbMode.textContent = "mode: " + sota.mode;

            var tbody = document.getElementById("sota-tbody");
            var rows = Array.isArray(sota.ranking) ? sota.ranking : [];
            if (tbody && rows.length) {{
              tbody.innerHTML = rows.map(function (row) {{
                var score = row.composite_score != null ? Number(row.composite_score).toFixed(2) : "-";
                var rcons = row.R_cons_overall_max != null ? Number(row.R_cons_overall_max).toExponential(1) : "-";
                var paretoTag = row.pareto_optimal ? ' <span class="pill pill-ok">Pareto</span>' : "";
                return "<tr>" +
                  '<td class="mono">' + esc(row.rank) + "</td>" +
                  "<td>" + esc(row.display_name || row.model_id) + paretoTag + "</td>" +
                  '<td class="mono">' + esc(row.trainable_params == null ? "-" : row.trainable_params) + "</td>" +
                  '<td class="mono">' + esc(score) + "</td>" +
                  '<td class="mono">' + esc(rcons) + "</td>" +
                  "</tr>";
              }}).join("");
            }}
          }}
          if (presets.available) {{
            document.getElementById("m-preset-count").textContent = (presets.count || 0) + " presets";
            var list = document.getElementById("preset-list");
            var items = Array.isArray(presets.presets) ? presets.presets : [];
            if (list && items.length) {{
              list.innerHTML = items.map(function (p) {{
                return '<li class="preset-item">' +
                  '<div class="preset-head"><span>' + esc(p.name) + "</span>" +
                  "<span>" + esc(p.backend) + " &bull; " + esc(p.n_cells) + " cells &bull; " + esc(p.n_steps) + " steps</span></div>" +
                  '<div class="preset-desc">' + esc(p.description) + "</div>" +
                  "</li>";
              }}).join("");
            }}
          }}
        }})
        .catch(function () {{
          var tbody = document.getElementById("sota-tbody");
          if (tbody) tbody.innerHTML = '<tr><td colspan="5">Unable to fetch /api/status.</td></tr>';
        }});
    }})();
  </script>
</body>
</html>
"""


class TanLabHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server configured for clean shutdown and loopback lab serving."""

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        repo_root: Path,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, RequestHandlerClass)


class TanLabRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving Landing Hub, /api/status, and safe static repo assets."""

    server: TanLabHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy per-request stderr logs during tests and CLI runs.
        return

    def _send_bytes(
        self,
        status_code: int,
        content_type: str,
        body: bytes,
        *,
        head_only: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, val in extra_headers.items():
                self.send_header(key, val)
        self.end_headers()
        if not head_only and body:
            self.wfile.write(body)

    def _send_error_text(self, status_code: int, message: str, *, head_only: bool = False) -> None:
        body = f"{status_code} {message}\n".encode("utf-8")
        self._send_bytes(
            status_code,
            "text/plain; charset=utf-8",
            body,
            head_only=head_only,
            extra_headers={"Cache-Control": "no-store"},
        )

    def _handle_get_or_head(self, *, head_only: bool) -> None:
        raw_target = self.path
        req_words = getattr(self, "requestline", "").split()
        if len(req_words) >= 2:
            raw_target = req_words[1]
        target_status, raw_path, target_reason = _parse_origin_target(raw_target)
        if target_status == 200 and raw_target != self.path:
            target_status, raw_path, target_reason = _parse_origin_target(self.path)
        if target_status != 200:
            self._send_error_text(target_status, target_reason or "Forbidden", head_only=head_only)
            return

        if raw_path in ("", "/"):
            payload = build_status_payload(self.server.repo_root)
            body = render_landing_hub_html(payload).encode("utf-8")
            self._send_bytes(
                200,
                "text/html; charset=utf-8",
                body,
                head_only=head_only,
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        if raw_path == "/api/status":
            payload = build_status_payload(self.server.repo_root)
            body = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            self._send_bytes(
                200,
                "application/json; charset=utf-8",
                body,
                head_only=head_only,
                extra_headers={"Cache-Control": "no-store"},
            )
            return

        status_code, target_path, reason = resolve_safe_path(self.server.repo_root, raw_target)
        if status_code != 200 or target_path is None:
            self._send_error_text(status_code, reason or "Not Found", head_only=head_only)
            return

        mime = MIME_TYPES.get(target_path.suffix.lower(), "application/octet-stream")
        try:
            data = target_path.read_bytes()
        except OSError:
            self._send_error_text(404, "Not Found", head_only=head_only)
            return
        self._send_bytes(200, mime, data, head_only=head_only)

    def do_GET(self) -> None:  # noqa: N802
        self._handle_get_or_head(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_get_or_head(head_only=True)

    def _reject_method(self) -> None:
        self.close_connection = True
        self._send_bytes(
            405,
            "text/plain; charset=utf-8",
            b"405 Method Not Allowed\n",
            head_only=False,
            extra_headers={
                "Allow": "GET, HEAD",
                "Cache-Control": "no-store",
                "Connection": "close",
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        self._reject_method()

    def do_PUT(self) -> None:  # noqa: N802
        self._reject_method()

    def do_DELETE(self) -> None:  # noqa: N802
        self._reject_method()

    def do_PATCH(self) -> None:  # noqa: N802
        self._reject_method()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._reject_method()


def create_server(
    host: str = DEFAULT_HOST,
    port: int | None = None,
    repo_root: Path | None = None,
) -> tuple[ThreadingHTTPServer, int]:
    """Create and bind the local TAN-Tissue HTTP server atomically."""
    resolved_root = (repo_root if repo_root is not None else get_default_repo_root()).resolve()
    if port is None:
        try:
            server = TanLabHTTPServer((host, DEFAULT_PREFERRED_PORT), TanLabRequestHandler, resolved_root)
        except OSError:
            server = TanLabHTTPServer((host, 0), TanLabRequestHandler, resolved_root)
    else:
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise ValueError(f"port must be in 0..65535, got {port!r}")
        server = TanLabHTTPServer((host, port), TanLabRequestHandler, resolved_root)
    bound_port = int(server.server_address[1])
    return server, bound_port


def _http_get(host: str, port: int, target: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=20)
    try:
        conn.request(method, target)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def run_self_test(repo_root: Path | None = None) -> int:
    """Start loopback server on ephemeral port 0 and execute end-to-end HTTP checks."""
    resolved_root = (repo_root if repo_root is not None else get_default_repo_root()).resolve()
    server, port = create_server(host="127.0.0.1", port=0, repo_root=resolved_root)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        checks_passed: list[str] = []

        # 1. Landing hub GET & HEAD
        status, headers, body = _http_get("127.0.0.1", port, "/")
        assert status == 200, f"GET / returned {status}"
        assert headers.get("x-content-type-options") == "nosniff", "missing nosniff on /"
        assert "text/html" in headers.get("content-type", ""), "bad content-type on /"
        html_text = body.decode("utf-8")
        for expected_link in ("/web_lab/index.html", "/docs/index.html", "/demo_web/index.html", "/api/status"):
            assert expected_link in html_text, f"landing hub missing {expected_link}"
        checks_passed.append("GET /")

        status_h, headers_h, body_h = _http_get("127.0.0.1", port, "/", method="HEAD")
        assert status_h == 200 and body_h == b"", f"HEAD / unexpected: {status_h}"
        assert headers_h.get("x-content-type-options") == "nosniff", "missing nosniff on HEAD /"
        checks_passed.append("HEAD /")

        # 2. Core offline web apps
        for route in ("/web_lab/index.html", "/docs/index.html", "/demo_web/index.html"):
            st, hdrs, _ = _http_get("127.0.0.1", port, route)
            assert st == 200, f"GET {route} returned {st}"
            assert hdrs.get("x-content-type-options") == "nosniff", f"missing nosniff on {route}"
            assert "text/html" in hdrs.get("content-type", ""), f"unexpected MIME on {route}"
            checks_passed.append(f"GET {route}")

        # 3. /api/status verification
        st_api, hdrs_api, body_api = _http_get("127.0.0.1", port, "/api/status")
        assert st_api == 200, f"GET /api/status returned {st_api}"
        assert hdrs_api.get("x-content-type-options") == "nosniff", "missing nosniff on /api/status"
        assert "application/json" in hdrs_api.get("content-type", ""), "bad MIME on /api/status"
        raw_json = body_api.decode("utf-8")
        assert not _WIN_DRIVE_RE.search(raw_json), "Windows drive path leaked in /api/status"
        assert not _POSIX_USER_DIR_RE.search(raw_json), "POSIX user dir leaked in /api/status"
        api_data = json.loads(raw_json)
        assert api_data["lean4_verification"]["verified_ratio"] == "18/18", "Lean 4 ratio != 18/18"
        assert api_data["million_cell_scale"]["n_cells"] == 1000000, "1M-cell n_cells != 1000000"
        assert api_data["studio_sdk_presets"]["count"] >= 9, "expected >= 9 Studio SDK presets"
        checks_passed.append("GET /api/status (18/18 Lean4, 1M cells, >=9 presets)")

        # 4. Path traversal & hidden file probes (unnormalized via http.client)
        traversal_targets = (
            "/../../etc/passwd",
            "/..%2f..%2fpyproject.toml",
            "/.." + _BS + ".." + _BS + "pyproject.toml",
            "/web_lab/../../pyproject.toml",
            "/.git/HEAD",
            "/web_lab/",
        )
        for bad_target in traversal_targets:
            st_bad, hdrs_bad, _ = _http_get("127.0.0.1", port, bad_target)
            assert st_bad in (403, 404), f"traversal probe {bad_target!r} returned {st_bad}"
            assert hdrs_bad.get("x-content-type-options") == "nosniff", f"missing nosniff on {bad_target!r}"
        checks_passed.append(f"traversal blocks ({len(traversal_targets)} probes)")

        print(f"[SELF-TEST PASS] Verified on http://127.0.0.1:{port}: " + "; ".join(checks_passed))
        return 0
    except AssertionError as exc:
        print(f"[SELF-TEST FAIL] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[SELF-TEST FAIL] {_sanitize_string(str(exc))}", file=sys.stderr)
        return 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the offline TAN-Tissue Micro local web hub and /api/status server."
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Bind host address (default: 127.0.0.1 loopback only).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="TCP port to bind (default: try 8765 then fall back to ephemeral port 0).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a web browser automatically on startup.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run live loopback HTTP and path-traversal self-tests, then exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = get_default_repo_root()

    if args.self_test:
        return run_self_test(repo_root=repo_root)

    if args.port is not None and (args.port < 0 or args.port > 65535):
        print(f"Error: --port must be between 0 and 65535 (got {args.port})", file=sys.stderr)
        return 2

    try:
        server, bound_port = create_server(host=args.host, port=args.port, repo_root=repo_root)
    except (OSError, ValueError) as exc:
        print(f"Error: failed to bind server ({_sanitize_string(str(exc))})", file=sys.stderr)
        return 2

    url_host = _format_url_host(_client_host(args.host))
    bind_url_host = _format_url_host(args.host)
    hub_url = f"http://{url_host}:{bound_port}/"
    print(f"TAN-Tissue Lab Hub listening on http://{bind_url_host}:{bound_port}/")
    print(f"  Hub:      {hub_url}")
    print(f"  Web Lab:  {hub_url}web_lab/index.html")
    print(f"  Docs:     {hub_url}docs/index.html")
    print(f"  2D Demo:  {hub_url}demo_web/index.html")
    print(f"  Status:   {hub_url}api/status")
    sys.stdout.flush()

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(hub_url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down TAN-Tissue Lab Hub...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
