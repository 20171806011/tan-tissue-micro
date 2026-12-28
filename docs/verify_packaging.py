"""Automated offline packaging, metadata, hygiene, and Playwright smoke audit.

Writes temporary staging/build/extraction artifacts strictly inside
``docs/_build_tmp/`` and removes ``docs/_build_tmp/`` in a ``finally:`` block.
Writes a sanitized, PII-free summary report to ``docs/packaging_audit.json``.
"""

from __future__ import annotations

import os
import sys

# Set OpenMP / Numba threading guards before any scientific package imports.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True

import getpass
import html as html_lib
import json
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import tomllib
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

_DOCS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DOCS_DIR.parent
_BUILD_TMP = _DOCS_DIR / "_build_tmp"
_AUDIT_JSON_PATH = _DOCS_DIR / "packaging_audit.json"
_BUILD_DOCS_PATH = _DOCS_DIR / "build_docs.py"
_INDEX_HTML_PATH = _DOCS_DIR / "index.html"
_MANIFEST_PATH = _DOCS_DIR / "site_manifest.json"
_EXAMPLES_DIR = _DOCS_DIR / "examples"
_PYPROJECT_PATH = _REPO_ROOT / "pyproject.toml"
_CERT_PATH = _REPO_ROOT / "formal_lean4" / "FORMAL_VERIFICATION_CERTIFICATE.json"
_PRESETS_DIR = _REPO_ROOT / "studio_sdk" / "presets"
_MILLION_SCALE_PATH = (
    _REPO_ROOT / "research_million_cell_scale" / "results_million_scale.json"
)
_LEADERBOARD_PATH = _REPO_ROOT / "benchmarks_sota" / "LEADERBOARD.json"


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("NUMBA_THREADING_LAYER", "tbb")
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_CACHE_DIR"] = "1"
    if extra:
        env.update(extra)
    return env


def _composed_leak_patterns() -> list[tuple[str, re.Pattern[str]]]:
    win_users = r"[A-Za-z]:(?:\\\\|\\|/)Us" + r"ers(?:\\\\|\\|/)"
    unix_users = r"(?:^|[\s\"'(=`])/Us" + r"ers/"
    unix_home = r"(?:^|[\s\"'(=`])/ho" + r"me/"
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("windows_user_path", re.compile(win_users, re.IGNORECASE)),
        ("macos_user_path", re.compile(unix_users)),
        ("linux_home_path", re.compile(unix_home)),
    ]
    generic_ci_names = {
        "runner", "root", "ubuntu", "user", "admin", "administrator",
        "runneradmin", "github", "actions", "ci", "docker", "vscode",
    }
    current_user = getpass.getuser().strip()
    if current_user and len(current_user) >= 2 and current_user.lower() not in generic_ci_names:
        patterns.append(
            ("os_username", re.compile(re.escape(current_user), re.IGNORECASE))
        )
    return patterns


def _sanitize_text(text: str) -> str:
    """Redact workspace root or personal paths from diagnostic strings."""
    if not text:
        return text
    out = text
    resolved_root = _REPO_ROOT.resolve()
    candidates = [
        str(resolved_root).replace("\\", "\\\\"),
        str(_REPO_ROOT).replace("\\", "\\\\"),
        str(resolved_root),
        resolved_root.as_posix(),
        str(_REPO_ROOT),
        _REPO_ROOT.as_posix(),
    ]
    for candidate in dict.fromkeys(candidates):
        if candidate:
            out = out.replace(candidate, "<REPO_ROOT>")
    for _, pat in _composed_leak_patterns():
        out = pat.sub("<REDACTED>", out)
    return out


def _rmtree_force(path: Path) -> None:
    if not path.exists():
        return

    def _on_exc(func: Any, target: str, exc_info: Any) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    for attempt in range(3):
        try:
            if sys.version_info >= (3, 12):
                shutil.rmtree(path, onexc=_on_exc)
            else:
                shutil.rmtree(path, onerror=_on_exc)
        except OSError:
            if attempt < 2:
                time.sleep(0.1)
            else:
                raise
        if not path.exists():
            return


def _is_external_url(ref: str) -> bool:
    low = ref.strip().lower()
    return (
        low.startswith("http://")
        or low.startswith("https://")
        or low.startswith("//")
    )


class _HtmlHygieneParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.anchor_hrefs: list[str] = []
        self.parent_hrefs: list[str] = []
        self.external_cdn_refs: list[str] = []
        self.module_script_count: int = 0
        self._in_style: bool = False
        self.style_blocks: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)

        tag_l = tag.lower()
        if tag_l == "style":
            self._in_style = True

        if tag_l == "script":
            script_type = (attr_map.get("type") or "").strip().lower()
            if script_type == "module":
                self.module_script_count += 1
            src = (attr_map.get("src") or "").strip()
            if src and _is_external_url(src):
                self.external_cdn_refs.append(f"<script src={src!r}>")

        if tag_l == "link":
            href = (attr_map.get("href") or "").strip()
            if href and _is_external_url(href):
                self.external_cdn_refs.append(f"<link href={href!r}>")

        if tag_l in {"img", "iframe", "source"}:
            src = (attr_map.get("src") or "").strip()
            if src and _is_external_url(src):
                self.external_cdn_refs.append(f"<{tag_l} src={src!r}>")

        if tag_l == "a":
            href = (attr_map.get("href") or "").strip()
            if href.startswith("#") and len(href) > 1:
                self.anchor_hrefs.append(href[1:])
            if href.startswith("../") or "/../" in href:
                self.parent_hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style and data:
            self.style_blocks.append(data)


def check_pep621_metadata() -> dict[str, Any]:
    errors: list[str] = []
    if not _PYPROJECT_PATH.is_file():
        return {
            "passed": False,
            "pyproject_path": "pyproject.toml",
            "errors": ["Missing pyproject.toml"],
        }

    data = tomllib.loads(_PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = data.get("project", {})
    build_system = data.get("build-system", {})
    tool_setuptools = data.get("tool", {}).get("setuptools", {})
    packages_find = (
        tool_setuptools.get("packages", {}).get("find", {})
        if isinstance(tool_setuptools.get("packages"), dict)
        else {}
    )
    package_dir = tool_setuptools.get("package-dir", {})
    if not isinstance(package_dir, dict):
        package_dir = {}

    name = project.get("name")
    version = project.get("version")
    requires_python = project.get("requires-python")
    dependencies = project.get("dependencies")
    scripts = project.get("scripts", {})
    opt_deps = project.get("optional-dependencies", {})
    if not isinstance(opt_deps, dict):
        opt_deps = {}

    if name != "tan-tissue":
        errors.append(f"Expected project.name == 'tan-tissue', got {name!r}")
    if not isinstance(version, str) or not version.strip():
        errors.append(f"Missing or invalid project.version: {version!r}")
    if not isinstance(requires_python, str) or not requires_python.strip():
        errors.append(
            f"Missing or invalid project.requires-python: {requires_python!r}"
        )
    if not isinstance(dependencies, list) or len(dependencies) == 0:
        errors.append("Expected non-empty project.dependencies list")
    if not isinstance(scripts, dict) or scripts.get("tan-tissue") != "tan_tissue.cli:main":
        errors.append(
            "Expected [project.scripts]['tan-tissue'] == 'tan_tissue.cli:main'"
        )
    if build_system.get("build-backend") != "setuptools.build_meta":
        errors.append(
            f"Expected build-backend == 'setuptools.build_meta', got {build_system.get('build-backend')!r}"
        )
    has_src_layout = (
        (isinstance(packages_find, dict) and "src" in packages_find.get("where", []))
        or package_dir.get("tan_tissue") == "src/tan_tissue"
    )
    if not has_src_layout:
        errors.append(
            f"Expected src layout for tan_tissue, got packages_find={packages_find!r} package_dir={package_dir!r}"
        )

    return {
        "passed": len(errors) == 0,
        "pyproject_path": "pyproject.toml",
        "name": name,
        "version": version,
        "requires_python": requires_python,
        "dependencies": dependencies if isinstance(dependencies, list) else [],
        "scripts": scripts if isinstance(scripts, dict) else {},
        "build_backend": build_system.get("build-backend"),
        "packages_find": packages_find if isinstance(packages_find, dict) else {},
        "optional_dependencies": opt_deps,
        "errors": errors,
    }


def check_wheel_sdist_dry_run(run_tmp: Path) -> dict[str, Any]:
    errors: list[str] = []
    staged_root = run_tmp / "pkg_src"
    wheelhouse_dir = run_tmp / "wheelhouse"
    sdist_dir = run_tmp / "sdist"
    wheel_site_dir = run_tmp / "wheel_site"

    for d in (staged_root, wheelhouse_dir, sdist_dir, wheel_site_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stage clean copy of package sources strictly inside the per-run temp dir
    staged_files: list[str] = []
    for rel_name in ("pyproject.toml", "README.md", "LICENSE"):
        src_file = _REPO_ROOT / rel_name
        if not src_file.is_file():
            errors.append(f"Missing required root file for staging: {rel_name}")
        else:
            shutil.copy2(src_file, staged_root / rel_name)
            staged_files.append(rel_name)

    src_dir = _REPO_ROOT / "src"
    if not src_dir.is_dir():
        errors.append("Missing src/ directory")
    else:
        shutil.copytree(
            src_dir,
            staged_root / "src",
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.pyo", "*.egg-info"
            ),
        )

    for extra_pkg in (
        "studio_sdk",
        "spatial_omics_bridge",
        "immune_tme_demo",
        "research_phase1b_metabolism",
        "research_phase3_cardiac_bocf",
        "research_million_cell_scale",
    ):
        pkg_src = _REPO_ROOT / extra_pkg
        if pkg_src.is_dir():
            shutil.copytree(
                pkg_src,
                staged_root / extra_pkg,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "*.pyo", "*.egg-info",
                    "*.png", "*.vtk", "*.html", "*.pdf", "*.gif",
                    "sample_outputs",
                ),
            )

    if errors:
        return {
            "passed": False,
            "staged_files": staged_files,
            "errors": errors,
        }

    # 2. Build wheel inside staged pkg_src via pip wheel --no-deps --no-build-isolation
    wheel_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--disable-pip-version-check",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheelhouse_dir),
            ".",
        ],
        cwd=str(staged_root),
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if wheel_proc.returncode != 0:
        stdout_clean = _sanitize_text((wheel_proc.stdout or "")[-800:])
        stderr_clean = _sanitize_text((wheel_proc.stderr or "")[-800:])
        errors.append(
            f"pip wheel failed (returncode={wheel_proc.returncode}): "
            f"stdout={stdout_clean!r} stderr={stderr_clean!r}"
        )

    wheel_files = sorted(wheelhouse_dir.glob("*.whl"))
    if not wheel_files:
        errors.append("No .whl file produced in wheelhouse")

    # 3. Build sdist inside staged pkg_src via PEP 517 setuptools.build_meta.build_sdist
    sdist_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from setuptools import build_meta; "
                "print(build_meta.build_sdist(sys.argv[1]))"
            ),
            str(sdist_dir),
        ],
        cwd=str(staged_root),
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if sdist_proc.returncode != 0:
        stdout_clean = _sanitize_text((sdist_proc.stdout or "")[-800:])
        stderr_clean = _sanitize_text((sdist_proc.stderr or "")[-800:])
        errors.append(
            f"setuptools.build_meta.build_sdist failed (returncode={sdist_proc.returncode}): "
            f"stdout={stdout_clean!r} stderr={stderr_clean!r}"
        )

    sdist_files = sorted(sdist_dir.glob("*.tar.gz"))
    if not sdist_files:
        errors.append("No .tar.gz sdist produced in sdist directory")

    wheel_filename = ""
    wheel_bytes = 0
    wheel_contents: list[str] = []
    if wheel_files:
        whl_path = wheel_files[0]
        wheel_filename = whl_path.name
        wheel_bytes = whl_path.stat().st_size
        with zipfile.ZipFile(whl_path, "r") as zf:
            wheel_contents = sorted(zf.namelist())
            zf.extractall(wheel_site_dir)

    sdist_filename = ""
    sdist_bytes = 0
    sdist_file_count = 0
    if sdist_files:
        sdist_path = sdist_files[0]
        sdist_filename = sdist_path.name
        sdist_bytes = sdist_path.stat().st_size
        with tarfile.open(sdist_path, "r:gz") as tf:
            sdist_file_count = sum(1 for m in tf.getmembers() if m.isfile())

    if wheel_contents and not any("tan_tissue/" in entry for entry in wheel_contents):
        errors.append("Built wheel does not contain 'tan_tissue/' package files")

    # 4. Disk-extracted fresh import (no zipimport because @njit(cache=True) requires filesystem)
    fresh_tan: dict[str, Any] = {"passed": False}
    fresh_sdk: dict[str, Any] = {"passed": False}

    if wheel_files and not errors:
        # Import tan_tissue, studio_sdk, and spatial_omics_bridge strictly from extracted wheel_site (NO repo_root on sys.path).
        import_probe = (
            "import sys\n"
            "from pathlib import Path\n"
            "site_dir = Path(sys.argv[1]).resolve()\n"
            "sys.path.insert(0, str(site_dir))\n"
            "import tan_tissue\n"
            "from tan_tissue.models import M3TANCell, count_parameters\n"
            "from tan_tissue.hard_rollout import HardDiscreteSimulator\n"
            "import tan_tissue.cli\n"
            "mod_file = Path(tan_tissue.__file__).resolve()\n"
            "assert mod_file.is_relative_to(site_dir), 'tan_tissue imported outside wheel_site'\n"
            "print('REL_FILE=' + mod_file.relative_to(site_dir).as_posix())\n"
            "print('VERSION=' + str(tan_tissue.__version__))\n"
            "print('M3_PARAMS=' + str(count_parameters(M3TANCell())))\n"
            "import studio_sdk\n"
            "sdk_file = Path(studio_sdk.__file__).resolve()\n"
            "assert sdk_file.is_relative_to(site_dir), 'studio_sdk imported outside wheel_site'\n"
            "presets = studio_sdk.list_presets()\n"
            "print('SDK_REL=' + sdk_file.relative_to(site_dir).as_posix())\n"
            "print('PRESET_COUNT=' + str(len(presets)))\n"
            "import spatial_omics_bridge\n"
            "sob_file = Path(spatial_omics_bridge.__file__).resolve()\n"
            "assert sob_file.is_relative_to(site_dir), 'spatial_omics_bridge imported outside wheel_site'\n"
        )
        probe_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                import_probe,
                str(wheel_site_dir),
                str(_REPO_ROOT),
            ],
            cwd=str(run_tmp),
            env=_clean_env({"PYTHONPATH": str(wheel_site_dir)}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if probe_proc.returncode == 0:
            kv: dict[str, str] = {}
            for line in probe_proc.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    kv[k.strip()] = v.strip()
            fresh_tan = {
                "passed": bool(kv.get("REL_FILE")),
                "imported_rel_path": kv.get("REL_FILE", ""),
                "version": kv.get("VERSION", ""),
                "m3_params": int(kv["M3_PARAMS"]) if "M3_PARAMS" in kv else None,
                "zipimport_avoided": True,
            }
            preset_count = int(kv["PRESET_COUNT"]) if "PRESET_COUNT" in kv else None
            sdk_passed = bool(kv.get("SDK_REL")) and preset_count == 9
            if preset_count != 9:
                errors.append(
                    f"Expected studio_sdk.list_presets() count == 9, got {preset_count!r}"
                )
            fresh_sdk = {
                "passed": sdk_passed,
                "imported_rel_path": kv.get("SDK_REL", ""),
                "preset_count": preset_count,
            }
        else:
            stdout_clean = _sanitize_text((probe_proc.stdout or "")[-800:])
            stderr_clean = _sanitize_text((probe_proc.stderr or "")[-800:])
            err_msg = f"returncode={probe_proc.returncode}: stdout={stdout_clean!r} stderr={stderr_clean!r}"
            fresh_tan = {"passed": False, "error": err_msg}
            fresh_sdk = {"passed": False, "error": err_msg}
            errors.append(f"Fresh wheel / studio_sdk import failed ({err_msg})")

    return {
        "passed": len(errors) == 0 and fresh_tan.get("passed", False) and fresh_sdk.get("passed", False),
        "staging_rel_dir": f"docs/_build_tmp/{run_tmp.name}/pkg_src",
        "staged_files": staged_files,
        "wheel_filename": wheel_filename,
        "wheel_bytes": wheel_bytes,
        "wheel_file_count": len(wheel_contents),
        "wheel_contents": wheel_contents,
        "sdist_filename": sdist_filename,
        "sdist_bytes": sdist_bytes,
        "sdist_file_count": sdist_file_count,
        "fresh_import_tan_tissue": fresh_tan,
        "fresh_import_studio_sdk": fresh_sdk,
        "errors": errors,
    }


def check_build_docs() -> dict[str, Any]:
    errors: list[str] = []
    if not _BUILD_DOCS_PATH.is_file():
        return {
            "passed": False,
            "script": "docs/build_docs.py",
            "returncode": None,
            "elapsed_s": 0.0,
            "errors": ["Missing docs/build_docs.py"],
        }

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-B", str(_BUILD_DOCS_PATH)],
        cwd=str(_REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0:
        stdout_clean = _sanitize_text((proc.stdout or "")[-800:])
        stderr_clean = _sanitize_text((proc.stderr or "")[-800:])
        errors.append(
            f"build_docs.py failed (returncode={proc.returncode}): "
            f"stdout={stdout_clean!r} stderr={stderr_clean!r}"
        )

    if not _INDEX_HTML_PATH.is_file() or _INDEX_HTML_PATH.stat().st_size == 0:
        errors.append("docs/index.html missing or empty after build_docs.py")
    if not _MANIFEST_PATH.is_file() or _MANIFEST_PATH.stat().st_size == 0:
        errors.append("docs/site_manifest.json missing or empty after build_docs.py")

    return {
        "passed": len(errors) == 0,
        "script": "docs/build_docs.py",
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "index_html_bytes": _INDEX_HTML_PATH.stat().st_size
        if _INDEX_HTML_PATH.is_file()
        else 0,
        "site_manifest_bytes": _MANIFEST_PATH.stat().st_size
        if _MANIFEST_PATH.is_file()
        else 0,
        "errors": errors,
    }


def check_docs_v2_sync() -> dict[str, Any]:
    errors: list[str] = []
    subchecks: dict[str, bool] = {
        "lean4_18_of_18": False,
        "presets_9": False,
        "web_lab_5_modes": False,
        "million_cell_scale": False,
        "deploy_kit": False,
        "sota_leaderboard_6": False,
    }

    if not _MANIFEST_PATH.is_file():
        errors.append("Missing docs/site_manifest.json")
    if not _INDEX_HTML_PATH.is_file():
        errors.append("Missing docs/index.html")
    if errors:
        return {"passed": False, "checks": subchecks, "errors": errors}

    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    html_raw = _INDEX_HTML_PATH.read_text(encoding="utf-8")
    html_text = html_lib.unescape(html_raw)

    # 1. Lean 4 18/18 cloud-kernel verification
    lean_err_start = len(errors)
    cert = (
        json.loads(_CERT_PATH.read_text(encoding="utf-8"))
        if _CERT_PATH.is_file()
        else {}
    )
    cert_sum = cert.get("summary", {})
    m_lean = manifest.get("lean4_certificate_summary", {})
    m_lean_files = manifest.get("lean4_disk_files", [])

    if m_lean.get("total_files") != 18 or cert_sum.get("total_files") != 18:
        errors.append(
            f"Expected Lean 4 total_files == 18, got manifest={m_lean.get('total_files')} cert={cert_sum.get('total_files')}"
        )
    if m_lean.get("total_lines") != 20756 or cert_sum.get("total_lines") != 20756:
        errors.append(
            f"Expected Lean 4 total_lines == 20756, got manifest={m_lean.get('total_lines')}"
        )
    if (
        m_lean.get("total_theorems_and_lemmas_declared") != 390
        or cert_sum.get("total_theorems_and_lemmas_declared") != 390
    ):
        errors.append(
            f"Expected Lean 4 declared == 390, got manifest={m_lean.get('total_theorems_and_lemmas_declared')}"
        )
    if m_lean.get("sorry_count") != 0 or m_lean.get("disk_total_sorry_count") != 0:
        errors.append("Expected Lean 4 sorry_count == 0")
    if m_lean.get("cloud_kernel_run_id") != 52124725552:
        errors.append(
            f"Expected cloud_kernel_run_id == 52124725552, got {m_lean.get('cloud_kernel_run_id')}"
        )
    if len(m_lean_files) != 18 or not all(
        f.get("certificate_sha256_match") and f.get("sorry_count") == 0
        for f in m_lean_files
    ):
        errors.append("Expected 18/18 SHA-256 verified Lean 4 modules in manifest")
    for token in ("18/18", "20,756", "390", "173", "52124725552", "0 sorry"):
        if token not in html_text:
            errors.append(f"docs/index.html missing Lean 4 v2.1 token {token!r}")
    subchecks["lean4_18_of_18"] = len(errors) == lean_err_start

    # 2. 9 Studio Presets
    presets_err_start = len(errors)
    disk_preset_names = (
        sorted(p.stem for p in _PRESETS_DIR.glob("*.json"))
        if _PRESETS_DIR.is_dir()
        else []
    )
    m_presets = manifest.get("presets", [])
    m_preset_names = sorted(str(p.get("name", "")) for p in m_presets)
    if len(disk_preset_names) != 9 or m_preset_names != disk_preset_names:
        errors.append(
            f"Expected 9 Studio presets matching disk, got {len(m_preset_names)} vs {len(disk_preset_names)}"
        )
    if "9 Presets" not in html_text and "9 Studio Presets" not in html_text:
        errors.append("docs/index.html missing 9 Studio Presets marker")
    if "5 Presets" in html_text:
        errors.append("docs/index.html still contains stale '5 Presets' string")
    for pname in disk_preset_names:
        if pname not in html_text:
            errors.append(f"docs/index.html missing preset {pname!r}")
    subchecks["presets_9"] = len(errors) == presets_err_start

    # 3. 5-Mode Web Lab v2
    weblab_err_start = len(errors)
    web_lab = manifest.get("frontier", {}).get("web_lab_v2", {})
    if web_lab.get("n_modes") != 5 or len(web_lab.get("modes", [])) != 5:
        errors.append(
            f"Expected 5-mode Web Lab in manifest, got n_modes={web_lab.get('n_modes')}"
        )
    if web_lab.get("n_weight_bundles") != 4:
        errors.append(
            f"Expected 4 Web Lab weight bundles, got {web_lab.get('n_weight_bundles')}"
        )
    if "1.25e-7" not in str(web_lab.get("js_pytorch_parity_bound", "")):
        errors.append("Expected '< 1.25e-7' JS-vs-PyTorch parity bound in manifest")
    if "5 Modes" not in html_text and "5-Mode" not in html_text:
        errors.append("docs/index.html missing 5-Mode Web Lab marker")
    if "< 1.25e-7" not in html_text:
        errors.append("docs/index.html missing '< 1.25e-7' Web Lab parity bound")
    if "3-Mode Offline" in html_text:
        errors.append("docs/index.html still contains stale '3-Mode Offline' string")
    subchecks["web_lab_5_modes"] = len(errors) == weblab_err_start

    # 4. 1,000,000-cell SoA Engine & GPU Kernels
    mcs_err_start = len(errors)
    mcs = manifest.get("million_cell_scale", {})
    mcs_disk = (
        json.loads(_MILLION_SCALE_PATH.read_text(encoding="utf-8"))
        if _MILLION_SCALE_PATH.is_file()
        else {}
    )
    scaling = mcs.get("scaling", {})
    parity = mcs.get("parity", {})
    roofline = mcs.get("roofline", {})
    if scaling.get("micro_1m_m_cells_per_s") != 4.46:
        errors.append(
            f"Expected micro_1m_m_cells_per_s == 4.46, got {scaling.get('micro_1m_m_cells_per_s')}"
        )
    if scaling.get("coupled_1m_m_cells_per_s") != 1.32:
        errors.append(
            f"Expected coupled_1m_m_cells_per_s == 1.32, got {scaling.get('coupled_1m_m_cells_per_s')}"
        )
    if scaling.get("array_memory_mb_1m") != 140.16:
        errors.append(
            f"Expected array_memory_mb_1m == 140.16, got {scaling.get('array_memory_mb_1m')}"
        )
    if roofline.get("smem_residency_pct") != 1.7639:
        errors.append(
            f"Expected smem_residency_pct == 1.7639, got {roofline.get('smem_residency_pct')}"
        )
    exp_err = parity.get("exp_euler_max_abs_err")
    disk_exp_err = (
        mcs_disk.get("bench_m1_parity", {}).get("exp_euler", {}).get("max_abs_err")
    )
    if not isinstance(exp_err, (int, float)) or abs(exp_err - 2.980232238769531e-7) > 1e-10:
        errors.append(f"Unexpected 1M parity exp_euler_max_abs_err={exp_err!r}")
    if isinstance(disk_exp_err, (int, float)) and abs(exp_err - disk_exp_err) > 1e-12:
        errors.append("Manifest 1M parity error does not match results_million_scale.json")
    if mcs.get("tissue_1m", {}).get("R_cons") != 0.0:
        errors.append("Expected 1M tissue R_cons == 0.0")
    for token in (
        "4.46",
        "1.32",
        "140.16",
        "2.98e-",
        "1.7639",
        "m3_tan_cell_fused.cu",
        "m3_tan_cell_triton.py",
    ):
        if token not in html_text:
            errors.append(f"docs/index.html missing 1M-cell token {token!r}")
    subchecks["million_cell_scale"] = len(errors) == mcs_err_start

    # 5. Deploy Kit
    deploy_err_start = len(errors)
    dep = manifest.get("deploy", {})
    if dep.get("launcher") != "deploy/launch_tan_lab.py":
        errors.append("Manifest deploy.launcher mismatch")
    if "/api/status" not in (dep.get("routes") or []):
        errors.append("Manifest deploy.routes missing '/api/status'")
    for token in (
        "launch_tan_lab.py",
        "/api/status",
        "docker-compose.yml",
        "environment.yml",
        "quickstart.ps1",
        "quickstart.sh",
    ):
        if token not in html_text:
            errors.append(f"docs/index.html missing deploy token {token!r}")
    subchecks["deploy_kit"] = len(errors) == deploy_err_start

    # 6. 6-model SOTA Leaderboard
    lb_err_start = len(errors)
    lb = manifest.get("leaderboard", {})
    lb_disk = (
        json.loads(_LEADERBOARD_PATH.read_text(encoding="utf-8"))
        if _LEADERBOARD_PATH.is_file()
        else {}
    )
    ranking = lb.get("ranking", [])
    if len(ranking) != 6 or len(lb_disk.get("ranking", [])) != 6:
        errors.append(f"Expected 6 models in SOTA leaderboard, got {len(ranking)}")
    by_id = {r.get("model_id"): r for r in ranking}
    m3_lb = by_id.get("M3TANCell", {})
    pnca_lb = by_id.get("ParticleNCA", {})
    if m3_lb.get("ood_nrmse_mean") != 0.2111 or m3_lb.get("conservation_violation_rate") != 0.0:
        errors.append("Manifest leaderboard M3TANCell metrics mismatch")
    if pnca_lb.get("conservation_violation_rate") != 1.0:
        errors.append("Manifest leaderboard ParticleNCA violation rate mismatch")
    for token in ("0.2111", "ParticleNCA", "M3TANCell"):
        if token not in html_text:
            errors.append(f"docs/index.html missing leaderboard token {token!r}")
    subchecks["sota_leaderboard_6"] = len(errors) == lb_err_start

    return {
        "passed": len(errors) == 0,
        "checks": subchecks,
        "errors": errors,
    }


def check_examples_smoke(run_tmp: Path) -> dict[str, Any]:
    errors: list[str] = []
    examples_cwd = run_tmp / "examples_cwd"
    examples_cwd.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, list[str], bool]] = [
        ("01_quickstart_spheroid.py", ["578", "R_cons"], True),
        ("02_studio_sdk_paraview.py", ["R_cons", "vtk"], True),
        ("03_multiorgan_showcase.py", ["R_cons", "802", "699", "692", "709"], True),
        ("04_verify_lean4_certificate.py", ["18", "sorry"], False),
        (
            "05_million_cell_and_sweep.py",
            ["50000", "M cells/s", "R_cons", "sweep_report.html"],
            True,
        ),
    ]

    script_results: list[dict[str, Any]] = []
    for fname, req_tokens, check_rcons in specs:
        script_path = _EXAMPLES_DIR / fname
        if not script_path.is_file():
            err = f"Missing example script: docs/examples/{fname}"
            errors.append(err)
            script_results.append(
                {
                    "file": f"docs/examples/{fname}",
                    "passed": False,
                    "returncode": None,
                    "elapsed_s": 0.0,
                    "errors": [err],
                }
            )
            continue

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-B", str(script_path)],
            cwd=str(examples_cwd),
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        elapsed_s = round(time.perf_counter() - t0, 3)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        s_errors: list[str] = []

        if proc.returncode != 0:
            s_errors.append(
                f"returncode={proc.returncode}: "
                f"stdout={_sanitize_text(stdout[-600:])!r} "
                f"stderr={_sanitize_text(stderr[-600:])!r}"
            )
        else:
            low_out = stdout.lower()
            for tok in req_tokens:
                if tok.lower() not in low_out:
                    s_errors.append(f"Missing expected output token {tok!r}")
            if check_rcons:
                rcons_vals = re.findall(
                    r"R_cons[^0-9\-\n=:]*(?:==|=|:)\s*([0-9eE.+\-]+)", stdout
                )
                if not rcons_vals:
                    s_errors.append("Missing R_cons=<val> in stdout")
                else:
                    for v in rcons_vals:
                        if float(v) != 0.0:
                            s_errors.append(f"Expected R_cons == 0.0, got {v}")
            if fname == "04_verify_lean4_certificate.py":
                if not re.search(
                    r"(0\s+sorry|sorry[_ ]?count\s*[=:]\s*0|sorry\s*[=:]\s*0)",
                    stdout,
                    re.IGNORECASE,
                ):
                    s_errors.append("Missing zero-sorry confirmation in 04 output")

        errors.extend(f"{fname}: {e}" for e in s_errors)
        script_results.append(
            {
                "file": f"docs/examples/{fname}",
                "passed": len(s_errors) == 0,
                "returncode": proc.returncode,
                "elapsed_s": elapsed_s,
                "errors": s_errors,
            }
        )

    return {
        "passed": len(errors) == 0,
        "cwd_rel": f"docs/_build_tmp/{run_tmp.name}/examples_cwd",
        "scripts_count": len(script_results),
        "scripts": script_results,
        "errors": errors,
    }


def check_html_hygiene() -> dict[str, Any]:
    errors: list[str] = []
    leak_patterns = _composed_leak_patterns()
    scanned_suffixes = {".html", ".json", ".py", ".md", ".css", ".js"}

    leaks: list[str] = []
    scanned_rel_files: list[str] = []
    candidate_paths: list[Path] = []
    for root, dirs, files in os.walk(_DOCS_DIR):
        dirs[:] = sorted(d for d in dirs if d not in {"_build_tmp", "__pycache__"})
        for fname in sorted(files):
            candidate_paths.append(Path(root) / fname)

    for path in sorted(candidate_paths):
        if path.suffix.lower() not in scanned_suffixes:
            continue
        if path.resolve() == _AUDIT_JSON_PATH.resolve():
            # Skip previous audit output; current payload is scanned prior to write.
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        scanned_rel_files.append(rel)
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pat in leak_patterns:
            match = pat.search(text)
            if match:
                leaks.append(f"{rel}: matched {label}")

    if leaks:
        errors.append(f"Personal path or username leak detected in {len(leaks)} location(s)")

    if not _INDEX_HTML_PATH.is_file():
        errors.append("Missing docs/index.html")
        return {
            "passed": False,
            "index_html_present": False,
            "index_html_rel_path": "docs/index.html",
            "external_cdn_count": None,
            "module_script_count": None,
            "external_css_ref_count": None,
            "external_fetch_count": None,
            "broken_anchor_count": None,
            "parent_relative_href_count": None,
            "leaked_personal_path_count": len(leaks),
            "leaked_files": leaks,
            "scanned_files_count": len(scanned_rel_files),
            "errors": errors,
        }

    html_text = _INDEX_HTML_PATH.read_text(encoding="utf-8")
    parser = _HtmlHygieneParser()
    parser.feed(html_text)
    parser.close()

    css_text = "\n".join(parser.style_blocks)
    css_import_hits = re.findall(
        r"@import\s+url\s*\(\s*['\"]?(?:https?:)?//", css_text, re.IGNORECASE
    )
    css_url_hits = re.findall(
        r"url\s*\(\s*['\"]?(?:https?:)?//", css_text, re.IGNORECASE
    )
    fetch_hits = re.findall(
        r"\bfetch\s*\(\s*['\"](?:https?:)?//", html_text, re.IGNORECASE
    )

    broken_anchors = [a for a in parser.anchor_hrefs if a not in parser.ids]
    external_css_ref_count = len(css_import_hits) + len(css_url_hits)
    external_fetch_count = len(fetch_hits)
    total_external_cdn_count = (
        len(parser.external_cdn_refs)
        + parser.module_script_count
        + external_css_ref_count
        + external_fetch_count
    )

    if total_external_cdn_count != 0:
        errors.append(
            f"External CDN / module / fetch references found ({total_external_cdn_count})"
        )
    if broken_anchors:
        errors.append(f"Broken internal anchors: {broken_anchors[:10]}")
    if parser.parent_hrefs:
        errors.append(f"Parent-traversal hrefs found: {parser.parent_hrefs[:10]}")

    return {
        "passed": len(errors) == 0,
        "index_html_present": True,
        "index_html_rel_path": "docs/index.html",
        "index_html_bytes": _INDEX_HTML_PATH.stat().st_size,
        "external_cdn_count": total_external_cdn_count,
        "external_tag_refs": parser.external_cdn_refs,
        "module_script_count": parser.module_script_count,
        "external_css_ref_count": external_css_ref_count,
        "external_fetch_count": external_fetch_count,
        "anchor_link_count": len(parser.anchor_hrefs),
        "broken_anchor_count": len(broken_anchors),
        "broken_anchors": broken_anchors,
        "parent_relative_href_count": len(parser.parent_hrefs),
        "parent_relative_hrefs": parser.parent_hrefs,
        "leaked_personal_path_count": len(leaks),
        "leaked_files": leaks,
        "scanned_files_count": len(scanned_rel_files),
        "errors": errors,
    }


def check_playwright_smoke() -> dict[str, Any]:
    if not _INDEX_HTML_PATH.is_file():
        return {
            "status": "failed",
            "reason": "Missing docs/index.html",
            "console_error_count": None,
            "page_error_count": None,
            "external_request_count": None,
        }

    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        return {
            "status": "skipped",
            "reason": _sanitize_text(f"playwright.sync_api unavailable: {exc}"),
        }

    launch_attempts: list[tuple[str, dict[str, Any]]] = [
        ("chromium", dict(headless=True)),
        ("chrome", dict(headless=True, channel="chrome")),
        ("msedge", dict(headless=True, channel="msedge")),
    ]

    with sync_playwright() as pw:
        browser = None
        chosen_channel = ""
        launch_errors: list[str] = []
        for label, kwargs in launch_attempts:
            try:
                browser = pw.chromium.launch(**kwargs)
                chosen_channel = label
                break
            except Exception as exc:
                launch_errors.append(f"{label}: {_sanitize_text(str(exc))}")

        if browser is None:
            return {
                "status": "skipped",
                "reason": "No headless Chromium/Chrome/Edge browser launched",
                "launch_errors": launch_errors,
            }

        console_errors: list[str] = []
        page_errors: list[str] = []
        external_requests: list[str] = []
        checks: dict[str, bool] = {
            "title_non_empty": False,
            "theme_toggle_updated_dom": False,
            "search_filtered_dom": False,
            "calculator_updated_dom": False,
        }
        errors: list[str] = []

        try:
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(_sanitize_text(msg.text))
                if msg.type == "error"
                else None,
            )
            page.on(
                "pageerror",
                lambda exc: page_errors.append(_sanitize_text(str(exc))),
            )
            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if req.url.startswith(("http://", "https://"))
                else None,
            )

            page.goto(_INDEX_HTML_PATH.resolve().as_uri(), wait_until="load")
            page.wait_for_timeout(150)

            title = page.title().strip()
            checks["title_non_empty"] = len(title) > 0
            if not checks["title_non_empty"]:
                errors.append("Document title is empty")

            # Theme toggle check
            theme_btn = page.locator(
                "[data-theme-toggle], #theme-toggle, button[aria-label*='theme' i], "
                "button:has-text('Theme'), button:has-text('Light'), button:has-text('Dark')"
            ).first
            if theme_btn.count() == 1:
                before_theme = page.evaluate(
                    "() => (document.documentElement.getAttribute('data-theme') || '') + '|' "
                    "+ document.documentElement.className + '|' + document.body.className"
                )
                theme_btn.click()
                page.wait_for_timeout(100)
                after_theme = page.evaluate(
                    "() => (document.documentElement.getAttribute('data-theme') || '') + '|' "
                    "+ document.documentElement.className + '|' + document.body.className"
                )
                checks["theme_toggle_updated_dom"] = after_theme != before_theme
                if not checks["theme_toggle_updated_dom"]:
                    errors.append("Theme toggle did not update DOM state")
            else:
                errors.append("Theme toggle button not found")

            # Search input check
            search_input = page.locator(
                "#global-search, input[type='search'], #search-input, #docs-search, input[placeholder*='search' i]"
            ).first
            if search_input.count() == 1:
                search_input.fill("Patankar")
                page.wait_for_timeout(120)
                checks["search_filtered_dom"] = bool(
                    page.evaluate(
                        """() => {
                            const status = document.querySelector('#search-status, #search-results, [data-search-results], .search-results');
                            if (status && status.innerText.trim().length > 0) return true;
                            const hidden = document.querySelectorAll('[data-search-item].hidden-by-search, [data-search-item].hidden, [data-search-item][hidden], .searchable.hidden, section.search-hidden');
                            return hidden.length > 0;
                        }"""
                    )
                )
                search_input.fill("")
                page.wait_for_timeout(80)
                if not checks["search_filtered_dom"]:
                    errors.append("Search input did not filter or populate results")
            else:
                errors.append("Search input not found")

            # Calculator widget check (supports segmented scale buttons or <select>)
            model_select = page.locator(
                "#calc-model, select[name*='model' i], select[data-calc='model']"
            ).first
            cells_select = page.locator(
                "#calc-cells, select[name*='cell' i], select[data-calc='cells']"
            ).first
            scale_btns = page.locator("#calc-scale-group button[data-n], #calc-scale-group .seg-btn")
            calc_output = page.locator(
                "#calc-kpi-grid, #calc-output, #calculator-output, [data-calc-output], #calculator"
            ).first
            if model_select.count() == 1 and calc_output.count() == 1 and (
                scale_btns.count() >= 2 or cells_select.count() == 1
            ):
                model_opts = model_select.locator("option").all_text_contents()
                if len(model_opts) >= 2:
                    if scale_btns.count() >= 2:
                        scale_btns.first.click()
                        page.wait_for_timeout(80)
                        t_low = calc_output.inner_text()
                        scale_btns.last.click()
                        page.wait_for_timeout(80)
                        t_high = calc_output.inner_text()
                    else:
                        cell_opts = cells_select.locator("option").all_text_contents()
                        if len(cell_opts) < 2:
                            t_low = t_high = ""
                            errors.append("Calculator cell selector has fewer than 2 options")
                        else:
                            cells_select.select_option(index=0)
                            page.wait_for_timeout(80)
                            t_low = calc_output.inner_text()
                            cells_select.select_option(index=len(cell_opts) - 1)
                            page.wait_for_timeout(80)
                            t_high = calc_output.inner_text()

                    model_select.select_option(index=len(model_opts) - 1)
                    page.wait_for_timeout(80)
                    t_model = calc_output.inner_text()
                    checks["calculator_updated_dom"] = bool(t_low and t_high) and (
                        t_high != t_low
                    ) and (t_model != t_high)
                    if not checks["calculator_updated_dom"]:
                        errors.append(
                            "Calculator widget did not update DOM on cell-count/model changes"
                        )
                else:
                    errors.append("Calculator model selector has fewer than 2 options")
            else:
                errors.append("Calculator widget elements not found")

            if console_errors:
                errors.append(f"Console errors ({len(console_errors)})")
            if page_errors:
                errors.append(f"Page errors ({len(page_errors)})")
            if external_requests:
                errors.append(f"External HTTP requests ({len(external_requests)})")

            passed = (
                len(errors) == 0
                and all(checks.values())
                and len(console_errors) == 0
                and len(page_errors) == 0
                and len(external_requests) == 0
            )
            return {
                "status": "passed" if passed else "failed",
                "browser_channel": chosen_channel,
                "title": title,
                "console_error_count": len(console_errors),
                "console_errors": console_errors,
                "page_error_count": len(page_errors),
                "page_errors": page_errors,
                "external_request_count": len(external_requests),
                "external_requests": external_requests,
                "checks": checks,
                "errors": errors,
            }
        finally:
            browser.close()


def run_audit() -> dict[str, Any]:
    build_docs_check = check_build_docs()
    _BUILD_TMP.mkdir(parents=True, exist_ok=True)
    run_tmp = Path(tempfile.mkdtemp(prefix="run_", dir=_BUILD_TMP))
    try:
        pep621 = check_pep621_metadata()
        docs_v2_sync = check_docs_v2_sync()
        wheel_sdist = check_wheel_sdist_dry_run(run_tmp)
        examples_smoke = check_examples_smoke(run_tmp)
        html_hygiene = check_html_hygiene()
        playwright_smoke = check_playwright_smoke()
    finally:
        _rmtree_force(run_tmp)
        if _BUILD_TMP.exists():
            try:
                _BUILD_TMP.rmdir()
            except OSError:
                _rmtree_force(_BUILD_TMP)

    all_passed = bool(
        build_docs_check.get("passed")
        and pep621.get("passed")
        and docs_v2_sync.get("passed")
        and wheel_sdist.get("passed")
        and examples_smoke.get("passed")
        and html_hygiene.get("passed")
        and playwright_smoke.get("status") == "passed"
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "package_name": "tan-tissue",
        "all_passed": all_passed,
        "run_tmp_cleaned": not run_tmp.exists(),
        "build_tmp_cleaned": not _BUILD_TMP.exists(),
        "build_docs_check": build_docs_check,
        "pep621_metadata": pep621,
        "docs_v2_sync": docs_v2_sync,
        "wheel_sdist_dry_run": wheel_sdist,
        "examples_smoke": examples_smoke,
        "html_hygiene": html_hygiene,
        "playwright_smoke": playwright_smoke,
    }

    # Verify serialized audit JSON itself has zero leaked personal paths/usernames.
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    self_leaks: list[str] = []
    for label, pat in _composed_leak_patterns():
        if pat.search(serialized):
            self_leaks.append(label)
    if self_leaks:
        report["all_passed"] = False
        report.setdefault("self_hygiene_errors", []).append(
            f"Audit JSON matched leak patterns: {self_leaks}"
        )
        serialized = json.dumps(report, indent=2, ensure_ascii=False)

    _AUDIT_JSON_PATH.write_text(serialized + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run_audit()
    b = report["build_docs_check"]
    print(
        f"build_docs_check: passed={b['passed']} "
        f"rc={b.get('returncode')} ({b.get('elapsed_s')}s)"
    )
    print(f"pep621_metadata: passed={report['pep621_metadata']['passed']}")
    d = report["docs_v2_sync"]
    print(f"docs_v2_sync: passed={d['passed']} checks={d.get('checks')}")
    w = report["wheel_sdist_dry_run"]
    print(
        f"wheel_sdist_dry_run: passed={w['passed']} "
        f"wheel={w.get('wheel_filename')} ({w.get('wheel_file_count')} files, {w.get('wheel_bytes')} B) "
        f"sdist={w.get('sdist_filename')} ({w.get('sdist_file_count')} files, {w.get('sdist_bytes')} B) "
        f"presets={w.get('fresh_import_studio_sdk', {}).get('preset_count')}"
    )
    e = report["examples_smoke"]
    print(
        f"examples_smoke: passed={e['passed']} "
        f"scripts={e.get('scripts_count')}"
    )
    h = report["html_hygiene"]
    print(
        f"html_hygiene: passed={h['passed']} "
        f"external_cdn_count={h.get('external_cdn_count')} "
        f"broken_anchor_count={h.get('broken_anchor_count')} "
        f"parent_relative_href_count={h.get('parent_relative_href_count')} "
        f"leaked_personal_path_count={h.get('leaked_personal_path_count')}"
    )
    p = report["playwright_smoke"]
    print(
        f"playwright_smoke: status={p.get('status')} "
        f"channel={p.get('browser_channel', 'n/a')}"
    )
    print(f"all_passed={report['all_passed']} -> docs/packaging_audit.json")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
