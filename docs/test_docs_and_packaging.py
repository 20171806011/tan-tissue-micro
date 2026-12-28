from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import getpass
import html as html_lib
import json
import re
import subprocess
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
FORMAL_DIR = REPO_ROOT / "formal_lean4"
CERT_PATH = FORMAL_DIR / "FORMAL_VERIFICATION_CERTIFICATE.json"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
PRESETS_DIR = REPO_ROOT / "studio_sdk" / "presets"
MILLION_SCALE_PATH = (
    REPO_ROOT / "research_million_cell_scale" / "results_million_scale.json"
)
LEADERBOARD_PATH = REPO_ROOT / "benchmarks_sota" / "LEADERBOARD.json"
EXAMPLES_DIR = DOCS_DIR / "examples"

SUBPROCESS_TIMEOUT = 180


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("NUMBA_THREADING_LAYER", "tbb")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_py(
    script_path: Path,
    cwd: Path | None = None,
    timeout: int = SUBPROCESS_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(script_path)],
        cwd=str(cwd or REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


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
        # Check literal username dynamically without embedding it in source.
        patterns.append(
            ("os_username", re.compile(re.escape(current_user), re.IGNORECASE))
        )
    return patterns


class _DocsHtmlInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.anchor_hrefs: list[str] = []
        self.parent_hrefs: list[str] = []
        self.external_cdn_refs: list[str] = []
        self.module_scripts: list[dict[str, str | None]] = []
        self._in_style = False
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
                self.module_scripts.append(attr_map)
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


def _is_external_url(ref: str) -> bool:
    low = ref.lower()
    return low.startswith("http://") or low.startswith("https://") or low.startswith("//")


# ---------------------------------------------------------------------------
# 1. Portal Builder & Manifest Verification (v2)
# ---------------------------------------------------------------------------
def test_build_docs_generates_portal_and_manifest() -> None:
    build_script = DOCS_DIR / "build_docs.py"
    assert build_script.is_file(), f"Missing {build_script}"

    proc = _run_py(build_script, cwd=REPO_ROOT)
    assert proc.returncode == 0, (
        f"build_docs.py failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    index_html = DOCS_DIR / "index.html"
    manifest_path = DOCS_DIR / "site_manifest.json"
    assert index_html.is_file() and index_html.stat().st_size > 1024
    assert manifest_path.is_file() and manifest_path.stat().st_size > 100

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_top_keys = {
        "generator_version",
        "package",
        "citation",
        "lean4_certificate_summary",
        "lean4_disk_files",
        "presets",
        "models",
        "accounting",
        "leaderboard",
        "million_cell_scale",
        "deploy",
        "frontier",
        "examples",
        "sections",
        "hygiene",
    }
    missing_keys = expected_top_keys - set(manifest.keys())
    assert not missing_keys, f"site_manifest.json missing top-level keys: {sorted(missing_keys)}"

    assert manifest["package"]["version"] == pyproject["project"]["version"] == "1.0.0"

    preset_files = sorted(PRESETS_DIR.glob("*.json"))
    assert len(preset_files) == 9
    assert len(manifest["presets"]) == 9
    assert {p["name"] for p in manifest["presets"]} == {p.stem for p in preset_files}

    cert_summary = manifest["lean4_certificate_summary"]
    expected_cert_summary = cert["summary"]
    assert cert_summary["total_files"] == expected_cert_summary["total_files"] == 18
    assert cert_summary["total_lines"] == expected_cert_summary["total_lines"] == 20756
    assert (
        cert_summary["total_print_axioms_audits"]
        == expected_cert_summary["total_print_axioms_audits"]
        == 173
    )
    assert cert_summary["sorry_count"] == expected_cert_summary["sorry_count"] == 0
    assert cert_summary["admit_count"] == expected_cert_summary["admit_count"] == 0
    assert cert_summary["native_decide_count"] == expected_cert_summary["native_decide_count"] == 0
    assert cert_summary["custom_axiom_count"] == expected_cert_summary["custom_axiom_count"] == 0
    assert (
        cert_summary["total_theorems_and_lemmas_declared"]
        == expected_cert_summary["total_theorems_and_lemmas_declared"]
        == 390
    )
    assert cert_summary["disk_extension_files"] == 0
    assert cert_summary["cloud_kernel_run_id"] == 52124725552

    disk_lean_files = sorted(p.name for p in FORMAL_DIR.glob("*.lean"))
    actual_disk_count = len(disk_lean_files)
    assert actual_disk_count == expected_cert_summary["total_files"] == 18

    manifest_disk = manifest["lean4_disk_files"]
    entries = list(manifest_disk.values()) if isinstance(manifest_disk, dict) else list(manifest_disk)
    assert len(entries) == actual_disk_count

    recorded_names = {
        Path(str(item.get("file") or item.get("path") or item.get("name"))).name
        for item in entries
    }
    assert recorded_names == set(disk_lean_files)

    certified_count = 0
    extension_count = 0
    for item in entries:
        assert item.get("sorry_count", 0) == 0, f"Non-zero sorry in {item}"
        if (
            item.get("in_certificate") is True
            or item.get("certified") is True
            or item.get("status_kind") == "kernel_certified"
            or item.get("status") in {"certified", "kernel_verified"}
        ):
            certified_count += 1
        elif (
            item.get("in_certificate") is False
            or item.get("certified") is False
            or item.get("status_kind") in {"static_clean_extension", "disk_extension"}
            or item.get("status") in {"extension_static_clean", "static_clean", "disk_extension"}
        ):
            extension_count += 1
    assert certified_count == expected_cert_summary["total_files"] == 18
    assert extension_count == actual_disk_count - certified_count == 0

    example_names = [e["filename"] for e in manifest["examples"]]
    assert example_names == [
        "01_quickstart_spheroid.py",
        "02_studio_sdk_paraview.py",
        "03_multiorgan_showcase.py",
        "04_verify_lean4_certificate.py",
        "05_million_cell_and_sweep.py",
    ]


# ---------------------------------------------------------------------------
# 2. All 5 Interactive Examples Execution (from non-repo CWD)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("script_name", "expected_tokens"),
    [
        ("01_quickstart_spheroid.py", ["578", "R_cons"]),
        ("02_studio_sdk_paraview.py", ["R_cons", "vtk"]),
        ("03_multiorgan_showcase.py", ["R_cons", "802", "699", "692", "709"]),
        ("04_verify_lean4_certificate.py", ["18", "sorry"]),
        ("05_million_cell_and_sweep.py", ["50000", "M cells/s", "R_cons", "sweep_report.html"]),
    ],
)
def test_examples_all_run_cleanly(
    script_name: str,
    expected_tokens: list[str],
    tmp_path: Path,
) -> None:
    script_path = EXAMPLES_DIR / script_name
    assert script_path.is_file(), f"Missing example script: {script_path}"

    # Execute from a non-repo CWD to guarantee path bootstrapping independence.
    proc = _run_py(script_path, cwd=tmp_path, timeout=SUBPROCESS_TIMEOUT)
    assert proc.returncode == 0, (
        f"{script_name} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    out = proc.stdout
    for token in expected_tokens:
        assert token.lower() in out.lower(), (
            f"Expected token {token!r} missing in stdout of {script_name}:\n{out}"
        )

    if script_name in {
        "01_quickstart_spheroid.py",
        "02_studio_sdk_paraview.py",
        "03_multiorgan_showcase.py",
        "05_million_cell_and_sweep.py",
    }:
        # Verify printed R_cons value is present and identically zero.
        rcons_matches = re.findall(
            r"R_cons[^0-9\-\n=:]*(?:==|=|:)\s*([0-9eE.+\-]+)", out
        )
        assert len(rcons_matches) >= 1, (
            f"Expected at least one R_cons=<val> match in {script_name} stdout:\n{out}"
        )
        for val_str in rcons_matches:
            assert float(val_str) == 0.0, (
                f"Expected R_cons == 0.0 in {script_name}, got {val_str}"
            )

    if script_name == "04_verify_lean4_certificate.py":
        actual_disk_count = len(list(FORMAL_DIR.glob("*.lean")))
        assert actual_disk_count >= 15
        assert str(actual_disk_count) in out, (
            f"Expected dynamic .lean file count {actual_disk_count} in {script_name} stdout:\n{out}"
        )
        assert re.search(
            r"(0\s+sorry|sorry[_ ]?count\s*[=:]\s*0|sorry\s*[=:]\s*0)",
            out,
            re.IGNORECASE,
        ), f"Expected zero-sorry confirmation in {script_name} stdout:\n{out}"


# ---------------------------------------------------------------------------
# 3. Packaging & Distribution Audit
# ---------------------------------------------------------------------------
def test_verify_packaging_audit() -> None:
    verify_script = DOCS_DIR / "verify_packaging.py"
    assert verify_script.is_file(), f"Missing {verify_script}"

    proc = _run_py(verify_script, cwd=REPO_ROOT, timeout=SUBPROCESS_TIMEOUT)
    assert proc.returncode == 0, (
        f"verify_packaging.py failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    audit_path = DOCS_DIR / "packaging_audit.json"
    assert audit_path.is_file(), f"Missing {audit_path}"

    audit: dict[str, Any] = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["all_passed"] is True
    assert audit["build_docs_check"]["passed"] is True
    assert audit["docs_v2_sync"]["passed"] is True

    dry_run = audit["wheel_sdist_dry_run"]
    assert dry_run["passed"] is True
    assert dry_run["fresh_import_studio_sdk"]["preset_count"] == 9
    wheel_contents = dry_run.get("wheel_contents", [])
    assert len(wheel_contents) > 0
    assert any("tan_tissue/" in entry for entry in wheel_contents)

    examples_smoke = audit["examples_smoke"]
    assert examples_smoke["passed"] is True
    assert examples_smoke["scripts_count"] == 5

    assert audit["html_hygiene"]["passed"] is True
    assert audit["playwright_smoke"]["status"] == "passed"
    assert not (DOCS_DIR / "_build_tmp").exists(), "docs/_build_tmp must be cleaned up"


# ---------------------------------------------------------------------------
# 4. Zero-CDN, Zero-Broken-Anchors, Zero-PII-Leak & v2 Portal Content Tests
# ---------------------------------------------------------------------------
def test_docs_html_zero_cdn_anchors_and_zero_leaks() -> None:
    index_html = DOCS_DIR / "index.html"
    assert index_html.is_file(), f"Missing {index_html}"

    html_text = index_html.read_text(encoding="utf-8")
    inspector = _DocsHtmlInspector()
    inspector.feed(html_text)
    inspector.close()

    assert inspector.external_cdn_refs == [], (
        f"External CDN references found: {inspector.external_cdn_refs}"
    )
    assert inspector.module_scripts == [], (
        f"Disallowed <script type='module'> tags found: {inspector.module_scripts}"
    )
    assert inspector.parent_hrefs == [], (
        f"Parent-traversal ../ hrefs found: {inspector.parent_hrefs}"
    )

    broken_anchors = [
        target for target in inspector.anchor_hrefs if target not in inspector.ids
    ]
    assert broken_anchors == [], f"Broken internal anchors: {broken_anchors}"

    css_text = "\n".join(inspector.style_blocks)
    assert not re.search(r"@import\s+url\s*\(\s*['\"]?(?:https?:)?//", css_text, re.I)
    assert not re.search(r"url\s*\(\s*['\"]?(?:https?:)?//", css_text, re.I)
    assert not re.search(r"\bfetch\s*\(\s*['\"](?:https?:)?//", html_text, re.I)

    leak_patterns = _composed_leak_patterns()
    scanned_suffixes = {".html", ".json", ".py", ".md", ".css", ".js"}
    scanned_files = [
        p
        for p in sorted(DOCS_DIR.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in scanned_suffixes
        and "_build_tmp" not in p.parts
        and "__pycache__" not in p.parts
    ]
    assert len(scanned_files) > 0

    leaks: list[str] = []
    for path in scanned_files:
        content = path.read_text(encoding="utf-8")
        for label, pat in leak_patterns:
            match = pat.search(content)
            if match:
                rel = path.relative_to(REPO_ROOT).as_posix()
                leaks.append(f"{rel}: matched {label} ({match.group(0)!r})")
    assert leaks == [], "Personal path / username leaks detected:\n" + "\n".join(leaks)


def test_docs_v2_portal_content_and_manifest() -> None:
    index_html = DOCS_DIR / "index.html"
    manifest_path = DOCS_DIR / "site_manifest.json"
    assert index_html.is_file() and manifest_path.is_file()

    html_raw = index_html.read_text(encoding="utf-8")
    html_text = html_lib.unescape(html_raw)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mcs_disk = json.loads(MILLION_SCALE_PATH.read_text(encoding="utf-8"))
    lb_disk = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8"))

    # Stale v1 markers must never appear anywhere in v2 portal HTML.
    assert "3-Mode Offline" not in html_text
    assert "5 Presets" not in html_text

    # 1. Lean 4 18/18 live cloud-kernel integration
    for token in ("18/18", "20,756", "390", "173", "52124725552", "0 sorry"):
        assert token in html_text, f"Missing Lean 4 v2.1 token {token!r} in docs/index.html"

    # 2. 1,000,000-cell SoA engine & CUDA/Triton GPU kernels
    mcs = manifest["million_cell_scale"]
    assert mcs["scaling"]["micro_1m_m_cells_per_s"] == 4.46
    assert mcs["scaling"]["coupled_1m_m_cells_per_s"] == 1.32
    assert mcs["scaling"]["array_memory_mb_1m"] == 140.16
    assert mcs["roofline"]["smem_residency_pct"] == 1.7639
    assert mcs["tissue_1m"]["R_cons"] == 0.0
    disk_exp_err = mcs_disk["bench_m1_parity"]["exp_euler"]["max_abs_err"]
    assert abs(mcs["parity"]["exp_euler_max_abs_err"] - disk_exp_err) <= 1e-12

    for token in (
        "4.46",
        "1.32",
        "140.16",
        "2.98e-",
        "1.7639",
        "m3_tan_cell_fused.cu",
        "m3_tan_cell_triton.py",
        "RTX 4090",
        "A100",
        "H100",
    ):
        assert token in html_text, f"Missing 1M-cell / GPU token {token!r} in docs/index.html"
    assert re.search(r"2\.98e-0?7", html_text), "Missing 2.98e-7 parity value in docs/index.html"

    # 3. 5-Mode Zero-Install Web Lab v2
    web_lab = manifest["frontier"]["web_lab_v2"]
    assert web_lab["n_modes"] == 5
    assert len(web_lab["modes"]) == 5
    assert web_lab["n_weight_bundles"] == 4
    assert "1.25e-7" in str(web_lab["js_pytorch_parity_bound"])
    assert "5 Modes" in html_text or "5-Mode" in html_text
    assert re.search(r"<\s*1\.25e-0?7", html_text), "Missing '< 1.25e-7' parity bound in docs/index.html"
    for mode_kw in ("2D Spheroid", "Immune-TME", "3D Spheroid", "Warburg", "Cardiac"):
        assert mode_kw in html_text, f"Missing Web Lab mode keyword {mode_kw!r}"

    # 4. 9 Studio SDK presets + batch sweep + 1M VTK export
    assert "9 Presets" in html_text or "9 Studio Presets" in html_text
    for preset_file in sorted(PRESETS_DIR.glob("*.json")):
        assert preset_file.stem in html_text, f"Missing preset {preset_file.stem!r} in docs/index.html"
    for cli_kw in ("sweep", "sweep_report.html", "--n-cells 1000000"):
        assert cli_kw in html_text, f"Missing Studio SDK v2 CLI token {cli_kw!r}"

    # 5. Deploy kit manifest & portal guides
    deploy = manifest["deploy"]
    assert deploy["launcher"] == "deploy/launch_tan_lab.py"
    assert "/api/status" in deploy["routes"]
    for token in (
        "launch_tan_lab.py",
        "/api/status",
        "docker-compose.yml",
        "environment.yml",
        "quickstart.ps1",
        "quickstart.sh",
    ):
        assert token in html_text, f"Missing deploy token {token!r} in docs/index.html"

    # 6. 6-Model SOTA Leaderboard
    ranking = manifest["leaderboard"]["ranking"]
    assert len(ranking) == len(lb_disk["ranking"]) == 6
    by_id = {r["model_id"]: r for r in ranking}
    assert by_id["M3TANCell"]["ood_nrmse_mean"] == 0.2111
    assert by_id["M3TANCell"]["spatial_shell_hit_rate"] == 1.0
    assert by_id["M3TANCell"]["intermediate_shell_hit_rate"] == 1.0
    assert by_id["M3TANCell"]["conservation_violation_rate"] == 0.0
    assert by_id["ParticleNCA"]["conservation_violation_rate"] == 1.0
    assert by_id["ParticleNCA"]["R_cons_overall_max"] >= 39.36
    for token in ("0.2111", "1.00", "ParticleNCA", "39.36", "S_B1", "S_B5"):
        assert token in html_text, f"Missing SOTA leaderboard token {token!r} in docs/index.html"

    # 7. Corrected module paths and CardiacTANCell d_z=5 in manifest models
    models_by_id = {m["id"]: m for m in manifest["models"]}
    assert models_by_id["FiLMTANCell"]["module"] == "immune_tme_demo.film_tan_model"
    assert models_by_id["MetabolicPKTANCell"]["module"] == "research_phase1b_metabolism.metabolic_pk_model"
    assert models_by_id["ECMVascularTANCell"]["module"] == "research_phase2_ecm_vascular.ecm_q_tensor"
    assert models_by_id["HepatocyteTANCell"]["module"] == "research_phase3a_liver_pk.pbpk_liver_model"
    assert models_by_id["CardiacTANCell"]["d_z"] == 5


def test_quickstart_sdk_snippet_parity_and_execution(tmp_path: Path) -> None:
    index_html = DOCS_DIR / "index.html"
    assert index_html.is_file(), f"Missing {index_html}"
    html_text = index_html.read_text(encoding="utf-8")

    qs_match = re.search(
        r'<section[^>]+id="quickstart"[^>]*>(.*?)</section>',
        html_text,
        re.DOTALL,
    )
    assert qs_match is not None, "Could not locate #quickstart section in docs/index.html"

    code_blocks = re.findall(
        r"<pre[^>]*><code[^>]*>(.*?)</code></pre>",
        qs_match.group(1),
        re.DOTALL,
    )
    sdk_snippets = [
        html_lib.unescape(blk)
        for blk in code_blocks
        if "TriModalTrustMonitor" in blk and "M3TANCell" in blk
    ]
    assert len(sdk_snippets) == 1, (
        f"Expected 1 Quickstart Python SDK snippet in #quickstart, found {len(sdk_snippets)}"
    )
    snippet = sdk_snippets[0]
    assert "evaluate_step" in snippet
    assert ".assess(" not in snippet

    snippet_path = tmp_path / "quickstart_sdk_snippet.py"
    snippet_path.write_text(snippet, encoding="utf-8")

    proc = _run_py(snippet_path, cwd=tmp_path, timeout=SUBPROCESS_TIMEOUT)
    assert proc.returncode == 0, (
        f"Quickstart SDK snippet failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "trusted=True" in proc.stdout
    rcons_matches = re.findall(
        r"R_cons[^0-9\-\n=:]*(?:==|=|:)\s*([0-9eE.+\-]+)", proc.stdout
    )
    assert len(rcons_matches) >= 1
    assert all(float(v) == 0.0 for v in rcons_matches)


def test_portal_content_gate2_regressions() -> None:
    index_html = DOCS_DIR / "index.html"
    manifest_path = DOCS_DIR / "site_manifest.json"
    assert index_html.is_file() and manifest_path.is_file()

    html_text = index_html.read_text(encoding="utf-8")
    manifest_text = manifest_path.read_text(encoding="utf-8")

    # 1. wetlab_extra module path accuracy
    assert "wetlab_extra.pc3_dataset" not in html_text
    assert "wetlab_extra.pc3_dataset" not in manifest_text
    assert "wetlab_extra.load_scratch_data" in html_text
    assert "wetlab_extra.load_scratch_data" in manifest_text

    # 2. research_phase3a_liver_pk partial-gate badge accuracy
    phase3a_path = REPO_ROOT / "research_phase3a_liver_pk" / "results_phase3a.json"
    assert phase3a_path.is_file(), f"Missing {phase3a_path}"
    phase3a = json.loads(phase3a_path.read_text(encoding="utf-8"))
    if phase3a.get("gates", {}).get("all_passed") is False:
        article_cards = re.findall(
            r"<article\b[^>]*>.*?</article>",
            html_text,
            re.DOTALL,
        )
        matched_cards = [
            card for card in article_cards if "research_phase3a_liver_pk/" in card
        ]
        assert len(matched_cards) == 1, (
            f"Expected 1 research_phase3a_liver_pk card in HTML, found {len(matched_cards)}"
        )
        card_html = matched_cards[0]
        assert "pill-amber" in card_html and "PARTIAL" in card_html
        assert "pill-emerald" not in card_html
        assert ">VERIFIED<" not in card_html


# ---------------------------------------------------------------------------
# 5. Playwright Headless file:// End-to-End Interactive Verification
# ---------------------------------------------------------------------------
def _launch_playwright_browser(pw: Any) -> Any:
    launch_attempts = [
        dict(headless=True),
        dict(headless=True, channel="chrome"),
        dict(headless=True, channel="msedge"),
    ]
    last_err: Exception | None = None
    for kwargs in launch_attempts:
        try:
            return pw.chromium.launch(**kwargs)
        except Exception as exc:  # pragma: no cover - browser probe fallback
            last_err = exc
    pytest.skip(f"No headless Chromium/Chrome/Edge available for Playwright: {last_err}")


def test_docs_playwright_file_e2e() -> None:
    pw_api = pytest.importorskip("playwright.sync_api")
    index_html = DOCS_DIR / "index.html"
    assert index_html.is_file(), f"Missing {index_html}"

    console_errors: list[str] = []
    page_errors: list[str] = []
    external_requests: list[str] = []

    with pw_api.sync_playwright() as pw:
        browser = _launch_playwright_browser(pw)
        try:
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.on(
                "request",
                lambda req: external_requests.append(req.url)
                if req.url.startswith(("http://", "https://"))
                else None,
            )

            page.goto(index_html.resolve().as_uri(), wait_until="load")
            page.wait_for_timeout(150)

            assert page.title().strip() != ""
            assert console_errors == [], f"Console errors: {console_errors}"
            assert page_errors == [], f"Page errors: {page_errors}"
            assert external_requests == [], f"External HTTP requests: {external_requests}"

            # (a) Theme toggle switches document theme/class state.
            theme_btn = page.locator(
                "[data-theme-toggle], #theme-toggle, button[aria-label*='theme' i], button:has-text('Theme'), button:has-text('Light'), button:has-text('Dark')"
            ).first
            assert theme_btn.count() == 1, "Theme toggle button not found"
            before_theme = page.evaluate(
                "() => (document.documentElement.getAttribute('data-theme') || '') + '|' + document.documentElement.className + '|' + document.body.className"
            )
            theme_btn.click()
            page.wait_for_timeout(100)
            after_theme = page.evaluate(
                "() => (document.documentElement.getAttribute('data-theme') || '') + '|' + document.documentElement.className + '|' + document.body.className"
            )
            assert after_theme != before_theme, "Theme toggle did not update DOM state"

            # (b) Left sidebar navigation updates active state or scroll position.
            nav_links = page.locator("#sidebar-nav .nav-link")
            assert nav_links.count() >= 6, "Expected at least 6 sidebar navigation links"
            target_link = nav_links.nth(2)
            target_href = target_link.get_attribute("href")
            before_scroll = page.evaluate("() => window.scrollY")
            target_link.click()
            page.wait_for_timeout(150)
            nav_state = page.evaluate(
                """(href) => {
                    const el = document.querySelector(`a[href="${href}"]`);
                    const active = el ? (el.classList.contains('active') || el.getAttribute('aria-current') === 'true' || el.getAttribute('data-active') === 'true') : false;
                    return { scrollY: window.scrollY, active };
                }""",
                target_href,
            )
            assert nav_state["active"] or nav_state["scrollY"] != before_scroll, (
                f"Sidebar navigation click did not update active state or scroll: {nav_state}"
            )

            # (c) Ecosystem explorer tabs (all 6 including deploy) switch visible content.
            eco_tabs = page.locator("#ecosystem [data-tab]")
            tab_keys = [
                eco_tabs.nth(i).get_attribute("data-tab")
                for i in range(eco_tabs.count())
            ]
            assert tab_keys == [
                "core",
                "studio_sdk",
                "web_lab",
                "benchmarks_sota",
                "multiorgan",
                "deploy",
            ], f"Unexpected ecosystem tab keys: {tab_keys}"

            tab_container = page.locator("#ecosystem").first
            for idx, key in enumerate(tab_keys):
                btn = page.locator(f"#ecosystem [data-tab='{key}']").first
                btn.click()
                page.wait_for_timeout(60)
                is_active = btn.evaluate(
                    "el => el.classList.contains('active') && el.getAttribute('aria-selected') === 'true'"
                )
                panel_active = page.locator(
                    f"#ecosystem [data-tab-panel='{key}'].active"
                ).count()
                assert is_active and panel_active == 1, (
                    f"Tab {key!r} (index {idx}) did not activate cleanly"
                )
            deploy_panel_text = tab_container.inner_text()
            assert "launch_tan_lab.py" in deploy_panel_text and "/api/status" in deploy_panel_text
            page.locator("#ecosystem [data-tab='core']").first.click()
            page.wait_for_timeout(60)

            # (d) Copy-to-clipboard button updates button feedback/state cleanly.
            copy_btn = page.locator(
                "button[data-copy], button.copy-btn, button:has-text('Copy')"
            ).first
            assert copy_btn.count() == 1, "Copy-to-clipboard button not found"
            before_copy = copy_btn.inner_text()
            before_copy_state = copy_btn.get_attribute("data-copied")
            copy_btn.click()
            page.wait_for_timeout(100)
            after_copy = copy_btn.inner_text()
            after_copy_state = copy_btn.get_attribute("data-copied")
            assert after_copy != before_copy or after_copy_state != before_copy_state, (
                "Copy button did not update feedback text or state"
            )

            # (e) Client-side search filters results.
            search_input = page.locator("#global-search").first
            assert search_input.count() == 1, "Search input not found"
            search_input.fill("Patankar")
            page.wait_for_timeout(120)
            search_state = page.evaluate(
                """() => {
                    const status = document.querySelector('#search-status');
                    const statusText = status ? status.innerText.trim() : '';
                    const hiddenCount = document.querySelectorAll('[data-search-item].hidden-by-search').length;
                    return { statusText, hiddenCount };
                }"""
            )
            assert search_state["statusText"] != "" and search_state["hiddenCount"] > 0, (
                f"Search input did not filter items or update status: {search_state}"
            )
            search_input.fill("")
            page.wait_for_timeout(80)
            restored_hidden = page.locator("[data-search-item].hidden-by-search").count()
            assert restored_hidden == 0, (
                f"Clearing search did not restore all items (still hidden: {restored_hidden})"
            )

            # (f) Lean 4 Atlas filter works across all 18 cloud-kernel-verified cards.
            lean_cards = page.locator("#lean4-atlas .lean-card")
            assert lean_cards.count() == 18, f"Expected 18 Lean 4 cards, got {lean_cards.count()}"
            lean_filter_btns = page.locator("#lean4-atlas [data-lean-filter]")
            assert lean_filter_btns.count() >= 2
            page.locator("#lean4-atlas [data-lean-filter='kernel_certified']").first.click()
            page.wait_for_timeout(60)
            visible_certified = page.evaluate(
                "() => Array.from(document.querySelectorAll('#lean4-atlas .lean-card')).filter(el => el.style.display !== 'none').length"
            )
            assert visible_certified == 18

            lean_input = page.locator("#lean-filter-input").first
            assert lean_input.count() == 1
            lean_input.fill("Organoid")
            page.wait_for_timeout(60)
            visible_filtered = page.evaluate(
                "() => Array.from(document.querySelectorAll('#lean4-atlas .lean-card')).filter(el => el.style.display !== 'none').length"
            )
            assert 1 <= visible_filtered < 18, f"Unexpected filtered Lean card count: {visible_filtered}"
            lean_input.fill("")
            page.locator("#lean4-atlas [data-lean-filter='all']").first.click()
            page.wait_for_timeout(60)
            visible_restored = page.evaluate(
                "() => Array.from(document.querySelectorAll('#lean4-atlas .lean-card')).filter(el => el.style.display !== 'none').length"
            )
            assert visible_restored == 18

            # (g) Parameter & budget calculator updates DOM across model and cell count (10k -> 10M).
            model_select = page.locator("#calc-model").first
            scale_btns = page.locator("#calc-scale-group .seg-btn[data-n]")
            calc_output = page.locator("#calc-kpi-grid").first
            assert model_select.count() == 1, "Calculator model selector not found"
            assert calc_output.count() == 1, "Calculator output container not found"
            assert scale_btns.count() >= 2, "Calculator cell-count control not found"

            model_options = model_select.locator("option").all_text_contents()
            assert len(model_options) >= 2

            # Verify 1M M3TANCell 2D and 3D VRAM totals include cell_list and match compute_1m_accounting.
            src_dir = str(REPO_ROOT / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from tan_tissue.accounting import compute_1m_accounting

            acc_1m = compute_1m_accounting(1_000_000)
            expected_2d_mb = float(acc_1m["2d"]["memory_bytes"]["total_mb"])
            expected_3d_mb = float(acc_1m["3d"]["memory_bytes"]["total_mb"])

            model_select.select_option("M3TANCell")
            btn_1m = page.locator("#calc-scale-group .seg-btn[data-n='1000000']").first
            assert btn_1m.count() == 1, "1M cell-count button not found"
            btn_1m.click()
            page.wait_for_timeout(80)

            mode_2d_btn = page.locator("#calc-mode-group .seg-btn[data-mode='2d']").first
            mode_3d_btn = page.locator("#calc-mode-group .seg-btn[data-mode='3d']").first
            total_vram_el = page.locator("#calc-total-vram").first
            assert mode_2d_btn.count() == 1 and mode_3d_btn.count() == 1
            assert total_vram_el.count() == 1

            mode_2d_btn.click()
            page.wait_for_timeout(80)
            vram_2d_match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*MB", total_vram_el.inner_text())
            assert vram_2d_match is not None, f"Unexpected 2D VRAM label: {total_vram_el.inner_text()}"
            assert abs(float(vram_2d_match.group(1)) - expected_2d_mb) <= 0.1

            mode_3d_btn.click()
            page.wait_for_timeout(80)
            vram_3d_match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*MB", total_vram_el.inner_text())
            assert vram_3d_match is not None, f"Unexpected 3D VRAM label: {total_vram_el.inner_text()}"
            assert abs(float(vram_3d_match.group(1)) - expected_3d_mb) <= 0.1

            mode_2d_btn.click()
            page.wait_for_timeout(80)

            btn_10k = page.locator("#calc-scale-group .seg-btn[data-n='10000']").first
            btn_10m = page.locator("#calc-scale-group .seg-btn[data-n='10000000']").first
            (btn_10k if btn_10k.count() == 1 else scale_btns.first).click()
            page.wait_for_timeout(80)
            text_10k = calc_output.inner_text()

            (btn_10m if btn_10m.count() == 1 else scale_btns.last).click()
            page.wait_for_timeout(80)
            text_10m = calc_output.inner_text()
            assert text_10m != text_10k, "Calculator DOM did not change between 10k and 10M"

            model_select.select_option(index=len(model_options) - 1)
            page.wait_for_timeout(80)
            text_other_model = calc_output.inner_text()
            assert text_other_model != text_10m, (
                "Calculator DOM did not change when switching model"
            )

            # (h) Mobile viewport (375x812) has zero horizontal grid overflow.
            page.set_viewport_size({"width": 375, "height": 812})
            page.wait_for_timeout(100)
            overflow_px = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow_px <= 2, f"Mobile viewport horizontal overflow detected: {overflow_px}px"

            assert console_errors == [], f"Console errors during interaction: {console_errors}"
            assert page_errors == [], f"Page errors during interaction: {page_errors}"
            assert external_requests == [], f"External requests during interaction: {external_requests}"
        finally:
            browser.close()
