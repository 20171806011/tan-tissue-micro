"""Black-box acceptance and regression tests for the ``deploy/`` kit."""

from __future__ import annotations

import getpass
import http.client
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

DEPLOY_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEPLOY_DIR.parent

EXPECTED_DEPLOY_FILES = (
    "launch_tan_lab.py",
    "Dockerfile",
    "docker-compose.yml",
    "environment.yml",
    "quickstart.ps1",
    "quickstart.sh",
    "README.md",
    "test_deploy.py",
)

GENERIC_USERNAMES = frozenset(
    {"root", "runner", "user", "admin", "administrator", "ubuntu", "tanuser"}
)

# Dynamically constructed patterns so this test module contains zero literal PII tokens.
_BSLASH = chr(92)
_ESC_BSLASH = re.escape(_BSLASH)
_FSLASH = "/"
_DRIVE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[" + _FSLASH + _ESC_BSLASH + r"]"
)
_UNIX_PERSONAL_PATH_RE = re.compile(
    r"/(?:" + "Us" + "ers|" + "ho" + "me)/([A-Za-z0-9._-]+)"
)
_UNC_PATH_RE = re.compile(_ESC_BSLASH * 2 + r"[^\s" + _ESC_BSLASH + r"]+")


def _active_personal_usernames() -> list[str]:
    candidates: set[str] = set()
    for getter in (
        getpass.getuser,
        lambda: os.environ.get("USER", ""),
        lambda: os.environ.get("USERNAME", ""),
        lambda: os.environ.get("LOGNAME", ""),
    ):
        try:
            val = getter()
        except Exception:
            val = ""
        if val:
            cleaned = val.strip()
            if len(cleaned) >= 2 and cleaned.lower() not in GENERIC_USERNAMES:
                candidates.add(cleaned)
    return sorted(candidates)


def _find_pii_leaks(text: str, label: str) -> list[str]:
    leaks: list[str] = []
    if _DRIVE_PATH_RE.search(text):
        leaks.append(f"{label}: matched Windows drive path pattern")
    for match in _UNIX_PERSONAL_PATH_RE.finditer(text):
        if match.group(1).lower() not in GENERIC_USERNAMES:
            leaks.append(f"{label}: matched Unix personal home path pattern")
            break
    if _UNC_PATH_RE.search(text):
        leaks.append(f"{label}: matched UNC network path pattern")
    for uname in _active_personal_usernames():
        if uname in text:
            leaks.append(f"{label}: matched local OS username")
    return leaks


def _load_launcher_module():
    launcher_path = DEPLOY_DIR / "launch_tan_lab.py"
    assert launcher_path.is_file(), f"Missing launcher: {launcher_path}"
    spec = importlib.util.spec_from_file_location("launch_tan_lab", launcher_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _http_request(
    port: int, method: str, target: str, host: str = "127.0.0.1"
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, target)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


@pytest.fixture(scope="module")
def live_lab_server():
    launcher = _load_launcher_module()
    server, port = launcher.create_server(
        host="127.0.0.1", port=0, repo_root=REPO_ROOT
    )
    assert server.server_address[0] == "127.0.0.1"
    assert isinstance(port, int) and 1 <= port <= 65535
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_landing_hub_and_web_apps(live_lab_server: int) -> None:
    port = live_lab_server
    status, headers, body = _http_request(port, "GET", "/")
    assert status == 200
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("content-type", "").startswith("text/html")

    html = body.decode("utf-8")
    for expected_link in (
        "/web_lab/index.html",
        "/docs/index.html",
        "/demo_web/index.html",
        "/api/status",
    ):
        assert expected_link in html

    for html_route in (
        "/web_lab/index.html",
        "/docs/index.html",
        "/demo_web/index.html",
    ):
        st, hdrs, payload = _http_request(port, "GET", html_route)
        assert st == 200, f"Expected 200 for {html_route}, got {st}"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("content-type", "").startswith("text/html")
        assert len(payload) > 0

    st_js, hdrs_js, js_body = _http_request(port, "GET", "/demo_web/tan_engine.js")
    assert st_js == 200
    assert hdrs_js.get("x-content-type-options") == "nosniff"
    assert hdrs_js.get("content-type", "").startswith("application/javascript")
    assert len(js_body) > 0

    st_head, hdrs_head, head_body = _http_request(port, "HEAD", "/")
    assert st_head == 200
    assert hdrs_head.get("x-content-type-options") == "nosniff"
    assert head_body == b""


@pytest.mark.parametrize(
    ("route", "expected_mime_prefix"),
    [
        ("/formal_lean4/FORMAL_VERIFICATION_CERTIFICATE.json", "application/json"),
        ("/benchmarks_sota/fig_benchmark_leaderboard.png", "image/png"),
        ("/paper/main.pdf", "application/pdf"),
        ("/studio_sdk/sample_outputs/cells.vtk", "text/plain"),
    ],
)
def test_http_static_mime_types(
    live_lab_server: int, route: str, expected_mime_prefix: str
) -> None:
    status, headers, body = _http_request(live_lab_server, "GET", route)
    assert status == 200
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("content-type", "").startswith(expected_mime_prefix)
    assert len(body) > 0


def test_http_api_status_payload(live_lab_server: int) -> None:
    status, headers, body = _http_request(live_lab_server, "GET", "/api/status")
    assert status == 200
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("content-type", "").startswith("application/json")
    assert headers.get("cache-control") == "no-store"

    raw_json = body.decode("utf-8")
    assert _find_pii_leaks(raw_json, "/api/status") == []

    data: dict[str, Any] = json.loads(raw_json)
    assert data["status"] == "ok"
    assert data["package"]["name"] == "tan-tissue"
    assert data["package"]["version"] == "1.0.0"

    lean4 = data["lean4_verification"]
    assert lean4["available"] is True
    assert lean4["verified_ratio"] == "18/18"
    assert lean4["total_files"] == 18
    assert lean4["kernel_verified_files"] == 18
    assert lean4["sorry_count"] == 0

    million = data["million_cell_scale"]
    assert million["available"] is True
    assert million["n_cells"] == 1000000
    assert million["all_passed"] is True

    presets = data["studio_sdk_presets"]
    assert presets["available"] is True
    assert presets["count"] >= 9

    sota = data["benchmarks_sota"]
    assert sota["available"] is True
    assert sota["model_count"] >= 6


@pytest.mark.parametrize(
    "raw_target",
    [
        "/../../etc/passwd",
        "/web_lab/../../pyproject.toml",
        "/..%2f..%2fpyproject.toml",
        "/%2e%2e/%2e%2e/pyproject.toml",
        "/%252e%252e/%252e%252e/pyproject.toml",
        "/.." + _BSLASH + ".." + _BSLASH + "pyproject.toml",
        "/pyproject.toml::$DATA",
        "/.git/HEAD",
        "/web_lab/",
    ],
)
def test_http_blocks_traversal_hidden_files_and_dir_listing(
    live_lab_server: int, raw_target: str
) -> None:
    status, headers, _ = _http_request(live_lab_server, "GET", raw_target)
    assert status in (403, 404), (
        f"Unsafe status {status} returned for raw target {raw_target!r}"
    )
    assert headers.get("x-content-type-options") == "nosniff"


def test_cli_self_test_subprocess() -> None:
    launcher = DEPLOY_DIR / "launch_tan_lab.py"
    proc = subprocess.run(
        [sys.executable, str(launcher), "--self-test"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"--self-test failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert _find_pii_leaks(proc.stdout + "\n" + proc.stderr, "--self-test output") == []


def test_dockerfile_structure() -> None:
    dockerfile = (DEPLOY_DIR / "Dockerfile").read_text(encoding="utf-8")
    from_lines = [
        line.strip()
        for line in dockerfile.splitlines()
        if line.strip().upper().startswith("FROM ")
    ]
    assert len(from_lines) >= 2, "Expected multi-stage Dockerfile with >= 2 FROM stages"
    assert "WORKDIR " in dockerfile
    assert "COPY " in dockerfile
    assert not re.search(r"^\s*COPY\s+\.\s+", dockerfile, flags=re.MULTILINE), (
        "Dockerfile must use explicit COPY instead of blind 'COPY . ...'"
    )
    assert "download.pytorch.org/whl/cpu" in dockerfile
    normalized_dockerfile = dockerfile.replace(_BSLASH + "\n", " ")
    assert re.search(r"pip\s+install[^\n]*torch", normalized_dockerfile)
    assert re.search(r"pip\s+install[^\n]*numpy", normalized_dockerfile)
    assert "USER tanuser" in dockerfile
    assert "EXPOSE 8765" in dockerfile
    assert "HEALTHCHECK " in dockerfile
    assert "python -m tan_tissue.cli verify" in dockerfile
    assert "launch_tan_lab.py" in dockerfile
    assert _find_pii_leaks(dockerfile, "Dockerfile") == []


def test_docker_compose_and_environment_yaml() -> None:
    compose_raw = (DEPLOY_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    compose_data = yaml.safe_load(compose_raw)
    assert isinstance(compose_data, dict)
    services = compose_data.get("services")
    assert isinstance(services, dict)
    assert "tan-lab" in services
    assert "tan-verify" in services

    tan_lab = services["tan-lab"]
    assert "8765" in json.dumps(tan_lab.get("ports", []))
    assert "launch_tan_lab.py" in json.dumps(tan_lab.get("command", ""))
    assert "healthcheck" in tan_lab

    tan_verify = services["tan-verify"]
    assert "verify" in tan_verify.get("profiles", [])
    assert "tan_tissue.cli verify" in json.dumps(tan_verify.get("command", ""))

    env_raw = (DEPLOY_DIR / "environment.yml").read_text(encoding="utf-8")
    env_data = yaml.safe_load(env_raw)
    assert isinstance(env_data, dict)
    assert env_data.get("name") == "tan-tissue"
    deps = env_data.get("dependencies")
    assert isinstance(deps, list)

    str_deps = [d for d in deps if isinstance(d, str)]
    pip_blocks = [d["pip"] for d in deps if isinstance(d, dict) and "pip" in d]
    assert pip_blocks, "environment.yml must include a pip dependency block"
    pip_entries = [str(item) for block in pip_blocks for item in block]

    for pkg in ("numpy", "scipy", "numba", "matplotlib", "pytest"):
        assert any(re.match(rf"^{pkg}(?:$|[<>=!~])", dep) for dep in str_deps + pip_entries), (
            f"Missing dependency {pkg!r} in environment.yml"
        )
    assert any("torch" in item for item in str_deps + pip_entries)
    assert any(item.strip() == "-e ." for item in pip_entries)


def test_quickstart_ps1_hygiene_and_syntax() -> None:
    ps1_path = DEPLOY_DIR / "quickstart.ps1"
    raw_bytes = ps1_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), "quickstart.ps1 must have no UTF-8 BOM"
    text = raw_bytes.decode("ascii")
    assert text.isascii()

    for flag in ("--verify-only", "--launch", "--benchmark-quick"):
        assert flag in text
    assert "setuptools" in text
    assert text.index("setuptools") < text.index("--no-build-isolation")

    ps_exe = shutil.which("pwsh") or shutil.which("powershell")
    if ps_exe:
        ps_cmd = (
            "$errs = $null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile($env:TAN_TEST_PS1_PATH, [ref]$null, [ref]$errs); "
            "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
        )
        env = os.environ.copy()
        env["TAN_TEST_PS1_PATH"] = str(ps1_path)
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, (
            f"PowerShell parser reported errors:\n{proc.stdout}\n{proc.stderr}"
        )


def _has_real_bash() -> str | None:
    bash_exe = shutil.which("bash")
    if not bash_exe:
        return None
    try:
        probe = subprocess.run(
            [bash_exe, "-c", "echo __real_bash__"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return None
    if probe.returncode == 0 and "__real_bash__" in probe.stdout:
        return bash_exe
    return None


def test_quickstart_sh_hygiene_and_syntax() -> None:
    sh_path = DEPLOY_DIR / "quickstart.sh"
    raw_bytes = sh_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "quickstart.sh must use LF-only line endings"
    text = raw_bytes.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")

    for flag in ("--verify-only", "--launch", "--benchmark-quick"):
        assert flag in text
    assert "setuptools" in text
    assert text.index("setuptools") < text.index("--no-build-isolation")

    bash_exe = _has_real_bash()
    if bash_exe:
        proc = subprocess.run(
            [bash_exe, "-n", str(sh_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, (
            f"bash -n failed:\n{proc.stdout}\n{proc.stderr}"
        )


def test_deploy_readme_present_and_complete() -> None:
    readme = (DEPLOY_DIR / "README.md").read_text(encoding="utf-8")
    assert len(readme.strip()) > 200
    for token in (
        "launch_tan_lab.py",
        "quickstart.ps1",
        "quickstart.sh",
        "environment.yml",
        "Dockerfile",
        "docker-compose.yml",
        "/api/status",
        "/web_lab/index.html",
        "/docs/index.html",
        "/demo_web/index.html",
    ):
        assert token in readme, f"deploy/README.md missing reference to {token!r}"
    assert "setuptools" in readme
    assert re.search(
        r"pip\s+install[^\n]*setuptools.*pip\s+install[^\n]*--no-build-isolation",
        readme,
        flags=re.DOTALL,
    ), "deploy/README.md must install setuptools before pip install --no-build-isolation"


def _raw_http_get_status_and_headers(
    port: int, raw_target: str, host: str = "127.0.0.1"
) -> tuple[int, dict[str, str]]:
    req = (
        f"GET {raw_target} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    with socket.create_connection((host, port), timeout=10) as sock:
        sock.sendall(req)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw_resp = b"".join(chunks)
    head_bytes = raw_resp.split(b"\r\n\r\n", 1)[0]
    lines = head_bytes.decode("latin-1").split("\r\n")
    status_code = int(lines[0].split()[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers


def test_http_post_405_keepalive_no_desync(live_lab_server: int) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", live_lab_server, timeout=10)
    try:
        conn.request(
            "POST",
            "/api/status",
            body=b'{"a":1}',
            headers={"Content-Type": "application/json"},
        )
        resp1 = conn.getresponse()
        _ = resp1.read()
        hdrs1 = {k.lower(): v for k, v in resp1.getheaders()}
        assert resp1.status == 405
        assert hdrs1.get("x-content-type-options") == "nosniff"
        assert hdrs1.get("connection", "").lower() == "close"

        conn.request("GET", "/api/status")
        resp2 = conn.getresponse()
        body2 = resp2.read()
        assert resp2.status == 200
        assert json.loads(body2.decode("utf-8"))["status"] == "ok"
    finally:
        conn.close()


@pytest.mark.parametrize(
    "raw_target",
    [
        "//evil/pyproject.toml",
        "//pyproject.toml",
        "http://evil/pyproject.toml",
    ],
)
def test_http_blocks_non_origin_form_and_double_slash(
    live_lab_server: int, raw_target: str
) -> None:
    launcher = _load_launcher_module()
    st_unit, resolved_path, _ = launcher.resolve_safe_path(REPO_ROOT, raw_target)
    assert st_unit == 403
    assert resolved_path is None

    status, headers = _raw_http_get_status_and_headers(live_lab_server, raw_target)
    assert status == 403
    assert headers.get("x-content-type-options") == "nosniff"


def test_create_server_rejects_bool_port() -> None:
    launcher = _load_launcher_module()
    with pytest.raises(ValueError):
        launcher.create_server(host="127.0.0.1", port=True, repo_root=REPO_ROOT)


def test_build_status_payload_fallback_resilience(tmp_path: Path) -> None:
    launcher = _load_launcher_module()

    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    empty_payload = launcher.build_status_payload(empty_root)
    assert empty_payload["status"] == "ok"
    for section in (
        "lean4_verification",
        "studio_sdk_presets",
        "benchmarks_sota",
        "million_cell_scale",
    ):
        assert empty_payload[section]["available"] is False
    assert _find_pii_leaks(json.dumps(empty_payload), "empty build_status_payload") == []

    bad_root = tmp_path / "malformed_repo"
    bad_files = (
        bad_root / "formal_lean4" / "FORMAL_VERIFICATION_CERTIFICATE.json",
        bad_root / "benchmarks_sota" / "LEADERBOARD.json",
        bad_root / "research_million_cell_scale" / "results_million_scale.json",
        bad_root / "studio_sdk" / "presets" / "broken.json",
    )
    for target in bad_files:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{invalid json", encoding="utf-8")

    bad_payload = launcher.build_status_payload(bad_root)
    assert bad_payload["status"] == "ok"
    for section in (
        "lean4_verification",
        "studio_sdk_presets",
        "benchmarks_sota",
        "million_cell_scale",
    ):
        assert bad_payload[section]["available"] is False
    assert _find_pii_leaks(json.dumps(bad_payload), "malformed build_status_payload") == []


def test_deploy_directory_zero_personal_path_leaks() -> None:
    for expected in EXPECTED_DEPLOY_FILES:
        assert (DEPLOY_DIR / expected).is_file(), f"Missing deliverable: deploy/{expected}"

    all_leaks: list[str] = []
    for path in sorted(DEPLOY_DIR.rglob("*")):
        if not path.is_file():
            continue
        if any(part in ("__pycache__", ".pytest_cache") for part in path.parts):
            continue
        if path.suffix == ".pyc":
            continue
        content = path.read_text(encoding="utf-8")
        rel_label = f"deploy/{path.relative_to(DEPLOY_DIR).as_posix()}"
        all_leaks.extend(_find_pii_leaks(content, rel_label))

    assert all_leaks == [], "Personal path/username leaks detected:\n" + "\n".join(all_leaks)
