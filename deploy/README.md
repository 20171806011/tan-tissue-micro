# Deployment & Local Lab Launcher (`deploy/`)

Self-contained, cross-platform deployment kit for **`tan-tissue-micro` (`tan-tissue` v1.0.0)**.
All scripts, container definitions, and environment manifests resolve repository paths relatively from the repository root with zero external runtime dependencies for the local web hub.

> **Important:** Unless noted otherwise, run all commands from the **repository root** (parent directory of `deploy/`).

---

## Contents

| File | Purpose |
|---|---|
| `deploy/launch_tan_lab.py` | Pure-stdlib local HTTP server & landing hub (`/`, `/web_lab/index.html`, `/docs/index.html`, `/demo_web/index.html`, `/api/status`) |
| `deploy/quickstart.ps1` | Windows PowerShell one-command onboarding, verification, quick benchmark, and launcher |
| `deploy/quickstart.sh` | Linux / macOS POSIX Bash one-command onboarding, verification, quick benchmark, and launcher |
| `deploy/environment.yml` | Conda / Mamba environment specification (`python>=3.11,<3.13`, CPU `torch`, editable `-e .`) |
| `deploy/Dockerfile` | Multi-stage reproducible CPU container (`python:3.11-slim`, non-root `tanuser`, build-time `verify`) |
| `deploy/docker-compose.yml` | Single-command compose services (`tan-lab` interactive hub and `tan-verify` profile) |
| `deploy/test_deploy.py` | Acceptance & regression suite covering HTTP routes, traversal defense, configs, and hygiene |

---

## 1. Zero-Install Local Lab Hub (`deploy/launch_tan_lab.py`)

`deploy/launch_tan_lab.py` uses **only the Python standard library** (`http.server`, `threading`, `json`, `urllib`, `webbrowser`) and starts immediately without requiring `torch`, `numba`, or `tan_tissue` to be pre-installed.

```bash
# Start on loopback 127.0.0.1 (tries port 8765, falls back to an open ephemeral port) and open browser
python deploy/launch_tan_lab.py

# Specify a fixed port without auto-opening a browser
python deploy/launch_tan_lab.py --port 8765 --no-browser

# Run automated end-to-end HTTP, /api/status, and path-traversal self-tests
python deploy/launch_tan_lab.py --self-test
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--host <ADDR>` | `127.0.0.1` | Bind address (loopback by default; pass `0.0.0.0` only inside containers) |
| `--port <N>` | `None` (8765 fallback 0) | TCP port (`0` selects an ephemeral OS-assigned port) |
| `--no-browser` | `False` | Suppress automatic browser launch |
| `--self-test` | `False` | Run live HTTP & security checks on `127.0.0.1:0`, print summary, and exit |

---

## 2. One-Command Onboarding (`quickstart.ps1` / `quickstart.sh`)

Both quickstart scripts check for an active Python `>= 3.11` environment with `tan_tissue` importable; if missing, they create or reuse `.venv/` at the repository root and run `pip install -e . --no-build-isolation`.

### Windows (PowerShell)

```powershell
# Default (--verify-only): verify formal invariants + launcher self-test
powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --verify-only

# Verify + quick O(N) CPU benchmark (--scales 1000 5000 --steps 3) + self-test
powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --benchmark-quick

# Verify + launch interactive local hub
powershell -ExecutionPolicy Bypass -File deploy\quickstart.ps1 --launch --port 8765
```

### Linux / macOS (Bash)

```bash
# Make executable once (if needed), then verify
chmod +x deploy/quickstart.sh
./deploy/quickstart.sh --verify-only

# Quick benchmark + self-test
./deploy/quickstart.sh --benchmark-quick

# Verify + launch local hub (headless mode with --no-browser)
./deploy/quickstart.sh --launch --no-browser --port 8765
```

### Quickstart Flags & Threading Behavior

- `--verify-only` (default): runs `python -m tan_tissue.cli verify` and `python deploy/launch_tan_lab.py --self-test`.
- `--benchmark-quick`: runs `verify`, `python -m tan_tissue.cli bench --scales 1000 5000 --steps 3`, and `--self-test`.
- `--launch`: runs `verify`, then launches `deploy/launch_tan_lab.py` (forwarding `--no-browser` and `--port <N>` if provided).
- `--help`: displays usage and exits `0`.
- **Numba / OpenMP safety**: `quickstart.ps1` probes whether `tbb` is importable and sets `NUMBA_THREADING_LAYER=tbb` if present or `workqueue` otherwise; `quickstart.sh` defaults `NUMBA_THREADING_LAYER=workqueue`; both default `KMP_DUPLICATE_LIB_OK=TRUE` so fresh environments never fail on Numba JIT initialization.

---

## 3. Editable `pip` & Conda / Mamba Setup

### Editable `pip` Installation

```bash
# From the repository root (Python >= 3.11)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PS:  .\.venv\Scripts\Activate.ps1

pip install --upgrade pip "setuptools>=68.0" wheel
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e . --no-build-isolation
```

### Conda / Mamba (`deploy/environment.yml`)

Run from the **repository root** so the editable `-e .` pip entry resolves `pyproject.toml`:

```bash
conda env create -f deploy/environment.yml
conda activate tan-tissue

# Or with mamba:
# mamba env create -f deploy/environment.yml
```

On Linux/macOS environments without Intel `tbb`, export before running Numba benchmarks:

```bash
export NUMBA_THREADING_LAYER=workqueue
export KMP_DUPLICATE_LIB_OK=TRUE
```

---

## 4. Docker & Docker Compose (`deploy/Dockerfile`, `deploy/docker-compose.yml`)

The container uses a multi-stage `python:3.11-slim` CPU build, installs CPU PyTorch separately from PyPI dependencies, copies explicit repository directories, runs as non-root `tanuser`, and executes `python -m tan_tissue.cli verify` at build time.

### Docker Build & Run

Run from the **repository root**:

```bash
# Build CPU image (runs 5/5 formal invariant verification during build)
docker build -f deploy/Dockerfile -t tan-tissue:latest .

# Run interactive web hub bound to host loopback only
docker run --rm -p 127.0.0.1:8765:8765 tan-tissue:latest
```

### Docker Compose

```bash
# Start the local web hub service (tan-lab) on http://127.0.0.1:8765/
docker compose -f deploy/docker-compose.yml up --build tan-lab

# Run the one-shot reproducible verification profile (tan-verify)
docker compose -f deploy/docker-compose.yml --profile verify run --rm --build tan-verify
```

---

## 5. HTTP Endpoint Reference

Once `launch_tan_lab.py` (or the `tan-lab` container) is running:

| Endpoint | Content-Type | Description |
|---|---|---|
| `/` | `text/html; charset=utf-8` | Zero-CDN landing hub linking all offline simulators and live repo metrics |
| `/web_lab/index.html` | `text/html; charset=utf-8` | 5-mode offline browser simulator (2D Spheroid/Scalpel, Immune-TME, 3D Explorer, Warburg PK, Cardiac 4V BOCF) |
| `/docs/index.html` | `text/html; charset=utf-8` | Zero-CDN interactive documentation portal & SRAM calculator |
| `/demo_web/index.html` | `text/html; charset=utf-8` | Lightweight classic 2D spheroid simulator (`demo_web/tan_engine.js`) |
| `/api/status` | `application/json; charset=utf-8` | Live JSON status reporting package metadata (`v1.0.0`), Lean 4 `18/18` cloud-kernel certificate stats, `studio_sdk` presets, `benchmarks_sota` leaderboard, and 1M-cell benchmark stats |

All HTTP responses include `X-Content-Type-Options: nosniff`. Requests attempting directory traversal (`..`, URL-encoded `%2e%2e`, backslashes), hidden dot-paths (`/.git/...`), NTFS alternate data streams (`::$DATA`), or directory listings are rejected with `403` or `404`.

---

## 6. Verification Commands

Run these commands from the repository root to validate both the scientific core and the deployment kit:

```bash
# 1. Core numerical & formal-invariant verification (5/5 [PASS])
python -m tan_tissue.cli verify

# 2. Zero-dependency lab server self-test
python deploy/launch_tan_lab.py --self-test

# 3. Full deployment acceptance & regression suite
python -m pytest deploy/test_deploy.py -v
```
