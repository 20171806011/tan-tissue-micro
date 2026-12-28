#!/usr/bin/env bash
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LAUNCHER_SCRIPT="$SCRIPT_DIR/launch_tan_lab.py"

MODE="verify"
MODE_EXPLICIT=0
NO_BROWSER=0
PORT=""

usage() {
    cat <<'EOF'
Usage: deploy/quickstart.sh [OPTIONS]

Modes (default: --verify-only):
  --verify-only        Run tan_tissue.cli verify and launch_tan_lab.py --self-test
  --benchmark-quick    Run verify, quick CPU scaling benchmark, and --self-test
  --launch             Run verify and start the local web hub server

Options:
  --no-browser         Do not auto-open the web browser (used with --launch)
  --port <N>           TCP port for --launch (0..65535; default auto 8765/ephemeral)
  --help, -h           Show this help message and exit
EOF
}

validate_port() {
    case "$1" in
        ''|*[!0-9]*)
            echo "Error: --port must be an integer between 0 and 65535 (got '$1')." >&2
            exit 2
            ;;
    esac
    if [ "$1" -lt 0 ] || [ "$1" -gt 65535 ]; then
        echo "Error: --port must be an integer between 0 and 65535 (got '$1')." >&2
        exit 2
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --verify-only)
            if [ "$MODE_EXPLICIT" -eq 1 ] && [ "$MODE" != "verify" ]; then
                echo "Error: conflicting mode flags specified." >&2
                exit 2
            fi
            MODE="verify"
            MODE_EXPLICIT=1
            shift
            ;;
        --benchmark-quick)
            if [ "$MODE_EXPLICIT" -eq 1 ] && [ "$MODE" != "benchmark" ]; then
                echo "Error: conflicting mode flags specified." >&2
                exit 2
            fi
            MODE="benchmark"
            MODE_EXPLICIT=1
            shift
            ;;
        --launch)
            if [ "$MODE_EXPLICIT" -eq 1 ] && [ "$MODE" != "launch" ]; then
                echo "Error: conflicting mode flags specified." >&2
                exit 2
            fi
            MODE="launch"
            MODE_EXPLICIT=1
            shift
            ;;
        --no-browser)
            NO_BROWSER=1
            shift
            ;;
        --port=*)
            PORT="${1#--port=}"
            validate_port "$PORT"
            shift
            ;;
        --port)
            if [ "$#" -lt 2 ]; then
                echo "Error: --port requires an integer argument." >&2
                exit 2
            fi
            PORT="$2"
            validate_port "$PORT"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'. Run with --help for usage." >&2
            exit 2
            ;;
    esac
done

if [ ! -f "$LAUNCHER_SCRIPT" ]; then
    echo "Error: launcher script not found at '$LAUNCHER_SCRIPT'." >&2
    exit 1
fi

export NUMBA_THREADING_LAYER="${NUMBA_THREADING_LAYER:-workqueue}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"

check_py_version() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

check_tan_import() {
    "$1" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("tan_tissue") is not None else 1)' >/dev/null 2>&1
}

PY_BIN=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if check_py_version "$cand" && check_tan_import "$cand"; then
            PY_BIN="$(command -v "$cand")"
            echo "[quickstart] Using active Python ($PY_BIN) with tan_tissue installed."
            break
        fi
    fi
done

if [ -z "$PY_BIN" ]; then
    VENV_DIR="$REPO_ROOT/.venv"
    VENV_PY="$VENV_DIR/bin/python"
    if [ ! -x "$VENV_PY" ] && [ -x "$VENV_DIR/Scripts/python.exe" ]; then
        VENV_PY="$VENV_DIR/Scripts/python.exe"
    fi

    if [ ! -x "$VENV_PY" ]; then
        BASE_PY=""
        for cand in python3 python; do
            if command -v "$cand" >/dev/null 2>&1 && check_py_version "$cand"; then
                BASE_PY="$(command -v "$cand")"
                break
            fi
        done
        if [ -z "$BASE_PY" ]; then
            echo "Error: Python >= 3.11 is required on PATH." >&2
            exit 1
        fi
        echo "[quickstart] Creating virtual environment at .venv ..."
        "$BASE_PY" -m venv "$VENV_DIR"
        if [ ! -x "$VENV_PY" ] && [ -x "$VENV_DIR/Scripts/python.exe" ]; then
            VENV_PY="$VENV_DIR/Scripts/python.exe"
        fi
    fi

    if [ ! -x "$VENV_PY" ]; then
        echo "Error: virtual environment Python executable not found." >&2
        exit 1
    fi

    if ! check_tan_import "$VENV_PY"; then
        echo "[quickstart] Bootstrapping pip, setuptools, and wheel in .venv ..."
        "$VENV_PY" -m pip install --upgrade pip "setuptools>=68.0" wheel
        echo "[quickstart] Installing tan-tissue in editable mode into .venv ..."
        (
            cd "$REPO_ROOT"
            "$VENV_PY" -m pip install -e . --no-build-isolation
        )
    else
        echo "[quickstart] Reusing existing .venv with tan_tissue installed."
    fi
    PY_BIN="$VENV_PY"
fi

echo "[quickstart] NUMBA_THREADING_LAYER=$NUMBA_THREADING_LAYER | KMP_DUPLICATE_LIB_OK=$KMP_DUPLICATE_LIB_OK"

cd "$REPO_ROOT"
echo "[quickstart] Running formal invariant verification (tan_tissue.cli verify)..."
"$PY_BIN" -m tan_tissue.cli verify

case "$MODE" in
    verify)
        echo "[quickstart] Running local lab self-test (launch_tan_lab.py --self-test)..."
        "$PY_BIN" "$LAUNCHER_SCRIPT" --self-test
        echo "[quickstart] Verification complete."
        ;;
    benchmark)
        echo "[quickstart] Running quick CPU O(N) benchmark (--scales 1000 5000 --steps 3)..."
        "$PY_BIN" -m tan_tissue.cli bench --scales 1000 5000 --steps 3
        echo "[quickstart] Running local lab self-test (launch_tan_lab.py --self-test)..."
        "$PY_BIN" "$LAUNCHER_SCRIPT" --self-test
        echo "[quickstart] Benchmark and verification complete."
        ;;
    launch)
        echo "[quickstart] Starting TAN-Tissue Lab Hub..."
        set -- "$LAUNCHER_SCRIPT"
        if [ "$NO_BROWSER" -eq 1 ]; then
            set -- "$@" --no-browser
        fi
        if [ -n "$PORT" ]; then
            set -- "$@" --port "$PORT"
        fi
        exec "$PY_BIN" "$@"
        ;;
esac
