# Multi-stage CPU-reproducible container for tan-tissue-micro
# Build from repository root:
#   docker build -f deploy/Dockerfile -t tan-tissue:latest .

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip "setuptools>=68.0" wheel

# Split PyTorch CPU wheel index from PyPI packages so --index-url does not shadow PyPI
RUN /opt/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN /opt/venv/bin/pip install --no-cache-dir numpy scipy numba pandas matplotlib pillow pytest pyyaml


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_THREADING_LAYER=workqueue \
    KMP_DUPLICATE_LIB_OK=TRUE \
    HOME=/home/tanuser \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --system tanuser \
    && useradd --system --gid tanuser --create-home tanuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Explicit repository file & directory copies (avoid pulling host .venv/.git/caches)
COPY pyproject.toml README.md REPRODUCIBILITY.md LICENSE CHANGELOG.md CITATION.cff /app/
COPY src/ /app/src/
COPY deploy/ /app/deploy/
COPY formal_lean4/ /app/formal_lean4/
COPY web_lab/ /app/web_lab/
COPY docs/ /app/docs/
COPY demo_web/ /app/demo_web/
COPY studio_sdk/ /app/studio_sdk/
COPY benchmarks_sota/ /app/benchmarks_sota/
COPY research_million_cell_scale/ /app/research_million_cell_scale/
COPY paper/ /app/paper/
COPY assets/ /app/assets/

RUN pip install --no-cache-dir --no-build-isolation --no-deps -e . \
    && find /app -type d \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} + \
    && chown -R tanuser:tanuser /app

USER tanuser

# Build-time invariant verification (5/5 gates)
RUN python -m tan_tissue.cli verify

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8765/api/status', timeout=3); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["python", "deploy/launch_tan_lab.py", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
