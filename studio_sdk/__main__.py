"""Module entrypoint for `python -m studio_sdk`."""

from __future__ import annotations

import os

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
