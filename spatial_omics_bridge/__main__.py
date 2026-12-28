"""Module entrypoint for `python -m spatial_omics_bridge`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Windows OpenMP / Numba / Matplotlib safety guards MUST be applied before importing torch/numba/pyplot.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from spatial_omics_bridge.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
