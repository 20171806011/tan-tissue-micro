"""Real PC-3 scratch-assay dataset downloader, verifier, and loader.

Provenance:
  1. Jin W, Shah ET, Penington CJ, McCue SW, Chopin LK, Simpson MJ (2016),
     J. Theor. Biol. 390:136-145. DOI: 10.1016/j.jtbi.2015.10.040
  2. Browning AP, Jin W, Plank MJ, Simpson MJ (2020),
     J. R. Soc. Interface 17:20200143. DOI: 10.1098/rsif.2020.0143
  Repository: https://github.com/ap-browning/scratchIBM (master)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

RAW_BASE_URL = "https://raw.githubusercontent.com/ap-browning/scratchIBM/master"
REPOSITORY_URL = "https://github.com/ap-browning/scratchIBM"
DATASET_NAME = "Jin et al. (2016) / Browning et al. (2020) PC-3 Scratch Assay (scratchIBM)"

CITATIONS: list[dict[str, Any]] = [
    {
        "authors": "Browning AP, Jin W, Plank MJ, Simpson MJ",
        "title": "Identifying density-dependent interactions in collective cell behaviour",
        "journal": "J. R. Soc. Interface",
        "year": 2020,
        "volume": 17,
        "article": "20200143",
        "doi": "10.1098/rsif.2020.0143",
    },
    {
        "authors": "Jin W, Shah ET, Penington CJ, McCue SW, Chopin LK, Simpson MJ",
        "title": (
            "Reproducibility of scratch assays is affected by the initial degree of "
            "confluence: Experiments, modelling and model selection"
        ),
        "journal": "J. Theor. Biol.",
        "year": 2016,
        "volume": 390,
        "pages": "136-145",
        "doi": "10.1016/j.jtbi.2015.10.040",
    },
]

WELL_SPECS: list[tuple[str, int, str]] = [
    ("8000_E2", 8000, "train"),
    ("8000_F2", 8000, "train"),
    ("8000_G2", 8000, "train"),
    ("10000_A2", 10000, "train"),
    ("10000_H1", 10000, "train"),
    ("10000_H2", 10000, "train"),
    ("12000_D2", 12000, "holdout"),
    ("12000_F3", 12000, "holdout"),
    ("12000_H3", 12000, "holdout"),
]

TRAIN_WELLS: tuple[str, ...] = tuple(w for w, _, s in WELL_SPECS if s == "train")
HOLDOUT_WELLS: tuple[str, ...] = tuple(w for w, _, s in WELL_SPECS if s == "holdout")

SUFFIX_TO_HOURS: dict[str, float] = {
    "12h": 0.0,
    "30h": 18.0,
    "48h": 36.0,
}

# Physical domain and normalization constants (SPEC.md §3.1 & §3.2)
WIDTH_PARALLEL_UM = 1440.0
HEIGHT_PERPENDICULAR_UM = 1900.0
FOV_AREA_MM2 = 2.736
X_CENTER_UM = 720.0
Y_CENTER_UM = 950.0
L0_UM = 950.0

# 1D scratch-axis partition-of-unity observable constants (SPEC.md §4.1)
N_BINS = 20
DY_NORM = 0.10
DY_UM = 95.0
A_BIN_MM2 = 0.1368
SIGMA_NORM = 0.05

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def default_scratch_data_dir() -> Path:
    """Return the canonical local directory for verified scratchIBM raw data."""
    return Path(__file__).resolve().parent / "data_real"


def expected_csv_specs() -> list[dict[str, Any]]:
    """Return metadata records for all 27 canonical scratchIBM CSV files."""
    specs: list[dict[str, Any]] = []
    for well, seeding_density, split in WELL_SPECS:
        for suffix, time_hours in SUFFIX_TO_HOURS.items():
            rel_path = f"Data/{well}/PC3_{well}_{suffix}.csv"
            specs.append(
                {
                    "rel_path": rel_path,
                    "url": f"{RAW_BASE_URL}/{rel_path}",
                    "well": well,
                    "seeding_density": seeding_density,
                    "split": split,
                    "suffix": suffix,
                    "time_hours": float(time_hours),
                }
            )
    return specs


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_csv_coords(csv_path: Path) -> np.ndarray:
    """Parse headerless 2-column float CSV coordinates (x_um, y_um)."""
    if not csv_path.is_file():
        raise RuntimeError(f"Missing CSV file: {csv_path}")
    text = csv_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty CSV file: {csv_path}")
    coords = np.loadtxt(csv_path, delimiter=",", dtype=np.float64)
    if coords.ndim == 1:
        if coords.size != 2:
            raise ValueError(f"Expected 2 columns in {csv_path}, got shape {coords.shape}")
        coords = coords.reshape(1, 2)
    elif coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) coordinates in {csv_path}, got shape {coords.shape}")
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"Non-finite coordinates detected in {csv_path}")
    return coords


def normalize_coords_um(coords_um: np.ndarray) -> np.ndarray:
    """Map physical coordinates (um) to dimensionless [-1, 1]^2 scale (SPEC.md §3.2)."""
    coords_um = np.asarray(coords_um, dtype=np.float64)
    x_norm = (coords_um[:, 0] - X_CENTER_UM) / L0_UM
    y_norm = (coords_um[:, 1] - Y_CENTER_UM) / L0_UM
    return np.stack([x_norm, y_norm], axis=1)


def scratch_bin_centers() -> tuple[np.ndarray, np.ndarray]:
    """Return (y_centers_norm, y_centers_um) for the 20 uniform perpendicular bins."""
    y_centers_norm = -1.0 + (np.arange(N_BINS, dtype=np.float64) + 0.5) * DY_NORM
    y_centers_um = (y_centers_norm + 1.0) * L0_UM
    return y_centers_norm, y_centers_um


def compute_1d_density_np(
    y_norm: np.ndarray,
    weights: np.ndarray | None = None,
    n_bins: int = N_BINS,
    sigma_norm: float = SIGMA_NORM,
    bin_area_mm2: float = A_BIN_MM2,
) -> np.ndarray:
    """Compute mass-conserving partition-of-unity 1D density profile (cells/mm^2)."""
    y_norm = np.asarray(y_norm, dtype=np.float64).reshape(-1)
    if y_norm.size == 0:
        return np.zeros(n_bins, dtype=np.float64)
    if weights is None:
        q = np.ones_like(y_norm, dtype=np.float64)
    else:
        q = np.asarray(weights, dtype=np.float64).reshape(-1)
    y_centers_norm = -1.0 + (np.arange(n_bins, dtype=np.float64) + 0.5) * (2.0 / n_bins)
    diff = (y_norm[:, None] - y_centers_norm[None, :]) / sigma_norm
    kern_raw = np.exp(-0.5 * diff * diff)
    kern = kern_raw / (np.sum(kern_raw, axis=1, keepdims=True) + 1e-12)
    counts_per_bin = np.sum(q[:, None] * kern, axis=0)
    return counts_per_bin / bin_area_mm2


def compute_wound_gap_from_profile_np(
    rho_cells_per_mm2: np.ndarray,
    dy_um: float = DY_UM,
) -> tuple[float, float]:
    """Compute (W_gap_um, rho_flank) from a 20-bin 1D density profile (SPEC.md §4.6)."""
    rho = np.asarray(rho_cells_per_mm2, dtype=np.float64)
    if rho.shape != (N_BINS,):
        raise ValueError(f"Expected ({N_BINS},) density profile, got {rho.shape}")
    flank_idx = np.array([0, 1, 2, 17, 18, 19], dtype=np.int64)
    interior_idx = np.arange(3, 17, dtype=np.int64)
    rho_flank = float(np.mean(rho[flank_idx]))
    denom = max(rho_flank, 1e-6)
    deficit = np.maximum(0.0, 1.0 - rho[interior_idx] / denom)
    w_gap_um = float(dy_um * np.sum(deficit))
    return w_gap_um, rho_flank


def _download_file(url: str, dest: Path, timeout_s: float = 30.0) -> bytes:
    """Download URL to local destination atomically and return raw bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "tan-tissue-micro-wetlab-extra/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(f"HTTP {status} downloading {url}")
            data = resp.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc
    dest.write_bytes(data)
    return data


def validate_manifest_schema(manifest: dict[str, Any], require_all_27: bool = True) -> None:
    """Validate manifest.json against the exact SPEC.md §3.3 schema."""
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json root must be a JSON object")

    required_top = {
        "dataset",
        "repository",
        "commit_or_branch",
        "citations",
        "downloaded_at_utc",
        "units",
        "files",
    }
    missing_top = required_top - set(manifest.keys())
    if missing_top:
        raise ValueError(f"manifest.json missing top-level keys: {sorted(missing_top)}")

    if not isinstance(manifest["downloaded_at_utc"], str) or not manifest["downloaded_at_utc"]:
        raise ValueError("manifest.json downloaded_at_utc must be a non-empty string")
    try:
        _dt.datetime.fromisoformat(manifest["downloaded_at_utc"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"manifest.json downloaded_at_utc is not valid ISO-8601: {manifest['downloaded_at_utc']}"
        ) from exc

    citations = manifest["citations"]
    if not isinstance(citations, list) or len(citations) < 2:
        raise ValueError("manifest.json citations must contain at least 2 citation objects")
    dois = {c.get("doi") for c in citations if isinstance(c, dict)}
    required_dois = {"10.1098/rsif.2020.0143", "10.1016/j.jtbi.2015.10.040"}
    if not required_dois.issubset(dois):
        raise ValueError(f"manifest.json citations missing required DOIs: {sorted(required_dois - dois)}")

    units = manifest["units"]
    if not isinstance(units, dict):
        raise ValueError("manifest.json units must be a dict")
    required_units = {
        "coordinates",
        "width_parallel_um",
        "height_perpendicular_um",
        "fov_area_mm2",
        "timepoints_hours_post_scratch",
    }
    missing_units = required_units - set(units.keys())
    if missing_units:
        raise ValueError(f"manifest.json units missing keys: {sorted(missing_units)}")
    tp = units["timepoints_hours_post_scratch"]
    if tp != {"12h": 0.0, "30h": 18.0, "48h": 36.0}:
        raise ValueError(f"Unexpected timepoints_hours_post_scratch in manifest.json: {tp}")

    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest.json files must be a non-empty dict")

    expected_paths = {spec["rel_path"] for spec in expected_csv_specs()}
    if require_all_27 and set(files.keys()) != expected_paths:
        missing = sorted(expected_paths - set(files.keys()))
        extra = sorted(set(files.keys()) - expected_paths)
        raise ValueError(
            f"manifest.json files mismatch for canonical 27 CSVs (missing={missing}, extra={extra})"
        )

    required_entry_keys = {
        "url",
        "sha256",
        "bytes",
        "n_cells",
        "well",
        "seeding_density",
        "time_hours",
    }
    for rel_path, entry in files.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry for {rel_path} must be an object")
        missing_entry = required_entry_keys - set(entry.keys())
        if missing_entry:
            raise ValueError(
                f"Manifest entry {rel_path} missing keys: {sorted(missing_entry)}"
            )
        if not isinstance(entry["sha256"], str) or not _SHA256_RE.match(entry["sha256"]):
            raise ValueError(f"Invalid SHA-256 format for {rel_path}: {entry['sha256']!r}")
        if not isinstance(entry["bytes"], int) or entry["bytes"] <= 0:
            raise ValueError(f"Invalid byte size for {rel_path}: {entry['bytes']!r}")
        if not isinstance(entry["n_cells"], int) or entry["n_cells"] <= 0:
            raise ValueError(f"Invalid n_cells for {rel_path}: {entry['n_cells']!r}")
        if entry["seeding_density"] not in (8000, 10000, 12000):
            raise ValueError(
                f"Invalid seeding_density for {rel_path}: {entry['seeding_density']!r}"
            )
        if float(entry["time_hours"]) not in (0.0, 18.0, 36.0):
            raise ValueError(f"Invalid time_hours for {rel_path}: {entry['time_hours']!r}")


def verify_manifest(
    data_dir: str | Path | None = None,
    allow_offline_fixture: bool = False,
) -> dict[str, Any]:
    """Read and verify manifest.json plus byte sizes and SHA-256 digests for all CSVs."""
    root = Path(data_dir) if data_dir is not None else default_scratch_data_dir()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing manifest.json at {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt JSON in {manifest_path}: {exc}") from exc

    validate_manifest_schema(manifest, require_all_27=not allow_offline_fixture)

    for rel_path, entry in manifest["files"].items():
        csv_path = root / rel_path
        if not csv_path.is_file():
            raise RuntimeError(f"Missing dataset CSV referenced by manifest: {csv_path}")
        actual_bytes = csv_path.stat().st_size
        if actual_bytes != entry["bytes"]:
            raise ValueError(
                f"Byte size mismatch for {rel_path}: expected {entry['bytes']}, got {actual_bytes}"
            )
        actual_sha = compute_sha256(csv_path)
        if actual_sha != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {entry['sha256']}, got {actual_sha}"
            )

    return manifest


def download_scratch_dataset(
    data_dir: str | Path | None = None,
    force: bool = False,
    include_readme: bool = True,
) -> dict[str, Any]:
    """Download all 27 real scratchIBM CSV files and write verified manifest.json."""
    root = Path(data_dir) if data_dir is not None else default_scratch_data_dir()
    root.mkdir(parents=True, exist_ok=True)

    if include_readme:
        readme_path = root / "README.md"
        if force or not readme_path.is_file():
            _download_file(f"{RAW_BASE_URL}/README.md", readme_path)

    files_manifest: dict[str, dict[str, Any]] = {}
    for spec in expected_csv_specs():
        rel_path = spec["rel_path"]
        dest = root / rel_path
        if force or not dest.is_file():
            _download_file(spec["url"], dest)

        coords_um = _parse_csv_coords(dest)
        sha256 = compute_sha256(dest)
        n_bytes = int(dest.stat().st_size)
        files_manifest[rel_path] = {
            "url": spec["url"],
            "sha256": sha256,
            "bytes": n_bytes,
            "n_cells": int(coords_um.shape[0]),
            "well": spec["well"],
            "seeding_density": int(spec["seeding_density"]),
            "time_hours": float(spec["time_hours"]),
        }

    manifest: dict[str, Any] = {
        "dataset": DATASET_NAME,
        "repository": REPOSITORY_URL,
        "commit_or_branch": "master",
        "citations": CITATIONS,
        "downloaded_at_utc": _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "units": {
            "coordinates": "micrometers (um)",
            "width_parallel_um": WIDTH_PARALLEL_UM,
            "height_perpendicular_um": HEIGHT_PERPENDICULAR_UM,
            "fov_area_mm2": FOV_AREA_MM2,
            "timepoints_hours_post_scratch": dict(SUFFIX_TO_HOURS),
        },
        "files": files_manifest,
    }

    validate_manifest_schema(manifest, require_all_27=True)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_scratch_dataset(
    data_dir: str | Path | None = None,
    allow_offline_fixture: bool = False,
) -> dict[str, Any]:
    """Verify manifest/checksums and load parsed PC-3 scratch-assay dataset."""
    root = Path(data_dir) if data_dir is not None else default_scratch_data_dir()
    manifest = verify_manifest(data_dir=root, allow_offline_fixture=allow_offline_fixture)

    y_centers_norm, y_centers_um = scratch_bin_centers()
    wells: dict[str, dict[str, Any]] = {}
    sha256_map: dict[str, str] = {}

    for rel_path, entry in manifest["files"].items():
        csv_path = root / rel_path
        coords_um = _parse_csv_coords(csv_path)
        n_cells = int(coords_um.shape[0])
        if n_cells != entry["n_cells"]:
            raise ValueError(
                f"Cell count mismatch for {rel_path}: manifest={entry['n_cells']}, actual={n_cells}"
            )

        coords_norm = normalize_coords_um(coords_um)
        rho = compute_1d_density_np(coords_norm[:, 1])
        w_gap_um, rho_flank = compute_wound_gap_from_profile_np(rho)

        well = str(entry["well"])
        seeding_density = int(entry["seeding_density"])
        t_h = float(entry["time_hours"])
        split = "holdout" if seeding_density == 12000 else "train"

        if well not in wells:
            wells[well] = {
                "well": well,
                "seeding_density": seeding_density,
                "split": split,
                "times_h": [],
                "coords_um": {},
                "coords_norm": {},
                "rho_cells_per_mm2": {},
                "N_cells": {},
                "W_gap_um": {},
                "rho_flank": {},
                "files": {},
            }

        w_entry = wells[well]
        w_entry["times_h"].append(t_h)
        w_entry["coords_um"][t_h] = coords_um
        w_entry["coords_norm"][t_h] = coords_norm
        w_entry["rho_cells_per_mm2"][t_h] = rho
        w_entry["N_cells"][t_h] = n_cells
        w_entry["W_gap_um"][t_h] = w_gap_um
        w_entry["rho_flank"][t_h] = rho_flank
        w_entry["files"][t_h] = rel_path
        sha256_map[rel_path] = str(entry["sha256"])

    for well, w_entry in wells.items():
        w_entry["times_h"] = sorted(w_entry["times_h"])
        if 0.0 in w_entry["W_gap_um"]:
            w_entry["W_gap_0h_um"] = float(w_entry["W_gap_um"][0.0])

    canonical_order = [w for w, _, _ in WELL_SPECS]
    ordered_wells: dict[str, dict[str, Any]] = {}
    for w in canonical_order:
        if w in wells:
            ordered_wells[w] = wells[w]
    for w in sorted(wells):
        if w not in ordered_wells:
            ordered_wells[w] = wells[w]

    train_wells = [w for w, d in ordered_wells.items() if d["split"] == "train"]
    holdout_wells = [w for w, d in ordered_wells.items() if d["split"] == "holdout"]

    all_times = sorted(
        {t for d in ordered_wells.values() for t in d["times_h"]}
    )

    return {
        "wells": ordered_wells,
        "train_wells": train_wells,
        "holdout_wells": holdout_wells,
        "y_centers_um": y_centers_um,
        "y_centers_norm": y_centers_norm,
        "times_h": all_times,
        "sha256": sha256_map,
        "citations": manifest["citations"],
        "manifest": manifest,
        "data_dir": str(root),
    }


def _print_dataset_summary(dataset: dict[str, Any]) -> None:
    """Print verified summary of wells, cell counts, W_gap_0h_um, and checksums."""
    manifest = dataset["manifest"]
    print(f"Dataset: {manifest['dataset']}")
    print(f"Data directory: {dataset['data_dir']}")
    print(f"Verified CSV files: {len(dataset['sha256'])}")
    print(f"Train wells ({len(dataset['train_wells'])}): {dataset['train_wells']}")
    print(f"Holdout wells ({len(dataset['holdout_wells'])}): {dataset['holdout_wells']}")
    print(
        f"{'Well':<10} {'Split':<8} {'N(0h)':>7} {'N(18h)':>7} {'N(36h)':>7} "
        f"{'W_gap_0h(um)':>13} {'W_gap_36h(um)':>14}"
    )
    for well, w_data in dataset["wells"].items():
        n0 = w_data["N_cells"].get(0.0, "-")
        n18 = w_data["N_cells"].get(18.0, "-")
        n36 = w_data["N_cells"].get(36.0, "-")
        wg0 = w_data["W_gap_um"].get(0.0, float("nan"))
        wg36 = w_data["W_gap_um"].get(36.0, float("nan"))
        print(
            f"{well:<10} {w_data['split']:<8} {str(n0):>7} {str(n18):>7} {str(n36):>7} "
            f"{wg0:>13.2f} {wg36:>14.2f}"
        )


def main() -> None:
    data_dir = default_scratch_data_dir()
    manifest_path = data_dir / "manifest.json"
    expected_files = [data_dir / spec["rel_path"] for spec in expected_csv_specs()]
    if not manifest_path.is_file() or not all(p.is_file() for p in expected_files):
        print(f"Downloading real scratchIBM dataset into {data_dir} ...")
        download_scratch_dataset(data_dir=data_dir, force=False, include_readme=True)
    dataset = load_scratch_dataset(data_dir=data_dir, allow_offline_fixture=False)
    _print_dataset_summary(dataset)


if __name__ == "__main__":
    main()
