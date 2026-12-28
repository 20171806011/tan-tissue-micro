"""Browning et al. (eLife 2021) melanoma spheroid dataset loader and verifier.

Dataset citation:
  Browning AP, Sharp JA, Murphy RJ, Gunasingh G, Lawson B, Burrage K,
  Haass NK, Simpson MJ (2021). Quantitative analysis of tumour spheroid
  structure. eLife 10:e73020. DOI: 10.7554/eLife.73020
  Source repository: https://github.com/ap-browning/Spheroids
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BROWNING_RAW_BASE_URL = (
    "https://raw.githubusercontent.com/ap-browning/Spheroids/main/Data"
)
EXPECTED_CSV_FILES = (
    "AllConfocalData.csv",
    "ConfocalData.csv",
    "IncucyteData.csv",
)

BROWNING_CITATION = {
    "authors": (
        "Browning AP, Sharp JA, Murphy RJ, Gunasingh G, Lawson B, "
        "Burrage K, Haass NK, Simpson MJ"
    ),
    "title": "Quantitative analysis of tumour spheroid structure",
    "journal": "eLife",
    "year": 2021,
    "volume": 10,
    "article": "e73020",
    "doi": "10.7554/eLife.73020",
    "repository": "https://github.com/ap-browning/Spheroids",
}


def default_browning_data_dir() -> Path:
    """Return the repository-local cache directory for Browning eLife 2021."""
    return Path(__file__).resolve().parents[2] / "data" / "browning_elife2021"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _download_file(url: str, dest: Path, timeout: float = 30.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "tan-tissue-micro/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)


def normalize_browning_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Unicode column names ('ϕ' -> 'phi', 'η' -> 'eta') and types."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        clean = str(col).strip()
        if clean in ("\u03d5", "\u03c6", "ϕ", "φ"):
            rename_map[col] = "phi"
        elif clean in ("\u03b7", "η"):
            rename_map[col] = "eta"
        elif clean != col:
            rename_map[col] = clean
    out = df.rename(columns=rename_map).copy()
    if "CellLine" in out.columns:
        out["CellLine"] = out["CellLine"].astype(str).str.strip()
    if "InitialCondition" in out.columns:
        out["InitialCondition"] = pd.to_numeric(
            out["InitialCondition"], errors="raise"
        ).astype(int)
    if "Day" in out.columns:
        out["Day"] = pd.to_numeric(out["Day"], errors="raise").astype(float)
    for num_col in ("R", "phi", "eta"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")
    return out


def _summarize_confocal(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "CellLine",
                "InitialCondition",
                "Day",
                "R_mean",
                "R_std",
                "R_count",
                "phi_mean",
                "phi_std",
                "phi_count",
                "eta_mean",
                "eta_std",
                "eta_count",
            ]
        )
    grouped = (
        df.groupby(["CellLine", "InitialCondition", "Day"], as_index=False)
        .agg(
            R_mean=("R", "mean"),
            R_std=("R", "std"),
            R_count=("R", "count"),
            phi_mean=("phi", "mean"),
            phi_std=("phi", "std"),
            phi_count=("phi", "count"),
            eta_mean=("eta", "mean"),
            eta_std=("eta", "std"),
            eta_count=("eta", "count"),
        )
        .sort_values(["CellLine", "InitialCondition", "Day"])
        .reset_index(drop=True)
    )
    for std_col in ("R_std", "phi_std", "eta_std"):
        grouped[std_col] = grouped[std_col].fillna(0.0)
    return grouped


def _summarize_incucyte(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "CellLine",
                "InitialCondition",
                "Day",
                "R_mean",
                "R_std",
                "R_count",
            ]
        )
    grouped = (
        df.groupby(["CellLine", "InitialCondition", "Day"], as_index=False)
        .agg(
            R_mean=("R", "mean"),
            R_std=("R", "std"),
            R_count=("R", "count"),
        )
        .sort_values(["CellLine", "InitialCondition", "Day"])
        .reset_index(drop=True)
    )
    grouped["R_std"] = grouped["R_std"].fillna(0.0)
    return grouped


def _build_trajectory_index(
    confocal_summary: pd.DataFrame, incucyte_summary: pd.DataFrame
) -> dict[str, dict[tuple[str, int], dict[str, np.ndarray]]]:
    conf_idx: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    if not confocal_summary.empty:
        for (cl, ic), sub in confocal_summary.groupby(
            ["CellLine", "InitialCondition"]
        ):
            sub_s = sub.sort_values("Day")
            conf_idx[(str(cl), int(ic))] = {
                "days": sub_s["Day"].to_numpy(dtype=np.float64),
                "R_mean": sub_s["R_mean"].to_numpy(dtype=np.float64),
                "R_std": sub_s["R_std"].to_numpy(dtype=np.float64),
                "R_count": sub_s["R_count"].to_numpy(dtype=np.int64),
                "phi_mean": sub_s["phi_mean"].to_numpy(dtype=np.float64),
                "phi_std": sub_s["phi_std"].to_numpy(dtype=np.float64),
                "phi_count": sub_s["phi_count"].to_numpy(dtype=np.int64),
                "eta_mean": sub_s["eta_mean"].to_numpy(dtype=np.float64),
                "eta_std": sub_s["eta_std"].to_numpy(dtype=np.float64),
                "eta_count": sub_s["eta_count"].to_numpy(dtype=np.int64),
            }

    inc_idx: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    if not incucyte_summary.empty:
        for (cl, ic), sub in incucyte_summary.groupby(
            ["CellLine", "InitialCondition"]
        ):
            sub_s = sub.sort_values("Day")
            inc_idx[(str(cl), int(ic))] = {
                "days": sub_s["Day"].to_numpy(dtype=np.float64),
                "R_mean": sub_s["R_mean"].to_numpy(dtype=np.float64),
                "R_std": sub_s["R_std"].to_numpy(dtype=np.float64),
                "R_count": sub_s["R_count"].to_numpy(dtype=np.int64),
            }

    return {"confocal": conf_idx, "incucyte": inc_idx}


def load_browning_dataset(
    data_dir: str | Path | None = None,
    allow_synthetic_fixture: bool = False,
) -> dict[str, Any]:
    """Load and verify Browning et al. (eLife 2021) spheroid dataset.

    Parameters
    ----------
    data_dir:
        Directory containing cached Browning CSVs (and optional ``manifest.json``).
        Defaults to ``<repo>/data/browning_elife2021``.
    allow_synthetic_fixture:
        When ``True`` (for offline unit/smoke tests), loads CSVs strictly from
        ``data_dir`` without network calls or manifest checksum failure.
        When ``False`` (default), verifies SHA-256 against ``manifest.json`` if
        present and fetches any missing CSVs from ``ap-browning/Spheroids``.
    """
    target_dir = (
        Path(data_dir) if data_dir is not None else default_browning_data_dir()
    )
    if not target_dir.exists() and allow_synthetic_fixture:
        raise FileNotFoundError(
            f"Synthetic fixture directory does not exist: {target_dir}"
        )

    manifest_path = target_dir / "manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    verified_hashes: dict[str, str] = {}

    if not allow_synthetic_fixture:
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in EXPECTED_CSV_FILES:
            fpath = target_dir / fname
            if not fpath.exists():
                url = f"{BROWNING_RAW_BASE_URL}/{fname}"
                if manifest and fname in manifest.get("files", {}):
                    url = manifest["files"][fname].get("url", url)
                _download_file(url, fpath)

            actual_hash = _sha256_file(fpath)
            verified_hashes[fname] = actual_hash
            if manifest and fname in manifest.get("files", {}):
                expected_hash = str(
                    manifest["files"][fname].get("sha256", "")
                ).lower()
                if expected_hash and actual_hash != expected_hash:
                    raise ValueError(
                        f"SHA-256 mismatch for {fpath}: expected {expected_hash}, "
                        f"got {actual_hash}"
                    )

        all_conf_path = target_dir / "AllConfocalData.csv"
        conf_path = target_dir / "ConfocalData.csv"
        inc_path = target_dir / "IncucyteData.csv"
        all_conf_df = normalize_browning_columns(pd.read_csv(all_conf_path))
        conf_df = normalize_browning_columns(pd.read_csv(conf_path))
        inc_df = normalize_browning_columns(pd.read_csv(inc_path))
    else:
        all_conf_path = target_dir / "AllConfocalData.csv"
        conf_path = target_dir / "ConfocalData.csv"
        inc_path = target_dir / "IncucyteData.csv"

        if all_conf_path.exists():
            all_conf_df = normalize_browning_columns(pd.read_csv(all_conf_path))
        elif conf_path.exists():
            all_conf_df = normalize_browning_columns(pd.read_csv(conf_path))
        else:
            raise FileNotFoundError(
                f"Expected AllConfocalData.csv or ConfocalData.csv in {target_dir}"
            )

        if conf_path.exists():
            conf_df = normalize_browning_columns(pd.read_csv(conf_path))
        else:
            conf_df = all_conf_df.copy()

        if inc_path.exists():
            inc_df = normalize_browning_columns(pd.read_csv(inc_path))
        else:
            inc_df = pd.DataFrame(
                columns=["CellLine", "InitialCondition", "Day", "R"]
            )

        for fname, p in (
            ("AllConfocalData.csv", all_conf_path),
            ("ConfocalData.csv", conf_path),
            ("IncucyteData.csv", inc_path),
        ):
            if p.exists():
                verified_hashes[fname] = _sha256_file(p)

    confocal_summary = _summarize_confocal(all_conf_df)
    incucyte_summary = _summarize_incucyte(inc_df)
    trajectories = _build_trajectory_index(confocal_summary, incucyte_summary)

    return {
        "data_dir": str(target_dir),
        "allow_synthetic_fixture": bool(allow_synthetic_fixture),
        "citation": BROWNING_CITATION,
        "manifest": manifest,
        "sha256": verified_hashes,
        "confocal": all_conf_df,
        "incucyte": inc_df,
        "confocal_raw": all_conf_df,
        "confocal_subset_raw": conf_df,
        "incucyte_raw": inc_df,
        "confocal_summary": confocal_summary,
        "incucyte_summary": incucyte_summary,
        "trajectories": trajectories,
    }
