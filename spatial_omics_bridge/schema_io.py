"""Schema validation, I/O loaders, AnnData adapter, and deterministic sample generators."""

from __future__ import annotations

import getpass
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

GENE_PANELS: Dict[str, Tuple[str, ...]] = {
    "hypoxia": ("VEGFA", "CA9", "LDHA", "SLC2A1", "HIF1A"),
    "proliferation": ("MKI67", "TOP2A", "PCNA", "CDK1"),
    "necrosis": ("HMGB1", "DDIT3", "HSPA5", "BAX"),
    "immune": ("CD8A", "CD3E", "GZMB", "IFNG", "PRF1"),
    "stroma": ("COL1A1", "COL3A1", "FAP", "ACTA2", "TGFB1"),
}

CANONICAL_GENES: Tuple[str, ...] = tuple(
    gene for panel in GENE_PANELS.values() for gene in panel
)

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_ABS_MNT_PATH_RE = re.compile(r"/mnt/[A-Za-z]/(?:Users|home)/[^\s\"'<>`,;)}\]]+")
_ABS_UNIX_HOME_RE = re.compile(r"/(?:Users|home)/[^\s\"'<>`,;)}\]]+")
_HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>`]+", re.IGNORECASE)

_VISIUM_1X_COLUMNS: Tuple[str, ...] = (
    "barcode",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
)


def sanitize_text(text: str) -> str:
    """Strip external URLs, Windows/Unix absolute paths, and local OS usernames."""
    out = str(text)

    home_str = str(Path.home())
    for candidate in (home_str, home_str.replace("\\", "/"), home_str.replace("/", "\\")):
        if candidate and len(candidate) >= 3:
            out = out.replace(candidate, "~")

    cwd_str = os.getcwd()
    for candidate in (cwd_str, cwd_str.replace("\\", "/"), cwd_str.replace("/", "\\")):
        if candidate and len(candidate) >= 3:
            out = out.replace(candidate, ".")

    def _replace_win_path(match: re.Match[str]) -> str:
        raw = match.group(0).replace("\\", "/").rstrip("/")
        leaf = raw.rsplit("/", 1)[-1]
        return leaf or "."

    def _replace_unix_home(match: re.Match[str]) -> str:
        raw = match.group(0).rstrip("/")
        leaf = raw.rsplit("/", 1)[-1]
        return leaf or "~"

    out = _HTTP_URL_RE.sub("[external-url-removed]", out)
    out = _ABS_MNT_PATH_RE.sub(_replace_unix_home, out)
    out = _ABS_WIN_PATH_RE.sub(_replace_win_path, out)
    out = _ABS_UNIX_HOME_RE.sub(_replace_unix_home, out)

    generic_ci_names = {
        "runner", "root", "ubuntu", "user", "admin", "administrator",
        "runneradmin", "github", "actions", "ci", "docker", "vscode",
    }
    usernames = set()
    for env_key in ("USERNAME", "USER"):
        u = os.environ.get(env_key, "").strip()
        if len(u) >= 2 and u.lower() not in generic_ci_names:
            usernames.add(u)
    try:
        gp_user = getpass.getuser().strip()
        if len(gp_user) >= 2 and gp_user.lower() not in generic_ci_names:
            usernames.add(gp_user)
    except Exception:
        pass
    home_name = Path.home().name.strip()
    if len(home_name) >= 2 and home_name.lower() not in generic_ci_names:
        usernames.add(home_name)

    for uname in sorted(usernames, key=len, reverse=True):
        if uname in out:
            out = out.replace(uname, "user")

    return out


_sanitize_text = sanitize_text


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, Path):
        return sanitize_text(str(obj))
    if isinstance(obj, Mapping):
        return {str(sanitize_text(str(k))): _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_obj(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value in attrs: {obj!r}")
        return fval
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float in attrs: {obj!r}")
    if isinstance(obj, np.ndarray):
        return _sanitize_obj(obj.tolist())
    return obj


def _sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(lambda v: sanitize_text(v) if isinstance(v, str) else v)
    return out


def _aggregate_duplicate_genes(
    raw_gene_names: Sequence[Any],
    counts_matrix: np.ndarray,
) -> Tuple[List[str], np.ndarray]:
    """Normalize gene names to stripped uppercase, drop empty names, and sum duplicates."""
    counts = np.asarray(counts_matrix, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError(f"counts_matrix must be 2D, got shape {counts.shape}")
    if len(raw_gene_names) != counts.shape[1]:
        raise ValueError(
            f"Gene name length ({len(raw_gene_names)}) != counts columns ({counts.shape[1]})"
        )
    if not np.all(np.isfinite(counts)):
        raise ValueError("counts_matrix contains NaN or Inf values")
    if np.any(counts < 0.0):
        raise ValueError("counts_matrix must be non-negative (>= 0.0)")

    gene_to_idx: Dict[str, int] = {}
    unique_genes: List[str] = []
    columns: List[np.ndarray] = []

    for j, raw_name in enumerate(raw_gene_names):
        name = str(raw_name).strip().upper()
        if not name:
            continue
        col_vals = counts[:, j]
        if name in gene_to_idx:
            idx = gene_to_idx[name]
            columns[idx] = columns[idx] + col_vals
        else:
            gene_to_idx[name] = len(unique_genes)
            unique_genes.append(name)
            columns.append(col_vals.copy())

    if not unique_genes:
        raise ValueError("No valid non-empty gene names remain after normalization")

    aggregated = np.column_stack(columns).astype(np.float64, copy=False)
    return unique_genes, aggregated


@dataclass
class SpatialTissueDataset:
    """Validated container for spatial transcriptomics observations."""

    coords_um: np.ndarray
    gene_names: List[str]
    counts_matrix: np.ndarray
    metadata: pd.DataFrame
    platform: Literal["visium", "merfish"]
    sample_id: str = "sample"
    attrs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.platform not in ("visium", "merfish"):
            raise ValueError(
                f"platform must be 'visium' or 'merfish', got {self.platform!r}"
            )

        coords = np.asarray(self.coords_um, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords_um must have shape [N, 2], got {coords.shape}")
        if coords.shape[0] < 1:
            raise ValueError("Dataset must contain at least 1 observation (N >= 1)")
        if not np.all(np.isfinite(coords)):
            raise ValueError("coords_um must be completely finite (no NaN/Inf)")
        self.coords_um = np.ascontiguousarray(coords, dtype=np.float64)

        n_obs = self.coords_um.shape[0]

        norm_genes: List[str] = []
        seen_genes = set()
        for g in self.gene_names:
            clean = str(g).strip().upper()
            if not clean:
                raise ValueError("gene_names must not contain empty strings")
            if clean in seen_genes:
                raise ValueError(f"Duplicate gene name detected: {clean!r}")
            seen_genes.add(clean)
            norm_genes.append(clean)
        if len(norm_genes) < 1:
            raise ValueError("Dataset must contain at least 1 gene (G_g >= 1)")
        self.gene_names = norm_genes

        counts = np.asarray(self.counts_matrix, dtype=np.float64)
        if counts.ndim != 2 or counts.shape != (n_obs, len(self.gene_names)):
            raise ValueError(
                f"counts_matrix must have shape ({n_obs}, {len(self.gene_names)}), "
                f"got {counts.shape}"
            )
        if not np.all(np.isfinite(counts)):
            raise ValueError("counts_matrix must be completely finite (no NaN/Inf)")
        if np.any(counts < 0.0):
            raise ValueError("counts_matrix must be non-negative (>= 0.0)")
        self.counts_matrix = np.ascontiguousarray(counts, dtype=np.float64)

        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("metadata must be a pandas.DataFrame")
        if len(self.metadata) != n_obs:
            raise ValueError(
                f"metadata row count ({len(self.metadata)}) != n_obs ({n_obs})"
            )
        meta = _sanitize_dataframe(self.metadata).reset_index(drop=True)
        if "x_um" not in meta.columns:
            meta["x_um"] = self.coords_um[:, 0]
        if "y_um" not in meta.columns:
            meta["y_um"] = self.coords_um[:, 1]
        self.metadata = meta

        clean_sample_id = sanitize_text(str(self.sample_id).strip())
        if not clean_sample_id:
            clean_sample_id = "sample"
        self.sample_id = clean_sample_id

        if self.attrs is None:
            self.attrs = {}
        elif not isinstance(self.attrs, Mapping):
            raise TypeError("attrs must be a mapping")
        else:
            self.attrs = _sanitize_obj(dict(self.attrs))

    @property
    def n_obs(self) -> int:
        return int(self.coords_um.shape[0])

    @property
    def n_genes(self) -> int:
        return int(len(self.gene_names))

    def get_gene_expression(self, gene: str) -> np.ndarray:
        """Return 1D [N] expression vector for `gene` (case-insensitive)."""
        key = str(gene).strip().upper()
        try:
            idx = self.gene_names.index(key)
        except ValueError as exc:
            raise KeyError(f"Gene {gene!r} not found in dataset") from exc
        return self.counts_matrix[:, idx].copy()

    def to_dict_summary(self) -> Dict[str, Any]:
        """Return a strictly finite, path-sanitized JSON-serializable summary."""
        obs_counts = self.counts_matrix.sum(axis=1)
        gene_set = set(self.gene_names)
        panel_coverage = {
            panel: sum(1 for g in genes if g in gene_set)
            for panel, genes in GENE_PANELS.items()
        }
        return _sanitize_obj(
            {
                "sample_id": self.sample_id,
                "platform": self.platform,
                "n_obs": self.n_obs,
                "n_genes": self.n_genes,
                "gene_names": list(self.gene_names),
                "canonical_genes_present": sum(1 for g in CANONICAL_GENES if g in gene_set),
                "panel_coverage": panel_coverage,
                "coords_range_um": {
                    "x_min": float(np.min(self.coords_um[:, 0])),
                    "x_max": float(np.max(self.coords_um[:, 0])),
                    "y_min": float(np.min(self.coords_um[:, 1])),
                    "y_max": float(np.max(self.coords_um[:, 1])),
                },
                "total_counts_summary": {
                    "min": float(np.min(obs_counts)),
                    "median": float(np.median(obs_counts)),
                    "mean": float(np.mean(obs_counts)),
                    "max": float(np.max(obs_counts)),
                },
                "metadata_columns": [str(c) for c in self.metadata.columns],
                "attrs": dict(self.attrs),
            }
        )


def _find_first_file(base_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for rel in candidates:
        p = base_dir / rel
        if p.is_file():
            return p
    return None


def _read_table(path: Path, header: Union[int, None] = 0) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    return pd.read_csv(path, sep=sep, header=header)


def _is_visium_1x_headerless(path: Path) -> bool:
    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        first_line = fh.readline().strip()
    if not first_line:
        raise ValueError(f"Empty Visium positions file: {path.name}")
    tokens = [t.strip().strip('"').strip("'") for t in first_line.split(sep)]
    header_markers = {
        "barcode",
        "spot_id",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
        "x_um",
        "y_um",
    }
    lowered = {tok.lower() for tok in tokens}
    if lowered & header_markers:
        return False
    if len(tokens) == 6:
        try:
            int(float(tokens[1]))
            float(tokens[2])
            float(tokens[3])
            float(tokens[4])
            float(tokens[5])
            return True
        except ValueError:
            return False
    return False


def _load_visium_positions(pos_path: Path) -> Tuple[pd.DataFrame, str]:
    if _is_visium_1x_headerless(pos_path):
        df = _read_table(pos_path, header=None)
        df.columns = list(_VISIUM_1X_COLUMNS)
        format_version = "visium_1x_headerless"
    else:
        df = _read_table(pos_path, header=0)
        df.columns = [str(c).strip() for c in df.columns]
        format_version = "visium_2x_headered"

    col_map_lower = {c.lower(): c for c in df.columns}
    id_col = col_map_lower.get("barcode") or col_map_lower.get("spot_id")
    if id_col is None:
        id_col = df.columns[0]
    df = df.copy()
    df["barcode"] = df[id_col].astype(str).str.strip()

    if "in_tissue" in col_map_lower:
        in_col = col_map_lower["in_tissue"]
        in_vals = pd.to_numeric(df[in_col], errors="coerce").fillna(0).astype(int)
        df = df.loc[in_vals == 1].copy()
        if df.empty:
            raise ValueError("No spots with in_tissue == 1 found in Visium positions file")

    if "x_um" in col_map_lower and "y_um" in col_map_lower:
        x_vals = pd.to_numeric(df[col_map_lower["x_um"]], errors="raise").to_numpy(dtype=np.float64)
        y_vals = pd.to_numeric(df[col_map_lower["y_um"]], errors="raise").to_numpy(dtype=np.float64)
    elif "pxl_col_in_fullres" in col_map_lower and "pxl_row_in_fullres" in col_map_lower:
        x_vals = pd.to_numeric(
            df[col_map_lower["pxl_col_in_fullres"]], errors="raise"
        ).to_numpy(dtype=np.float64)
        y_vals = pd.to_numeric(
            df[col_map_lower["pxl_row_in_fullres"]], errors="raise"
        ).to_numpy(dtype=np.float64)
    elif "array_col" in col_map_lower and "array_row" in col_map_lower:
        x_vals = (
            pd.to_numeric(df[col_map_lower["array_col"]], errors="raise").to_numpy(dtype=np.float64)
            * 100.0
        )
        y_vals = (
            pd.to_numeric(df[col_map_lower["array_row"]], errors="raise").to_numpy(dtype=np.float64)
            * 100.0
        )
    else:
        raise ValueError(
            "Visium positions table must contain (x_um, y_um), "
            "(pxl_col_in_fullres, pxl_row_in_fullres), or (array_col, array_row)"
        )

    df["x_um"] = x_vals
    df["y_um"] = y_vals
    return df.reset_index(drop=True), format_version


def _parse_expression_table(
    expr_path: Path,
    obs_ids: Sequence[str],
    obs_id_aliases: Tuple[str, ...] = ("barcode", "spot_id", "cell_id"),
) -> Tuple[List[str], List[str], np.ndarray]:
    """Read an obs x gene (or transposed gene x obs) CSV/TSV matrix."""
    raw_df = _read_table(expr_path, header=0)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    if raw_df.shape[0] < 1 or raw_df.shape[1] < 2:
        raise ValueError(f"Expression table must have >= 1 row and >= 2 columns: {expr_path.name}")

    obs_set = set(obs_ids)
    col_lower = {c.lower(): c for c in raw_df.columns}

    id_col: Optional[str] = None
    for alias in obs_id_aliases:
        if alias in col_lower:
            id_col = col_lower[alias]
            break

    first_col = raw_df.columns[0]
    first_col_vals = raw_df[first_col].astype(str).str.strip().tolist()
    col_names_rest = [str(c).strip() for c in raw_df.columns[1:]]

    row_matches = sum(1 for v in first_col_vals if v in obs_set)
    col_matches = sum(1 for c in col_names_rest if c in obs_set)

    # Detect transposed gene-by-observation layout.
    is_transposed = False
    if id_col is None:
        if col_matches > row_matches and col_matches > 0:
            is_transposed = True
        elif first_col.lower() in ("gene", "gene_name", "gene_symbol", "feature", "symbol"):
            is_transposed = True
    elif id_col.lower() in ("gene", "gene_name", "gene_symbol", "feature", "symbol"):
        is_transposed = True

    if is_transposed:
        gene_col = first_col
        gene_names = raw_df[gene_col].astype(str).tolist()
        data_df = raw_df.drop(columns=[gene_col])
        obs_in_table = [str(c).strip() for c in data_df.columns]
        mat = data_df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64).T
    else:
        if id_col is None:
            id_col = first_col
        obs_in_table = raw_df[id_col].astype(str).str.strip().tolist()
        gene_df = raw_df.drop(columns=[id_col])
        gene_names = [str(c) for c in gene_df.columns]
        mat = gene_df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)

    return obs_in_table, gene_names, mat


def _align_obs_and_expression(
    meta_df: pd.DataFrame,
    id_column: str,
    expr_obs_ids: Sequence[str],
    raw_gene_names: Sequence[str],
    raw_matrix: np.ndarray,
) -> Tuple[pd.DataFrame, List[str], np.ndarray]:
    expr_index_map: Dict[str, int] = {}
    for idx, oid in enumerate(expr_obs_ids):
        if oid not in expr_index_map:
            expr_index_map[oid] = idx

    keep_meta_rows: List[int] = []
    keep_expr_rows: List[int] = []
    for m_idx, oid in enumerate(meta_df[id_column].astype(str).tolist()):
        e_idx = expr_index_map.get(oid)
        if e_idx is not None:
            keep_meta_rows.append(m_idx)
            keep_expr_rows.append(e_idx)

    if not keep_meta_rows:
        raise ValueError(
            f"No overlapping observation IDs between metadata ({id_column}) and expression table"
        )

    aligned_meta = meta_df.iloc[keep_meta_rows].reset_index(drop=True)
    aligned_mat = raw_matrix[keep_expr_rows, :]
    gene_names, dedup_mat = _aggregate_duplicate_genes(raw_gene_names, aligned_mat)
    return aligned_meta, gene_names, dedup_mat


def load_visium_dir(
    data_dir: Union[str, Path],
    sample_id: Optional[str] = None,
) -> SpatialTissueDataset:
    """Load a 10x Visium directory (1.x headerless or 2.x headered CSV/TSV)."""
    base = Path(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Visium directory does not exist: {base.name}")

    pos_path = _find_first_file(
        base,
        (
            "tissue_positions.csv",
            "tissue_positions.tsv",
            "tissue_positions_list.csv",
            "tissue_positions_list.tsv",
            "spatial/tissue_positions.csv",
            "spatial/tissue_positions.tsv",
            "spatial/tissue_positions_list.csv",
            "spatial/tissue_positions_list.tsv",
        ),
    )
    if pos_path is None:
        raise FileNotFoundError(
            f"Could not find tissue_positions(.csv/.tsv) in Visium directory {base.name}"
        )

    expr_path = _find_first_file(
        base,
        (
            "spot_gene_expression.csv",
            "spot_gene_expression.tsv",
            "gene_expression.csv",
            "gene_expression.tsv",
            "counts.csv",
            "counts.tsv",
        ),
    )
    if expr_path is None:
        raise FileNotFoundError(
            f"Could not find spot_gene_expression(.csv/.tsv) in Visium directory {base.name}"
        )

    pos_df, format_version = _load_visium_positions(pos_path)
    expr_obs_ids, raw_genes, raw_mat = _parse_expression_table(
        expr_path,
        pos_df["barcode"].tolist(),
        obs_id_aliases=("barcode", "spot_id"),
    )
    aligned_meta, gene_names, counts_matrix = _align_obs_and_expression(
        pos_df, "barcode", expr_obs_ids, raw_genes, raw_mat
    )
    coords_um = aligned_meta[["x_um", "y_um"]].to_numpy(dtype=np.float64)

    resolved_sample_id = sample_id or base.name or "visium_sample"
    return SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=gene_names,
        counts_matrix=counts_matrix,
        metadata=aligned_meta,
        platform="visium",
        sample_id=resolved_sample_id,
        attrs={
            "source_format": format_version,
            "positions_file": pos_path.name,
            "expression_file": expr_path.name,
        },
    )


def load_merfish_dir(
    data_dir: Union[str, Path],
    sample_id: Optional[str] = None,
) -> SpatialTissueDataset:
    """Load a MERFISH-style directory (`cell_metadata.csv` + `cell_by_gene.csv`)."""
    base = Path(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"MERFISH directory does not exist: {base.name}")

    meta_path = _find_first_file(
        base,
        ("cell_metadata.csv", "cell_metadata.tsv", "cells.csv", "cells.tsv"),
    )
    if meta_path is None:
        raise FileNotFoundError(
            f"Could not find cell_metadata(.csv/.tsv) in MERFISH directory {base.name}"
        )

    expr_path = _find_first_file(
        base,
        ("cell_by_gene.csv", "cell_by_gene.tsv", "counts.csv", "counts.tsv"),
    )
    if expr_path is None:
        raise FileNotFoundError(
            f"Could not find cell_by_gene(.csv/.tsv) in MERFISH directory {base.name}"
        )

    meta_df = _read_table(meta_path, header=0)
    meta_df.columns = [str(c).strip() for c in meta_df.columns]
    col_lower = {c.lower(): c for c in meta_df.columns}

    id_col = col_lower.get("cell_id") or col_lower.get("barcode") or meta_df.columns[0]
    meta_df = meta_df.copy()
    meta_df["cell_id"] = meta_df[id_col].astype(str).str.strip()

    if "x_um" in col_lower and "y_um" in col_lower:
        x_vals = pd.to_numeric(meta_df[col_lower["x_um"]], errors="raise").to_numpy(dtype=np.float64)
        y_vals = pd.to_numeric(meta_df[col_lower["y_um"]], errors="raise").to_numpy(dtype=np.float64)
    elif "center_x" in col_lower and "center_y" in col_lower:
        x_vals = pd.to_numeric(meta_df[col_lower["center_x"]], errors="raise").to_numpy(dtype=np.float64)
        y_vals = pd.to_numeric(meta_df[col_lower["center_y"]], errors="raise").to_numpy(dtype=np.float64)
    else:
        raise ValueError(
            "MERFISH cell_metadata table must contain (x_um, y_um) or (center_x, center_y)"
        )

    meta_df["x_um"] = x_vals
    meta_df["y_um"] = y_vals
    if "cell_type_hint" not in meta_df.columns and "cell_type" in col_lower:
        meta_df["cell_type_hint"] = meta_df[col_lower["cell_type"]].astype(str).str.strip()

    expr_obs_ids, raw_genes, raw_mat = _parse_expression_table(
        expr_path,
        meta_df["cell_id"].tolist(),
        obs_id_aliases=("cell_id", "barcode"),
    )
    aligned_meta, gene_names, counts_matrix = _align_obs_and_expression(
        meta_df, "cell_id", expr_obs_ids, raw_genes, raw_mat
    )
    coords_um = aligned_meta[["x_um", "y_um"]].to_numpy(dtype=np.float64)

    resolved_sample_id = sample_id or base.name or "merfish_sample"
    return SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=gene_names,
        counts_matrix=counts_matrix,
        metadata=aligned_meta,
        platform="merfish",
        sample_id=resolved_sample_id,
        attrs={
            "source_format": "merfish_tabular",
            "metadata_file": meta_path.name,
            "expression_file": expr_path.name,
        },
    )


def load_bundle_dir(
    data_dir: Union[str, Path],
    sample_id: Optional[str] = None,
) -> SpatialTissueDataset:
    """Load a `dataset_schema.json` + `dataset_arrays.npz` bundle."""
    base = Path(data_dir)
    schema_path = base / "dataset_schema.json"
    npz_path = base / "dataset_arrays.npz"
    if not schema_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(
            f"Bundle directory {base.name} must contain dataset_schema.json and dataset_arrays.npz"
        )

    with schema_path.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)

    platform = str(schema.get("platform", "visium")).strip().lower()
    if platform not in ("visium", "merfish"):
        raise ValueError(f"Unsupported platform in bundle schema: {platform!r}")

    with np.load(npz_path, allow_pickle=False) as arrs:
        coords_um = np.asarray(arrs["coords_um"], dtype=np.float64)
        counts_raw = np.asarray(arrs["counts_matrix"], dtype=np.float64)
        raw_genes = [str(g) for g in arrs["gene_names"].tolist()]
        obs_ids = [str(oid) for oid in arrs["obs_ids"].tolist()]

    gene_names, counts_matrix = _aggregate_duplicate_genes(raw_genes, counts_raw)
    id_col = "barcode" if platform == "visium" else "cell_id"
    meta_df = pd.DataFrame(
        {
            id_col: obs_ids,
            "x_um": coords_um[:, 0],
            "y_um": coords_um[:, 1],
        }
    )

    resolved_sample_id = sample_id or str(schema.get("sample_id") or base.name or "bundle_sample")
    return SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=gene_names,
        counts_matrix=counts_matrix,
        metadata=meta_df,
        platform=platform,  # type: ignore[arg-type]
        sample_id=resolved_sample_id,
        attrs={
            "source_format": "json_npz_bundle",
            "schema_version": str(schema.get("schema_version", "1.0")),
        },
    )


def load_spatial_dataset(
    data_dir: Union[str, Path],
    platform: Literal["visium", "merfish", "auto"] = "auto",
    sample_id: Optional[str] = None,
) -> SpatialTissueDataset:
    """Load a Visium, MERFISH, or JSON/NPZ bundle directory."""
    base = Path(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Spatial dataset directory does not exist: {base.name}")

    has_visium = (
        _find_first_file(
            base,
            (
                "tissue_positions.csv",
                "tissue_positions.tsv",
                "tissue_positions_list.csv",
                "tissue_positions_list.tsv",
                "spatial/tissue_positions.csv",
                "spatial/tissue_positions.tsv",
                "spatial/tissue_positions_list.csv",
                "spatial/tissue_positions_list.tsv",
            ),
        )
        is not None
    )
    has_merfish = (
        _find_first_file(
            base, ("cell_metadata.csv", "cell_metadata.tsv", "cells.csv", "cells.tsv")
        )
        is not None
    )
    has_bundle = (base / "dataset_schema.json").is_file() and (
        base / "dataset_arrays.npz"
    ).is_file()

    if platform == "visium":
        if has_visium:
            return load_visium_dir(base, sample_id=sample_id)
        if has_bundle:
            return load_bundle_dir(base, sample_id=sample_id)
        return load_visium_dir(base, sample_id=sample_id)

    if platform == "merfish":
        if has_merfish:
            return load_merfish_dir(base, sample_id=sample_id)
        if has_bundle:
            return load_bundle_dir(base, sample_id=sample_id)
        return load_merfish_dir(base, sample_id=sample_id)

    if platform == "auto":
        if has_visium:
            return load_visium_dir(base, sample_id=sample_id)
        if has_merfish:
            return load_merfish_dir(base, sample_id=sample_id)
        if has_bundle:
            return load_bundle_dir(base, sample_id=sample_id)
        raise FileNotFoundError(
            f"Could not detect Visium, MERFISH, or JSON/NPZ bundle files in {base.name}"
        )

    raise ValueError(f"Unsupported platform {platform!r}; expected 'visium', 'merfish', or 'auto'")


def export_spatial_dataset(
    dataset: SpatialTissueDataset,
    out_dir: Union[str, Path],
    include_npz: bool = True,
) -> Dict[str, Path]:
    """Export a validated dataset to platform CSVs plus `dataset_schema.json` (and optional NPZ)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    if dataset.platform == "visium":
        id_col = "barcode"
        if "barcode" in dataset.metadata.columns:
            obs_ids = dataset.metadata["barcode"].astype(str).tolist()
        elif "cell_id" in dataset.metadata.columns:
            obs_ids = dataset.metadata["cell_id"].astype(str).tolist()
        else:
            obs_ids = [f"SPOT_{i:04d}" for i in range(dataset.n_obs)]

        pos_df = pd.DataFrame(
            {
                "barcode": obs_ids,
                "in_tissue": np.ones(dataset.n_obs, dtype=int),
                "array_row": np.round(dataset.coords_um[:, 1] / 100.0).astype(int),
                "array_col": np.round(dataset.coords_um[:, 0] / 100.0).astype(int),
                "pxl_row_in_fullres": dataset.coords_um[:, 1],
                "pxl_col_in_fullres": dataset.coords_um[:, 0],
                "x_um": dataset.coords_um[:, 0],
                "y_um": dataset.coords_um[:, 1],
            }
        )
        for extra_col in ("region", "cell_type_hint"):
            if extra_col in dataset.metadata.columns:
                pos_df[extra_col] = dataset.metadata[extra_col].values

        pos_file = out_path / "tissue_positions.csv"
        pos_df.to_csv(pos_file, index=False)
        written["positions_csv"] = pos_file

        expr_df = pd.DataFrame(dataset.counts_matrix, columns=dataset.gene_names)
        expr_df.insert(0, "barcode", obs_ids)
        expr_file = out_path / "spot_gene_expression.csv"
        expr_df.to_csv(expr_file, index=False)
        written["expression_csv"] = expr_file
    else:
        id_col = "cell_id"
        if "cell_id" in dataset.metadata.columns:
            obs_ids = dataset.metadata["cell_id"].astype(str).tolist()
        elif "barcode" in dataset.metadata.columns:
            obs_ids = dataset.metadata["barcode"].astype(str).tolist()
        else:
            obs_ids = [f"CELL_{i:04d}" for i in range(dataset.n_obs)]

        meta_df = pd.DataFrame(
            {
                "cell_id": obs_ids,
                "center_x": dataset.coords_um[:, 0],
                "center_y": dataset.coords_um[:, 1],
                "x_um": dataset.coords_um[:, 0],
                "y_um": dataset.coords_um[:, 1],
            }
        )
        for extra_col in ("region", "cell_type_hint"):
            if extra_col in dataset.metadata.columns:
                meta_df[extra_col] = dataset.metadata[extra_col].values

        meta_file = out_path / "cell_metadata.csv"
        meta_df.to_csv(meta_file, index=False)
        written["metadata_csv"] = meta_file

        expr_df = pd.DataFrame(dataset.counts_matrix, columns=dataset.gene_names)
        expr_df.insert(0, "cell_id", obs_ids)
        expr_file = out_path / "cell_by_gene.csv"
        expr_df.to_csv(expr_file, index=False)
        written["expression_csv"] = expr_file

    schema_payload = _sanitize_obj(
        {
            "schema_version": "1.0",
            "platform": dataset.platform,
            "sample_id": dataset.sample_id,
            "n_obs": dataset.n_obs,
            "n_genes": dataset.n_genes,
            "gene_names": list(dataset.gene_names),
            "metadata_columns": [str(c) for c in dataset.metadata.columns],
            "id_column": id_col,
        }
    )
    schema_file = out_path / "dataset_schema.json"
    with schema_file.open("w", encoding="utf-8") as fh:
        json.dump(schema_payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    written["schema_json"] = schema_file

    if include_npz:
        npz_file = out_path / "dataset_arrays.npz"
        np.savez_compressed(
            npz_file,
            coords_um=dataset.coords_um,
            counts_matrix=dataset.counts_matrix,
            gene_names=np.asarray(dataset.gene_names, dtype=str),
            obs_ids=np.asarray([sanitize_text(o) for o in obs_ids], dtype=str),
        )
        written["arrays_npz"] = npz_file

    return written


def from_anndata(
    adata: Any,
    platform: Literal["visium", "merfish"] = "visium",
    coords_key: str = "spatial",
    sample_id: str = "anndata_sample",
    require_anndata: bool = False,
) -> SpatialTissueDataset:
    """Convert an AnnData object (or `.h5ad` path when `anndata` is installed) to SpatialTissueDataset."""
    if isinstance(adata, (str, os.PathLike)) or require_anndata:
        try:
            import anndata as ad  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "anndata is required to read .h5ad files or enforce AnnData typing; "
                "install with `pip install anndata` or pass CSV/TSV directories."
            ) from exc

        if isinstance(adata, (str, os.PathLike)):
            adata = ad.read_h5ad(str(adata))
        elif require_anndata and not isinstance(adata, ad.AnnData):
            raise TypeError(f"Expected anndata.AnnData instance, got {type(adata).__name__}")

    if not hasattr(adata, "X"):
        raise TypeError("Object passed to from_anndata must expose `.X`")

    X = adata.X
    if hasattr(X, "toarray"):
        counts_raw = np.asarray(X.toarray(), dtype=np.float64)
    else:
        counts_raw = np.asarray(X, dtype=np.float64)

    if counts_raw.ndim == 1:
        counts_raw = counts_raw.reshape(1, -1)
    if counts_raw.ndim != 2:
        raise ValueError(f"Expected 2D expression matrix `.X`, got shape {counts_raw.shape}")

    if hasattr(adata, "var_names") and adata.var_names is not None:
        raw_genes = [str(g) for g in list(adata.var_names)]
    elif hasattr(adata, "var") and hasattr(adata.var, "index"):
        raw_genes = [str(g) for g in list(adata.var.index)]
    else:
        raise ValueError("AnnData-like object must expose `.var_names` or `.var.index`")

    gene_names, counts_matrix = _aggregate_duplicate_genes(raw_genes, counts_raw)
    n_obs = counts_matrix.shape[0]

    obs_raw = getattr(adata, "obs", None)
    if isinstance(obs_raw, pd.DataFrame):
        obs_df = obs_raw.copy()
    elif obs_raw is not None:
        obs_df = pd.DataFrame(obs_raw)
    else:
        obs_df = pd.DataFrame(index=[f"OBS_{i:04d}" for i in range(n_obs)])

    if len(obs_df) != n_obs:
        raise ValueError(f"obs length ({len(obs_df)}) != X rows ({n_obs})")

    id_col = "barcode" if platform == "visium" else "cell_id"
    if "cell_id" in obs_df.columns:
        obs_ids = obs_df["cell_id"].astype(str).tolist()
    elif "barcode" in obs_df.columns:
        obs_ids = obs_df["barcode"].astype(str).tolist()
    else:
        obs_ids = [str(idx) for idx in obs_df.index.tolist()]

    obs_df = obs_df.reset_index(drop=True)
    obs_df[id_col] = obs_ids

    coords_um: Optional[np.ndarray] = None
    obsm = getattr(adata, "obsm", None)
    if obsm is not None and coords_key in obsm:
        c_raw = np.asarray(obsm[coords_key], dtype=np.float64)
        if c_raw.ndim == 1:
            c_raw = c_raw.reshape(1, -1)
        if c_raw.shape[0] != n_obs or c_raw.shape[1] < 2:
            raise ValueError(
                f"obsm[{coords_key!r}] must have shape ({n_obs}, >=2), got {c_raw.shape}"
            )
        coords_um = c_raw[:, :2]
    elif "x_um" in obs_df.columns and "y_um" in obs_df.columns:
        coords_um = obs_df[["x_um", "y_um"]].to_numpy(dtype=np.float64)
    elif "center_x" in obs_df.columns and "center_y" in obs_df.columns:
        coords_um = obs_df[["center_x", "center_y"]].to_numpy(dtype=np.float64)

    if coords_um is None:
        raise ValueError(
            f"Could not find coordinates in obsm[{coords_key!r}] or obs[(x_um, y_um) / (center_x, center_y)]"
        )

    obs_df["x_um"] = coords_um[:, 0]
    obs_df["y_um"] = coords_um[:, 1]
    if "cell_type_hint" not in obs_df.columns and "cell_type" in obs_df.columns:
        obs_df["cell_type_hint"] = obs_df["cell_type"].astype(str)

    return SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=gene_names,
        counts_matrix=counts_matrix,
        metadata=obs_df,
        platform=platform,
        sample_id=sample_id,
        attrs={"source_format": "anndata_adapter"},
    )


def _sample_disk_points(
    rng: np.random.Generator,
    n_points: int,
    r_inner: float,
    r_outer: float,
    jitter: float = 0.04,
) -> np.ndarray:
    """Deterministic low-discrepancy Vogel spiral points in an annulus [r_inner, r_outer]."""
    if n_points <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    frac = idx / float(n_points)
    radii = np.sqrt(r_inner * r_inner + frac * (r_outer * r_outer - r_inner * r_inner))
    theta = idx * golden_angle + rng.normal(0.0, jitter, size=n_points)
    x = radii * np.cos(theta)
    y = radii * np.sin(theta)
    if jitter > 0.0:
        span = max(r_outer - r_inner, 20.0)
        x = x + rng.normal(0.0, jitter * 0.25 * span, size=n_points)
        y = y + rng.normal(0.0, jitter * 0.25 * span, size=n_points)
    return np.column_stack([x, y])


def generate_benchmark_visium_slice(
    seed: int = 42,
    n_spots: int = 420,
) -> SpatialTissueDataset:
    """Generate a deterministic hypoxic-acidotic melanoma 10x Visium benchmark slice."""
    if n_spots < 10:
        raise ValueError("n_spots must be >= 10")

    rng = np.random.default_rng(seed)
    radius_um = 420.0

    # Generate dense hexagonal Visium lattice and select closest `n_spots` within disk.
    pitch = 36.0
    xs: List[float] = []
    ys: List[float] = []
    row_step = pitch * math.sqrt(3.0) / 2.0
    n_rows = int(math.ceil(radius_um / row_step)) + 2
    n_cols = int(math.ceil(radius_um / pitch)) + 2
    for r_idx in range(-n_rows, n_rows + 1):
        y_val = r_idx * row_step
        x_offset = 0.5 * pitch if (r_idx % 2) else 0.0
        for c_idx in range(-n_cols, n_cols + 1):
            x_val = c_idx * pitch + x_offset
            if x_val * x_val + y_val * y_val <= (radius_um * 1.15) ** 2:
                xs.append(x_val)
                ys.append(y_val)

    grid_pts = np.column_stack([np.asarray(xs), np.asarray(ys)])
    radii_all = np.linalg.norm(grid_pts, axis=1)
    order = np.argsort(radii_all, kind="mergesort")
    if len(order) >= n_spots:
        coords_um = grid_pts[order[:n_spots]].copy()
    else:
        coords_um = _sample_disk_points(rng, n_spots, 0.0, radius_um, jitter=0.02)

    coords_um = coords_um + rng.normal(0.0, 2.5, size=coords_um.shape)
    r = np.linalg.norm(coords_um, axis=1)

    genes = list(CANONICAL_GENES)
    g_idx = {g: i for i, g in enumerate(genes)}
    rates = np.full((n_spots, len(genes)), 2.5, dtype=np.float64)

    # Smooth spatial gradients + distinct compartment profiles.
    core_w = 1.0 / (1.0 + np.exp((r - 170.0) / 24.0))
    rim_w = np.exp(-0.5 * ((r - 242.0) / 52.0) ** 2)
    periph_w = 1.0 / (1.0 + np.exp(-(r - 315.0) / 24.0))

    for g in GENE_PANELS["hypoxia"]:
        rates[:, g_idx[g]] += 55.0 * core_w + 4.0 * rim_w
    for g in GENE_PANELS["necrosis"]:
        rates[:, g_idx[g]] += 38.0 * core_w + 3.0 * rim_w
    for g in GENE_PANELS["proliferation"]:
        rates[:, g_idx[g]] += 46.0 * rim_w + 6.0 * periph_w + 1.5 * core_w
    for g in GENE_PANELS["stroma"]:
        rates[:, g_idx[g]] += 16.0 * periph_w + 3.5 * rim_w
    for g in GENE_PANELS["immune"]:
        rates[:, g_idx[g]] += 14.0 * periph_w + 3.0 * rim_w

    # Per-gene baseline heterogeneity and Poisson UMI sampling.
    gene_scale = rng.uniform(0.85, 1.15, size=(1, len(genes)))
    counts = rng.poisson(np.clip(rates * gene_scale, 0.1, None)).astype(np.float64)

    regions = np.where(
        r < 170.0,
        "hypoxic_acidotic_core",
        np.where(r < 315.0, "proliferative_rim", "peripheral_margin"),
    )
    hints = np.where(
        r < 170.0,
        "tumor_hypoxic",
        np.where(r < 315.0, "tumor_prolif", "stroma_margin"),
    )
    barcodes = [f"VISIUM_SPOT_{i:04d}-1" for i in range(n_spots)]
    meta = pd.DataFrame(
        {
            "barcode": barcodes,
            "in_tissue": np.ones(n_spots, dtype=int),
            "array_row": np.round(coords_um[:, 1] / 100.0).astype(int),
            "array_col": np.round(coords_um[:, 0] / 100.0).astype(int),
            "pxl_row_in_fullres": coords_um[:, 1],
            "pxl_col_in_fullres": coords_um[:, 0],
            "x_um": coords_um[:, 0],
            "y_um": coords_um[:, 1],
            "region": regions.tolist(),
            "cell_type_hint": hints.tolist(),
        }
    )

    return SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=genes,
        counts_matrix=counts,
        metadata=meta,
        platform="visium",
        sample_id="visium_melanoma_slice",
        attrs={
            "benchmark": "hypoxic_acidotic_melanoma",
            "seed": int(seed),
            "radius_um": float(radius_um),
        },
    )


def generate_benchmark_merfish_tme(
    seed: int = 42,
    n_cells: int = 460,
) -> SpatialTissueDataset:
    """Generate a deterministic stromal-excluded cold TME MERFISH benchmark slice."""
    if n_cells < 20:
        raise ValueError("n_cells must be >= 20")

    rng = np.random.default_rng(seed)

    # Exact compartment proportions matching 220 / 115 / 100 / 25 at n_cells=460.
    n_tumor = max(1, int(round(n_cells * (220.0 / 460.0))))
    n_caf = max(1, int(round(n_cells * (115.0 / 460.0))))
    n_cd8 = max(1, int(round(n_cells * (100.0 / 460.0))))
    n_mac = max(1, n_cells - n_tumor - n_caf - n_cd8)
    while n_tumor + n_caf + n_cd8 + n_mac > n_cells:
        if n_tumor > 1:
            n_tumor -= 1
        elif n_caf > 1:
            n_caf -= 1
        else:
            n_cd8 -= 1

    pts_tumor = _sample_disk_points(rng, n_tumor, 0.0, 178.0, jitter=0.05)
    pts_caf = _sample_disk_points(rng, n_caf, 180.0, 255.0, jitter=0.04)
    pts_cd8 = _sample_disk_points(rng, n_cd8, 255.0, 380.0, jitter=0.04)
    pts_mac = _sample_disk_points(rng, n_mac, 20.0, 200.0, jitter=0.08)

    coords_um = np.vstack([pts_tumor, pts_caf, pts_cd8, pts_mac])
    r = np.linalg.norm(coords_um, axis=1)

    genes = list(CANONICAL_GENES)
    g_idx = {g: i for i, g in enumerate(genes)}
    rates = np.full((n_cells, len(genes)), 1.5, dtype=np.float64)

    # Compartment masks
    sl_tumor = slice(0, n_tumor)
    sl_caf = slice(n_tumor, n_tumor + n_caf)
    sl_cd8 = slice(n_tumor + n_caf, n_tumor + n_caf + n_cd8)
    sl_mac = slice(n_tumor + n_caf + n_cd8, n_cells)

    # Tumor core: proliferating rim + mild hypoxic core
    core_hyp = 1.0 / (1.0 + np.exp((r[sl_tumor] - 95.0) / 22.0))
    for g in GENE_PANELS["proliferation"]:
        rates[sl_tumor, g_idx[g]] += 42.0 * (1.0 - 0.35 * core_hyp)
    for g in GENE_PANELS["hypoxia"]:
        rates[sl_tumor, g_idx[g]] += 16.0 * core_hyp + 4.0
    for g in GENE_PANELS["necrosis"]:
        rates[sl_tumor, g_idx[g]] += 10.0 * core_hyp + 2.0

    # Dense CAF barrier ring
    for g in GENE_PANELS["stroma"]:
        rates[sl_caf, g_idx[g]] += 68.0
    for g in GENE_PANELS["hypoxia"]:
        rates[sl_caf, g_idx[g]] += 4.0

    # Excluded CD8+ T-cell margin
    for g in GENE_PANELS["immune"]:
        rates[sl_cd8, g_idx[g]] += 64.0
    for g in GENE_PANELS["proliferation"]:
        rates[sl_cd8, g_idx[g]] += 8.0

    # Sparse macrophages inside tumor edge
    for g in GENE_PANELS["immune"]:
        rates[sl_mac, g_idx[g]] += 28.0
    for g in GENE_PANELS["stroma"]:
        rates[sl_mac, g_idx[g]] += 10.0

    gene_scale = rng.uniform(0.85, 1.15, size=(1, len(genes)))
    counts = rng.poisson(np.clip(rates * gene_scale, 0.1, None)).astype(np.float64)

    regions = (
        ["tumor_core"] * n_tumor
        + ["caf_barrier_ring"] * n_caf
        + ["excluded_cd8_margin"] * n_cd8
        + ["intratumoral_macrophage"] * n_mac
    )
    hints = (
        ["tumor_prolif"] * n_tumor
        + ["caf_stroma"] * n_caf
        + ["cd8_tcell"] * n_cd8
        + ["macrophage"] * n_mac
    )
    cell_ids = [f"MERFISH_CELL_{i:04d}" for i in range(n_cells)]

    meta = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "center_x": coords_um[:, 0],
            "center_y": coords_um[:, 1],
            "x_um": coords_um[:, 0],
            "y_um": coords_um[:, 1],
            "region": regions,
            "cell_type_hint": hints,
        }
    )

    return SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=genes,
        counts_matrix=counts,
        metadata=meta,
        platform="merfish",
        sample_id="merfish_cold_tme",
        attrs={
            "benchmark": "stromal_excluded_cold_tme",
            "seed": int(seed),
            "radius_um": 390.0,
        },
    )


def ensure_sample_data(
    base_dir: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
) -> Dict[str, Path]:
    """Ensure sample Visium and MERFISH directories exist under `spatial_omics_bridge/sample_data/`."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent / "sample_data"
    visium_dir = root / "visium_melanoma_slice"
    merfish_dir = root / "merfish_cold_tme"

    visium_ready = (visium_dir / "tissue_positions.csv").is_file() and (
        visium_dir / "spot_gene_expression.csv"
    ).is_file()
    if overwrite or not visium_ready:
        visium_ds = generate_benchmark_visium_slice(seed=42, n_spots=420)
        export_spatial_dataset(visium_ds, visium_dir, include_npz=True)

    merfish_ready = (merfish_dir / "cell_metadata.csv").is_file() and (
        merfish_dir / "cell_by_gene.csv"
    ).is_file()
    if overwrite or not merfish_ready:
        merfish_ds = generate_benchmark_merfish_tme(seed=42, n_cells=460)
        export_spatial_dataset(merfish_ds, merfish_dir, include_npz=True)

    return {
        "visium_melanoma_slice": visium_dir,
        "merfish_cold_tme": merfish_dir,
    }


__all__ = [
    "CANONICAL_GENES",
    "GENE_PANELS",
    "SpatialTissueDataset",
    "_sanitize_text",
    "ensure_sample_data",
    "export_spatial_dataset",
    "from_anndata",
    "generate_benchmark_merfish_tme",
    "generate_benchmark_visium_slice",
    "load_bundle_dir",
    "load_merfish_dir",
    "load_spatial_dataset",
    "load_visium_dir",
    "sanitize_text",
]
