"""Black-box acceptance and regression tests for `spatial_omics_bridge`."""

from __future__ import annotations

import getpass
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

# Windows OpenMP / Numba / Matplotlib guards MUST run before torch/numba/pyplot imports.
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy import sparse

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import spatial_omics_bridge as sob
from spatial_omics_bridge.biophysical_mapper import (
    CAF,
    CD8_TCELL,
    TUMOR,
    BiophysicalState,
    compute_acid_from_pH,
    compute_module_scores,
    compute_pH_from_acid,
    map_spatial_to_biophysical,
)
from spatial_omics_bridge.counterfactual_predictor import (
    ARM_NAMES,
    CalibratedSliceParams,
    CounterfactualArmResult,
    CounterfactualResult,
    SpatialCounterfactualEngine,
    calibrate_biophysical_params,
    compare_arms_across_seeds,
    export_html_report,
    export_vtk_polydata,
    safe_correlation,
)
from spatial_omics_bridge.schema_io import (
    CANONICAL_GENES,
    GENE_PANELS,
    SpatialTissueDataset,
    ensure_sample_data,
    export_spatial_dataset,
    from_anndata,
    generate_benchmark_merfish_tme,
    generate_benchmark_visium_slice,
    load_bundle_dir,
    load_merfish_dir,
    load_spatial_dataset,
    load_visium_dir,
    sanitize_text,
)


def _local_usernames() -> list[str]:
    generic_ci_names = {
        "runner", "root", "ubuntu", "user", "admin", "administrator",
        "runneradmin", "github", "actions", "ci", "docker", "vscode",
    }
    names: set[str] = set()
    for key in ("USERNAME", "USER"):
        val = os.environ.get(key, "").strip()
        if len(val) >= 2 and val.lower() not in generic_ci_names:
            names.add(val)
    try:
        gp = getpass.getuser().strip()
        if len(gp) >= 2 and gp.lower() not in generic_ci_names:
            names.add(gp)
    except Exception:
        pass
    home_name = Path.home().name.strip()
    if len(home_name) >= 2 and home_name.lower() not in generic_ci_names:
        names.add(home_name)
    return sorted(names, key=len, reverse=True)


_FORBIDDEN_PATH_RE = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)(?:Users)(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+"
    r"|/mnt/[A-Za-z]/(?:Users)/[^\s\"'<>`,;)}\]]+"
    r"|/(?:Users)/[^\s\"'<>`,;)}\]]+",
    re.IGNORECASE,
)


def _assert_no_leaked_paths(text: str, context: str) -> None:
    assert not _FORBIDDEN_PATH_RE.search(text), f"Absolute user path leaked in {context}"
    for uname in _local_usernames():
        assert uname not in text, f"Local username leaked in {context}"


# ---------------------------------------------------------------------------
# M1: Package bootstrap, Schema validation, Loaders, Exporters & AnnData
# ---------------------------------------------------------------------------


def test_package_bootstrap_and_eager_m1_exports() -> None:
    """Package applies OpenMP/Numba guards and exposes M1 APIs cleanly."""
    assert os.environ.get("NUMBA_THREADING_LAYER") in {"tbb", "workqueue", "omp"}
    assert os.environ.get("KMP_DUPLICATE_LIB_OK") == "TRUE"
    assert len(CANONICAL_GENES) == 23
    assert set(GENE_PANELS.keys()) == {
        "hypoxia",
        "proliferation",
        "necrosis",
        "immune",
        "stroma",
    }
    for name in (
        "SpatialTissueDataset",
        "load_spatial_dataset",
        "export_spatial_dataset",
        "from_anndata",
        "generate_benchmark_visium_slice",
        "generate_benchmark_merfish_tme",
    ):
        assert hasattr(sob, name)
    with pytest.raises(AttributeError):
        getattr(sob, "nonexistent_symbol_xyz")


@pytest.mark.parametrize(
    ("platform", "generator"),
    [
        ("visium", lambda: generate_benchmark_visium_slice(seed=17, n_spots=48)),
        ("merfish", lambda: generate_benchmark_merfish_tme(seed=17, n_cells=56)),
    ],
)
def test_csv_and_bundle_roundtrip(tmp_path: Path, platform: str, generator) -> None:
    """Visium 2.x, MERFISH CSV, and JSON/NPZ bundle round-trip cleanly with auto-detection."""
    ds = generator()
    out_dir = tmp_path / f"{platform}_roundtrip"
    written = export_spatial_dataset(ds, out_dir, include_npz=True)
    assert written["schema_json"].is_file()
    assert written["arrays_npz"].is_file()

    # 1) Full directory load via platform="auto"
    reloaded = load_spatial_dataset(out_dir, platform="auto")
    assert reloaded.platform == platform
    assert reloaded.n_obs == ds.n_obs
    assert reloaded.n_genes == ds.n_genes
    assert reloaded.gene_names == ds.gene_names
    np.testing.assert_allclose(reloaded.coords_um, ds.coords_um, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(reloaded.counts_matrix, ds.counts_matrix, rtol=1e-6, atol=1e-6)

    # 2) Pure JSON/NPZ bundle fallback when tabular CSVs are removed
    bundle_only_dir = tmp_path / f"{platform}_bundle_only"
    bundle_only_dir.mkdir()
    (bundle_only_dir / "dataset_schema.json").write_text(
        written["schema_json"].read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (bundle_only_dir / "dataset_arrays.npz").write_bytes(
        written["arrays_npz"].read_bytes()
    )

    via_auto = load_spatial_dataset(bundle_only_dir, platform="auto")
    via_bundle = load_bundle_dir(bundle_only_dir)
    for loaded in (via_auto, via_bundle):
        assert loaded.platform == platform
        assert loaded.sample_id == ds.sample_id
        assert loaded.gene_names == ds.gene_names
        np.testing.assert_allclose(loaded.coords_um, ds.coords_um)
        np.testing.assert_allclose(loaded.counts_matrix, ds.counts_matrix)


def test_visium_1x_headerless_and_in_tissue_filtering(tmp_path: Path) -> None:
    """SpaceRanger 1.x headerless 6-column CSV filters in_tissue==1 and loads cleanly."""
    vis_dir = tmp_path / "visium_1x"
    vis_dir.mkdir()

    # 4 rows: 1 out-of-tissue spot should be filtered out.
    pos_rows = [
        "AAACAAGTATCTCCCA-1,1,10,12,120.5,240.5",
        "AAACACCAATAACTGC-1,0,11,13,999.0,999.0",
        "AAACAGAGCGACTCCT-1,1,12,14,180.0,300.0",
        "AAACAGCTTTCAGAAG-1,1,14,16,220.0,360.0",
    ]
    (vis_dir / "tissue_positions_list.csv").write_text(
        "\n".join(pos_rows) + "\n", encoding="utf-8"
    )
    expr_df = pd.DataFrame(
        {
            "barcode": [
                "AAACAAGTATCTCCCA-1",
                "AAACACCAATAACTGC-1",
                "AAACAGAGCGACTCCT-1",
                "AAACAGCTTTCAGAAG-1",
            ],
            "VEGFA": [42.0, 999.0, 10.0, 5.0],
            "MKI67": [2.0, 999.0, 35.0, 28.0],
        }
    )
    expr_df.to_csv(vis_dir / "spot_gene_expression.csv", index=False)

    ds = load_visium_dir(vis_dir, sample_id="v1_test")
    assert ds.platform == "visium"
    assert ds.sample_id == "v1_test"
    assert ds.attrs.get("source_format") == "visium_1x_headerless"
    assert ds.n_obs == 3
    assert ds.metadata["barcode"].tolist() == [
        "AAACAAGTATCTCCCA-1",
        "AAACAGAGCGACTCCT-1",
        "AAACAGCTTTCAGAAG-1",
    ]
    np.testing.assert_allclose(
        ds.coords_um,
        np.array([[240.5, 120.5], [300.0, 180.0], [360.0, 220.0]]),
    )
    np.testing.assert_allclose(ds.get_gene_expression("vegfa"), [42.0, 10.0, 5.0])


def test_visium_tsv_transposed_and_duplicate_gene_summation(tmp_path: Path) -> None:
    """Visium `.tsv` with spatial/ subdir, transposed genes x spots, and duplicate genes."""
    vis_dir = tmp_path / "visium_tsv_transposed"
    (vis_dir / "spatial").mkdir(parents=True)

    pos_df = pd.DataFrame(
        {
            "barcode": ["SPOT_A", "SPOT_B", "SPOT_C"],
            "in_tissue": [1, 1, 1],
            "array_col": [1, 2, 3],
            "array_row": [4, 5, 6],
        }
    )
    pos_df.to_csv(vis_dir / "spatial" / "tissue_positions.tsv", sep="\t", index=False)

    # Transposed matrix: genes in rows, barcodes in columns, case-insensitive duplicates + blank name.
    transposed_df = pd.DataFrame(
        {
            "gene": ["vegfa", " VEGFA ", "ca9", "   ", "Mki67"],
            "SPOT_A": [10.0, 5.0, 12.0, 99.0, 2.0],
            "SPOT_B": [3.0, 4.0, 1.0, 99.0, 20.0],
            "SPOT_C": [1.0, 2.0, 0.5, 99.0, 30.0],
        }
    )
    transposed_df.to_csv(vis_dir / "gene_expression.tsv", sep="\t", index=False)

    ds = load_spatial_dataset(vis_dir, platform="visium")
    assert ds.n_obs == 3
    assert ds.gene_names == ["VEGFA", "CA9", "MKI67"]
    # Fallback array_col/row scaled by 100.0 um/unit
    np.testing.assert_allclose(
        ds.coords_um,
        np.array([[100.0, 400.0], [200.0, 500.0], [300.0, 600.0]]),
    )
    np.testing.assert_allclose(ds.get_gene_expression("VEGFA"), [15.0, 7.0, 3.0])
    np.testing.assert_allclose(ds.get_gene_expression("MKI67"), [2.0, 20.0, 30.0])


def test_merfish_tsv_and_duplicate_gene_summation(tmp_path: Path) -> None:
    """MERFISH `.tsv` with center_x/center_y and case-insensitive duplicate gene sum."""
    mer_dir = tmp_path / "merfish_tsv"
    mer_dir.mkdir()

    meta_df = pd.DataFrame(
        {
            "cell_id": ["C1", "C2", "C3"],
            "center_x": [-50.0, 0.0, 80.0],
            "center_y": [10.0, -20.0, 30.0],
            "cell_type": ["tumor_prolif", "caf_stroma", "cd8_tcell"],
        }
    )
    meta_df.to_csv(mer_dir / "cell_metadata.tsv", sep="\t", index=False)

    expr_df = pd.DataFrame(
        {
            "cell_id": ["C1", "C2", "C3"],
            "cd8a": [1.0, 2.0, 30.0],
            "CD8A ": [0.5, 1.0, 15.0],
            "COL1A1": [2.0, 50.0, 1.0],
        }
    )
    expr_df.to_csv(mer_dir / "cell_by_gene.tsv", sep="\t", index=False)

    ds = load_merfish_dir(mer_dir)
    assert ds.platform == "merfish"
    assert ds.gene_names == ["CD8A", "COL1A1"]
    assert ds.metadata["cell_type_hint"].tolist() == [
        "tumor_prolif",
        "caf_stroma",
        "cd8_tcell",
    ]
    np.testing.assert_allclose(ds.get_gene_expression("CD8A"), [1.5, 3.0, 45.0])


@pytest.mark.parametrize("matrix_kind", ["dense", "sparse_csr", "1d_single"])
@pytest.mark.parametrize("coord_source", ["obsm_spatial", "obs_xy", "obs_center_xy"])
def test_from_anndata_duck_typed_mocks(matrix_kind: str, coord_source: str) -> None:
    """from_anndata supports dense/sparse matrices, .obsm/.obs coords, index IDs & dup genes."""
    if matrix_kind == "1d_single":
        n_obs = 1
        X = np.array([10.0, 5.0, 7.0], dtype=np.float64)
        obs_index = ["CELL_ONLY"]
    else:
        n_obs = 3
        dense_mat = np.array(
            [[10.0, 2.0, 1.0], [1.0, 3.0, 20.0], [0.0, 0.0, 0.0]], dtype=np.float64
        )
        X = sparse.csr_matrix(dense_mat) if matrix_kind == "sparse_csr" else dense_mat
        obs_index = ["CELL_0", "CELL_1", "CELL_2"]

    coords = np.column_stack(
        [np.arange(n_obs, dtype=np.float64) * 25.0, np.arange(n_obs, dtype=np.float64) * -15.0]
    )
    obs = pd.DataFrame(index=pd.Index(obs_index, name="obs_id"))
    obsm = {}

    if coord_source == "obsm_spatial":
        # 3-column spatial coordinate array should slice to first 2 columns.
        obsm["spatial"] = np.column_stack([coords, np.ones(n_obs)])
    elif coord_source == "obs_xy":
        obs["x_um"] = coords[:, 0]
        obs["y_um"] = coords[:, 1]
    else:
        obs["center_x"] = coords[:, 0]
        obs["center_y"] = coords[:, 1]

    mock_adata = SimpleNamespace(
        X=X,
        var_names=["vegfa", " VEGFA ", "CD8A"],
        obs=obs,
        obsm=obsm,
    )
    ds = from_anndata(mock_adata, platform="merfish", sample_id="mock_ad")
    assert ds.platform == "merfish"
    assert ds.n_obs == n_obs
    assert ds.gene_names == ["VEGFA", "CD8A"]
    assert ds.metadata["cell_id"].tolist() == obs_index
    np.testing.assert_allclose(ds.coords_um, coords)
    if matrix_kind == "1d_single":
        np.testing.assert_allclose(ds.get_gene_expression("VEGFA"), [15.0])
    else:
        np.testing.assert_allclose(ds.get_gene_expression("VEGFA"), [12.0, 4.0, 0.0])


def test_from_anndata_import_error_when_required_or_h5ad(tmp_path: Path) -> None:
    """from_anndata raises an informative ImportError when anndata is absent."""
    if importlib.util.find_spec("anndata") is not None:
        pytest.skip("anndata is installed in this environment")

    mock_adata = SimpleNamespace(
        X=np.ones((2, 2), dtype=np.float64),
        var_names=["VEGFA", "MKI67"],
        obs=pd.DataFrame({"x_um": [0.0, 1.0], "y_um": [0.0, 1.0]}, index=["A", "B"]),
        obsm={},
    )
    with pytest.raises(ImportError, match="anndata"):
        from_anndata(mock_adata, require_anndata=True)

    fake_h5ad = tmp_path / "dummy.h5ad"
    with pytest.raises(ImportError, match="anndata"):
        from_anndata(fake_h5ad)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"counts_matrix": np.array([[np.nan, 1.0]])}, ValueError),
        ({"counts_matrix": np.array([[-0.5, 1.0]])}, ValueError),
        ({"coords_um": np.array([[np.inf, 0.0]])}, ValueError),
        ({"gene_names": ["VEGFA", "vegfa"]}, ValueError),
        ({"gene_names": ["VEGFA", ""]}, ValueError),
        ({"platform": "xenium"}, ValueError),
    ],
)
def test_spatial_dataset_validation_guards(kwargs: dict, exc_type: type[Exception]) -> None:
    """SpatialTissueDataset rejects non-finite, negative, duplicate-gene, or invalid inputs."""
    base = {
        "coords_um": np.array([[0.0, 0.0]]),
        "gene_names": ["VEGFA", "MKI67"],
        "counts_matrix": np.array([[1.0, 2.0]]),
        "metadata": pd.DataFrame({"barcode": ["B0"]}),
        "platform": "visium",
    }
    base.update(kwargs)
    with pytest.raises(exc_type):
        SpatialTissueDataset(**base)


def test_benchmark_visium_and_merfish_spatial_anatomy_and_sample_data(tmp_path: Path) -> None:
    """Sample data on disk and benchmark generators reflect canonical tumor-TME anatomy."""
    # Determinism check
    vis_a = generate_benchmark_visium_slice(seed=42, n_spots=420)
    vis_b = generate_benchmark_visium_slice(seed=42, n_spots=420)
    np.testing.assert_array_equal(vis_a.coords_um, vis_b.coords_um)
    np.testing.assert_array_equal(vis_a.counts_matrix, vis_b.counts_matrix)

    # Visium anatomy: hypoxic core (r < 170) vs proliferative rim (170 <= r < 315)
    r_vis = np.linalg.norm(vis_a.coords_um, axis=1)
    core = r_vis < 170.0
    rim = (r_vis >= 170.0) & (r_vis < 315.0)
    periph = r_vis >= 315.0
    assert core.sum() > 20 and rim.sum() > 20 and periph.sum() > 10

    for hyp_gene in ("VEGFA", "CA9"):
        expr = vis_a.get_gene_expression(hyp_gene)
        assert float(expr[core].mean()) > 3.0 * float(expr[rim].mean())

    mki67 = vis_a.get_gene_expression("MKI67")
    assert float(mki67[rim].mean()) > 3.0 * float(mki67[core].mean())
    assert float(mki67[rim].mean()) > 2.0 * float(mki67[periph].mean())

    # MERFISH anatomy: tumor core (r < 180) vs CAF ring (180 <= r < 255) vs CD8 margin (255 <= r < 380)
    mer = generate_benchmark_merfish_tme(seed=42, n_cells=460)
    r_mer = np.linalg.norm(mer.coords_um, axis=1)
    caf_ring = (r_mer >= 180.0) & (r_mer < 255.0)
    cd8_margin = (r_mer >= 255.0) & (r_mer < 380.0)
    tumor_core = r_mer < 178.0
    assert caf_ring.sum() >= 80 and cd8_margin.sum() >= 80 and tumor_core.sum() >= 180

    for caf_gene in ("COL1A1", "FAP"):
        expr = mer.get_gene_expression(caf_gene)
        assert float(expr[caf_ring].mean()) > 4.0 * float(expr[tumor_core].mean())
        assert float(expr[caf_ring].mean()) > 4.0 * float(expr[cd8_margin].mean())

    cd8a = mer.get_gene_expression("CD8A")
    assert float(cd8a[cd8_margin].mean()) > 3.0 * float(cd8a[caf_ring].mean())
    assert float(cd8a[cd8_margin].mean()) > 3.0 * float(cd8a[tumor_core].mean())

    # Committed sample_data directories load identically and pass summary schema checks.
    sample_root = _PKG_DIR / "sample_data"
    assert (sample_root / "visium_melanoma_slice" / "tissue_positions.csv").is_file()
    assert (sample_root / "merfish_cold_tme" / "cell_metadata.csv").is_file()

    vis_disk = load_spatial_dataset(sample_root / "visium_melanoma_slice", platform="auto")
    mer_disk = load_spatial_dataset(sample_root / "merfish_cold_tme", platform="auto")
    assert vis_disk.n_obs == 420 and vis_disk.platform == "visium"
    assert mer_disk.n_obs == 460 and mer_disk.platform == "merfish"
    assert vis_disk.to_dict_summary()["canonical_genes_present"] == 23
    assert mer_disk.to_dict_summary()["canonical_genes_present"] == 23

    # ensure_sample_data writes valid datasets into a fresh directory.
    fresh_paths = ensure_sample_data(base_dir=tmp_path / "fresh_samples", overwrite=True)
    assert (fresh_paths["visium_melanoma_slice"] / "dataset_schema.json").is_file()
    assert (fresh_paths["merfish_cold_tme"] / "dataset_arrays.npz").is_file()


def test_path_sanitization_and_zero_user_paths_in_sample_data(tmp_path: Path) -> None:
    """Sanitizer strips absolute paths/URLs and sample_data contains zero user paths."""
    sample_dir_text = str(tmp_path / "private_input")
    raw_msg = f"Loaded from {sample_dir_text} and https://example.org/data.csv"
    cleaned = sanitize_text(raw_msg)
    _assert_no_leaked_paths(cleaned, "sanitize_text output")
    assert "http://" not in cleaned and "https://" not in cleaned

    ds = SpatialTissueDataset(
        coords_um=np.array([[0.0, 0.0]]),
        gene_names=["VEGFA"],
        counts_matrix=np.array([[5.0]]),
        metadata=pd.DataFrame({"barcode": ["S0"], "note": [sample_dir_text]}),
        platform="visium",
        sample_id=sample_dir_text,
        attrs={"origin": sample_dir_text},
    )
    summary_json = json.dumps(ds.to_dict_summary(), allow_nan=False)
    _assert_no_leaked_paths(summary_json, "SpatialTissueDataset.to_dict_summary")
    _assert_no_leaked_paths(str(ds.metadata["note"].iloc[0]), "SpatialTissueDataset.metadata")

    sample_root = _PKG_DIR / "sample_data"
    for fpath in sorted(sample_root.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() == ".npz":
            with np.load(fpath, allow_pickle=False) as arrs:
                for key in arrs.files:
                    arr = arrs[key]
                    if arr.dtype.kind in ("U", "S"):
                        _assert_no_leaked_paths(
                            " ".join(str(x) for x in arr.tolist()),
                            f"{fpath.name}:{key}",
                        )
        else:
            content = fpath.read_text(encoding="utf-8", errors="replace")
            _assert_no_leaked_paths(content, str(fpath.relative_to(_PKG_DIR)))


# ---------------------------------------------------------------------------
# M2: Gene-Module Scoring, Coordinate Normalization & TAN Biophysical Mapping
# ---------------------------------------------------------------------------


def _sample_grid_bilinear(coords_norm: np.ndarray, grid: np.ndarray, L: float = 1.0) -> np.ndarray:
    """Black-box bilinear sampler on [-L, L]^2 [G, G] node-centered field."""
    g_size = grid.shape[0]
    dx = (2.0 * L) / float(g_size - 1)
    gx = np.clip((coords_norm[:, 0] + L) / dx, 0.0, float(g_size - 1))
    gy = np.clip((coords_norm[:, 1] + L) / dx, 0.0, float(g_size - 1))
    i0 = np.clip(np.floor(gx).astype(np.int64), 0, g_size - 2)
    j0 = np.clip(np.floor(gy).astype(np.int64), 0, g_size - 2)
    fx = gx - i0
    fy = gy - j0
    return (
        (1.0 - fx) * (1.0 - fy) * grid[i0, j0]
        + fx * (1.0 - fy) * grid[i0 + 1, j0]
        + (1.0 - fx) * fy * grid[i0, j0 + 1]
        + fx * fy * grid[i0 + 1, j0 + 1]
    )


def test_m2_lazy_exports_and_module_score_edge_cases() -> None:
    """Lazy M2 package exports, missing-panel 0.5 fallback, zero-count rows & case folding."""
    assert sob.BiophysicalState is BiophysicalState
    assert sob.compute_module_scores is compute_module_scores
    assert sob.map_spatial_to_biophysical is map_spatial_to_biophysical

    # Only hypoxia ("vegfa" lowercase) and proliferation ("MKI67") present;
    # necrosis, immune, stroma panels are completely absent. Also includes all-zero row.
    ds = SpatialTissueDataset(
        coords_um=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]),
        gene_names=["vegfa", "MKI67"],
        counts_matrix=np.array(
            [
                [100.0, 1.0],
                [5.0, 80.0],
                [0.0, 0.0],  # zero-count row guard
                [40.0, 40.0],
            ],
            dtype=np.float64,
        ),
        metadata=pd.DataFrame({"barcode": ["B0", "B1", "B2", "B3"]}),
        platform="visium",
        sample_id="partial_panel",
    )
    scores = compute_module_scores(ds)
    assert set(scores.keys()) == {
        "hypoxia_score",
        "prolif_score",
        "necrosis_score",
        "immune_score",
        "stroma_score",
    }
    for key, arr in scores.items():
        assert arr.shape == (4,)
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.0) & (arr <= 1.0)), f"{key} outside [0, 1]"

    # Missing panels strictly fall back to 0.5
    for missing_key in ("necrosis_score", "immune_score", "stroma_score"):
        np.testing.assert_allclose(scores[missing_key], np.full(4, 0.5), atol=1e-12)

    # Case-insensitive matching distinguishes high-VEGFA spot from low-VEGFA spot
    assert scores["hypoxia_score"][0] > scores["hypoxia_score"][1]
    assert scores["prolif_score"][1] > scores["prolif_score"][0]


@pytest.mark.parametrize(
    "coords_um",
    [
        np.array([[42.0, -17.5]]),  # N = 1 single spot
        np.array([[100.0, 200.0], [100.0, 200.0], [100.0, 200.0], [100.0, 200.0]]),  # identical coords
    ],
)
def test_m2_degenerate_coordinate_guards(coords_um: np.ndarray) -> None:
    """Single-point (N=1) and identical-coordinate slices map cleanly without NaNs."""
    n = coords_um.shape[0]
    rng = np.random.default_rng(7)
    counts = rng.poisson(10.0, size=(n, 3)).astype(np.float64)
    if n > 1:
        counts[0, :] = 0.0  # combine with all-zero count row
    ds = SpatialTissueDataset(
        coords_um=coords_um,
        gene_names=["VEGFA", "MKI67", "CD8A"],
        counts_matrix=counts,
        metadata=pd.DataFrame({"barcode": [f"S_{i}" for i in range(n)]}),
        platform="visium",
        sample_id="degenerate_coords",
    )
    bio = map_spatial_to_biophysical(ds)
    audit = bio.validate()
    assert audit["valid"] is True
    assert audit["nan_count"] == 0
    assert bio.R_core == pytest.approx(0.25)
    assert bio.scale_um_per_unit == pytest.approx(1.0)
    np.testing.assert_allclose(bio.coords_norm, np.zeros((n, 2), dtype=np.float64))
    assert np.all((bio.c_0_cell >= 0.0) & (bio.c_0_cell <= 1.0))
    assert np.all((bio.pH_0_cell >= 6.2) & (bio.pH_0_cell <= 7.4))
    assert np.all((bio.pH_0_grid >= 6.0) & (bio.pH_0_grid <= 7.5))
    assert float(np.max(np.abs(bio.z_0))) <= bio.m3_B_z + 1e-7


def test_m2_visium_hypoxic_core_gradient_and_frozen_m3_checkpoint() -> None:
    """Visium core maps to strictly lower c_0 & pH_0 than rim, with 578p M3TANCell latent bound."""
    vis_ds = load_spatial_dataset(_PKG_DIR / "sample_data" / "visium_melanoma_slice", platform="auto")
    bio = map_spatial_to_biophysical(vis_ds)
    audit = bio.validate()

    assert audit["valid"] is True and audit["nan_count"] == 0
    assert bio.m3_checkpoint_params == 578
    assert np.all((bio.coords_norm >= -1.0) & (bio.coords_norm <= 1.0))
    assert np.all((bio.c_0_cell >= 0.0) & (bio.c_0_cell <= 1.0))
    assert np.all((bio.pH_0_cell >= 6.2) & (bio.pH_0_cell <= 7.4))
    assert np.all((bio.c_0_grid >= 0.0) & (bio.c_0_grid <= 1.0))
    assert np.all((bio.pH_0_grid >= 6.0) & (bio.pH_0_grid <= 7.5))

    # Frozen M3 sensory contract: channel 1 is extracellular drug p == 0 at t=0; ||z_0||_inf <= B_z
    np.testing.assert_allclose(bio.u_0[:, 1], 0.0)
    assert float(np.max(np.abs(bio.z_0))) <= bio.m3_B_z + 1e-7
    assert np.all((bio.m3_rates_0["V_max"] >= 0.0) & (bio.m3_rates_0["V_max"] <= 0.0040 + 1e-9))
    assert np.all((bio.m3_rates_0["r_prol"] >= 0.0) & (bio.m3_rates_0["r_prol"] <= 0.60 + 1e-9))
    assert np.all((bio.m3_rates_0["r_death"] >= 0.0) & (bio.m3_rates_0["r_death"] <= 0.80 + 1e-9))
    assert np.all((bio.m3_rates_0["chi"] >= -0.15 - 1e-9) & (bio.m3_rates_0["chi"] <= 0.15 + 1e-9))

    # Acid <-> pH inverse round-trip consistency
    np.testing.assert_allclose(
        compute_pH_from_acid(compute_acid_from_pH(bio.pH_0_cell)),
        bio.pH_0_cell,
        atol=1e-9,
    )

    # Spatial biophysical correlation: hypoxic core (r < 170) vs proliferative rim (170 <= r < 315)
    r_um = np.linalg.norm(vis_ds.coords_um, axis=1)
    core = r_um < 170.0
    rim = (r_um >= 170.0) & (r_um < 315.0)
    assert float(bio.c_0_cell[core].mean()) < float(bio.c_0_cell[rim].mean()) - 0.15
    assert float(bio.pH_0_cell[core].mean()) < float(bio.pH_0_cell[rim].mean()) - 0.20
    assert float(bio.module_scores["hypoxia_score"][core].mean()) > float(
        bio.module_scores["hypoxia_score"][rim].mean()
    )
    assert float(bio.module_scores["prolif_score"][rim].mean()) > float(
        bio.module_scores["prolif_score"][core].mean()
    )

    # Missing checkpoint raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        map_spatial_to_biophysical(vis_ds, checkpoint_path=_PKG_DIR / "nonexistent_ckpt.pt")


def test_m2_merfish_caf_ring_barrier_and_cell_typing() -> None:
    """MERFISH CAF ring maps to strictly higher stroma_score & stroma_grid and distinct TME types."""
    mer_ds = load_spatial_dataset(_PKG_DIR / "sample_data" / "merfish_cold_tme", platform="auto")
    bio = map_spatial_to_biophysical(mer_ds)
    audit = bio.validate()

    assert audit["valid"] is True and audit["nan_count"] == 0
    assert bio.m3_checkpoint_params == 578
    assert float(np.max(np.abs(bio.z_0))) <= bio.m3_B_z + 1e-7

    r_um = np.linalg.norm(mer_ds.coords_um, axis=1)
    tumor_core = r_um < 178.0
    caf_ring = (r_um >= 180.0) & (r_um < 255.0)
    cd8_margin = (r_um >= 255.0) & (r_um < 380.0)

    stroma_cell = bio.module_scores["stroma_score"]
    stroma_grid_at_obs = _sample_grid_bilinear(bio.coords_norm, bio.stroma_grid, L=1.0)

    assert float(stroma_cell[caf_ring].mean()) > float(stroma_cell[tumor_core].mean()) + 0.20
    assert float(stroma_cell[caf_ring].mean()) > float(stroma_cell[cd8_margin].mean()) + 0.20
    assert float(stroma_grid_at_obs[caf_ring].mean()) > float(stroma_grid_at_obs[tumor_core].mean()) + 0.15
    assert float(stroma_grid_at_obs[caf_ring].mean()) > float(stroma_grid_at_obs[cd8_margin].mean()) + 0.15

    # Compartmental cell-type assignment checks
    assert np.mean(bio.cell_type_id[tumor_core] == TUMOR) > 0.85
    assert np.mean(bio.cell_type_id[caf_ring] == CAF) > 0.85
    assert np.mean(bio.cell_type_id[cd8_margin] == CD8_TCELL) > 0.85


# ---------------------------------------------------------------------------
# M3: Counterfactual Engine, Conservation Audit, Discrimination & Exports
# ---------------------------------------------------------------------------

_SEEDS = (0, 1, 2, 3, 4)


@pytest.fixture(scope="module")
def counterfactual_suite() -> dict:
    """Shared 5-seed counterfactual rollout fixture for Visium & MERFISH benchmarks."""
    engine = SpatialCounterfactualEngine()
    vis_ds = load_spatial_dataset(_PKG_DIR / "sample_data" / "visium_melanoma_slice", platform="auto")
    mer_ds = load_spatial_dataset(_PKG_DIR / "sample_data" / "merfish_cold_tme", platform="auto")
    vis_bio = map_spatial_to_biophysical(vis_ds)
    mer_bio = map_spatial_to_biophysical(mer_ds)

    vis_runs = [engine.run_counterfactuals(vis_bio, n_steps=40, dt=0.25, seed=s) for s in _SEEDS]
    mer_runs = [engine.run_counterfactuals(mer_bio, n_steps=40, dt=0.25, seed=s) for s in _SEEDS]
    return {
        "engine": engine,
        "vis_bio": vis_bio,
        "mer_bio": mer_bio,
        "vis_runs": vis_runs,
        "mer_runs": mer_runs,
    }


def _assert_conservation_and_shapes(res: CounterfactualResult, n_0: int, n_steps: int) -> None:
    assert res.max_R_cons == 0.0
    assert res.min_c >= 0.0
    assert res.max_c <= 1.0 + 1e-6
    assert res.min_pH >= 6.0
    assert res.max_pH <= 7.5
    assert res.nan_count == 0
    assert set(res.arms.keys()) == set(ARM_NAMES)

    # Bit-identical t=0 initial state across all 4 arms within the same seed
    ref_t0 = res.arms[ARM_NAMES[0]].trajectory[0]
    for k in (
        "tumor_biomass",
        "tumor_survival",
        "core_tcell_infiltration",
        "mean_tcell_radius",
        "mean_c",
        "min_c",
        "max_c",
        "mean_pH",
        "min_pH",
        "max_pH",
        "mean_q",
        "mean_p",
        "mean_p_int_tumor",
        "n_active",
    ):
        for arm_name in ARM_NAMES[1:]:
            assert res.arms[arm_name].trajectory[0][k] == ref_t0[k]
    assert ref_t0["mean_p"] == 0.0
    assert ref_t0["mean_p_int_tumor"] == 0.0

    for arm_name, arm in res.arms.items():
        assert arm.max_R_cons == 0.0, f"{arm_name} R_cons != 0"
        assert arm.min_c >= 0.0 and arm.max_c <= 1.0 + 1e-6
        assert arm.min_pH >= 6.0 and arm.max_pH <= 7.5
        assert arm.nan_count == 0
        assert len(arm.trajectory) == n_steps + 1
        assert arm.spot_final_viability.shape == (n_0,)
        assert np.all(np.isfinite(arm.spot_final_viability))
        assert np.all(arm.spot_final_viability >= 0.0)
        for step_m in arm.trajectory:
            assert step_m["R_cons"] == 0.0
            assert step_m["min_c"] >= 0.0 and step_m["max_c"] <= 1.0 + 1e-6
            assert step_m["min_pH"] >= 6.0
            assert all(np.isfinite(v) for v in step_m.values())


def test_m3_lazy_exports_and_calibrator(counterfactual_suite: dict) -> None:
    """Lazy PEP 562 M3 exports, model parameter counts, and closed-form calibration."""
    assert sob.ARM_NAMES == ARM_NAMES
    assert sob.CalibratedSliceParams is CalibratedSliceParams
    assert sob.CounterfactualArmResult is CounterfactualArmResult
    assert sob.CounterfactualResult is CounterfactualResult
    assert sob.SpatialCounterfactualEngine is SpatialCounterfactualEngine
    assert sob.calibrate_biophysical_params is calibrate_biophysical_params
    assert sob.export_vtk_polydata is export_vtk_polydata
    assert sob.export_html_report is export_html_report

    engine = counterfactual_suite["engine"]
    assert engine.m3_params == 578
    assert engine.film_params == 802

    vis_cal = calibrate_biophysical_params(counterfactual_suite["vis_bio"])
    mer_cal = calibrate_biophysical_params(counterfactual_suite["mer_bio"])
    for cal in (vis_cal, mer_cal):
        d = cal.to_dict()
        assert all(np.isfinite(v) for v in d.values())
        assert 0.0 <= cal.acidosis_severity <= 1.0
        assert 0.35 <= cal.acid_flux_scale <= 2.50
        assert 0.15 <= cal.caf_barrier_base <= 45.0
        assert 0.0 <= cal.caf_rep_base <= 5.0
        assert 0.50 <= cal.chemokine_base <= 1.60

    assert vis_cal.acidosis_severity > mer_cal.acidosis_severity
    assert vis_cal.acid_flux_scale > mer_cal.acid_flux_scale
    assert mer_cal.stroma_ring_score > vis_cal.stroma_ring_score
    assert mer_cal.cd8_frac > vis_cal.cd8_frac * 3.0


def test_m3_degenerate_n1_rollout_and_safe_statistics(counterfactual_suite: dict) -> None:
    """N=1 slice rollout, constant-input safe_correlation, and zero-variance stats guards."""
    engine: SpatialCounterfactualEngine = counterfactual_suite["engine"]
    ds_n1 = SpatialTissueDataset(
        coords_um=np.array([[10.0, -5.0]]),
        gene_names=["VEGFA", "MKI67", "CD8A"],
        counts_matrix=np.array([[25.0, 10.0, 2.0]]),
        metadata=pd.DataFrame({"barcode": ["ONLY_SPOT"]}),
        platform="visium",
        sample_id="n1_rollout",
    )
    bio_n1 = map_spatial_to_biophysical(ds_n1)
    res_n1 = engine.run_counterfactuals(bio_n1, n_steps=5, dt=0.25, seed=0)
    _assert_conservation_and_shapes(res_n1, n_0=1, n_steps=5)

    for arm_corrs in res_n1.spatial_correlations.values():
        for sig_stats in arm_corrs.values():
            assert sig_stats["pearson"] == {"r": 0.0, "p": 1.0}
            assert sig_stats["spearman"] == {"r": 0.0, "p": 1.0}

    for a, b in [
        ([1.0, 2.0], [3.0, 4.0]),
        ([5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0]),
        ([1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
    ]:
        corr = safe_correlation(a, b)
        assert corr == {"pearson": {"r": 0.0, "p": 1.0}, "spearman": {"r": 0.0, "p": 1.0}}

    eq_cmp = compare_arms_across_seeds([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert eq_cmp["welch_p"] == 1.0
    assert all(np.isfinite(v) for v in eq_cmp.values())


def test_m3_visium_alkalization_discrimination_and_invariants(counterfactual_suite: dict) -> None:
    """Visium hypoxic-acidotic slice: alkalization_plus_chemo ranks #1 and beats chemo (>=20%, p<0.01)."""
    vis_bio: BiophysicalState = counterfactual_suite["vis_bio"]
    vis_runs: list[CounterfactualResult] = counterfactual_suite["vis_runs"]

    chemo_survs: list[float] = []
    alk_survs: list[float] = []
    for res in vis_runs:
        _assert_conservation_and_shapes(res, n_0=vis_bio.n_obs, n_steps=40)
        assert res.recommended_intervention == "alkalization_plus_chemo"
        assert res.ranked_interventions[0] == "alkalization_plus_chemo"
        chemo_survs.append(res.arms["chemo_monotherapy"].tumor_survival)
        alk_survs.append(res.arms["alkalization_plus_chemo"].tumor_survival)

    mean_chemo = float(np.mean(chemo_survs))
    mean_alk = float(np.mean(alk_survs))
    extra_reduction_pct = 100.0 * (mean_chemo - mean_alk) / max(mean_chemo, 1e-12)
    assert extra_reduction_pct >= 20.0

    stats_cmp = compare_arms_across_seeds(chemo_survs, alk_survs)
    assert stats_cmp["welch_p"] < 0.01


def test_m3_merfish_stromal_priming_discrimination_and_invariants(counterfactual_suite: dict) -> None:
    """MERFISH cold TME: stromal_priming_plus_chemo unlocks CD8+ infiltration and beats chemo (>=25%, p<0.01)."""
    mer_bio: BiophysicalState = counterfactual_suite["mer_bio"]
    mer_runs: list[CounterfactualResult] = counterfactual_suite["mer_runs"]

    chemo_survs: list[float] = []
    prime_survs: list[float] = []
    for res in mer_runs:
        _assert_conservation_and_shapes(res, n_0=mer_bio.n_obs, n_steps=40)
        assert res.recommended_intervention == "stromal_priming_plus_chemo"
        assert res.ranked_interventions[0] == "stromal_priming_plus_chemo"
        assert (
            res.arms["stromal_priming_plus_chemo"].core_tcell_infiltration
            > res.arms["chemo_monotherapy"].core_tcell_infiltration + 0.25
        )
        chemo_survs.append(res.arms["chemo_monotherapy"].tumor_survival)
        prime_survs.append(res.arms["stromal_priming_plus_chemo"].tumor_survival)

    mean_chemo = float(np.mean(chemo_survs))
    mean_prime = float(np.mean(prime_survs))
    extra_reduction_pct = 100.0 * (mean_chemo - mean_prime) / max(mean_chemo, 1e-12)
    assert extra_reduction_pct >= 25.0

    stats_cmp = compare_arms_across_seeds(chemo_survs, prime_survs)
    assert stats_cmp["welch_p"] < 0.01


def test_m3_vtk_and_zero_cdn_html_exporters_and_json_strict(
    tmp_path: Path, counterfactual_suite: dict
) -> None:
    """VTK ASCII 3.0 POLYDATA, zero-CDN HTML report, and strict JSON payload pass all hygiene checks."""
    vis_bio: BiophysicalState = counterfactual_suite["vis_bio"]
    vis_res: CounterfactualResult = counterfactual_suite["vis_runs"][0]
    n_0 = vis_bio.n_obs

    # Strict JSON check
    payload_str = json.dumps(vis_res.to_dict(), allow_nan=False)
    _assert_no_leaked_paths(payload_str, "CounterfactualResult.to_dict")

    # VTK Legacy ASCII 3.0 check
    vtk_path = export_vtk_polydata(tmp_path / "patient_slice.vtk", vis_bio, vis_res)
    assert vtk_path.is_file()
    vtk_text = vtk_path.read_text(encoding="utf-8")
    _assert_no_leaked_paths(vtk_text, "VTK export")
    lines = [ln.strip() for ln in vtk_text.splitlines() if ln.strip()]
    assert lines[0] == "# vtk DataFile Version 3.0"
    assert "ASCII" in lines[:4]
    assert "DATASET POLYDATA" in lines[:5]
    assert f"POINTS {n_0} float" in lines
    assert f"VERTICES {n_0} {2 * n_0}" in lines
    assert f"POINT_DATA {n_0}" in lines

    expected_scalars = [
        "hypoxia_score",
        "prolif_score",
        "necrosis_score",
        "immune_score",
        "stroma_score",
        "c_0",
        "pH_0",
        "cell_type_id",
        "viability_untreated",
        "viability_chemo",
        "viability_alkalization",
        "viability_stromal_priming",
    ]
    for s_name in expected_scalars:
        header = f"SCALARS {s_name} float 1"
        assert header in lines
        idx = lines.index(header)
        assert lines[idx + 1] == "LOOKUP_TABLE default"
        vals = [float(x) for x in lines[idx + 2 : idx + 2 + n_0]]
        assert len(vals) == n_0 and all(np.isfinite(vals))

    # Zero-CDN HTML report check
    html_path = export_html_report(tmp_path / "counterfactual_report.html", vis_bio, vis_res)
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert len(html_text) > 1000
    assert "<!DOCTYPE html>" in html_text
    assert "PHYSICS-LOCK PASS (R_cons=0.0)" in html_text
    assert html_text.count("<svg") >= 3
    assert not re.search(r"https?://", html_text, re.IGNORECASE)
    assert not re.search(r"<script[^>]+type\s*=\s*['\"]?module", html_text, re.IGNORECASE)
    assert not re.search(r"<script[^>]+src\s*=", html_text, re.IGNORECASE)
    _assert_no_leaked_paths(html_text, "HTML report")


# ---------------------------------------------------------------------------
# M4: CLI Entrypoint, Demo Showcase Artifacts & Package-Wide Hygiene Gates
# ---------------------------------------------------------------------------


def _strict_json_loads(text: str) -> dict:
    """Parse JSON while strictly rejecting NaN / Infinity / -Infinity constants."""
    def _reject_const(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant {token!r} is forbidden")

    return json.loads(text, parse_constant=_reject_const)


def _assert_valid_vtk_ascii(vtk_text: str, n_points: int) -> None:
    lines = [ln.strip() for ln in vtk_text.splitlines() if ln.strip()]
    assert lines[0] == "# vtk DataFile Version 3.0"
    assert "ASCII" in lines[:4]
    assert "DATASET POLYDATA" in lines[:5]
    assert f"POINTS {n_points} float" in lines
    assert f"VERTICES {n_points} {2 * n_points}" in lines
    assert f"POINT_DATA {n_points}" in lines


def _assert_valid_zero_cdn_html(html_text: str, context: str) -> None:
    assert len(html_text) > 1000, f"{context} HTML too short"
    assert "<!DOCTYPE html>" in html_text
    assert "<svg" in html_text
    assert not re.search(r"https?://", html_text, re.IGNORECASE), f"External URL in {context}"
    assert not re.search(r"<script[^>]+type\s*=\s*['\"]?module", html_text, re.IGNORECASE)
    assert not re.search(r"<script[^>]+src\s*=", html_text, re.IGNORECASE)
    _assert_no_leaked_paths(html_text, context)


def _assert_valid_png(png_path: Path, min_bytes: int = 10_240) -> None:
    assert png_path.is_file()
    raw = png_path.read_bytes()
    assert len(raw) > min_bytes
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(png_path) as img:
        img.verify()


@pytest.mark.parametrize(
    ("sample_rel", "platform", "n_obs", "expected_rec"),
    [
        ("visium_melanoma_slice", "visium", 420, "alkalization_plus_chemo"),
        ("merfish_cold_tme", "merfish", 460, "stromal_priming_plus_chemo"),
    ],
)
def test_m4_cli_analyze_end_to_end(
    tmp_path: Path,
    sample_rel: str,
    platform: str,
    n_obs: int,
    expected_rec: str,
) -> None:
    """`python -m spatial_omics_bridge analyze` exits 0 and emits sanitized, valid artifacts."""
    in_dir = _PKG_DIR / "sample_data" / sample_rel
    out_dir = tmp_path / f"cli_out_{platform}"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spatial_omics_bridge",
            "analyze",
            "--input",
            str(in_dir),
            "--platform",
            platform,
            "--out",
            str(out_dir),
            "--steps",
            "40",
            "--dt",
            "0.25",
            "--seed",
            "0",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[spatial_omics_bridge]" in proc.stdout
    assert "nan_count=0" in proc.stdout

    summary_file = out_dir / "counterfactual_summary.json"
    vtk_file = out_dir / "spatial_bridge_state.vtk"
    html_file = out_dir / "counterfactual_report.html"
    png_file = out_dir / "fig_spatial_analysis.png"
    for f in (summary_file, vtk_file, html_file, png_file):
        assert f.is_file(), f"Missing CLI artifact {f.name}"

    summary_text = summary_file.read_text(encoding="utf-8")
    summary = _strict_json_loads(summary_text)
    assert summary["platform"] == platform
    assert summary["biophysical_mapping"]["n_obs"] == n_obs
    assert summary["recommended_intervention"] == expected_rec
    assert summary["conservation_audit"]["max_R_cons"] == 0.0
    assert summary["conservation_audit"]["nan_count"] == 0

    vtk_text = vtk_file.read_text(encoding="utf-8")
    _assert_valid_vtk_ascii(vtk_text, n_points=n_obs)

    html_text = html_file.read_text(encoding="utf-8")
    _assert_valid_zero_cdn_html(html_text, f"CLI HTML ({platform})")

    _assert_valid_png(png_file, min_bytes=10_240)

    # Zero tmp_path / input_dir / Windows user path / local username leaked in any CLI output
    for fname, txt in (
        ("counterfactual_summary.json", summary_text),
        ("spatial_bridge_state.vtk", vtk_text),
        ("counterfactual_report.html", html_text),
    ):
        _assert_no_leaked_paths(txt, f"CLI {platform} {fname}")
        assert str(out_dir) not in txt
        assert str(tmp_path) not in txt
        assert out_dir.name not in txt


def test_m4_demo_artifacts_and_strict_schema() -> None:
    """Committed demo artifacts match SPEC §3.6 & §5 acceptance criteria."""
    json_path = _PKG_DIR / "results_spatial_bridge.json"
    png_path = _PKG_DIR / "fig_spatial_omics_bridge.png"
    html_path = _PKG_DIR / "counterfactual_report.html"
    vis_vtk = _PKG_DIR / "visium_melanoma_slice.vtk"
    mer_vtk = _PKG_DIR / "merfish_cold_tme.vtk"
    report_md = _PKG_DIR / "SPATIAL_OMICS_BRIDGE_REPORT.md"
    readme_md = _PKG_DIR / "README.md"

    for req_file in (json_path, png_path, html_path, vis_vtk, mer_vtk, report_md, readme_md):
        assert req_file.is_file(), f"Missing demo artifact: {req_file.name}"

    payload = _strict_json_loads(json_path.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert payload["models"] == {
        "m3_checkpoint": "results/checkpoints/step1_M3_best.pt",
        "m3_params": 578,
        "film_params": 802,
    }
    audit = payload["conservation_audit"]
    assert audit["max_R_cons"] == 0.0
    assert audit["min_c"] >= 0.0 and audit["max_c"] <= 1.0 + 1e-6
    assert audit["min_pH"] >= 6.0 and audit["max_pH"] <= 7.5
    assert audit["nan_count"] == 0

    vis = payload["visium_melanoma_slice"]
    assert vis["recommended_intervention"] == "alkalization_plus_chemo"
    assert vis["ranked_interventions"][0] == "alkalization_plus_chemo"
    assert vis["alkalization_vs_chemo_reduction_pct"] >= 20.0
    assert vis["statistical_separation"]["n_seeds"] == 5
    assert vis["statistical_separation"]["welch_p"] < 0.01

    mer = payload["merfish_cold_tme"]
    assert mer["recommended_intervention"] == "stromal_priming_plus_chemo"
    assert mer["ranked_interventions"][0] == "stromal_priming_plus_chemo"
    assert mer["stromal_vs_chemo_reduction_pct"] >= 25.0
    assert mer["infiltration_gain"] > 0.50
    assert mer["statistical_separation"]["n_seeds"] == 5
    assert mer["statistical_separation"]["welch_p"] < 0.01

    _assert_valid_png(png_path, min_bytes=10_240)
    _assert_valid_zero_cdn_html(html_path.read_text(encoding="utf-8"), "demo counterfactual_report.html")
    _assert_valid_vtk_ascii(vis_vtk.read_text(encoding="utf-8"), n_points=420)
    _assert_valid_vtk_ascii(mer_vtk.read_text(encoding="utf-8"), n_points=460)
    assert len(report_md.read_text(encoding="utf-8")) > 500
    assert len(readme_md.read_text(encoding="utf-8")) > 300


def test_m4_plot_single_slice_shallow_high_ph_contour_regression(
    tmp_path: Path, counterfactual_suite: dict
) -> None:
    """Regression: shallow high-pH gradient [7.33, 7.39] must not crash contour levels."""
    from spatial_omics_bridge import cli as sob_cli

    vis_ds = load_spatial_dataset(_PKG_DIR / "sample_data" / "visium_melanoma_slice", platform="auto")
    vis_bio: BiophysicalState = counterfactual_suite["vis_bio"]
    vis_res: CounterfactualResult = counterfactual_suite["vis_runs"][0]

    raw_ph = vis_bio.pH_0_grid
    lo, hi = float(np.min(raw_ph)), float(np.max(raw_ph))
    scaled_ph_grid = 7.33 + (raw_ph - lo) / max(hi - lo, 1e-12) * (7.39 - 7.33)
    shallow_bio = replace(
        vis_bio,
        pH_0_grid=np.ascontiguousarray(scaled_ph_grid, dtype=np.float64),
        pH_0_cell=np.full_like(vis_bio.pH_0_cell, 7.36),
    )

    out_png = tmp_path / "shallow_high_ph.png"
    written = sob_cli._plot_single_slice_2x2(out_png, vis_ds, shallow_bio, vis_res)
    assert written == out_png
    _assert_valid_png(out_png, min_bytes=10_240)


def test_m4_package_wide_zero_windows_paths_and_usernames() -> None:
    """Every file in spatial_omics_bridge/ has zero Windows user paths and zero local usernames."""
    for fpath in sorted(_PKG_DIR.rglob("*")):
        if not fpath.is_file():
            continue
        if "__pycache__" in fpath.parts or fpath.suffix.lower() in (".pyc", ".pyo"):
            continue
        rel = str(fpath.relative_to(_PKG_DIR))
        suf = fpath.suffix.lower()
        if suf == ".npz":
            with np.load(fpath, allow_pickle=False) as arrs:
                for key in arrs.files:
                    arr = arrs[key]
                    if arr.dtype.kind in ("U", "S"):
                        _assert_no_leaked_paths(" ".join(str(x) for x in arr.tolist()), f"{rel}:{key}")
        elif suf == ".png":
            with Image.open(fpath) as img:
                for mk, mv in img.info.items():
                    if isinstance(mv, str):
                        _assert_no_leaked_paths(mv, f"{rel}:png_meta[{mk}]")
        else:
            text = fpath.read_text(encoding="utf-8", errors="replace")
            _assert_no_leaked_paths(text, rel)
