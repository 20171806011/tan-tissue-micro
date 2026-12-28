"""Black-box acceptance and regression test suite for studio_sdk."""

from __future__ import annotations

import csv
import getpass
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

STUDIO_SDK_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_SDK_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio_sdk import (
    ScenarioConfig,
    ScheduledEvent,
    export_cells_vtk,
    export_field_vtk,
    export_html_report,
    export_run_vtk,
    list_presets,
    load_preset,
    load_scenario,
    parse_yaml_subset,
    run_scenario,
    run_sweep,
    save_scenario,
)
from studio_sdk.presets import PRESET_NAMES

EXPECTED_V1_PRESETS = (
    "spheroid_2d_healing",
    "spheroid_3d_compact",
    "immune_tme_cold_to_hot",
    "pulsed_chemo_trust_gated",
    "monolayer_scratch_pc3",
)
EXPECTED_V2_PRESETS = (
    "immune_tme_intervention",
    "warburg_acidosis_alkalization",
    "cardiac_herg_proarrhythmia",
    "million_cell_soa_fast",
)
EXPECTED_ALL_PRESETS = EXPECTED_V1_PRESETS + EXPECTED_V2_PRESETS

# Boundary-aware regexes constructed without literal local-path tokens
WIN_DRIVE_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)")
UNIX_HOME_RE = re.compile("/(?:" + "Users|home" + ")/")
EXTERNAL_URL_RE = re.compile("ht" + "tp://|" + "ht" + "tps://", re.IGNORECASE)
REPORT_DATA_RE = re.compile(
    r'<script\s+id=["\']report-data["\']\s+type=["\']application/json["\']\s*>(.*?)</script>',
    re.DOTALL,
)
SWEEP_DATA_RE = re.compile(
    r'<script\s+id=["\']sweep-data["\']\s+type=["\']application/json["\']\s*>(.*?)</script>',
    re.DOTALL,
)


def _assert_json_strictly_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}"
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_json_strictly_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for key, val in obj.items():
            _assert_json_strictly_finite(val, f"{path}.{key}")
        return
    raise AssertionError(f"Unexpected JSON type at {path}: {type(obj).__name__}")


def _local_usernames() -> List[str]:
    generic_ci_names = {
        "runner", "root", "ubuntu", "user", "admin", "administrator",
        "runneradmin", "github", "actions", "ci", "docker", "vscode",
    }
    names = set()
    for env_key in ("USERNAME", "USER"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 2 and val.lower() not in generic_ci_names:
            names.add(val)
    try:
        gp_user = getpass.getuser().strip()
        if len(gp_user) >= 2 and gp_user.lower() not in generic_ci_names:
            names.add(gp_user)
    except Exception:
        pass
    home_name = Path.home().name.strip()
    if len(home_name) >= 2 and home_name.lower() not in generic_ci_names:
        names.add(home_name)
    return sorted(names, key=len, reverse=True)


def _assert_no_leaked_paths_or_urls(text: str, label: str, *, check_urls: bool = False) -> None:
    if check_urls:
        m_url = EXTERNAL_URL_RE.search(text)
        assert m_url is None, f"Unexpected external URL in {label}: {m_url.group(0)!r}"
    m_win = WIN_DRIVE_RE.search(text)
    assert m_win is None, f"Leaked Windows drive path in {label}: {m_win.group(0)!r}"
    m_unix = UNIX_HOME_RE.search(text)
    assert m_unix is None, f"Leaked Unix home path in {label}: {m_unix.group(0)!r}"
    for uname in _local_usernames():
        assert uname not in text, f"Leaked local OS username in {label}"


def _parse_vtk_polydata(vtk_path: Path) -> Dict[str, Any]:
    lines = vtk_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 6, f"VTK POLYDATA file too short: {vtk_path.name}"
    assert lines[0].strip() == "# vtk DataFile Version 3.0"
    assert lines[2].strip() == "ASCII"
    assert lines[3].strip() == "DATASET POLYDATA"

    idx = 4
    pts_parts = lines[idx].strip().split()
    assert pts_parts[0] == "POINTS" and pts_parts[2] == "float"
    n_pts = int(pts_parts[1])
    idx += 1

    coords = np.empty((n_pts, 3), dtype=np.float64)
    for row_i in range(n_pts):
        vals = [float(v) for v in lines[idx + row_i].strip().split()]
        assert len(vals) == 3
        assert all(math.isfinite(v) for v in vals)
        coords[row_i] = vals
    idx += n_pts

    vert_parts = lines[idx].strip().split()
    assert vert_parts[0] == "VERTICES"
    assert int(vert_parts[1]) == n_pts
    assert int(vert_parts[2]) == 2 * n_pts
    idx += 1

    vertices: List[Tuple[int, int]] = []
    for row_i in range(n_pts):
        v_parts = [int(v) for v in lines[idx + row_i].strip().split()]
        assert v_parts == [1, row_i]
        vertices.append((v_parts[0], v_parts[1]))
    idx += n_pts

    pd_parts = lines[idx].strip().split()
    assert pd_parts == ["POINT_DATA", str(n_pts)]
    idx += 1

    scalars: Dict[str, np.ndarray] = {}
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        sc_parts = line.split()
        assert sc_parts[0] == "SCALARS" and sc_parts[2] == "float" and sc_parts[3] == "1"
        name = sc_parts[1]
        idx += 1
        assert lines[idx].strip() == "LOOKUP_TABLE default"
        idx += 1
        vals_arr = np.empty((n_pts,), dtype=np.float64)
        for row_i in range(n_pts):
            val = float(lines[idx + row_i].strip())
            assert math.isfinite(val), f"Non-finite VTK scalar {name}[{row_i}]"
            vals_arr[row_i] = val
        idx += n_pts
        scalars[name] = vals_arr

    return {
        "n_pts": n_pts,
        "coords": coords,
        "vertices": vertices,
        "scalars": scalars,
    }


def _parse_vtk_structured_points(vtk_path: Path) -> Dict[str, Any]:
    lines = [ln.strip() for ln in vtk_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 10, f"VTK STRUCTURED_POINTS file too short: {vtk_path.name}"
    assert lines[0] == "# vtk DataFile Version 3.0"
    assert lines[2] == "ASCII"
    assert lines[3] == "DATASET STRUCTURED_POINTS"

    dim_parts = lines[4].split()
    assert dim_parts[0] == "DIMENSIONS" and len(dim_parts) == 4
    gx, gy, gz = int(dim_parts[1]), int(dim_parts[2]), int(dim_parts[3])

    orig_parts = lines[5].split()
    assert orig_parts[0] == "ORIGIN" and len(orig_parts) == 4
    origin = tuple(float(v) for v in orig_parts[1:4])
    assert all(math.isfinite(v) for v in origin)

    spac_parts = lines[6].split()
    assert spac_parts[0] == "SPACING" and len(spac_parts) == 4
    spacing = tuple(float(v) for v in spac_parts[1:4])
    assert all(math.isfinite(v) and v > 0.0 for v in spacing)

    n_total = gx * gy * gz
    pd_parts = lines[7].split()
    assert pd_parts == ["POINT_DATA", str(n_total)]

    sc_parts = lines[8].split()
    assert sc_parts[0] == "SCALARS" and sc_parts[2] == "float" and sc_parts[3] == "1"
    field_name = sc_parts[1]
    assert lines[9] == "LOOKUP_TABLE default"

    raw_vals = lines[10:]
    assert len(raw_vals) == n_total, f"Expected {n_total} scalar values, got {len(raw_vals)}"
    flat = np.array([float(v) for v in raw_vals], dtype=np.float64)
    assert np.all(np.isfinite(flat))

    shape = (gx, gy) if gz == 1 else (gx, gy, gz)
    grid = np.reshape(flat, shape, order="F")
    return {
        "dimensions": (gx, gy, gz),
        "origin": origin,
        "spacing": spacing,
        "field_name": field_name,
        "grid": grid,
    }


def _validate_html_report_file(html_path: Path) -> None:
    assert html_path.is_file(), f"Missing HTML report: {html_path.name}"
    assert html_path.stat().st_size > 10_000, f"HTML report unexpectedly small: {html_path.name}"
    text = html_path.read_text(encoding="utf-8")

    assert text.lstrip().startswith("<!DOCTYPE html>")
    assert "<svg" in text
    assert '<canvas id="tissue-canvas"' in text

    match = REPORT_DATA_RE.search(text)
    assert match is not None, f"Missing #report-data JSON script block in {html_path.name}"
    payload = json.loads(match.group(1))
    assert isinstance(payload, dict)
    _assert_json_strictly_finite(payload, path="report_data")

    _assert_no_leaked_paths_or_urls(text, html_path.name, check_urls=True)


def _validate_sweep_html_report_file(html_path: Path) -> Dict[str, Any]:
    assert html_path.is_file(), f"Missing sweep HTML report: {html_path.name}"
    assert html_path.stat().st_size > 5_000, f"Sweep HTML report unexpectedly small: {html_path.name}"
    text = html_path.read_text(encoding="utf-8")

    assert text.lstrip().startswith("<!DOCTYPE html>")
    assert "<svg" in text
    assert 'id="svg-dose-response"' in text
    assert 'id="svg-pareto-tradeoff"' in text
    assert "[external-url-removed]" not in text
    assert "xmlns=" not in text

    match = SWEEP_DATA_RE.search(text)
    assert match is not None, f"Missing #sweep-data JSON script block in {html_path.name}"
    payload = json.loads(match.group(1))
    assert isinstance(payload, dict)
    _assert_json_strictly_finite(payload, path="sweep_data")

    _assert_no_leaked_paths_or_urls(text, html_path.name, check_urls=True)
    return payload


def _assert_canonical_run_outputs(
    out_dir: Path,
    *,
    expected_n_steps: int,
    expected_n_cell_rows: int,
    label: str,
) -> Dict[str, Any]:
    summary_path = out_dir / "summary.json"
    ts_path = out_dir / "timeseries.csv"
    cells_path = out_dir / "final_cells.csv"
    npz_path = out_dir / "snapshots.npz"
    for p in (summary_path, ts_path, cells_path, npz_path):
        assert p.is_file(), f"Missing canonical output {p.name} for {label}"

    summary_text = summary_path.read_text(encoding="utf-8")
    _assert_no_leaked_paths_or_urls(summary_text, f"{label}/summary.json", check_urls=True)
    summary_data = json.loads(summary_text)
    _assert_json_strictly_finite(summary_data, path=f"{label}.summary")

    with ts_path.open("r", encoding="utf-8", newline="") as fh:
        ts_rows = list(csv.DictReader(fh))
    assert len(ts_rows) == expected_n_steps
    for row_idx, row in enumerate(ts_rows):
        assert float(row["R_cons"]) == 0.0, f"Non-zero R_cons in {label} step {row_idx}"
        for col, sval in row.items():
            if col == "trusted":
                assert sval.lower() in ("true", "false", "1", "0")
            else:
                val = float(sval)
                assert math.isfinite(val), f"Non-finite {col} in {label} timeseries row {row_idx}: {sval!r}"

    with cells_path.open("r", encoding="utf-8", newline="") as fh:
        cell_rows = list(csv.DictReader(fh))
    assert len(cell_rows) == expected_n_cell_rows
    for row_idx, row in enumerate(cell_rows):
        for col, sval in row.items():
            if col == "phenotype":
                assert sval in ("proliferating", "quiescent", "necrotic")
            else:
                val = float(sval)
                assert math.isfinite(val), f"Non-finite {col} in {label} final_cells row {row_idx}: {sval!r}"

    with np.load(npz_path, allow_pickle=False) as npz:
        assert len(npz.files) > 0
        for key in npz.files:
            arr = np.asarray(npz[key])
            if np.issubdtype(arr.dtype, np.number):
                assert np.all(np.isfinite(arr)), f"Non-finite values in {label} snapshots.npz[{key!r}]"

    return summary_data


# ---------------------------------------------------------------------------
# 1. Preset Loading & Validation
# ---------------------------------------------------------------------------


def test_all_presets_load_and_validate(tmp_path: Path) -> None:
    assert tuple(PRESET_NAMES[:5]) == EXPECTED_V1_PRESETS
    assert len(PRESET_NAMES) == 9
    assert tuple(PRESET_NAMES) == EXPECTED_ALL_PRESETS

    entries = list_presets()
    assert len(entries) == 9
    entry_names = [e["name"] for e in entries]
    assert tuple(entry_names) == EXPECTED_ALL_PRESETS

    for entry in entries:
        rel_file = entry["file"]
        assert rel_file == f"studio_sdk/presets/{entry['name']}.json"
        preset_file = REPO_ROOT / rel_file
        assert preset_file.is_file(), f"Preset file missing: {rel_file}"

        cfg = load_preset(entry["name"])
        cfg.validate()
        assert cfg.name == entry["name"]
        assert cfg.backend == entry["backend"]

        json_path = tmp_path / f"{cfg.name}.json"
        yaml_path = tmp_path / f"{cfg.name}.yaml"
        save_scenario(cfg, json_path)
        save_scenario(cfg, yaml_path)

        cfg_from_json = load_scenario(json_path)
        assert cfg_from_json.to_dict() == cfg.to_dict()

        yaml_text = yaml_path.read_text(encoding="utf-8")
        parsed_yaml_dict = parse_yaml_subset(yaml_text)
        assert isinstance(parsed_yaml_dict, dict)
        cfg_from_yaml_subset = ScenarioConfig.from_dict(parsed_yaml_dict)
        assert cfg_from_yaml_subset.to_dict() == cfg.to_dict()

        cfg_from_yaml_loader = load_scenario(yaml_path)
        assert cfg_from_yaml_loader.to_dict() == cfg.to_dict()


# ---------------------------------------------------------------------------
# 2. All 5 Presets End-to-End Fast-Mode Rollout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", EXPECTED_V1_PRESETS)
def test_all_presets_run_end_to_end_fast_mode(preset_name: str, tmp_path: Path) -> None:
    cfg = load_preset(preset_name)
    out_dir = tmp_path / preset_name
    result = run_scenario(cfg, out_dir, fast_mode=True)

    assert result.physics_lock_passed is True
    assert result.max_R_cons == 0.0
    assert result.summary["guardrails"]["all_passed"] is True
    assert result.summary["guardrails"]["R_cons_zero"] is True
    assert result.summary["guardrails"]["zero_nan_inf"] is True

    summary_path = out_dir / "summary.json"
    ts_path = out_dir / "timeseries.csv"
    cells_path = out_dir / "final_cells.csv"
    npz_path = out_dir / "snapshots.npz"
    for p in (summary_path, ts_path, cells_path, npz_path):
        assert p.is_file(), f"Missing canonical output {p.name}"

    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_json_strictly_finite(summary_data, path=f"{preset_name}.summary")

    with ts_path.open("r", encoding="utf-8", newline="") as fh:
        ts_rows = list(csv.DictReader(fh))
    assert len(ts_rows) == result.n_steps
    for row_idx, row in enumerate(ts_rows):
        assert float(row["R_cons"]) == 0.0, f"Non-zero R_cons at step {row_idx}"
        for col, sval in row.items():
            if col == "trusted":
                assert sval.lower() in ("true", "false", "1", "0")
            else:
                val = float(sval)
                assert math.isfinite(val), f"Non-finite {col} in timeseries row {row_idx}: {sval!r}"

    expected_n_active = int(result.summary["final_metrics"]["n_active"])
    with cells_path.open("r", encoding="utf-8", newline="") as fh:
        cell_rows = list(csv.DictReader(fh))
    assert len(cell_rows) == expected_n_active
    for row_idx, row in enumerate(cell_rows):
        for col, sval in row.items():
            if col == "phenotype":
                assert sval in ("proliferating", "quiescent", "necrotic")
            else:
                val = float(sval)
                assert math.isfinite(val), f"Non-finite {col} in final_cells row {row_idx}: {sval!r}"

    with np.load(npz_path, allow_pickle=False) as npz:
        assert len(npz.files) > 0
        for key in npz.files:
            arr = np.asarray(npz[key])
            if np.issubdtype(arr.dtype, np.number):
                assert np.all(np.isfinite(arr)), f"Non-finite values in snapshots.npz[{key!r}]"

    fm = result.summary["final_metrics"]
    if preset_name == "immune_tme_cold_to_hot":
        assert fm["core_tcell_infiltration"] is not None
        assert fm["tumor_survival"] is not None
        assert set(result.final_cell_type.tolist()).issubset({0, 1, 2, 3})
    elif preset_name == "spheroid_2d_healing":
        gap_fill = fm["angular_gap_fill"]
        assert gap_fill is not None
        assert 0.0 <= float(gap_fill) <= 1.0
    elif preset_name == "monolayer_scratch_pc3":
        assert fm["scratch_gap_um"] is not None
        assert float(fm["c_min"]) >= 0.70


# ---------------------------------------------------------------------------
# 3. Guardrail & Validation Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"M_mech": 0},
        {"M_mech": 4},
        {"M_mech": True},
        {"c_ext": -0.1},
        {"p_ext": -0.5},
        {"c_ext": float("nan")},
        {"c_ext": float("inf")},
        {"backend": "unknown_backend"},
        {"backend": "3d_m3", "init_mode": "disk"},
        {"backend": "immune_tme_4type", "init_mode": "disk"},
        {"backend": "2d_m3", "init_mode": "spheroid_3d"},
        {"latent_integrator": "rk4"},
        {"lambda_max": 0.05},
        {"r_eq": 0.035, "r_cut": 0.03},
        {"G": 4},
        {"L": 0.0},
        {"n_cells": 9000, "max_cells": 8192},
        {"L": 1.2, "init_radius": 1.2},
    ],
)
def test_invalid_guardrail_configs_raise_value_error(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ScenarioConfig(**kwargs)


def test_invalid_events_and_runner_policies(tmp_path: Path) -> None:
    invalid_event_cases: List[Dict[str, Any]] = [
        {"n_steps": 10, "events": [ScheduledEvent(step=-1, event_type="alkalization_note")]},
        {"n_steps": 10, "events": [ScheduledEvent(step=10, event_type="alkalization_note")]},
        {"n_steps": 10, "events": [ScheduledEvent(step=True, event_type="alkalization_note")]},  # type: ignore[arg-type]
        {
            "backend": "2d_m3",
            "init_mode": "disk",
            "events": [ScheduledEvent(step=2, event_type="stromal_intervention", params={})],
        },
        {
            "backend": "immune_tme_4type",
            "init_mode": "tme_4type",
            "model_name": "FiLMTAN",
            "checkpoint_path": None,
            "events": [ScheduledEvent(step=2, event_type="drug_pulse", params={"p_ext": 0.5})],
        },
        {
            "backend": "2d_m3",
            "init_mode": "disk",
            "events": [ScheduledEvent(step=2, event_type="drug_pulse", params={})],
        },
        {
            "backend": "2d_m3",
            "init_mode": "disk",
            "events": [ScheduledEvent(step=2, event_type="hypoxia_step", params={"c_ext": -0.2})],
        },
        {
            "backend": "2d_m3",
            "init_mode": "disk",
            "events": [ScheduledEvent(step=2, event_type="wedge_cut", params={"theta_max": 5.0})],
        },
    ]
    for case in invalid_event_cases:
        with pytest.raises(ValueError):
            ScenarioConfig(**case)

    with pytest.raises(ValueError):
        ScenarioConfig.from_dict({"unknown_field": 1})

    bad_model_cfg = ScenarioConfig(
        backend="2d_m3",
        init_mode="disk",
        model_name="FiLMTAN",
        n_steps=8,
        n_cells=64,
        init_radius=0.2,
    )
    with pytest.raises(ValueError):
        run_scenario(bad_model_cfg, tmp_path / "bad_model", fast_mode=True)

    missing_ckpt_cfg = ScenarioConfig(
        backend="2d_m3",
        init_mode="disk",
        model_name="M3",
        checkpoint_path="nonexistent_custom_checkpoint_file.pt",
        n_steps=8,
        n_cells=64,
        init_radius=0.2,
    )
    with pytest.raises(FileNotFoundError):
        run_scenario(missing_ckpt_cfg, tmp_path / "missing_ckpt", fast_mode=True)


# ---------------------------------------------------------------------------
# 4. ParaView VTK Export & Round-Trip Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", ["spheroid_3d_compact", "pulsed_chemo_trust_gated"])
def test_vtk_polydata_and_structured_points_roundtrip(preset_name: str, tmp_path: Path) -> None:
    cfg = load_preset(preset_name)
    out_dir = tmp_path / preset_name
    result = run_scenario(cfg, out_dir, fast_mode=True)

    cells_vtk = export_cells_vtk(
        out_dir / "cells.vtk",
        result.final_coords_3d,
        result.final_point_scalars,
    )
    oxygen_vtk = export_field_vtk(
        out_dir / "oxygen_field.vtk",
        result.final_c_grid,
        result.domain_L,
        field_name="oxygen",
    )

    poly = _parse_vtk_polydata(cells_vtk)
    n_expected = int(result.final_coords_3d.shape[0])
    assert poly["n_pts"] == n_expected
    np.testing.assert_allclose(poly["coords"], result.final_coords_3d, rtol=1e-6, atol=1e-7)
    for name, expected_arr in result.final_point_scalars.items():
        assert name in poly["scalars"]
        np.testing.assert_allclose(poly["scalars"][name], expected_arr, rtol=1e-6, atol=1e-7)

    sp = _parse_vtk_structured_points(oxygen_vtk)
    expected_grid = np.asarray(result.final_c_grid, dtype=np.float64)
    if expected_grid.ndim == 2:
        expected_dims = (expected_grid.shape[0], expected_grid.shape[1], 1)
        expected_oz = 0.0
    else:
        expected_dims = expected_grid.shape
        expected_oz = -float(result.domain_L)
    assert sp["dimensions"] == expected_dims
    assert sp["field_name"] == "oxygen"
    assert math.isclose(sp["origin"][0], -float(result.domain_L), rel_tol=1e-7, abs_tol=1e-9)
    assert math.isclose(sp["origin"][1], -float(result.domain_L), rel_tol=1e-7, abs_tol=1e-9)
    assert math.isclose(sp["origin"][2], expected_oz, rel_tol=1e-7, abs_tol=1e-9)
    np.testing.assert_allclose(sp["grid"], expected_grid, rtol=1e-6, atol=1e-7)


def test_sample_outputs_vtk_roundtrip() -> None:
    sample_dir = STUDIO_SDK_DIR / "sample_outputs"
    npz_path = sample_dir / "snapshots.npz"
    cells_vtk = sample_dir / "cells.vtk"
    oxygen_vtk = sample_dir / "oxygen_field.vtk"
    assert npz_path.is_file() and cells_vtk.is_file() and oxygen_vtk.is_file()

    with np.load(npz_path, allow_pickle=False) as npz:
        coords_3d = np.asarray(npz["coords_3d"], dtype=np.float64)
        c_grid = np.asarray(npz["c_grid"], dtype=np.float64)
        domain_L = float(np.asarray(npz["domain_L"]).item())
        expected_scalars = {
            k: np.asarray(npz[k], dtype=np.float64)
            for k in ("w", "d", "cell_type", "V_max", "r_prol", "r_death", "chi")
        }

    poly = _parse_vtk_polydata(cells_vtk)
    assert poly["n_pts"] == coords_3d.shape[0]
    np.testing.assert_allclose(poly["coords"], coords_3d, rtol=1e-6, atol=1e-7)
    for name, arr in expected_scalars.items():
        assert name in poly["scalars"]
        np.testing.assert_allclose(poly["scalars"][name], arr, rtol=1e-6, atol=1e-7)

    sp = _parse_vtk_structured_points(oxygen_vtk)
    assert sp["dimensions"] == c_grid.shape
    assert sp["field_name"] == "oxygen"
    assert math.isclose(sp["origin"][0], -domain_L, rel_tol=1e-7, abs_tol=1e-9)
    np.testing.assert_allclose(sp["grid"], c_grid, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. Standalone HTML Report Validation
# ---------------------------------------------------------------------------


def test_standalone_html_report(tmp_path: Path) -> None:
    cfg = load_preset("pulsed_chemo_trust_gated")
    out_dir = tmp_path / "html_run"
    result = run_scenario(cfg, out_dir, fast_mode=True)

    html_from_result = export_html_report(result, out_dir / "report_from_result.html")
    _validate_html_report_file(html_from_result)

    html_from_dir = export_html_report(out_dir, out_dir / "report_from_dir.html")
    _validate_html_report_file(html_from_dir)

    sample_html = STUDIO_SDK_DIR / "sample_outputs" / "report.html"
    _validate_html_report_file(sample_html)


# ---------------------------------------------------------------------------
# 6. All 3 Tutorial Examples Execute Cleanly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script_name", "expected_files"),
    [
        ("01_quickstart_custom_drug.py", ["report.html"]),
        (
            "02_immune_cold_to_hot_experiment.py",
            [
                "report.html",
                "cold_baseline/report.html",
                "cold_to_hot_intervention/report.html",
            ],
        ),
        (
            "03_3d_spheroid_paraview_export.py",
            ["report.html", "cells.vtk", "oxygen_field.vtk"],
        ),
        (
            "04_multiorgan_and_sweep.py",
            [
                "cardiac_herg/report.html",
                "cardiac_herg/voltage_field.vtk",
                "cardiac_herg/cells.vtk",
                "million_cell_soa/report.html",
                "million_cell_soa/cells.vtk",
                "million_cell_soa/oxygen_field.vtk",
                "warburg_sweep/sweep_results.csv",
                "warburg_sweep/sweep_summary.json",
                "warburg_sweep/sweep_report.html",
            ],
        ),
    ],
)
def test_example_scripts_exit_zero(
    script_name: str,
    expected_files: List[str],
    tmp_path: Path,
) -> None:
    script_path = STUDIO_SDK_DIR / "examples" / script_name
    assert script_path.is_file(), f"Missing example script: {script_name}"
    tmp_out = tmp_path / script_path.stem

    proc = subprocess.run(
        [sys.executable, str(script_path), "--out", str(tmp_out)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{script_name} failed with rc={proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for rel_item in expected_files:
        assert (tmp_out / rel_item).is_file(), f"Expected output {rel_item} missing for {script_name}"


# ---------------------------------------------------------------------------
# 7. CLI Subcommands End-to-End
# ---------------------------------------------------------------------------


def test_cli_subcommands_end_to_end(tmp_path: Path) -> None:
    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "studio_sdk", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    res_doc = _run_cli("doctor")
    assert res_doc.returncode == 0, f"doctor failed:\n{res_doc.stdout}\n{res_doc.stderr}"
    assert "Doctor status: OK" in res_doc.stdout

    res_list = _run_cli("list-presets")
    assert res_list.returncode == 0, f"list-presets failed:\n{res_list.stdout}\n{res_list.stderr}"
    for preset_name in EXPECTED_ALL_PRESETS:
        assert preset_name in res_list.stdout

    res_val_ok = _run_cli("validate", "studio_sdk/presets/pulsed_chemo_trust_gated.json")
    assert res_val_ok.returncode == 0, f"validate ok failed:\n{res_val_ok.stdout}\n{res_val_ok.stderr}"
    assert "[VALID]" in res_val_ok.stdout

    bad_cfg_path = tmp_path / "invalid_scenario.json"
    bad_cfg_path.write_text(
        json.dumps({"name": "bad", "backend": "2d_m3", "M_mech": 0}),
        encoding="utf-8",
    )
    res_val_bad = _run_cli("validate", str(bad_cfg_path))
    assert res_val_bad.returncode == 2

    cli_out = tmp_path / "cli_run_out"
    res_run = _run_cli(
        "run",
        "--preset",
        "pulsed_chemo_trust_gated",
        "--out",
        str(cli_out),
        "--fast",
        "--export-vtk",
        "--export-html",
    )
    assert res_run.returncode == 0, f"cli run failed:\n{res_run.stdout}\n{res_run.stderr}"
    assert "[OK]" in res_run.stdout

    for fname in (
        "summary.json",
        "timeseries.csv",
        "final_cells.csv",
        "snapshots.npz",
        "cells.vtk",
        "oxygen_field.vtk",
        "report.html",
    ):
        assert (cli_out / fname).is_file(), f"Missing CLI run artifact: {fname}"


# ---------------------------------------------------------------------------
# 8. Regression Tests (Gate 2 Edge Fixes)
# ---------------------------------------------------------------------------


def test_fast_mode_respects_small_bounds(tmp_path: Path) -> None:
    cfg_2d = ScenarioConfig(n_steps=2, n_cells=16, G=16)
    res_2d = run_scenario(cfg_2d, tmp_path / "small_2d", fast_mode=True)
    assert res_2d.n_steps == 2
    assert len(res_2d.timeseries) == 2

    cfg_tme = ScenarioConfig(
        backend="immune_tme_4type",
        init_mode="tme_4type",
        model_name="FiLMTAN",
        checkpoint_path=None,
        n_steps=2,
        max_cells=10,
        n_cells=8,
        G=16,
        tme_params={"n_tumor": 2, "n_tcell": 2, "n_macrophage": 2, "n_caf": 2},
    )
    res_tme = run_scenario(cfg_tme, tmp_path / "small_tme", fast_mode=True)
    assert res_tme.n_steps == 2
    assert len(res_tme.timeseries) == 2
    assert res_tme.summary["final_metrics"]["n_active"] <= 10


def test_url_sanitization_and_boundary_aware_drive_regex(tmp_path: Path) -> None:
    from studio_sdk.cli import _sanitize_text as cli_sanitize_text

    url_http = "ht" + "tp://evil.example.com/a.js"
    url_https = "ht" + "tps://cdn.example.com/b.css"

    cfg = ScenarioConfig(
        name="url_sanitization_regression",
        description=f"Check {url_http} and {url_https} handling",
        n_steps=4,
        n_cells=24,
        G=16,
    )
    out_dir = tmp_path / "url_sanitization"
    res = run_scenario(cfg, out_dir, fast_mode=True)
    html_path = export_html_report(res, out_dir / "report.html")

    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    _assert_no_leaked_paths_or_urls(summary_text, "regression_summary.json", check_urls=True)
    summary_data = json.loads(summary_text)
    desc = summary_data["description"]
    assert "[external-url-removed]" in desc
    assert "httpa.js" not in desc and "httpb.css" not in desc

    _validate_html_report_file(html_path)
    html_text = html_path.read_text(encoding="utf-8")
    m = REPORT_DATA_RE.search(html_text)
    assert m is not None
    report_payload = json.loads(m.group(1))
    report_desc = report_payload.get("meta", {}).get("description", "")
    assert "[external-url-removed]" in report_desc
    assert "httpa.js" not in report_desc and "httpb.css" not in report_desc

    assert cli_sanitize_text(url_https) == url_https
    synthetic_drive_path = chr(90) + ":" + chr(92) + "fake_dir" + chr(92) + "secret" + chr(92) + "file.txt"
    assert cli_sanitize_text(synthetic_drive_path) == "file.txt"


# ---------------------------------------------------------------------------
# 8B. v2 Multi-Organ & High-Scale Acceptance Tests
# ---------------------------------------------------------------------------


def test_v2_immune_tme_end_to_end_fast(tmp_path: Path) -> None:
    cfg = load_preset("immune_tme_intervention")
    assert cfg.backend == "immune_tme"
    out_dir = tmp_path / "v2_immune_tme"
    result = run_scenario(cfg, out_dir, fast_mode=True)

    assert result.physics_lock_passed is True
    assert result.max_R_cons == 0.0
    assert result.summary["guardrails"]["all_passed"] is True
    assert result.summary["guardrails"]["R_cons_zero"] is True
    assert result.summary["guardrails"]["zero_nan_inf"] is True

    fm = result.summary["final_metrics"]
    summary_data = _assert_canonical_run_outputs(
        out_dir,
        expected_n_steps=result.n_steps,
        expected_n_cell_rows=int(fm["n_active"]),
        label="immune_tme_intervention",
    )
    assert summary_data["final_metrics"]["core_tcell_infiltration"] is not None
    assert summary_data["final_metrics"]["tumor_survival"] is not None

    exported = export_run_vtk(result, out_dir, config=cfg)
    assert set(exported) >= {"cells.vtk", "oxygen_field.vtk", "chemokine_field.vtk"}

    poly = _parse_vtk_polydata(out_dir / "cells.vtk")
    assert poly["n_pts"] == int(fm["n_active"])
    assert _parse_vtk_structured_points(out_dir / "oxygen_field.vtk")["field_name"] == "oxygen"
    assert _parse_vtk_structured_points(out_dir / "chemokine_field.vtk")["field_name"] == "chemokine"

    html_path = export_html_report(result, out_dir / "report.html")
    _validate_html_report_file(html_path)


def test_v2_warburg_metabolism_end_to_end_fast(tmp_path: Path) -> None:
    cfg = load_preset("warburg_acidosis_alkalization")
    assert cfg.backend == "warburg_metabolism"
    out_dir = tmp_path / "v2_warburg"
    result = run_scenario(cfg, out_dir, fast_mode=True)

    assert result.physics_lock_passed is True
    assert result.max_R_cons == 0.0
    assert result.summary["guardrails"]["all_passed"] is True
    assert result.summary["guardrails"]["R_cons_zero"] is True
    assert result.summary["guardrails"]["zero_nan_inf"] is True

    fm = result.summary["final_metrics"]
    for key in ("pH_core_mean", "p_int_core_mean", "pH_rim_mean", "pH_min", "p_int_rim_mean", "survival_ratio", "g_min", "phi_trap_core"):
        assert key in fm and isinstance(fm[key], (int, float)) and math.isfinite(float(fm[key]))

    _assert_canonical_run_outputs(
        out_dir,
        expected_n_steps=result.n_steps,
        expected_n_cell_rows=int(fm["n_active"]),
        label="warburg_acidosis_alkalization",
    )

    exported = export_run_vtk(result, out_dir, config=cfg)
    assert set(exported) >= {"cells.vtk", "oxygen_field.vtk", "ph_field.vtk", "glucose_field.vtk", "drug_field.vtk"}

    poly = _parse_vtk_polydata(out_dir / "cells.vtk")
    assert poly["n_pts"] == int(fm["n_active"])
    assert _parse_vtk_structured_points(out_dir / "oxygen_field.vtk")["field_name"] == "oxygen"
    assert _parse_vtk_structured_points(out_dir / "ph_field.vtk")["field_name"] == "pH_e"
    assert _parse_vtk_structured_points(out_dir / "glucose_field.vtk")["field_name"] == "glucose"
    assert _parse_vtk_structured_points(out_dir / "drug_field.vtk")["field_name"] == "drug"

    html_path = export_html_report(result, out_dir / "report.html")
    _validate_html_report_file(html_path)


def test_v2_cardiac_bocf_end_to_end_cli_and_vtk(tmp_path: Path) -> None:
    out_dir = tmp_path / "v2_cardiac_cli"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio_sdk",
            "run",
            "--preset",
            "cardiac_herg_proarrhythmia",
            "--out",
            str(out_dir),
            "--fast",
            "--export-vtk",
            "--export-html",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cardiac CLI run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[OK]" in proc.stdout
    _assert_no_leaked_paths_or_urls(proc.stdout + "\n" + proc.stderr, "cardiac_cli_stdio")

    raw_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert raw_summary["guardrails"]["all_passed"] is True
    assert raw_summary["guardrails"]["R_cons_zero"] is True
    assert raw_summary["guardrails"]["zero_nan_inf"] is True
    assert float(raw_summary["invariants"]["max_R_cons"]) == 0.0

    fm = raw_summary["final_metrics"]
    for key in ("apd90_ms", "cv_parallel_cm_s", "cv_perp_cm_s", "risk_score"):
        assert key in fm and isinstance(fm[key], (int, float)) and math.isfinite(float(fm[key]))

    expected_steps = len(raw_summary["macro_history"])
    assert expected_steps >= 1
    _assert_canonical_run_outputs(
        out_dir,
        expected_n_steps=expected_steps,
        expected_n_cell_rows=int(fm["n_active"]),
        label="cardiac_herg_proarrhythmia",
    )

    assert not (out_dir / "oxygen_field.vtk").exists(), "cardiac_bocf must not export oxygen_field.vtk"
    assert (out_dir / "voltage_field.vtk").is_file()
    assert (out_dir / "cells.vtk").is_file()

    poly = _parse_vtk_polydata(out_dir / "cells.vtk")
    assert poly["n_pts"] == int(fm["n_active"])
    sp_volt = _parse_vtk_structured_points(out_dir / "voltage_field.vtk")
    assert sp_volt["field_name"] == "voltage"

    html_path = out_dir / "report.html"
    _validate_html_report_file(html_path)
    assert "2D Myocardial Voltage Field (u)" in html_path.read_text(encoding="utf-8")


def test_v2_million_cell_soa_fast_and_cli_n_cells_override(tmp_path: Path) -> None:
    cfg = load_preset("million_cell_soa_fast")
    out_fast = tmp_path / "v2_soa_fast"
    result = run_scenario(cfg, out_fast, fast_mode=True)

    assert result.physics_lock_passed is True
    assert result.max_R_cons == 0.0
    assert result.summary["guardrails"]["all_passed"] is True
    assert result.summary["guardrails"]["R_cons_zero"] is True
    assert result.summary["guardrails"]["zero_nan_inf"] is True

    fm = result.summary["final_metrics"]
    assert int(fm["n_active"]) == 20_000
    n_sample = int(fm["exported_cells_sample"])
    assert 1 <= n_sample <= 4000
    assert len(result.final_coords_3d) == n_sample

    _assert_canonical_run_outputs(
        out_fast,
        expected_n_steps=result.n_steps,
        expected_n_cell_rows=n_sample,
        label="million_cell_soa_fast",
    )

    exported = export_run_vtk(result, out_fast, config=cfg)
    assert set(exported) >= {"cells.vtk", "oxygen_field.vtk"}
    assert _parse_vtk_polydata(out_fast / "cells.vtk")["n_pts"] == n_sample
    assert _parse_vtk_structured_points(out_fast / "oxygen_field.vtk")["field_name"] == "oxygen"
    _validate_html_report_file(export_html_report(result, out_fast / "report.html"))

    # CLI --n-cells 5000 override
    out_cli = tmp_path / "v2_soa_cli_5k"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio_sdk",
            "run",
            "--preset",
            "million_cell_soa_fast",
            "--n-cells",
            "5000",
            "--out",
            str(out_cli),
            "--fast",
            "--export-vtk",
            "--export-html",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"SOA --n-cells CLI failed:\n{proc.stdout}\n{proc.stderr}"
    cli_summary = json.loads((out_cli / "summary.json").read_text(encoding="utf-8"))
    assert float(cli_summary["invariants"]["max_R_cons"]) == 0.0
    assert cli_summary["guardrails"]["zero_nan_inf"] is True
    cli_fm = cli_summary["final_metrics"]
    assert int(cli_fm["n_active"]) == 5000
    cli_sample = int(cli_fm["exported_cells_sample"])
    assert 1 <= cli_sample <= 4000
    assert _parse_vtk_polydata(out_cli / "cells.vtk")["n_pts"] == cli_sample
    assert (out_cli / "oxygen_field.vtk").is_file()
    _validate_html_report_file(out_cli / "report.html")


# ---------------------------------------------------------------------------
# 8C. v2 Validation, Guardrails & CLI Rejection
# ---------------------------------------------------------------------------


def test_v2_mode_defaults_and_guardrail_rejections() -> None:
    cfg_tme = ScenarioConfig(mode="immune_tme")
    assert (cfg_tme.backend, cfg_tme.init_mode, cfg_tme.model_name, cfg_tme.checkpoint_path) == (
        "immune_tme",
        "tme_4type",
        "FiLMTAN",
        None,
    )
    cfg_met = ScenarioConfig(mode="warburg_metabolism")
    assert (cfg_met.backend, cfg_met.init_mode, cfg_met.model_name, cfg_met.checkpoint_path) == (
        "warburg_metabolism",
        "warburg_spheroid",
        "MetabolicPKTAN",
        None,
    )
    cfg_card = ScenarioConfig(mode="cardiac_bocf")
    assert (cfg_card.backend, cfg_card.init_mode, cfg_card.model_name, cfg_card.checkpoint_path) == (
        "cardiac_bocf",
        "cardiac_tissue",
        "CardiacTAN",
        None,
    )
    cfg_soa = ScenarioConfig(mode="million_cell_soa")
    assert (cfg_soa.backend, cfg_soa.init_mode, cfg_soa.model_name, cfg_soa.checkpoint_path) == (
        "million_cell_soa",
        "soa_disk",
        "M3",
        "results/checkpoints/step1_M3_best.pt",
    )

    invalid_cases: List[Dict[str, Any]] = [
        {"mode": "million_cell_soa", "soa_params": {"n_threads": 5}},
        {"mode": "million_cell_soa", "soa_params": {"n_threads": 0}},
        {"mode": "million_cell_soa", "soa_params": {"n_threads": True}},
        {"mode": "million_cell_soa", "max_cells": 1_000_001},
        {"mode": "million_cell_soa", "n_cells": 1_000_001, "max_cells": 1_000_000},
        {"mode": "million_cell_soa", "checkpoint_path": None},
        {"mode": "cardiac_bocf", "backend": "2d_m3"},
        {"mode": "warburg_metabolism", "metabolism_params": {"pKa": 1.5}},
        {"mode": "warburg_metabolism", "metabolism_params": {"pKa": 12.5}},
        {"mode": "warburg_metabolism", "metabolism_params": {"alkalization": 2}},
        {"mode": "warburg_metabolism", "metabolism_params": {"gamma_buf": 0.0}},
        {"mode": "warburg_metabolism", "metabolism_params": {"drug_type": "strong_acid"}},
        {"mode": "cardiac_bocf", "cardiac_params": {"Nx": 8}},
        {"mode": "cardiac_bocf", "cardiac_params": {"Ny": 8}},
        {"mode": "cardiac_bocf", "cardiac_params": {"c_O2": 0.0}},
        {
            "mode": "cardiac_bocf",
            "n_steps": 5,
            "events": [ScheduledEvent(step=1, event_type="hypoxia_step", params={"c_ext": 0.2})],
        },
        {
            "mode": "warburg_metabolism",
            "n_steps": 5,
            "events": [ScheduledEvent(step=1, event_type="drug_pulse", params={"p_ext": 0.5})],
        },
        {
            "mode": "million_cell_soa",
            "n_steps": 5,
            "events": [ScheduledEvent(step=1, event_type="wedge_cut", params={})],
        },
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            ScenarioConfig(**kwargs)


def test_v2_cli_rejects_malformed_sweep_and_n_cells(tmp_path: Path) -> None:
    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "studio_sdk", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    bad_cli_invocations: List[Tuple[str, ...]] = [
        ("run", "--preset", "million_cell_soa_fast", "--n-cells", "0", "--out", str(tmp_path / "nc0")),
        ("run", "--preset", "million_cell_soa_fast", "--n-cells", "1000001", "--out", str(tmp_path / "nc_hi")),
        ("sweep", "--preset", "warburg_acidosis_alkalization", "--param", "drug_dose", "--out", str(tmp_path / "sw1")),
        ("sweep", "--preset", "warburg_acidosis_alkalization", "--param", "=0.5", "--out", str(tmp_path / "sw2")),
        ("sweep", "--preset", "warburg_acidosis_alkalization", "--param", "drug_dose=", "--out", str(tmp_path / "sw3")),
        (
            "sweep",
            "--preset",
            "warburg_acidosis_alkalization",
            "--param",
            "drug_dose=0.5",
            "--param",
            "drug_dose=1.0",
            "--out",
            str(tmp_path / "sw4"),
        ),
    ]
    for args in bad_cli_invocations:
        proc = _run_cli(*args)
        assert proc.returncode == 2, f"Expected exit code 2 for {args}, got {proc.returncode}: {proc.stderr}"


# ---------------------------------------------------------------------------
# 8D. v2 Declarative Batch Parameter Sweep Engine
# ---------------------------------------------------------------------------


def test_v2_sweep_warburg_cli_end_to_end(tmp_path: Path) -> None:
    sweep_out = tmp_path / "warburg_sweep_cli"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio_sdk",
            "sweep",
            "--preset",
            "warburg_acidosis_alkalization",
            "--param",
            "drug_dose=0.0,0.5,1.0",
            "--param",
            "alkalization=0,1",
            "--out",
            str(sweep_out),
            "--fast",
            "--export-vtk",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"sweep CLI failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[OK]" in proc.stdout
    _assert_no_leaked_paths_or_urls(proc.stdout + "\n" + proc.stderr, "sweep_cli_stdio")

    summary_path = sweep_out / "sweep_summary.json"
    csv_path = sweep_out / "sweep_results.csv"
    html_path = sweep_out / "sweep_report.html"
    assert summary_path.is_file() and csv_path.is_file() and html_path.is_file()

    summary_text = summary_path.read_text(encoding="utf-8")
    _assert_no_leaked_paths_or_urls(summary_text, "sweep_summary.json", check_urls=True)
    summary = json.loads(summary_text)
    _assert_json_strictly_finite(summary, path="sweep_summary")

    assert summary["n_runs"] == 6
    assert summary["n_feasible"] == 6
    assert summary["all_physics_lock_passed"] is True
    assert float(summary["max_R_cons"]) == 0.0
    assert len(summary["pareto_frontier"]) >= 1
    assert isinstance(summary["optimal_point"], dict)
    assert summary["optimal_point"]["run_id"] in summary["pareto_frontier"]

    # Precedence Rule 1: alkalization=0 -> gamma_buf=1.0, alkalization=1 -> gamma_buf=10.0
    for rec in summary["runs"]:
        assert float(rec["max_R_cons"]) == 0.0
        assert rec["physics_lock_passed"] is True
        alk_val = int(rec["params"]["alkalization"])
        dose_val = float(rec["params"]["drug_dose"])
        expected_gamma = 10.0 if alk_val == 1 else 1.0
        assert float(rec["metrics"]["gamma_buf"]) == pytest.approx(expected_gamma)

        run_dir = sweep_out / rec["run_dir"]
        for vtk_name in ("cells.vtk", "oxygen_field.vtk", "ph_field.vtk", "glucose_field.vtk"):
            assert (run_dir / vtk_name).is_file(), f"Missing {vtk_name} in {rec['run_id']}"
        if dose_val > 0.0:
            assert (run_dir / "drug_field.vtk").is_file()

    csv_text = csv_path.read_text(encoding="utf-8")
    _assert_no_leaked_paths_or_urls(csv_text, "sweep_results.csv", check_urls=True)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 6
    for row in csv_rows:
        assert float(row["max_R_cons"]) == 0.0

    _validate_sweep_html_report_file(html_path)


def test_v2_sweep_yaml_spec_and_cardiac_regime_precedence(tmp_path: Path) -> None:
    spec_path = tmp_path / "cardiac_regime_sweep.yaml"
    spec_path.write_text(
        "\n".join(
            [
                "name: cardiac_regime_sweep",
                "preset: cardiac_herg_proarrhythmia",
                "fast_mode: true",
                "export_vtk: false",
                "params:",
                "  regime:",
                "    - healthy_control",
                "    - proarrhythmic_herg_block",
                "",
            ]
        ),
        encoding="utf-8",
    )

    sweep_out = tmp_path / "cardiac_sweep_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio_sdk",
            "sweep",
            "--spec",
            str(spec_path),
            "--out",
            str(sweep_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"YAML spec sweep CLI failed:\n{proc.stdout}\n{proc.stderr}"

    summary = json.loads((sweep_out / "sweep_summary.json").read_text(encoding="utf-8"))
    _assert_json_strictly_finite(summary, path="cardiac_sweep_summary")
    assert summary["n_runs"] == 2
    assert summary["n_feasible"] == 2
    assert summary["all_physics_lock_passed"] is True
    assert float(summary["max_R_cons"]) == 0.0

    by_regime = {rec["params"]["regime"]: rec for rec in summary["runs"]}
    assert set(by_regime.keys()) == {"healthy_control", "proarrhythmic_herg_block"}

    # Precedence Rule 2: regime resets c_O2 / b_hERG / stretch defaults
    for regime_name, exp_c_ext, exp_p_ext in (
        ("healthy_control", 0.96, 0.02),
        ("proarrhythmic_herg_block", 0.40, 0.82),
    ):
        rec = by_regime[regime_name]
        ts_path = sweep_out / rec["run_dir"] / "timeseries.csv"
        with ts_path.open("r", encoding="utf-8", newline="") as fh:
            first_row = next(csv.DictReader(fh))
        assert float(first_row["c_ext"]) == pytest.approx(exp_c_ext)
        assert float(first_row["p_ext"]) == pytest.approx(exp_p_ext)

    healthy_rec = by_regime["healthy_control"]
    block_rec = by_regime["proarrhythmic_herg_block"]
    assert float(healthy_rec["metrics"]["apd90_ms"]) < float(block_rec["metrics"]["apd90_ms"])
    assert float(healthy_rec["metrics"]["risk_score"]) < float(block_rec["metrics"]["risk_score"])
    assert summary["optimal_point"]["params"]["regime"] == "healthy_control"

    _validate_sweep_html_report_file(sweep_out / "sweep_report.html")


# ---------------------------------------------------------------------------
# 9. Zero Leaked Absolute Windows User Paths in studio_sdk/
# ---------------------------------------------------------------------------


def test_no_leaked_windows_user_paths_in_studio_sdk() -> None:
    inspected_files = 0
    for path in sorted(STUDIO_SDK_DIR.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix.lower() == ".pyc":
            continue

        rel_label = path.relative_to(STUDIO_SDK_DIR).as_posix()
        inspected_files += 1

        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as npz:
                assert len(npz.files) > 0, f"Empty npz archive: {rel_label}"
                for key in npz.files:
                    arr = np.asarray(npz[key])
                    if np.issubdtype(arr.dtype, np.number):
                        assert np.all(np.isfinite(arr)), f"Non-finite values in {rel_label}[{key!r}]"
            continue

        text = path.read_text(encoding="utf-8")
        _assert_no_leaked_paths_or_urls(text, rel_label, check_urls=False)

    assert inspected_files >= 10
