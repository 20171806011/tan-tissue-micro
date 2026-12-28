"""ParaView Legacy ASCII VTK and self-contained interactive HTML exporters."""

from __future__ import annotations

import csv
import getpass
import html as html_lib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

_CELL_TYPE_NAMES: Tuple[str, ...] = (
    "Tumor",
    "CD8+ T-cell",
    "Macrophage",
    "CAF/Stroma",
)
_PHENOTYPE_NAMES: Tuple[str, ...] = ("proliferating", "quiescent", "necrotic")

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_ABS_UNIX_HOME_RE = re.compile(r"/(?:Users|home)/[^\s\"'<>`,;)}\]]+")
_HTTP_URL_RE = re.compile(r"https?://[^\s\"'<>`]+", re.IGNORECASE)


def _format_vtk_float(value: float) -> str:
    val = float(value)
    if val == 0.0:
        val = 0.0
    return f"{val:.9g}"


def _format_vtk_header_float(value: float) -> str:
    val = float(value)
    if val == 0.0:
        val = 0.0
    return f"{val:.12g}"


def _sanitize_vtk_name(name: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")
    return cleaned or fallback


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number (bool is not allowed), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _sanitize_text(text: str, *, strip_username: bool = True) -> str:
    """Strip external URLs, Windows/Unix absolute paths, and optionally local OS username."""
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
    out = _ABS_WIN_PATH_RE.sub(_replace_win_path, out)
    out = _ABS_UNIX_HOME_RE.sub(_replace_unix_home, out)

    if strip_username:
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


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_text(obj)
    if isinstance(obj, Path):
        return _sanitize_text(str(obj))
    if isinstance(obj, Mapping):
        return {str(_sanitize_text(str(k))): _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_obj(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite floating-point value encountered in report data: {obj!r}")
        return fval
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def export_cells_vtk(
    path: Union[str, Path],
    coords_3d: np.ndarray,
    point_scalars_dict: Mapping[str, np.ndarray],
) -> Path:
    """Export particle coordinates and scalar attributes as VTK Legacy ASCII 3.0 POLYDATA.

    Args:
        path: Output `.vtk` file path.
        coords_3d: Array of shape `(N, 3)` or `(N, 2)` (padded with `z = 0.0`).
        point_scalars_dict: Mapping from scalar name to 1D finite array of length `N`.

    Returns:
        Path to the written VTK file.
    """
    if point_scalars_dict is None:
        point_scalars_dict = {}
    if not isinstance(point_scalars_dict, Mapping):
        raise ValueError("point_scalars_dict must be a mapping of scalar name -> 1D array.")

    try:
        coords = np.asarray(coords_3d, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"coords_3d could not be converted to float64 array: {exc}") from exc

    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError(
            f"coords_3d must have shape (N, 3) or (N, 2), got shape {coords.shape}."
        )

    n_pts = int(coords.shape[0])
    if coords.shape[1] == 2:
        coords = np.column_stack([coords, np.zeros(n_pts, dtype=np.float64)])

    if not np.all(np.isfinite(coords)):
        raise ValueError("coords_3d contains NaN or Inf values.")

    validated_scalars: List[Tuple[str, np.ndarray]] = []
    used_names: Dict[str, int] = {}
    for raw_name, raw_arr in point_scalars_dict.items():
        try:
            arr = np.asarray(raw_arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Point scalar '{raw_name}' could not be converted to float64 array: {exc}"
            ) from exc

        if arr.ndim != 1 or arr.shape[0] != n_pts:
            raise ValueError(
                f"Point scalar '{raw_name}' must be 1D of length {n_pts}, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Point scalar '{raw_name}' contains NaN or Inf values.")

        base_name = _sanitize_vtk_name(raw_name, "scalar")
        if base_name in used_names:
            used_names[base_name] += 1
            sanitized_name = f"{base_name}_{used_names[base_name]}"
        else:
            used_names[base_name] = 1
            sanitized_name = base_name
        validated_scalars.append((sanitized_name, arr))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [
        "# vtk DataFile Version 3.0",
        "TAN-Cell Tissue Particle State",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n_pts} float",
    ]

    if n_pts > 0:
        for row in coords:
            lines.append(
                f"{_format_vtk_float(row[0])} {_format_vtk_float(row[1])} {_format_vtk_float(row[2])}"
            )

    lines.append(f"VERTICES {n_pts} {2 * n_pts}")
    if n_pts > 0:
        for idx in range(n_pts):
            lines.append(f"1 {idx}")

    lines.append(f"POINT_DATA {n_pts}")
    for scalar_name, arr in validated_scalars:
        lines.append(f"SCALARS {scalar_name} float 1")
        lines.append("LOOKUP_TABLE default")
        if n_pts > 0:
            lines.extend(_format_vtk_float(v) for v in arr)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out_path


def export_field_vtk(
    path: Union[str, Path],
    field_array: np.ndarray,
    domain_L: float,
    field_name: str = "oxygen",
) -> Path:
    """Export a 2D (Gx, Gy) or 3D (Gx, Gy, Gz) field as VTK Legacy ASCII 3.0 STRUCTURED_POINTS.

    Writes scalar values in VTK x-fastest order (`np.ravel(field_array, order='F')`)
    so ParaView spatial coordinates match `POLYDATA` cell coordinates identically.
    """
    L = _require_finite_float(domain_L, "domain_L")
    if L <= 0.0:
        raise ValueError(f"domain_L must be > 0, got {L}")

    if field_name is None or not isinstance(field_name, str) or not field_name.strip():
        raise ValueError("field_name must be a non-empty string.")
    sanitized_name = _sanitize_vtk_name(field_name, "field")
    if not sanitized_name:
        raise ValueError("Sanitized field_name must be non-empty.")

    try:
        arr = np.asarray(field_array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"field_array could not be converted to float64 array: {exc}") from exc

    if arr.ndim not in (2, 3):
        raise ValueError(f"field_array must be 2D or 3D, got {arr.ndim}D shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("field_array contains NaN or Inf values.")

    if arr.ndim == 2:
        gx, gy = int(arr.shape[0]), int(arr.shape[1])
        gz = 1
        if gx < 2 or gy < 2:
            raise ValueError(f"2D field_array requires Gx >= 2 and Gy >= 2, got {(gx, gy)}.")
        dx = 2.0 * L / (gx - 1)
        dy = 2.0 * L / (gy - 1)
        dz = 1.0
        oz = 0.0
    else:
        gx, gy, gz = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
        if gx < 2 or gy < 2 or gz < 2:
            raise ValueError(
                f"3D field_array requires Gx >= 2, Gy >= 2, Gz >= 2, got {(gx, gy, gz)}."
            )
        dx = 2.0 * L / (gx - 1)
        dy = 2.0 * L / (gy - 1)
        dz = 2.0 * L / (gz - 1)
        oz = -L

    # VTK STRUCTURED_POINTS iterates x fastest (i inner, j middle, k outer)
    flat_vals = np.ravel(arr, order="F")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "# vtk DataFile Version 3.0",
        "TAN-Cell Spatial Field",
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {gx} {gy} {gz}",
        f"ORIGIN {_format_vtk_header_float(-L)} {_format_vtk_header_float(-L)} {_format_vtk_header_float(oz)}",
        f"SPACING {_format_vtk_header_float(dx)} {_format_vtk_header_float(dy)} {_format_vtk_header_float(dz)}",
        f"POINT_DATA {gx * gy * gz}",
        f"SCALARS {sanitized_name} float 1",
        "LOOKUP_TABLE default",
    ]
    body = [_format_vtk_float(v) for v in flat_vals]

    out_path.write_text("\n".join(header + body) + "\n", encoding="utf-8", newline="\n")
    return out_path


def _parse_timeseries_csv(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            parsed: Dict[str, Any] = {}
            for key, val in raw_row.items():
                if key is None:
                    continue
                sval = "" if val is None else str(val).strip()
                if key in ("step", "n_active", "n_divisions"):
                    parsed[key] = int(float(sval)) if sval else 0
                elif key == "trusted":
                    parsed[key] = sval.lower() in ("true", "1", "yes")
                else:
                    fval = float(sval) if sval else 0.0
                    if not math.isfinite(fval):
                        raise ValueError(
                            f"Non-finite value in timeseries.csv column '{key}': {sval!r}"
                        )
                    parsed[key] = fval
            rows.append(parsed)
    return rows


def _synthesize_timeseries_from_npz(npz: Mapping[str, Any]) -> List[Dict[str, Any]]:
    if "history_t" not in npz:
        return []
    t_arr = np.asarray(npz["history_t"], dtype=np.float64)
    n_len = int(t_arr.shape[0])
    m_alive = (
        np.asarray(npz["history_M_alive"], dtype=np.float64)
        if "history_M_alive" in npz
        else np.zeros(n_len, dtype=np.float64)
    )
    m_necr = (
        np.asarray(npz["history_M_necr"], dtype=np.float64)
        if "history_M_necr" in npz
        else np.zeros(n_len, dtype=np.float64)
    )
    c_min = (
        np.asarray(npz["history_c_min"], dtype=np.float64)
        if "history_c_min" in npz
        else np.zeros(n_len, dtype=np.float64)
    )
    r_cons = (
        np.asarray(npz["history_R_cons"], dtype=np.float64)
        if "history_R_cons" in npz
        else np.zeros(n_len, dtype=np.float64)
    )
    rows: List[Dict[str, Any]] = []
    for idx in range(n_len):
        rows.append(
            {
                "step": idx,
                "t": float(t_arr[idx]),
                "n_active": 0,
                "M_alive": float(m_alive[idx]),
                "M_necr": float(m_necr[idx]),
                "M_tot": float(m_alive[idx] + m_necr[idx]),
                "R_eff": 0.0,
                "c_min": float(c_min[idx]),
                "c_max": float(c_min[idx]),
                "p_min": 0.0,
                "p_max": 0.0,
                "z_inf_max": 0.0,
                "B_z": 0.0,
                "R_cons": float(r_cons[idx]),
                "D_OOD": 0.0,
                "sigma_ens": 0.0,
                "trusted": True,
                "c_ext": 1.0,
                "p_ext": 0.0,
                "n_divisions": 0,
                "core_tcell_infiltration": 0.0,
                "tumor_survival": 0.0,
                "angular_gap_fill": 0.0,
                "scratch_gap_um": 0.0,
            }
        )
    return rows


def _load_report_inputs(
    source: Any,
    output_html_path: Union[str, Path, None],
) -> Tuple[Dict[str, Any], Path]:
    if isinstance(source, (str, Path)):
        src_dir = Path(source)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Report source directory does not exist: {src_dir}")
        summary_path = src_dir / "summary.json"
        ts_path = src_dir / "timeseries.csv"
        npz_path = src_dir / "snapshots.npz"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing summary.json in {src_dir}")
        if not ts_path.is_file():
            raise FileNotFoundError(f"Missing timeseries.csv in {src_dir}")
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing snapshots.npz in {src_dir}")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        timeseries = _parse_timeseries_csv(ts_path)
        with np.load(npz_path, allow_pickle=False) as npz:
            coords_3d = np.asarray(npz["coords_3d"], dtype=np.float64) if "coords_3d" in npz else np.zeros((0, 3))
            w = np.asarray(npz["w"], dtype=np.float64) if "w" in npz else np.zeros(len(coords_3d))
            d = np.asarray(npz["d"], dtype=np.float64) if "d" in npz else np.zeros(len(coords_3d))
            cell_type = (
                np.asarray(npz["cell_type"], dtype=np.int64)
                if "cell_type" in npz
                else np.zeros(len(coords_3d), dtype=np.int64)
            )
            v_max = np.asarray(npz["V_max"], dtype=np.float64) if "V_max" in npz else np.zeros(len(coords_3d))
            r_prol = np.asarray(npz["r_prol"], dtype=np.float64) if "r_prol" in npz else np.zeros(len(coords_3d))
            r_death = np.asarray(npz["r_death"], dtype=np.float64) if "r_death" in npz else np.zeros(len(coords_3d))
            c_grid = np.asarray(npz["c_grid"], dtype=np.float64) if "c_grid" in npz else None
            p_grid = np.asarray(npz["p_grid"], dtype=np.float64) if "p_grid" in npz else None
            domain_L = float(np.asarray(npz["domain_L"]).item()) if "domain_L" in npz else float(
                summary.get("domain", {}).get("L", 1.0)
            )
        out_path = Path(output_html_path) if output_html_path is not None else (src_dir / "report.html")
    else:
        summary_raw = getattr(source, "summary", None)
        summary = dict(summary_raw) if isinstance(summary_raw, Mapping) else {}
        ts_raw = getattr(source, "timeseries", None)
        timeseries = [dict(row) for row in ts_raw] if ts_raw is not None else []
        out_dir_attr = getattr(source, "output_dir", ".")
        out_dir_path = Path(str(out_dir_attr)) if out_dir_attr else Path(".")

        coords_raw = getattr(source, "final_coords_3d", None)
        scalars_raw = getattr(source, "final_point_scalars", None)
        scalars = dict(scalars_raw) if isinstance(scalars_raw, Mapping) else {}
        c_grid_raw = getattr(source, "final_c_grid", None)
        p_grid_raw = getattr(source, "final_p_grid", None)
        domain_L_raw = getattr(source, "domain_L", None)
        cell_type_raw = getattr(source, "final_cell_type", None)

        npz_fallback = out_dir_path / "snapshots.npz"
        npz_data: Dict[str, np.ndarray] = {}
        if (coords_raw is None or c_grid_raw is None) and npz_fallback.is_file():
            with np.load(npz_fallback, allow_pickle=False) as npz:
                for key in npz.files:
                    npz_data[key] = np.asarray(npz[key])

        if not summary and (out_dir_path / "summary.json").is_file():
            summary = json.loads((out_dir_path / "summary.json").read_text(encoding="utf-8"))
        if not timeseries:
            if (out_dir_path / "timeseries.csv").is_file():
                timeseries = _parse_timeseries_csv(out_dir_path / "timeseries.csv")
            elif npz_data:
                timeseries = _synthesize_timeseries_from_npz(npz_data)

        if coords_raw is not None:
            coords_3d = np.asarray(coords_raw, dtype=np.float64)
        elif "coords_3d" in npz_data:
            coords_3d = np.asarray(npz_data["coords_3d"], dtype=np.float64)
        else:
            coords_3d = np.zeros((0, 3), dtype=np.float64)

        n_pts = int(coords_3d.shape[0]) if coords_3d.ndim == 2 else 0
        w = np.asarray(
            scalars.get("w", npz_data.get("w", np.zeros(n_pts))),
            dtype=np.float64,
        )
        d = np.asarray(
            scalars.get("d", npz_data.get("d", np.zeros(n_pts))),
            dtype=np.float64,
        )
        if cell_type_raw is not None:
            cell_type = np.asarray(cell_type_raw, dtype=np.int64)
        elif "cell_type" in scalars:
            cell_type = np.asarray(scalars["cell_type"], dtype=np.int64)
        elif "cell_type" in npz_data:
            cell_type = np.asarray(npz_data["cell_type"], dtype=np.int64)
        else:
            cell_type = np.zeros(n_pts, dtype=np.int64)

        v_max = np.asarray(
            scalars.get("V_max", npz_data.get("V_max", np.zeros(n_pts))),
            dtype=np.float64,
        )
        r_prol = np.asarray(
            scalars.get("r_prol", npz_data.get("r_prol", np.zeros(n_pts))),
            dtype=np.float64,
        )
        r_death = np.asarray(
            scalars.get("r_death", npz_data.get("r_death", np.zeros(n_pts))),
            dtype=np.float64,
        )
        c_grid = (
            np.asarray(c_grid_raw, dtype=np.float64)
            if c_grid_raw is not None
            else (np.asarray(npz_data["c_grid"], dtype=np.float64) if "c_grid" in npz_data else None)
        )
        p_grid = (
            np.asarray(p_grid_raw, dtype=np.float64)
            if p_grid_raw is not None
            else (np.asarray(npz_data["p_grid"], dtype=np.float64) if "p_grid" in npz_data else None)
        )
        if domain_L_raw is not None:
            domain_L = float(domain_L_raw)
        elif "domain_L" in npz_data:
            domain_L = float(np.asarray(npz_data["domain_L"]).item())
        else:
            domain_L = float(summary.get("domain", {}).get("L", 1.0))

        out_path = Path(output_html_path) if output_html_path is not None else (out_dir_path / "report.html")

    if coords_3d.ndim != 2 or coords_3d.shape[1] not in (2, 3):
        raise ValueError(f"Expected coords_3d shape (N, 2) or (N, 3), got {coords_3d.shape}")
    if coords_3d.shape[1] == 2:
        coords_3d = np.column_stack([coords_3d, np.zeros(coords_3d.shape[0], dtype=np.float64)])

    for arr_name, arr in (
        ("coords_3d", coords_3d),
        ("w", w),
        ("d", d),
        ("V_max", v_max),
        ("r_prol", r_prol),
        ("r_death", r_death),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {arr_name} for HTML report.")
    if c_grid is not None and not np.all(np.isfinite(c_grid)):
        raise ValueError("Non-finite values in c_grid for HTML report.")
    if p_grid is not None and not np.all(np.isfinite(p_grid)):
        raise ValueError("Non-finite values in p_grid for HTML report.")

    domain_L = _require_finite_float(domain_L, "domain_L")
    if domain_L <= 0.0:
        raise ValueError(f"domain_L must be > 0, got {domain_L}")

    data = {
        "summary": summary,
        "timeseries": timeseries,
        "coords_3d": coords_3d,
        "w": w,
        "d": d,
        "cell_type": cell_type,
        "V_max": v_max,
        "r_prol": r_prol,
        "r_death": r_death,
        "c_grid": c_grid,
        "p_grid": p_grid,
        "domain_L": domain_L,
        "source_obj": source if not isinstance(source, (str, Path)) else None,
    }
    return data, out_path


def _classify_phenotypes(
    w: np.ndarray,
    d: np.ndarray,
    r_prol: np.ndarray,
    r_death: np.ndarray,
) -> np.ndarray:
    n = len(w)
    pheno = np.ones(n, dtype=np.int64)  # 1 = quiescent
    necrotic = (w <= 0.15) | (d >= np.maximum(w, 0.25))
    prolif = (~necrotic) & ((r_prol > r_death) & (r_prol > 0.015) | (r_prol > 0.05))
    pheno[prolif] = 0
    pheno[necrotic] = 2
    return pheno


def _build_report_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    summary = dict(data["summary"])
    timeseries = list(data["timeseries"])
    coords_3d: np.ndarray = data["coords_3d"]
    w: np.ndarray = data["w"]
    d: np.ndarray = data["d"]
    cell_type: np.ndarray = data["cell_type"]
    v_max: np.ndarray = data["V_max"]
    r_prol: np.ndarray = data["r_prol"]
    r_death: np.ndarray = data["r_death"]
    c_grid: Optional[np.ndarray] = data["c_grid"]
    domain_L: float = data["domain_L"]
    source_obj = data["source_obj"]

    backend = str(summary.get("backend") or getattr(source_obj, "backend", "2d_m3"))
    scenario_name = str(
        summary.get("scenario_name") or getattr(source_obj, "scenario_name", "custom_scenario")
    )
    description = str(summary.get("description", ""))
    checkpoint_source = str(
        summary.get("checkpoint_source") or getattr(source_obj, "checkpoint_source", "unknown")
    )
    fast_mode = bool(summary.get("fast_mode", getattr(source_obj, "fast_mode", False)))
    seed = int(summary.get("seed", 0))
    domain = dict(summary.get("domain", {}))
    domain.setdefault("L", domain_L)
    domain.setdefault("M_mech", 5)
    domain.setdefault("latent_integrator", "exp_euler")

    guardrails = dict(summary.get("guardrails", {}))
    invariants = dict(summary.get("invariants", {}))
    final_metrics = dict(summary.get("final_metrics", {}))
    events_applied = list(summary.get("events_applied", []))

    max_r_cons = invariants.get("max_R_cons")
    if max_r_cons is None and source_obj is not None:
        max_r_cons = getattr(source_obj, "max_R_cons", None)
    if max_r_cons is None:
        max_r_cons = max((float(row.get("R_cons", 0.0)) for row in timeseries), default=0.0)
    max_r_cons = _require_finite_float(max_r_cons, "max_R_cons")

    r_cons_zero = bool(guardrails.get("R_cons_zero", max_r_cons == 0.0))
    m_mech_ok = bool(guardrails.get("M_mech_ok", int(domain.get("M_mech", 5)) >= 5))
    exp_euler_ok = bool(
        guardrails.get("exp_euler_ok", str(domain.get("latent_integrator", "")) == "exp_euler")
    )
    zero_nan_inf = bool(guardrails.get("zero_nan_inf", True))
    physics_lock_passed = bool(
        guardrails.get(
            "all_passed",
            getattr(
                source_obj,
                "physics_lock_passed",
                r_cons_zero and m_mech_ok and exp_euler_ok and zero_nan_inf,
            ),
        )
    )
    trusted = bool(invariants.get("all_trusted", getattr(source_obj, "trusted", True)))

    # 2D equatorial slice if 3D field
    is_3d_field = False
    slice_index: Optional[int] = None
    if c_grid is not None and c_grid.ndim == 3:
        is_3d_field = True
        slice_index = c_grid.shape[2] // 2
        c_slice = c_grid[:, :, slice_index]
    elif c_grid is not None and c_grid.ndim == 2:
        c_slice = c_grid
    else:
        c_slice = np.ones((2, 2), dtype=np.float64)

    c_slice_list = [[round(float(val), 5) for val in row] for row in c_slice]
    c_grid_min = float(np.min(c_slice))
    c_grid_max = float(np.max(c_slice))

    # Deterministic striding/capping when N > 2500
    n_total = int(coords_3d.shape[0])
    pheno = _classify_phenotypes(w, d, r_prol, r_death)
    if n_total > 2500:
        idx = np.unique(np.linspace(0, n_total - 1, 2500, dtype=int))
    else:
        idx = np.arange(n_total, dtype=int)

    cells_payload: List[Dict[str, Any]] = []
    for i in idx:
        cells_payload.append(
            {
                "x": round(float(coords_3d[i, 0]), 5),
                "y": round(float(coords_3d[i, 1]), 5),
                "z": round(float(coords_3d[i, 2]), 5),
                "w": round(float(w[i]), 4),
                "d": round(float(d[i]), 4),
                "v": round(float(v_max[i]), 5),
                "t": int(cell_type[i]) if i < len(cell_type) else 0,
                "p": int(pheno[i]) if i < len(pheno) else 1,
            }
        )

    # Compact time series for inline SVG charts
    regime_key = "R_eff"
    regime_label = "Effective Radius R_eff"
    if backend in ("immune_tme_4type", "immune_tme"):
        regime_key = "core_tcell_infiltration"
        regime_label = "Core CD8+ T-Cell Infiltration"
    elif backend == "warburg_metabolism":
        regime_key = "c_min"
        regime_label = "Core Oxygen & Acidosis"
    elif backend == "cardiac_bocf":
        regime_key = "c_max"
        regime_label = "Electrophysiology APD90 / EAD"
    elif backend == "million_cell_soa":
        regime_key = "R_eff"
        regime_label = "Effective Radius R_eff"
    elif any(float(r.get("angular_gap_fill", 0.0)) > 0.0 for r in timeseries) or any(
        ev.get("event_type") == "wedge_cut" for ev in events_applied if isinstance(ev, Mapping)
    ):
        regime_key = "angular_gap_fill"
        regime_label = "Angular Gap Fill Fraction"
    elif any(float(r.get("scratch_gap_um", 0.0)) > 0.0 for r in timeseries):
        regime_key = "scratch_gap_um"
        regime_label = "Scratch Wound Gap (um)"

    extra_fields_raw = getattr(source_obj, "extra_fields", None)
    extra_fields = dict(extra_fields_raw) if isinstance(extra_fields_raw, Mapping) else {}
    field_kind = str(
        extra_fields.get("field_kind")
        or ("voltage" if backend == "cardiac_bocf" else "oxygen")
    )

    ts_compact: List[Dict[str, Any]] = []
    for idx_row, row in enumerate(timeseries):
        ts_compact.append(
            {
                "step": int(row.get("step", idx_row)),
                "t": round(float(row.get("t", idx_row * 0.25)), 5),
                "n_active": int(row.get("n_active", 0)),
                "M_alive": round(float(row.get("M_alive", 0.0)), 6),
                "M_necr": round(float(row.get("M_necr", 0.0)), 6),
                "c_min": round(float(row.get("c_min", 0.0)), 6),
                "c_max": round(float(row.get("c_max", 0.0)), 6),
                "p_max": round(float(row.get("p_max", 0.0)), 6),
                "R_cons": float(row.get("R_cons", 0.0)),
                "D_OOD": round(float(row.get("D_OOD", 0.0)), 5),
                "z_inf_max": round(float(row.get("z_inf_max", 0.0)), 5),
                "regime": round(float(row.get(regime_key, 0.0)), 6),
            }
        )

    payload = {
        "meta": {
            "scenario_name": scenario_name,
            "description": description,
            "backend": backend,
            "checkpoint_source": checkpoint_source,
            "fast_mode": fast_mode,
            "seed": seed,
            "n_steps": len(ts_compact) or int(getattr(source_obj, "n_steps", 0)),
            "domain": domain,
            "trusted": trusted,
        },
        "physics_lock": {
            "passed": physics_lock_passed,
            "R_cons_zero": r_cons_zero,
            "M_mech_ok": m_mech_ok,
            "exp_euler_ok": exp_euler_ok,
            "zero_nan_inf": zero_nan_inf,
            "max_R_cons": max_r_cons,
            "max_D_OOD": float(invariants.get("max_D_OOD", 0.0) or 0.0),
            "max_z_inf": float(invariants.get("max_z_inf", 0.0) or 0.0),
            "B_z": float(invariants.get("B_z", 0.0) or 0.0),
        },
        "final_metrics": final_metrics,
        "events": events_applied,
        "regime_key": regime_key,
        "regime_label": regime_label,
        "timeseries": ts_compact,
        "spatial": {
            "domain_L": domain_L,
            "is_3d": is_3d_field,
            "field_kind": field_kind,
            "slice_k": slice_index,
            "total_cells": n_total,
            "displayed_cells": len(cells_payload),
            "c_grid": c_slice_list,
            "c_min": round(c_grid_min, 5),
            "c_max": round(c_grid_max, 5),
            "cells": cells_payload,
            "cell_type_names": list(_CELL_TYPE_NAMES),
            "phenotype_names": list(_PHENOTYPE_NAMES),
        },
    }
    return _sanitize_obj(payload)


def _render_html(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    lock = payload["physics_lock"]
    spatial = payload["spatial"]
    final_metrics = payload["final_metrics"]

    title_esc = html_lib.escape(str(meta["scenario_name"]))
    desc_esc = html_lib.escape(str(meta["description"] or "TAN-Cell biophysical tissue simulation report"))
    backend_esc = html_lib.escape(str(meta["backend"]))
    ckpt_esc = html_lib.escape(str(meta["checkpoint_source"]))

    badge_cls = "badge-pass" if lock["passed"] else "badge-fail"
    badge_txt = "PHYSICS-LOCK PASS" if lock["passed"] else "PHYSICS-LOCK FAIL"

    checks = [
        ("R_cons == 0.0", lock["R_cons_zero"]),
        ("M_mech >= 5", lock["M_mech_ok"]),
        ("exp_euler", lock["exp_euler_ok"]),
        ("0 NaN/Inf", lock["zero_nan_inf"]),
    ]
    checks_html = "".join(
        f'<span class="pill {"pill-ok" if ok else "pill-bad"}">'
        f'{"PASS" if ok else "FAIL"}: {html_lib.escape(label)}</span>'
        for label, ok in checks
    )

    backend = str(meta["backend"])
    is_cardiac = backend == "cardiac_bocf"

    def _fmt_num(val: Any, digits: int = 4) -> str:
        if val is None:
            return "N/A"
        if isinstance(val, int) and not isinstance(val, bool):
            return str(val)
        return f"{float(val):.{digits}f}"

    n_active_val = final_metrics.get("n_active", spatial["total_cells"])
    m_alive_val = final_metrics.get("M_alive")
    c_min_val = final_metrics.get("c_min", spatial["c_min"])
    r_eff_val = final_metrics.get("R_eff")

    if backend in ("immune_tme", "immune_tme_4type"):
        kpi_specs = [
            ("Active Cells", _fmt_num(n_active_val, 0)),
            ("Core T-Cell Infiltration", _fmt_num(final_metrics.get("core_tcell_infiltration"), 4)),
            ("Tumor Survival", _fmt_num(final_metrics.get("tumor_survival"), 4)),
            ("Effective Radius (R_eff)", _fmt_num(r_eff_val, 4)),
        ]
    elif backend == "warburg_metabolism":
        kpi_specs = [
            ("Active Cells", _fmt_num(n_active_val, 0)),
            ("Core pH (pH_core)", _fmt_num(final_metrics.get("pH_core_mean"), 3)),
            ("Core Drug (p_int_core)", _fmt_num(final_metrics.get("p_int_core_mean"), 4)),
            ("Survival Ratio", _fmt_num(final_metrics.get("survival_ratio"), 4)),
        ]
    elif is_cardiac:
        kpi_specs = [
            ("Myocardial Nodes", _fmt_num(n_active_val, 0)),
            ("APD90 (ms)", _fmt_num(final_metrics.get("apd90_ms"), 2)),
            ("EAD Amplitude", _fmt_num(final_metrics.get("ead_amplitude"), 4)),
            ("Risk Score", _fmt_num(final_metrics.get("risk_score"), 4)),
        ]
    elif backend == "million_cell_soa":
        kpi_specs = [
            ("Full-Scale Active Cells", _fmt_num(n_active_val, 0)),
            ("Alive Biomass (M_alive)", _fmt_num(m_alive_val, 2)),
            ("Core Oxygen (c_core)", _fmt_num(final_metrics.get("c_core"), 4)),
            ("Effective Radius (R_eff)", _fmt_num(r_eff_val, 4)),
        ]
    else:
        kpi_specs = [
            ("Active Cells", _fmt_num(n_active_val, 0)),
            ("Alive Biomass (M_alive)", _fmt_num(m_alive_val, 3)),
            ("Min Oxygen (c_min)", _fmt_num(c_min_val, 4)),
            ("Effective Radius (R_eff)", _fmt_num(r_eff_val, 4)),
        ]

    kpi_cards_html = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{html_lib.escape(lbl)}</div>'
        f'<div class="kpi-value">{html_lib.escape(val)}</div></div>'
        for lbl, val in kpi_specs
    )

    json_blob = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")

    if spatial["is_3d"]:
        slice_note = f"3D equatorial z-slice k={spatial['slice_k']} | XY projection"
    elif is_cardiac:
        slice_note = "2D Myocardial Voltage Field (u)"
    else:
        slice_note = "2D PDE oxygen grid"

    field_toggle_label = "2D Myocardial Voltage Field (u)" if is_cardiac else "Oxygen Heatmap"
    field_chart_title = "Electrophysiology Bounds" if is_cardiac else "Microenvironment Bounds"
    field_chart_sub = "V_O2, APD90 &amp; g_CaL" if is_cardiac else "c_min, c_max &amp; p_max"
    hover_prompt = (
        "Move pointer over myocardial canvas to inspect local voltage u and nearest node."
        if is_cardiac
        else "Move pointer over tissue canvas to inspect local oxygen and nearest cell."
    )
    stride_note = (
        f"showing {spatial['displayed_cells']} / {spatial['total_cells']} cells (deterministic stride)"
        if spatial["displayed_cells"] < spatial["total_cells"]
        else f"{spatial['total_cells']} active cells"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TAN-Cell Studio Report — {title_esc}</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #0f172a;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #10b981;
    --ok-bg: rgba(16, 185, 129, 0.14);
    --bad: #f43f5e;
    --bad-bg: rgba(244, 63, 94, 0.14);
    --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .header {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }}
  .title-block h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; letter-spacing: -0.01em; }}
  .title-block p {{ margin: 0; color: var(--muted); font-size: 0.92rem; max-width: 780px; }}
  .meta-row {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.82rem; color: var(--muted); }}
  .meta-chip {{ background: var(--panel-alt); border: 1px solid var(--border); padding: 3px 9px; border-radius: 6px; }}
  .lock-box {{ display: flex; flex-direction: column; align-items: flex-end; gap: 8px; }}
  .badge {{
    padding: 7px 14px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 0.86rem;
    letter-spacing: 0.04em;
  }}
  .badge-pass {{ background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(16, 185, 129, 0.45); }}
  .badge-fail {{ background: var(--bad-bg); color: var(--bad); border: 1px solid rgba(244, 63, 94, 0.45); }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }}
  .pill {{ font-size: 0.75rem; padding: 2px 8px; border-radius: 999px; font-weight: 600; }}
  .pill-ok {{ background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(16, 185, 129, 0.3); }}
  .pill-bad {{ background: var(--bad-bg); color: var(--bad); border: 1px solid rgba(244, 63, 94, 0.3); }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
  }}
  .kpi-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-value {{ font-size: 1.32rem; font-weight: 700; margin-top: 4px; color: var(--text); }}

  .main-grid {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 20px;
  }}
  @media (max-width: 980px) {{
    .main-grid {{ grid-template-columns: 1fr; }}
    .lock-box {{ align-items: flex-start; }}
    .pills {{ justify-content: flex-start; }}
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .card-title {{ font-size: 1rem; font-weight: 600; margin: 0; }}
  .card-sub {{ font-size: 0.8rem; color: var(--muted); }}

  .charts-col {{ display: flex; flex-direction: column; gap: 14px; }}
  .chart-wrap {{
    position: relative;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }}
  .chart-title {{ font-size: 0.84rem; font-weight: 600; margin: 0 0 6px 0; color: var(--text); display: flex; justify-content: space-between; }}
  .chart-svg {{ width: 100%; height: 185px; display: block; }}

  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 0.84rem; }}
  .controls label {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }}
  .controls select {{
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 0.82rem;
  }}
  .canvas-box {{
    position: relative;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }}
  #tissue-canvas {{
    width: 100%;
    max-width: 520px;
    aspect-ratio: 1 / 1;
    border-radius: 6px;
    background: #060b16;
    cursor: crosshair;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.8rem;
    color: var(--muted);
    align-items: center;
  }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
  .cbar-wrap {{ display: inline-flex; align-items: center; gap: 6px; margin-left: auto; }}
  .cbar {{ width: 96px; height: 10px; border-radius: 4px; background: linear-gradient(90deg, #0b1e3b, #1d4ed8, #06b6d4, #fde047); border: 1px solid var(--border); }}
  .hover-readout {{
    font-size: 0.79rem;
    color: var(--muted);
    min-height: 1.3em;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .tooltip {{
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.96);
    border: 1px solid #334155;
    color: var(--text);
    padding: 7px 10px;
    border-radius: 6px;
    font-size: 0.76rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    z-index: 50;
    display: none;
    white-space: pre;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
  }}
</style>
</head>
<body>
<div class="container">
  <header class="header">
    <div class="title-block">
      <h1>{title_esc}</h1>
      <p>{desc_esc}</p>
      <div class="meta-row">
        <span class="meta-chip">Backend: <strong>{backend_esc}</strong></span>
        <span class="meta-chip">Checkpoint: <strong>{ckpt_esc}</strong></span>
        <span class="meta-chip">Domain L: <strong>{html_lib.escape(str(meta["domain"].get("L", 1.0)))}</strong></span>
        <span class="meta-chip">Seed: <strong>{meta["seed"]}</strong></span>
        <span class="meta-chip">Mode: <strong>{"fast" if meta["fast_mode"] else "full"}</strong></span>
      </div>
    </div>
    <div class="lock-box">
      <div class="badge {badge_cls}">{badge_txt}</div>
      <div class="pills">{checks_html}</div>
    </div>
  </header>

  <section class="kpi-grid">
    {kpi_cards_html}
    <div class="kpi-card"><div class="kpi-label">Max R_cons</div><div class="kpi-value">{lock["max_R_cons"]:.2e}</div></div>
    <div class="kpi-card"><div class="kpi-label">Trust Monitor</div><div class="kpi-value">{"TRUSTED" if meta["trusted"] else "FLAGGED"}</div></div>
  </section>

  <div class="main-grid">
    <section class="card">
      <div class="card-head">
        <h2 class="card-title">Macroscopic Rollout Time-Series</h2>
        <span class="card-sub">Hover charts for step values; dashed lines mark scheduled events</span>
      </div>
      <div class="charts-col">
        <div class="chart-wrap">
          <div class="chart-title"><span>Biomass Evolution</span><span class="card-sub">M_alive vs M_necr</span></div>
          <svg id="svg-biomass" class="chart-svg" viewBox="0 0 640 190" preserveAspectRatio="none"></svg>
        </div>
        <div class="chart-wrap">
          <div class="chart-title"><span>{field_chart_title}</span><span class="card-sub">{field_chart_sub}</span></div>
          <svg id="svg-oxygen" class="chart-svg" viewBox="0 0 640 190" preserveAspectRatio="none"></svg>
        </div>
        <div class="chart-wrap">
          <div class="chart-title"><span>Conservation &amp; Regime Metric</span><span id="regime-sub" class="card-sub">R_cons &amp; Regime</span></div>
          <svg id="svg-regime" class="chart-svg" viewBox="0 0 640 190" preserveAspectRatio="none"></svg>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2 class="card-title">Spatial Tissue Snapshot Viewer</h2>
        <span class="card-sub">{html_lib.escape(slice_note)} ({html_lib.escape(stride_note)})</span>
      </div>
      <div class="controls">
        <label><input type="checkbox" id="toggle-oxygen" checked> {html_lib.escape(field_toggle_label)}</label>
        <label><input type="checkbox" id="toggle-cells" checked> Cell Layer</label>
        <label>Color by:
          <select id="color-mode">
            <option value="auto">Auto (Type / Phenotype)</option>
            <option value="phenotype">Phenotype</option>
            <option value="cell_type">Cell Type</option>
          </select>
        </label>
      </div>
      <div class="canvas-box">
        <canvas id="tissue-canvas" width="520" height="520"></canvas>
      </div>
      <div id="spatial-legend" class="legend"></div>
      <div id="hover-readout" class="hover-readout">{html_lib.escape(hover_prompt)}</div>
    </section>
  </div>
</div>

<div id="chart-tooltip" class="tooltip"></div>

<script id="report-data" type="application/json">{json_blob}</script>
<script>
(function() {{
  const data = JSON.parse(document.getElementById("report-data").textContent);
  const ts = data.timeseries || [];
  const events = data.events || [];
  const spatial = data.spatial || {{}};
  const tooltip = document.getElementById("chart-tooltip");
  document.getElementById("regime-sub").textContent = "R_cons & " + (data.regime_label || "Regime");

  const PHENO_COLORS = ["#22c55e", "#38bdf8", "#ef4444"];
  const TYPE_COLORS = ["#f97316", "#22d3ee", "#a855f7", "#94a3b8"];

  function drawLineChart(svgId, seriesDefs) {{
    const svg = document.getElementById(svgId);
    const ns = svg.namespaceURI;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const W = 640, H = 190, padL = 52, padR = 16, padT = 14, padB = 26;
    const pw = W - padL - padR, ph = H - padT - padB;

    function mk(tag, attrs) {{
      const el = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs || {{}})) el.setAttribute(k, String(v));
      return el;
    }}

    if (!ts.length) {{
      const txt = mk("text", {{ x: W / 2, y: H / 2, fill: "#94a3b8", "text-anchor": "middle", "font-size": 13 }});
      txt.textContent = "No time-series records";
      svg.appendChild(txt);
      return;
    }}

    const xVals = ts.map(r => r.t);
    const xMin = Math.min(...xVals), xMax = Math.max(...xVals);
    const xSpan = Math.max(xMax - xMin, 1e-9);

    let yMin = Infinity, yMax = -Infinity;
    for (const s of seriesDefs) {{
      for (const r of ts) {{
        const v = Number(r[s.key] || 0);
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }}
    }}
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {{ yMin = 0; yMax = 1; }}
    if (Math.abs(yMax - yMin) < 1e-12) {{
      yMin = yMin === 0 ? 0 : yMin * 0.9;
      yMax = yMax === 0 ? 1e-6 : yMax * 1.1;
    }} else {{
      const pad = 0.08 * (yMax - yMin);
      yMin = Math.max(0, yMin - pad);
      yMax = yMax + pad;
    }}

    const xToPx = x => padL + ((x - xMin) / xSpan) * pw;
    const yToPx = y => padT + ph - ((y - yMin) / (yMax - yMin)) * ph;

    // Gridlines
    for (let g = 0; g <= 3; g++) {{
      const frac = g / 3;
      const yVal = yMin + frac * (yMax - yMin);
      const yy = yToPx(yVal);
      svg.appendChild(mk("line", {{ x1: padL, y1: yy, x2: W - padR, y2: yy, stroke: "#1e293b", "stroke-width": 1 }}));
      const lbl = mk("text", {{ x: padL - 6, y: yy + 3, fill: "#94a3b8", "text-anchor": "end", "font-size": 10 }});
      lbl.textContent = Math.abs(yVal) > 0 && Math.abs(yVal) < 1e-3 ? yVal.toExponential(1) : yVal.toFixed(2);
      svg.appendChild(lbl);
    }}

    // Axes
    svg.appendChild(mk("line", {{ x1: padL, y1: padT, x2: padL, y2: H - padB, stroke: "#334155", "stroke-width": 1 }}));
    svg.appendChild(mk("line", {{ x1: padL, y1: H - padB, x2: W - padR, y2: H - padB, stroke: "#334155", "stroke-width": 1 }}));

    // X-axis ticks
    const tStartLbl = mk("text", {{ x: padL, y: H - 8, fill: "#94a3b8", "font-size": 10 }});
    tStartLbl.textContent = "t=" + xMin.toFixed(2);
    svg.appendChild(tStartLbl);
    const tEndLbl = mk("text", {{ x: W - padR, y: H - 8, fill: "#94a3b8", "text-anchor": "end", "font-size": 10 }});
    tEndLbl.textContent = "t=" + xMax.toFixed(2);
    svg.appendChild(tEndLbl);

    // Event markers
    for (const ev of events) {{
      const stepIdx = Number(ev.scaled_step ?? ev.step ?? -1);
      const match = ts.find(r => r.step === stepIdx);
      if (match) {{
        const ex = xToPx(match.t);
        svg.appendChild(mk("line", {{
          x1: ex, y1: padT, x2: ex, y2: H - padB,
          stroke: "#f59e0b", "stroke-width": 1.2, "stroke-dasharray": "4,3", opacity: 0.85
        }}));
      }}
    }}

    // Series paths & legend
    let lx = padL + 8;
    for (const s of seriesDefs) {{
      let dStr = "";
      ts.forEach((r, idx) => {{
        const px = xToPx(r.t).toFixed(2);
        const py = yToPx(Number(r[s.key] || 0)).toFixed(2);
        dStr += (idx === 0 ? "M" : "L") + px + "," + py;
      }});
      svg.appendChild(mk("path", {{
        d: dStr, fill: "none", stroke: s.color, "stroke-width": 2,
        "stroke-dasharray": s.dash || "none"
      }}));
      svg.appendChild(mk("rect", {{ x: lx, y: padT + 2, width: 10, height: 3, fill: s.color }}));
      const leg = mk("text", {{ x: lx + 14, y: padT + 7, fill: "#cbd5e1", "font-size": 10 }});
      leg.textContent = s.label;
      svg.appendChild(leg);
      lx += Math.max(82, s.label.length * 6.5 + 26);
    }}

    // Hover cursor & overlay
    const cursorLine = mk("line", {{
      x1: padL, y1: padT, x2: padL, y2: H - padB,
      stroke: "#94a3b8", "stroke-width": 1, opacity: 0
    }});
    svg.appendChild(cursorLine);

    const overlay = mk("rect", {{ x: padL, y: padT, width: pw, height: ph, fill: "transparent" }});
    overlay.addEventListener("mousemove", (evt) => {{
      const rect = svg.getBoundingClientRect();
      const relX = ((evt.clientX - rect.left) / Math.max(rect.width, 1)) * W;
      const tEst = xMin + Math.max(0, Math.min(1, (relX - padL) / pw)) * xSpan;
      let best = ts[0], bestDist = Infinity;
      for (const r of ts) {{
        const dist = Math.abs(r.t - tEst);
        if (dist < bestDist) {{ bestDist = dist; best = r; }}
      }}
      const cx = xToPx(best.t);
      cursorLine.setAttribute("x1", cx);
      cursorLine.setAttribute("x2", cx);
      cursorLine.setAttribute("opacity", "0.85");
      const lines = [`step=${{best.step}}  t=${{best.t.toFixed(2)}}  n_active=${{best.n_active}}`];
      for (const s of seriesDefs) {{
        const val = Number(best[s.key] || 0);
        const f = Math.abs(val) > 0 && Math.abs(val) < 1e-3 ? val.toExponential(2) : val.toFixed(4);
        lines.push(`${{s.label}}: ${{f}}`);
      }}
      tooltip.textContent = lines.join("\\n");
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(window.innerWidth - 230, evt.clientX + 14) + "px";
      tooltip.style.top = Math.max(8, evt.clientY - 24) + "px";
    }});
    overlay.addEventListener("mouseleave", () => {{
      cursorLine.setAttribute("opacity", "0");
      tooltip.style.display = "none";
    }});
    svg.appendChild(overlay);
  }}

  drawLineChart("svg-biomass", [
    {{ key: "M_alive", label: "M_alive", color: "#22c55e" }},
    {{ key: "M_necr", label: "M_necr", color: "#ef4444" }}
  ]);
  drawLineChart("svg-oxygen", [
    {{ key: "c_min", label: "c_min", color: "#38bdf8" }},
    {{ key: "c_max", label: "c_max", color: "#a5f3fc", dash: "4,3" }},
    {{ key: "p_max", label: "p_max", color: "#f59e0b" }}
  ]);
  drawLineChart("svg-regime", [
    {{ key: "R_cons", label: "R_cons", color: "#10b981" }},
    {{ key: "regime", label: data.regime_key || "R_eff", color: "#c084fc" }}
  ]);

  // Spatial Tissue Canvas Viewer
  const canvas = document.getElementById("tissue-canvas");
  const ctx = canvas.getContext("2d");
  const toggleOx = document.getElementById("toggle-oxygen");
  const toggleCells = document.getElementById("toggle-cells");
  const colorModeSel = document.getElementById("color-mode");
  const legendEl = document.getElementById("spatial-legend");
  const readoutEl = document.getElementById("hover-readout");

  function colorFromOxygen(val, cMin, cMax) {{
    const span = Math.max(cMax - cMin, 1e-6);
    const t = Math.max(0, Math.min(1, (val - cMin) / span));
    // Navy -> Royal Blue -> Cyan -> Warm Yellow
    const stops = [
      [11, 30, 59],
      [29, 78, 216],
      [6, 182, 212],
      [253, 224, 71]
    ];
    const scaled = t * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - idx;
    const r = Math.round(stops[idx][0] + f * (stops[idx + 1][0] - stops[idx][0]));
    const g = Math.round(stops[idx][1] + f * (stops[idx + 1][1] - stops[idx][1]));
    const b = Math.round(stops[idx][2] + f * (stops[idx + 1][2] - stops[idx][2]));
    return `rgb(${{r}},${{g}},${{b}})`;
  }}

  function resolveColorMode() {{
    const mode = colorModeSel.value;
    if (mode !== "auto") return mode;
    return (data.meta.backend === "immune_tme_4type" || data.meta.backend === "immune_tme") ? "cell_type" : "phenotype";
  }}

  function updateLegend() {{
    const mode = resolveColorMode();
    const names = mode === "cell_type" ? (spatial.cell_type_names || []) : (spatial.phenotype_names || []);
    const colors = mode === "cell_type" ? TYPE_COLORS : PHENO_COLORS;
    const fieldSym = (data.meta.backend === "cardiac_bocf" || spatial.field_kind === "voltage") ? "u" : "c";
    let html = names.map((nm, i) =>
      `<span class="legend-item"><span class="swatch" style="background:${{colors[i % colors.length]}}"></span>${{nm}}</span>`
    ).join("");
    html += `<span class="cbar-wrap"><span>${{fieldSym}}=${{Number(spatial.c_min || 0).toFixed(2)}}</span><span class="cbar"></span><span>${{Number(spatial.c_max || 1).toFixed(2)}}</span></span>`;
    legendEl.innerHTML = html;
  }}

  function renderSpatial() {{
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = "#060b16";
    ctx.fillRect(0, 0, W, H);

    const L = Number(spatial.domain_L || 1.0);
    const cGrid = spatial.c_grid || [];
    const gx = cGrid.length;
    const gy = gx ? cGrid[0].length : 0;

    if (toggleOx.checked && gx > 0 && gy > 0) {{
      const cellW = W / gx;
      const cellH = H / gy;
      const cMin = Number(spatial.c_min ?? 0);
      const cMax = Number(spatial.c_max ?? 1);
      for (let i = 0; i < gx; i++) {{
        for (let j = 0; j < gy; j++) {{
          ctx.fillStyle = colorFromOxygen(cGrid[i][j], cMin, cMax);
          ctx.fillRect(i * cellW, H - (j + 1) * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }}
      }}
    }}

    // Subtle domain crosshair
    ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H);
    ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2);
    ctx.stroke();

    if (toggleCells.checked) {{
      const mode = resolveColorMode();
      const colors = mode === "cell_type" ? TYPE_COLORS : PHENO_COLORS;
      const cells = spatial.cells || [];
      const radius = cells.length > 1200 ? 2.4 : 3.4;
      for (const c of cells) {{
        const px = ((c.x + L) / (2 * L)) * W;
        const py = (1.0 - (c.y + L) / (2 * L)) * H;
        const key = mode === "cell_type" ? c.t : c.p;
        ctx.fillStyle = colors[key % colors.length];
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "rgba(15, 23, 42, 0.65)";
        ctx.lineWidth = 0.7;
        ctx.stroke();
      }}
    }}
    updateLegend();
  }}

  canvas.addEventListener("mousemove", (evt) => {{
    const rect = canvas.getBoundingClientRect();
    const u = (evt.clientX - rect.left) / Math.max(rect.width, 1);
    const v = 1.0 - (evt.clientY - rect.top) / Math.max(rect.height, 1);
    const L = Number(spatial.domain_L || 1.0);
    const x = -L + 2 * L * Math.max(0, Math.min(1, u));
    const y = -L + 2 * L * Math.max(0, Math.min(1, v));

    const cGrid = spatial.c_grid || [];
    let cStr = "N/A";
    if (cGrid.length > 0 && cGrid[0].length > 0) {{
      const gi = Math.max(0, Math.min(cGrid.length - 1, Math.round(u * (cGrid.length - 1))));
      const gj = Math.max(0, Math.min(cGrid[0].length - 1, Math.round(v * (cGrid[0].length - 1))));
      cStr = Number(cGrid[gi][gj]).toFixed(4);
    }}

    let nearest = null, bestD2 = Infinity;
    for (const c of (spatial.cells || [])) {{
      const dx = c.x - x, dy = c.y - y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {{ bestD2 = d2; nearest = c; }}
    }}
    let cellStr = "no cell nearby";
    if (nearest && Math.sqrt(bestD2) <= 0.12 * L) {{
      const tName = (spatial.cell_type_names || [])[nearest.t] || ("type " + nearest.t);
      const pName = (spatial.phenotype_names || [])[nearest.p] || ("pheno " + nearest.p);
      cellStr = `${{tName}} (${{pName}}) w=${{nearest.w.toFixed(3)}} d=${{nearest.d.toFixed(3)}} V_max=${{nearest.v.toFixed(4)}}`;
    }}
    const fieldSym = (data.meta.backend === "cardiac_bocf" || spatial.field_kind === "voltage") ? "u" : "c";
    readoutEl.textContent = `x=${{x.toFixed(3)}}, y=${{y.toFixed(3)}} | ${{fieldSym}}=${{cStr}} | ${{cellStr}}`;
  }});

  toggleOx.addEventListener("change", renderSpatial);
  toggleCells.addEventListener("change", renderSpatial);
  colorModeSel.addEventListener("change", renderSpatial);
  renderSpatial();
}})();
</script>
</body>
</html>
"""
    return html_doc


def export_html_report(
    source: Any,
    output_html_path: Union[str, Path, None] = None,
) -> Path:
    """Generate a self-contained zero-CDN interactive HTML report from a RunResult or output directory."""
    data, out_path = _load_report_inputs(source, output_html_path)
    payload = _build_report_payload(data)
    html_text = _render_html(payload)
    html_text = _sanitize_text(html_text, strip_username=False)

    if "http://" in html_text.lower() or "https://" in html_text.lower():
        raise AssertionError("HTML report sanitization failed: external URL scheme detected.")
    if _ABS_WIN_PATH_RE.search(html_text):
        raise AssertionError("HTML report sanitization failed: absolute Windows path detected.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8", newline="\n")
    return out_path


def export_run_vtk(
    result: Any,
    output_dir: Union[str, Path],
    *,
    config: Any = None,
) -> List[str]:
    """Export backend-aware ParaView Legacy ASCII VTK files for a RunResult."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = str(getattr(result, "backend", getattr(config, "backend", "2d_m3")))
    extra_raw = getattr(result, "extra_fields", None)
    extra = dict(extra_raw) if isinstance(extra_raw, Mapping) else {}
    exported: List[str] = []

    export_cells_vtk(out_dir / "cells.vtk", result.final_coords_3d, result.final_point_scalars)
    exported.append("cells.vtk")

    if backend == "cardiac_bocf":
        v_grid = extra.get("voltage_grid", result.final_c_grid)
        export_field_vtk(out_dir / "voltage_field.vtk", v_grid, result.domain_L, "voltage")
        exported.append("voltage_field.vtk")
        return exported

    export_field_vtk(out_dir / "oxygen_field.vtk", result.final_c_grid, result.domain_L, "oxygen")
    exported.append("oxygen_field.vtk")

    p_raw = getattr(result, "final_p_grid", None)
    p_arr = np.asarray(p_raw) if p_raw is not None else None
    ts_list = getattr(result, "timeseries", None) or []
    p_ext_last = float(ts_list[-1].get("p_ext", 0.0)) if ts_list else 0.0
    p_ext_cfg = float(getattr(config, "p_ext", 0.0)) if config is not None else 0.0

    if backend in ("immune_tme_4type", "immune_tme"):
        chem_grid = extra.get("chemokine_grid", p_arr)
        if chem_grid is not None:
            export_field_vtk(out_dir / "chemokine_field.vtk", chem_grid, result.domain_L, "chemokine")
            exported.append("chemokine_field.vtk")
    elif backend == "warburg_metabolism":
        ph_grid = extra.get("ph_grid")
        glucose_grid = extra.get("glucose_grid")
        if ph_grid is not None:
            export_field_vtk(out_dir / "ph_field.vtk", ph_grid, result.domain_L, "pH_e")
            exported.append("ph_field.vtk")
        if glucose_grid is not None:
            export_field_vtk(out_dir / "glucose_field.vtk", glucose_grid, result.domain_L, "glucose")
            exported.append("glucose_field.vtk")
        mp = getattr(config, "metabolism_params", {}) if config is not None else {}
        mp_dose = float(mp.get("drug_dose", 0.0)) if isinstance(mp, Mapping) else 0.0
        has_drug = (p_arr is not None) and (
            np.any(p_arr > 0.0) or p_ext_last > 0.0 or p_ext_cfg > 0.0 or mp_dose > 0.0
        )
        if has_drug and p_arr is not None:
            export_field_vtk(out_dir / "drug_field.vtk", p_arr, result.domain_L, "drug")
            exported.append("drug_field.vtk")
    elif backend == "million_cell_soa":
        sp_soa = getattr(config, "soa_params", {}) if config is not None else {}
        soa_dose = float(sp_soa.get("drug_dose", 0.0)) if isinstance(sp_soa, Mapping) else 0.0
        has_drug = (p_arr is not None) and (
            np.any(p_arr > 0.0) or p_ext_last > 0.0 or p_ext_cfg > 0.0 or soa_dose > 0.0
        )
        if has_drug and p_arr is not None:
            export_field_vtk(out_dir / "drug_field.vtk", p_arr, result.domain_L, "drug")
            exported.append("drug_field.vtk")
    else:
        if p_arr is not None and np.any(p_arr > 0.0):
            export_field_vtk(out_dir / "drug_field.vtk", p_arr, result.domain_L, "drug")
            exported.append("drug_field.vtk")

    return exported


__all__ = [
    "export_cells_vtk",
    "export_field_vtk",
    "export_html_report",
    "export_run_vtk",
]
