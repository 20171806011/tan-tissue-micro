"""Command-line interface for `studio_sdk` (`python -m studio_sdk <cmd>`)."""

from __future__ import annotations

import os

# Guard against Windows Conda MKL vs PyTorch bundled libiomp5md.dll conflict
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import getpass
import importlib
import json
import math
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_repo_paths() -> None:
    """Ensure `_REPO_ROOT / 'src'` and `_REPO_ROOT` are importable from any CWD."""
    src_dir = str(_REPO_ROOT / "src")
    if src_dir not in sys.path:
        try:
            import tan_tissue  # noqa: F401
        except ModuleNotFoundError:
            sys.path.insert(0, src_dir)

    root_dir = str(_REPO_ROOT)
    if root_dir not in sys.path:
        try:
            import immune_tme_demo  # noqa: F401
        except ModuleNotFoundError:
            sys.path.insert(0, root_dir)


_bootstrap_repo_paths()

_ABS_WIN_PATH_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|\\|/)[^\s\"'<>`,;)}\]]+")
_ABS_UNIX_HOME_RE = re.compile(r"/(?:Users|home)/[^\s\"'<>`,;)}\]]+")


def _sanitize_text(text: str) -> str:
    """Strip local usernames and absolute Windows/Unix paths from CLI output."""
    out = str(text)

    home_str = str(Path.home())
    for candidate in (home_str, home_str.replace("\\", "/"), home_str.replace("/", "\\")):
        if candidate and len(candidate) >= 3:
            out = out.replace(candidate, "~")

    repo_str = str(_REPO_ROOT)
    for candidate in (repo_str, repo_str.replace("\\", "/"), repo_str.replace("/", "\\")):
        if candidate and len(candidate) >= 3:
            out = out.replace(candidate, ".")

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

    out = _ABS_WIN_PATH_RE.sub(_replace_win_path, out)
    out = _ABS_UNIX_HOME_RE.sub(_replace_unix_home, out)

    generic_ci_names = {
        "runner", "root", "ubuntu", "user", "admin", "administrator",
        "runneradmin", "github", "actions", "ci", "docker", "vscode",
    }
    usernames = set()
    for env_key in ("USERNAME", "USER"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 2 and val.lower() not in generic_ci_names:
            usernames.add(val)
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


def _format_rel_path(path_value: str | Path) -> str:
    """Format a path safely as a relative POSIX path without personal prefixes."""
    raw = str(path_value).strip()
    if not raw:
        return "."
    p = Path(raw)
    if not p.is_absolute():
        return _sanitize_text(raw.replace("\\", "/"))

    resolved = p.resolve()
    for base in (Path.cwd().resolve(), _REPO_ROOT.resolve()):
        try:
            rel = resolved.relative_to(base)
            rel_posix = rel.as_posix()
            return "." if rel_posix == "" else _sanitize_text(rel_posix)
        except ValueError:
            continue

    return _sanitize_text(resolved.name or ".")


def _cmd_list_presets(_args: argparse.Namespace) -> int:
    from .presets import list_presets

    entries = list_presets()
    if not entries:
        print("No presets found.")
        return 0

    headers = ("NAME", "BACKEND", "FILE", "DESCRIPTION")
    rows: List[Tuple[str, str, str, str]] = [
        (
            _sanitize_text(str(e.get("name", ""))),
            _sanitize_text(str(e.get("backend", ""))),
            _sanitize_text(str(e.get("file", ""))),
            _sanitize_text(str(e.get("description", ""))),
        )
        for e in entries
    ]

    w_name = max(len(headers[0]), *(len(r[0]) for r in rows))
    w_back = max(len(headers[1]), *(len(r[1]) for r in rows))
    w_file = max(len(headers[2]), *(len(r[2]) for r in rows))

    print(f"{headers[0]:<{w_name}}  {headers[1]:<{w_back}}  {headers[2]:<{w_file}}  {headers[3]}")
    print(f"{'-' * w_name}  {'-' * w_back}  {'-' * w_file}  {'-' * len(headers[3])}")
    for name, backend, file_rel, desc in rows:
        print(f"{name:<{w_name}}  {backend:<{w_back}}  {file_rel:<{w_file}}  {desc}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from .scenario import load_scenario

    try:
        cfg = load_scenario(args.config_path)
        cfg.validate()
    except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        print(f"[INVALID] {_sanitize_text(str(exc))}", file=sys.stderr)
        return 2

    print(
        f"[VALID] name={_sanitize_text(cfg.name)} backend={cfg.backend} "
        f"init_mode={cfg.init_mode} n_steps={cfg.n_steps} "
        f"M_mech={cfg.M_mech} latent_integrator={cfg.latent_integrator} "
        f"events={len(cfg.events)}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .exporters import export_html_report, export_run_vtk
    from .presets import load_preset
    from .runner import run_scenario
    from .scenario import load_scenario

    try:
        if args.preset is not None:
            cfg = load_preset(args.preset)
        else:
            cfg = load_scenario(args.config)

        if args.n_cells is not None:
            n_cells_val = int(args.n_cells)
            if n_cells_val <= 0 or n_cells_val > 1_000_000:
                raise ValueError(f"--n-cells must be in [1, 1000000], got {n_cells_val}")
            if cfg.backend == "million_cell_soa":
                cfg.n_cells = n_cells_val
                cfg.max_cells = max(int(cfg.max_cells), n_cells_val)
                cfg.L = math.sqrt(float(n_cells_val) / 1000.0)
                cfg.init_radius = 0.57 * float(cfg.L)
            else:
                cfg.n_cells = n_cells_val

        cfg.validate()

        out_dir = Path(args.out)
        result = run_scenario(cfg, out_dir, fast_mode=bool(args.fast))

        exported_files: List[str] = []
        if args.export_vtk:
            exported_files.extend(export_run_vtk(result, out_dir, config=cfg))

        if args.export_html:
            html_path = out_dir / "report.html"
            export_html_report(result, html_path)
            exported_files.append("report.html")

    except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {_sanitize_text(str(exc))}", file=sys.stderr)
        return 2

    rel_out = _format_rel_path(out_dir)
    all_artifacts: List[str] = []
    if isinstance(getattr(result, "artifacts", None), dict):
        for fname in result.artifacts.values():
            s_name = _sanitize_text(str(fname))
            if s_name and s_name not in all_artifacts:
                all_artifacts.append(s_name)
    for fname in exported_files:
        if fname not in all_artifacts:
            all_artifacts.append(fname)

    print(
        f"[OK] scenario={_sanitize_text(result.scenario_name)} "
        f"backend={result.backend} out={rel_out} "
        f"n_steps={result.n_steps} fast_mode={result.fast_mode}"
    )
    print(
        f"     checkpoint={_sanitize_text(result.checkpoint_source)} "
        f"max_R_cons={result.max_R_cons:.3e} "
        f"trusted={result.trusted} "
        f"physics_lock_passed={result.physics_lock_passed}"
    )
    if all_artifacts:
        joined = ", ".join(
            f"{rel_out}/{a}" if rel_out != "." else a for a in all_artifacts
        )
        print(f"     artifacts={_sanitize_text(joined)}")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    _bootstrap_repo_paths()

    checks: List[Tuple[str, bool, str]] = []
    checks.append(("python", True, platform.python_version()))

    required_modules = (
        "torch",
        "numpy",
        "numba",
        "scipy",
        "tan_tissue",
        "immune_tme_demo",
        "research_phase1b_metabolism",
        "research_phase3_cardiac_bocf",
        "research_million_cell_scale.soa_m3_engine",
        "studio_sdk.backend_3d",
        "studio_sdk.multiorgan_backends",
    )

    all_required_ok = True
    for mod_name in required_modules:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "available")
            checks.append((mod_name, True, _sanitize_text(str(ver))))
        except Exception as exc:
            all_required_ok = False
            checks.append((mod_name, False, _sanitize_text(f"{type(exc).__name__}: {exc}")))

    ckpt_rel = "results/checkpoints/step1_M3_best.pt"
    ckpt_exists = (_REPO_ROOT / ckpt_rel).is_file()
    ckpt_detail = (
        f"{ckpt_rel} (found)"
        if ckpt_exists
        else f"{ckpt_rel} (missing; in_memory_calibrated_fallback available)"
    )
    checks.append(("checkpoint", True, ckpt_detail))

    w_item = max(len("COMPONENT"), *(len(c[0]) for c in checks))
    w_stat = max(len("STATUS"), 6)

    print(f"{'COMPONENT':<{w_item}}  {'STATUS':<{w_stat}}  DETAIL")
    print(f"{'-' * w_item}  {'-' * w_stat}  {'-' * 6}")
    for comp, ok, detail in checks:
        if comp == "checkpoint" and not ckpt_exists:
            status_str = "WARN"
        else:
            status_str = "OK" if ok else "FAIL"
        print(f"{comp:<{w_item}}  {status_str:<{w_stat}}  {_sanitize_text(detail)}")

    print(f"Doctor status: {'OK' if all_required_ok else 'FAIL'}")
    return 0 if all_required_ok else 1


def _cmd_sweep(args: argparse.Namespace) -> int:
    from .sweep import run_sweep

    try:
        out_dir = Path(args.out)
        summary = run_sweep(
            preset=args.preset,
            config_path=args.config,
            spec_path=args.spec,
            params=list(args.param) if args.param else None,
            out_dir=out_dir,
            fast_mode=bool(args.fast),
            export_vtk=bool(args.export_vtk),
        )
    except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {_sanitize_text(str(exc))}", file=sys.stderr)
        return 2

    rel_out = _format_rel_path(out_dir)
    opt = summary.get("optimal_point")
    opt_id = opt["run_id"] if isinstance(opt, dict) else "none"
    print(
        f"[OK] sweep={_sanitize_text(summary['sweep_name'])} "
        f"backend={summary['backend']} out={rel_out} "
        f"n_runs={summary['n_runs']} n_feasible={summary['n_feasible']} "
        f"optimal_point={_sanitize_text(opt_id)}"
    )
    print(
        f"     max_R_cons={summary['max_R_cons']:.3e} "
        f"all_physics_lock_passed={summary['all_physics_lock_passed']} "
        f"pareto_frontier={len(summary['pareto_frontier'])}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m studio_sdk",
        description="TAN-Cell Tissue Simulator SDK CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_list = subparsers.add_parser(
        "list-presets",
        help="List all built-in biophysical scenario presets",
    )
    p_list.set_defaults(func=_cmd_list_presets)

    p_val = subparsers.add_parser(
        "validate",
        help="Validate a scenario JSON or YAML configuration file",
    )
    p_val.add_argument("config_path", help="Path to scenario JSON or YAML file")
    p_val.set_defaults(func=_cmd_validate)

    p_run = subparsers.add_parser(
        "run",
        help="Run a built-in preset or custom scenario configuration",
    )
    source_group = p_run.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--preset", help="Built-in preset name")
    source_group.add_argument("--config", help="Path to custom scenario JSON or YAML file")
    p_run.add_argument(
        "--out",
        required=True,
        help="Output directory for summary.json, timeseries.csv, final_cells.csv, snapshots.npz",
    )
    p_run.add_argument(
        "--fast",
        action="store_true",
        help="Run with deterministic fast-mode scaling",
    )
    p_run.add_argument(
        "--export-vtk",
        action="store_true",
        help="Export ParaView Legacy ASCII VTK files (cells.vtk, oxygen_field.vtk, ...)",
    )
    p_run.add_argument(
        "--n-cells",
        type=int,
        default=None,
        help="Override cell count (1..1000000; scales million_cell_soa domain proportionally)",
    )
    p_run.add_argument(
        "--export-html",
        action="store_true",
        help="Export self-contained interactive report.html",
    )
    p_run.set_defaults(func=_cmd_run)

    p_sweep = subparsers.add_parser(
        "sweep",
        help="Run a declarative parameter grid sweep with Pareto optimization and HTML reporting",
    )
    sweep_src = p_sweep.add_mutually_exclusive_group(required=True)
    sweep_src.add_argument("--preset", help="Built-in preset name")
    sweep_src.add_argument("--config", help="Path to custom scenario JSON or YAML file")
    sweep_src.add_argument("--spec", help="Path to declarative sweep JSON or YAML specification file")
    p_sweep.add_argument(
        "--param",
        action="append",
        default=[],
        help="Repeatable parameter sweep override in 'key=v1,v2,...' format",
    )
    p_sweep.add_argument(
        "--out",
        required=True,
        help="Output directory for runs/, sweep_results.csv, sweep_summary.json, sweep_report.html",
    )
    p_sweep.add_argument(
        "--fast",
        action="store_true",
        help="Run each grid point with deterministic fast-mode scaling",
    )
    p_sweep.add_argument(
        "--export-vtk",
        action="store_true",
        help="Export ParaView Legacy ASCII VTK files for every grid run",
    )
    p_sweep.set_defaults(func=_cmd_sweep)

    p_doc = subparsers.add_parser(
        "doctor",
        help="Verify runtime dependencies and checkpoint availability",
    )
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
