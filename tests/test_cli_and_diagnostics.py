"""Black-box tests for the `tan-tissue` CLI subcommands (`info`, `verify`, `bench`, `demo`,
`studio`, `weblab`) and top-level package diagnostics exports.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import warnings

from PIL import Image
import pytest

import tan_tissue
from tan_tissue import cli
from tan_tissue.trust_diagnostics import TriModalTrustMonitor, TrustReport


LEAN4_MODULES = (
    "Expressivity.lean",
    "MoriZwanzig.lean",
    "PDESolver.lean",
    "DynamicsStability.lean",
    "Identifiability.lean",
    "AntiRewardHacking.lean",
    "CoupledAndScaling.lean",
    "BiologicalControlAnd3D.lean",
    "NumericalRefinement.lean",
    "MetabolismAndPK.lean",
    "ECMVascular.lean",
    "CardiacElectroMechanics.lean",
    "LiverPBPKAndMultiorgan.lean",
    "FMDistillationAndActiveLearning.lean",
    "MillionCellAndClinicalDigitalTwin.lean",
    "EvolutionaryAdaptiveTherapy.lean",
    "OrganoidMorphogenesisAndSpatialPatterns.lean",
    "AllTheorems.lean",
)


def test_public_package_exports():
    assert hasattr(tan_tissue, "__version__")
    assert hasattr(tan_tissue, "SimConfig")
    assert hasattr(tan_tissue, "M3TANCell")
    assert hasattr(tan_tissue, "HardDiscreteSimulator")
    assert hasattr(tan_tissue, "SoftTissueSimulator")
    assert hasattr(tan_tissue, "TriModalTrustMonitor")
    assert hasattr(tan_tissue, "TrustReport")
    assert tan_tissue.TriModalTrustMonitor is TriModalTrustMonitor
    assert tan_tissue.TrustReport is TrustReport


def test_cli_info(capsys):
    rc = cli.main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "578" in out
    assert "=== Turnkey Studio SDK & Offline Web Lab ===" in out
    assert "studio_sdk" in out
    assert "web_lab/index.html" in out
    assert "demo_web/index.html" in out
    for mod_name in LEAN4_MODULES:
        assert mod_name in out, f"Missing Lean 4 module {mod_name!r} in `tan-tissue info` output"


def _assert_no_abs_path_or_pii_leak(text: str, extra_forbidden: tuple[str, ...] = ()) -> None:
    win_drive_re = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\]")
    unix_home_re = re.compile(r"/(?:" + "Us" + "ers|ho" + r"me)/[^\s\"'`<>|]+")
    assert not win_drive_re.search(text), f"Drive-letter path leaked in output:\n{text}"
    assert not unix_home_re.search(text), f"Unix home path leaked in output:\n{text}"
    for token in extra_forbidden:
        if token:
            assert token not in text, f"Forbidden path token {token!r} leaked in output"
    generic_names = {"runner", "root", "ubuntu", "user", "admin", "administrator"}
    for env_key in ("USERNAME", "USER"):
        uname = os.environ.get(env_key, "").strip()
        if len(uname) >= 2 and uname.lower() not in generic_names:
            assert uname not in text, f"OS username leaked in output"


def test_cli_info_detects_mock_live_olean(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.delenv("TAN_LEAN_OLEAN_DIR", raising=False)
    monkeypatch.delenv("MATH_LAB_ROOT", raising=False)

    mock_formal = tmp_path / "formal_lean4"
    mock_formal.mkdir()
    (mock_formal / "Expressivity.lean").write_text("namespace TANTissue.Expressivity\n", encoding="utf-8")
    (mock_formal / "MetabolismAndPK.lean").write_text("namespace TANTissue.MetabolismAndPK\n", encoding="utf-8")
    (mock_formal / "ECMVascular.lean").write_text("namespace TANTissue.ECMVascular\n", encoding="utf-8")
    olean_dir = mock_formal / ".lake" / "build" / "lib" / "lean" / "TANTissue"
    olean_dir.mkdir(parents=True)
    olean_file = olean_dir / "Expressivity.olean"
    olean_file.write_bytes(b"\x00" * 2048)

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["info"])
    assert rc == 0
    captured = capsys.readouterr()
    out = captured.out

    assert "578" in out
    assert "studio_sdk" in out
    assert "web_lab/index.html" in out
    assert "available" in out

    expr_lines = [ln for ln in out.splitlines() if "Expressivity.lean" in ln]
    assert len(expr_lines) == 1
    assert "KERNEL-VERIFIED" in expr_lines[0]
    assert ".olean live" in expr_lines[0]

    metab_lines = [ln for ln in out.splitlines() if "MetabolismAndPK.lean" in ln]
    assert len(metab_lines) == 1
    assert "SOURCE PRESENT (static clean)" in metab_lines[0]

    ecm_lines = [ln for ln in out.splitlines() if "ECMVascular.lean" in ln]
    assert len(ecm_lines) == 1
    assert "SOURCE PRESENT (static clean)" in ecm_lines[0]

    _assert_no_abs_path_or_pii_leak(
        out + captured.err,
        extra_forbidden=(str(tmp_path), str(tmp_path.resolve()), str(olean_file)),
    )

    # Also verify TAN_LEAN_OLEAN_DIR override detection without leaking the env path
    env_olean_dir = tmp_path / "env_olean_cache"
    env_olean_dir.mkdir()
    (env_olean_dir / "MoriZwanzig.olean").write_bytes(b"\x01" * 2048)
    monkeypatch.setenv("TAN_LEAN_OLEAN_DIR", str(env_olean_dir))

    rc2 = cli.main(["info"])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    mz_lines = [ln for ln in captured2.out.splitlines() if "MoriZwanzig.lean" in ln]
    assert len(mz_lines) == 1
    assert ".olean live" in mz_lines[0]
    _assert_no_abs_path_or_pii_leak(
        captured2.out + captured2.err,
        extra_forbidden=(str(tmp_path), str(env_olean_dir)),
    )


def test_cli_studio_and_weblab_subcommands(capsys):
    rc_studio = cli.main(["studio"])
    assert rc_studio == 0
    out_studio = capsys.readouterr().out
    assert "studio_sdk" in out_studio
    assert "spheroid_3d_compact" in out_studio

    rc_presets = cli.main(["studio", "list-presets"])
    assert rc_presets == 0
    out_presets = capsys.readouterr().out
    assert "spheroid_2d_healing" in out_presets
    assert "spheroid_3d_compact" in out_presets

    rc_help = cli.main(["studio", "--help"])
    assert rc_help == 0
    out_help = capsys.readouterr().out
    assert "list-presets" in out_help
    assert "doctor" in out_help

    rc_weblab = cli.main(["weblab"])
    assert rc_weblab == 0
    out_weblab = capsys.readouterr().out
    assert "web_lab/index.html" in out_weblab
    assert "Mode 1" in out_weblab
    assert "Mode 2" in out_weblab
    assert "Mode 3" in out_weblab

    rc_weblab_v1 = cli.main(["weblab", "--mode", "v1"])
    assert rc_weblab_v1 == 0
    out_weblab_v1 = capsys.readouterr().out
    assert "demo_web/index.html" in out_weblab_v1

    rc_bad_port = cli.main(["weblab", "--serve", "--port", "0"])
    assert rc_bad_port == 2
    err_bad_port = capsys.readouterr().err
    assert "port" in err_bad_port.lower()


def test_cli_verify(capsys):
    rc = cli.main(["verify"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[PASS]" in out
    assert "[FAIL]" not in out


def test_cli_bench_multi_and_single_scale_no_rank_warning(capsys):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc_multi = cli.main(["bench", "--scales", "200", "400", "--steps", "2"])
        out_multi = capsys.readouterr().out

        rc_single = cli.main(["bench", "--scales", "200", "--steps", "2"])
        out_single = capsys.readouterr().out

    assert rc_multi == 0
    assert rc_single == 0

    rank_warnings = [w for w in caught if "RankWarning" in w.category.__name__ or "polyfit" in str(w.message).lower()]
    assert not rank_warnings, f"Unexpected RankWarning during single/multi bench: {rank_warnings}"

    for text in (out_multi, out_single):
        assert "RTX 4090" in text
        assert "A100" in text

    assert "N/A" in out_single


def test_cli_bench_invalid_args():
    for bad_argv in (["bench", "--scales", "0", "--steps", "2"], ["bench", "--scales", "200", "--steps", "0"]):
        try:
            rc = cli.main(bad_argv)
        except (ValueError, SystemExit) as exc:
            if isinstance(exc, SystemExit):
                assert exc.code != 0
        else:
            assert rc != 0


def test_cli_demo_quick_creates_valid_gif_and_png(tmp_path: Path, monkeypatch, capsys):
    # Run from an unrelated working directory to confirm checkpoint resolution / fallback is cwd-safe
    work_cwd = tmp_path / "unrelated_cwd"
    work_cwd.mkdir()
    out_dir = tmp_path / "demo_out"
    monkeypatch.chdir(work_cwd)

    rc = cli.main(["demo", "--out", str(out_dir), "--quick"])
    assert rc == 0
    _ = capsys.readouterr().out

    gif_path = out_dir / "spheroid_healing_demo.gif"
    png_path = out_dir / "hero_overview.png"
    assert gif_path.exists() and gif_path.stat().st_size > 1024
    assert png_path.exists() and png_path.stat().st_size > 1024

    with Image.open(gif_path) as im_gif:
        assert im_gif.format == "GIF"
        assert im_gif.width > 100 and im_gif.height > 100
        assert getattr(im_gif, "n_frames", 1) >= 2

    with Image.open(png_path) as im_png:
        assert im_png.format == "PNG"
        assert im_png.width > 200 and im_png.height > 200
