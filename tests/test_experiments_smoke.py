"""Fast offline-safe smoke tests for Steps 1-4 experiments and Browning data loader."""

from __future__ import annotations

import json
import math
from pathlib import Path
import pandas as pd
import pytest

from tan_tissue.data_browning import load_browning_dataset
from tan_tissue.experiments.step1_ablation import run_step1_ablation
from tan_tissue.experiments.step2_generalization import run_step2_generalization
from tan_tissue.experiments.step3_wetlab import run_step3_wetlab
from tan_tissue.experiments.step4_scaling import run_step4_scaling


def _create_synthetic_browning_dir(root: Path) -> Path:
    """Create a deterministic offline synthetic CSV fixture matching Browning et al. (eLife 2021)."""
    data_dir = root / "browning_fixture"
    data_dir.mkdir(parents=True, exist_ok=True)

    conf_rows = []
    inc_rows = []

    days_983b = [3, 4, 5, 7, 10, 12, 14, 16, 18, 21]
    days_793b = [4, 5, 7, 10, 12, 14, 16, 18, 21, 24]

    for cell_line, days in [("983b", days_983b), ("793b", days_793b)]:
        for ic in (2500, 5000, 10000):
            base_r = 120.0 * math.sqrt(ic / 2500.0)
            for idx, day in enumerate(days):
                r_val = min(380.0, base_r + 16.0 * idx)
                phi_val = min(0.85, max(0.0, 0.08 * idx))
                eta_val = min(phi_val * 0.75, max(0.0, 0.05 * max(0, idx - 2)))
                for rep in range(2):
                    conf_rows.append(
                        {
                            "CellLine": cell_line,
                            "InitialCondition": ic,
                            "Day": day,
                            "R": r_val + rep * 2.0,
                            "\u03d5": phi_val,
                            "\u03b7": eta_val,
                        }
                    )

        for ic in (1250, 2500, 5000, 10000):
            base_r = 60.0 * math.sqrt(ic / 1250.0)
            for day in (1.0, 3.0, 5.0, 7.0, 10.0, 14.0, 18.0, 21.0):
                r_val = min(385.0, base_r + 11.0 * day)
                inc_rows.append(
                    {
                        "CellLine": cell_line,
                        "InitialCondition": ic,
                        "Day": day,
                        "R": r_val,
                    }
                )

    conf_df = pd.DataFrame(conf_rows)
    inc_df = pd.DataFrame(inc_rows)
    conf_df.to_csv(data_dir / "ConfocalData.csv", index=False)
    conf_df.to_csv(data_dir / "AllConfocalData.csv", index=False)
    inc_df.to_csv(data_dir / "IncucyteData.csv", index=False)
    return data_dir


def test_load_browning_dataset_synthetic_fixture(tmp_path: Path):
    data_dir = _create_synthetic_browning_dir(tmp_path)
    dataset = load_browning_dataset(data_dir=data_dir, allow_synthetic_fixture=True)
    assert isinstance(dataset, dict)
    assert "confocal" in dataset and "incucyte" in dataset

    conf = dataset["confocal"]
    assert "phi" in conf.columns and "eta" in conf.columns
    assert set(conf[conf["CellLine"] == "983b"]["Day"].unique()) == {3, 4, 5, 7, 10, 12, 14, 16, 18, 21}
    assert set(conf[conf["CellLine"] == "793b"]["Day"].unique()) == {4, 5, 7, 10, 12, 14, 16, 18, 21, 24}


def test_step1_and_step2_smoke(tmp_path: Path):
    out_dir = tmp_path / "results_12"
    res1 = run_step1_ablation(output_dir=out_dir, quick=True)
    assert isinstance(res1, dict)
    assert (out_dir / "step1_ablation.json").exists()
    assert (out_dir / "step1_ablation.csv").exists()

    parsed1 = json.loads((out_dir / "step1_ablation.json").read_text(encoding="utf-8"))
    assert isinstance(parsed1, dict)
    df1 = pd.read_csv(out_dir / "step1_ablation.csv")
    assert not df1.empty

    # Pass trained checkpoints or load from step1 output dir
    res2 = run_step2_generalization(output_dir=out_dir, quick=True, step1_results=res1)
    assert isinstance(res2, dict)
    assert (out_dir / "step2_generalization.json").exists()
    parsed2 = json.loads((out_dir / "step2_generalization.json").read_text(encoding="utf-8"))
    assert isinstance(parsed2, dict)


def test_step3_wetlab_smoke_offline(tmp_path: Path):
    data_dir = _create_synthetic_browning_dir(tmp_path)
    out_dir = tmp_path / "results_3"

    res3 = run_step3_wetlab(
        output_dir=out_dir,
        data_dir=data_dir,
        quick=True,
        allow_synthetic_fixture=True,
    )
    assert isinstance(res3, dict)
    assert (out_dir / "step3_wetlab.json").exists()
    assert (out_dir / "step3_wetlab.csv").exists()

    parsed3 = json.loads((out_dir / "step3_wetlab.json").read_text(encoding="utf-8"))
    assert isinstance(parsed3, dict)
    df3 = pd.read_csv(out_dir / "step3_wetlab.csv")
    assert not df3.empty


def test_step4_scaling_smoke(tmp_path: Path):
    out_dir = tmp_path / "results_4"
    res4 = run_step4_scaling(output_dir=out_dir, quick=True)
    assert isinstance(res4, dict)
    assert (out_dir / "step4_scaling.json").exists()

    parsed4 = json.loads((out_dir / "step4_scaling.json").read_text(encoding="utf-8"))
    assert isinstance(parsed4, dict)
    # Verify linear scaling & 1M accounting are present
    assert "scaling" in parsed4 or "benchmarks" in parsed4 or "cpu_scaling" in parsed4
    assert "accounting" in parsed4 or "accounting_1m" in parsed4
