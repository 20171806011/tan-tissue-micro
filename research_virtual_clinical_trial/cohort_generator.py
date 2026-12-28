"""Deterministic Heterogeneous 100-Patient Virtual Oncology Cohort Generator.

Generates strictly synthetic mathematical patient digital twins (PT-001..PT-100)
with biologically correlated latent phenotypes across:
  1. Tumor Immune Exclusion / CAF Stromal Barrier (`hot_immune` vs `cold_excluded`)
  2. Warburg Glycolytic Acidosis (`normo_pH` vs `acidotic_core`, pH in [6.45, 6.65])
  3. Cardiac Repolarization Reserve / hERG Susceptibility (`normal_reserve` vs `reduced_reserve`)

Zero real-world PII; zero absolute Windows/user paths in generated manifests.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import numpy as np
from scipy.special import ndtr


IMMUNE_PHENOTYPES = ("hot_immune", "cold_excluded")
ACIDOSIS_PHENOTYPES = ("normo_pH", "acidotic_core")
CARDIAC_RISK_PHENOTYPES = ("normal_reserve", "reduced_reserve")


@dataclass(frozen=True)
class VirtualPatient:
    """Strictly synthetic mathematical digital twin of an oncology patient."""

    patient_id: str
    is_synthetic: bool
    seed: int
    immune_phenotype: str
    caf_barrier_strength: float
    stromal_barrier_index: float
    baseline_tcell_infiltration: float
    chemokine_secretion_scale: float
    acidosis_phenotype: str
    warburg_acidosis_index: float
    baseline_core_pH: float
    glycolytic_flux_scale: float
    cardiac_risk_phenotype: str
    cardiac_repolarization_reserve: float
    herg_susceptibility: float
    baseline_stretch: float
    pbpk_clearance_factor: float
    tumor_growth_rate: float
    baseline_tumor_burden: float
    biomarker_stratum: str


def _canonical_stratum(
    immune_phenotype: str,
    acidosis_phenotype: str,
    cardiac_risk_phenotype: str,
) -> str:
    immune_tag = "Cold" if immune_phenotype == "cold_excluded" else "Hot"
    acid_tag = "Acidotic" if acidosis_phenotype == "acidotic_core" else "NormoPH"
    card_tag = "HighCardRisk" if cardiac_risk_phenotype == "reduced_reserve" else "NormCard"
    return f"{immune_tag}_{acid_tag}_{card_tag}"


def _pearson_corr(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return 0.0
    return float(np.corrcoef(xa, ya)[0, 1])


def generate_virtual_cohort(
    n_patients: int = 100,
    seed: int = 2026,
) -> List[VirtualPatient]:
    """Generate a deterministic heterogeneous virtual oncology cohort."""
    n = int(n_patients)
    if n < 1:
        raise ValueError(f"n_patients must be >= 1, got {n_patients!r}.")
    seed_i = int(seed)
    rng = np.random.default_rng(seed_i)

    # Biologically correlated latent scores:
    # - Warburg glycolysis / acidosis positively correlates with CAF stromal exclusion (r ~ 0.48)
    # - Systemic metabolic/cardiac frailty shows modest positive coupling (r ~ 0.18-0.22)
    corr_mat = np.array(
        [
            [1.00, 0.48, 0.18],
            [0.48, 1.00, 0.22],
            [0.18, 0.22, 1.00],
        ],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(corr_mat)
    z_latent = rng.standard_normal((n, 3)) @ chol.T
    u_latent = ndtr(z_latent)  # correlated uniforms in (0, 1)

    patients: List[VirtualPatient] = []
    for idx in range(n):
        pid = f"PT-{idx + 1:03d}"
        p_seed = seed_i * 1009 + idx + 1

        u_imm = float(u_latent[idx, 0])
        u_acid = float(u_latent[idx, 1])
        u_card = float(u_latent[idx, 2])

        # 1. Immune exclusion / stromal barrier phenotype
        if u_imm >= 0.45:
            immune_phen = "cold_excluded"
            sev_imm = (u_imm - 0.45) / 0.55
            sev_imm_j = float(np.clip(sev_imm + rng.normal(0.0, 0.08), 0.0, 1.0))
            caf_barrier = 26.0 + 34.0 * sev_imm_j
            stromal_idx = 0.66 + 0.31 * sev_imm_j
            base_tcell = 0.26 - 0.17 * sev_imm_j
            chemokine_scale = 0.68 - 0.30 * sev_imm_j
        else:
            immune_phen = "hot_immune"
            sev_hot = (0.45 - u_imm) / 0.45
            sev_hot_j = float(np.clip(sev_hot + rng.normal(0.0, 0.08), 0.0, 1.0))
            caf_barrier = 0.55 - 0.42 * sev_hot_j
            stromal_idx = 0.30 - 0.24 * sev_hot_j
            base_tcell = 0.46 + 0.34 * sev_hot_j
            chemokine_scale = 1.32 + 0.58 * sev_hot_j

        # 2. Warburg glycolytic acidosis phenotype (acidotic core strictly in [6.45, 6.65])
        if u_acid >= 0.46:
            acid_phen = "acidotic_core"
            sev_acid = (u_acid - 0.46) / 0.54
            sev_acid_j = float(np.clip(sev_acid + rng.normal(0.0, 0.07), 0.0, 1.0))
            core_ph = 6.65 - 0.20 * sev_acid_j
            core_ph = float(np.clip(core_ph, 6.45, 6.65))
            warburg_idx = 0.66 + 0.32 * sev_acid_j
            glyc_flux = 1.30 + 0.55 * sev_acid_j
        else:
            acid_phen = "normo_pH"
            sev_norm = (0.46 - u_acid) / 0.46
            sev_norm_j = float(np.clip(sev_norm + rng.normal(0.0, 0.07), 0.0, 1.0))
            core_ph = 6.96 + 0.30 * sev_norm_j
            core_ph = float(np.clip(core_ph, 6.94, 7.28))
            warburg_idx = 0.38 - 0.26 * sev_norm_j
            glyc_flux = 0.98 - 0.30 * sev_norm_j

        # 3. Cardiac repolarization reserve / hERG susceptibility phenotype (~35% reduced_reserve)
        if u_card >= 0.65:
            card_phen = "reduced_reserve"
            sev_card = (u_card - 0.65) / 0.35
            sev_card_j = float(np.clip(sev_card + rng.normal(0.0, 0.08), 0.0, 1.0))
            rep_reserve = 0.48 - 0.24 * sev_card_j
            herg_susc = 0.66 + 0.32 * sev_card_j
            stretch = 0.24 + 0.20 * sev_card_j
            pbpk_cl = 0.90 - 0.22 * sev_card_j
        else:
            card_phen = "normal_reserve"
            sev_ncard = (0.65 - u_card) / 0.65
            sev_ncard_j = float(np.clip(sev_ncard + rng.normal(0.0, 0.08), 0.0, 1.0))
            rep_reserve = 0.72 + 0.32 * sev_ncard_j
            herg_susc = 0.40 - 0.22 * sev_ncard_j
            stretch = 0.17 - 0.11 * sev_ncard_j
            pbpk_cl = 0.94 + 0.28 * sev_ncard_j

        # Aggressive growth correlates modestly with Warburg acidosis + immune exclusion
        growth_noise = float(rng.uniform(-0.02, 0.02))
        tumor_growth = float(
            np.clip(0.14 + 0.07 * warburg_idx + 0.04 * stromal_idx + growth_noise, 0.11, 0.30)
        )
        baseline_burden = float(np.clip(1.0 + rng.normal(0.0, 0.08), 0.80, 1.25))

        stratum = _canonical_stratum(immune_phen, acid_phen, card_phen)

        patients.append(
            VirtualPatient(
                patient_id=pid,
                is_synthetic=True,
                seed=p_seed,
                immune_phenotype=immune_phen,
                caf_barrier_strength=round(float(caf_barrier), 6),
                stromal_barrier_index=round(float(stromal_idx), 6),
                baseline_tcell_infiltration=round(float(base_tcell), 6),
                chemokine_secretion_scale=round(float(chemokine_scale), 6),
                acidosis_phenotype=acid_phen,
                warburg_acidosis_index=round(float(warburg_idx), 6),
                baseline_core_pH=round(float(core_ph), 6),
                glycolytic_flux_scale=round(float(glyc_flux), 6),
                cardiac_risk_phenotype=card_phen,
                cardiac_repolarization_reserve=round(float(rep_reserve), 6),
                herg_susceptibility=round(float(herg_susc), 6),
                baseline_stretch=round(float(stretch), 6),
                pbpk_clearance_factor=round(float(pbpk_cl), 6),
                tumor_growth_rate=round(float(tumor_growth), 6),
                baseline_tumor_burden=round(float(baseline_burden), 6),
                biomarker_stratum=stratum,
            )
        )

    return patients


def _relative_display_path(path: Union[str, Path]) -> str:
    p = Path(path)
    return f"research_virtual_clinical_trial/{p.name}"


def save_cohort_manifest(
    patients: Sequence[VirtualPatient],
    csv_path: Union[str, Path],
    json_path: Union[str, Path],
    *,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Save deterministic cohort manifest to CSV and JSON (zero PII, zero Windows paths)."""
    csv_p = Path(csv_path)
    json_p = Path(json_path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    json_p.parent.mkdir(parents=True, exist_ok=True)

    rows = [asdict(pt) for pt in patients]
    if not rows:
        raise ValueError("Cannot save empty cohort manifest.")

    fieldnames = list(rows[0].keys())
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    stratum_counts: Dict[str, int] = {}
    for pt in patients:
        stratum_counts[pt.biomarker_stratum] = stratum_counts.get(pt.biomarker_stratum, 0) + 1
    stratum_counts = dict(sorted(stratum_counts.items()))

    stromal_vals = [pt.stromal_barrier_index for pt in patients]
    warburg_vals = [pt.warburg_acidosis_index for pt in patients]
    herg_vals = [pt.herg_susceptibility for pt in patients]
    ph_vals = [pt.baseline_core_pH for pt in patients]

    biomarker_correlations = {
        "stromal_vs_warburg": round(_pearson_corr(stromal_vals, warburg_vals), 6),
        "stromal_vs_herg": round(_pearson_corr(stromal_vals, herg_vals), 6),
        "warburg_vs_herg": round(_pearson_corr(warburg_vals, herg_vals), 6),
        "warburg_vs_core_pH": round(_pearson_corr(warburg_vals, ph_vals), 6),
    }

    manifest: Dict[str, Any] = {
        "metadata": {
            "cohort_type": "synthetic_digital_twin",
            "generator_module": "research_virtual_clinical_trial/cohort_generator.py",
            "csv_manifest": _relative_display_path(csv_p),
            "json_manifest": _relative_display_path(json_p),
            "schema_version": "1.0",
        },
        "is_synthetic": True,
        "pii_present": False,
        "n_patients": len(patients),
        "seed": int(seed),
        "biomarker_correlations": biomarker_correlations,
        "stratum_counts": stratum_counts,
        "patients": rows,
    }

    with json_p.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)

    return manifest


def _row_to_patient(row: Dict[str, Any]) -> VirtualPatient:
    is_syn_raw = row["is_synthetic"]
    if isinstance(is_syn_raw, str):
        is_syn = is_syn_raw.strip().lower() in ("true", "1", "yes")
    else:
        is_syn = bool(is_syn_raw)
    return VirtualPatient(
        patient_id=str(row["patient_id"]),
        is_synthetic=is_syn,
        seed=int(row["seed"]),
        immune_phenotype=str(row["immune_phenotype"]),
        caf_barrier_strength=float(row["caf_barrier_strength"]),
        stromal_barrier_index=float(row["stromal_barrier_index"]),
        baseline_tcell_infiltration=float(row["baseline_tcell_infiltration"]),
        chemokine_secretion_scale=float(row["chemokine_secretion_scale"]),
        acidosis_phenotype=str(row["acidosis_phenotype"]),
        warburg_acidosis_index=float(row["warburg_acidosis_index"]),
        baseline_core_pH=float(row["baseline_core_pH"]),
        glycolytic_flux_scale=float(row["glycolytic_flux_scale"]),
        cardiac_risk_phenotype=str(row["cardiac_risk_phenotype"]),
        cardiac_repolarization_reserve=float(row["cardiac_repolarization_reserve"]),
        herg_susceptibility=float(row["herg_susceptibility"]),
        baseline_stretch=float(row["baseline_stretch"]),
        pbpk_clearance_factor=float(row["pbpk_clearance_factor"]),
        tumor_growth_rate=float(row["tumor_growth_rate"]),
        baseline_tumor_burden=float(row["baseline_tumor_burden"]),
        biomarker_stratum=str(row["biomarker_stratum"]),
    )


def load_cohort_manifest(path: Union[str, Path]) -> List[VirtualPatient]:
    """Load synthetic VirtualPatient cohort from JSON or CSV manifest."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cohort manifest not found: {p.name}")

    suffix = p.suffix.lower()
    if suffix == ".json":
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        raw_patients = data["patients"] if isinstance(data, dict) and "patients" in data else data
        return [_row_to_patient(r) for r in raw_patients]

    if suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [_row_to_patient(r) for r in reader]

    raise ValueError(f"Unsupported manifest extension {p.suffix!r}; expected '.json' or '.csv'.")


__all__ = [
    "IMMUNE_PHENOTYPES",
    "ACIDOSIS_PHENOTYPES",
    "CARDIAC_RISK_PHENOTYPES",
    "VirtualPatient",
    "generate_virtual_cohort",
    "save_cohort_manifest",
    "load_cohort_manifest",
]


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    cohort = generate_virtual_cohort(n_patients=100, seed=2026)
    manifest = save_cohort_manifest(
        cohort,
        csv_path=out_dir / "cohort_manifest.csv",
        json_path=out_dir / "cohort_manifest.json",
        seed=2026,
    )
    reloaded_json = load_cohort_manifest(out_dir / "cohort_manifest.json")
    reloaded_csv = load_cohort_manifest(out_dir / "cohort_manifest.csv")
    assert reloaded_json == cohort, "JSON roundtrip mismatch!"
    assert reloaded_csv == cohort, "CSV roundtrip mismatch!"
    print(f"Generated {len(cohort)} synthetic digital twins.")
    print("Correlations:", manifest["biomarker_correlations"])
    print("Stratum counts:", manifest["stratum_counts"])
