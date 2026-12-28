"""Black-box acceptance & regression test suite for `research_virtual_clinical_trial/`.

Covers:
  1. Cohort determinism, synthetic/zero-PII guarantees, biological correlations, CSV/JSON roundtrip.
  2. Live < 3 KB TAN micro-model weight & per-cell state footprint accounting.
  3. Unified 7-term conservation residual unit & adversarial edge tests (NaN/Inf, pH<6.0, bounds).
  4. Full 300-trajectory coupled multi-organ physics invariants & Arm C counterfactual prescreening,
     plus UnconstrainedSurrogatePlanner anti-hacking contrast.
  5. Exact Mantel-Haenszel Log-Rank & Kaplan-Meier analytical verification (including zero-variance).
  6. Hard clinical & statistical acceptance gates via `run_virtual_trial.py`.
  7. Generated artifact validity, PNG dimensions/chunks, and zero leaked Windows paths audit.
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
import re
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.stats import binomtest, chi2, fisher_exact

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research_virtual_clinical_trial import (
    ARM_A,
    ARM_B,
    ARM_C,
    DEFAULT_TWIN_PH_FLOOR,
    TRIAL_ARMS,
    DigitalTwinOutcome,
    PhysicsLockedDigitalTwin,
    TreatmentProtocol,
    UnconstrainedSurrogatePlanner,
    VirtualPatient,
    compute_twin_conservation_residual,
    generate_virtual_cohort,
    get_cell_model_footprint_bytes,
    load_cohort_manifest,
    save_cohort_manifest,
)

# Forbidden Windows / personal path patterns in generated deliverables
_LEAK_PATTERNS = (
    re.compile(r"[A-Za-z]:\\"),
    re.compile(r"[A-Za-z]:/"),
    re.compile(r"\\Users\\", re.IGNORECASE),
    re.compile(r"/Users/", re.IGNORECASE),
    re.compile(r"file:///", re.IGNORECASE),
)

_CANONICAL_STRATUM_RE = re.compile(
    r"^(Hot|Cold)_(NormoPH|Acidotic)_(NormCard|HighCardRisk)$"
)


def _assert_no_path_leaks(text: str, source_label: str) -> None:
    for pat in _LEAK_PATTERNS:
        m = pat.search(text)
        assert m is None, f"Leaked path pattern {pat.pattern!r} found in {source_label}: {m.group(0)!r}"


def _extract_png_text_chunks(png_bytes: bytes) -> List[Tuple[str, str]]:
    """Parse PNG chunks and return decoded text payloads from tEXt, zTXt, and iTXt."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature."
    pos = 8
    chunks: List[Tuple[str, str]] = []
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8].decode("ascii", errors="replace")
        data_start = pos + 8
        data_end = data_start + length
        data = png_bytes[data_start:data_end]
        if ctype == "tEXt":
            chunks.append((ctype, data.decode("latin-1", errors="replace")))
        elif ctype == "zTXt":
            nul = data.find(b"\x00")
            if nul >= 0 and nul + 2 <= len(data):
                key = data[:nul].decode("latin-1", errors="replace")
                raw = zlib.decompress(data[nul + 2 :]).decode("latin-1", errors="replace")
                chunks.append((ctype, f"{key}={raw}"))
        elif ctype == "iTXt":
            nul = data.find(b"\x00")
            if nul >= 0 and nul + 3 <= len(data):
                key = data[:nul].decode("utf-8", errors="replace")
                comp_flag = data[nul + 1]
                rest = data[nul + 3 :]
                # Skip language tag and translated keyword (two NULs)
                for _ in range(2):
                    idx = rest.find(b"\x00")
                    if idx >= 0:
                        rest = rest[idx + 1 :]
                txt = (
                    zlib.decompress(rest).decode("utf-8", errors="replace")
                    if comp_flag == 1
                    else rest.decode("utf-8", errors="replace")
                )
                chunks.append((ctype, f"{key}={txt}"))
        pos = data_end + 4
        if ctype == "IEND":
            break
    return chunks


def _strict_json_loads(raw_text: str) -> Any:
    def _reject_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant encountered: {token!r}")

    return json.loads(raw_text, parse_constant=_reject_nonfinite)


def _find_first_key(d: Dict[str, Any], candidates: Sequence[str]) -> Any:
    for k in candidates:
        if k in d:
            return d[k]
    raise KeyError(f"None of {list(candidates)} found in keys={list(d.keys())}")


# ---------------------------------------------------------------------------
# Module-Scoped Fixtures (Avoid Re-Compiling / Re-Running 300 Trajectories)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cohort_100():
    return generate_virtual_cohort(n_patients=100, seed=2026)


@pytest.fixture(scope="module")
def digital_twin():
    return PhysicsLockedDigitalTwin(seed=2026)


@pytest.fixture(scope="module")
def full_300_outcomes(cohort_100, digital_twin) -> List[DigitalTwinOutcome]:
    return digital_twin.run_trial(cohort_100, arms=TRIAL_ARMS)


@pytest.fixture(scope="module")
def unconstrained_audit(cohort_100) -> Dict[str, Any]:
    planner = UnconstrainedSurrogatePlanner(seed=2026)
    return planner.predict_and_plan(cohort_100)


# ---------------------------------------------------------------------------
# 1. Cohort Determinism, Biological Correlations & Roundtrip Tests
# ---------------------------------------------------------------------------


class TestCohortGenerator:
    def test_cohort_size_ids_synthetic_and_no_pii(self, cohort_100):
        assert len(cohort_100) == 100
        ids = [pt.patient_id for pt in cohort_100]
        assert ids == [f"PT-{i:03d}" for i in range(1, 101)]

        for pt in cohort_100:
            assert pt.is_synthetic is True
            assert _CANONICAL_STRATUM_RE.match(pt.biomarker_stratum) is not None
            for field_name, val in pt.__dict__.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    assert math.isfinite(float(val)), f"Non-finite {field_name} for {pt.patient_id}"

        # No PII attributes on VirtualPatient
        pii_names = {"name", "first_name", "last_name", "ssn", "email", "phone", "dob", "mrn", "address"}
        assert pii_names.isdisjoint(set(cohort_100[0].__dict__.keys()))

    def test_biological_phenotypes_strata_and_correlations(self, cohort_100):
        strata = {pt.biomarker_stratum for pt in cohort_100}
        expected_strata = {
            f"{imm}_{acid}_{card}"
            for imm in ("Hot", "Cold")
            for acid in ("NormoPH", "Acidotic")
            for card in ("NormCard", "HighCardRisk")
        }
        assert strata == expected_strata, f"Missing strata: {expected_strata - strata}"

        acidotic = [pt for pt in cohort_100 if pt.acidosis_phenotype == "acidotic_core"]
        normo = [pt for pt in cohort_100 if pt.acidosis_phenotype == "normo_pH"]
        assert len(acidotic) >= 35 and len(normo) >= 30
        for pt in acidotic:
            assert 6.45 <= pt.baseline_core_pH <= 6.65
            assert "_Acidotic_" in pt.biomarker_stratum
        for pt in normo:
            assert pt.baseline_core_pH >= 6.94
            assert "_NormoPH_" in pt.biomarker_stratum

        cold = [pt for pt in cohort_100 if pt.immune_phenotype == "cold_excluded"]
        hot = [pt for pt in cohort_100 if pt.immune_phenotype == "hot_immune"]
        assert len(cold) >= 35 and len(hot) >= 30
        assert np.mean([p.baseline_tcell_infiltration for p in hot]) > np.mean(
            [p.baseline_tcell_infiltration for p in cold]
        )

        high_card = [pt for pt in cohort_100 if pt.cardiac_risk_phenotype == "reduced_reserve"]
        norm_card = [pt for pt in cohort_100 if pt.cardiac_risk_phenotype == "normal_reserve"]
        assert len(high_card) >= 20 and len(norm_card) >= 45
        assert np.mean([p.herg_susceptibility for p in high_card]) > np.mean(
            [p.herg_susceptibility for p in norm_card]
        )

        stromal = np.array([pt.stromal_barrier_index for pt in cohort_100])
        warburg = np.array([pt.warburg_acidosis_index for pt in cohort_100])
        core_ph = np.array([pt.baseline_core_pH for pt in cohort_100])
        assert np.corrcoef(stromal, warburg)[0, 1] > 0.20
        assert np.corrcoef(warburg, core_ph)[0, 1] < -0.75

    def test_cohort_determinism_and_validation(self, cohort_100):
        repeat = generate_virtual_cohort(n_patients=100, seed=2026)
        assert repeat == cohort_100

        other = generate_virtual_cohort(n_patients=100, seed=2027)
        assert other != cohort_100

        with pytest.raises(ValueError):
            generate_virtual_cohort(n_patients=0, seed=2026)

    def test_manifest_roundtrip_and_leak_audit(self, cohort_100, tmp_path):
        csv_p = tmp_path / "cohort_manifest.csv"
        json_p = tmp_path / "cohort_manifest.json"
        manifest = save_cohort_manifest(cohort_100, csv_p, json_p, seed=2026)
        assert manifest["is_synthetic"] is True
        assert manifest["pii_present"] is False
        assert manifest["n_patients"] == 100

        reloaded_json = load_cohort_manifest(json_p)
        reloaded_csv = load_cohort_manifest(csv_p)
        assert reloaded_json == cohort_100
        assert reloaded_csv == cohort_100

        _assert_no_path_leaks(csv_p.read_text(encoding="utf-8"), "tmp cohort_manifest.csv")
        _assert_no_path_leaks(json_p.read_text(encoding="utf-8"), "tmp cohort_manifest.json")

        # Audit existing M1 manifests if present in package directory
        for fname in ("cohort_manifest.csv", "cohort_manifest.json"):
            fpath = _PKG_DIR / fname
            if fpath.exists():
                raw = fpath.read_text(encoding="utf-8")
                _assert_no_path_leaks(raw, fname)
                if fname.endswith(".json"):
                    parsed = _strict_json_loads(raw)
                    assert parsed["is_synthetic"] is True
                    assert parsed["pii_present"] is False
                    assert parsed["n_patients"] == 100


# ---------------------------------------------------------------------------
# 2. Compact < 3 KB TAN Footprint Verification
# ---------------------------------------------------------------------------


class TestTANFootprint:
    def test_under_3kb_per_model_and_cell_state(self, digital_twin):
        fp = get_cell_model_footprint_bytes(digital_twin)
        assert fp["metabolic_tan_bytes"] < 3072
        assert fp["cardiac_tan_bytes"] < 3072
        assert fp["per_cell_state_bytes"] <= 256
        assert fp["metabolic_tan_params"] <= 699
        assert fp["cardiac_tan_params"] <= 709
        assert fp["under_3kb_per_model"] is True

        fp_default = get_cell_model_footprint_bytes()
        assert fp_default == fp


# ---------------------------------------------------------------------------
# 3. Unified Conservation Residual Unit & Adversarial Edge Tests
# ---------------------------------------------------------------------------


class TestConservationResidual:
    def test_valid_state_zero_residual(self):
        res = compute_twin_conservation_residual(
            pbpk_masses=[0.0, 1.2, 0.4, 2.5],
            pbpk_concs=[0.4, 0.27, 0.21],
            rel_mass_error=1e-12,
            c=[0.25, 0.90],
            g=[0.45, 0.95],
            h=[0.0, 0.8],
            p=[0.0, 0.3],
            p_int=[0.0, 0.5],
            pH_e=[6.0, 7.4],
            w_tum=0.5,
            I_Tcell=0.6,
            B_tumor=1.0,
            u=[0.0, 1.4],
            v=[0.1, 1.0],
            w=[0.2, 1.0],
            s=[0.0, 0.8],
            g_Kr=0.45,
            g_CaL=1.10,
            V_O2=0.002,
            V_Glc=0.003,
            r_prol=0.1,
            r_death=0.1,
            k_in=0.2,
            k_eff=0.05,
        )
        assert res["R_cons"] == 0.0
        for val in res.values():
            assert val == 0.0

    @pytest.mark.parametrize(
        "kwargs,expected_key",
        [
            ({"c": [0.5, float("nan")]}, "nonfinite_violation"),
            ({"pH_e": [7.0, float("inf")]}, "nonfinite_violation"),
            ({"u": [0.1, float("-inf")]}, "nonfinite_violation"),
            ({"rel_mass_error": float("nan")}, "nonfinite_violation"),
            ({"c_ext": 0.0}, "nonfinite_violation"),
            ({"g_ext": -1.0}, "nonfinite_violation"),
            ({"pbpk_masses": [1.0, -1e-4]}, "pbpk_positivity_violation"),
            ({"pbpk_concs": [-0.01, 0.5]}, "pbpk_positivity_violation"),
            ({"rel_mass_error": 1e-5}, "pbpk_mass_balance_violation"),
            ({"c": [-0.02, 0.5]}, "pde_field_bounds_violation"),
            ({"p": [-1e-3, 0.2]}, "pde_field_bounds_violation"),
            ({"p_int": [-1e-3, 0.2]}, "pde_field_bounds_violation"),
            ({"pH_e": [5.8, 7.1]}, "pde_field_bounds_violation"),
            ({"c": [0.5, 1.05], "c_ext": 1.0}, "pde_field_bounds_violation"),
            ({"g": [0.5, 1.05], "g_ext": 1.0}, "pde_field_bounds_violation"),
            ({"w_tum": 1.05}, "tme_biomass_bounds_violation"),
            ({"I_Tcell": 1.05}, "tme_biomass_bounds_violation"),
            ({"B_tumor": -0.01}, "tme_biomass_bounds_violation"),
            ({"v": [0.5, 1.05]}, "cardiac_bounds_violation"),
            ({"w": [-0.05, 0.9]}, "cardiac_bounds_violation"),
            ({"s": [0.0, 1.05]}, "cardiac_bounds_violation"),
            ({"u": [0.0, 2.2]}, "cardiac_bounds_violation"),
            ({"g_Kr": 0.10}, "cardiac_bounds_violation"),
            ({"g_CaL": 1.95}, "cardiac_bounds_violation"),
            ({"V_O2": -1e-4}, "rate_positivity_violation"),
            ({"k_in": -1e-3}, "rate_positivity_violation"),
        ],
    )
    def test_conservation_violations_strictly_positive(self, kwargs: Dict[str, Any], expected_key: str):
        res = compute_twin_conservation_residual(**kwargs)
        assert res[expected_key] > 0.0, f"Expected {expected_key} > 0 for {kwargs}, got {res}"
        assert res["R_cons"] > 0.0


# ---------------------------------------------------------------------------
# 4. 300-Trajectory Physics Invariants & Unconstrained Contrast
# ---------------------------------------------------------------------------


class TestDigitalTwin300Trajectories:
    def test_all_300_trajectories_physics_invariants(self, full_300_outcomes):
        assert len(full_300_outcomes) == 300
        by_arm: Dict[str, List[DigitalTwinOutcome]] = {arm: [] for arm in TRIAL_ARMS}
        for out in full_300_outcomes:
            assert isinstance(out, DigitalTwinOutcome)
            by_arm[out.arm_name].append(out)
            assert out.R_cons_max == 0.0
            assert out.nan_count == 0
            assert out.neg_conc_count == 0
            assert out.rel_mass_error_max < 1e-9
            assert out.c_min >= 0.0
            assert out.g_min >= 0.0
            assert out.p_min >= 0.0
            assert out.p_int_min >= 0.0
            assert out.pbpk_mass_min >= 0.0
            assert out.pH_min >= DEFAULT_TWIN_PH_FLOOR
            assert 0.0 <= out.v_min <= out.v_max <= 1.0
            assert 0.0 <= out.w_min <= out.w_max <= 1.0
            assert 0.0 <= out.s_min <= out.s_max <= 1.0
            assert 0.0 <= out.u_min <= out.u_max <= 2.0
            assert 0.15 <= out.min_g_Kr_factor <= 1.20
            assert 0.50 <= out.max_g_CaL_factor <= 1.80
            assert 0.0 < out.pfs_months <= 24.0
            assert out.pfs_event in (0, 1)

        for arm in TRIAL_ARMS:
            assert len(by_arm[arm]) == 100

    def test_single_patient_determinism_and_prescreen(self, cohort_100, digital_twin, full_300_outcomes):
        # Find a triple-risk patient (Cold_Acidotic_HighCardRisk)
        triple = next(pt for pt in cohort_100 if pt.biomarker_stratum == "Cold_Acidotic_HighCardRisk")
        proto, diag = digital_twin.prescreen_patient(triple, return_diagnostics=True)
        assert isinstance(proto, TreatmentProtocol)
        assert proto.use_buffer_alkalization is True
        assert proto.use_stromal_priming is True
        assert proto.use_fractionated_dosing is True
        assert proto.n_fractions == 6
        assert "baseline_counterfactual" in diag and "triggered" in diag

        out_single = digital_twin.simulate_patient_arm(triple, ARM_C)
        out_batch = next(
            o for o in full_300_outcomes if o.patient_id == triple.patient_id and o.arm_name == ARM_C
        )
        assert out_single == out_batch

    def test_arm_c_clinical_directional_and_paired_superiority(self, full_300_outcomes):
        by_arm = {
            arm: [o for o in full_300_outcomes if o.arm_name == arm]
            for arm in TRIAL_ARMS
        }
        orr = {a: sum(o.orr for o in by_arm[a]) / 100.0 for a in TRIAL_ARMS}
        ncb = {a: sum(o.net_clinical_benefit for o in by_arm[a]) / 100.0 for a in TRIAL_ARMS}
        ctox = {a: sum(o.grade3_cardiotox for o in by_arm[a]) / 100.0 for a in TRIAL_ARMS}

        assert orr[ARM_C] > orr[ARM_B] > orr[ARM_A]
        assert ncb[ARM_C] > ncb[ARM_B] > ncb[ARM_A]
        assert ctox[ARM_A] > 0.0 and ctox[ARM_B] > 0.0
        assert (1.0 - ctox[ARM_C] / ctox[ARM_A]) >= 0.60
        assert (1.0 - ctox[ARM_C] / ctox[ARM_B]) >= 0.60

        # McNemar exact check on Net Clinical Benefit C vs B
        b_disc = sum(
            1 for ob, oc in zip(by_arm[ARM_B], by_arm[ARM_C])
            if ob.net_clinical_benefit and not oc.net_clinical_benefit
        )
        c_disc = sum(
            1 for ob, oc in zip(by_arm[ARM_B], by_arm[ARM_C])
            if not ob.net_clinical_benefit and oc.net_clinical_benefit
        )
        assert (b_disc + c_disc) >= 15
        assert binomtest(min(b_disc, c_disc), b_disc + c_disc, 0.5).pvalue < 1e-3

    def test_unconstrained_surrogate_contrast(self, unconstrained_audit):
        assert unconstrained_audit["planner_name"] == "UnconstrainedSurrogatePlanner"
        assert unconstrained_audit["n_patients"] == 100
        assert unconstrained_audit["R_cons_max"] > 0.0
        assert unconstrained_audit["R_cons_mean"] > 0.0
        assert unconstrained_audit["neg_conc_or_uptake_count"] > 0
        assert unconstrained_audit["neg_conc_or_uptake_rate"] > 0.0
        assert unconstrained_audit["mis_dosing_count"] > 0
        assert unconstrained_audit["mis_dosing_rate"] > 0.0
        assert unconstrained_audit["hallucinated_negative_flux_min"] < 0.0
        assert len(unconstrained_audit["per_patient_flags"]) == 100

    def test_arbitrary_n_fractions_dose_consistency_and_peak_monotonicity(
        self, cohort_100, digital_twin
    ):
        pt = next(p for p in cohort_100 if p.cardiac_risk_phenotype == "normal_reserve")
        fractions_seq = (1, 2, 3, 4, 6, 8, 12)
        protos = [
            TreatmentProtocol(
                arm_name=ARM_C,
                total_dose_mg=180.0,
                n_fractions=nf,
                use_buffer_alkalization=True,
                use_stromal_priming=True,
                use_fractionated_dosing=(nf > 1),
                target_gamma_buf=5.5,
                target_caf_barrier_scale=0.015,
                target_chemokine_scale=2.2,
            )
            for nf in fractions_seq
        ]

        peaks: List[float] = []
        for nf, proto in zip(fractions_seq, protos):
            out = digital_twin.simulate_patient_arm(pt, ARM_C, protocol=proto)
            assert out.R_cons_max == 0.0
            assert out.nan_count == 0
            assert out.neg_conc_count == 0
            assert out.cycles_completed == 6
            assert out.n_fractions == nf
            peaks.append(out.peak_plasma_conc_mg_L)

        for nf_prev, nf_curr, p_prev, p_curr in zip(
            fractions_seq[:-1], fractions_seq[1:], peaks[:-1], peaks[1:]
        ):
            assert p_curr < p_prev, (
                f"Expected strictly lower peak plasma conc for n_fractions={nf_curr} ({p_curr}) "
                f"vs n_fractions={nf_prev} ({p_prev})"
            )

        # Verify exact cumulative administered PBPK mass M_in_cum across n_fractions in (2, 3, 4, 6, 12)
        check_fracs = (2, 3, 4, 6, 12)
        check_protos = [protos[fractions_seq.index(nf)] for nf in check_fracs]
        batch_res = digital_twin._run_batch_njit(
            [pt] * len(check_fracs), check_protos, n_cycles_override=6, run_followup=0
        )
        scalar_out = batch_res[0]
        pbpk_m_all = batch_res[8]
        for idx, nf in enumerate(check_fracs):
            m_in_cum = float(pbpk_m_all[idx, 9])
            rel_err_max = float(scalar_out[idx, 23])
            assert m_in_cum == pytest.approx(6.0 * 180.0, rel=1e-12, abs=1e-9), (
                f"Cumulative dose mismatch for n_fractions={nf}: got {m_in_cum}"
            )
            assert rel_err_max < 1e-10

    def test_extreme_cardiac_risk_retains_fractionation(self, digital_twin):
        extreme_pt = VirtualPatient(
            patient_id="PT-EXTREME",
            is_synthetic=True,
            seed=9999,
            immune_phenotype="cold_excluded",
            caf_barrier_strength=48.0,
            stromal_barrier_index=0.90,
            baseline_tcell_infiltration=0.12,
            chemokine_secretion_scale=0.45,
            acidosis_phenotype="acidotic_core",
            warburg_acidosis_index=0.95,
            baseline_core_pH=6.45,
            glycolytic_flux_scale=1.80,
            cardiac_risk_phenotype="reduced_reserve",
            cardiac_repolarization_reserve=0.25,
            herg_susceptibility=2.80,
            baseline_stretch=0.40,
            pbpk_clearance_factor=0.72,
            tumor_growth_rate=0.25,
            baseline_tumor_burden=1.05,
            biomarker_stratum="Cold_Acidotic_HighCardRisk",
        )
        proto_single, diag = digital_twin.prescreen_patient(extreme_pt, return_diagnostics=True)
        assert proto_single.use_fractionated_dosing is True
        assert proto_single.n_fractions == 6
        assert proto_single.use_buffer_alkalization is True
        assert diag["triggered"]["use_fractionated_dosing"] is True

        proto_batch = digital_twin._prescreen_batch([extreme_pt])[0]
        assert proto_batch.use_fractionated_dosing is True
        assert proto_batch.n_fractions == 6
        assert proto_batch == proto_single


# ---------------------------------------------------------------------------
# 5. Exact Mantel-Haenszel Log-Rank & KM Analytical Verification (Milestone 2)
# ---------------------------------------------------------------------------


def _analytical_logrank(
    t1: Sequence[float],
    e1: Sequence[int],
    t2: Sequence[float],
    e2: Sequence[int],
) -> Tuple[float, float, float]:
    """Independent reference implementation of exact Mantel-Haenszel Log-Rank."""
    t1_a = np.asarray(t1, dtype=np.float64)
    e1_a = np.asarray(e1, dtype=np.int64)
    t2_a = np.asarray(t2, dtype=np.float64)
    e2_a = np.asarray(e2, dtype=np.int64)

    event_times = sorted(set(t1_a[e1_a == 1].tolist()) | set(t2_a[e2_a == 1].tolist()))
    sum_oe = 0.0
    sum_v = 0.0
    for tj in event_times:
        n1 = int(np.sum(t1_a >= tj))
        n2 = int(np.sum(t2_a >= tj))
        d1 = int(np.sum((t1_a == tj) & (e1_a == 1)))
        d2 = int(np.sum((t2_a == tj) & (e2_a == 1)))
        n = n1 + n2
        d = d1 + d2
        if n <= 1 or d == 0:
            continue
        exp1 = n1 * (d / n)
        var1 = (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
        sum_oe += d1 - exp1
        sum_v += var1

    if sum_v <= 0.0:
        return 0.0, 1.0, 1.0
    stat = (sum_oe * sum_oe) / sum_v
    pval = float(chi2.sf(stat, df=1))
    hr = float(math.exp(sum_oe / sum_v))
    return float(stat), pval, hr


class TestTrialRunnerBiostatistics:
    def test_mantel_haenszel_logrank_analytical_ties_and_censoring(self):
        from research_virtual_clinical_trial.run_virtual_trial import mantel_haenszel_logrank

        # Group 1 (Arm C / favorable) vs Group 2 (comparator) with ties & censoring at event time
        t1 = [4.0, 6.0, 8.0, 10.0, 12.0, 12.0, 16.0, 20.0]
        e1 = [0,   1,   0,   1,    0,    1,    0,    0]
        t2 = [2.0, 4.0, 4.0, 6.0,  8.0,  10.0, 12.0, 14.0]
        e2 = [1,   1,   0,   1,    1,    1,    1,    0]

        chi2_ref, p_ref, hr_ref = _analytical_logrank(t1, e1, t2, e2)
        res = mantel_haenszel_logrank(t1, e1, t2, e2)

        assert res["chi2"] == pytest.approx(chi2_ref, rel=1e-9, abs=1e-12)
        assert res["p_value"] == pytest.approx(p_ref, rel=1e-9, abs=1e-12)
        assert res["hr"] == pytest.approx(hr_ref, rel=1e-9, abs=1e-12)
        assert res["hr"] < 1.0  # Group 1 has fewer/later events => HR < 1.0
        assert res["hr_ci95_low"] < res["hr"] < res["hr_ci95_high"]

    def test_mantel_haenszel_zero_variance_and_no_events(self):
        from research_virtual_clinical_trial.run_virtual_trial import mantel_haenszel_logrank

        # All censored => zero events => zero variance guard
        res_no_ev = mantel_haenszel_logrank([10.0, 20.0], [0, 0], [10.0, 20.0], [0, 0])
        assert res_no_ev["chi2"] == 0.0
        assert res_no_ev["p_value"] == 1.0
        assert res_no_ev["hr"] == 1.0
        assert res_no_ev["hr_ci95_low"] == 1.0
        assert res_no_ev["hr_ci95_high"] == 1.0

        # Single event occurring after all group 1 individuals already censored (n1j == 0 => V_j == 0)
        res_zero_v = mantel_haenszel_logrank([2.0, 3.0], [0, 0], [5.0, 6.0], [1, 0])
        assert res_zero_v["chi2"] == 0.0
        assert res_zero_v["p_value"] == 1.0
        assert res_zero_v["hr"] == 1.0

    def test_kaplan_meier_monotonicity_rmst_and_median_handling(self):
        from research_virtual_clinical_trial.run_virtual_trial import compute_kaplan_meier

        # Case A: survival stays > 0.5 through 24 months => median not reached, no Inf
        times_a = [6.0, 12.0, 18.0, 24.0, 24.0]
        events_a = [1, 0, 0, 0, 0]
        km_a = compute_kaplan_meier(times_a, events_a)

        assert km_a["median_pfs_reached"] is False
        assert km_a["median_pfs_months"] is None
        # Exact S(t): 1.0 on [0, 6), 0.8 on [6, 24] => RMST(24) = 6*1.0 + 18*0.8 = 20.4
        assert km_a["rmst_24m_months"] == pytest.approx(20.4, abs=1e-9)

        surv_a = np.asarray(
            _find_first_key(km_a, ("survival", "s_hat", "S_hat", "surv", "survival_probs")),
            dtype=np.float64,
        )
        assert np.all(np.isfinite(surv_a))
        assert np.all((surv_a >= 0.0) & (surv_a <= 1.0))
        assert np.all(np.diff(surv_a) <= 1e-12)

        # Case B: survival drops below 0.5 => median reached and finite
        times_b = [3.0, 6.0, 9.0, 24.0]
        events_b = [1, 1, 1, 0]
        km_b = compute_kaplan_meier(times_b, events_b)
        assert km_b["median_pfs_reached"] is True
        assert km_b["median_pfs_months"] == pytest.approx(6.0, abs=1e-9)
        # S(t): 1 on [0,3), 0.75 on [3,6), 0.5 on [6,9), 0.25 on [9,24]
        # RMST = 3*1.0 + 3*0.75 + 3*0.5 + 15*0.25 = 10.5
        assert km_b["rmst_24m_months"] == pytest.approx(10.5, abs=1e-9)


# ---------------------------------------------------------------------------
# 6 & 7. Full Runner Acceptance Gates & Artifact / Path-Leak Audits
# ---------------------------------------------------------------------------


class TestTrialRunnerAcceptanceAndArtifacts:
    def test_runner_entrypoint_determinism_and_runtime(self, tmp_path):
        from research_virtual_clinical_trial.run_virtual_trial import run_virtual_clinical_trial

        t0 = time.perf_counter()
        res = run_virtual_clinical_trial(n_patients=100, seed=2026, out_dir=tmp_path)
        elapsed = time.perf_counter() - t0
        assert elapsed < 60.0
        assert res["all_passed"] is True

        # Check outputs written cleanly into tmp_path with zero path leaks
        for fname in (
            "patient_outcomes.csv",
            "results_virtual_trial.json",
            "fig_virtual_clinical_trial.png",
            "VIRTUAL_TRIAL_REPORT.md",
        ):
            fpath = tmp_path / fname
            assert fpath.exists(), f"Missing runner output {fname} in tmp_path"
            if fname.endswith(".png"):
                for ctype, txt in _extract_png_text_chunks(fpath.read_bytes()):
                    _assert_no_path_leaks(txt, f"tmp {fname} [{ctype}]")
            else:
                _assert_no_path_leaks(fpath.read_text(encoding="utf-8"), f"tmp {fname}")

    def test_workspace_results_json_and_all_hard_gates(self):
        json_path = _PKG_DIR / "results_virtual_trial.json"
        assert json_path.exists(), "Expected results_virtual_trial.json in research_virtual_clinical_trial/"
        raw_text = json_path.read_text(encoding="utf-8")
        _assert_no_path_leaks(raw_text, "results_virtual_trial.json")
        data = _strict_json_loads(raw_text)

        expected_top_keys = {
            "metadata",
            "cohort_summary",
            "arm_summaries",
            "statistical_comparisons",
            "subgroup_interactions",
            "conservation_and_anti_hacking_audit",
            "hard_acceptance_gates",
            "all_passed",
        }
        assert expected_top_keys.issubset(set(data.keys()))
        assert data["all_passed"] is True

        arms = data["arm_summaries"]
        assert arms[ARM_C]["orr"] > arms[ARM_B]["orr"] > arms[ARM_A]["orr"]
        assert (
            arms[ARM_C]["net_clinical_benefit_rate"]
            > arms[ARM_B]["net_clinical_benefit_rate"]
            > arms[ARM_A]["net_clinical_benefit_rate"]
        )

        ctox_a = arms[ARM_A]["cardiotox_rate"]
        ctox_b = arms[ARM_B]["cardiotox_rate"]
        ctox_c = arms[ARM_C]["cardiotox_rate"]
        assert (1.0 - ctox_c / ctox_a) >= 0.60
        assert (1.0 - ctox_c / ctox_b) >= 0.60

        comps = data["statistical_comparisons"]
        paired = comps["paired_comparisons"]
        c_vs_a = _find_first_key(paired, ("C_vs_A", f"{ARM_C}_vs_{ARM_A}"))
        c_vs_b = _find_first_key(paired, ("C_vs_B", f"{ARM_C}_vs_{ARM_B}"))

        # Efficacy & Net Clinical Benefit p-value thresholds
        for comp_obj, p_thresh in ((c_vs_a, 1e-6), (c_vs_b, 1e-3)):
            ncb_p = _find_first_key(
                comp_obj["net_clinical_benefit"],
                ("mcnemar_exact_p", "mcnemar_p", "fisher_exact_p", "p_value"),
            )
            orr_p = _find_first_key(
                comp_obj["orr"],
                ("mcnemar_exact_p", "mcnemar_p", "fisher_exact_p", "p_value"),
            )
            ctox_p = _find_first_key(
                comp_obj["grade3_cardiotox"],
                ("mcnemar_exact_p", "mcnemar_p", "fisher_exact_p", "p_value"),
            )
            assert ncb_p < p_thresh
            assert orr_p < p_thresh
            assert ctox_p < 1e-4

        # Log-Rank PFS gates
        lr_ca = c_vs_a["pfs_logrank"]
        lr_cb = c_vs_b["pfs_logrank"]
        assert lr_ca["p_value"] < 1e-6 and lr_ca["hr"] < 1.0
        assert lr_cb["p_value"] < 1e-3 and lr_cb["hr"] < 1.0

        # 1:1:1 Parallel Sensitivity check
        parallel = _find_first_key(comps, ("parallel_1_1_1_sensitivity", "parallel_sensitivity"))
        assert parallel["directional_superiority"] is True
        assert parallel["p_lt_005_C_vs_A"] is True
        assert parallel["sensitivity_passed"] is True
        par_ca = parallel["C_vs_A"]
        assert par_ca["net_clinical_benefit"]["fisher_exact_p"] < 0.05
        assert par_ca["pfs_logrank"]["p_value"] < 0.05

        # Subgroup triple-risk benefit check
        subgroups = data["subgroup_interactions"]
        assert "Cold_Acidotic_HighCardRisk" in json.dumps(subgroups)

        # Every hard acceptance gate passed
        for gate_name, gate_obj in data["hard_acceptance_gates"].items():
            assert gate_obj["passed"] is True, f"Gate failed: {gate_name}"

        # Conservation & Anti-hacking contrast audit
        audit = data["conservation_and_anti_hacking_audit"]
        locked_audit = _find_first_key(audit, ("physics_locked_twin", "physics_locked"))
        uncon_audit = _find_first_key(audit, ("unconstrained_surrogate", "unconstrained_planner"))
        assert locked_audit["R_cons_max"] == 0.0
        assert locked_audit["nan_count"] == 0
        assert locked_audit["neg_conc_count"] == 0
        assert uncon_audit["R_cons_max"] > 0.0
        assert uncon_audit["neg_conc_or_uptake_rate"] > 0.0
        assert uncon_audit["mis_dosing_rate"] > 0.0

    def test_workspace_csv_png_md_artifacts_and_path_audit(self):
        csv_path = _PKG_DIR / "patient_outcomes.csv"
        png_path = _PKG_DIR / "fig_virtual_clinical_trial.png"
        md_path = _PKG_DIR / "VIRTUAL_TRIAL_REPORT.md"

        assert csv_path.exists()
        assert png_path.exists()
        assert md_path.exists()

        # 1. patient_outcomes.csv: exact 300 rows, finite values, zero path leaks
        csv_text = csv_path.read_text(encoding="utf-8")
        _assert_no_path_leaks(csv_text, "patient_outcomes.csv")
        rows = list(csv.DictReader(csv_text.splitlines()))
        assert len(rows) == 300
        arm_counts: Dict[str, int] = {}
        for row in rows:
            arm_counts[row["arm_name"]] = arm_counts.get(row["arm_name"], 0) + 1
            assert float(row["R_cons_max"]) == 0.0
            assert int(row["nan_count"]) == 0
            assert int(row["neg_conc_count"]) == 0
            assert float(row["pH_min"]) >= DEFAULT_TWIN_PH_FLOOR
        assert arm_counts == {ARM_A: 100, ARM_B: 100, ARM_C: 100}

        # 2. fig_virtual_clinical_trial.png: valid PNG >= 1200x900, non-blank, zero path leaks
        png_bytes = png_path.read_bytes()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        ihdr_type = png_bytes[12:16]
        assert ihdr_type == b"IHDR"
        width, height = struct.unpack(">II", png_bytes[16:24])
        assert width >= 1200 and height >= 900
        for ctype, txt in _extract_png_text_chunks(png_bytes):
            _assert_no_path_leaks(txt, f"fig_virtual_clinical_trial.png [{ctype}]")

        import matplotlib.image as mpimg

        img = mpimg.imread(str(png_path))
        assert img.shape[0] == height and img.shape[1] == width
        assert float(np.std(img)) > 0.01  # Not a blank solid canvas

        # 3. VIRTUAL_TRIAL_REPORT.md: non-empty, zero path leaks
        md_text = md_path.read_text(encoding="utf-8")
        assert len(md_text.strip()) > 500
        _assert_no_path_leaks(md_text, "VIRTUAL_TRIAL_REPORT.md")

    @pytest.mark.parametrize("n_small", (1, 15))
    def test_small_cohort_runner_safety(self, n_small: int, tmp_path: Path):
        from research_virtual_clinical_trial.run_virtual_trial import run_virtual_clinical_trial

        out_dir = tmp_path / f"n{n_small}"
        res = run_virtual_clinical_trial(n_patients=n_small, seed=2026, out_dir=out_dir)

        assert res["metadata"]["n_patients"] == n_small
        assert res["metadata"]["n_trajectories"] == 3 * n_small
        assert res["conservation_and_anti_hacking_audit"]["physics_locked_twin"]["R_cons_max"] == 0.0

        json_path = out_dir / "results_virtual_trial.json"
        csv_path = out_dir / "patient_outcomes.csv"
        png_path = out_dir / "fig_virtual_clinical_trial.png"
        md_path = out_dir / "VIRTUAL_TRIAL_REPORT.md"
        for fpath in (json_path, csv_path, png_path, md_path):
            assert fpath.exists()

        parsed = _strict_json_loads(json_path.read_text(encoding="utf-8"))
        assert parsed["metadata"]["n_patients"] == n_small
        _assert_no_path_leaks(json_path.read_text(encoding="utf-8"), f"n{n_small}/results_virtual_trial.json")

        rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
        assert len(rows) == 3 * n_small
        for row in rows:
            assert float(row["R_cons_max"]) == 0.0
            assert int(row["nan_count"]) == 0
            assert int(row["neg_conc_count"]) == 0
            assert float(row["pH_min"]) >= DEFAULT_TWIN_PH_FLOOR
