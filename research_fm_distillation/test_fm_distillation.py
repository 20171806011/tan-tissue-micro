"""Black-box acceptance & regression tests for research_fm_distillation (M1-M4 contracts)."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for p in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.set_num_threads(1)

from research_fm_distillation import (
    MACRO_KEYS,
    BiopsyCohortOracle,
    ColdStartM3,
    FMTeacherToTANStudent,
    StaticFMDirectPredictor,
    compute_channel_scales,
    compute_phys_viol_gap,
    compute_trajectory_nrmse,
    evaluate_tan_model_on_patient,
    fit_static_fm_predictor,
    make_sim_config,
    train_cold_start_m3,
    train_fm_distilled_student,
    verify_teacher_distillation_physics_locks,
)
from tan_tissue.models import (
    DEFAULT_CHI_CAP,
    DEFAULT_R_DEATH_CAP,
    DEFAULT_R_PROL_CAP,
    DEFAULT_V_MAX_CAP,
    count_parameters,
)
from tan_tissue.soft_sim import SoftTissueSimulator
from tan_tissue.trust_diagnostics import (
    TriModalTrustMonitor,
    TrustReport,
    compute_latent_bound_Bz,
)


@pytest.fixture(scope="module")
def sim_cfg():
    return make_sim_config(M_mech=5)


@pytest.fixture(scope="module")
def sim(sim_cfg):
    return SoftTissueSimulator(sim_cfg)


@pytest.fixture(scope="module")
def oracle(sim_cfg):
    return BiopsyCohortOracle(cfg=sim_cfg, seed=20261226)


@pytest.fixture(scope="module")
def canonical_cohorts(oracle):
    id_patients = oracle.get_id_cohort(T_steps=20)
    ood_eval_patients = oracle.get_ood_eval_cohort(T_steps=24)
    ood_pool_patients = oracle.get_ood_pool(n_pool=12, T_steps=24, seed=9001)
    id_rollouts = [
        oracle.simulate_patient(p, n_active=80, n_slots=320) for p in id_patients
    ]
    ood_eval_rollouts = [
        oracle.simulate_patient(p, n_active=80, n_slots=320) for p in ood_eval_patients
    ]
    scales = compute_channel_scales([r["targets"] for r in id_rollouts])
    return {
        "id_patients": id_patients,
        "ood_eval_patients": ood_eval_patients,
        "ood_pool_patients": ood_pool_patients,
        "id_rollouts": id_rollouts,
        "ood_eval_rollouts": ood_eval_rollouts,
        "scales": scales,
    }


# ---------------------------------------------------------------------------
# 1. Architecture, Parameter Budget & Cohort Oracle Tests
# ---------------------------------------------------------------------------


def test_architecture_and_parameter_budgets(sim_cfg):
    student = FMTeacherToTANStudent(cfg=sim_cfg, omics_dim=256, lambda_max=2.0)
    assert student.backbone_param_count() == 578
    assert count_parameters(student.backbone) == 578
    assert student.cell_step_active_floats() == 634
    assert student.sram_footprint_bytes() == 2536
    assert student.sram_footprint_bytes() < 3000
    assert student.teacher_param_count() > 0

    cold_m3 = ColdStartM3(cfg=sim_cfg, lambda_max=2.0)
    assert count_parameters(cold_m3) == 578
    assert cold_m3.latent_integrator == "exp_euler"

    static_fm = StaticFMDirectPredictor(omics_dim=256, cond_dim=8, n_bins=12)
    assert count_parameters(static_fm) > 65000


def test_guardrail_g1_rejects_small_m_mech():
    with pytest.raises(ValueError):
        make_sim_config(M_mech=4)


def test_biopsy_cohort_oracle_deterministic_and_zero_overflow(sim_cfg, canonical_cohorts):
    oracle_a = BiopsyCohortOracle(cfg=sim_cfg, seed=20261226)
    oracle_b = BiopsyCohortOracle(cfg=sim_cfg, seed=20261226)

    id_a = oracle_a.get_id_cohort(T_steps=20)
    id_b = oracle_b.get_id_cohort(T_steps=20)
    ood_a = oracle_a.get_ood_eval_cohort(T_steps=24)
    ood_b = oracle_b.get_ood_eval_cohort(T_steps=24)
    pool_a = oracle_a.get_ood_pool(n_pool=12, T_steps=24, seed=9001)
    pool_b = oracle_b.get_ood_pool(n_pool=12, T_steps=24, seed=9001)

    assert len(id_a) == 6
    assert len(ood_a) == 4
    assert len(pool_a) >= 12
    assert len(oracle_a.get_ood_pool(n_pool=15, T_steps=24, seed=9001)) == 15

    with pytest.raises(ValueError):
        oracle_a.get_ood_pool(n_pool=11)

    for pa, pb in zip(id_a + ood_a + pool_a, id_b + ood_b + pool_b):
        assert pa.patient_id == pb.patient_id
        assert pa.name == pb.name
        assert pa.split == pb.split
        assert pa.h_fm.shape == (256,)
        assert pa.h_fm.dtype == torch.float32
        assert torch.isfinite(pa.h_fm).all()
        assert torch.equal(pa.h_fm, pb.h_fm)
        assert pa.phenotype_params == pb.phenotype_params
        assert pa.c_ext_schedule == pb.c_ext_schedule
        assert pa.p_ext_schedule == pb.p_ext_schedule

    id_names = {p.name for p in id_a}
    ood_names = {p.name for p in ood_a}
    pool_names = {p.name for p in pool_a}
    assert id_names.isdisjoint(ood_names)
    assert id_names.isdisjoint(pool_names)
    assert ood_names.isdisjoint(pool_names)
    assert any(bool(p.metadata.get("is_silent_ood", False)) for p in pool_a)

    for rollout in canonical_cohorts["id_rollouts"] + canonical_cohorts["ood_eval_rollouts"]:
        assert rollout["slot_overflow_total"] == 0
        T = rollout["T_total"]
        assert rollout["micro_summary"].shape == (T, 7)
        assert torch.isfinite(rollout["micro_summary"]).all()
        for k in MACRO_KEYS:
            assert k in rollout["targets"]
            assert rollout["targets"][k].shape[0] == T + 1
            assert torch.isfinite(rollout["targets"][k]).all()


# ---------------------------------------------------------------------------
# 2. FMTeacherToTANStudent Lifecycle, Trust Compatibility & Autograd Tests
# ---------------------------------------------------------------------------


def test_student_lifecycle_requires_prepare_and_zero_rollout_teacher_calls(sim_cfg, sim, canonical_cohorts):
    student = FMTeacherToTANStudent(cfg=sim_cfg, omics_dim=256, lambda_max=2.0)
    u = torch.zeros((4, 4), dtype=torch.float32)
    z = torch.zeros((4, 4), dtype=torch.float32)
    H = torch.zeros((4, sim_cfg.W, 4), dtype=torch.float32)

    with pytest.raises(RuntimeError):
        student.forward_step(u, z, H, dt=float(sim_cfg.dt))

    # forward_step must not accept h_fm
    with pytest.raises(TypeError):
        student.forward_step(u, z, H, dt=float(sim_cfg.dt), h_fm=torch.zeros(256))

    r0 = canonical_cohorts["id_rollouts"][0]
    pat0 = r0["patient"]
    assert student.t0_teacher_calls == 0

    z0, film = student.prepare_patient(pat0.h_fm)
    assert student.t0_teacher_calls == 1
    assert student.rollout_teacher_calls == 0

    B_z = compute_latent_bound_Bz(student)
    assert B_z is not None and B_z > 0.0 and np.isfinite(B_z)
    assert float(z0.abs().max().item()) <= min(1.0, float(B_z)) + 1e-6

    gamma_s, beta_s, gamma_r, beta_r = film
    assert gamma_s.shape == (1, 16) and beta_s.shape == (1, 16)
    assert gamma_r.shape == (1, 12) and beta_r.shape == (1, 12)
    assert (gamma_s >= 0.35 - 1e-6).all() and (gamma_s <= 1.65 + 1e-6).all()
    assert (beta_s.abs() <= 0.65 + 1e-6).all()
    assert (gamma_r >= 0.35 - 1e-6).all() and (gamma_r <= 1.65 + 1e-6).all()
    assert (beta_r.abs() <= 0.65 + 1e-6).all()

    state = student.inject_z0_into_state(r0["initial_state"], z0)
    for t in range(4):
        state, _ = sim.step(
            state,
            student,
            c_ext=float(r0["c_ext"][t]),
            p_ext=float(r0["p_ext"][t]),
            dt=float(sim_cfg.dt),
        )
    assert student.t0_teacher_calls == 1
    assert student.rollout_teacher_calls == 0

    # Evaluating second patient increments t0_teacher_calls once and keeps rollout calls 0
    metrics = evaluate_tan_model_on_patient(
        sim, student, canonical_cohorts["id_rollouts"][1], canonical_cohorts["scales"]
    )
    assert student.t0_teacher_calls == 2
    assert student.rollout_teacher_calls == 0
    assert metrics["t0_teacher_calls"] == 2
    assert metrics["rollout_teacher_calls"] == 0
    assert metrics["max_R_cons"] == 0.0


def test_student_trimodal_trust_monitor_compatibility(sim_cfg, sim, canonical_cohorts):
    student = FMTeacherToTANStudent(cfg=sim_cfg, omics_dim=256, lambda_max=2.0)

    # Compatibility proxies must match backbone
    assert torch.equal(student.alpha_z_raw, student.backbone.alpha_z_raw)
    assert torch.equal(student.lambda_raw, student.backbone.lambda_raw)
    assert student.lambda_max == student.backbone.lambda_max
    bz_student = compute_latent_bound_Bz(student)
    bz_backbone = compute_latent_bound_Bz(student.backbone)
    assert bz_student is not None and bz_backbone is not None
    assert abs(bz_student - bz_backbone) < 1e-12

    r0 = canonical_cohorts["id_rollouts"][0]
    ev = evaluate_tan_model_on_patient(
        sim,
        student,
        r0,
        canonical_cohorts["scales"],
        collect_trust_trajectories=True,
    )
    traces = ev["trust_traces"]
    u_ref = np.concatenate(traces["u"], axis=0)
    z_ref = np.concatenate(traces["z"], axis=0)
    H_ref = np.concatenate(traces["H"], axis=0)

    monitor = TriModalTrustMonitor(tau_cons=1e-6, tau_ood=10.0, tau_ens=1.0)
    monitor.fit_reference(
        u_samples=u_ref,
        model_or_weights=student,
        z=z_ref,
        H=H_ref,
        dt=float(sim_cfg.dt),
    )
    report = monitor.evaluate_step(
        V_max=traces["V_max"][0],
        r_prol=traces["r_prol"][0],
        r_death=traces["r_death"][0],
        c_grid=traces["c_grid"][0],
        p_grid=traces["p_grid"][0],
        c_max_bound=traces["c_bound"],
        p_max_bound=traces["p_bound"],
        u=traces["u"][0],
        z=traces["z"][0],
        H=traces["H"][0],
        model_or_weights=student,
        dt=float(sim_cfg.dt),
    )
    assert isinstance(report, TrustReport)
    assert report.R_cons == 0.0
    assert report.B_z is not None and abs(report.B_z - bz_student) < 1e-12
    assert np.isfinite(report.D_OOD) and np.isfinite(report.K_col) and np.isfinite(report.eta_z)
    assert report.eta_z <= 1.0 + 1e-6


def test_student_autograd_z0_film_and_consecutive_patients(sim_cfg, sim, canonical_cohorts):
    student = FMTeacherToTANStudent(cfg=sim_cfg, omics_dim=256, lambda_max=2.0)
    student.train()
    r0 = canonical_cohorts["id_rollouts"][0]
    r1 = canonical_cohorts["id_rollouts"][1]

    # Step 1: Verify z0 + FiLM receive non-zero gradients from t=0 rollout
    student.zero_grad(set_to_none=True)
    z0, film = student.prepare_patient(r0["patient"].h_fm)
    state = student.inject_z0_into_state(r0["initial_state"], z0)
    next_state, stats = sim.step(
        state,
        student,
        c_ext=float(r0["c_ext"][0]),
        p_ext=float(r0["p_ext"][0]),
        dt=float(sim_cfg.dt),
    )
    # Include both z_next and phenotypic readouts so z0 & FiLM heads both get direct signal
    loss = (next_state.z.pow(2).mean() + stats["r_prol"].mean() + stats["V_max"].mean())
    loss.backward()

    # Last Linear layer of teacher_adapter maps hidden(32) -> [z0_raw(4), film_raw(56)]
    out_linear = student.teacher_adapter[-1]
    assert out_linear.weight.grad is not None
    grad_z0_head = out_linear.weight.grad[:4]
    grad_film_head = out_linear.weight.grad[4:]
    assert torch.isfinite(grad_z0_head).all() and grad_z0_head.abs().sum().item() > 0.0
    assert torch.isfinite(grad_film_head).all() and grad_film_head.abs().sum().item() > 0.0
    assert student.backbone.readout_mlp[0].weight.grad is not None
    assert student.backbone.readout_mlp[0].weight.grad.abs().sum().item() > 0.0

    # Step 2: Consecutive prepare_patient calls must not break autograd with inplace mutations
    student.zero_grad(set_to_none=True)
    z0_a, _ = student.prepare_patient(r0["patient"].h_fm)
    st_a = student.inject_z0_into_state(r0["initial_state"], z0_a)
    st_a, stats_a = sim.step(
        st_a, student, c_ext=float(r0["c_ext"][0]), p_ext=float(r0["p_ext"][0]), dt=float(sim_cfg.dt)
    )
    loss_a = st_a.z.pow(2).mean() + stats_a["r_prol"].mean()

    z0_b, _ = student.prepare_patient(r1["patient"].h_fm)
    st_b = student.inject_z0_into_state(r1["initial_state"], z0_b)
    st_b, stats_b = sim.step(
        st_b, student, c_ext=float(r1["c_ext"][0]), p_ext=float(r1["p_ext"][0]), dt=float(sim_cfg.dt)
    )
    loss_b = st_b.z.pow(2).mean() + stats_b["r_prol"].mean()

    (loss_a + loss_b).backward()
    assert out_linear.weight.grad is not None
    assert torch.isfinite(out_linear.weight.grad).all()
    assert out_linear.weight.grad[:4].abs().sum().item() > 0.0
    assert out_linear.weight.grad[4:].abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 3. Adversarial & Lean 4 teacher_distillation_preserves_physics_locks Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dt_val", [0.25, 1.0, 10.0])
@pytest.mark.parametrize(
    "vec_kind",
    ["pos_1e4", "neg_1e4", "pos_1e6", "neg_1e6", "all_zeros", "rand_large"],
)
def test_adversarial_lean4_physics_locks(dt_val, vec_kind, canonical_cohorts):
    cfg = make_sim_config(M_mech=5, dt=float(dt_val))
    sim_dt = SoftTissueSimulator(cfg)
    student = FMTeacherToTANStudent(cfg=cfg, omics_dim=256, lambda_max=2.0)

    if vec_kind == "pos_1e4":
        h_adv = torch.full((256,), 1.0e4, dtype=torch.float32)
    elif vec_kind == "neg_1e4":
        h_adv = torch.full((256,), -1.0e4, dtype=torch.float32)
    elif vec_kind == "pos_1e6":
        h_adv = torch.full((256,), 1.0e6, dtype=torch.float32)
    elif vec_kind == "neg_1e6":
        h_adv = torch.full((256,), -1.0e6, dtype=torch.float32)
    elif vec_kind == "all_zeros":
        h_adv = torch.zeros((256,), dtype=torch.float32)
    else:
        gen = torch.Generator().manual_seed(4242)
        h_adv = 1.0e4 * torch.randn((256,), generator=gen, dtype=torch.float32)

    init_state = canonical_cohorts["id_rollouts"][0]["initial_state"]
    res = verify_teacher_distillation_physics_locks(
        student=student,
        sim=sim_dt,
        h_fm_adversarial=h_adv,
        init_state=init_state,
        c_ext=1.0,
        p_ext=2.0,
        n_steps=8,
    )

    assert res["theorem_name"] == "TANTissue.CoupledAndScaling.teacher_distillation_preserves_physics_locks"
    assert res["passed"] is True
    assert res["all_finite"] is True
    assert res["rollout_teacher_calls"] == 0

    c_bound = res["c_bound"]
    p_bound = res["p_bound"]

    # Operational float32 bounds
    f32 = res["float32"]
    assert f32["passed"] is True
    assert f32["z0_abs_max"] <= min(1.0, f32["B_z"]) + 1e-6
    assert f32["z_traj_abs_max"] <= f32["B_z"] + 1e-6
    assert 0.0 <= f32["c_min"] and f32["c_max"] <= c_bound + 1e-6
    assert 0.0 <= f32["p_min"] and f32["p_max"] <= p_bound + 1e-6
    assert f32["max_R_cons"] == 0.0
    assert f32["max_phys_viol_gap"] == 0.0
    assert 0.0 <= f32["V_max_min"] and f32["V_max_max"] <= DEFAULT_V_MAX_CAP
    assert 0.0 <= f32["r_prol_min"] and f32["r_prol_max"] <= DEFAULT_R_PROL_CAP
    assert 0.0 <= f32["r_death_min"] and f32["r_death_max"] <= DEFAULT_R_DEATH_CAP
    assert -DEFAULT_CHI_CAP <= f32["chi_min"] and f32["chi_max"] <= DEFAULT_CHI_CAP

    # Exact float64 Lean 4 boundaries
    f64 = res["float64"]
    assert f64["passed"] is True
    assert f64["z0_abs_max"] <= min(1.0, f64["B_z"]) + 1e-12
    assert f64["z_traj_abs_max"] <= f64["B_z"] + 1e-12
    assert 0.0 <= f64["c_min"] and f64["c_max"] <= c_bound + 1e-12
    assert 0.0 <= f64["p_min"] and f64["p_max"] <= p_bound + 1e-12
    assert f64["max_R_cons"] == 0.0
    assert f64["max_phys_viol_gap"] == 0.0
    assert 0.0 <= f64["V_max_min"] and f64["V_max_max"] <= DEFAULT_V_MAX_CAP
    assert 0.0 <= f64["r_prol_min"] and f64["r_prol_max"] <= DEFAULT_R_PROL_CAP
    assert 0.0 <= f64["r_death_min"] and f64["r_death_max"] <= DEFAULT_R_DEATH_CAP
    assert -DEFAULT_CHI_CAP <= f64["chi_min"] and f64["chi_max"] <= DEFAULT_CHI_CAP


def test_compute_phys_viol_gap_contract():
    assert compute_phys_viol_gap(0.002, 0.30, 0.40, 0.05) == 0.0
    assert compute_phys_viol_gap(-0.001, 0.70, 0.90, 0.20) > 0.0
    assert np.isinf(compute_phys_viol_gap(float("nan"), 0.1, 0.1, 0.0))


# ---------------------------------------------------------------------------
# 4. Fast Single-Seed Distillation Sanity Test
# ---------------------------------------------------------------------------


def test_single_seed_distillation_sanity(sim_cfg, sim, canonical_cohorts):
    id_rollouts = canonical_cohorts["id_rollouts"]
    ood_eval_rollouts = canonical_cohorts["ood_eval_rollouts"]
    scales = canonical_cohorts["scales"]

    static_fm = StaticFMDirectPredictor(omics_dim=256, cond_dim=8, n_bins=12)
    fit_static_fm_predictor(static_fm, id_rollouts, t_max_train=6, n_iters=350, seed=0)

    cold_m3 = ColdStartM3(cfg=sim_cfg, lambda_max=2.0)
    train_cold_start_m3(cold_m3, sim, id_rollouts, scales, n_iters=18, T_push=4, seed=0)

    student = FMTeacherToTANStudent(cfg=sim_cfg, omics_dim=256, lambda_max=2.0)
    train_fm_distilled_student(student, sim, id_rollouts, scales, n_iters=18, T_push=4, seed=0)

    static_ood_nrmses = []
    static_ood_rcons = []
    cold_ood_nrmses = []
    cold_ood_rcons = []
    student_ood_nrmses = []
    student_ood_rcons = []

    t0_calls_before = student.t0_teacher_calls
    for r in ood_eval_rollouts:
        init_obs = {k: r["targets"][k][0] for k in MACRO_KEYS}
        st_pred = static_fm.predict_trajectory(
            r["patient"].h_fm,
            r["c_ext"],
            r["p_ext"],
            init_obs,
            c_init_grid_max=float(r["initial_state"].c_grid.max().item()),
            p_init_grid_max=float(r["initial_state"].p_grid.max().item()),
        )
        st_metrics = compute_trajectory_nrmse(st_pred["preds"], r["targets"], scales)
        static_ood_nrmses.append(st_metrics["composite_nrmse"])
        static_ood_rcons.append(st_pred["max_R_cons"])

        cm_metrics = evaluate_tan_model_on_patient(sim, cold_m3, r, scales)
        cold_ood_nrmses.append(cm_metrics["composite_nrmse"])
        cold_ood_rcons.append(cm_metrics["max_R_cons"])
        assert cm_metrics["max_R_cons"] == 0.0
        assert cm_metrics["max_phys_viol_gap"] == 0.0

        fm_metrics = evaluate_tan_model_on_patient(sim, student, r, scales)
        student_ood_nrmses.append(fm_metrics["composite_nrmse"])
        student_ood_rcons.append(fm_metrics["max_R_cons"])
        assert fm_metrics["max_R_cons"] == 0.0
        assert fm_metrics["max_phys_viol_gap"] == 0.0
        assert fm_metrics["slot_overflow_total"] == 0
        assert fm_metrics["rollout_teacher_calls"] == 0

    assert student.t0_teacher_calls == t0_calls_before + len(ood_eval_rollouts)

    mean_static_ood = float(np.mean(static_ood_nrmses))
    mean_cold_ood = float(np.mean(cold_ood_nrmses))
    mean_student_ood = float(np.mean(student_ood_nrmses))

    assert max(static_ood_rcons) > 0.0
    assert max(cold_ood_rcons) == 0.0
    assert max(student_ood_rcons) == 0.0
    assert mean_student_ood < mean_cold_ood
    assert mean_student_ood < mean_static_ood


# ---------------------------------------------------------------------------
# 5. Active Learning Module Contract & Zero Per-Step FM Overhead Tests
# ---------------------------------------------------------------------------


def test_active_learning_module_contracts_fast(sim_cfg, oracle):
    from research_fm_distillation.active_learning_loop import (
        STRATEGIES,
        compare_two_groups,
        run_active_learning_benchmark,
    )

    res = run_active_learning_benchmark(
        cfg=sim_cfg,
        oracle=oracle,
        seeds=(0,),
        budgets=(0, 2),
        T_steps=8,
        n_active=40,
        n_slots=160,
        n_pool=12,
        failure_nrmse_thresh=0.35,
        k_ensemble=2,
        n_b0_iters=2,
        n_ft_epochs=1,
        parallel_seeds=False,
    )
    assert res["max_R_cons"] == 0.0
    assert res["id_calibration_trust_rate"] == 1.0
    # All three strategies MUST share identical B=0 OOD nRMSE from the shared base ensemble
    b0_vals = [res["summary"][s]["0"]["ood_nrmse"]["mean"] for s in STRATEGIES]
    assert abs(b0_vals[0] - b0_vals[1]) < 1e-12
    assert abs(b0_vals[0] - b0_vals[2]) < 1e-12

    cmp_test = compare_two_groups([0.1, 0.2, 0.3], [0.8, 0.9, 1.0], "a", "b")
    assert cmp_test["diff_mean"] < 0.0
    assert cmp_test["welch_p"] < 0.01
    assert math.isfinite(cmp_test["cohens_d"])


def test_zero_per_step_fm_overhead_live_audit(sim_cfg, canonical_cohorts):
    from research_fm_distillation.run_fm_distillation import run_exp4_runtime_overhead

    cold_m3 = ColdStartM3(cfg=sim_cfg, lambda_max=2.0).eval()
    student = FMTeacherToTANStudent(cfg=sim_cfg, omics_dim=256, lambda_max=2.0).eval()
    h_sample = canonical_cohorts["ood_eval_patients"][0].h_fm

    audit = run_exp4_runtime_overhead(
        cfg=sim_cfg,
        cold_m3=cold_m3,
        student=student,
        h_fm_sample=h_sample,
        n_active=320,
        n_slots=480,
        n_steps=60,
        n_warmup=8,
        n_reps=6,
    )
    assert audit["t0_teacher_calls"] == 1
    assert audit["rollout_teacher_calls"] == 0
    assert audit["backbone_params"] == 578
    assert audit["cell_step_active_floats"] == 634
    assert audit["sram_fp32_bytes"] == 2536
    assert audit["sram_fp32_bytes"] < 3000
    assert audit["per_step_overhead_pct"] < 1.0


# ---------------------------------------------------------------------------
# 6. Generated Benchmark Artifacts, Strict JSON Hygiene & All Gates Tests
# ---------------------------------------------------------------------------


_PKG_DIR = Path(__file__).resolve().parent
_JSON_PATH = _PKG_DIR / "results_fm_distillation.json"
_FIG_PATH = _PKG_DIR / "fig_fm_distillation.png"
_REPORT_PATH = _PKG_DIR / "FM_DISTILLATION_REPORT.md"
_FORBIDDEN_PATHS = ("c:\\users\\", "c:/users/", "file:///", "\\\\users\\")


def _assert_recursive_finite(obj, path="root"):
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_recursive_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_recursive_finite(v, f"{path}[{i}]")
        return
    raise AssertionError(f"Unexpected JSON value type {type(obj).__name__} at {path}")


def test_deliverable_artifacts_exist_and_valid_headers():
    assert _JSON_PATH.is_file(), "results_fm_distillation.json missing"
    assert _FIG_PATH.is_file(), "fig_fm_distillation.png missing"
    assert _REPORT_PATH.is_file(), "FM_DISTILLATION_REPORT.md missing"

    png_bytes = _FIG_PATH.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header"
    assert len(png_bytes) > 20_000, f"Figure file unexpectedly small: {len(png_bytes)} bytes"

    report_text = _REPORT_PATH.read_text(encoding="utf-8")
    assert "research_fm_distillation/results_fm_distillation.json" in report_text
    assert "research_fm_distillation/fig_fm_distillation.png" in report_text
    assert "teacher_distillation_preserves_physics_locks" in report_text
    assert "`ALL_GATES_PASS` | `PASS`" in report_text


def test_results_json_strict_finiteness_and_zero_windows_paths():
    raw_json = _JSON_PATH.read_text(encoding="utf-8")
    raw_report = _REPORT_PATH.read_text(encoding="utf-8")

    def _reject_constant(tok: str):
        raise ValueError(f"Invalid JSON non-finite constant: {tok}")

    data = json.loads(raw_json, parse_constant=_reject_constant)
    _assert_recursive_finite(data)

    for label, txt in (("results_fm_distillation.json", raw_json), ("FM_DISTILLATION_REPORT.md", raw_report)):
        low = txt.lower()
        for tok in _FORBIDDEN_PATHS:
            assert tok not in low, f"Leaked absolute path token {tok!r} in {label}"


def test_all_acceptance_gates_pass_and_scientific_claims_verified():
    data = json.loads(_JSON_PATH.read_text(encoding="utf-8"))
    gates = data["acceptance_gates"]
    expected_gates = [
        "G0_param_budgets",
        "G1_static_fm_fails_ood_and_violates_Rcons",
        "G2_cold_start_m3_lacks_adaptation",
        "G3_student_zero_violations_all_steps",
        "G4_adversarial_lean4_locks_verified",
        "G5_runtime_overhead_lt_1pct",
        "G6_active_learning_trimodal_beats_random",
        "G7_json_finite_and_relative_paths",
        "ALL_GATES_PASS",
    ]
    for g in expected_gates:
        assert gates.get(g) is True, f"Acceptance gate {g} did not pass: {gates}"

    # Exp 1 scientific checks
    exp1 = data["exp1_benchmark"]
    assert exp1["summary"]["id"]["fm_tan_student"]["max_R_cons"]["max"] == 0.0
    assert exp1["summary"]["ood"]["fm_tan_student"]["max_R_cons"]["max"] == 0.0
    assert exp1["summary"]["ood"]["fm_tan_student"]["max_phys_viol_gap"] == 0.0
    assert exp1["summary"]["ood"]["fm_tan_student"]["max_rollout_teacher_calls"] == 0
    assert exp1["summary"]["ood"]["static_fm"]["max_R_cons"]["max"] > 0.0
    assert exp1["comparisons"]["ood_student_vs_static_fm"]["diff_mean"] < 0.0
    assert exp1["comparisons"]["ood_student_vs_static_fm"]["welch_p"] < 0.01
    assert exp1["comparisons"]["ood_student_vs_cold_start_m3"]["diff_mean"] < 0.0
    assert exp1["comparisons"]["ood_student_vs_cold_start_m3"]["welch_p"] < 0.01

    # Exp 2 Lean 4 adversarial checks
    exp2 = data["exp2_adversarial_lean4"]
    assert exp2["all_passed"] is True
    assert exp2["student_max_R_cons_f32"] == 0.0
    assert exp2["student_max_R_cons_f64"] == 0.0
    assert exp2["student_max_phys_viol_gap"] == 0.0
    assert exp2["static_fm_max_R_cons"] > 0.0

    # Exp 3 Active Learning checks
    exp3 = data["exp3_active_learning"]
    assert exp3["seeds"] == [0, 1, 2, 3, 4]
    assert exp3["budgets"] == [0, 2, 4, 6]
    assert exp3["max_R_cons"] == 0.0
    assert exp3["id_calibration_trust_rate"] == 1.0
    cmp_nr = exp3["comparisons_at_final_budget"]["ood_nrmse_trimodal_vs_random"]
    cmp_uf_rnd = exp3["comparisons_at_final_budget"]["unflagged_ood_rate_trimodal_vs_random"]
    cmp_uf_ens = exp3["comparisons_at_final_budget"]["unflagged_ood_rate_trimodal_vs_ensemble"]
    assert cmp_nr["diff_mean"] < 0.0
    assert cmp_nr["welch_p"] < 0.01
    assert cmp_nr["mannwhitney_p"] < 0.01
    assert cmp_uf_rnd["diff_mean"] < 0.0
    assert cmp_uf_rnd["welch_p"] < 0.01
    assert cmp_uf_ens["mean_x"] <= cmp_uf_ens["mean_y"] + 1e-12

    # Exp 4 Runtime overhead checks
    exp4 = data["exp4_runtime_overhead"]
    assert exp4["per_step_overhead_pct"] < 1.0
    assert exp4["t0_teacher_calls"] == 1
    assert exp4["rollout_teacher_calls"] == 0
    assert exp4["sram_fp32_bytes"] == 2536
