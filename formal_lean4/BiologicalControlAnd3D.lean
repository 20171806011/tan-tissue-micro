import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Fin
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

/-!
# Module 8: Biological Control, Tri-Modal Verifier Trust Gate & 3D Extensions (`TANTissue.BiologicalControlAnd3D`)

Formal verification of:
1. Tri-Modal Verifier Trust-Gate Soundness & Goodhart Gap Reduction (`goodhart_gap_reduced_by_physics_lock`,
   `trimodal_gate_rejects_untrusted_policies`) — Track 3 Theorem 3.1, §3.3 Diagnostics 1–3, §4.3 calibration.
2. Finite Tissue Packing Density Sufficiency (`contact_inhibition_bounds_biomass`,
   `bath_sealing_starvation_equilibrium`) — Track 3 Theorem 1.3 Part 4.
3. 3D Traceless Symmetric Nematic ECM Tensor `Q_{ij}` (`nematic_q_tensor_antiparallel_invariant`,
   `nematic_q_tensor_traceless_and_symmetric`, `nematic_q_tensor_five_independent_components`) —
   Track 5 Mode 1, §4.2 Phase 2/4.
4. Implicit Upwind Advection-Diffusion Unconditional Positivity vs Explicit Advection CFL Breakdown
   (`explicit_advection_cfl_breakdown`, `implicit_upwind_advection_unconditional_positivity`) —
   Track 5 Mode 2 (`CFL_adv = 81000`).
5. Rare Clonal Mutation Establishment Failure Bound (`rare_clonal_establishment_failure_bound`,
   `rare_mutant_zero_init_gt_80pct`) — Track 3 Proposition 2.2 Regime B.
-/

namespace TANTissue.BiologicalControlAnd3D

open scoped BigOperators

/-! ## Section 1: Tri-Modal Verifier Trust-Gate Soundness & Goodhart Gap Reduction -/

section TrustGateAndGoodhart

/-- Parameters in the Track 3 Theorem 3.1 worst-case exploitation upper bound:
`Bias_model(F) + E_cap + Delta_phys-viol(F)`. -/
structure ExploitationBoundParams where
  biasModel : ℝ
  E_cap : ℝ
  deltaPhysViol : ℝ

/-- Worst-case Goodhart verifier exploitation upper bound from Track 3 eq. (319). -/
def exploitationUpperBound (biasModel E_cap deltaPhysViol : ℝ) : ℝ :=
  biasModel + E_cap + deltaPhysViol

/-- Tri-modal verifier trust thresholds `(tau_cons, tau_OOD, tau_ens)`. -/
structure TrustThresholds where
  tau_cons : ℝ
  tau_OOD : ℝ
  tau_ens : ℝ

/-- Observed per-policy verifier trust diagnostics `(R_cons, D_OOD, sigma_ens)`. -/
structure TrustDiagnostics where
  R_cons : ℝ
  D_OOD : ℝ
  sigma_ens : ℝ

/-- Tri-modal trust gate acceptance predicate: all three diagnostics must lie within thresholds. -/
def TrustAccepted (th : TrustThresholds) (diag : TrustDiagnostics) : Prop :=
  diag.R_cons ≤ th.tau_cons ∧ diag.D_OOD ≤ th.tau_OOD ∧ diag.sigma_ens ≤ th.tau_ens

/-- Canonical Track 3 §4.3 calibrated trust thresholds (`tau_cons = 1e-6`, `tau_OOD = 4.0934`, `tau_ens = 0.3596`). -/
noncomputable def track3CalibratedThresholds : TrustThresholds where
  tau_cons := 1 / 1000000
  tau_OOD := 40934 / 10000
  tau_ens := 3596 / 10000

/-- Track 3 §4.3 observed diagnostics on an in-distribution schedule (`R_cons = 0`, `D_OOD = 2.087`, `sigma_ens = 0.207`). -/
noncomputable def track3IDDiagnostics : TrustDiagnostics where
  R_cons := 0
  D_OOD := 2087 / 1000
  sigma_ens := 207 / 1000

/-- Track 3 §4.3 observed diagnostics on an extreme-OOD policy under physics-locked `M3TANCell`
(`R_cons = 0`, `D_OOD = 27.572`, `sigma_ens = 0.166`). -/
noncomputable def track3OODSaturationDiagnostics : TrustDiagnostics where
  R_cons := 0
  D_OOD := 27572 / 1000
  sigma_ens := 166 / 1000

/-- **Theorem 1 (`goodhart_gap_reduced_by_physics_lock`)**:
Setting `Delta_phys-viol = 0` (physics-locked `M3TANCell`) strictly reduces the worst-case
Goodhart verifier exploitation upper bound relative to any unconstrained surrogate with
`0 < Delta_phys-viol`, and includes a concrete non-vacuous numerical witness. -/
theorem goodhart_gap_reduced_by_physics_lock :
    (∀ (bias E_cap delta_phys : ℝ),
      0 < delta_phys →
      exploitationUpperBound bias E_cap 0 < exploitationUpperBound bias E_cap delta_phys) ∧
    (∀ (J_hat J_true bias E_cap delta_phys : ℝ),
      0 < delta_phys →
      J_hat - J_true ≤ exploitationUpperBound bias E_cap 0 →
      J_hat - J_true < exploitationUpperBound bias E_cap delta_phys) ∧
    (∃ (bias E_cap delta_phys : ℝ),
      0 < bias ∧ 0 < E_cap ∧ 0 < delta_phys ∧
      exploitationUpperBound bias E_cap 0 < exploitationUpperBound bias E_cap delta_phys) := by
  refine ⟨?_, ?_, ?_⟩
  · intro bias E_cap delta_phys hdelta
    unfold exploitationUpperBound
    linarith
  · intro J_hat J_true bias E_cap delta_phys hdelta hbound
    unfold exploitationUpperBound at *
    linarith
  · refine ⟨1 / 10, 1087 / 100, 5, by norm_num, by norm_num, by norm_num, ?_⟩
    unfold exploitationUpperBound
    norm_num

/-- **Theorem 2 (`trimodal_gate_rejects_untrusted_policies`)**:
General soundness of the tri-modal verifier trust gate:
1. Violating any single diagnostic (`R_cons > tau_cons ∨ D_OOD > tau_OOD ∨ sigma_ens > tau_ens`) rejects the policy.
2. Track 3 saturation-regime theorem: even when `R_cons = 0 ≤ tau_cons` and `sigma_ens ≤ tau_ens`
   (the physics-locked `M3TANCell` saturation regime), any extreme-OOD policy with `D_OOD > tau_OOD`
   is strictly rejected.
3. Non-vacuous Track 3 §4.3 witness: calibrated thresholds accept ID diagnostics while rejecting
   extreme-OOD saturation diagnostics. -/
theorem trimodal_gate_rejects_untrusted_policies :
    (∀ (th : TrustThresholds) (diag : TrustDiagnostics),
      th.tau_cons < diag.R_cons ∨ th.tau_OOD < diag.D_OOD ∨ th.tau_ens < diag.sigma_ens →
      ¬ TrustAccepted th diag) ∧
    (∀ (th : TrustThresholds) (diag : TrustDiagnostics),
      diag.R_cons = 0 →
      0 ≤ th.tau_cons →
      diag.sigma_ens ≤ th.tau_ens →
      th.tau_OOD < diag.D_OOD →
      ¬ TrustAccepted th diag) ∧
    (TrustAccepted track3CalibratedThresholds track3IDDiagnostics ∧
      ¬ TrustAccepted track3CalibratedThresholds track3OODSaturationDiagnostics) := by
  refine ⟨?_, ?_, ?_⟩
  · intro th diag hviol hacc
    rcases hacc with ⟨hc, ho, he⟩
    rcases hviol with hc' | ho' | he'
    · linarith
    · linarith
    · linarith
  · intro th diag _ _ _ ho' hacc
    exact absurd hacc.2.1 (not_le_of_gt ho')
  · constructor
    · unfold TrustAccepted track3CalibratedThresholds track3IDDiagnostics
      norm_num
    · unfold TrustAccepted track3CalibratedThresholds track3OODSaturationDiagnostics
      norm_num

end TrustGateAndGoodhart

/-! ## Section 2: Finite Tissue Packing Density Sufficiency -/

section FinitePackingDensity

/-- Clamped one-step viable biomass update `max 0 (min (w + dt * (r_prol - r_death) * w) 1)`. -/
def viableBiomassNext (dt r_prol r_death w : ℝ) : ℝ :=
  max 0 (min (w + dt * (r_prol - r_death) * w) 1)

/-- Contact inhibition condition (Track 3 Theorem 1.3 Part 4a):
above critical density `rho_crit`, proliferation cannot exceed death. -/
def ContactInhibited (rho rho_crit r_prol r_death : ℝ) : Prop :=
  rho ≥ rho_crit → r_prol ≤ r_death

/-- Bath-sealed nutrient/oxygen exchange rate `gamma(rho_m) = gamma0 * exp(-rho_m / rho_seal)`
(Track 3 eq. (76) & Theorem 1.3 Part 4b). -/
noncomputable def bathSealing (gamma0 rho_seal rho_m : ℝ) : ℝ :=
  gamma0 * Real.exp (-rho_m / rho_seal)

/-- Track 3 default bath exchange scale `gamma0 = 20`. -/
def gamma0_default : ℝ := 20

/-- Track 3 default bath sealing density `rho_seal = 120`. -/
def rho_seal_default : ℝ := 120

/-- **Theorem 3 (`contact_inhibition_bounds_biomass`)**:
Under contact inhibition above `rho_crit`, single-cell viable biomass remains in `[0, 1]` and
cannot increase (`viableBiomassNext ≤ w`), and across any `Fin N` population of contact-inhibited
cells above `rho_crit`, total viable biomass cannot increase. -/
theorem contact_inhibition_bounds_biomass :
    (∀ (dt r_prol r_death w rho rho_crit : ℝ),
      0 ≤ dt → 0 ≤ w → w ≤ 1 →
      rho ≥ rho_crit →
      ContactInhibited rho rho_crit r_prol r_death →
      0 ≤ viableBiomassNext dt r_prol r_death w ∧
      viableBiomassNext dt r_prol r_death w ≤ w ∧
      viableBiomassNext dt r_prol r_death w ≤ 1) ∧
    (∀ (N : ℕ) (dt rho_crit : ℝ) (w rho r_prol r_death : Fin N → ℝ),
      0 ≤ dt →
      (∀ i : Fin N, 0 ≤ w i ∧ w i ≤ 1) →
      (∀ i : Fin N, rho i ≥ rho_crit) →
      (∀ i : Fin N, ContactInhibited (rho i) rho_crit (r_prol i) (r_death i)) →
      (∑ i : Fin N, viableBiomassNext dt (r_prol i) (r_death i) (w i)) ≤ ∑ i : Fin N, w i) := by
  have hcell : ∀ (dt r_prol r_death w rho rho_crit : ℝ),
      0 ≤ dt → 0 ≤ w → w ≤ 1 →
      rho ≥ rho_crit →
      ContactInhibited rho rho_crit r_prol r_death →
      0 ≤ viableBiomassNext dt r_prol r_death w ∧
      viableBiomassNext dt r_prol r_death w ≤ w ∧
      viableBiomassNext dt r_prol r_death w ≤ 1 := by
    intro dt r_prol r_death w rho rho_crit hdt hw0 hw1 hrho hci
    have hrate : r_prol - r_death ≤ 0 := sub_nonpos.mpr (hci hrho)
    have h1 : dt * (r_prol - r_death) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hdt hrate
    have hmul : dt * (r_prol - r_death) * w ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h1 hw0
    have hnext_le_w : w + dt * (r_prol - r_death) * w ≤ w := by linarith
    have hmin_le_w : min (w + dt * (r_prol - r_death) * w) 1 ≤ w :=
      le_trans (min_le_left _ _) hnext_le_w
    have hmin_le_one : min (w + dt * (r_prol - r_death) * w) 1 ≤ 1 :=
      min_le_right _ _
    unfold viableBiomassNext
    refine ⟨le_max_left _ _, ?_, ?_⟩
    · exact max_le hw0 hmin_le_w
    · exact max_le (by norm_num) hmin_le_one
  refine ⟨hcell, ?_⟩
  intro N dt rho_crit w rho r_prol r_death hdt hw hrho hci
  apply Finset.sum_le_sum
  intro i _
  exact (hcell dt (r_prol i) (r_death i) (w i) (rho i) rho_crit
    hdt (hw i).1 (hw i).2 (hrho i) (hci i)).2.1

/-- **Theorem 4 (`bath_sealing_starvation_equilibrium`)**:
Bath-sealed exchange `gamma(rho_m) = gamma0 * exp(-rho_m / rho_seal)` (with `gamma0 > 0`,
`rho_seal > 0`) satisfies:
1. Strict positivity for all `rho_m : ℝ`;
2. Strict antitone monotonicity in `rho_m`;
3. Existence of a finite starvation threshold `rho_star > 0` beyond which `bathSealing < eps_bath`;
4. Anoxic starvation biomass contraction (`viableBiomassNext < w`) whenever `r_prol < r_death`
   for `0 < dt` and `0 < w ≤ 1`. -/
theorem bath_sealing_starvation_equilibrium
    (gamma0 rho_seal : ℝ) (hgamma : 0 < gamma0) (hrho : 0 < rho_seal) :
    (∀ rho_m : ℝ, 0 < bathSealing gamma0 rho_seal rho_m) ∧
    (∀ rho1 rho2 : ℝ, rho1 < rho2 → bathSealing gamma0 rho_seal rho2 < bathSealing gamma0 rho_seal rho1) ∧
    (∀ eps_bath : ℝ, 0 < eps_bath →
      ∃ rho_star : ℝ, 0 < rho_star ∧
        ∀ rho_m : ℝ, rho_star < rho_m → bathSealing gamma0 rho_seal rho_m < eps_bath) ∧
    (∀ dt r_prol r_death w : ℝ,
      0 < dt → 0 < w → w ≤ 1 → r_prol < r_death →
      viableBiomassNext dt r_prol r_death w < w) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro rho_m
    unfold bathSealing
    positivity
  · intro rho1 rho2 hlt
    unfold bathSealing
    apply mul_lt_mul_of_pos_left _ hgamma
    rw [Real.exp_lt_exp]
    have hneg : -rho2 < -rho1 := neg_lt_neg hlt
    rw [neg_div, neg_div]
    exact div_lt_div_of_pos_right hlt hrho |> neg_lt_neg
  · intro eps_bath heps
    refine ⟨rho_seal * max 0 (Real.log (gamma0 / eps_bath)) + 1, ?_, ?_⟩
    · have hmax : 0 ≤ max 0 (Real.log (gamma0 / eps_bath)) := le_max_left _ _
      nlinarith
    · intro rho_m hm
      unfold bathSealing
      have hlog_le : Real.log (gamma0 / eps_bath) ≤ max 0 (Real.log (gamma0 / eps_bath)) :=
        le_max_right _ _
      have hmul_lt : rho_seal * Real.log (gamma0 / eps_bath) < rho_m := by
        have : rho_seal * Real.log (gamma0 / eps_bath) ≤
            rho_seal * max 0 (Real.log (gamma0 / eps_bath)) :=
          mul_le_mul_of_nonneg_left hlog_le hrho.le
        linarith
      have hdiv_lt : Real.log (gamma0 / eps_bath) < rho_m / rho_seal :=
        (lt_div_iff₀ hrho).mpr (by linarith)
      have hneg_lt : -rho_m / rho_seal < -Real.log (gamma0 / eps_bath) := by
        rw [neg_div]
        linarith
      have hexp_lt : Real.exp (-rho_m / rho_seal) < Real.exp (-Real.log (gamma0 / eps_bath)) :=
        Real.exp_lt_exp.mpr hneg_lt
      have hratio_pos : 0 < gamma0 / eps_bath := div_pos hgamma heps
      have hexp_eq : Real.exp (-Real.log (gamma0 / eps_bath)) = eps_bath / gamma0 := by
        rw [Real.exp_neg, Real.exp_log hratio_pos, inv_div]
      rw [hexp_eq] at hexp_lt
      have hmul := mul_lt_mul_of_pos_left hexp_lt hgamma
      have hcancel : gamma0 * (eps_bath / gamma0) = eps_bath := by
        field_simp [hgamma.ne']
      linarith
  · intro dt r_prol r_death w hdt hw0 hw1 hstarve
    have hdiff : r_prol - r_death < 0 := sub_neg.mpr hstarve
    have hprod : dt * (r_prol - r_death) * w < 0 := by
      have h1 : dt * (r_prol - r_death) < 0 := mul_neg_of_pos_of_neg hdt hdiff
      exact mul_neg_of_neg_of_pos h1 hw0
    have hnext_lt_w : w + dt * (r_prol - r_death) * w < w := by linarith
    have hmin_lt_w : min (w + dt * (r_prol - r_death) * w) 1 < w :=
      lt_of_le_of_lt (min_le_left _ _) hnext_lt_w
    unfold viableBiomassNext
    exact max_lt hw0 hmin_lt_w

end FinitePackingDensity

/-! ## Section 3: 3D Traceless Symmetric Nematic ECM Tensor `Q_{ij}` -/

section NematicECMTensor

/-- Unit 3D fiber orientation predicate `n₁² + n₂² + n₃² = 1`. -/
def isUnitVec3 (n : Fin 3 → ℝ) : Prop :=
  n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 = 1

/-- Kronecker delta `δ_{ij}` on `Fin 3`. -/
def kroneckerDelta (i j : Fin 3) : ℝ :=
  if i = j then 1 else 0

/-- 3D traceless symmetric nematic ECM tensor `Q_{ij}(n) = n_i n_j - (1/3) δ_{ij}`. -/
noncomputable def nematicQ (n : Fin 3 → ℝ) (i j : Fin 3) : ℝ :=
  n i * n j - (1 / 3 : ℝ) * kroneckerDelta i j

/-- Linear vector average `(1/2)(u + v)` on `Fin 3 → ℝ`. -/
noncomputable def linearVecAvg (u v : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  (1 / 2 : ℝ) * (u i + v i)

/-- **Theorem 5 (`nematic_q_tensor_antiparallel_invariant`)**:
1. Head-tail invariance: `Q_{ij}(-n) = Q_{ij}(n)` for all `n : Fin 3 → ℝ` and `i j : Fin 3`.
2. Vector cancellation contrast: linear vector averaging cancels antiparallel fibers
   (`linearVecAvg n (-n) i = 0`), whereas for any unit fiber `isUnitVec3 n`, `Q(n)` is
   strictly non-zero (`∃ i j : Fin 3, nematicQ n i j ≠ 0`). -/
theorem nematic_q_tensor_antiparallel_invariant :
    (∀ (n : Fin 3 → ℝ) (i j : Fin 3), nematicQ (-n) i j = nematicQ n i j) ∧
    (∀ (n : Fin 3 → ℝ) (i : Fin 3), linearVecAvg n (-n) i = 0) ∧
    (∀ (n : Fin 3 → ℝ), isUnitVec3 n → ∃ i j : Fin 3, nematicQ n i j ≠ 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro n i j
    unfold nematicQ
    simp [Pi.neg_apply]
  · intro n i
    unfold linearVecAvg
    simp
  · intro n hunit
    by_contra hzero
    push Not at hzero
    have h00 : n 0 * n 0 - (1 / 3 : ℝ) = 0 := by
      have := hzero 0 0
      simpa [nematicQ, kroneckerDelta] using this
    have h11 : n 1 * n 1 - (1 / 3 : ℝ) = 0 := by
      have := hzero 1 1
      simpa [nematicQ, kroneckerDelta] using this
    have h01 : n 0 * n 1 = 0 := by
      have := hzero 0 1
      simpa [nematicQ, kroneckerDelta] using this
    have hsq0 : n 0 * n 0 = 1 / 3 := by linarith
    have hsq1 : n 1 * n 1 = 1 / 3 := by linarith
    have hprod_sq : (n 0 * n 1) ^ 2 = (n 0 * n 0) * (n 1 * n 1) := by ring
    rw [h01, hsq0, hsq1] at hprod_sq
    norm_num at hprod_sq

/-- **Theorem 6 (`nematic_q_tensor_traceless_and_symmetric`)**:
1. Exact symmetry `Q_{ij}(n) = Q_{ji}(n)` for all `n` and `i j : Fin 3`.
2. Exact tracelessness `Q_{00} + Q_{11} + Q_{22} = 0` and `∑ i : Fin 3, Q_{ii} = 0`
   for any unit 3D fiber `isUnitVec3 n`. -/
theorem nematic_q_tensor_traceless_and_symmetric :
    (∀ (n : Fin 3 → ℝ) (i j : Fin 3), nematicQ n i j = nematicQ n j i) ∧
    (∀ (n : Fin 3 → ℝ), isUnitVec3 n →
      nematicQ n 0 0 + nematicQ n 1 1 + nematicQ n 2 2 = 0 ∧
      (∑ i : Fin 3, nematicQ n i i) = 0) := by
  refine ⟨?_, ?_⟩
  · intro n i j
    unfold nematicQ kroneckerDelta
    rw [mul_comm (n i) (n j)]
    by_cases h : i = j
    · subst h; rfl
    · have hji : j ≠ i := Ne.symm h
      simp [h, hji]
  · intro n hunit
    unfold isUnitVec3 at hunit
    have htr : nematicQ n 0 0 + nematicQ n 1 1 + nematicQ n 2 2 = 0 := by
      unfold nematicQ kroneckerDelta
      simp only [↓reduceIte]
      linarith
    refine ⟨htr, ?_⟩
    rw [Fin.sum_univ_three]
    exact htr

/-- **Supporting Theorem (`nematic_q_tensor_five_independent_components`)**:
Under `isUnitVec3 n`, `Q 2 2 = -(Q 0 0 + Q 1 1)` and `Q 1 0 = Q 0 1`, `Q 2 0 = Q 0 2`, `Q 2 1 = Q 1 2`,
certifying that the 5-tuple `(Q 0 0, Q 1 1, Q 0 1, Q 0 2, Q 1 2)` uniquely determines all 9 entries
of `nematicQ n`. -/
theorem nematic_q_tensor_five_independent_components :
    (∀ (n : Fin 3 → ℝ), isUnitVec3 n →
      nematicQ n 2 2 = -(nematicQ n 0 0 + nematicQ n 1 1) ∧
      nematicQ n 1 0 = nematicQ n 0 1 ∧
      nematicQ n 2 0 = nematicQ n 0 2 ∧
      nematicQ n 2 1 = nematicQ n 1 2) ∧
    (∀ (n m : Fin 3 → ℝ), isUnitVec3 n → isUnitVec3 m →
      nematicQ n 0 0 = nematicQ m 0 0 →
      nematicQ n 1 1 = nematicQ m 1 1 →
      nematicQ n 0 1 = nematicQ m 0 1 →
      nematicQ n 0 2 = nematicQ m 0 2 →
      nematicQ n 1 2 = nematicQ m 1 2 →
      ∀ i j : Fin 3, nematicQ n i j = nematicQ m i j) := by
  have hsym := nematic_q_tensor_traceless_and_symmetric.1
  have htr := nematic_q_tensor_traceless_and_symmetric.2
  have h5 : ∀ (n : Fin 3 → ℝ), isUnitVec3 n →
      nematicQ n 2 2 = -(nematicQ n 0 0 + nematicQ n 1 1) ∧
      nematicQ n 1 0 = nematicQ n 0 1 ∧
      nematicQ n 2 0 = nematicQ n 0 2 ∧
      nematicQ n 2 1 = nematicQ n 1 2 := by
    intro n hn
    have hsum := (htr n hn).1
    refine ⟨by linarith, hsym n 1 0, hsym n 2 0, hsym n 2 1⟩
  refine ⟨h5, ?_⟩
  intro n m hn hm h00 h11 h01 h02 h12 i j
  have hn5 := h5 n hn
  have hm5 := h5 m hm
  have h22 : nematicQ n 2 2 = nematicQ m 2 2 := by linarith [hn5.1, hm5.1]
  have h10 : nematicQ n 1 0 = nematicQ m 1 0 := by linarith [hn5.2.1, hm5.2.1]
  have h20 : nematicQ n 2 0 = nematicQ m 2 0 := by linarith [hn5.2.2.1, hm5.2.2.1]
  have h21 : nematicQ n 2 1 = nematicQ m 2 1 := by linarith [hn5.2.2.2, hm5.2.2.2]
  fin_cases i <;> fin_cases j <;> assumption

end NematicECMTensor

/-! ## Section 4: Implicit Upwind Advection-Diffusion Unconditional Positivity vs Explicit CFL Breakdown -/

section AdvectionUpwind

/-- Explicit 1D upwind advection step `c_i^{n+1} = (1 - CFL) c_i^n + CFL * c_{i-1}^n`. -/
def explicitUpwindStep (cfl c_curr c_up : ℝ) : ℝ :=
  (1 - cfl) * c_curr + cfl * c_up

/-- Implicit 1D upwind advection-reaction node update `(c_curr + CFL * c_up_next) / (1 + CFL + dt * kappa)`. -/
noncomputable def implicitUpwindNode (cfl dt kappa c_curr c_up_next : ℝ) : ℝ :=
  (c_curr + cfl * c_up_next) / (1 + cfl + dt * kappa)

/-- Linear equation satisfied by an implicit upwind advection-reaction node:
`(1 + CFL + dt * kappa) * c_next - CFL * c_up_next = c_curr`. -/
def implicitUpwindSatisfiesEq (cfl dt kappa c_curr c_up_next c_next : ℝ) : Prop :=
  (1 + cfl + dt * kappa) * c_next - cfl * c_up_next = c_curr

/-- Upstream value at node `i : Fin N` (boundary inflow `c_inflow` at `i = 0`, else `c_next (i - 1)`). -/
def implicitUpwindPrevVal {N : ℕ} (c_inflow : ℝ) (c_next : Fin N → ℝ) (i : Fin N) : ℝ :=
  if i.1 = 0 then c_inflow
  else c_next ⟨i.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) i.2⟩

/-- Full 1D `Fin N` implicit upwind advection-reaction coupled linear system. -/
def ImplicitUpwindSystem {N : ℕ} (cfl dt kappa c_inflow : ℝ) (c_prev c_next : Fin N → ℝ) : Prop :=
  ∀ i : Fin N,
    implicitUpwindSatisfiesEq cfl dt kappa (c_prev i) (implicitUpwindPrevVal c_inflow c_next i) (c_next i)

/-- Forward-sweep recursive solution on `ℕ` for the 1D implicit upwind advection-reaction chain. -/
noncomputable def implicitUpwindChainNat (cfl dt kappa c_inflow : ℝ) (c_prev : ℕ → ℝ) : ℕ → ℝ
  | 0 => implicitUpwindNode cfl dt kappa (c_prev 0) c_inflow
  | k + 1 => implicitUpwindNode cfl dt kappa (c_prev (k + 1)) (implicitUpwindChainNat cfl dt kappa c_inflow c_prev k)

/-- `Fin N` wrapper for the exact forward-sweep implicit upwind solution. -/
noncomputable def implicitUpwindChain {N : ℕ} (cfl dt kappa c_inflow : ℝ) (c_prev : Fin N → ℝ) : Fin N → ℝ :=
  fun i => implicitUpwindChainNat cfl dt kappa c_inflow
    (fun k => if hk : k < N then c_prev ⟨k, hk⟩ else 0) i.1

/-- **Theorem 7 (`explicit_advection_cfl_breakdown`)**:
1. General CFL breakdown: for any `cfl > 1` and `c_curr > 0`, explicit upwind with `c_up = 0`
   produces a strictly negative concentration `explicitUpwindStep cfl c_curr 0 < 0`.
2. Track 5 Mode 2 hepatic lobule instantiation (`U = 300`, `dt_sub = 5400`, `dx = 20`):
   `cfl = 81000` and `explicitUpwindStep cfl 1 0 = -80999 < 0`. -/
theorem explicit_advection_cfl_breakdown :
    (∀ cfl c_curr : ℝ, 1 < cfl → 0 < c_curr → explicitUpwindStep cfl c_curr 0 < 0) ∧
    (let U : ℝ := 300
     let dt_sub : ℝ := 5400
     let dx : ℝ := 20
     let cfl : ℝ := U * dt_sub / dx
     cfl = 81000 ∧
     explicitUpwindStep cfl 1 0 = -80999 ∧
     explicitUpwindStep cfl 1 0 < 0) := by
  refine ⟨?_, ?_⟩
  · intro cfl c_curr hcfl hcurr
    unfold explicitUpwindStep
    have hneg : 1 - cfl < 0 := by linarith
    have hmul : (1 - cfl) * c_curr < 0 := mul_neg_of_neg_of_pos hneg hcurr
    linarith
  · dsimp only
    refine ⟨by norm_num, ?_, ?_⟩
    · unfold explicitUpwindStep; norm_num
    · unfold explicitUpwindStep; norm_num

private lemma implicitUpwindNode_eq_and_box
    (cfl dt kappa C_star c_curr c_up_next c_next : ℝ)
    (hcfl : 0 ≤ cfl) (hdt : 0 ≤ dt) (hkappa : 0 ≤ kappa) (_hC : 0 ≤ C_star)
    (hcurr0 : 0 ≤ c_curr) (hcurrC : c_curr ≤ C_star)
    (hup0 : 0 ≤ c_up_next) (hupC : c_up_next ≤ C_star)
    (heq : implicitUpwindSatisfiesEq cfl dt kappa c_curr c_up_next c_next) :
    c_next = implicitUpwindNode cfl dt kappa c_curr c_up_next ∧
    0 ≤ c_next ∧ c_next ≤ C_star := by
  have hdk : 0 ≤ dt * kappa := mul_nonneg hdt hkappa
  have hden_pos : 0 < 1 + cfl + dt * kappa := by linarith
  have hsolve : c_next = implicitUpwindNode cfl dt kappa c_curr c_up_next := by
    unfold implicitUpwindSatisfiesEq at heq
    unfold implicitUpwindNode
    have heq' : c_next * (1 + cfl + dt * kappa) = c_curr + cfl * c_up_next := by linarith
    exact (eq_div_iff hden_pos.ne').mpr heq'
  have h0 : 0 ≤ c_next := by
    rw [hsolve]
    unfold implicitUpwindNode
    exact div_nonneg (by nlinarith) hden_pos.le
  have hC_bound : c_next ≤ C_star := by
    rw [hsolve]
    unfold implicitUpwindNode
    rw [div_le_iff₀ hden_pos]
    nlinarith
  exact ⟨hsolve, h0, hC_bound⟩

private lemma implicitUpwindNode_box
    (cfl dt kappa C_star c_curr c_up_next : ℝ)
    (hcfl : 0 ≤ cfl) (hdt : 0 ≤ dt) (hkappa : 0 ≤ kappa) (hC : 0 ≤ C_star)
    (hcurr0 : 0 ≤ c_curr) (hcurrC : c_curr ≤ C_star)
    (hup0 : 0 ≤ c_up_next) (hupC : c_up_next ≤ C_star) :
    0 ≤ implicitUpwindNode cfl dt kappa c_curr c_up_next ∧
    implicitUpwindNode cfl dt kappa c_curr c_up_next ≤ C_star := by
  have hdk : 0 ≤ dt * kappa := mul_nonneg hdt hkappa
  have hden_pos : 0 < 1 + cfl + dt * kappa := by linarith
  unfold implicitUpwindNode
  constructor
  · exact div_nonneg (by nlinarith) hden_pos.le
  · rw [div_le_iff₀ hden_pos]
    nlinarith

private lemma implicitUpwindNode_satisfiesEq
    (cfl dt kappa c_curr c_up_next : ℝ)
    (hcfl : 0 ≤ cfl) (hdt : 0 ≤ dt) (hkappa : 0 ≤ kappa) :
    implicitUpwindSatisfiesEq cfl dt kappa c_curr c_up_next
      (implicitUpwindNode cfl dt kappa c_curr c_up_next) := by
  have hdk : 0 ≤ dt * kappa := mul_nonneg hdt hkappa
  have hden_pos : 0 < 1 + cfl + dt * kappa := by linarith
  unfold implicitUpwindSatisfiesEq implicitUpwindNode
  field_simp [hden_pos.ne']
  ring

/-- **Theorem 8 (`implicit_upwind_advection_unconditional_positivity`)**:
Unconditional `[0, C_star]` box preservation and unique solvability for the 1D implicit upwind
advection-reaction system for ALL `cfl ≥ 0`, `dt ≥ 0`, `kappa ≥ 0`, `C_star ≥ 0`:
1. Node-level equivalence and `[0, C_star]` box invariance.
2. Multi-cell `Fin N` uniqueness and `[0, C_star]` box preservation for ANY solution of `ImplicitUpwindSystem`.
3. Unconditional existence witness (`implicitUpwindChain`) solving `ImplicitUpwindSystem` inside `[0, C_star]`,
   instantiated also at hepatic lobule `cfl = 81000`. -/
theorem implicit_upwind_advection_unconditional_positivity :
    (∀ (cfl dt kappa C_star c_curr c_up_next c_next : ℝ),
      0 ≤ cfl → 0 ≤ dt → 0 ≤ kappa → 0 ≤ C_star →
      0 ≤ c_curr → c_curr ≤ C_star →
      0 ≤ c_up_next → c_up_next ≤ C_star →
      implicitUpwindSatisfiesEq cfl dt kappa c_curr c_up_next c_next →
      c_next = implicitUpwindNode cfl dt kappa c_curr c_up_next ∧
      0 ≤ c_next ∧ c_next ≤ C_star) ∧
    (∀ (N : ℕ) (cfl dt kappa C_star c_inflow : ℝ) (c_prev c_next : Fin N → ℝ),
      0 ≤ cfl → 0 ≤ dt → 0 ≤ kappa → 0 ≤ C_star →
      0 ≤ c_inflow → c_inflow ≤ C_star →
      (∀ i : Fin N, 0 ≤ c_prev i ∧ c_prev i ≤ C_star) →
      ImplicitUpwindSystem cfl dt kappa c_inflow c_prev c_next →
      c_next = implicitUpwindChain cfl dt kappa c_inflow c_prev ∧
      (∀ i : Fin N, 0 ≤ c_next i ∧ c_next i ≤ C_star)) ∧
    (∀ (N : ℕ) (cfl dt kappa C_star c_inflow : ℝ) (c_prev : Fin N → ℝ),
      0 ≤ cfl → 0 ≤ dt → 0 ≤ kappa → 0 ≤ C_star →
      0 ≤ c_inflow → c_inflow ≤ C_star →
      (∀ i : Fin N, 0 ≤ c_prev i ∧ c_prev i ≤ C_star) →
      ImplicitUpwindSystem cfl dt kappa c_inflow c_prev
        (implicitUpwindChain cfl dt kappa c_inflow c_prev) ∧
      (∀ i : Fin N, 0 ≤ implicitUpwindChain cfl dt kappa c_inflow c_prev i ∧
        implicitUpwindChain cfl dt kappa c_inflow c_prev i ≤ C_star)) ∧
    (∀ (N : ℕ) (dt kappa C_star c_inflow : ℝ) (c_prev : Fin N → ℝ),
      0 ≤ dt → 0 ≤ kappa → 0 ≤ C_star →
      0 ≤ c_inflow → c_inflow ≤ C_star →
      (∀ i : Fin N, 0 ≤ c_prev i ∧ c_prev i ≤ C_star) →
      ImplicitUpwindSystem 81000 dt kappa c_inflow c_prev
        (implicitUpwindChain 81000 dt kappa c_inflow c_prev) ∧
      (∀ i : Fin N, 0 ≤ implicitUpwindChain 81000 dt kappa c_inflow c_prev i ∧
        implicitUpwindChain 81000 dt kappa c_inflow c_prev i ≤ C_star)) := by
  have hchain_box : ∀ (N : ℕ) (cfl dt kappa C_star c_inflow : ℝ) (c_prev : Fin N → ℝ),
      0 ≤ cfl → 0 ≤ dt → 0 ≤ kappa → 0 ≤ C_star →
      0 ≤ c_inflow → c_inflow ≤ C_star →
      (∀ i : Fin N, 0 ≤ c_prev i ∧ c_prev i ≤ C_star) →
      ∀ k : ℕ, 0 ≤ implicitUpwindChainNat cfl dt kappa c_inflow
          (fun m => if hm : m < N then c_prev ⟨m, hm⟩ else 0) k ∧
        implicitUpwindChainNat cfl dt kappa c_inflow
          (fun m => if hm : m < N then c_prev ⟨m, hm⟩ else 0) k ≤ C_star := by
    intro N cfl dt kappa C_star c_inflow c_prev hcfl hdt hkappa hC hin0 hinC hprev k
    have hprevNat : ∀ m : ℕ,
        0 ≤ (if hm : m < N then c_prev ⟨m, hm⟩ else 0) ∧
        (if hm : m < N then c_prev ⟨m, hm⟩ else 0) ≤ C_star := by
      intro m
      by_cases hm : m < N
      · simp [hm, hprev ⟨m, hm⟩]
      · simp [hm, hC]
    induction k with
    | zero =>
      dsimp only [implicitUpwindChainNat]
      exact implicitUpwindNode_box cfl dt kappa C_star _ c_inflow
        hcfl hdt hkappa hC (hprevNat 0).1 (hprevNat 0).2 hin0 hinC
    | succ k ih =>
      dsimp only [implicitUpwindChainNat]
      exact implicitUpwindNode_box cfl dt kappa C_star _ _
        hcfl hdt hkappa hC (hprevNat (k + 1)).1 (hprevNat (k + 1)).2 ih.1 ih.2
  have hexist : ∀ (N : ℕ) (cfl dt kappa C_star c_inflow : ℝ) (c_prev : Fin N → ℝ),
      0 ≤ cfl → 0 ≤ dt → 0 ≤ kappa → 0 ≤ C_star →
      0 ≤ c_inflow → c_inflow ≤ C_star →
      (∀ i : Fin N, 0 ≤ c_prev i ∧ c_prev i ≤ C_star) →
      ImplicitUpwindSystem cfl dt kappa c_inflow c_prev
        (implicitUpwindChain cfl dt kappa c_inflow c_prev) ∧
      (∀ i : Fin N, 0 ≤ implicitUpwindChain cfl dt kappa c_inflow c_prev i ∧
        implicitUpwindChain cfl dt kappa c_inflow c_prev i ≤ C_star) := by
    intro N cfl dt kappa C_star c_inflow c_prev hcfl hdt hkappa hC hin0 hinC hprev
    constructor
    · intro i
      rcases i with ⟨k, hk⟩
      cases k with
      | zero =>
        have hprev_eq : implicitUpwindPrevVal c_inflow
            (implicitUpwindChain cfl dt kappa c_inflow c_prev) ⟨0, hk⟩ = c_inflow := by
          unfold implicitUpwindPrevVal
          simp
        rw [hprev_eq]
        dsimp only [implicitUpwindChain, implicitUpwindChainNat]
        simp only [hk, ↓reduceDIte]
        exact implicitUpwindNode_satisfiesEq cfl dt kappa (c_prev ⟨0, hk⟩) c_inflow hcfl hdt hkappa
      | succ k =>
        have hprev_eq : implicitUpwindPrevVal c_inflow
            (implicitUpwindChain cfl dt kappa c_inflow c_prev) ⟨k + 1, hk⟩ =
            implicitUpwindChain cfl dt kappa c_inflow c_prev
              ⟨k, Nat.lt_of_succ_lt hk⟩ := by
          unfold implicitUpwindPrevVal
          simp
        rw [hprev_eq]
        dsimp only [implicitUpwindChain, implicitUpwindChainNat]
        simp only [hk, ↓reduceDIte]
        exact implicitUpwindNode_satisfiesEq cfl dt kappa
          (c_prev ⟨k + 1, hk⟩) _ hcfl hdt hkappa
    · intro i
      exact hchain_box N cfl dt kappa C_star c_inflow c_prev hcfl hdt hkappa hC hin0 hinC hprev i.1
  refine ⟨?_, ?_, hexist, ?_⟩
  · intro cfl dt kappa C_star c_curr c_up_next c_next hcfl hdt hkappa hC hcurr0 hcurrC hup0 hupC heq
    exact implicitUpwindNode_eq_and_box cfl dt kappa C_star c_curr c_up_next c_next
      hcfl hdt hkappa hC hcurr0 hcurrC hup0 hupC heq
  · intro N cfl dt kappa C_star c_inflow c_prev c_next hcfl hdt hkappa hC hin0 hinC hprev hsys
    have huniqNat : ∀ k : ℕ, ∀ hk : k < N,
        c_next ⟨k, hk⟩ = implicitUpwindChain cfl dt kappa c_inflow c_prev ⟨k, hk⟩ := by
      intro k
      induction k with
      | zero =>
        intro hk
        have heq := hsys ⟨0, hk⟩
        have hprev_eq : implicitUpwindPrevVal c_inflow c_next ⟨0, hk⟩ = c_inflow := by
          unfold implicitUpwindPrevVal
          simp
        rw [hprev_eq] at heq
        have hnode := (implicitUpwindNode_eq_and_box cfl dt kappa C_star
          (c_prev ⟨0, hk⟩) c_inflow (c_next ⟨0, hk⟩)
          hcfl hdt hkappa hC (hprev ⟨0, hk⟩).1 (hprev ⟨0, hk⟩).2 hin0 hinC heq).1
        rw [hnode]
        dsimp only [implicitUpwindChain, implicitUpwindChainNat]
        simp [hk]
      | succ k ih =>
        intro hk
        have hk_lt : k < N := Nat.lt_of_succ_lt hk
        have heq := hsys ⟨k + 1, hk⟩
        have hprev_eq : implicitUpwindPrevVal c_inflow c_next ⟨k + 1, hk⟩ =
            c_next ⟨k, hk_lt⟩ := by
          unfold implicitUpwindPrevVal
          simp
        rw [hprev_eq] at heq
        have hih := ih hk_lt
        rw [hih] at heq
        have hbox := hchain_box N cfl dt kappa C_star c_inflow c_prev
          hcfl hdt hkappa hC hin0 hinC hprev k
        have hnode := (implicitUpwindNode_eq_and_box cfl dt kappa C_star
          (c_prev ⟨k + 1, hk⟩)
          (implicitUpwindChain cfl dt kappa c_inflow c_prev ⟨k, hk_lt⟩)
          (c_next ⟨k + 1, hk⟩)
          hcfl hdt hkappa hC (hprev ⟨k + 1, hk⟩).1 (hprev ⟨k + 1, hk⟩).2
          hbox.1 hbox.2 heq).1
        rw [hnode]
        dsimp only [implicitUpwindChain, implicitUpwindChainNat]
        simp [hk]
    have hfun : c_next = implicitUpwindChain cfl dt kappa c_inflow c_prev := by
      funext i
      exact huniqNat i.1 i.2
    refine ⟨hfun, ?_⟩
    intro i
    rw [hfun]
    exact (hexist N cfl dt kappa C_star c_inflow c_prev hcfl hdt hkappa hC hin0 hinC hprev).2 i
  · intro N dt kappa C_star c_inflow c_prev hdt hkappa hC hin0 hinC hprev
    exact hexist N 81000 dt kappa C_star c_inflow c_prev
      (by norm_num) hdt hkappa hC hin0 hinC hprev

end AdvectionUpwind

/-! ## Section 5: Rare Clonal Mutation Establishment Failure Bound -/

section RareClonalMutation

/-- Poisson clonal establishment failure probability `P_fail = exp(-eps_mut * N0 * p_est)`. -/
noncomputable def poissonFailProb (eps_mut N0 p_est : ℝ) : ℝ :=
  Real.exp (-eps_mut * N0 * p_est)

/-- Poisson probability of zero initial mutant cells `P(K_0 = 0) = exp(-eps_mut * N0)`. -/
noncomputable def poissonZeroMutantProb (eps_mut N0 : ℝ) : ℝ :=
  Real.exp (-eps_mut * N0)

/-- Deterministic Soft-Biomass mutant mass `eps_mut * M0 * exp(r_net * t)`. -/
noncomputable def softBiomassMutantMass (eps_mut M0 r_net t : ℝ) : ℝ :=
  eps_mut * M0 * Real.exp (r_net * t)

/-- **Theorem 9 (`rare_clonal_establishment_failure_bound`)**:
For Track 3 Proposition 2.2 Regime B (`eps_mut > 0`, `N0 > 0`, `M0 > 0`, `p_est ∈ (0, 1]`):
1. Discrete Poisson clonal failure probability satisfies `0 < P_fail < 1` strictly;
2. Zero-mutant initialization probability lower-bounds total clonal establishment failure:
   `poissonZeroMutantProb eps_mut N0 ≤ poissonFailProb eps_mut N0 p_est`;
3. Continuous Soft-Biomass mutant mass `eps_mut * M0 * exp(r_net * t)` remains strictly positive
   for all `t ≥ 0` regardless of `r_net`. -/
theorem rare_clonal_establishment_failure_bound
    (eps_mut N0 M0 p_est r_net : ℝ)
    (heps : 0 < eps_mut) (hN : 0 < N0) (hM : 0 < M0)
    (hp_pos : 0 < p_est) (hp_le : p_est ≤ 1) :
    (0 < poissonFailProb eps_mut N0 p_est ∧ poissonFailProb eps_mut N0 p_est < 1) ∧
    (poissonZeroMutantProb eps_mut N0 ≤ poissonFailProb eps_mut N0 p_est) ∧
    (∀ t : ℝ, 0 ≤ t → 0 < softBiomassMutantMass eps_mut M0 r_net t) := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · unfold poissonFailProb
    exact Real.exp_pos _
  · unfold poissonFailProb
    have hprod_pos : 0 < eps_mut * N0 * p_est := mul_pos (mul_pos heps hN) hp_pos
    have hneg : -eps_mut * N0 * p_est < 0 := by linarith
    rw [← Real.exp_zero, Real.exp_lt_exp]
    exact hneg
  · unfold poissonZeroMutantProb poissonFailProb
    rw [Real.exp_le_exp]
    have hprod_pos : 0 < eps_mut * N0 := mul_pos heps hN
    nlinarith
  · intro t _
    unfold softBiomassMutantMass
    positivity

/-- **Theorem 10 (`rare_mutant_zero_init_gt_80pct`)**:
At Track 3 Proposition 2.2 Regime B benchmark (`eps_mut = 1e-3`, `N0 = 200`):
1. `eps_mut * N0 = 1 / 5`;
2. `4 / 5 < poissonZeroMutantProb (1 / 1000) 200` (strictly `> 80%` of discrete trajectories
   start with zero resistant mutants);
3. Equivalently `Real.exp (1 / 5) < 5 / 4`. -/
theorem rare_mutant_zero_init_gt_80pct :
    ((1 / 1000 : ℝ) * 200 = 1 / 5) ∧
    ((4 : ℝ) / 5 < poissonZeroMutantProb (1 / 1000) 200) ∧
    (Real.exp (1 / 5 : ℝ) < 5 / 4) := by
  have hlam : (1 / 1000 : ℝ) * 200 = 1 / 5 := by norm_num
  have hgt : (4 : ℝ) / 5 < poissonZeroMutantProb (1 / 1000) 200 := by
    unfold poissonZeroMutantProb
    have hexp := Real.add_one_lt_exp (show (- (1 / 5 : ℝ)) ≠ 0 by norm_num)
    have heq_arg : -(1 / 1000 : ℝ) * 200 = -(1 / 5 : ℝ) := by norm_num
    rw [heq_arg]
    linarith
  have hinv : Real.exp (1 / 5 : ℝ) < 5 / 4 := by
    have h45 : (4 : ℝ) / 5 < Real.exp (-(1 / 5 : ℝ)) := by
      unfold poissonZeroMutantProb at hgt
      have heq_arg : -(1 / 1000 : ℝ) * 200 = -(1 / 5 : ℝ) := by norm_num
      rwa [heq_arg] at hgt
    rw [Real.exp_neg] at h45
    have hepos : 0 < Real.exp (1 / 5 : ℝ) := Real.exp_pos _
    have hmul := mul_lt_mul_of_pos_right h45 hepos
    rw [inv_mul_cancel₀ hepos.ne'] at hmul
    linarith
  exact ⟨hlam, hgt, hinv⟩

end RareClonalMutation

/-! ## Axiom Audit (`#print axioms` for all 11 theorems) -/

#print axioms TANTissue.BiologicalControlAnd3D.goodhart_gap_reduced_by_physics_lock
#print axioms TANTissue.BiologicalControlAnd3D.trimodal_gate_rejects_untrusted_policies
#print axioms TANTissue.BiologicalControlAnd3D.contact_inhibition_bounds_biomass
#print axioms TANTissue.BiologicalControlAnd3D.bath_sealing_starvation_equilibrium
#print axioms TANTissue.BiologicalControlAnd3D.nematic_q_tensor_antiparallel_invariant
#print axioms TANTissue.BiologicalControlAnd3D.nematic_q_tensor_traceless_and_symmetric
#print axioms TANTissue.BiologicalControlAnd3D.nematic_q_tensor_five_independent_components
#print axioms TANTissue.BiologicalControlAnd3D.explicit_advection_cfl_breakdown
#print axioms TANTissue.BiologicalControlAnd3D.implicit_upwind_advection_unconditional_positivity
#print axioms TANTissue.BiologicalControlAnd3D.rare_clonal_establishment_failure_bound
#print axioms TANTissue.BiologicalControlAnd3D.rare_mutant_zero_init_gt_80pct

end TANTissue.BiologicalControlAnd3D
