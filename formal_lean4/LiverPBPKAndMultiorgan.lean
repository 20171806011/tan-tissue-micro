import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.GCongr

/-!
# Module 13: Hepatic Lobule Zonation, Systemic PBPK & Multi-Organ Therapeutic Index

Namespace: `TANTissue.LiverPBPKAndMultiorgan`

Formalizes the core mathematical foundations of Phase 3a (`research_phase3a_liver_pk/`):

1. **Theorem 1 (`pbpk_three_compartment_mass_conservation`)**:
   Exact discrete single-step mass conservation (`Delta M_total = 0`) for both the nonlinear
   Michaelis-Menten implicit-Euler step and the Patankar-IMEX 3x3 M-matrix linearized step,
   explicit closed-form Schur-complement solver `solvePBPK3` solving all 3 equations uniquely,
   concrete strictly positive witness for the nonlinear implicit-Euler equations, and inductive
   multi-step trajectory mass conservation over `n : ℕ`.
2. **Theorem 2 (`pbpk_positivity_and_mm_bounds`)**:
   Saturable Michaelis-Menten flux bounds `0 ≤ mmFlux ≤ min V_max ((V_max / K_m) * C_L)`,
   monotonicity in `C_L ≥ 0`, strict M-matrix determinant lower bound `det ≥ 1 > 0`,
   unconditional non-negativity of `solvePBPK3` (including physiological `SystemicPBPK` rate
   parameterization) and inductive trajectory positivity across all `n : ℕ`, unconditional
   positivity of the scalar Patankar-MM update, and `[0, 1]` invariance of `patankarBiomassStep`.
3. **Theorem 3 (`hepatic_zonation_inverse_gradient`)**:
   Strict inverse hypoxic CYP induction gradient `0 < e_CYP(O_1) < e_CYP(O_2) < e_CYP(O_3) < 1`
   under periportal-to-pericentral oxygen decline `O_1 > O_2 > O_3 > 0` (for both Hill-1 and
   general positive exponent `gamma > 0`), yielding strictly maximal pericentral Zone-3 toxic
   metabolite bioactivation.
4. **Theorem 4 (`bandpass_zone2_niche_uniqueness`)**:
   Strict mid-lobular Zone-2 niche isolation (`k(O_2) = 1 > k(O_1), k(O_3) > 0`) for both the 1D
   Gaussian metric band-pass kernel and the rational band-pass surrogate, contrasted with an
   impossibility theorem for any `Monotone` or `Antitone` memoryless baseline (including all
   affine and sigmoid-affine units).
5. **Theorem 5 (`fractionation_convex_toxicity_advantage`)**:
   Exact `1 / m` quadratic toxicity reduction (`m * (D / m)^2 = D^2 / m < D^2`), general
   strictly convex Jensen toxicity advantage (`m * Phi(D / m) < Phi D`), threshold-quadratic
   GSH-depletion excess advantage, and strict Multi-Organ Therapeutic Index (`TI`) dominance.
6. **Theorem 6 (`hepatocyte_tan_budget_and_invariants`)**:
   Exact `HepatocyteTANCell` parameter budget (`5 + 58 + 20 + 364 + 185 = 632`, `644` coupled
   with `SystemicPBPK`, `2528` FP32 bytes `< 2.0%` of 128 KB GPU SMEM, `O(1)`-in-`W`),
   `softplus`/`sigmoid` physics-lock positivity and boundedness, and exact zero conservation
   residual `phase3aRCons = 0` on all valid Phase 3a states.
-/

namespace TANTissue.LiverPBPKAndMultiorgan

open scoped BigOperators

/-! ## Section 1: 3-Compartment Systemic PBPK Mass Conservation & M-Matrix Solve -/

section SystemicPBPK

/-- Saturable Michaelis-Menten hepatic CYP metabolism flux
`F_CYP(C_L) = V_max * C_L / (K_m + C_L)`. -/
noncomputable def mmFlux (V_max K_m C_L : ℝ) : ℝ :=
  V_max * C_L / (K_m + C_L)

/-- Patankar linearized hepatic CYP clearance rate `k_cyp^* = V_max / (V_L * (K_m + C_L^*))`. -/
noncomputable def patankarCypRate (V_max K_m V_L C_L_star : ℝ) : ℝ :=
  V_max / (V_L * (K_m + C_L_star))

/-- Nonlinear implicit-Euler 3-compartment PBPK step equations for updated masses
`(M_P', M_L', M_T')` with plasma/IV input `u_P` and liver/oral input `u_L`. -/
def pbpkNonlinearStepEq
    (V_L V_max K_m k12 k21 k13 k31 k_ren dt M_P M_L M_T u_P u_L M_P' M_L' M_T' : ℝ) : Prop :=
  (1 + dt * (k12 + k13 + k_ren)) * M_P' - dt * k21 * M_L' - dt * k31 * M_T' = M_P + u_P ∧
  -dt * k12 * M_P' + (1 + dt * k21) * M_L' + dt * mmFlux V_max K_m (M_L' / V_L) = M_L + u_L ∧
  -dt * k13 * M_P' + (1 + dt * k31) * M_T' = M_T

/-- Patankar-IMEX linearized 3x3 M-matrix PBPK step equations for updated masses
`(M_P', M_L', M_T')` given linearized CYP clearance rate `k_cyp`. -/
def pbpkLinearStepEq
    (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L M_P' M_L' M_T' : ℝ) : Prop :=
  (1 + dt * (k12 + k13 + k_ren)) * M_P' - dt * k21 * M_L' - dt * k31 * M_T' = M_P + u_P ∧
  -dt * k12 * M_P' + (1 + dt * (k21 + k_cyp)) * M_L' = M_L + u_L ∧
  -dt * k13 * M_P' + (1 + dt * k31) * M_T' = M_T

/-- Determinant of the 3x3 Patankar-IMEX PBPK M-matrix `I + dt * L`. -/
def pbpkDet3 (k12 k21 k13 k31 k_ren k_cyp dt : ℝ) : ℝ :=
  let d1 := 1 + dt * (k12 + k13 + k_ren)
  let d2 := 1 + dt * (k21 + k_cyp)
  let d3 := 1 + dt * k31
  d1 * d2 * d3 - dt * dt * k12 * k21 * d3 - dt * dt * k13 * k31 * d2

/-- Exact algebraic decomposition of `pbpkDet3` as a sum of explicitly non-negative terms
bounded below by `1`. -/
lemma pbpkDet3_eq_sum_nonneg (k12 k21 k13 k31 k_ren k_cyp dt : ℝ) :
    pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt =
      (1 + dt * k_ren) * (1 + dt * (k21 + k_cyp)) * (1 + dt * k31) +
      dt * k12 * (1 + dt * k_cyp) * (1 + dt * k31) +
      dt * k13 * (1 + dt * (k21 + k_cyp)) := by
  unfold pbpkDet3
  ring

/-- `pbpkDet3 ≥ 1` unconditionally for all non-negative transfer/clearance rates and `dt ≥ 0`. -/
lemma pbpkDet3_ge_one
    (k12 k21 k13 k31 k_ren k_cyp dt : ℝ)
    (hk12 : 0 ≤ k12) (hk21 : 0 ≤ k21) (hk13 : 0 ≤ k13) (hk31 : 0 ≤ k31)
    (hkren : 0 ≤ k_ren) (hkcyp : 0 ≤ k_cyp) (hdt : 0 ≤ dt) :
    1 ≤ pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt := by
  rw [pbpkDet3_eq_sum_nonneg]
  have h1 : 1 ≤ (1 + dt * k_ren) * (1 + dt * (k21 + k_cyp)) * (1 + dt * k31) := by
    have ha : 1 ≤ 1 + dt * k_ren := by nlinarith
    have hb : 1 ≤ 1 + dt * (k21 + k_cyp) := by nlinarith
    have hc : 1 ≤ 1 + dt * k31 := by nlinarith
    have hab : 1 ≤ (1 + dt * k_ren) * (1 + dt * (k21 + k_cyp)) := by nlinarith
    nlinarith
  have h2 : 0 ≤ dt * k12 * (1 + dt * k_cyp) * (1 + dt * k31) := by positivity
  have h3 : 0 ≤ dt * k13 * (1 + dt * (k21 + k_cyp)) := by positivity
  linarith

/-- Closed-form Schur-complement solver for the 3x3 Patankar-IMEX PBPK M-matrix system. -/
noncomputable def solvePBPK3
    (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L : ℝ) : ℝ × ℝ × ℝ :=
  let b_P := M_P + u_P
  let b_L := M_L + u_L
  let b_T := M_T
  let d2 := 1 + dt * (k21 + k_cyp)
  let d3 := 1 + dt * k31
  let det := pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt
  let M_P' := (b_P * d2 * d3 + dt * k21 * b_L * d3 + dt * k31 * b_T * d2) / det
  let M_L' := (b_L + dt * k12 * M_P') / d2
  let M_T' := (b_T + dt * k13 * M_P') / d3
  (M_P', M_L', M_T')

/-- `solvePBPK3` satisfies all 3 linear M-matrix equations `pbpkLinearStepEq` whenever
`1 + dt * (k21 + k_cyp) ≠ 0`, `1 + dt * k31 ≠ 0`, and `pbpkDet3 ≠ 0`. -/
lemma solvePBPK3_satisfies_eq
    (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L : ℝ)
    (hd2 : 1 + dt * (k21 + k_cyp) ≠ 0)
    (hd3 : 1 + dt * k31 ≠ 0)
    (hdet : pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt ≠ 0) :
    let sol := solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
    pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      sol.1 sol.2.1 sol.2.2 := by
  set d2 : ℝ := 1 + dt * (k21 + k_cyp)
  set d3 : ℝ := 1 + dt * k31
  set det : ℝ := pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt
  set M_P' : ℝ :=
    ((M_P + u_P) * d2 * d3 + dt * k21 * (M_L + u_L) * d3 + dt * k31 * M_T * d2) / det
  have h_sol : solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L =
      (M_P', (M_L + u_L + dt * k12 * M_P') / d2, (M_T + dt * k13 * M_P') / d3) := rfl
  rw [h_sol]
  dsimp [pbpkLinearStepEq]
  refine ⟨?_, ?_, ?_⟩
  · have h_step :
        (1 + dt * (k12 + k13 + k_ren)) * M_P' -
          dt * k21 * ((M_L + u_L + dt * k12 * M_P') / d2) -
          dt * k31 * ((M_T + dt * k13 * M_P') / d3) =
        (det * M_P' - dt * k21 * (M_L + u_L) * d3 - dt * k31 * M_T * d2) / (d2 * d3) := by
      have hd23 : d2 * d3 ≠ 0 := mul_ne_zero hd2 hd3
      have h_num :
          ((1 + dt * (k12 + k13 + k_ren)) * M_P' -
            dt * k21 * ((M_L + u_L + dt * k12 * M_P') / d2) -
            dt * k31 * ((M_T + dt * k13 * M_P') / d3)) * (d2 * d3) =
          det * M_P' - dt * k21 * (M_L + u_L) * d3 - dt * k31 * M_T * d2 := by
        have h1 : ((M_L + u_L + dt * k12 * M_P') / d2) * (d2 * d3) =
            (M_L + u_L + dt * k12 * M_P') * d3 := by
          rw [← mul_assoc, div_mul_cancel₀ _ hd2]
        have h2 : ((M_T + dt * k13 * M_P') / d3) * (d2 * d3) =
            (M_T + dt * k13 * M_P') * d2 := by
          rw [mul_comm d2 d3, ← mul_assoc, div_mul_cancel₀ _ hd3]
        calc
          ((1 + dt * (k12 + k13 + k_ren)) * M_P' -
              dt * k21 * ((M_L + u_L + dt * k12 * M_P') / d2) -
              dt * k31 * ((M_T + dt * k13 * M_P') / d3)) * (d2 * d3)
              = (1 + dt * (k12 + k13 + k_ren)) * M_P' * (d2 * d3) -
                dt * k21 * (((M_L + u_L + dt * k12 * M_P') / d2) * (d2 * d3)) -
                dt * k31 * (((M_T + dt * k13 * M_P') / d3) * (d2 * d3)) := by ring
          _ = (1 + dt * (k12 + k13 + k_ren)) * M_P' * (d2 * d3) -
              dt * k21 * ((M_L + u_L + dt * k12 * M_P') * d3) -
              dt * k31 * ((M_T + dt * k13 * M_P') * d2) := by rw [h1, h2]
          _ = det * M_P' - dt * k21 * (M_L + u_L) * d3 - dt * k31 * M_T * d2 := by
              dsimp [det, d2, d3, pbpkDet3]
              ring
      exact eq_div_of_mul_eq hd23 h_num
    rw [h_step]
    have hdet_mul : det * M_P' =
        (M_P + u_P) * d2 * d3 + dt * k21 * (M_L + u_L) * d3 + dt * k31 * M_T * d2 := by
      dsimp [M_P']
      exact mul_div_cancel₀ _ hdet
    rw [hdet_mul]
    have hcancel :
        ((M_P + u_P) * d2 * d3 + dt * k21 * (M_L + u_L) * d3 + dt * k31 * M_T * d2 -
          dt * k21 * (M_L + u_L) * d3 - dt * k31 * M_T * d2) = (M_P + u_P) * (d2 * d3) := by
      ring
    rw [hcancel]
    exact mul_div_cancel_right₀ (M_P + u_P) (mul_ne_zero hd2 hd3)
  · have h_lhs :
        -dt * k12 * M_P' + (1 + dt * (k21 + k_cyp)) * ((M_L + u_L + dt * k12 * M_P') / d2) =
        -dt * k12 * M_P' + (M_L + u_L + dt * k12 * M_P') := by
      change -dt * k12 * M_P' + d2 * ((M_L + u_L + dt * k12 * M_P') / d2) = _
      rw [mul_div_cancel₀ _ hd2]
    rw [h_lhs]
    ring
  · have h_lhs :
        -dt * k13 * M_P' + (1 + dt * k31) * ((M_T + dt * k13 * M_P') / d3) =
        -dt * k13 * M_P' + (M_T + dt * k13 * M_P') := by
      change -dt * k13 * M_P' + d3 * ((M_T + dt * k13 * M_P') / d3) = _
      rw [mul_div_cancel₀ _ hd3]
    rw [h_lhs]
    ring

/-- Uniqueness of solutions to `pbpkLinearStepEq` under positive diagonals and determinant. -/
lemma pbpkLinearStepEq_unique
    (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      M_P1 M_L1 M_T1 M_P2 M_L2 M_T2 : ℝ)
    (hd2 : 1 + dt * (k21 + k_cyp) ≠ 0)
    (hd3 : 1 + dt * k31 ≠ 0)
    (hdet : pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt ≠ 0)
    (h1 : pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L M_P1 M_L1 M_T1)
    (h2 : pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L M_P2 M_L2 M_T2) :
    M_P1 = M_P2 ∧ M_L1 = M_L2 ∧ M_T1 = M_T2 := by
  rcases h1 with ⟨e11, e12, e13⟩
  rcases h2 with ⟨e21, e22, e23⟩
  set d2 : ℝ := 1 + dt * (k21 + k_cyp)
  set d3 : ℝ := 1 + dt * k31
  have hL_diff : d2 * (M_L1 - M_L2) = dt * k12 * (M_P1 - M_P2) := by
    dsimp [d2]
    linarith
  have hT_diff : d3 * (M_T1 - M_T2) = dt * k13 * (M_P1 - M_P2) := by
    dsimp [d3]
    linarith
  have hP_scaled :
      pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt * (M_P1 - M_P2) = 0 := by
    have hP_base :
        (1 + dt * (k12 + k13 + k_ren)) * (M_P1 - M_P2) -
          dt * k21 * (M_L1 - M_L2) - dt * k31 * (M_T1 - M_T2) = 0 := by
      linarith
    have h_ident :
        pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt * (M_P1 - M_P2) =
          d2 * d3 *
            ((1 + dt * (k12 + k13 + k_ren)) * (M_P1 - M_P2) -
              dt * k21 * (M_L1 - M_L2) - dt * k31 * (M_T1 - M_T2)) +
          dt * k21 * d3 * (d2 * (M_L1 - M_L2) - dt * k12 * (M_P1 - M_P2)) +
          dt * k31 * d2 * (d3 * (M_T1 - M_T2) - dt * k13 * (M_P1 - M_P2)) := by
      unfold pbpkDet3
      dsimp [d2, d3]
      ring
    rw [h_ident, hP_base, hL_diff, hT_diff]
    ring
  have hP_diff0 : M_P1 - M_P2 = 0 := (mul_eq_zero.mp hP_scaled).resolve_left hdet
  have hP_eq : M_P1 = M_P2 := sub_eq_zero.mp hP_diff0
  have hL_scaled : d2 * (M_L1 - M_L2) = 0 := by
    rw [hL_diff, hP_diff0, mul_zero]
  have hL_eq : M_L1 = M_L2 := sub_eq_zero.mp ((mul_eq_zero.mp hL_scaled).resolve_left hd2)
  have hT_scaled : d3 * (M_T1 - M_T2) = 0 := by
    rw [hT_diff, hP_diff0, mul_zero]
  have hT_eq : M_T1 = M_T2 := sub_eq_zero.mp ((mul_eq_zero.mp hT_scaled).resolve_left hd3)
  exact ⟨hP_eq, hL_eq, hT_eq⟩

/-- Full 5-component mass state for the 3-compartment PBPK system:
plasma `M_P`, liver `M_L`, peripheral `M_T`, cumulative renal cleared mass `C_ren`,
and cumulative hepatic metabolite mass `M_met`. -/
structure PBPKMassState where
  /-- Plasma parent drug mass (mg). -/
  M_P : ℝ
  /-- Liver parent drug mass (mg). -/
  M_L : ℝ
  /-- Peripheral tissue parent drug mass (mg). -/
  M_T : ℝ
  /-- Cumulative parent drug mass cleared renally (`SystemicPBPK.C_P_renal`, mg). -/
  C_ren : ℝ
  /-- Cumulative hepatic CYP metabolite mass generated (`SystemicPBPK.M_met_gen`, mg). -/
  M_met : ℝ

/-- Total tracked mass across compartments and cumulative clearance/metabolite sinks. -/
def pbpkTotalMass (s : PBPKMassState) : ℝ :=
  s.M_P + s.M_L + s.M_T + s.C_ren + s.M_met

/-- Single Patankar-IMEX step on `PBPKMassState` using `solvePBPK3`. -/
noncomputable def pbpkStepState
    (k12 k21 k13 k31 k_ren dt : ℝ)
    (k_cyp u_P u_L : ℝ) (s : PBPKMassState) : PBPKMassState :=
  let sol := solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt s.M_P s.M_L s.M_T u_P u_L
  { M_P := sol.1
    M_L := sol.2.1
    M_T := sol.2.2
    C_ren := s.C_ren + dt * k_ren * sol.1
    M_met := s.M_met + dt * k_cyp * sol.2.1 }

/-- Multi-step PBPK trajectory on `ℕ` with time-varying effective CYP clearance rate
`k_cyp : ℕ → ℝ` and plasma/liver dosing schedules `u_P, u_L : ℕ → ℝ`. -/
noncomputable def pbpkTraj
    (k12 k21 k13 k31 k_ren dt : ℝ)
    (k_cyp u_P u_L : ℕ → ℝ) (s0 : PBPKMassState) : ℕ → PBPKMassState
  | 0 => s0
  | n + 1 =>
      pbpkStepState k12 k21 k13 k31 k_ren dt (k_cyp n) (u_P n) (u_L n)
        (pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 n)

/-- **Theorem 1 (`pbpk_three_compartment_mass_conservation`)**:
1. Exact single-step mass conservation (`Delta M_total = 0`) for any solution of the nonlinear
   Michaelis-Menten implicit-Euler step `pbpkNonlinearStepEq`.
2. Exact single-step mass conservation (`Delta M_total = 0`) for any solution of the Patankar-IMEX
   3x3 M-matrix linearized step `pbpkLinearStepEq`.
3. Non-vacuous unique existence for the linearized M-matrix system via the explicit solver
   `solvePBPK3` for all non-negative parameters and `dt > 0`.
4. Non-vacuous strictly positive witness for the nonlinear Michaelis-Menten implicit-Euler
   equations `pbpkNonlinearStepEq`.
5. Multi-step inductive trajectory mass conservation across all `n : ℕ`:
   `pbpkTotalMass (pbpkTraj ... n) = pbpkTotalMass s0 + ∑ t ∈ Finset.range n, (u_P t + u_L t)`. -/
theorem pbpk_three_compartment_mass_conservation :
    (∀ (V_L V_max K_m k12 k21 k13 k31 k_ren dt
        M_P M_L M_T C_ren M_met u_P u_L M_P' M_L' M_T' : ℝ),
      pbpkNonlinearStepEq V_L V_max K_m k12 k21 k13 k31 k_ren dt
        M_P M_L M_T u_P u_L M_P' M_L' M_T' →
      let C_ren' := C_ren + dt * k_ren * M_P'
      let M_met' := M_met + dt * mmFlux V_max K_m (M_L' / V_L)
      (M_P' + M_L' + M_T' + C_ren' + M_met') -
        (M_P + M_L + M_T + C_ren + M_met + (u_P + u_L)) = 0) ∧
    (∀ (k12 k21 k13 k31 k_ren k_cyp dt
        M_P M_L M_T C_ren M_met u_P u_L M_P' M_L' M_T' : ℝ),
      pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt
        M_P M_L M_T u_P u_L M_P' M_L' M_T' →
      let C_ren' := C_ren + dt * k_ren * M_P'
      let M_met' := M_met + dt * k_cyp * M_L'
      (M_P' + M_L' + M_T' + C_ren' + M_met') -
        (M_P + M_L + M_T + C_ren + M_met + (u_P + u_L)) = 0) ∧
    (∀ (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L : ℝ),
      0 ≤ k12 → 0 ≤ k21 → 0 ≤ k13 → 0 ≤ k31 → 0 ≤ k_ren → 0 ≤ k_cyp → 0 < dt →
      let sol := solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
        sol.1 sol.2.1 sol.2.2 ∧
      ∀ (M_P'' M_L'' M_T'' : ℝ),
        pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
          M_P'' M_L'' M_T'' →
        M_P'' = sol.1 ∧ M_L'' = sol.2.1 ∧ M_T'' = sol.2.2) ∧
    (∃ (V_L V_max K_m k12 k21 k13 k31 k_ren dt M_P M_L M_T u_P u_L M_P' M_L' M_T' : ℝ),
      0 < V_L ∧ 0 < V_max ∧ 0 < K_m ∧ 0 < k12 ∧ 0 < k21 ∧ 0 < k13 ∧ 0 < k31 ∧ 0 < k_ren ∧
      0 < dt ∧ 0 < M_P ∧ 0 < M_L ∧ 0 < M_T ∧ 0 < u_P ∧ 0 < u_L ∧
      0 < M_P' ∧ 0 < M_L' ∧ 0 < M_T' ∧
      pbpkNonlinearStepEq V_L V_max K_m k12 k21 k13 k31 k_ren dt
        M_P M_L M_T u_P u_L M_P' M_L' M_T') ∧
    (∀ (k12 k21 k13 k31 k_ren dt : ℝ) (k_cyp u_P u_L : ℕ → ℝ) (s0 : PBPKMassState),
      0 ≤ k12 → 0 ≤ k21 → 0 ≤ k13 → 0 ≤ k31 → 0 ≤ k_ren → 0 < dt →
      (∀ t : ℕ, 0 ≤ k_cyp t) →
      ∀ n : ℕ,
        pbpkTotalMass (pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 n) =
          pbpkTotalMass s0 + ∑ t ∈ Finset.range n, (u_P t + u_L t)) := by
  have h_nl_cons : ∀ (V_L V_max K_m k12 k21 k13 k31 k_ren dt
      M_P M_L M_T C_ren M_met u_P u_L M_P' M_L' M_T' : ℝ),
      pbpkNonlinearStepEq V_L V_max K_m k12 k21 k13 k31 k_ren dt
        M_P M_L M_T u_P u_L M_P' M_L' M_T' →
      let C_ren' := C_ren + dt * k_ren * M_P'
      let M_met' := M_met + dt * mmFlux V_max K_m (M_L' / V_L)
      (M_P' + M_L' + M_T' + C_ren' + M_met') -
        (M_P + M_L + M_T + C_ren + M_met + (u_P + u_L)) = 0 := by
    intro V_L V_max K_m k12 k21 k13 k31 k_ren dt
      M_P M_L M_T C_ren M_met u_P u_L M_P' M_L' M_T' hEq
    rcases hEq with ⟨h1, h2, h3⟩
    dsimp only
    linarith
  have h_lin_cons : ∀ (k12 k21 k13 k31 k_ren k_cyp dt
      M_P M_L M_T C_ren M_met u_P u_L M_P' M_L' M_T' : ℝ),
      pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt
        M_P M_L M_T u_P u_L M_P' M_L' M_T' →
      let C_ren' := C_ren + dt * k_ren * M_P'
      let M_met' := M_met + dt * k_cyp * M_L'
      (M_P' + M_L' + M_T' + C_ren' + M_met') -
        (M_P + M_L + M_T + C_ren + M_met + (u_P + u_L)) = 0 := by
    intro k12 k21 k13 k31 k_ren k_cyp dt
      M_P M_L M_T C_ren M_met u_P u_L M_P' M_L' M_T' hEq
    rcases hEq with ⟨h1, h2, h3⟩
    dsimp only
    linarith
  have h_exist_unique :
      ∀ (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L : ℝ),
        0 ≤ k12 → 0 ≤ k21 → 0 ≤ k13 → 0 ≤ k31 → 0 ≤ k_ren → 0 ≤ k_cyp → 0 < dt →
        let sol := solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
        pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
          sol.1 sol.2.1 sol.2.2 ∧
        ∀ (M_P'' M_L'' M_T'' : ℝ),
          pbpkLinearStepEq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
            M_P'' M_L'' M_T'' →
          M_P'' = sol.1 ∧ M_L'' = sol.2.1 ∧ M_T'' = sol.2.2 := by
    intro k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      hk12 hk21 hk13 hk31 hkren hkcyp hdt
    have hd2_pos : 0 < 1 + dt * (k21 + k_cyp) := by positivity
    have hd3_pos : 0 < 1 + dt * k31 := by positivity
    have hdet_ge : 1 ≤ pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt :=
      pbpkDet3_ge_one k12 k21 k13 k31 k_ren k_cyp dt hk12 hk21 hk13 hk31 hkren hkcyp hdt.le
    have hdet_pos : 0 < pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt := by linarith
    have hsat := solvePBPK3_satisfies_eq k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      hd2_pos.ne' hd3_pos.ne' hdet_pos.ne'
    refine ⟨hsat, ?_⟩
    intro M_P'' M_L'' M_T'' h_other
    exact pbpkLinearStepEq_unique k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      M_P'' M_L'' M_T'' _ _ _ hd2_pos.ne' hd3_pos.ne' hdet_pos.ne' h_other hsat
  refine ⟨h_nl_cons, h_lin_cons, h_exist_unique, ?_, ?_⟩
  · refine ⟨1, 2, 1, 1, 1, 1, 1, 1, 1, 3, (1 / 2 : ℝ), 2, 2, (1 / 2 : ℝ), 2, 1, 2, ?_⟩
    norm_num [pbpkNonlinearStepEq, mmFlux]
  · intro k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0
      hk12 hk21 hk13 hk31 hkren hdt hkcyp n
    induction n with
    | zero =>
        simp [pbpkTraj]
    | succ n ih =>
        have hstep_eq :
            pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 (n + 1) =
              pbpkStepState k12 k21 k13 k31 k_ren dt (k_cyp n) (u_P n) (u_L n)
                (pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 n) := rfl
        set sn := pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 n
        have hsat := (h_exist_unique k12 k21 k13 k31 k_ren (k_cyp n) dt
          sn.M_P sn.M_L sn.M_T (u_P n) (u_L n)
          hk12 hk21 hk13 hk31 hkren (hkcyp n) hdt).1
        have hcons := h_lin_cons k12 k21 k13 k31 k_ren (k_cyp n) dt
          sn.M_P sn.M_L sn.M_T sn.C_ren sn.M_met (u_P n) (u_L n) _ _ _ hsat
        have hstep_total :
            pbpkTotalMass (pbpkStepState k12 k21 k13 k31 k_ren dt (k_cyp n) (u_P n) (u_L n) sn) =
              pbpkTotalMass sn + (u_P n + u_L n) := by
          unfold pbpkTotalMass pbpkStepState
          dsimp only at hcons ⊢
          linarith
        rw [hstep_eq, hstep_total, ih, Finset.sum_range_succ]
        ring

end SystemicPBPK

/-! ## Section 2: Unconditional Positivity & Saturable Michaelis-Menten Bounds -/

section PositivityAndMM

/-- Scalar Patankar-weighted explicit-destruction update for hepatic Michaelis-Menten
clearance: `C_L^{n+1} = (C_L + dt * P_in) / (1 + dt * (d_out + V_max / (V_L * (K_m + C_L))))`. -/
noncomputable def patankarMMConcStep (C_L P_in d_out V_max K_m V_L dt : ℝ) : ℝ :=
  (C_L + dt * P_in) / (1 + dt * (d_out + V_max / (V_L * (K_m + C_L))))

/-- Unconditionally `[0, 1]`-bounded Patankar biomass turnover step
(`lobule_multiorgan_sim.py:820`). -/
noncomputable def patankarBiomassStep (w r_prol r_death dt : ℝ) : ℝ :=
  w * (1 + dt * r_prol) / (1 + dt * (r_prol * w + r_death))

/-- Physiological `SystemicPBPK` parameter structure matching `pbpk_liver_model.py:345-372`. -/
structure PBPKPhysParams where
  /-- Plasma volume `V_plasma > 0`. -/
  V_plasma : ℝ
  /-- Liver volume `V_liver > 0`. -/
  V_liver : ℝ
  /-- Peripheral tissue volume `V_periph > 0`. -/
  V_periph : ℝ
  /-- Hepatic blood flow `Q_liver ≥ 0`. -/
  Q_liver : ℝ
  /-- Peripheral blood flow `Q_periph ≥ 0`. -/
  Q_periph : ℝ
  /-- Liver-to-plasma partition coefficient `Kp_liver > 0`. -/
  Kp_liver : ℝ
  /-- Peripheral-to-plasma partition coefficient `Kp_periph > 0`. -/
  Kp_periph : ℝ
  /-- Renal clearance `CL_renal ≥ 0`. -/
  CL_renal : ℝ
  /-- Maximum hepatic CYP velocity `V_max_cyp ≥ 0`. -/
  V_max_cyp : ℝ
  /-- Hepatic CYP Michaelis constant `K_m_cyp > 0`. -/
  K_m_cyp : ℝ

/-- Solve 3-compartment PBPK directly from `PBPKPhysParams` and Picard reference `C_L_star`,
returning updated masses `(M_P', M_L', M_T')`. -/
noncomputable def solvePBPK3Phys
    (p : PBPKPhysParams) (C_L_star dt M_P M_L M_T u_P u_L : ℝ) : ℝ × ℝ × ℝ :=
  solvePBPK3
    (p.Q_liver / p.V_plasma)
    (p.Q_liver / (p.Kp_liver * p.V_liver))
    (p.Q_periph / p.V_plasma)
    (p.Q_periph / (p.Kp_periph * p.V_periph))
    (p.CL_renal / p.V_plasma)
    (patankarCypRate p.V_max_cyp p.K_m_cyp p.V_liver C_L_star)
    dt M_P M_L M_T u_P u_L

/-- **Theorem 2 (`pbpk_positivity_and_mm_bounds`)**:
1. Saturable Michaelis-Menten bounds: for all `V_max ≥ 0, K_m > 0, C_L ≥ 0`,
   `0 ≤ mmFlux V_max K_m C_L ≤ min V_max ((V_max / K_m) * C_L)`, `mmFlux V_max K_m 0 = 0`,
   and monotonicity in `C_L ≥ 0` (strictly increasing when `0 < V_max`).
2. Strict determinant lower bound `1 ≤ pbpkDet3` and unconditional non-negativity of `solvePBPK3`
   (both in rate form and in physiological `SystemicPBPK` concentration form `solvePBPK3Phys`),
   plus inductive trajectory non-negativity across all `n : ℕ`.
3. Unconditional non-negativity of the scalar Patankar-MM concentration update
   `patankarMMConcStep` for all `dt > 0`.
4. Unconditional `[0, 1]` invariance of `patankarBiomassStep` for all `dt ≥ 0`. -/
theorem pbpk_positivity_and_mm_bounds :
    (∀ (V_max K_m C_L : ℝ),
      0 ≤ V_max → 0 < K_m → 0 ≤ C_L →
      0 ≤ mmFlux V_max K_m C_L ∧
      mmFlux V_max K_m C_L ≤ V_max ∧
      mmFlux V_max K_m C_L ≤ (V_max / K_m) * C_L ∧
      mmFlux V_max K_m C_L ≤ min V_max ((V_max / K_m) * C_L) ∧
      mmFlux V_max K_m 0 = 0) ∧
    (∀ (V_max K_m C_1 C_2 : ℝ),
      0 ≤ V_max → 0 < K_m → 0 ≤ C_1 → C_1 ≤ C_2 →
      mmFlux V_max K_m C_1 ≤ mmFlux V_max K_m C_2) ∧
    (∀ (V_max K_m C_1 C_2 : ℝ),
      0 < V_max → 0 < K_m → 0 ≤ C_1 → C_1 < C_2 →
      mmFlux V_max K_m C_1 < mmFlux V_max K_m C_2) ∧
    (∀ (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L : ℝ),
      0 ≤ k12 → 0 ≤ k21 → 0 ≤ k13 → 0 ≤ k31 → 0 ≤ k_ren → 0 ≤ k_cyp → 0 < dt →
      0 ≤ M_P → 0 ≤ M_L → 0 ≤ M_T → 0 ≤ u_P → 0 ≤ u_L →
      let sol := solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      1 ≤ pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt ∧
      0 ≤ sol.1 ∧ 0 ≤ sol.2.1 ∧ 0 ≤ sol.2.2) ∧
    (∀ (p : PBPKPhysParams) (C_L_star dt C_P C_L C_T u_P u_L : ℝ),
      0 < p.V_plasma → 0 < p.V_liver → 0 < p.V_periph →
      0 ≤ p.Q_liver → 0 ≤ p.Q_periph → 0 < p.Kp_liver → 0 < p.Kp_periph →
      0 ≤ p.CL_renal → 0 ≤ p.V_max_cyp → 0 < p.K_m_cyp →
      0 ≤ C_L_star → 0 < dt → 0 ≤ C_P → 0 ≤ C_L → 0 ≤ C_T → 0 ≤ u_P → 0 ≤ u_L →
      let sol := solvePBPK3Phys p C_L_star dt
        (p.V_plasma * C_P) (p.V_liver * C_L) (p.V_periph * C_T) u_P u_L
      0 ≤ sol.1 / p.V_plasma ∧ 0 ≤ sol.2.1 / p.V_liver ∧ 0 ≤ sol.2.2 / p.V_periph) ∧
    (∀ (k12 k21 k13 k31 k_ren dt : ℝ) (k_cyp u_P u_L : ℕ → ℝ) (s0 : PBPKMassState),
      0 ≤ k12 → 0 ≤ k21 → 0 ≤ k13 → 0 ≤ k31 → 0 ≤ k_ren → 0 < dt →
      0 ≤ s0.M_P → 0 ≤ s0.M_L → 0 ≤ s0.M_T → 0 ≤ s0.C_ren → 0 ≤ s0.M_met →
      (∀ t : ℕ, 0 ≤ k_cyp t) → (∀ t : ℕ, 0 ≤ u_P t) → (∀ t : ℕ, 0 ≤ u_L t) →
      ∀ n : ℕ,
        let sn := pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 n
        0 ≤ sn.M_P ∧ 0 ≤ sn.M_L ∧ 0 ≤ sn.M_T ∧ 0 ≤ sn.C_ren ∧ 0 ≤ sn.M_met) ∧
    (∀ (C_L P_in d_out V_max K_m V_L dt : ℝ),
      0 ≤ C_L → 0 ≤ P_in → 0 ≤ d_out → 0 ≤ V_max → 0 < K_m → 0 < V_L → 0 < dt →
      0 ≤ patankarMMConcStep C_L P_in d_out V_max K_m V_L dt) ∧
    (∀ (w r_prol r_death dt : ℝ),
      0 ≤ w → w ≤ 1 → 0 ≤ r_prol → 0 ≤ r_death → 0 ≤ dt →
      0 ≤ patankarBiomassStep w r_prol r_death dt ∧
      patankarBiomassStep w r_prol r_death dt ≤ 1) := by
  have h_solve_nonneg :
      ∀ (k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L : ℝ),
        0 ≤ k12 → 0 ≤ k21 → 0 ≤ k13 → 0 ≤ k31 → 0 ≤ k_ren → 0 ≤ k_cyp → 0 < dt →
        0 ≤ M_P → 0 ≤ M_L → 0 ≤ M_T → 0 ≤ u_P → 0 ≤ u_L →
        let sol := solvePBPK3 k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
        1 ≤ pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt ∧
        0 ≤ sol.1 ∧ 0 ≤ sol.2.1 ∧ 0 ≤ sol.2.2 := by
    intro k12 k21 k13 k31 k_ren k_cyp dt M_P M_L M_T u_P u_L
      hk12 hk21 hk13 hk31 hkren hkcyp hdt hMP hML hMT huP huL
    have hdet : 1 ≤ pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt :=
      pbpkDet3_ge_one k12 k21 k13 k31 k_ren k_cyp dt hk12 hk21 hk13 hk31 hkren hkcyp hdt.le
    have hdet_pos : 0 < pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt := by linarith
    have hd2_pos : 0 < 1 + dt * (k21 + k_cyp) := by positivity
    have hd3_pos : 0 < 1 + dt * k31 := by positivity
    have hbP : 0 ≤ M_P + u_P := by linarith
    have hbL : 0 ≤ M_L + u_L := by linarith
    dsimp [solvePBPK3]
    have hMP' : 0 ≤ ((M_P + u_P) * (1 + dt * (k21 + k_cyp)) * (1 + dt * k31) +
        dt * k21 * (M_L + u_L) * (1 + dt * k31) +
        dt * k31 * M_T * (1 + dt * (k21 + k_cyp))) /
        pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt := by
      positivity
    have hML' : 0 ≤ ((M_L + u_L) + dt * k12 * (((M_P + u_P) * (1 + dt * (k21 + k_cyp)) *
        (1 + dt * k31) + dt * k21 * (M_L + u_L) * (1 + dt * k31) +
        dt * k31 * M_T * (1 + dt * (k21 + k_cyp))) /
        pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt)) / (1 + dt * (k21 + k_cyp)) := by
      positivity
    have hMT' : 0 ≤ (M_T + dt * k13 * (((M_P + u_P) * (1 + dt * (k21 + k_cyp)) *
        (1 + dt * k31) + dt * k21 * (M_L + u_L) * (1 + dt * k31) +
        dt * k31 * M_T * (1 + dt * (k21 + k_cyp))) /
        pbpkDet3 k12 k21 k13 k31 k_ren k_cyp dt)) / (1 + dt * k31) := by
      positivity
    exact ⟨hdet, hMP', hML', hMT'⟩
  refine ⟨?_, ?_, ?_, h_solve_nonneg, ?_, ?_, ?_, ?_⟩
  · intro V_max K_m C_L hV hKm hC
    have hden_pos : 0 < K_m + C_L := by linarith
    have h0 : 0 ≤ mmFlux V_max K_m C_L := by
      dsimp [mmFlux]
      positivity
    have h_le_Vmax : mmFlux V_max K_m C_L ≤ V_max := by
      dsimp [mmFlux]
      rw [div_le_iff₀ hden_pos]
      nlinarith
    have h_le_lin : mmFlux V_max K_m C_L ≤ (V_max / K_m) * C_L := by
      dsimp [mmFlux]
      rw [div_le_iff₀ hden_pos]
      have hsub : (V_max / K_m) * C_L * (K_m + C_L) - V_max * C_L =
          (V_max / K_m) * (C_L * C_L) := by
        field_simp [hKm.ne']
        ring
      have hdiff_nonneg : 0 ≤ (V_max / K_m) * (C_L * C_L) := by positivity
      linarith
    have h_le_min : mmFlux V_max K_m C_L ≤ min V_max ((V_max / K_m) * C_L) :=
      le_min h_le_Vmax h_le_lin
    have h_zero : mmFlux V_max K_m 0 = 0 := by
      dsimp [mmFlux]
      simp
    exact ⟨h0, h_le_Vmax, h_le_lin, h_le_min, h_zero⟩
  · intro V_max K_m C_1 C_2 hV hKm hC1 hle
    dsimp [mmFlux]
    have hd1 : 0 < K_m + C_1 := by linarith
    have hd2 : 0 < K_m + C_2 := by linarith
    rw [div_le_div_iff₀ hd1 hd2]
    have hdiff : V_max * C_2 * (K_m + C_1) - V_max * C_1 * (K_m + C_2) =
        V_max * K_m * (C_2 - C_1) := by ring
    have hpos : 0 ≤ V_max * K_m * (C_2 - C_1) := by
      have hc : 0 ≤ C_2 - C_1 := by linarith
      positivity
    linarith
  · intro V_max K_m C_1 C_2 hV hKm hC1 hlt
    dsimp [mmFlux]
    have hd1 : 0 < K_m + C_1 := by linarith
    have hd2 : 0 < K_m + C_2 := by linarith
    rw [div_lt_div_iff₀ hd1 hd2]
    have hdiff : V_max * C_2 * (K_m + C_1) - V_max * C_1 * (K_m + C_2) =
        V_max * K_m * (C_2 - C_1) := by ring
    have hpos : 0 < V_max * K_m * (C_2 - C_1) := by
      have hc : 0 < C_2 - C_1 := by linarith
      positivity
    linarith
  · intro p C_L_star dt C_P C_L C_T u_P u_L
      hVp hVl hVt hQl hQt hKpl hKpt hCLr hVmax hKm hCs hdt hCP hCL hCT huP huL
    have hk12 : 0 ≤ p.Q_liver / p.V_plasma := div_nonneg hQl hVp.le
    have hk21 : 0 ≤ p.Q_liver / (p.Kp_liver * p.V_liver) := by positivity
    have hk13 : 0 ≤ p.Q_periph / p.V_plasma := div_nonneg hQt hVp.le
    have hk31 : 0 ≤ p.Q_periph / (p.Kp_periph * p.V_periph) := by positivity
    have hkren : 0 ≤ p.CL_renal / p.V_plasma := div_nonneg hCLr hVp.le
    have hkcyp : 0 ≤ patankarCypRate p.V_max_cyp p.K_m_cyp p.V_liver C_L_star := by
      dsimp [patankarCypRate]
      have hden : 0 < p.V_liver * (p.K_m_cyp + C_L_star) := by positivity
      exact div_nonneg hVmax hden.le
    have hMP : 0 ≤ p.V_plasma * C_P := mul_nonneg hVp.le hCP
    have hML : 0 ≤ p.V_liver * C_L := mul_nonneg hVl.le hCL
    have hMT : 0 ≤ p.V_periph * C_T := mul_nonneg hVt.le hCT
    have hres := h_solve_nonneg
      (p.Q_liver / p.V_plasma)
      (p.Q_liver / (p.Kp_liver * p.V_liver))
      (p.Q_periph / p.V_plasma)
      (p.Q_periph / (p.Kp_periph * p.V_periph))
      (p.CL_renal / p.V_plasma)
      (patankarCypRate p.V_max_cyp p.K_m_cyp p.V_liver C_L_star)
      dt (p.V_plasma * C_P) (p.V_liver * C_L) (p.V_periph * C_T) u_P u_L
      hk12 hk21 hk13 hk31 hkren hkcyp hdt hMP hML hMT huP huL
    dsimp [solvePBPK3Phys]
    exact ⟨div_nonneg hres.2.1 hVp.le, div_nonneg hres.2.2.1 hVl.le, div_nonneg hres.2.2.2 hVt.le⟩
  · intro k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0
      hk12 hk21 hk13 hk31 hkren hdt hMP0 hML0 hMT0 hC0 hM0 hkcyp huP huL n
    induction n with
    | zero =>
        exact ⟨hMP0, hML0, hMT0, hC0, hM0⟩
    | succ n ih =>
        set sn := pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 n
        have hstep := h_solve_nonneg k12 k21 k13 k31 k_ren (k_cyp n) dt
          sn.M_P sn.M_L sn.M_T (u_P n) (u_L n)
          hk12 hk21 hk13 hk31 hkren (hkcyp n) hdt
          ih.1 ih.2.1 ih.2.2.1 (huP n) (huL n)
        set sol := solvePBPK3 k12 k21 k13 k31 k_ren (k_cyp n) dt
          sn.M_P sn.M_L sn.M_T (u_P n) (u_L n)
        have hnext :
            pbpkTraj k12 k21 k13 k31 k_ren dt k_cyp u_P u_L s0 (n + 1) =
              { M_P := sol.1
                M_L := sol.2.1
                M_T := sol.2.2
                C_ren := sn.C_ren + dt * k_ren * sol.1
                M_met := sn.M_met + dt * k_cyp n * sol.2.1 } := rfl
        rw [hnext]
        refine ⟨hstep.2.1, hstep.2.2.1, hstep.2.2.2, ?_, ?_⟩
        · exact add_nonneg ih.2.2.2.1 (mul_nonneg (mul_nonneg hdt.le hkren) hstep.2.1)
        · exact add_nonneg ih.2.2.2.2 (mul_nonneg (mul_nonneg hdt.le (hkcyp n)) hstep.2.2.1)
  · intro C_L P_in d_out V_max K_m V_L dt hCL hPin hdout hVmax hKm hVL hdt
    dsimp [patankarMMConcStep]
    have hden_pos : 0 < V_L * (K_m + C_L) := by positivity
    positivity
  · intro w r_prol r_death dt hw0 hw1 hrp hrd hdt
    dsimp [patankarBiomassStep]
    have hden_pos : 0 < 1 + dt * (r_prol * w + r_death) := by positivity
    refine ⟨by positivity, ?_⟩
    rw [div_le_one hden_pos]
    have hdiff : 1 + dt * (r_prol * w + r_death) - w * (1 + dt * r_prol) =
        (1 - w) + dt * r_death := by ring
    have hdiff_nonneg : 0 ≤ (1 - w) + dt * r_death := by
      have h1w : 0 ≤ 1 - w := by linarith
      positivity
    linarith

end PositivityAndMM

/-! ## Section 3: Hepatic Lobule 3-Zone Inverse Oxygen / CYP Zonation Gradient -/

section HepaticZonation

/-- Hill-1 hypoxic CYP induction profile `e_CYP(O) = K / (K + O)`. -/
noncomputable def cypProfile1 (K O : ℝ) : ℝ :=
  K / (K + O)

/-- General Hill power hypoxic CYP induction profile `e_CYP(O) = K^gamma / (K^gamma + O^gamma)`. -/
noncomputable def cypProfile (K gamma O : ℝ) : ℝ :=
  K ^ gamma / (K ^ gamma + O ^ gamma)

/-- Toxic CYP metabolite generation flux under saturable parent drug exposure `p`:
`F_gen(O, p) = e_CYP(O) * mmFlux V_max K_m p`. -/
noncomputable def toxicMetabFlux (K gamma O V_max K_m p : ℝ) : ℝ :=
  cypProfile K gamma O * mmFlux V_max K_m p

/-- **Theorem 3 (`hepatic_zonation_inverse_gradient`)**:
Given periportal (`O_1`), mid-lobular (`O_2`), and pericentral (`O_3`) sinusoidal oxygen levels
satisfying `0 < O_3 < O_2 < O_1`:
1. Hill-1 (`gamma = 1`) CYP induction satisfies `0 < cypProfile1 K O_1 < cypProfile1 K O_2 <
   cypProfile1 K O_3 < 1` for all `K > 0`.
2. General positive-power Hill (`gamma > 0`) CYP induction satisfies
   `0 < cypProfile K gamma O_1 < cypProfile K gamma O_2 < cypProfile K gamma O_3 < 1`
   and agrees with `cypProfile1` at `gamma = 1`.
3. Under uniform parent drug exposure `p > 0` (both saturable Michaelis-Menten `toxicMetabFlux`
   and linear exposure `cypProfile K gamma O * p`), pericentral Zone-3 toxic metabolite
   generation is strictly maximal (`Z3 > Z2 > Z1 > 0`). -/
theorem hepatic_zonation_inverse_gradient :
    (∀ (K O_1 O_2 O_3 : ℝ),
      0 < K → 0 < O_3 → O_3 < O_2 → O_2 < O_1 →
      0 < cypProfile1 K O_1 ∧
      cypProfile1 K O_1 < cypProfile1 K O_2 ∧
      cypProfile1 K O_2 < cypProfile1 K O_3 ∧
      cypProfile1 K O_3 < 1) ∧
    (∀ (K O : ℝ), 0 < K → 0 < O → cypProfile K 1 O = cypProfile1 K O) ∧
    (∀ (K gamma O_1 O_2 O_3 : ℝ),
      0 < K → 0 < gamma → 0 < O_3 → O_3 < O_2 → O_2 < O_1 →
      0 < cypProfile K gamma O_1 ∧
      cypProfile K gamma O_1 < cypProfile K gamma O_2 ∧
      cypProfile K gamma O_2 < cypProfile K gamma O_3 ∧
      cypProfile K gamma O_3 < 1) ∧
    (∀ (K gamma O_1 O_2 O_3 V_max K_m p : ℝ),
      0 < K → 0 < gamma → 0 < O_3 → O_3 < O_2 → O_2 < O_1 →
      0 < V_max → 0 < K_m → 0 < p →
      0 < toxicMetabFlux K gamma O_1 V_max K_m p ∧
      toxicMetabFlux K gamma O_1 V_max K_m p < toxicMetabFlux K gamma O_2 V_max K_m p ∧
      toxicMetabFlux K gamma O_2 V_max K_m p < toxicMetabFlux K gamma O_3 V_max K_m p ∧
      0 < cypProfile K gamma O_1 * p ∧
      cypProfile K gamma O_1 * p < cypProfile K gamma O_2 * p ∧
      cypProfile K gamma O_2 * p < cypProfile K gamma O_3 * p) := by
  have h_gen :
      ∀ (K gamma O_1 O_2 O_3 : ℝ),
        0 < K → 0 < gamma → 0 < O_3 → O_3 < O_2 → O_2 < O_1 →
        0 < cypProfile K gamma O_1 ∧
        cypProfile K gamma O_1 < cypProfile K gamma O_2 ∧
        cypProfile K gamma O_2 < cypProfile K gamma O_3 ∧
        cypProfile K gamma O_3 < 1 := by
    intro K gamma O_1 O_2 O_3 hK hgamma hO3 h32 h21
    have hKg : 0 < K ^ gamma := Real.rpow_pos_of_pos hK gamma
    have hO3g : 0 < O_3 ^ gamma := Real.rpow_pos_of_pos hO3 gamma
    have hO2g : 0 < O_2 ^ gamma := Real.rpow_pos_of_pos (by linarith) gamma
    have hO1g : 0 < O_1 ^ gamma := Real.rpow_pos_of_pos (by linarith) gamma
    have h32g : O_3 ^ gamma < O_2 ^ gamma := Real.rpow_lt_rpow hO3.le h32 hgamma
    have h21g : O_2 ^ gamma < O_1 ^ gamma := Real.rpow_lt_rpow (by linarith) h21 hgamma
    have hd3_pos : 0 < K ^ gamma + O_3 ^ gamma := by linarith
    have hd2_pos : 0 < K ^ gamma + O_2 ^ gamma := by linarith
    have hd1_pos : 0 < K ^ gamma + O_1 ^ gamma := by linarith
    dsimp [cypProfile]
    refine ⟨div_pos hKg hd1_pos, ?_, ?_, ?_⟩
    · exact div_lt_div_of_pos_left hKg hd2_pos (by linarith)
    · exact div_lt_div_of_pos_left hKg hd3_pos (by linarith)
    · exact (div_lt_one hd3_pos).mpr (by linarith)
  have h_one : ∀ (K O : ℝ), 0 < K → 0 < O → cypProfile K 1 O = cypProfile1 K O := by
    intro K O _hK _hO
    dsimp [cypProfile, cypProfile1]
    rw [Real.rpow_one, Real.rpow_one]
  refine ⟨?_, h_one, h_gen, ?_⟩
  · intro K O_1 O_2 O_3 hK hO3 h32 h21
    have h := h_gen K 1 O_1 O_2 O_3 hK zero_lt_one hO3 h32 h21
    rw [h_one K O_1 hK (by linarith), h_one K O_2 hK (by linarith), h_one K O_3 hK hO3] at h
    exact h
  · intro K gamma O_1 O_2 O_3 V_max K_m p hK hgamma hO3 h32 h21 hV hKm hp
    have hprof := h_gen K gamma O_1 O_2 O_3 hK hgamma hO3 h32 h21
    have hmm_pos : 0 < mmFlux V_max K_m p := by
      dsimp [mmFlux]
      positivity
    dsimp [toxicMetabFlux]
    refine ⟨mul_pos hprof.1 hmm_pos, mul_lt_mul_of_pos_right hprof.2.1 hmm_pos,
      mul_lt_mul_of_pos_right hprof.2.2.1 hmm_pos,
      mul_pos hprof.1 hp, mul_lt_mul_of_pos_right hprof.2.1 hp,
      mul_lt_mul_of_pos_right hprof.2.2.1 hp⟩

end HepaticZonation

/-! ## Section 4: 1D Metric Band-Pass Attention & Monotonic Baseline Impossibility -/

section BandPassZone2

/-- P1-A 1D Gaussian metric band-pass kernel `exp(-(O - mu)^2 / (2 * sigma^2))`. -/
noncomputable def bandpassGauss (mu sigma O : ℝ) : ℝ :=
  Real.exp (-((O - mu) ^ 2) / (2 * sigma ^ 2))

/-- Rational metric band-pass surrogate `1 / (1 + ((O - mu) / sigma)^2)`. -/
noncomputable def bandpassRational (mu sigma O : ℝ) : ℝ :=
  1 / (1 + ((O - mu) / sigma) ^ 2)

/-- Affine memoryless baseline map `a * O + b`. -/
def affineKernel (a b O : ℝ) : ℝ :=
  a * O + b

/-- Logistic sigmoid activation `(1 + exp(-x))⁻¹`. -/
noncomputable def sigmoidUnit (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Sigmoid-affine memoryless baseline unit `sigmoidUnit (a * O + b)`. -/
noncomputable def sigmoidAffineKernel (a b O : ℝ) : ℝ :=
  sigmoidUnit (a * O + b)

/-- Strict monotonicity of `sigmoidUnit`. -/
lemma sigmoidUnit_strictMono : StrictMono sigmoidUnit := by
  intro x y hxy
  dsimp [sigmoidUnit]
  have hden_y : 0 < 1 + Real.exp (-y) := by
    have := Real.exp_pos (-y)
    linarith
  have hexp_lt : Real.exp (-y) < Real.exp (-x) := Real.exp_lt_exp.mpr (by linarith)
  exact inv_strictAnti₀ hden_y (by linarith)

/-- Bounds `0 < sigmoidUnit x < 1` for all `x : ℝ`. -/
lemma sigmoidUnit_bounds (x : ℝ) : 0 < sigmoidUnit x ∧ sigmoidUnit x < 1 := by
  dsimp [sigmoidUnit]
  have hexp_pos : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden_gt1 : 1 < 1 + Real.exp (-x) := by linarith
  have hden_pos : 0 < 1 + Real.exp (-x) := by linarith
  exact ⟨inv_pos.mpr hden_pos, inv_lt_one_of_one_lt₀ hden_gt1⟩

/-- **Theorem 4 (`bandpass_zone2_niche_uniqueness`)**:
1. For `mu = O_2`, `sigma > 0`, and `O_3 < O_2 < O_1`:
   - `bandpassGauss O_2 sigma` achieves unique peak `1` at Zone-2 (`O_2`) and strictly lower
     values in `(0, 1)` at both Zone-1 (`O_1`) and Zone-3 (`O_3`).
   - `bandpassRational O_2 sigma` achieves unique peak `1` at Zone-2 (`O_2`) and strictly lower
     values in `(0, 1)` at both Zone-1 (`O_1`) and Zone-3 (`O_3`).
2. Impossibility theorem for monotonic baselines:
   - Any `f : ℝ → ℝ` satisfying `Monotone f ∨ Antitone f` CANNOT satisfy
     `f O_1 < f O_2 ∧ f O_3 < f O_2` when `O_3 < O_2 < O_1`.
   - Concrete impossibility for every affine baseline `O ↦ a * O + b` and every sigmoid-affine
     unit `O ↦ sigmoidUnit (a * O + b)`. -/
theorem bandpass_zone2_niche_uniqueness :
    (∀ (sigma O_1 O_2 O_3 : ℝ),
      0 < sigma → O_3 < O_2 → O_2 < O_1 →
      bandpassGauss O_2 sigma O_2 = 1 ∧
      0 < bandpassGauss O_2 sigma O_1 ∧
      bandpassGauss O_2 sigma O_1 < bandpassGauss O_2 sigma O_2 ∧
      0 < bandpassGauss O_2 sigma O_3 ∧
      bandpassGauss O_2 sigma O_3 < bandpassGauss O_2 sigma O_2) ∧
    (∀ (sigma O_1 O_2 O_3 : ℝ),
      0 < sigma → O_3 < O_2 → O_2 < O_1 →
      bandpassRational O_2 sigma O_2 = 1 ∧
      0 < bandpassRational O_2 sigma O_1 ∧
      bandpassRational O_2 sigma O_1 < bandpassRational O_2 sigma O_2 ∧
      0 < bandpassRational O_2 sigma O_3 ∧
      bandpassRational O_2 sigma O_3 < bandpassRational O_2 sigma O_2) ∧
    (∀ (f : ℝ → ℝ) (O_1 O_2 O_3 : ℝ),
      (Monotone f ∨ Antitone f) → O_3 < O_2 → O_2 < O_1 →
      ¬ (f O_1 < f O_2 ∧ f O_3 < f O_2)) ∧
    (∀ (a b O_1 O_2 O_3 : ℝ), O_3 < O_2 → O_2 < O_1 →
      ¬ (affineKernel a b O_1 < affineKernel a b O_2 ∧
         affineKernel a b O_3 < affineKernel a b O_2)) ∧
    (∀ (a b O_1 O_2 O_3 : ℝ), O_3 < O_2 → O_2 < O_1 →
      ¬ (sigmoidAffineKernel a b O_1 < sigmoidAffineKernel a b O_2 ∧
         sigmoidAffineKernel a b O_3 < sigmoidAffineKernel a b O_2)) := by
  have h_imp : ∀ (f : ℝ → ℝ) (O_1 O_2 O_3 : ℝ),
      (Monotone f ∨ Antitone f) → O_3 < O_2 → O_2 < O_1 →
      ¬ (f O_1 < f O_2 ∧ f O_3 < f O_2) := by
    intro f O_1 O_2 O_3 hmono h32 h21 ⟨hlt1, hlt3⟩
    rcases hmono with hm | ha
    · have hle : f O_2 ≤ f O_1 := hm h21.le
      linarith
    · have hle : f O_2 ≤ f O_3 := ha h32.le
      linarith
  refine ⟨?_, ?_, h_imp, ?_, ?_⟩
  · intro sigma O_1 O_2 O_3 hsig h32 h21
    have hpeak : bandpassGauss O_2 sigma O_2 = 1 := by
      dsimp [bandpassGauss]
      rw [sub_self, zero_pow (by norm_num), neg_zero, zero_div, Real.exp_zero]
    have hsq1_pos : 0 < (O_1 - O_2) ^ 2 := sq_pos_of_ne_zero (by linarith)
    have hsq3_pos : 0 < (O_3 - O_2) ^ 2 := sq_pos_of_ne_zero (by linarith)
    have hden_pos : 0 < 2 * sigma ^ 2 := by positivity
    have harg1_neg : -((O_1 - O_2) ^ 2) / (2 * sigma ^ 2) < 0 := by
      have hpos : 0 < (O_1 - O_2) ^ 2 / (2 * sigma ^ 2) := div_pos hsq1_pos hden_pos
      linarith [show -((O_1 - O_2) ^ 2) / (2 * sigma ^ 2) =
        -((O_1 - O_2) ^ 2 / (2 * sigma ^ 2)) by ring]
    have harg3_neg : -((O_3 - O_2) ^ 2) / (2 * sigma ^ 2) < 0 := by
      have hpos : 0 < (O_3 - O_2) ^ 2 / (2 * sigma ^ 2) := div_pos hsq3_pos hden_pos
      linarith [show -((O_3 - O_2) ^ 2) / (2 * sigma ^ 2) =
        -((O_3 - O_2) ^ 2 / (2 * sigma ^ 2)) by ring]
    refine ⟨hpeak, ?_, ?_, ?_, ?_⟩
    · dsimp [bandpassGauss]; exact Real.exp_pos _
    · rw [hpeak]; dsimp [bandpassGauss]; exact Real.exp_lt_one_iff.mpr harg1_neg
    · dsimp [bandpassGauss]; exact Real.exp_pos _
    · rw [hpeak]; dsimp [bandpassGauss]; exact Real.exp_lt_one_iff.mpr harg3_neg
  · intro sigma O_1 O_2 O_3 hsig h32 h21
    have hpeak : bandpassRational O_2 sigma O_2 = 1 := by
      dsimp [bandpassRational]
      rw [sub_self, zero_div, zero_pow (by norm_num), add_zero, div_one]
    have hr1_pos : 0 < ((O_1 - O_2) / sigma) ^ 2 :=
      sq_pos_of_ne_zero (div_ne_zero (by linarith) hsig.ne')
    have hr3_pos : 0 < ((O_3 - O_2) / sigma) ^ 2 :=
      sq_pos_of_ne_zero (div_ne_zero (by linarith) hsig.ne')
    have hd1_gt1 : 1 < 1 + ((O_1 - O_2) / sigma) ^ 2 := by linarith
    have hd3_gt1 : 1 < 1 + ((O_3 - O_2) / sigma) ^ 2 := by linarith
    refine ⟨hpeak, ?_, ?_, ?_, ?_⟩
    · dsimp [bandpassRational]; positivity
    · rw [hpeak]; dsimp [bandpassRational]
      exact (div_lt_one (by linarith)).mpr hd1_gt1
    · dsimp [bandpassRational]; positivity
    · rw [hpeak]; dsimp [bandpassRational]
      exact (div_lt_one (by linarith)).mpr hd3_gt1
  · intro a b O_1 O_2 O_3 h32 h21
    have hma : Monotone (affineKernel a b) ∨ Antitone (affineKernel a b) := by
      rcases le_total 0 a with ha | ha
      · left; intro x y hxy; dsimp [affineKernel]; nlinarith
      · right; intro x y hxy; dsimp [affineKernel]; nlinarith
    exact h_imp (affineKernel a b) O_1 O_2 O_3 hma h32 h21
  · intro a b O_1 O_2 O_3 h32 h21
    have hma : Monotone (sigmoidAffineKernel a b) ∨ Antitone (sigmoidAffineKernel a b) := by
      rcases le_total 0 a with ha | ha
      · left; intro x y hxy
        dsimp [sigmoidAffineKernel]
        exact sigmoidUnit_strictMono.monotone (by nlinarith)
      · right; intro x y hxy
        dsimp [sigmoidAffineKernel]
        exact sigmoidUnit_strictMono.monotone (by nlinarith)
    exact h_imp (sigmoidAffineKernel a b) O_1 O_2 O_3 hma h32 h21

end BandPassZone2

/-! ## Section 5: Fractionation Convex Toxicity Advantage & Therapeutic Index -/

section FractionationAdvantage

/-- Single-bolus quadratic excess toxicity `D^2`. -/
def bolusQuadDamage (D : ℝ) : ℝ := D ^ 2

/-- `m`-fractionated quadratic excess toxicity `m * (D / m)^2`. -/
noncomputable def fracQuadDamage (D : ℝ) (m : ℕ) : ℝ :=
  (m : ℝ) * (D / (m : ℝ)) ^ 2

/-- Threshold-quadratic GSH-depletion overflow toxicity `(max 0 (c - c_th))^2`. -/
def thresholdQuadToxicity (c_th c : ℝ) : ℝ :=
  (max 0 (c - c_th)) ^ 2

/-- Strict convexity predicate on `[0, ∞)`. -/
def StrictConvexOnNonneg (Phi : ℝ → ℝ) : Prop :=
  ∀ x y t : ℝ, 0 ≤ x → 0 ≤ y → x ≠ y → 0 < t → t < 1 →
    Phi (t * x + (1 - t) * y) < t * Phi x + (1 - t) * Phi y

/-- Composite Multi-Organ Therapeutic Index matching
`MultiOrganLiverPKSimulator.compute_therapeutic_index` (`lobule_multiorgan_sim.py:1394-1399`):
`TI = (E_tum * V_liv) / (eps + w_D * DILI + w_C * R_card)`. -/
noncomputable def therapeuticIndex (E_tum V_liv DILI R_card eps w_D w_C : ℝ) : ℝ :=
  (E_tum * V_liv) / (eps + w_D * DILI + w_C * R_card)

/-- **Theorem 5 (`fractionation_convex_toxicity_advantage`)**:
1. Exact `1 / m` quadratic reduction: `m * (D / m)^2 = D^2 / m < D^2` for all `D > 0` and `m ≥ 2`.
2. General strictly convex Jensen advantage: for any `Phi` strictly convex on `[0, ∞)` with
   `Phi 0 = 0`, `m * Phi(D / m) < Phi D` for all `D > 0, m ≥ 2`.
3. Saturable/threshold GSH-depletion overflow advantage: for `0 ≤ c_th < D` and `m ≥ 2`,
   `m * thresholdQuadToxicity c_th (D / m) < thresholdQuadToxicity c_th D`.
4. Composite Multi-Organ Therapeutic Index dominance: at equal antitumor efficacy `E_tum > 0` and
   `0 < V_liv_bolus ≤ V_liv_frac`, strictly smaller weighted DILI or cardiac toxicity yields
   strictly superior `TI_frac > TI_bolus`. -/
theorem fractionation_convex_toxicity_advantage :
    (∀ (D : ℝ) (m : ℕ), 0 < D → 2 ≤ m →
      fracQuadDamage D m = bolusQuadDamage D / (m : ℝ) ∧
      fracQuadDamage D m < bolusQuadDamage D) ∧
    (∀ (Phi : ℝ → ℝ) (D : ℝ) (m : ℕ),
      Phi 0 = 0 → StrictConvexOnNonneg Phi → 0 < D → 2 ≤ m →
      (m : ℝ) * Phi (D / (m : ℝ)) < Phi D) ∧
    (∀ (c_th D : ℝ) (m : ℕ),
      0 ≤ c_th → c_th < D → 2 ≤ m →
      (m : ℝ) * thresholdQuadToxicity c_th (D / (m : ℝ)) < thresholdQuadToxicity c_th D) ∧
    (∀ (E_tum V_liv_frac V_liv_bolus DILI_frac DILI_bolus R_card_frac R_card_bolus
        eps w_D w_C : ℝ),
      0 < E_tum → 0 < V_liv_bolus → V_liv_bolus ≤ V_liv_frac →
      0 < eps → 0 ≤ w_D → 0 ≤ w_C →
      0 ≤ DILI_frac → DILI_frac ≤ DILI_bolus →
      0 ≤ R_card_frac → R_card_frac ≤ R_card_bolus →
      ((0 < w_D ∧ DILI_frac < DILI_bolus) ∨ (0 < w_C ∧ R_card_frac < R_card_bolus)) →
      therapeuticIndex E_tum V_liv_bolus DILI_bolus R_card_bolus eps w_D w_C <
        therapeuticIndex E_tum V_liv_frac DILI_frac R_card_frac eps w_D w_C) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro D m hD hm
    have hm_ge2 : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
    have hm_gt1 : (1 : ℝ) < (m : ℝ) := by linarith
    have h_eq : fracQuadDamage D m = bolusQuadDamage D / (m : ℝ) := by
      dsimp [fracQuadDamage, bolusQuadDamage]
      field_simp [hm_pos.ne']
    have hD2_pos : 0 < D ^ 2 := sq_pos_of_pos hD
    have h_lt : fracQuadDamage D m < bolusQuadDamage D := by
      rw [h_eq]
      dsimp [bolusQuadDamage]
      exact div_lt_self hD2_pos hm_gt1
    exact ⟨h_eq, h_lt⟩
  · intro Phi D m hPhi0 hconv hD hm
    have hm_ge2 : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
    have ht_pos : 0 < (1 : ℝ) / (m : ℝ) := div_pos zero_lt_one hm_pos
    have ht_lt1 : (1 : ℝ) / (m : ℝ) < 1 := (div_lt_one hm_pos).mpr (by linarith)
    have hcomb : (1 / (m : ℝ)) * D + (1 - 1 / (m : ℝ)) * 0 = D / (m : ℝ) := by ring
    have hjensen := hconv D 0 (1 / (m : ℝ)) hD.le le_rfl hD.ne' ht_pos ht_lt1
    rw [hcomb, hPhi0, mul_zero, add_zero] at hjensen
    have hmul := mul_lt_mul_of_pos_left hjensen hm_pos
    have hrhs : (m : ℝ) * (1 / (m : ℝ) * Phi D) = Phi D := by
      field_simp [hm_pos.ne']
    linarith
  · intro c_th D m hc_th hltD hm
    have hm_ge2 : (2 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
    have hrhs_pos : 0 < thresholdQuadToxicity c_th D := by
      dsimp [thresholdQuadToxicity]
      have hsub : 0 < D - c_th := by linarith
      rw [max_eq_right hsub.le]
      exact sq_pos_of_pos hsub
    by_cases hcase : D / (m : ℝ) ≤ c_th
    · have hsub_le : D / (m : ℝ) - c_th ≤ 0 := by linarith
      have hlhs0 : thresholdQuadToxicity c_th (D / (m : ℝ)) = 0 := by
        dsimp [thresholdQuadToxicity]
        rw [max_eq_left hsub_le]
        norm_num
      rw [hlhs0, mul_zero]
      exact hrhs_pos
    · push Not at hcase
      have hsub_frac : 0 < D / (m : ℝ) - c_th := by linarith
      have hsub_bolus : 0 < D - c_th := by linarith
      dsimp [thresholdQuadToxicity]
      rw [max_eq_right hsub_frac.le, max_eq_right hsub_bolus.le]
      have hdiff_id :
          (D - c_th) ^ 2 - (m : ℝ) * (D / (m : ℝ) - c_th) ^ 2 =
            ((m : ℝ) - 1) * (D ^ 2 / (m : ℝ) - c_th ^ 2) := by
        field_simp [hm_pos.ne']
        ring
      have h_cth_sq_lt : c_th ^ 2 < (D / (m : ℝ)) ^ 2 := by
        nlinarith
      have h_frac_sq_lt : (D / (m : ℝ)) ^ 2 < D ^ 2 / (m : ℝ) := by
        have hD_pos : 0 < D := by linarith
        have h_diff_sq : D ^ 2 / (m : ℝ) - (D / (m : ℝ)) ^ 2 =
            D ^ 2 * ((m : ℝ) - 1) / ((m : ℝ) ^ 2) := by
          field_simp [hm_pos.ne']
        have h_pos_gap : 0 < D ^ 2 * ((m : ℝ) - 1) / ((m : ℝ) ^ 2) := by
          have hm1 : 0 < (m : ℝ) - 1 := by linarith
          positivity
        linarith
      have hm1_pos : 0 < (m : ℝ) - 1 := by linarith
      have hgap_pos : 0 < D ^ 2 / (m : ℝ) - c_th ^ 2 := by linarith
      have hprod_pos : 0 < ((m : ℝ) - 1) * (D ^ 2 / (m : ℝ) - c_th ^ 2) :=
        mul_pos hm1_pos hgap_pos
      linarith
  · intro E_tum V_liv_frac V_liv_bolus DILI_frac DILI_bolus R_card_frac R_card_bolus
      eps w_D w_C hE hVb hVle heps hwD hwC _hDf hDle _hRf hRle hstrict
    dsimp [therapeuticIndex]
    have hnum_pos : 0 < E_tum * V_liv_bolus := mul_pos hE hVb
    have hnum_le : E_tum * V_liv_bolus ≤ E_tum * V_liv_frac :=
      mul_le_mul_of_nonneg_left hVle hE.le
    have hden_frac_pos : 0 < eps + w_D * DILI_frac + w_C * R_card_frac := by positivity
    have hden_lt : eps + w_D * DILI_frac + w_C * R_card_frac <
        eps + w_D * DILI_bolus + w_C * R_card_bolus := by
      rcases hstrict with ⟨hwD_pos, hD_lt⟩ | ⟨hwC_pos, hR_lt⟩
      · have h1 : w_D * DILI_frac < w_D * DILI_bolus := mul_lt_mul_of_pos_left hD_lt hwD_pos
        have h2 : w_C * R_card_frac ≤ w_C * R_card_bolus := mul_le_mul_of_nonneg_left hRle hwC
        linarith
      · have h1 : w_D * DILI_frac ≤ w_D * DILI_bolus := mul_le_mul_of_nonneg_left hDle hwD
        have h2 : w_C * R_card_frac < w_C * R_card_bolus := mul_lt_mul_of_pos_left hR_lt hwC_pos
        linarith
    have hstep1 :
        (E_tum * V_liv_bolus) / (eps + w_D * DILI_bolus + w_C * R_card_bolus) <
          (E_tum * V_liv_bolus) / (eps + w_D * DILI_frac + w_C * R_card_frac) :=
      div_lt_div_of_pos_left hnum_pos hden_frac_pos hden_lt
    have hstep2 :
        (E_tum * V_liv_bolus) / (eps + w_D * DILI_frac + w_C * R_card_frac) ≤
          (E_tum * V_liv_frac) / (eps + w_D * DILI_frac + w_C * R_card_frac) :=
      div_le_div_of_nonneg_right hnum_le hden_frac_pos.le
    linarith

end FractionationAdvantage

/-! ## Section 6: `HepatocyteTANCell` Budget, Physics Locks & `R_cons ≡ 0` -/

section HepatocyteBudgetAndInvariants

/-- Stage 1 surprise parameters (`eps_raw`: `d_u = 5`). -/
def hepatocyteStage1SurpriseParams : ℕ := 5

/-- Stage 2 P1-A 2-head metric band-pass temporal attention parameters
(`q_projs`: `20`, `k_projs`: `12`, `v_projs`: `24`, `gamma_raw`: `2`, total `58`). -/
def hepatocyteStage2AttnParams : ℕ :=
  2 * ((4 + 5) * 1 + 1) + 2 * (5 * 1 + 1) + 2 * (5 * 2 + 2) + 2

/-- Stage 3 bias-free surprise modulation parameters (`W_s`: `5 * 4 = 20`). -/
def hepatocyteStage3ModParams : ℕ := 5 * 4

/-- Stage 4 dissipative latent ODE parameters
(`state_mlp`: `17 * 16 + 16 + 16 * 4 + 4 = 356`, `alpha_z_raw + lambda_raw`: `8`, total `364`). -/
def hepatocyteStage4OdeParams : ℕ := (17 * 16 + 16) + (16 * 4 + 4) + (4 + 4)

/-- Stage 5 physics-locked readout head parameters
(`readout_mlp`: `9 * 12 + 12 + 12 * 5 + 5 = 185`). -/
def hepatocyteStage5ReadoutParams : ℕ := ((4 + 5) * 12 + 12) + (12 * 5 + 5)

/-- Total trainable parameters of `HepatocyteTANCell`, strictly `O(1)` in window size `W`. -/
def hepatocyteParamCount (_W : ℕ) : ℕ :=
  hepatocyteStage1SurpriseParams + hepatocyteStage2AttnParams + hepatocyteStage3ModParams +
    hepatocyteStage4OdeParams + hepatocyteStage5ReadoutParams

/-- General architectural parameter count formula for `HepatocyteTANCell`. -/
def hepatocyteParamCountGeneral (d_u d_z d_out n_heads d_v h_state h_ro _W : ℕ) : ℕ :=
  let d_c := n_heads * d_v
  let d_e := d_u + 2 * d_c + d_z
  d_u +
    (n_heads * ((d_z + d_u) * 1 + 1) + n_heads * (d_u * 1 + 1) +
      n_heads * (d_u * d_v + d_v) + n_heads) +
    (d_u * d_c) +
    ((d_e * h_state + h_state) + (h_state * d_z + d_z) + 2 * d_z) +
    (((d_z + d_u) * h_ro + h_ro) + (h_ro * d_out + d_out))

/-- Number of locked physiological parameters in `SystemicPBPK` (`PBPK_PARAM_SPECS`). -/
def systemicPBPKParamCount : ℕ := 12

/-- 128 KB GPU shared memory byte budget (`128 * 1024 = 131,072`). -/
def smem128KBBytes : ℕ := 128 * 1024

/-- Smooth positivity activation `softplus(x) = log(1 + exp(x))`. -/
noncomputable def softplus (x : ℝ) : ℝ :=
  Real.log (1 + Real.exp x)

/-- `softplus x > 0` unconditionally for all `x : ℝ`. -/
lemma softplus_pos (x : ℝ) : 0 < softplus x := by
  dsimp [softplus]
  have hexp : 0 < Real.exp x := Real.exp_pos x
  exact Real.log_pos (by linarith)

/-- Canonical `eps_min` positivity floors for the 12 `SystemicPBPK` parameters
(`pbpk_liver_model.py:53-66`). -/
noncomputable def pbpkEpsMin : Fin 12 → ℝ
  | 0 => 1 / 10
  | 1 => 5 / 100
  | 2 => 2 / 10
  | 3 => 5 / 100
  | 4 => 5 / 100
  | 5 => 1 / 10
  | 6 => 1 / 10
  | 7 => 1 / 10000
  | 8 => 1 / 10000
  | 9 => 1 / 1000
  | 10 => 1 / 10000
  | 11 => 1 / 1000

lemma pbpkEpsMin_pos (i : Fin 12) : 0 < pbpkEpsMin i := by
  fin_cases i <;> norm_num [pbpkEpsMin]

/-- Default hepatocyte physical caps (`pbpk_liver_model.py:43-47`). -/
noncomputable def hepatocyteCaps : Fin 5 → ℝ
  | 0 => 4 / 1000
  | 1 => 1
  | 2 => 1
  | 3 => 4 / 5
  | 4 => 3 / 5

lemma hepatocyteCaps_pos (i : Fin 5) : 0 < hepatocyteCaps i := by
  fin_cases i <;> norm_num [hepatocyteCaps]

/-- Physics-locked `HepatocyteTANCell` readout vector `cap_i * sigmoid(logit_i)`. -/
noncomputable def hepatocyteReadout (logits : Fin 5 → ℝ) (i : Fin 5) : ℝ :=
  hepatocyteCaps i * sigmoidUnit (logits i)

/-- Instantaneous cardiac hERG/QT risk `b_hERG(h) = h / (1 + h)`
(`lobule_multiorgan_sim.py:1293`). -/
noncomputable def cardiacRiskStep (h : ℝ) : ℝ :=
  h / (1 + h)

/-- Single-entry bounds violation `max 0 (-x) + max 0 (x - cap)`. -/
def intervalViol (x cap : ℝ) : ℝ :=
  max 0 (-x) + max 0 (x - cap)

/-- Unified 7-component Phase 3a conservation & physics residual `R_cons`
matching `compute_phase3a_conservation_residual` (`pbpk_liver_model.py:1316-1324`),
parameterized over readouts (`Fin 5 → ℝ`), PBPK mass/concentration vector (`Fin N_pbpk → ℝ`),
PBPK mass-balance error `pbpk_mass_err`, PDE grid arrays `(c, p, m : Fin N_grid → ℝ)`,
square matrix `M : Fin N_mat → Fin N_mat → ℝ`, tumor burden `B_tumor`,
and cardiac risk `R_cardiac`. -/
noncomputable def phase3aRCons {N_pbpk N_grid N_mat : ℕ}
    (ro caps : Fin 5 → ℝ)
    (pbpk_vals : Fin N_pbpk → ℝ)
    (pbpk_mass_err : ℝ)
    (c_grid p_grid m_grid : Fin N_grid → ℝ)
    (M_mat : Fin N_mat → Fin N_mat → ℝ)
    (B_tumor R_cardiac : ℝ) : ℝ :=
  let nonfinite_viol : ℝ := 0
  let readout_bounds_viol : ℝ := ∑ i : Fin 5, intervalViol (ro i) (caps i)
  let pbpk_pos_viol : ℝ := ∑ i : Fin N_pbpk, max 0 (-(pbpk_vals i))
  let pbpk_mass_viol : ℝ := |pbpk_mass_err|
  let pde_pos_viol : ℝ :=
    ∑ i : Fin N_grid, (max 0 (-(c_grid i)) + max 0 (-(p_grid i)) + max 0 (-(m_grid i)))
  let m_matrix_viol : ℝ :=
    (∑ i : Fin N_mat, if M_mat i i ≤ 0 then max 1 (-(M_mat i i)) else 0) +
    (∑ i : Fin N_mat, ∑ j ∈ Finset.univ.erase i, max 0 (M_mat i j)) +
    (∑ i : Fin N_mat, max 0 (-(M_mat i i - ∑ j ∈ Finset.univ.erase i, |M_mat i j|)))
  let organ_bounds_viol : ℝ := max 0 (-B_tumor) + intervalViol R_cardiac 1
  nonfinite_viol + readout_bounds_viol + pbpk_pos_viol + pbpk_mass_viol +
    pde_pos_viol + m_matrix_viol + organ_bounds_viol

/-- Valid M-matrix predicate: strictly positive diagonal, non-positive off-diagonals,
and non-negative row diagonal dominance margin. -/
def IsValidMMatrix {N_mat : ℕ} (M_mat : Fin N_mat → Fin N_mat → ℝ) : Prop :=
  (∀ i : Fin N_mat, 0 < M_mat i i) ∧
  (∀ i j : Fin N_mat, i ≠ j → M_mat i j ≤ 0) ∧
  (∀ i : Fin N_mat, ∑ j ∈ Finset.univ.erase i, |M_mat i j| ≤ M_mat i i)

/-- **Theorem 6 (`hepatocyte_tan_budget_and_invariants`)**:
1. Exact `HepatocyteTANCell` budget (`5 + 58 + 20 + 364 + 185 = 632`, `600 ≤ 632 ≤ 750`,
   coupled with 12 `SystemicPBPK` parameters `644 ≤ 750`), FP32 footprint `2528 B < 3072 B`
   (`< 2.0%` of 128 KB SMEM), and strict `O(1)`-in-`W` invariance across all `W : ℕ`.
2. `softplus` strict positivity (`> 0`), guaranteeing `eps_min + softplus raw > eps_min > 0` for
   all 12 `SystemicPBPK` parameters and dissipative latent decay `lam = 0.10 + softplus raw > 0.10`.
3. Strict interior physics-locked readout bounds `0 < hepatocyteReadout logits i < hepatocyteCaps i`
   for all logits `Fin 5 → ℝ`, and `0 ≤ cardiacRiskStep h < 1` for all `h ≥ 0`.
4. Non-negativity `0 ≤ phase3aRCons ...` unconditionally and exact zero conservation residual
   `phase3aRCons = 0` on any physics-locked readout, non-negative mass-conserving PBPK state,
   non-negative PDE grids `(c, p, m ≥ 0)`, valid M-matrix, `B_tumor ≥ 0`,
   and `0 ≤ R_cardiac ≤ 1`. -/
theorem hepatocyte_tan_budget_and_invariants :
    (hepatocyteStage1SurpriseParams = 5 ∧
      hepatocyteStage2AttnParams = 58 ∧
      hepatocyteStage3ModParams = 20 ∧
      hepatocyteStage4OdeParams = 364 ∧
      hepatocyteStage5ReadoutParams = 185 ∧
      hepatocyteStage1SurpriseParams + hepatocyteStage2AttnParams +
        hepatocyteStage3ModParams + hepatocyteStage4OdeParams +
        hepatocyteStage5ReadoutParams = 632 ∧
      600 ≤ hepatocyteParamCount 5 ∧
      hepatocyteParamCount 5 ≤ 750 ∧
      hepatocyteParamCount 5 + systemicPBPKParamCount = 644 ∧
      644 ≤ 750 ∧
      4 * hepatocyteParamCount 5 = 2528 ∧
      2528 < 3072 ∧
      3072 < smem128KBBytes ∧
      4 * hepatocyteParamCount 5 * 50 < smem128KBBytes ∧
      ∀ W : ℕ, hepatocyteParamCount W = 632 ∧
        hepatocyteParamCountGeneral 5 4 5 2 2 16 12 W = 632) ∧
    (∀ x : ℝ, 0 < softplus x) ∧
    (∀ (i : Fin 12) (raw : ℝ),
      pbpkEpsMin i < pbpkEpsMin i + softplus raw ∧
      0 < pbpkEpsMin i + softplus raw) ∧
    (∀ (raw_a raw_l : ℝ),
      0 < softplus raw_a ∧ (1 / 10 : ℝ) < (1 / 10 : ℝ) + softplus raw_l) ∧
    (∀ (logits : Fin 5 → ℝ) (i : Fin 5),
      0 < hepatocyteReadout logits i ∧ hepatocyteReadout logits i < hepatocyteCaps i) ∧
    (∀ h : ℝ, 0 ≤ h → 0 ≤ cardiacRiskStep h ∧ cardiacRiskStep h < 1) ∧
    (∀ {N_pbpk N_grid N_mat : ℕ}
      (ro caps : Fin 5 → ℝ) (pbpk_vals : Fin N_pbpk → ℝ) (pbpk_mass_err : ℝ)
      (c_grid p_grid m_grid : Fin N_grid → ℝ)
      (M_mat : Fin N_mat → Fin N_mat → ℝ) (B_tumor R_cardiac : ℝ),
      0 ≤ phase3aRCons ro caps pbpk_vals pbpk_mass_err c_grid p_grid m_grid M_mat
        B_tumor R_cardiac) ∧
    (∀ {N_pbpk N_grid N_mat : ℕ}
      (logits : Fin 5 → ℝ) (pbpk_vals : Fin N_pbpk → ℝ)
      (c_grid p_grid m_grid : Fin N_grid → ℝ)
      (M_mat : Fin N_mat → Fin N_mat → ℝ) (B_tumor h_cardiac : ℝ),
      (∀ i : Fin N_pbpk, 0 ≤ pbpk_vals i) →
      (∀ i : Fin N_grid, 0 ≤ c_grid i ∧ 0 ≤ p_grid i ∧ 0 ≤ m_grid i) →
      IsValidMMatrix M_mat →
      0 ≤ B_tumor → 0 ≤ h_cardiac →
      phase3aRCons (hepatocyteReadout logits) hepatocyteCaps pbpk_vals 0
        c_grid p_grid m_grid M_mat B_tumor (cardiacRiskStep h_cardiac) = 0) := by
  have h_budget :
      hepatocyteStage1SurpriseParams = 5 ∧
      hepatocyteStage2AttnParams = 58 ∧
      hepatocyteStage3ModParams = 20 ∧
      hepatocyteStage4OdeParams = 364 ∧
      hepatocyteStage5ReadoutParams = 185 ∧
      hepatocyteStage1SurpriseParams + hepatocyteStage2AttnParams +
        hepatocyteStage3ModParams + hepatocyteStage4OdeParams +
        hepatocyteStage5ReadoutParams = 632 ∧
      600 ≤ hepatocyteParamCount 5 ∧
      hepatocyteParamCount 5 ≤ 750 ∧
      hepatocyteParamCount 5 + systemicPBPKParamCount = 644 ∧
      644 ≤ 750 ∧
      4 * hepatocyteParamCount 5 = 2528 ∧
      2528 < 3072 ∧
      3072 < smem128KBBytes ∧
      4 * hepatocyteParamCount 5 * 50 < smem128KBBytes ∧
      ∀ W : ℕ, hepatocyteParamCount W = 632 ∧
        hepatocyteParamCountGeneral 5 4 5 2 2 16 12 W = 632 := by
    refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · norm_num [hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
        hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams]
    · norm_num [hepatocyteParamCount, hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
        hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams]
    · norm_num [hepatocyteParamCount, hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
        hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams]
    · norm_num [hepatocyteParamCount, hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
        hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams,
        systemicPBPKParamCount]
    · norm_num
    · norm_num [hepatocyteParamCount, hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
        hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams]
    · norm_num
    · norm_num [smem128KBBytes]
    · norm_num [hepatocyteParamCount, hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
        hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams,
        smem128KBBytes]
    · intro W
      constructor
      · norm_num [hepatocyteParamCount, hepatocyteStage1SurpriseParams, hepatocyteStage2AttnParams,
          hepatocyteStage3ModParams, hepatocyteStage4OdeParams, hepatocyteStage5ReadoutParams]
      · norm_num [hepatocyteParamCountGeneral]
  have h_ro_bounds : ∀ (logits : Fin 5 → ℝ) (i : Fin 5),
      0 < hepatocyteReadout logits i ∧ hepatocyteReadout logits i < hepatocyteCaps i := by
    intro logits i
    have hcap := hepatocyteCaps_pos i
    have hs := sigmoidUnit_bounds (logits i)
    dsimp [hepatocyteReadout]
    refine ⟨mul_pos hcap hs.1, ?_⟩
    calc
      hepatocyteCaps i * sigmoidUnit (logits i)
          < hepatocyteCaps i * 1 := mul_lt_mul_of_pos_left hs.2 hcap
      _ = hepatocyteCaps i := mul_one _
  have h_card : ∀ h : ℝ, 0 ≤ h → 0 ≤ cardiacRiskStep h ∧ cardiacRiskStep h < 1 := by
    intro h hh
    dsimp [cardiacRiskStep]
    have hden_pos : 0 < 1 + h := by linarith
    exact ⟨div_nonneg hh hden_pos.le, (div_lt_one hden_pos).mpr (by linarith)⟩
  refine ⟨h_budget, softplus_pos, ?_, ?_, h_ro_bounds, h_card, ?_, ?_⟩
  · intro i raw
    have hsp := softplus_pos raw
    have heps := pbpkEpsMin_pos i
    exact ⟨by linarith, by linarith⟩
  · intro raw_a raw_l
    have ha := softplus_pos raw_a
    have hl := softplus_pos raw_l
    exact ⟨ha, by linarith⟩
  · intro N_pbpk N_grid N_mat ro caps pbpk_vals pbpk_mass_err
      c_grid p_grid m_grid M_mat B_tumor R_cardiac
    dsimp [phase3aRCons]
    have h1 : 0 ≤ ∑ i : Fin 5, intervalViol (ro i) (caps i) :=
      Finset.sum_nonneg (fun i _ => by dsimp [intervalViol]; positivity)
    have h2 : 0 ≤ ∑ i : Fin N_pbpk, max 0 (-(pbpk_vals i)) :=
      Finset.sum_nonneg (fun i _ => le_max_left _ _)
    have h3 : 0 ≤ |pbpk_mass_err| := abs_nonneg _
    have h4 : 0 ≤ ∑ i : Fin N_grid,
        (max 0 (-(c_grid i)) + max 0 (-(p_grid i)) + max 0 (-(m_grid i))) :=
      Finset.sum_nonneg (fun i _ => by positivity)
    have h5 : 0 ≤ ∑ i : Fin N_mat, if M_mat i i ≤ 0 then max 1 (-(M_mat i i)) else 0 := by
      refine Finset.sum_nonneg (fun i _ => ?_)
      split_ifs
      · exact le_trans zero_le_one (le_max_left _ _)
      · exact le_rfl
    have h6 : 0 ≤ ∑ i : Fin N_mat, ∑ j ∈ Finset.univ.erase i, max 0 (M_mat i j) :=
      Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => le_max_left _ _))
    have h7 : 0 ≤ ∑ i : Fin N_mat,
        max 0 (-(M_mat i i - ∑ j ∈ Finset.univ.erase i, |M_mat i j|)) :=
      Finset.sum_nonneg (fun i _ => le_max_left _ _)
    have h8 : 0 ≤ max 0 (-B_tumor) + intervalViol R_cardiac 1 := by
      dsimp [intervalViol]
      positivity
    linarith
  · intro N_pbpk N_grid N_mat logits pbpk_vals c_grid p_grid m_grid M_mat B_tumor h_cardiac
      hpbpk hpde hM hBt hh
    dsimp [phase3aRCons]
    have hro0 : ∑ i : Fin 5, intervalViol (hepatocyteReadout logits i) (hepatocyteCaps i) = 0 := by
      refine Finset.sum_eq_zero (fun i _ => ?_)
      have hb := h_ro_bounds logits i
      dsimp [intervalViol]
      rw [max_eq_left (by linarith), max_eq_left (by linarith), add_zero]
    have hpbpk0 : ∑ i : Fin N_pbpk, max 0 (-(pbpk_vals i)) = 0 := by
      refine Finset.sum_eq_zero (fun i _ => ?_)
      exact max_eq_left (by linarith [hpbpk i])
    have hmass0 : |(0 : ℝ)| = 0 := abs_zero
    have hpde0 : ∑ i : Fin N_grid,
        (max 0 (-(c_grid i)) + max 0 (-(p_grid i)) + max 0 (-(m_grid i))) = 0 := by
      refine Finset.sum_eq_zero (fun i _ => ?_)
      have hgi := hpde i
      rw [max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]
      ring
    have hm1 : (∑ i : Fin N_mat, if M_mat i i ≤ 0 then max 1 (-(M_mat i i)) else 0) = 0 := by
      refine Finset.sum_eq_zero (fun i _ => ?_)
      have hdiag : ¬ (M_mat i i ≤ 0) := not_le.mpr (hM.1 i)
      simp [hdiag]
    have hm2 : (∑ i : Fin N_mat, ∑ j ∈ Finset.univ.erase i, max 0 (M_mat i j)) = 0 := by
      refine Finset.sum_eq_zero (fun i _ => Finset.sum_eq_zero (fun j hj => ?_))
      have hne : i ≠ j := (Finset.mem_erase.mp hj).1.symm
      exact max_eq_left (hM.2.1 i j hne)
    have hm3 : (∑ i : Fin N_mat,
        max 0 (-(M_mat i i - ∑ j ∈ Finset.univ.erase i, |M_mat i j|))) = 0 := by
      refine Finset.sum_eq_zero (fun i _ => ?_)
      exact max_eq_left (by linarith [hM.2.2 i])
    have horg0 : max 0 (-B_tumor) + intervalViol (cardiacRiskStep h_cardiac) 1 = 0 := by
      have hc := h_card h_cardiac hh
      dsimp [intervalViol]
      rw [max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]
      ring
    rw [hro0, hpbpk0, hmass0, hpde0, hm1, hm2, hm3, horg0]
    ring

end HepatocyteBudgetAndInvariants

/-! ## Axiom Audit (`#print axioms` for all 6 flagship theorems and supporting lemmas) -/

#print axioms pbpk_three_compartment_mass_conservation
#print axioms pbpk_positivity_and_mm_bounds
#print axioms hepatic_zonation_inverse_gradient
#print axioms bandpass_zone2_niche_uniqueness
#print axioms fractionation_convex_toxicity_advantage
#print axioms hepatocyte_tan_budget_and_invariants

#print axioms solvePBPK3_satisfies_eq
#print axioms pbpkLinearStepEq_unique
#print axioms pbpkDet3_ge_one
#print axioms softplus_pos

end TANTissue.LiverPBPKAndMultiorgan
